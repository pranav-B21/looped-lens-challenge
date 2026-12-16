"""Fixed train/confirmation sample from COCO val2017. Transfers require explicit flags."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import random
import sys

import numpy as np
from PIL import Image, ImageDraw
import requests
import torch
from transformers import AutoProcessor

from photo_cache import CACHE, CHAT, MODEL_ID, ROOT, collect
from visual_eval import BASE

SOURCE = "https://huggingface.co/datasets/merve/coco/resolve/main/"
HASH = "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"
WORDS = ("person", "dog", "couch", "pizza", "chair", "cat", "bus", "car")
STORE = CACHE / "round3"


def fetch(name, path):
    if not path.exists():
        response = requests.get(SOURCE + name, timeout=40)
        response.raise_for_status()
        if name.endswith(".jpg"):
            Image.open(io.BytesIO(response.content)).verify()
        path.write_bytes(response.content)
    return path.read_bytes()


def choose(data):
    """Equal counts of anchor images per category, plus mixed and negative scenes."""
    categories = {c["id"]:WORDS.index(c["name"]) for c in data["categories"] if c["name"] in WORDS}
    annotated = defaultdict(list)
    for obj in data["annotations"]:
        if obj["category_id"] in categories:
            annotated[obj["image_id"]].append(obj)
    rng = random.Random(81523)
    images = sorted(data["images"], key=lambda x:x["id"])
    rng.shuffle(images)
    eligible = {}
    labels = {}
    for im in images:
        key = im["id"]
        objects = annotated[key]
        if any(o["iscrowd"] for o in objects):
            continue
        eligible[key] = im
        labels[key] = {categories[o["category_id"]] for o in objects
                       if o["area"] >= .06 * im["width"] * im["height"]}
    chosen = {}
    for label in ["mixed", *range(len(WORDS)), "negative"]:
        if label == "mixed":
            pool = [k for k in eligible if len(labels[k]) >= 2 and min(labels[k]) < 5]
        elif label == "negative":
            pool = [k for k in eligible if not annotated[k]]
        else:
            pool = [k for k in eligible if label in labels[k] and k not in chosen]
        count = 8 if isinstance(label,str) else 4
        if len(pool) < count:
            raise ValueError(f"Too few images for {label}")
        for i,key in enumerate(pool[:count]):
            chosen[key] = (eligible[key], annotated[key], "train" if i%2 == 0 else "confirm", label)
    if len(chosen)!=48:
        raise ValueError("Duplicate images")
    return list(chosen.values()), categories


def coverage(im, objs, categories):
    masks = [Image.new("L",(160,160)) for _ in WORDS]
    for obj in objs:
        draw = ImageDraw.Draw(masks[categories[obj["category_id"]]])
        for polygon in obj["segmentation"]:
            draw.polygon([round(x*160/(im["height"] if i%2 else im["width"]))
                          for i,x in enumerate(polygon)],fill=1)
    return torch.tensor(np.stack([np.array(m).reshape(4,40,4,40).mean((1,3)).flatten()
                                  for m in masks],1),dtype=torch.float32)


def image_data(row):
    name = row[0]["file_name"]
    return fetch("val2017/"+name, STORE/name)


def load_split(split):
    rows = [torch.load(p,weights_only=True) for p in sorted(STORE.glob("*.pt"))]
    if len(rows)!=48 or len({r["sha"] for r in rows})!=48 or len({r["image"] for r in rows})!=48:
        raise ValueError("Incomplete or overlapping photo cache")
    result = [r for r in rows if r["split"]==split]
    if len(result)!=24 or any(r["words"]!=WORDS or tuple(r["states"])!=BASE for r in rows):
        raise ValueError("Unexpected vocabulary, visits or split")
    return result


def fresh(data):
    original,_ = choose(data)
    used = {im["id"] for im,_,_,_ in original}
    # Use new IDs and rotate selection order. Preserve the original class indices.
    unused = dict(data,images=[im for im in data["images"] if im["id"] not in used])
    rows, categories = choose(unused)
    selected = [(im,objs,"fresh",label) for im,objs,part,label in rows
                if part=="confirm" and (isinstance(label,str) or label<5)]
    if len(selected)!=18 or any(im["id"] in used for im,_,_,_ in selected):
        raise ValueError("Unexpected overlap")
    return selected,categories


def load_fresh():
    rows = [torch.load(p,weights_only=True) for p in sorted((STORE/"fresh").glob("*.pt"))]
    original = load_split("train")+load_split("confirm")
    if len(rows)!=18 or len({p["sha"] for p in original+rows})!=66:
        raise ValueError("Expected disjoint images")
    if any(p["split"]!="fresh" or p["words"]!=WORDS for p in rows):
        raise ValueError("Unexpected labels")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    STORE.mkdir(exist_ok=True)
    path = CACHE/"instances_val2017.json"
    raw = fetch("annotations/instances_val2017.json",path) if args.download else path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=HASH:
        raise ValueError("Annotation digest changed")
    rows, categories = fresh(json.loads(raw))
    if args.download:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(image_data, rows))
    for split in ("fresh",):
        y = torch.cat([coverage(im,objs,categories) for im,objs,part,_ in rows if part==split])
        print(split,len(y),(y>=.2).sum(0).tolist(),flush=True)
    if not args.collect:
        return
    proc = AutoProcessor.from_pretrained(MODEL_ID,local_files_only=True)
    pending = []
    seen = {torch.load(p,weights_only=True)["sha"] for p in CACHE.glob("*.pt")}
    for im,objs,split,label in rows:
        raw = (STORE/im["file_name"]).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest in seen:
            raise ValueError("Image overlaps earlier collection")
        seen.add(digest)
        output = STORE / "fresh" / (str(im["id"])+".pt")
        output.parent.mkdir(exist_ok=True)
        if output.exists():
            old = torch.load(output, weights_only=True)
            if old["sha"]!=digest or old["split"]!=split:
                raise ValueError("Stale cache")
            continue
        image = Image.open(io.BytesIO(raw)).convert("RGB").resize((160,160),Image.Resampling.LANCZOS)
        text = CHAT.format(proc.image_token+"\nDescribe this image.")
        t = dict(proc(text=text,images=[image],return_tensors="pt"))
        pos = (t["input_ids"][0]==proc.image_token_id).nonzero().flatten().tolist()
        if len(pos)!=16 or t["image_grid_thw"].tolist()!=[[1,4,4]]:
            raise ValueError("Unexpected grid")
        rgb = np.asarray(image).reshape(4,40,4,40,3).transpose(0,2,1,3,4).reshape(16,40,40,3)
        for a,b in zip(t["pixel_values"].float().numpy().transpose(3,0,1,2),rgb.transpose(3,0,1,2)):
            if not np.corrcoef(a.flatten(),b.flatten())[0,1]>.999:
                raise ValueError("Unexpected tile order")
        meta = dict(image=im["id"],sha=digest,words=WORDS,split=split,anchor=label,
                    areas=coverage(im,objs,categories))
        pending.append((output,meta,t,pos))
    if not pending:
        return
    sys.path.insert(0,str(ROOT))
    from runner.lens import visit_address
    from nnsight import TransformersModel
    model = TransformersModel(MODEL_ID)
    addresses = [(v,*visit_address(model.config.text_config,v)) for v in BASE]
    for i in range(0,len(pending),3):
        part = pending[i:i+3]
        result = collect(model,[(t,pos) for _,_,t,pos in part],addresses)
        for (output,meta,_,_), (xs,check) in zip(part,result,strict=True):
            if any(x.shape[::2]!=(16,2304) or not x.isfinite().all() for x in xs):
                raise ValueError("Invalid states")
            torch.save(dict(**meta, states=dict(zip(BASE,xs,strict=True)),check=check),output.with_suffix(".tmp"))
            output.with_suffix(".tmp").replace(output)
        print("Remaining",len(pending)-i-len(part),flush=True)


if __name__ == "__main__":
    main()
