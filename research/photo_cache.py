"""Prepare a bounded, disjoint COCO128-seg pilot. --collect sends only image inputs to NDIF."""
import argparse
import hashlib
import io
import random
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw
import torch
from transformers import AutoProcessor

from visual_pilot import CHAT, MODEL_ID, ROOT, collect

CACHE = ROOT / "research/data/phase2/photos-v1"
ARCHIVE = CACHE / "coco128-seg.zip"
SHA = "8219f78b7d5ec2a164b2f8bca873918c34d275bc94e3bd87cf01b15d97fe1cad"
OBJECTS = {0:"person", 3:"motorcycle", 16:"dog", 57:"couch", 53:"pizza", 56:"chair"}
VISITS = (12, 24, 36, 43, 44, 45, 46, 47)


def mask_areas(lines):
    masks = {k:Image.new("L", (160,160)) for k in OBJECTS}
    for line in lines:
        if not line.strip():
            continue
        cls, *coords = line.split()
        if int(cls) in masks:
            ImageDraw.Draw(masks[int(cls)]).polygon([round(160 * float(x)) for x in coords], fill=1)
    return torch.tensor(np.stack([np.array(m).reshape(4,40,4,40).mean((1,3)).flatten()
                                  for m in masks.values()], axis=1), dtype=torch.float32)


def split_images(areas):
    # Select rare classes first. One image can contribute to only one split.
    pools = [[k for k in sorted(areas) if areas[k][:, j].max() >= .20] for j in range(len(OBJECTS))]
    rng = random.Random(2718)
    split = {}
    for candidates in sorted(pools, key=len):
        available = [k for k in candidates if k not in split]
        if len(available) < 4:
            raise ValueError(f"Too few distinct photos in {candidates}")
        keys = rng.sample(available, min(5,len(available)))
        for k, group in zip(keys, ["train"]*(len(keys)-2) + ["test"]*2):
            split[k] = group
    for k in rng.sample(sorted(set(areas)-set(split)), 30-len(split)):
        split[k] = "train"
    for k in rng.sample(sorted(set(areas)-set(split)), 6):
        split[k] = "dev"
    return split


def audit_split(areas):
    # Never use another crop from the 36 source images of the original pilot.
    used = split_images(areas)
    available = sorted(set(areas)-set(used))
    y = {k: areas[k][:,[0,2,3,4,5]].max().item() for k in available}
    rng = random.Random(109)
    present = rng.sample([k for k in available if y[k] >= .20], 6)
    absent = rng.sample([k for k in available if y[k] == 0], 6)
    return {k:"audit" for k in present+absent}


def prepare():
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected COCO archive")
    proc = AutoProcessor.from_pretrained(MODEL_ID, local_files_only=True)
    with ZipFile(ARCHIVE) as z:
        areas = {Path(p).stem:mask_areas(z.read(p).decode().splitlines())
                 for p in z.namelist() if "/labels/" in p and p.endswith(".txt")}
        areas = {k:v for k,v in areas.items() if f"coco128-seg/images/train2017/{k}.jpg" in z.namelist()}
        for key, split in audit_split(areas).items():
            raw = z.read(f"coco128-seg/images/train2017/{key}.jpg")
            img = Image.open(io.BytesIO(raw)).convert("RGB").resize((160,160), Image.Resampling.LANCZOS)
            text = CHAT.format(proc.image_token + "\nDescribe this image.")
            t = dict(proc(text=text, images=[img], return_tensors="pt"))
            pos = (t["input_ids"][0] == proc.image_token_id).nonzero().flatten().tolist()
            rgb = np.array(img).reshape(4,40,4,40,3).transpose(0,2,1,3,4).reshape(16,40,40,3)
            if len(pos) != 16 or t["image_grid_thw"].tolist() != [[1,4,4]]:
                raise ValueError("Unexpected grid")
            px = t["pixel_values"].float().numpy()
            if min(np.corrcoef(a.ravel(), b.ravel())[0,1] for a,b in zip(px.transpose(3,0,1,2),
                      rgb.transpose(3,0,1,2))) < .999:
                raise ValueError("Processor patch order changed")
            meta = dict(image=key, split=split, areas=areas[key], rgb=torch.from_numpy(rgb.copy()),
                        sha=hashlib.sha256(raw).hexdigest())
            yield meta, t, pos


def load_photos(split):
    rows = []
    seen = set()
    for path in sorted(CACHE.glob("photo-*.pt")):
        r = torch.load(path, weights_only=True)
        if r["sha"] in seen or tuple(r["states"]) != VISITS:
            raise ValueError("Duplicate image or missing visit")
        seen.add(r["sha"])
        if r["split"] == split:
            rows.append(r)
    if len(seen) != 36 or len(rows) != {"train":18, "dev":6, "test":12}[split]:
        raise ValueError("Incomplete photo cache")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    cases = list(prepare())
    if len({m["sha"] for m, _, _ in cases}) != 12:
        raise ValueError("Duplicate source")
    for part in ("audit",):
        y = torch.cat([m["areas"] for m, _, _ in cases if m["split"] == part])
        print(part, len(y), (y >= .20).sum(0).tolist(), flush=True)
    if not args.collect:
        return
    sys.path.insert(0, str(ROOT))
    from runner.lens import visit_address
    from nnsight import TransformersModel
    pending = []
    for meta, t, pos in cases:
        path = ROOT / "research/data" / f"audit-{meta['image']}.pt"
        if path.exists():
            saved = torch.load(path, weights_only=True)
            if any(saved[k] != meta[k] for k in ("sha", "split")) or tuple(saved["states"]) != VISITS:
                raise ValueError("Stale cache")
        else:
            pending.append((path, meta, t, pos))
    if not pending:
        return
    model = TransformersModel(MODEL_ID)
    addresses = [(v, *visit_address(model.config.text_config, v)) for v in VISITS]
    for i in range(0, len(pending), 3):
        part = pending[i:i+3]
        result = collect(model, [(t,p) for _,_,t,p in part], addresses)
        for (path, meta, _, _), (xs, check) in zip(part, result, strict=True):
            if any(x.shape[::2] != (16,2304) or not x.isfinite().all() for x in xs):
                raise ValueError("Invalid state")
            item = dict(**meta, states=dict(zip(VISITS, xs, strict=True)), check=check)
            torch.save(item, path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
        print(f"Remaining photos {len(pending)-i-len(part)}", flush=True)


if __name__ == "__main__":
    main()
