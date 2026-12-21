"""The wider training set: more photos at mixed sizes, and drawn graphics.

    wide.py --plan             choose and download photos, write wide.json
    wide.py --shard i/n        collect states on NDIF (resumes; finished files are skipped)

Test photos and test graphics are new and are never fitted on or used to choose anything.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import random
import sys
import time
from zipfile import ZipFile

from PIL import Image
import requests
import torch

import vg_data
from graphics import draw
from vg_data import P, STORE, crop, load, used

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
MODEL = "thinkingmachines/Inkling-2-Mini"
READ = (24, 36, 43, 44, 45, 46, 47)
OUT, SIZE = STORE / "wide", 8


def plan():
    licences = {}
    with ZipFile(STORE / "annotations_trainval2017.zip") as z:
        for split in ("train", "val"):
            for im in json.loads(z.read(f"annotations/instances_{split}2017.json"))["images"]:
                licences[im["id"]] = im["license"]
    seen = used()
    pool = [r for r in load("image_data") if licences.get(r["coco_id"]) == 4 and r["coco_id"] not in seen]
    random.Random(1221).shuffle(pool)  # the order vg_data used
    old = {r["coco"] for r in json.loads((STORE / "rows.json").read_text())}
    objects = {r["image_id"]: r["objects"] for r in load("objects")}
    rows = []
    for r in pool:
        if r["coco_id"] in old or any(q["coco"] == r["coco_id"] for q in rows[-1:]):
            continue
        boxes = [(n.strip().lower(), o["x"], o["y"], o["w"], o["h"]) for o in objects[r["image_id"]] for n in o["names"]]
        rows.append(dict(image=r["image_id"], coco=r["coco_id"], url=r["url"], objects=boxes))
        if len(rows) == 2620:
            break

    def get(row):
        path = STORE / "photos" / f"{row['image']}.jpg"
        for _ in range(3):
            try:
                if not path.exists():
                    raw = requests.get(row["url"], timeout=30).content
                    crop(raw)
                    path.write_bytes(raw)
                return True
            except Exception:
                continue
        return False

    with ThreadPoolExecutor(12) as ex:
        rows = [r for r, ok in zip(rows, ex.map(get, rows)) if ok][:2550]
    for i, r in enumerate(rows):
        r.update(split="train" if i < 2400 else "test", side=0 if i % 3 == 0 else 640)
    rows += [dict(image=f"g{s}", seed=s, split="train" if s < 600 else "test") for s in range(700)]
    random.Random(3).shuffle(rows)
    (STORE / "wide.json").write_text(json.dumps(rows))
    print(len(rows), "pictures")


def picture(row):
    """(image, scale x, scale y, crop offset) or, for a drawing, (image, masks)."""
    if "seed" in row:
        return draw(row["seed"])
    raw = (STORE / "photos" / f"{row['image']}.jpg").read_bytes()
    if not row["side"]:
        im, s, left, top = crop(raw)
        return im, (s, s, left, top)
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    s = row["side"] / max(im.size)
    w, h = (max(P, round(n * s / P) * P) for n in im.size)
    return im.resize((w, h), Image.Resampling.LANCZOS), (w / im.width, h / im.height, 0, 0)


def places(row, im):
    return sorted(random.Random(str(row["image"])).sample(range(im.width // P * (im.height // P)), 24))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--shard")
    args = parser.parse_args()
    if args.plan:
        return plan()
    from nnsight import TransformersModel
    from transformers import AutoProcessor
    from make_questions import CHAT
    from runner.lens import visit_address
    from vg_collect import collect
    i, n = map(int, args.shard.split("/"))
    torch.set_num_threads(2)
    rows = json.loads((STORE / "wide.json").read_text())
    OUT.mkdir(exist_ok=True)
    proc = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    model = TransformersModel(MODEL)
    addresses = [(v, *visit_address(model.config.text_config, v)) for v in READ]
    for start in range(0, len(rows), SIZE):
        path = OUT / f"{start:05d}.pt"
        if start // SIZE % n != i or path.exists():
            continue
        part, batch = rows[start:start + SIZE], []
        for k, r in enumerate(part):
            im = picture(r)[0]
            text = CHAT.format(proc.image_token + "\nDescribe this image.") if k % 2 else proc.image_token
            x = dict(proc(text=text, images=[im], return_tensors="pt"))
            at = (x["input_ids"][0] == proc.image_token_id).nonzero().flatten()
            if len(at) != im.width // P * (im.height // P):
                raise ValueError(f"{len(at)} patches for {im.size}")
            batch.append((x, at[places(r, im)].tolist()))
        for attempt in range(5):
            t = time.time()
            try:
                out = torch.stack(collect(model, batch, addresses))
                break
            except Exception as error:
                print(start, "attempt", attempt, str(error).strip().splitlines()[-1][:200], flush=True)
                if attempt == 4:
                    raise
                time.sleep(30 * 2 ** attempt)
        if out.shape != (len(part), 24, 11, 2304) or not out.isfinite().all():
            raise ValueError(f"Bad states {tuple(out.shape)}")
        tmp = path.with_suffix(".tmp")
        torch.save(dict(images=[str(r["image"]) for r in part], x=out), tmp)
        tmp.replace(path)
        print(start, "ok", round(time.time() - t, 1), "s", flush=True)


if __name__ == "__main__":
    main()
