"""Choose CC BY 2.0 Visual Genome photos and label their 40-pixel patches.

``python research/vg_data.py`` writes research/data/vg/rows.json and downloads the photos.
Photos used in earlier rounds are excluded. The last HELDOUT photos are never trained on.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import random
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image
import requests

STORE = Path(__file__).resolve().parent / "data" / "vg"
TRAIN, HELDOUT, PER_PHOTO = 1500, 200, 24
W, H, P = 400, 360, 40
COLOURS = {"red": (200, 30, 35), "orange": (240, 135, 30), "yellow": (240, 215, 50), "green": (50, 130, 50),
           "blue": (50, 95, 190), "purple": (120, 50, 150), "pink": (240, 150, 180), "brown": (115, 75, 40),
           "black": (20, 20, 20), "gray": (128, 128, 128), "white": (245, 245, 245)}


def lab(rgb):
    x = np.asarray(rgb, dtype=np.float32) / 255
    x = np.where(x > .04045, ((x + .055) / 1.055) ** 2.4, x / 12.92)
    x = x @ np.array([[.4124, .2126, .0193], [.3576, .7152, .1192], [.1805, .0722, .9505]], np.float32)
    x = x / np.array([.9505, 1, 1.089], np.float32)
    f = np.where(x > .008856, np.cbrt(x), 7.787 * x + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


ANCHORS = lab(np.array(list(COLOURS.values())))


def crop(raw):
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    s = max(W / im.width, H / im.height)
    size = max(W, round(im.width * s)), max(H, round(im.height * s))
    left, top = (size[0] - W) // 2, (size[1] - H) // 2
    return im.resize(size, Image.Resampling.LANCZOS).crop((left, top, left + W, top + H)), s, left, top


def colour_labels(image):
    """Share of each colour, and mean lightness, on each of the 90 patches in row order."""
    x = lab(np.asarray(image))
    near = ((x[:, :, None] - ANCHORS) ** 2).sum(-1).argmin(-1)
    cut = lambda a: a.reshape(H // P, P, W // P, P).transpose(0, 2, 1, 3).reshape(-1, P * P)
    return np.stack([(cut(near) == i).mean(1) for i in range(len(COLOURS))], 1), cut(x[..., 0]).mean(1)


def object_labels(row, s, left, top):
    """Names of the boxes that cover at least half of each patch."""
    names = [set() for _ in range(90)]
    for name, x, y, w, h in row["objects"]:
        x0, y0, x1, y1 = x * s - left, y * s - top, (x + w) * s - left, (y + h) * s - top
        for i in range(90):
            px, py = i % 10 * P, i // 10 * P
            if max(0, min(x1, px + P) - max(x0, px)) * max(0, min(y1, py + P) - max(y0, py)) >= P * P / 2:
                names[i].add(name)
    return names


def used():
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root / "r6-accuracy/research")]
    from r6_confirm import photos, select
    return {int(r["image"]) for r in photos()} | {int(r["image"]) for r in select()[1]}


def load(name):
    with ZipFile(STORE / f"{name}.json.zip") as z:
        return json.loads(z.read(z.namelist()[0]))


def main():
    licences = {}
    with ZipFile(STORE / "annotations_trainval2017.zip") as z:
        for split in ("train", "val"):
            for im in json.loads(z.read(f"annotations/instances_{split}2017.json"))["images"]:
                licences[im["id"]] = im["license"]
    seen = used()
    pool = [r for r in load("image_data") if licences.get(r["coco_id"]) == 4 and r["coco_id"] not in seen]
    random.Random(1221).shuffle(pool)
    objects = {r["image_id"]: r["objects"] for r in load("objects")}
    rows = []
    for r in pool:
        boxes = [(n.strip().lower(), o["x"], o["y"], o["w"], o["h"]) for o in objects[r["image_id"]] for n in o["names"]]
        if len(boxes) >= 5:
            rows.append(dict(image=r["image_id"], coco=r["coco_id"], url=r["url"], objects=boxes))
        if len(rows) == int((TRAIN + HELDOUT) * 1.03):
            break
    (STORE / "photos").mkdir(exist_ok=True)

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
        ok = list(ex.map(get, rows))
    rows = [r for r, k in zip(rows, ok) if k][:TRAIN + HELDOUT]
    rng = random.Random(7)
    for i, r in enumerate(rows):
        r["split"] = "train" if i < TRAIN else "heldout"
        r["patches"] = sorted(rng.sample(range(90), PER_PHOTO))
    (STORE / "rows.json").write_text(json.dumps(rows))
    print(Counter(r["split"] for r in rows), "failed", ok.count(False), "eligible", len(pool))


if __name__ == "__main__":
    main()
