"""Patch labels a person would agree with: named colours by hue, and COCO panoptic outlines.

Replaces the nearest-anchor colours of vg_data, which called every dull pixel gray.
"""
from functools import lru_cache
import io
import json
from zipfile import ZipFile

import numpy as np
from PIL import Image

from vg_data import COLOURS, STORE, P, lab

NAMES = list(COLOURS)
# COCO's panoptic classes to single words. Classes that name nothing visible in one word are left out.
WORDS = {"tennis racket": "racket", "baseball bat": "bat", "baseball glove": "glove", "sports ball": "ball", "wine glass": "glass",
         "hot dog": "sausage", "potted plant": "plant", "dining table": "table", "cell phone": "phone", "teddy bear": "bear",
         "hair drier": "dryer", "traffic light": "signal", "fire hydrant": "hydrant", "stop sign": "sign", "parking meter": "meter",
         "door-stuff": "door", "floor-wood": "floor", "mirror-stuff": "mirror", "playingfield": "field", "wall-brick": "wall",
         "wall-stone": "wall", "wall-tile": "wall", "wall-wood": "wall", "water-other": "water", "window-blind": "window",
         "window-other": "window", "tree-merged": "tree", "fence-merged": "fence", "ceiling-merged": "ceiling",
         "sky-other-merged": "sky", "cabinet-merged": "cabinet", "table-merged": "table", "floor-other-merged": "floor",
         "pavement-merged": "pavement", "mountain-merged": "mountain", "grass-merged": "grass", "dirt-merged": "dirt",
         "paper-merged": "paper", "food-other-merged": "food", "building-other-merged": "building", "rock-merged": "rock",
         "wall-other-merged": "wall", "rug-merged": "rug"}


def colour_ids(rgb):
    """Index into NAMES per pixel: gray only when there is hardly any hue."""
    x = lab(rgb)
    L, a, b = x[..., 0], x[..., 1], x[..., 2]
    chroma, hue = np.hypot(a, b), np.degrees(np.arctan2(b, a)) % 360
    out = np.select([hue < 20, hue < 48, hue < 75, hue < 105, hue < 195, hue < 298, hue < 330],
                    [NAMES.index(n) for n in ("red", "red", "orange", "yellow", "green", "blue", "purple")], NAMES.index("red"))
    pick = lambda mask, name: np.where(mask, NAMES.index(name), out)
    out = pick((L > 60) & ((hue < 40) | (hue >= 325)), "pink")
    out = pick((L < 58) & (hue >= 48) & (hue < 88) | (L < 48) & (hue >= 35) & (hue < 48) & (chroma < 45), "brown")
    out = pick((L < 45) & (hue >= 88) & (hue < 105), "green")
    dull = chroma < np.where(L > 80, 9, 11)
    out = np.where(dull, np.select([L < 25, L > 82], [NAMES.index("black"), NAMES.index("white")], NAMES.index("gray")), out)
    return np.where(L < 13, NAMES.index("black"), out)


def shares(rgb, places, cols):
    ids = colour_ids(rgb)
    return np.stack([np.bincount(ids[i // cols * P:i // cols * P + P, i % cols * P:i % cols * P + P].ravel(), minlength=len(NAMES)) / P ** 2
                     for i in places])


@lru_cache(None)
def _panoptic(split):
    d = json.loads((STORE / "pan" / f"panoptic_{split}2017.json").read_text())
    names = {c["id"]: WORDS.get(c["name"], c["name"]) for c in d["categories"]}
    return {a["image_id"]: (a["file_name"], {s["id"]: names[s["category_id"]] for s in a["segments_info"]}) for a in d["annotations"]}


@lru_cache(None)
def _zip(split):
    return ZipFile(STORE / "pan" / f"panoptic_{split}2017.zip")


def outlines(coco, size, box=None):
    """{word: mask} at ``size``; ``box`` crops the resized map first, as vg_data.crop does."""
    split = "train" if coco in _panoptic("train") else "val"
    file, names = _panoptic(split)[coco]
    im = Image.open(io.BytesIO(_zip(split).read(f"panoptic_{split}2017/{file}"))).convert("RGB").resize(size, Image.Resampling.NEAREST)
    if box:
        im = im.crop(box)
    x = np.asarray(im).astype(np.int64)
    x = x[..., 0] + 256 * x[..., 1] + 65536 * x[..., 2]
    masks = {}
    for i, w in names.items():
        m = x == i
        if m.any():
            masks[w] = masks.get(w, False) | m
    return masks


def outline_words(masks, places, cols, least=.25):
    cut = lambda m, i: m[i // cols * P:i // cols * P + P, i % cols * P:i % cols * P + P].mean()
    return [{w for w, m in masks.items() if cut(m, i) >= least} for i in places]
