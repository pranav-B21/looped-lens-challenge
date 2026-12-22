"""Does the published reader hold up when the same held-out photos are shown larger?

Each held-out photo is sent whole at a long side near 640 and 960, 24 random patches each. Without
``--collect`` only the scoring runs.
"""
import json
import random
import sys
import time

import numpy as np
from PIL import Image
import torch
from safetensors.torch import load_file

import vg_collect
from vg_collect import MODEL, VISITS, collect
from vg_data import COLOURS, STORE, lab, ANCHORS, P
from vg_fit import features, merge
from vg_final import READ

SIDES = (640, 960)


def whole(raw, side):
    im = Image.open(raw).convert("RGB")
    s = side / max(im.size)
    w, h = (max(P, round(n * s / P) * P) for n in im.size)
    return im.resize((w, h), Image.Resampling.LANCZOS), w / im.width, h / im.height


def patch_labels(im, row, sx, sy, places):
    """Colour shares and the names of boxes covering at least half of each chosen patch."""
    x = np.asarray(im)
    cols, out = im.width // P, []
    for i in places:
        px, py = i % cols * P, i // cols * P
        near = ((lab(x[py:py + P, px:px + P])[:, :, None] - ANCHORS) ** 2).sum(-1).argmin(-1)
        share = np.bincount(near.ravel(), minlength=len(COLOURS)) / P ** 2
        names = {n for n, bx, by, bw, bh in row["objects"]
                 if max(0, min((bx + bw) * sx, px + P) - max(bx * sx, px)) * max(0, min((by + bh) * sy, py + P) - max(by * sy, py)) >= P * P / 2}
        out.append((share, names))
    return out


def cases(side):
    for r in json.loads((STORE / "rows.json").read_text()):
        if r["split"] == "heldout":
            im, sx, sy = whole(STORE / "photos" / f"{r['image']}.jpg", side)
            n = im.width // P * (im.height // P)
            yield r, im, sx, sy, sorted(random.Random(r["image"] + side).sample(range(n), 24))


def gather():
    from nnsight import TransformersModel
    from transformers import AutoProcessor
    sys.path.insert(0, str(STORE.parents[2]))
    from runner.lens import visit_address
    proc = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    model = TransformersModel(MODEL)
    addresses = [(v, *visit_address(model.config.text_config, v)) for v in VISITS]
    for side in SIDES:
        path, out, batch = STORE / f"scale-{side}.pt", [], []
        if path.exists():
            continue
        todo = list(cases(side))
        for k, (r, im, _, _, places) in enumerate(todo):
            x = dict(proc(text=proc.image_token, images=[im], return_tensors="pt"))
            at = (x["input_ids"][0] == proc.image_token_id).nonzero().flatten()
            if len(at) != im.width // P * (im.height // P):
                raise ValueError(f"{len(at)} patches for {im.size}")
            batch.append((x, at[places].tolist()))
            if len(batch) == (8 if side < 900 else 4) or k == len(todo) - 1:
                t = time.time()
                out += collect(model, batch, addresses)
                batch = []
                print(side, k + 1, round(time.time() - t, 1), "s", flush=True)
        torch.save(torch.stack(out), path)


def main():
    if "--collect" in sys.argv:
        gather()
    d = torch.load(STORE / "labels.pt", weights_only=True)
    from vg_final import FLOOR, subset
    words = subset(d, FLOOR)[0]["words"]
    index = {w: i for i, w in enumerate(words)}
    w = load_file(str(STORE.parent / "patch-reader-3b35c0b00ffa.safetensors"))
    for side in SIDES:
        x = torch.load(STORE / f"scale-{side}.pt", weights_only=True).flatten(0, 1)
        found = [l for r, im, sx, sy, places in cases(side) for l in patch_labels(im, r, sx, sy, places)]
        y = torch.zeros(len(x), len(words), dtype=torch.bool)
        for i, (_, names) in enumerate(found):
            for n in names:
                for m in (n, n[:-1] if n.endswith("s") else n):
                    if m in index:
                        y[i, index[m]] = True
        c = torch.tensor(np.stack([s for s, _ in found])) >= .25
        const = d["objects"][d["train"]].flatten(0, 1).float().mean(0)
        top = [index[d["words"][i]] for i in const.topk(9).indices if d["words"][i] in index][:7]
        for v in READ:
            s = features(x, v, "joint") @ w[f"{v}.A"].float() @ w[f"{v}.B"].float() + w[f"{v}.bias"]
            hue = s[:, :11].topk(2).indices
            o = y.gather(1, s[:, 12:].topk(7).indices)
            a = y.any(1)
            print(side, v, f"first colour {c.gather(1, hue[:, :1]).float().mean():.3f} colour {c.gather(1, hue).any(1).float().mean():.3f} "
                  f"object {o.any(1)[a].float().mean():.3f} first object {o[a, 0].float().mean():.3f} constant {y[a][:, top].any(1).float().mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
