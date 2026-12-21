"""Refit the patch reader on human-like colours and exact outlines, and test how specific its lines are.

Truth for objects is COCO's panoptic outlines only: a word is right if its outline covers a quarter
of the patch. ``swapped`` scores the same lines against a patch of another photo, so the gap to it
is what the state contributed.
"""
from concurrent.futures import ProcessPoolExecutor
import io
import json
import sys

import numpy as np
from PIL import Image
import torch
from safetensors.torch import load_file

from patch_labels import NAMES, outline_words, outlines, shares
from vg_data import COLOURS, H, STORE, W, crop
from vg_fit import Ridge, dataset, features

FLOOR = 4


def one(row):
    raw = (STORE / "photos" / f"{row['image']}.jpg").read_bytes()
    im, s, l, t = crop(raw)
    w, h = Image.open(io.BytesIO(raw)).size
    m = outlines(row["coco"], (max(W, round(w * s)), max(H, round(h * s))), (l, t, l + W, t + H))
    return shares(np.asarray(im), row["patches"], 10), outline_words(m, row["patches"], 10)


def labels(d):
    path = STORE / "labels2.pt"
    if path.exists():
        return torch.load(path, weights_only=True)
    rows = {r["image"]: r for r in json.loads((STORE / "rows.json").read_text())}
    with ProcessPoolExecutor(6) as ex:
        made = list(ex.map(one, [rows[i] for i in d["images"]], chunksize=50))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini", local_files_only=True)
    single = lambda w: len(tok.encode(" " + w, add_special_tokens=False)) == 1
    keep = [i for i, (w, p) in enumerate(zip(d["words"], d["photos"])) if p >= FLOOR and w not in ("light", "dark")]
    words = [d["words"][i] for i in keep]
    words += sorted({w for _, o in made for s in o for w in s if single(w)} - set(words) - set(COLOURS))
    index = {w: i for i, w in enumerate(words)}
    exact = torch.zeros(len(made), 24, len(words), dtype=torch.bool)
    for a, (_, o) in enumerate(made):
        for b, names in enumerate(o):
            for w in names:
                if w in index:
                    exact[a, b, index[w]] = True
    boxes = torch.zeros_like(exact)
    boxes[..., :len(keep)] = d["objects"][..., keep]
    out = dict(words=words, exact=exact, boxes=boxes, colours=torch.tensor(np.stack([c for c, _ in made])).float())
    torch.save(out, path)
    return out


def rank(s, base, power):
    """Scores as lift over how common each word is; power 0 is the plain ranking."""
    return (s - base) / (base * (1 - base)).clamp_min(1e-6).sqrt() ** power


def report(name, s, e, mask):
    c, o = e["colours"][mask].flatten(0, 1), e["exact"][mask].flatten(0, 1)
    lines_c, lines_o = s[:, :11].topk(2).indices, s[:, 12:].topk(7).indices
    has = o.any(1)
    roll = torch.arange(len(s)).roll(24 * 7)  # the lines of a photo seven places away
    first = c.gather(1, lines_c[:, :1]).squeeze(1)
    hit = lambda i: o.gather(1, i)[has]
    kinds = len(set(lines_o[:, 0].tolist()))
    top = c.argmax(1)
    vivid = torch.tensor([n not in ("gray", "black", "white") for n in NAMES])[top] & (c.max(1).values >= .5)
    print(f"{name:<26} colour1 {(first >= .25).float().mean():.3f} vivid {(lines_c[vivid] == top[vivid, None]).any(1).float().mean():.3f} | object {hit(lines_o).any(1).float().mean():.3f} "
          f"swapped {hit(lines_o[roll]).any(1).float().mean():.3f} first {hit(lines_o[:, :1]).float().mean():.3f} top3 {hit(lines_o[:, :3]).any(1).float().mean():.3f} kinds {kinds}", flush=True)


def main():
    torch.set_num_threads(8)
    x, d = dataset()
    e = labels(d)
    tr, te = d["train"].nonzero().flatten(), ~d["train"]
    inner, val = tr[:-250], tr[-250:]
    vm = torch.zeros(len(x), dtype=torch.bool); vm[val] = True
    print("words", len(e["words"]), "with outline", round(e["exact"][te].any(-1).float().mean().item(), 3),
          "colours", dict(zip(NAMES, (e["colours"][te] >= .25).float().mean((0, 1)).numpy().round(2).tolist())))
    f, fv = (features(x[i].flatten(0, 1), 44, "joint") for i in (inner, val))
    tone = (d["light"][..., None] / 50 - 1)
    for name, y in (("boxes", e["boxes"]), ("boxes+outlines", e["boxes"] | e["exact"]), ("outlines x2 + boxes", None)):
        y = e["exact"].float() + .5 * (e["boxes"] & ~e["exact"]).float() if y is None else y.float()
        Y = torch.cat([e["colours"], tone, y], -1)[inner].flatten(0, 1)
        w, b = Ridge(f, Y).solve(1.)
        s, base = fv @ w + b, Y.mean(0)
        for p in (0, .5, 1.) if name != "boxes" else (0,):
            r = rank(s, base.clamp(1e-3, .999), p)
            report(f"{name} power {p}", r, e, vm)
    w = load_file(str(STORE.parent / "patch-reader-3b35c0b00ffa.safetensors"))
    old = features(x[val].flatten(0, 1), 44, "joint") @ w["44.A"].float() @ w["44.B"].float() + w["44.bias"]
    full = torch.full((len(old), 12 + len(e["words"])), -1e9); full[:, :old.shape[1]] = old
    report("submitted (saw these)", full, e, vm)


if __name__ == "__main__":
    main()
