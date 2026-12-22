"""The entry's own code on the new test pictures: agreement with the fit, and a sheet to look at."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from vg_data import STORE, P
from vg_fit import BLOCKS
from wide import READ, picture, places

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "submission"))
import lenses

rows = {str(r["image"]): r for r in json.loads((STORE / "wide.json").read_text())}
x, names = [], []
for f in sorted((STORE / "wide").glob("*.pt")):
    d = torch.load(f, weights_only=True)
    for n, s in zip(d["images"], d["x"]):
        if rows[n]["split"] == "test":
            x.append(s), names.append(n)
new = load_file(str(STORE.parent / lenses.CHECKPOINT))
old = load_file(str(STORE.parent / "patch-reader-3b35c0b00ffa.safetensors"))
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini", local_files_only=True)
calls = []
lenses.fetch = lambda *a: calls.append(a) or new
parts = {}
for f in STORE.glob("part-*.pt"):
    parts |= torch.load(f, weights_only=True)


def direct(s, v):
    f = torch.cat([s[READ.index(v)][None], s[7:7 + BLOCKS.get(v, 4)]]).float()
    f = (f / (f.square().mean(-1, keepdim=True) + 1e-6).sqrt()).flatten() / f.numel() ** .5
    y = f @ parts[f"{v}.A"].float() @ parts[f"{v}.B"].float() + parts[f"{v}.bias"]
    o = (y[12:] - parts[f"{v}.base"]) * parts[f"{v}.scale"]
    return parts["ids"][[*y[:11].topk(2).indices.tolist(), 11 if y[11] > 0 else 12, *(o.topk(7).indices + 13).tolist()]]


same = sets = n = 0
for s in x[::3]:
    for i in range(0, 24, 5):
        for v in READ:
            got = lenses.patch_lens(None, s[i, READ.index(v)], s[i, 7:7 + BLOCKS.get(v, 4)], v)
            assert got.shape == (10,) and len(set(got.tolist())) == 10
            want = direct(s[i], v)
            same += torch.equal(got, want); sets += set(got.tolist()) == set(want.tolist()); n += 1
gate = max(s[:, 7].float().square().mean(-1).sqrt().max().item() for s in x)
print("identical lines", same, "same ten words", sets, "of", n, "fetches", len(calls), "largest patch size", round(gate, 3), "(gate 0.5)")

photos = [k for k, n_ in enumerate(names) if n_[0] != "g"][:15]
draws = [k for k, n_ in enumerate(names) if n_[0] == "g"][:5]
sheet = Image.new("RGB", (5 * 380, 4 * 400), "white")
for c, k in enumerate(photos + draws):
    r = rows[names[k]]
    im = picture(r)[0].copy()
    i = 11
    p, cols = places(r, im)[i], im.width // P
    ImageDraw.Draw(im).rectangle((p % cols * P, p // cols * P, p % cols * P + P, p // cols * P + P), outline="red", width=4)
    im.thumbnail((370, 300))
    X, Y = c % 5 * 380, c // 5 * 400
    sheet.paste(im, (X, Y))
    text = []
    for name, w in (("old", old), ("new", new)):
        lenses._weights = w
        t = [tok.decode([j]).strip() for j in lenses.patch_lens(None, x[k][i, 3], x[k][i, 7:11], 44).tolist()]
        text.append(f"{name}: {' '.join(t[:3])}\n   {' '.join(t[3:])}")
    ImageDraw.Draw(sheet).text((X, Y + 302), "\n".join(text), fill="black", font_size=14)
sheet.save(STORE / "sheet2.png")
