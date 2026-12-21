"""The entry's code against the fitted reader on held-out photos, with a local checkpoint."""
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

from vg_data import COLOURS, STORE
from vg_fit import BLOCKS, VISITS, dataset, features
from vg_final import FLOOR, READ, subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "submission"))
import lenses

calls = []
w = load_file(str(STORE.parent / "patch-reader.safetensors"))
lenses.fetch = lambda *a: calls.append(a) or w
x, d = dataset()
d, _ = subset(d, FLOOR)
te = (~d["train"]).nonzero().flatten()[:40]
same = n = hits = 0
y, c = d["objects"][te].flatten(0, 1), d["colours"][te].flatten(0, 1) >= .25
for v in READ:
    z = x[te].flatten(0, 1)
    s = features(z, v, "joint") @ w[f"{v}.A"].float() @ w[f"{v}.B"].float() + w[f"{v}.bias"]
    for i in range(len(z)):
        got = lenses.patch_lens(None, z[i, VISITS.index(v)], z[i, 10:10 + BLOCKS.get(v, 4)], v)
        want = w["ids"][[*s[i, :11].topk(2).indices.tolist(), 11 if s[i, 11] > 0 else 12, *(s[i, 12:].topk(7).indices + 13).tolist()]]
        same += torch.equal(got, want); n += 1
        assert got.shape == (10,) and len(set(got.tolist())) == 10
        rows = [w["ids"].tolist().index(t) for t in got.tolist()]
        hits += bool(c[i, rows[:2]].any() or y[i, [r - 13 for r in rows[3:]]].any())
print("identical lines", same, "of", n, "fetches", len(calls), "lines with a true word", round(hits / n, 3))
plain = []
lenses.logit_lens = lambda *a: plain.append(1)
for size in (0, 2, 4):
    lenses.patch_lens(None, torch.ones(2304), torch.ones(size, 2304), 24)
print("text-sized states sent to the plain lens", len(plain), "of 3")
