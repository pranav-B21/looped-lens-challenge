"""Score the plain logit lens on held-out patches, by the same word matching as the reader."""
from pathlib import Path
import sys

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from vg_data import COLOURS
from vg_fit import VISITS, dataset
from vg_final import READ

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "submission"))
import lenses

torch.set_num_threads(8)
x, d = dataset()
te = (~d["train"]).nonzero().flatten()[:80]
u = load_file(str(Path(__file__).resolve().parents[2] / "r4-control/research/data/unembed.safetensors"))
head, norm = u["unembed"][:lenses.VOCABULARY].float().T, u["norm"].float()
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini", local_files_only=True)
words = {w: i for i, w in enumerate(d["words"])}
table = [t.strip().lower() for t in tok.batch_decode([[i] for i in range(lenses.VOCABULARY)])]
lookup = lambda names: torch.tensor([names.get(t, names.get(t[:-1], -1) if t.endswith("s") else -1) for t in table])
own, col = lookup(words), lookup({**{c: i for i, c in enumerate(COLOURS)}, "grey": 9})
y, c = d["objects"][te].flatten(0, 1), d["colours"][te].flatten(0, 1) >= .25
junk = lenses._junk(torch.device("cpu"))
lines = []
for v in READ:
    h = x[te][:, :, VISITS.index(v)].flatten(0, 1).float()
    z = h / (h.square().mean(-1, keepdim=True) + 1e-6).sqrt() * norm
    ids = []
    for part in z.split(128):
        s = part @ head
        s[:, junk] = -1e9
        ids.append(s.topk(10).indices)
    a, b = own[torch.cat(ids)], col[torch.cat(ids)]
    o = ((a >= 0) & y.gather(1, a.clamp_min(0))).any(1)
    k = ((b >= 0) & c.gather(1, b.clamp_min(0))).any(1)
    lines.append(o | k)
    print(v, f"object {o[y.any(1)].float().mean():.3f} colour {k.float().mean():.3f} either {(o | k).float().mean():.3f}", flush=True)
print("mean either", round(torch.stack(lines).float().mean().item(), 3))
