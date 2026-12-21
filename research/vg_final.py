"""Choose vocabulary and rank on validation photos, then fit, compress and save the reader.

``--choose`` only touches training photos. Without it, fits on all 1,500 training photos with
the constants below, scores the held-out photos once, and writes patch-reader.safetensors.
"""
import hashlib
import sys

import torch
from safetensors.torch import save_file

import vg_fit
from vg_data import COLOURS, STORE
from vg_fit import Ridge, dataset, features, score, show, targets

READ = (24, 36, 43, 44, 45, 46, 47)
FLOOR, RANK, LAM = 4, 256, 1.


def cut(f, w, rank):
    """Best rank-r map for these inputs: project the fitted outputs on their top directions."""
    z = (f - f.mean(0)) @ w
    v = torch.linalg.eigh(z.T @ z)[1][:, -rank:]
    return w @ v, v.T


def subset(d, floor):
    keep = torch.tensor([p >= floor and w not in ("light", "dark") for w, p in zip(d["words"], d["photos"])])
    return dict(d, objects=d["objects"][:, :, keep], words=[w for w, k in zip(d["words"], keep) if k]), keep


def full(d, keep, s):
    """Scores over every labelled word, with words outside the vocabulary never chosen."""
    out = torch.full((len(s), 12 + len(keep)), -1e9)
    out[:, :12] = s[:, :12]
    out[:, 12:][:, keep] = s[:, 12:]
    return out


def main():
    torch.set_num_threads(8)
    x, d = dataset()
    tr, te = d["train"].nonzero().flatten(), (~d["train"]).nonzero().flatten()
    if "--choose" in sys.argv:
        inner, val = tr[:-250], tr[-250:]
        mask = torch.zeros(len(x), dtype=torch.bool); mask[val] = True
        f, fv = (features(x[i].flatten(0, 1), 44, "joint") for i in (inner, val))
        for floor in (2, 4, 8, 20):
            s, keep = subset(d, floor)
            w, b = Ridge(f, targets(s).reshape(len(x), 24, -1)[inner].flatten(0, 1)).solve(LAM)
            show(f"floor {floor} words {len(s['words'])}", score(full(d, keep, fv @ w + b), d, mask))
            if floor == FLOOR:
                for rank in (32, 64, 128):
                    a, c = cut(f, w, rank)
                    show(f"  rank {rank}", score(full(d, keep, fv @ a @ c + b), d, mask))
        return
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini", local_files_only=True)
    s, keep = subset(d, FLOOR)
    y = targets(s).reshape(len(x), 24, -1)
    ids = [tok.encode(" " + w, add_special_tokens=False) for w in [*COLOURS, "light", "dark", *s["words"]]]
    if any(len(i) != 1 for i in ids):
        raise ValueError("Every word must be one token")
    out = {"ids": torch.tensor(ids).flatten()}
    const = y[tr].flatten(0, 1).mean(0).expand(len(te) * 24, -1)
    show("constant", score(full(d, keep, const), d, ~d["train"]))
    for v in READ:
        f, ft = (features(x[i].flatten(0, 1), v, "joint") for i in (tr, te))
        w, b = Ridge(f, y[tr].flatten(0, 1)).solve(LAM)
        a, c = cut(f, w, RANK)
        a, c = a.half(), c.half()
        show(f"visit {v}", score(full(d, keep, ft @ a.float() @ c.float() + b), d, ~d["train"]))
        out |= {f"{v}.A": a.contiguous(), f"{v}.B": c.contiguous(), f"{v}.bias": b.contiguous()}
    path = STORE.parent / "patch-reader.safetensors"
    save_file(out, str(path))
    raw = path.read_bytes()
    print("words", len(s["words"]), "bytes", len(raw), "sha256", hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
