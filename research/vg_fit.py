"""Fit linear patch readers and score them line by line on photos never used in training.

A line holds two colours, light or dark, and seven object words. The ridge penalty is chosen on
250 training photos. The 200 held-out photos are scored once per reader. Constant lines (the
commonest words, whatever the state) are the baseline a reader has to beat.
"""
from collections import Counter
import json
import sys

import numpy as np
import torch

from vg_data import COLOURS, STORE, colour_labels, crop, object_labels

VISITS = (24, 29, 36, 40, 42, 43, 44, 45, 46, 47)
BLOCKS = {24: 2, 29: 2, 36: 2, 40: 3, 42: 3}  # four at 43 to 47
MIN_PHOTOS = 2
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def merge(words):
    """Plural to singular when the singular is also a label."""
    return {w: w[:-1] if w.endswith("s") and w[:-1] in words else w for w in words}


def dataset():
    path = STORE / "labels.pt"
    files = sorted((STORE / "states").glob("*.pt"))
    parts = [torch.load(f, weights_only=True) for f in files]
    images = [i for p in parts for i in p["images"]]
    x = torch.cat([p["x"] for p in parts])
    rows = {r["image"]: r for r in json.loads((STORE / "rows.json").read_text())}
    if path.exists() and (d := torch.load(path, weights_only=True))["images"] == images:
        return x, d
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(6) as ex:
        made = list(ex.map(label_one, [rows[i] for i in images], chunksize=20))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini", local_files_only=True)
    single = lambda w: len(tok.encode(" " + w, add_special_tokens=False)) == 1
    train = [rows[i]["split"] == "train" for i in images]
    raw = Counter(w for (_, _, o), t in zip(made, train) if t for w in set().union(*o))
    to = merge(set(raw))
    count = Counter(w for (_, _, o), t in zip(made, train) if t for w in {to.get(w, w) for w in set().union(*o)})
    words = sorted(w for w, n in count.items() if n >= MIN_PHOTOS and w.isalpha() and w not in COLOURS and single(w))
    index = {w: i for i, w in enumerate(words)}
    y = torch.zeros(len(images), 24, len(words), dtype=torch.bool)
    for a, (_, _, o) in enumerate(made):
        for b, names in enumerate(o):
            for w in names:
                if (k := index.get(to.get(w, w))) is not None:
                    y[a, b, k] = True
    d = dict(images=images, words=words, photos=[count[w] for w in words], objects=y, train=torch.tensor(train),
             colours=torch.tensor(np.stack([m[0] for m in made])).float(),
             light=torch.tensor(np.stack([m[1] for m in made])).float())
    torch.save(d, path)
    return x, d


def label_one(row):
    im, s, l, t = crop((STORE / "photos" / f"{row['image']}.jpg").read_bytes())
    c, light = colour_labels(im)
    o = object_labels(row, s, l, t)
    p = row["patches"]
    return c[p], light[p], [o[i] for i in p]


def features(x, visit, kind):
    """x: [n, 14, d]. Each vector is divided by its own RMS."""
    h, b = x[:, VISITS.index(visit)], x[:, 10:]
    f = {"h": h[:, None], "block0": b[:, :1], "h+block0": torch.stack([h, b[:, 0]], 1),
         "joint": torch.cat([h[:, None], b[:, :BLOCKS.get(visit, 4)]], 1)}[kind].float()
    return (f / (f.square().mean(-1, keepdim=True) + 1e-6).sqrt()).flatten(1) / f[0].numel() ** .5


class Ridge:
    def __init__(self, f, y):
        self.mu, self.my, self.n = f.mean(0), y.mean(0), len(f)
        f = f - self.mu
        self.gram, self.cross = f.T @ f, f.T @ (y - self.my)

    def solve(self, lam):
        eye = lam * self.gram.diagonal().mean() * torch.eye(len(self.gram))
        w = torch.cholesky_solve(self.cross, torch.linalg.cholesky(self.gram + eye))
        return w, self.my - self.mu @ w


def targets(d):
    return torch.cat([d["colours"], (d["light"][..., None] / 50 - 1), d["objects"].float()], -1).flatten(0, 1)


def score(s, d, mask):
    """Per-line results for scores [n, 11 + 1 + words]."""
    colours, y = d["colours"][mask].flatten(0, 1), d["objects"][mask].flatten(0, 1)
    c = colours.gather(1, s[:, :11].topk(2).indices) >= .25
    labelled = y.any(1)
    o = y.gather(1, s[:, 12:].topk(7).indices)
    return dict(colour_first=c[:, 0], colour_any=c.any(1), object_any=o.any(1)[labelled],
                line_any=c.any(1) | o.any(1), objects_right=o.float().mean(1)[labelled], object_first=o[:, 0][labelled])


def show(name, r):
    print(f"{name:<22}" + " ".join(f"{k} {v.float().mean():.3f}" for k, v in r.items()), flush=True)


def main():
    torch.set_num_threads(8)
    x, d = dataset()
    test = ~d["train"]
    tr = d["train"].nonzero().flatten()
    inner, val = tr[:-250], tr[-250:]
    Y = targets(d).reshape(len(x), 24, -1)
    print("photos", len(x), "words", len(d["words"]), "patches with an object",
          round(d["objects"][test].any(-1).float().mean().item(), 3))
    const = Y[tr].flatten(0, 1).mean(0).expand(int(test.sum()) * 24, -1)
    show("constant line", score(const, d, test))
    for visit, kind in [tuple(a.split(":")) for a in sys.argv[1:]] or [("24", "block0")]:
        visit = int(visit)
        f = lambda i: features(x[i].flatten(0, 1), visit, kind)
        fit, fv = Ridge(f(inner), Y[inner].flatten(0, 1)), f(val)
        vm = torch.zeros(len(x), dtype=torch.bool); vm[val] = True
        best = max((.01, .1, 1.), key=lambda l: (lambda w, b: sum(
            float(score(fv @ w + b, d, vm)[k].float().mean()) for k in ("colour_first", "object_any")))(*fit.solve(l)))
        w, b = fit.solve(best)
        show(f"{visit} {kind} lam {best}", score(f(test.nonzero().flatten()) @ w + b, d, test))


if __name__ == "__main__":
    main()
