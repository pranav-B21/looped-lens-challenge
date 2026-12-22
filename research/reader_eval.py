"""Read a fitted reader (reader_fit.py --final) against the plain lens. Offline.

    reader_eval.py WEIGHTS dev|heldout|bench [SETS]      # SETS: reader (default), reader2 or reader,reader2

dev: new questions of the training kinds. heldout: whole kinds the reader never saw. bench: the WorkspaceBench panel,
single-prompt states, measure only, with prismane16's v10 beside it. The plain lens reads our seven visits, the reader
the visits it was fitted on. A win is a position the reader passes and the plain lens does not; the interval is over prompts.
"""
from collections import defaultdict
import json
import sys

import torch
from safetensors import safe_open

from kinds_score import OURS, PRISM, STORE as BENCH, Votes, blocks_at, load
from reader_collect import VISITS
from reader_fit import Data, features, passed, pick, read


def weights(path):
    with safe_open(path, "pt") as f:
        w, meta = {k: f.get_tensor(k) for k in f.keys()}, f.metadata()
    return {v: {k: w[f"{v}.{k}"].to("mps") for k in ("down", "up", "bias")} for v in json.loads(meta["visits"])}


@torch.no_grad()
def bench(head, w):
    cells, x, first, _ = load()
    vote, out = Votes(cells), {}
    for v, p in w.items():
        top = []
        for s in range(0, len(x), 256):
            part = {u: x[s:s + 256, j].float().to("mps") for j, u in enumerate(VISITS)}
            b = blocks_at(part, first[s:s + 256].float().to("mps"), v)[:, 1:]
            top.append(head.top(head.normed(part[v]) + features(part[v], b, p["down"].shape[0] > 2304) @ p["down"] @ p["up"] + p["bias"]).cpu())
        out[v] = vote.table(torch.cat(top))
    old = torch.load(BENCH / "votes.pt", weights_only=False)
    assert old["cells"] == cells
    names = {"plain": torch.stack([old["votes"]["plain"][v] for v in OURS], 1), "reader": torch.stack([out[v] for v in w], 1),
             "prismane v10": torch.stack([old["votes"]["prismane v10"][v] for v in PRISM], 1)}
    groups = defaultdict(list)
    for i, (c, place) in enumerate(cells):
        groups[vote.rows[c]["kind"], place].append(i)
    return cells, names, groups


def main():
    path, part = sys.argv[1:3]
    w, data = weights(path), None
    if part == "bench":
        from kinds_score import Head
        cells, votes, groups = bench(Head("mps"), w)
    else:
        data = Data("mps", (sys.argv[3] if len(sys.argv) > 3 else "reader").split(","))
        picked = pick(data, lambda k, s: s == part, 200 if part == "dev" else None)
        order = torch.tensor([i for v in picked.values() for i in v])
        cells, start, groups = [data.cells[i] for i in order.tolist()], 0, {}
        for k, v in picked.items():
            groups[k] = list(range(start, start := start + len(v)))
        votes = {"plain": torch.stack([read(data, v, order, None) for v in OURS], 1),
                 "reader": torch.stack([read(data, v, order, w[v]) for v in w], 1)}
    ok = {n: passed(v) for n, v in votes.items()}
    names = list(ok)
    print(f"{path} {part}: {len(cells)} positions; reader visits {list(w)}\n{'kind':<30}{'read at':<17}{'n':>4} " + " ".join(f"{n:>13}" for n in names) + "   wins losses   wrong lines a visit")
    rows = []
    for (kind, place), idx in groups.items():
        if len(idx) < 10:
            continue
        r = [ok[n][idx].float().mean().item() for n in names]
        rows.append(r)
        a, b = ok["plain"][idx], ok["reader"][idx]
        print(f"{kind:<30}{place:<17}{len(idx):>4} " + " ".join(f"{q:>13.2f}" for q in r) + f"   {(b & ~a).sum():>4} {(a & ~b).sum():>6}   " + " ".join(f"{(votes[n][idx] > 0).float().mean():.2f}" for n in names))
    print(f"{'mean of rows':<52}" + " ".join(f"{sum(r[j] for r in rows) / len(rows):>13.3f}" for j in range(len(names))))
    gain, by = (ok["reader"].float() - ok["plain"].float()), defaultdict(list)
    for i, (q, _) in enumerate(cells):
        by[q].append(i)
    total = torch.tensor([gain[i].sum().item() for i in by.values()])
    count = torch.tensor([float(len(i)) for i in by.values()])
    g = torch.Generator().manual_seed(0)
    draw = torch.randint(len(by), (2000, len(by)), generator=g)
    boot = (total[draw].sum(1) / count[draw].sum(1)).sort().values
    print(f"all positions: plain {ok['plain'].float().mean():.3f}, reader {ok['reader'].float().mean():.3f}, gain {gain.mean():+.3f} (95% {boot[50]:+.3f} to {boot[1949]:+.3f})")
    if part == "heldout":
        lost = {k: gain[[i for (kind, _), v in groups.items() if kind == k for i in v]].mean().item() for k in dict.fromkeys(k for k, _ in groups)}
        print("gain by kind, all its positions: " + "  ".join(f"{k} {g:+.3f}" for k, g in lost.items()))
        print("RULE", "met" if boot[50] > 0 and min(lost.values()) >= -0.03 else "not met", "(interval above zero, no kind below -0.03)")
    print("gold / wrong lines by visit: " + "  ".join(f"{v}: {(votes['reader'][:, j] == 0).float().mean():.2f}/{(votes['reader'][:, j] > 0).float().mean():.2f}" for j, v in enumerate(w)))


if __name__ == "__main__":
    main()
