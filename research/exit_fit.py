"""Train an edit of the state that the model's own last layers then read, and compare it with the direct reader. Offline.

    exit_fit.py --try "name:lr=0.001,pull=0.1" ... [--visits 24,45] [--families facts]   # settings, on a left-out family
    exit_fit.py --families numbers,facts,themes,languages --out FILE "SETTINGS"          # every visit; exit_eval reads FILE

Same questions, labels, loss and left-out families as reader_mix.py, so the two kinds of reader differ only in the route.
"""
import argparse
from collections import defaultdict
import random
import time

import torch

from coda_local import Coda
from kinds_score import OURS
from reader_fit import Data, changed, features, fit, passed, pick, settings
from reader_mix import FAMILIES, READ

VISITS = (24, 36, 42, 43, 44, 45, 46, 47)


def split(data, family, rows, cap):
    """Training positions without the family, evenly over kinds, and the family's positions to read (as reader_mix.collect)."""
    out, by, rng, use = FAMILIES[family], defaultdict(list), random.Random(0), []
    for i, (k, sp) in enumerate(zip(data.kind, data.split)):
        if sp == "train" and k not in out:
            by[k].append(i)
    for part in by.values():
        use += rng.sample(part, min(len(part), rows // len(by)))
    groups = pick(data, lambda k, sp: k in out and sp in ("train", "dev"), cap)
    return use, groups


@torch.no_grad()
def tops(data, visit, idx, p, coda):
    """Ten words a position. p None with a coda is the unedited state through the last layers."""
    out = []
    for part in idx.split(256):
        h, b = data.inputs(part, visit, bool(coda))
        if coda:
            z = data.head.normed(coda(h if p is None else changed(h, p), b, visit))
        else:
            z = data.head.normed(h)
            if p is not None:
                z = z + features(h, b, p["down"].shape[0] > 2304) @ p["down"] @ p["up"] + p["bias"]
        out.append(data.head.top(z).cpu())
    return torch.cat(out)


def own_and_other(data, idx, top):
    """Share of lines holding the position's own label, and that of another prompt of its kind (the swap test).

    A reader that learned a fixed list scores the same on both.
    """
    by, rng = defaultdict(list), random.Random(0)
    for j, i in enumerate(idx.tolist()):
        by[data.kind[i], data.cells[i][1]].append(j)
    other = list(range(len(idx)))
    label = lambda j: data.rows[data.cells[idx[j]][0]]["gold"]
    for part in by.values():
        for j in part:
            unlike = [q for q in part if label(q) != label(j)]
            other[j] = rng.choice(unlike) if unlike else -1
    has = lambda j, k: bool(set(data.tokens(label(k))) & set(top[j].tolist()))
    pairs = [(has(j, j), has(j, k)) for j, k in enumerate(other) if k >= 0]
    return tuple(sum(p[q] for p in pairs) / len(pairs) for q in (0, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("settings", nargs="?", default="")
    parser.add_argument("--try", nargs="*", dest="tries")
    parser.add_argument("--visits", default=",".join(map(str, VISITS)))
    parser.add_argument("--families", default=",".join(FAMILIES))
    parser.add_argument("--rows", type=int, default=24000)
    parser.add_argument("--cap", type=int, default=120)
    parser.add_argument("--direct", action="store_true", help="fit the direct reader as well (in --try)")
    parser.add_argument("--out")
    args = parser.parse_args()
    visits = [int(v) for v in args.visits.split(",")]
    data, coda = Data("mps", ("reader", "reader2")), Coda()
    print("loaded", flush=True)
    kept = {}
    for family in args.families.split(","):
        use, groups = split(data, family, args.rows, args.cap)
        idx = torch.tensor([i for v in groups.values() for i in v])
        seen = pick(data, lambda k, sp: k not in FAMILIES[family] and sp == "dev", 60)
        seen = torch.tensor([i for v in seen.values() for i in v])
        if args.tries is not None:
            plans = [(n, settings("lr=0.003,pull=1," + t), coda) for n, _, t in (x.partition(":") for x in args.tries)]
            plans += [("direct", settings("lr=0.003,pull=1"), None)] if args.direct else []
            for v in visits:
                line = lambda n, top, seen_top, s: print(f"{family} visit {v} {n:<12} new kinds: gold {(data.vote(idx, top) == 0).float().mean():.3f} wrong {(data.vote(idx, top) > 0).float().mean():.3f}"
                    f" own/other label {'/'.join(f'{q:.3f}' for q in own_and_other(data, idx, top))} | known kinds, new questions: gold {(data.vote(seen, seen_top) == 0).float().mean():.3f} wrong {(data.vote(seen, seen_top) > 0).float().mean():.3f} | {s:.0f} s", flush=True)
                line("plain", tops(data, v, idx, None, None), tops(data, v, seen, None, None), 0)
                for n, s, route in plans:
                    t = time.time()
                    p = fit(data, v, use, s, coda=route)
                    line(n, tops(data, v, idx, p, route), tops(data, v, seen, p, route), time.time() - t)
        else:
            plans = {"exit": (visits, settings("lr=0.003,pull=1," + args.settings), coda), "direct": (READ, settings("lr=0.003,pull=1"), None)}
            got = kept[family] = dict(groups={k: len(v) for k, v in groups.items()}, idx=idx, seen=seen, settings=plans["exit"][1])
            for name, (at, s, route) in plans.items():
                t, part = time.time(), {}
                for v in at:
                    p = fit(data, v, use, s, coda=route)
                    part[v] = tuple(tops(data, v, i, p, route) for i in (idx, seen))
                got[name] = part
                print(family, name, round(time.time() - t), "s", flush=True)
            got["plain"] = {v: tuple(tops(data, v, i, None, None) for i in (idx, seen)) for v in OURS}
            torch.save(kept, args.out)


if __name__ == "__main__":
    main()
