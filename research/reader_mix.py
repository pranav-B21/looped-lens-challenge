"""Is it better to keep the plain lens at some visits beside the trained reader? Offline.

    reader_mix.py --fit      # one reader per visit for each family left out; votes in research/data/reader2/mix.pt
    reader_mix.py            # choose a strength for each visit on three families, score it on the fourth

A family is a set of related training kinds, left out together, so a kind is read by a reader that met none of its near
relatives. The strength of the correction at a visit is 0 (the plain lens), 0.5 or 1 (the full reader). The mix is worth
keeping if, on the family it was not chosen on, it scores at least as well as the full reader and its worst kind loses less.
"""
from collections import defaultdict
import itertools
import random
import sys
import time

import torch

from reader_collect import STORE
from reader_fit import Data, features, fit, pick, settings

FAMILIES = dict(
    numbers=("sum", "sum, plain", "chain", "story", "comparing", "units", "code"),
    facts=("fact", "fact, plain", "two-step", "two-step, plain", "user: origin", "user: job", "pairs"),
    themes=("topic", "category", "mood", "scene", "keep in mind", "keep several in mind"),
    languages=("foreign: meaning", "foreign: word", "foreign: language", "order", "tracking"))
READ, STRENGTH = (12, 24, 36, 43, 44, 45, 46, 47), (0.0, 0.5, 1.0)
OUT = STORE.parent / "reader2" / "mix.pt"


@torch.no_grad()
def votes(data, visit, idx, p):
    """[positions, strengths] votes of one visit."""
    out = []
    for part in idx.split(256):
        h, b = data.inputs(part, visit)
        z, shift = data.head.normed(h), features(h, b, p["down"].shape[0] > 2304) @ p["down"] @ p["up"] + p["bias"]
        out.append(torch.stack([data.vote(part, data.head.top(z + a * shift).cpu()) for a in STRENGTH], 1))
    return torch.cat(out)


def collect(rows=24000, cap=120):
    data, s, kept = Data("mps", ("reader", "reader2")), settings("lr=0.003,pull=1"), {}
    assert set(sum(FAMILIES.values(), ())) == {k for k, sp in zip(data.kind, data.split) if sp == "train"}
    for family, out in FAMILIES.items():
        t = time.time()
        train = [i for i, (k, sp) in enumerate(zip(data.kind, data.split)) if sp == "train" and k not in out]
        by = defaultdict(list)
        for i in train:
            by[data.kind[i]].append(i)
        rng, use = random.Random(0), []
        for part in by.values():
            use += rng.sample(part, min(len(part), rows // len(by)))
        groups = pick(data, lambda k, sp: k in out and sp in ("train", "dev"), cap)
        idx = torch.tensor([i for v in groups.values() for i in v])
        got = torch.stack([votes(data, v, idx, fit(data, v, use, s)) for v in READ], 1)
        kept[family] = dict(groups={k: len(v) for k, v in groups.items()}, votes=got)
        print(family, len(use), "training positions", len(idx), "read", round(time.time() - t), "s", flush=True)
        torch.save(kept, OUT)


def rows_of(d):
    start = 0
    for key, n in d["groups"].items():
        if n >= 10:
            yield key, d["votes"][start:start + n]
        start += n


def table(votes):
    """[combinations, positions] passes, for every way to give each visit a strength."""
    combos = torch.tensor(list(itertools.product(range(len(STRENGTH)), repeat=len(READ))))
    one = torch.nn.functional.one_hot(votes.clamp(min=-1) + 1, 13)[..., 1:].to(torch.int8)  # positions, visits, strengths, options
    count = torch.zeros(len(combos), len(votes), 12, dtype=torch.int8)
    for v in range(len(READ)):
        count += one[:, v].permute(1, 0, 2)[combos[:, v]]
    return combos, count[..., 0] > count[..., 1:].max(-1).values


def main():
    if "--fit" in sys.argv:
        return collect()
    kept, rate = torch.load(OUT, weights_only=False), defaultdict(dict)
    for family, d in kept.items():
        for key, v in rows_of(d):
            combos, ok = table(v)
            rate[family][key] = ok.float().mean(1)
    plain, full = 0, len(combos) - 1
    mean = {f: torch.stack(list(r.values())).mean(0) for f, r in rate.items()}
    worst = {f: torch.stack([torch.stack([x - x[plain] for (k, _), x in r.items() if k == kind]).mean(0) for kind in dict.fromkeys(k for k, _ in r)]).min(0).values for f, r in rate.items()}
    name = lambda c: " ".join(f"{v}:{STRENGTH[s]:g}" for v, s in zip(READ, combos[c].tolist()))
    simple = {"plain lens": plain, "full reader": full, "half strength": int((combos == 1).all(1).nonzero()[0])}
    for k in range(1, 6):
        simple[f"plain at the last {k}"] = int((combos == torch.tensor([2] * (8 - k) + [0] * k)).all(1).nonzero()[0])
        simple[f"plain at the first {k}"] = int((combos == torch.tensor([0] * k + [2] * (8 - k))).all(1).nonzero()[0])
    print("mean pass rate over kinds and places, then the worst kind's change from plain, by left-out family")
    print(f"{'':<24}" + "".join(f"{f:>18}" for f in rate) + f"{'all':>18}")
    show = lambda label, picks: print(f"{label:<24}" + "".join(f"{mean[f][picks[f]]:>10.3f} {worst[f][picks[f]]:>+7.3f}" for f in rate) + f"{sum(mean[f][picks[f]] for f in rate) / len(rate):>10.3f} {min(worst[f][picks[f]] for f in rate):>+7.3f}")
    for label, c in simple.items():
        show(label, dict.fromkeys(rate, c))
    for label, value in (("chosen: best mean", lambda fs: sum(mean[f] for f in fs)), ("chosen: no kind < -0.03", lambda fs: sum(mean[f] for f in fs) - 9.0 * sum((-0.03 - worst[f]).clamp(min=0) for f in fs))):
        picks = {f: int(value([g for g in rate if g != f]).argmax()) for f in rate}
        show(label, picks)
        for f, c in picks.items():
            print(f"    for {f}: {name(c)}")
        print("    on all families:", name(int(value(list(rate)).argmax())))
    mixed = [f"{k} {p}: {r[plain]:.2f} -> {r[full]:.2f}" for rs in rate.values() for (k, p), r in rs.items() if r[full] < r[plain] - .03]
    print("full reader loses more than 0.03 at:", "; ".join(mixed))


if __name__ == "__main__":
    main()
