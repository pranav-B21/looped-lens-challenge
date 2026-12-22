"""Fit the mix of direct readers and edits on every training kind, and read it on held-out questions. Offline.

    exit_final.py fit OUT [--wsb]          # --wsb: also the benchmark prompts wsb_split.py allows
    exit_final.py read FILE [FILE ...]     # held-out benchmark quarter and round two's held-out kinds

FILE holds "VISIT.exit.*" or "VISIT.direct.*" tensors. All-direct readers of the same questions are fitted as well.
"""
from collections import defaultdict
import random
import sys
import time

import torch
from safetensors.torch import load_file, save_file

from coda_local import Coda
from exit_eval import interval
from exit_fit import tops
from kinds_score import OURS, STORE as BENCH, Votes
from reader_fit import Data, fit, passed, pick, settings
from reader_mix import READ

MIX = {12: "direct", 24: "exit", 36: "exit", 42: "exit", 43: "exit", 44: "direct", 45: "direct", 46: "exit", 47: "direct"}


def train(out, wsb, rows=24000):
    data, coda, s = Data("mps", ("reader", "reader2") + (("wsb",) if wsb else ())), Coda(), settings("lr=0.003,pull=1")
    by, rng, use = defaultdict(list), random.Random(0), []
    for i, (k, sp) in enumerate(zip(data.kind, data.split)):
        if sp == "train":
            by[k].append(i)
    ours = [k for k in by if not k.startswith("bench: ")]
    for k, part in by.items():
        use += rng.sample(part, min(len(part), rows // len(ours)))
    assert not any(data.split[i] != "train" for i in use)
    print(len(use), "training positions,", sum(data.kind[i].startswith("bench: ") for i in use), "from the benchmark", flush=True)
    made = {}
    for v, route in [(v, "direct") for v in READ] + [(v, "exit") for v, r in MIX.items() if r == "exit"]:
        t = time.time()
        made |= {f"{v}.{route}.{k}": x.cpu().contiguous() for k, x in fit(data, v, use, s, coda=coda if route == "exit" else None).items()}
        print(v, route, round(time.time() - t), "s", flush=True)
    save_file(made, out, {"visits": str(MIX), "wsb": str(wsb)})


def show(title, votes, prompts, kinds, pairs):
    ok = {n: passed(v).float() for n, v in votes.items()}
    print(f"\n{title}: {len(prompts)} positions, {len(set(prompts))} prompts")
    by = defaultdict(list)
    for i, k in enumerate(kinds):
        by[k].append(i)
    print(f"{'':<32}{'n':>5}" + "".join(f"{n[:15]:>16}" for n in ok))
    for k, i in by.items():
        print(f"{k:<32}{len(i):>5}" + "".join(f"{v[i].mean():>16.2f}" for v in ok.values()))
    print(f"{'all positions':<32}{len(prompts):>5}" + "".join(f"{v.mean():>16.3f}" for v in ok.values()))
    print(f"{'mean of kinds':<37}" + "".join(f"{sum(v[i].mean().item() for i in by.values()) / len(by):>16.3f}" for v in ok.values()))
    for a, b in pairs:
        print(f"  {a} minus {b}: {{:+.3f}} (95% {{:+.3f}} to {{:+.3f}})".format(*interval(ok[a] - ok[b], prompts)))


@torch.no_grad()
def read(files):
    from reader_eval import weights
    data, coda = Data("mps", ("wsb", "reader2")), Coda()
    two = {v: p for v, p in weights(BENCH.parent / "reader2" / "reader_v2.safetensors").items()}
    lenses = {"plain": {v: (None, None) for v in OURS}, "reader 2": {v: (p, None) for v, p in two.items()}}
    names = []
    for f in files:
        w, label = {k: x.to("mps") for k, x in load_file(f).items()}, "+bench" if "wsb" in f.rsplit("/", 1)[-1] else ""
        part = lambda v, r: {k: w[f"{v}.{r}.{k}"] for k in ("down", "up", "bias")}
        lenses["mix" + label] = {v: (part(v, r), coda if r == "exit" else None) for v, r in MIX.items()}
        lenses["direct" + label] = {v: (part(v, "direct"), None) for v in READ}
        names += ["mix" + label, "direct" + label]
    pairs = [(n, b) for n in names for b in ("reader 2", "plain")] + ([("mix+bench", "mix"), ("mix+bench", "direct+bench")] if len(files) > 1 else [])
    old = torch.load(BENCH / "votes.pt", weights_only=False)
    where = {tuple(c): i for i, c in enumerate(old["cells"])}
    for split, title in (("bench", "held-out quarter of the benchmark"), ("heldout", "round two's held-out kinds")):
        idx = torch.tensor([i for i, sp in enumerate(data.split) if sp == split])
        cells = [data.cells[i] for i in idx.tolist()]
        table = Votes(cells).table if split == "bench" else lambda t: data.vote(idx, t)
        votes = {n: torch.stack([table(tops(data, v, idx, p, c)) for v, (p, c) in by.items()], 1) for n, by in lenses.items()}
        extra = pairs
        if split == "bench":
            votes["prismane v10"] = torch.stack([t[[where[c] for c in cells]] for t in old["votes"]["prismane v10"].values()], 1)
            assert (votes["plain"] == torch.stack([old["votes"]["plain"][v][[where[c] for c in cells]] for v in OURS], 1)).float().mean() > .999
            extra = pairs + [(n, "prismane v10") for n in names if n.startswith("mix")]
        show(title, votes, [q for q, _ in cells], [data.kind[i] for i in idx.tolist()], extra)
        if split == "bench":
            print("  gold/wrong lines by visit: " + " | ".join(f"{n} " + " ".join(f"{v}:{(votes[n][:, j] == 0).float().mean():.2f}/{(votes[n][:, j] > 0).float().mean():.2f}" for j, v in enumerate(lenses[n])) for n in lenses if n.startswith(("mix", "plain"))))


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        train(sys.argv[2], "--wsb" in sys.argv)
    else:
        read(sys.argv[2:])
