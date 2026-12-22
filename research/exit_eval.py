"""Score the readers exit_fit.py trained with one family left out. Offline.

    exit_eval.py FILE      # FILE: exit_fit.py --out

Prints pass rates by family, the rule's two intervals (over prompts) and the swap test.
"""
from collections import defaultdict
import sys

import torch

from exit_fit import own_and_other
from reader_fit import Data, passed


def interval(gain, prompts, seed=0):
    by = defaultdict(list)
    for i, q in enumerate(prompts):
        by[q].append(i)
    total = torch.tensor([gain[i].sum().item() for i in by.values()])
    count = torch.tensor([float(len(i)) for i in by.values()])
    draw = torch.randint(len(by), (2000, len(by)), generator=torch.Generator().manual_seed(seed))
    boot = (total[draw].sum(1) / count[draw].sum(1)).sort().values
    return gain.mean().item(), boot[50].item(), boot[1949].item()


def main():
    kept, data = torch.load(sys.argv[1], weights_only=False), Data("cpu", ("reader", "reader2"))
    for part, title in enumerate(("kinds never trained on (the left-out family)", "known kinds, new questions")):
        ok, prompts, places = defaultdict(list), [], []
        print(f"\n{title}\n{'':<12}{'n':>6}" + "".join(f"{n:>9}" for n in ("plain", "direct", "exit")) + "    own / other label on a line: direct, exit")
        for family, d in kept.items():
            idx = d["idx"] if part == 0 else d["seen"]
            now, swap = {}, {}
            for n in ("plain", "direct", "exit"):
                now[n] = passed(torch.stack([data.vote(idx, t[part]) for t in d[n].values()], 1)).float()
                ok[n].append(now[n])
                swap[n] = [own_and_other(data, idx, t[part]) for t in d[n].values()]
            show = lambda n: "/".join(f"{sum(s[q] for s in swap[n]) / len(swap[n]):.3f}" for q in (0, 1))
            print(f"{family:<12}{len(idx):>6}" + "".join(f"{now[n].mean():>9.3f}" for n in now) + f"    {show('direct')}  {show('exit')}")
            prompts += [data.cells[i][0] for i in idx.tolist()]
            places += [(data.kind[i], data.cells[i][1]) for i in idx.tolist()]
        ok = {n: torch.cat(v) for n, v in ok.items()}
        print(f"{'all':<12}{len(prompts):>6}" + "".join(f"{v.mean():>9.3f}" for v in ok.values()))
        for a, b in (("exit", "direct"), ("exit", "plain"), ("direct", "plain")):
            print(f"  {a} minus {b}: {{:+.3f}} (95% {{:+.3f}} to {{:+.3f}})".format(*interval(ok[a] - ok[b], prompts)))
        if part == 0:
            by = defaultdict(list)
            for i, p in enumerate(places):
                by[p].append(i)
            print("  kind and place: plain, direct, exit")
            for (k, p), i in by.items():
                if len(i) >= 10:
                    print(f"    {k:<26}{p:<17}{len(i):>4} " + " ".join(f"{ok[n][i].mean():.2f}" for n in ok))


if __name__ == "__main__":
    main()
