"""Which reader at which visit: the plain lens, the direct reader or the edit through the last layers? Offline.

    exit_mix.py FILE      # FILE: exit_fit.py --out

Every way to give each visit one of the three is scored. The choice is made on three left-out families and read on the
fourth, so a mix is never scored on the family it was picked on. Picks weigh unseen kinds, or unseen and known equally.
"""
import itertools
import sys

import torch

from exit_eval import interval
from reader_fit import Data

AT = {12: ("direct", None), 24: ("plain", "direct", "exit"), 36: ("plain", "direct", "exit"), 42: ("exit", None),
      **{v: ("plain", "direct", "exit") for v in (43, 44, 45, 46, 47)}}


def main():
    kept, data = torch.load(sys.argv[1], weights_only=False), Data("cpu", ("reader", "reader2"))
    combos = list(itertools.product(*AT.values()))
    ok, prompts = {}, {}
    for f, d in kept.items():
        for part, idx in enumerate((d["idx"], d["seen"])):
            count = torch.zeros(len(combos), len(idx), 12, dtype=torch.int8)
            for j, (v, names) in enumerate(AT.items()):
                for n in filter(None, names):
                    one = torch.nn.functional.one_hot(data.vote(idx, d[n][v][part]) + 1, 13)[:, 1:].to(torch.int8)
                    count[torch.tensor([c[j] == n for c in combos])] += one
            ok[f, part] = (count[..., 0] > count[..., 1:].max(-1).values)
            prompts[f, part] = [data.cells[i][0] for i in idx.tolist()]
    rate = {k: v.float().mean(1) for k, v in ok.items()}
    whole = {"plain": combos.index((None, "plain", "plain", None, *["plain"] * 5)), "direct": combos.index(("direct", "direct", "direct", None, *["direct"] * 5)),
             "exit": combos.index((None, "exit", "exit", "exit", *["exit"] * 5)),
             "exit to 42, direct after": combos.index((None, "exit", "exit", "exit", *["direct"] * 5)),
             "exit to 42, plain after": combos.index((None, "exit", "exit", "exit", *["plain"] * 5))}
    picks = {n: dict.fromkeys(kept, c) for n, c in whole.items()}
    for n, w in (("picked: unseen kinds", 0.0), ("picked: unseen and known", 1.0)):
        picks[n] = {f: int(sum(rate[g, 0] + w * rate[g, 1] for g in kept if g != f).argmax()) for f in kept}
    print(f"{'':<27}{'unseen kinds':>13}  by family {' '.join(kept)}   {'known kinds':>12}")
    got = {n: [torch.cat([ok[f, part][p[f]] for f in kept]).float() for part in (0, 1)] for n, p in picks.items()}
    for n, p in picks.items():
        print(f"{n:<27}{got[n][0].mean():>13.3f}   " + " ".join(f"{rate[f, 0][p[f]]:.3f}" for f in kept) + f"   {got[n][1].mean():>12.3f}")
    for part, title in enumerate(("unseen kinds", "known kinds")):
        names = [q for f in kept for q in prompts[f, part]]
        for n in list(whole)[3:] + list(picks)[5:]:
            for b in ("plain", "direct"):
                print(f"  {title}: {n} minus {b}: {{:+.3f}} (95% {{:+.3f}} to {{:+.3f}})".format(*interval(got[n][part] - got[b][part], names)))
    for n in list(picks)[5:]:
        for f, c in picks[n].items():
            print(f"  {n}, read on {f}: " + " ".join(f"{v}:{r or '-'}" for v, r in zip(AT, combos[c])))


if __name__ == "__main__":
    main()
