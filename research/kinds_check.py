"""Check the rebuilt Dropout lens and test the kinds that could stand in for dataset C. Offline."""
from collections import defaultdict
from math import comb

import torch
from safetensors.torch import load_file

from kinds_collect import STORE, VISITS
from kinds_score import DROPOUT, OURS, PRISM, Head, Votes, load, passed, unit

cells, x, first, tops = load()
saved = torch.load(STORE / "votes.pt", weights_only=False)
got, ok = saved["votes"], saved["ok"]
vote = Votes(cells)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
head, w = Head(dev), load_file(str(STORE / "weights" / "exit_v10.safetensors"))
for name in ("X", "NX", "P", "NP"):
    row = {}
    for i, v in enumerate(VISITS):
        if f"{name}{v}.U" not in w:
            continue
        a, b, c = (w[f"{name}{v}.{k}"].to(dev) for k in "UVc")
        ids = torch.cat([head.top(head.normed(u + u @ a @ b + c)).cpu() for u in (unit(p.float().to(dev)) for p in x[:, i].split(256))])
        row[v] = vote.table(ids)
    got[f"{name} direct"] = row
    print(f"{name} decoded directly ", " ".join(f"{v}:{(t == 0).float().mean():.2f}" for v, t in row.items()))
print("edit + last layers    ", " ".join(f"{v}:{(t == 0).float().mean():.2f}" for v, t in sorted(got['edit, coda'].items())))
print("plain                 ", " ".join(f"{v}:{(t == 0).float().mean():.2f}" for v, t in sorted(got['plain'].items())))
# the likely Dropout entry: chat maps on the reply mark, edits elsewhere
place = [p for _, p in cells]
mark = torch.tensor([p == "reply mark" for p in place])
vs = sorted(got["dropout chat"])
for route in ("edit, coda", "edit, block", "edit 2, coda"):
    ok[f"mixed ({route})"] = torch.where(mark, ok["dropout chat"], ok[route])
direct = passed(torch.stack([got["X direct"][v] for v in sorted(got["X direct"])], 1))
ok["X direct"] = direct
groups = defaultdict(list)
for i, (c, p) in enumerate(cells):
    groups[vote.rows[c]["kind"], p].append(i)


def sign(a, b):
    """Two-sided sign test on the prompts where a and b differ."""
    up, down = int((a & ~b).sum()), int((~a & b).sum())
    n = up + down
    return up, down, min(1.0, 2 * sum(comb(n, k) for k in range(max(up, down), n + 1)) / 2 ** n) if n else 1.0


print("\nrows where an edited-state reader beats BOTH others (sign test, before any correction for 44 rows x 6 readers)")
readers = ["edit, coda", "edit, block", "edit 2, coda", "edit 2, block", "dropout chat", "X direct"]
for (kind, p), idx in groups.items():
    if len(idx) < 10:
        continue
    for r in readers:
        a, b, c = ok[r][idx], ok["plain"][idx], ok["prismane v10"][idx]
        s, t = sign(a, b), sign(a, c)
        if a.float().mean() > max(b.float().mean(), c.float().mean()) + .05:
            print(f"{kind:<26}{p:<16}n={len(idx):<4}{r:<14} {a.float().mean():.2f} | plain {b.float().mean():.2f} +{s[0]}/-{s[1]} p={s[2]:.3f} | prismane {c.float().mean():.2f} +{t[0]}/-{t[1]} p={t[2]:.3f}")
print("\nrows closest to C's fingerprint: plain .25, prismane .26 (both must stay low)")
near = sorted((max(abs(ok['plain'][i].float().mean() - .25), abs(ok['prismane v10'][i].float().mean() - .26)).item(), k, i) for k, i in groups.items() if len(i) >= 10)
for d, k, i in near[:9]:
    print(f"{d:.2f} {k[0]:<26}{k[1]:<16}n={len(i):<4}" + " ".join(f"{r}={ok[r][i].float().mean():.2f}" for r in ["plain", "prismane v10", *readers]))
# how broad reading compares with ours, each prompt once at its best-known contest-like place
print("\nplain vs prismane v10, all rows:", sign(ok["prismane v10"], ok["plain"])[:2])
hit = lambda n: torch.stack(list(got[n].values()), 1).eq(0).any(1).float()
print("any line right: ", {n: round(hit(n).mean().item(), 3) for n in ["plain", "prismane v10", "edit, coda", "X direct"]})
