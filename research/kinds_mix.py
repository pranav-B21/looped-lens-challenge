"""Score the likeliest Dropout lens: early visits run through the last layers, late visits decoded directly. Offline."""
from collections import defaultdict
from math import comb

import torch
from safetensors.torch import load_file

from kinds_collect import STORE, VISITS
from kinds_score import Head, Votes, load, passed, unit

cells, x, _, _ = load()
saved = torch.load(STORE / "votes.pt", weights_only=False)
got, ok = saved["votes"], saved["ok"]
vote = Votes(cells)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
head, w = Head(dev), load_file(str(STORE / "weights" / "exit_v10.safetensors"))
late = {}
for v in range(42, 48):
    a, b, c = (w[f"X{v}.{k}"].to(dev) for k in "UVc")
    late[v] = vote.table(torch.cat([head.top(head.normed(u + u @ a @ b + c)).cpu() for u in (unit(p.float().to(dev)) for p in x[:, VISITS.index(v)].split(256))]))
mark = torch.tensor([p == "reply mark" for _, p in cells])
mixes = {}
for route in ("coda", "block"):
    early = {v: got[f"edit, {route}"][v] for v in (24, 27, 29, 36)}
    exit42 = {42: got["edit, coda"][42]}
    mixes[f"mix {route}"] = {**early, **exit42, **{v: late[v] for v in range(43, 48)}}
    mixes[f"mix {route}, v4-like"] = {**{v: early[v] for v in (24, 27, 29, 36)}, **{v: late[v] for v in range(43, 48)}}
for n, by in mixes.items():
    ok[n] = passed(torch.stack(list(by.values()), 1))
    ok[n + " +chat"] = torch.where(mark, ok["dropout chat"], ok[n])


def sign(a, b):
    up, down = int((a & ~b).sum()), int((~a & b).sum())
    n = up + down
    return up, down, min(1.0, 2 * sum(comb(n, k) for k in range(max(up, down), n + 1)) / 2 ** n) if n else 1.0


groups = defaultdict(list)
for i, (c, p) in enumerate(cells):
    groups[vote.rows[c]["kind"], p].append(i)
groups = {k: i for k, i in groups.items() if len(i) >= 10}
new = [n for n in ok if n.startswith("mix")]
print(f"{'kind':<27}{'read at':<17}{'n':>4} {'plain':>6}{'prism':>6} " + " ".join(f"{n[4:]:>16}" for n in new))
for (k, p), i in groups.items():
    print(f"{k:<27}{p:<17}{len(i):>4} {ok['plain'][i].float().mean():>6.2f}{ok['prismane v10'][i].float().mean():>6.2f} " + " ".join(f"{ok[n][i].float().mean():>16.2f}" for n in new))
print(f"{'mean of rows':<48} " + " ".join(f"{n}={sum(ok[n][i].float().mean().item() for i in groups.values()) / len(groups):.2f}" for n in ["plain", "prismane v10", *new]))
readers = [n for n in ok if n.startswith("mix") or "edit" in n and "no edit" not in n or n == "dropout chat"]
tests = []
for key, i in groups.items():
    for n in readers:
        s, t = sign(ok[n][i], ok["plain"][i]), sign(ok[n][i], ok["prismane v10"][i])
        if s[0] > s[1] and t[0] > t[1]:
            tests.append((max(s[2], t[2]), key, n, s, t))
tests.sort(key=lambda t: t[0])
print(f"\nbest cases for 'only Dropout wins' ({len(groups)} rows x {len(readers)} readers = {len(groups) * len(readers)} tries); p is the weaker of the two tests")
for p, key, n, s, t in tests[:8]:
    print(f"p={p:.3f}  x{len(groups)} rows={min(1, p * len(groups)):.2f}  {key[0]}, {key[1]}  {n}  vs plain +{s[0]}/-{s[1]}  vs prismane +{t[0]}/-{t[1]}")
