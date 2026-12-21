"""Score lenses by question kind on the collected panel. Offline.

    .venv/bin/python research/kinds_score.py            # table, and research/data/wsb/scores.json

A line votes for the option its best-ranked naming token names; a prompt passes at a read position
when the gold has strictly more votes than every other option (score.py's rule).
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from kinds_collect import RUNS, STORE, VISITS, blocks_at
from score import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "submission"))
import lenses

OURS = (24, 36, 43, 44, 45, 46, 47)
DROPOUT = (24, 27, 29, 36, 42, 43, 44, 45, 46, 47)
PRISM = (12, 24, 29, 43, 44, 45, 46, 47)


def load():
    parts = [torch.load(f, weights_only=False) for f in sorted((STORE / "states").glob("*.pt"))]
    cells = [c for p in parts for c in p["cells"]]
    return cells, *(torch.cat([p[k] for p in parts]) for k in ("x", "first", "tops"))


class Head:
    """The model's norm and unembedding, from the public checkpoint, with our fixed junk filter."""

    def __init__(self, dev):
        w = load_file(str(STORE.parent / "unembed.safetensors"))
        self.norm, self.w = w["norm"].float().to(dev), w["unembed"].float().to(dev)
        self.junk = torch.zeros(len(self.w), dtype=torch.bool, device=dev)
        self.junk[lenses._junk(torch.device("cpu")).to(dev)] = True
        self.junk[lenses.VOCABULARY:] = True

    def normed(self, h):
        return h * (h.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * self.norm

    def top(self, z):
        return (z @ self.w.T).masked_fill(self.junk, -1e9).topk(10).indices


def unit(x):
    return x / (x.square().mean(-1, keepdim=True) + 1e-6).sqrt()


def prism(w, head, h, blocks, visit):
    """prismane16's v10: a gate mixes low-rank corrections of [state, blocks]; the held map replaces one."""
    p = {k: w[f"{visit}.{k}"].to(h.device) for k in ("gate", "gate_bias", "down", "up", "bias")}
    p = {k: v.float() for k, v in p.items()}
    need = p["down"].shape[1] // 2304
    u = torch.cat([unit(h)[:, None], unit(blocks[:, 1:])], 1)[:, :need].flatten(1)
    g = (unit(h) @ p["gate"] + p["gate_bias"]).softmax(-1)
    shift = torch.einsum("nk,knd->nd", g, torch.stack([u @ a @ b + c for a, b, c in zip(p["down"], p["up"], p["bias"])]))
    if f"{visit}.held_gate" in w:
        k = int(w[f"{visit}.held_gate"])
        d, up, c = (w[f"{visit}.held_{n}"].to(h.device).float() for n in ("down", "up", "bias"))
        shift = shift + g[:, k:k + 1] * (unit(h) @ d @ up + c - (u @ p["down"][k] @ p["up"][k] + p["bias"][k]))
    return head.normed(h) + shift


def lines(x, first, tops):
    """{lens: {visit: ids [n, 10]}}"""
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    head = Head(dev)
    prisms, chat = (load_file(str(STORE / "weights" / f"{f}.safetensors")) for f in ("lens_p2_v10", "chat_v1"))
    out = defaultdict(dict)
    for i, v in enumerate(VISITS):
        made = defaultdict(list)
        for s in range(0, len(x), 256):
            part = {u: x[s:s + 256, j].float().to(dev) for j, u in enumerate(VISITS)}
            h, b = part[v], blocks_at(part, first[s:s + 256].float().to(dev), v)
            made["plain"].append(head.top(head.normed(h)).cpu())
            if v in PRISM:
                made["prismane v10"].append(head.top(prism(prisms, head, h, b, v)).cpu())
            if f"A{v}.U" in chat:
                a, bb, c = (chat[f"A{v}.{k}"].float().to(dev) for k in "UVc")
                y = unit(h)
                made["dropout chat"].append(head.top(head.normed(y + y @ a @ bb + c)).cpu())
        for k, t in made.items():
            out[k][v] = torch.cat(t)
    junk = head.junk.cpu()
    for j, (v, route, name) in enumerate(RUNS):
        ids = tops[:, j]
        keep = (~junk[ids]).long().argsort(dim=1, descending=True, stable=True)[:, :10]
        label = "no edit" if name is None else "edit" if name[0] == "X" else "edit 2"
        out[f"{label}, {route}"][v] = ids.gather(1, keep)
    for a in ("no edit", "edit"):  # visits inside the last block have one route only
        out[f"{a}, block"] |= {v: t for v, t in out[f"{a}, coda"].items() if v >= 42}
    out["edit 2, block"] |= {v: t for v, t in out["edit 2, coda"].items() if v >= 42}
    return out


class Votes:
    def __init__(self, cells):
        self.rows = {r["id"]: r for r in map(json.loads, open(STORE / "panel.jsonl"))}
        self.cells, self.word = cells, {}
        self.tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini", local_files_only=True)
        self.options = [{norm(f): i for i, o in reversed(list(enumerate([self.rows[c]["gold"], *self.rows[c]["wrong"]]))) for f in o} for c, _ in cells]

    def text(self, i):
        if i not in self.word:
            self.word[i] = norm(self.tok.decode([i]))
        return self.word[i]

    def table(self, ids):
        """The option each line votes for: 0 is the gold, -1 is none."""
        return torch.tensor([next((o[t] for t in map(self.text, line) if t in o), -1) for line, o in zip(ids.tolist(), self.options)])


def passed(votes):
    """votes [n, visits] -> bool [n]"""
    count = torch.stack([(votes == k).sum(1) for k in range(5)], 1)
    return count[:, 0] > count[:, 1:].max(1).values


def main():
    cells, x, first, tops = load()
    vote = Votes(cells)
    got = {name: {v: vote.table(t) for v, t in by.items()} for name, by in lines(x, first, tops).items()}
    groups = defaultdict(list)
    for i, (c, place) in enumerate(cells):
        groups[vote.rows[c]["kind"], place].append(i)
    lists = {"plain": OURS, "prismane v10": PRISM, "dropout chat": tuple(got["dropout chat"])}
    ok = {n: passed(torch.stack([by[v] for v in lists.get(n, sorted(by))], 1)) for n, by in got.items()}
    names = list(ok)
    print(f"{len(cells)} cells\n{'kind':<27}{'read at':<17}{'n':>4} " + " ".join(f"{n[:13]:>13}" for n in names))
    result = []
    for (kind, place), idx in groups.items():
        if len(idx) < 10:
            continue
        r = {n: ok[n][idx].float().mean().item() for n in names}
        result.append(dict(kind=kind, place=place, n=len(idx), **r))
        print(f"{kind:<27}{place:<17}{len(idx):>4} " + " ".join(f"{r[n]:>13.2f}" for n in names))
    print(f"{'mean of rows':<48} " + " ".join(f"{sum(r[n] for r in result) / len(result):>13.2f}" for n in names))
    print("\nshare of lines voting for the gold, by visit (all cells)")
    for n, by in got.items():
        print(f"{n:<16}" + " ".join(f"{v}:{(t == 0).float().mean():.2f}" for v, t in sorted(by.items())))
    (STORE / "scores.json").write_text(json.dumps(result, indent=1))
    torch.save(dict(cells=cells, votes=got, ok=ok), STORE / "votes.pt")


if __name__ == "__main__":
    main()
