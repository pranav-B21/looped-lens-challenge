"""Offline scoring of visual_pilot.py caches. Decode each patch independently."""
import json
import sys
from pathlib import Path
from statistics import mean

from safetensors.torch import load_file
import torch
from transformers import AutoTokenizer

from score import norm, passes, votes_of
from visual_pilot import DATA, MODEL_ID, PALETTE, ROOT, VISITS, fixtures

sys.path.insert(0, str(ROOT / "submission"))
import lenses

REFERENCE = ("solid", "mosaic")
TEST = ("vertical", "horizontal")
BASE = (24, 36, 43, 44, 45, 46, 47)


def load_cases():
    rows = []
    for group, i, _, labels, _ in fixtures():
        key = f"{group}-{i}"
        item = torch.load(DATA / f"{key}.pt", weights_only=True)
        if item["key"] != key or item["labels"] != labels or tuple(item["states"]) != VISITS:
            raise ValueError(f"Unexpected metadata in {key}")
        for j, label in enumerate(labels):
            rows.append(dict(group=group, id=f"{key}-{j}", image=key, intermediate=label,
                             options=list(PALETTE) if group != "shape" else ["circle","square","triangle","diamond"],
                             states={v:x[j] for v,x in item["states"].items()}, check=item["check"][j]))
    return rows


def select(rows, groups):
    return [r for r in rows if r["group"] in groups]


def states(rows, visit):
    return torch.stack([r["states"][visit] for r in rows]).float()


def unit(x):
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


class Head:
    """Local copy of the public checkpoint's norm and head, only for offline research."""
    def __init__(self):
        w = load_file(str(ROOT / "research/data/unembed.safetensors"))
        self.weight = w["unembed"][:lenses.VOCABULARY].float()
        self.gain = w["norm"].float()
        self.junk = lenses._junk(torch.device("cpu"))
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
        self.words = {}

    def logits(self, x):
        h = (unit(x) * self.gain).bfloat16().float()
        return (h @ self.weight.T).bfloat16().float()

    def decode(self, logits):
        scores = logits.clone()
        scores[:, self.junk] = -torch.inf
        ids = scores.topk(10).indices.tolist()
        for i in {t for row in ids for t in row} - self.words.keys():
            self.words[i] = self.tokenizer.decode([i])
        return [[self.words[t] for t in row] for row in ids]

    def check(self, rows):
        ids = self.logits(states(rows, 44)[:, 0]).topk(10).indices.tolist()
        overlap = mean(len(set(a) & set(r["check"].tolist())) / 10 for a, r in zip(ids, rows, strict=True))
        if overlap < .9:
            raise ValueError(f"Check local projection before scoring, top ten overlap {overlap:.3f}")
        return overlap


def metrics(rows, decoded):
    """Score ranked words against fixed options only after decoding."""
    if not rows or not decoded or any(len(lines) != len(rows) for lines in decoded.values()):
        raise ValueError("missing inputs or readouts")
    hits, first, correct, wrong, passed = [], [], 0, 0, []
    pairs = {}
    for j, r in enumerate(rows):
        lines = [dict(layer=v, tokens=lines[j]) for v, lines in decoded.items()]
        target = r["intermediate"]
        for line in lines:
            words = list(map(norm, line["tokens"][:10]))
            hits.append(norm(target) in words)
            first.append(bool(words) and words[0] == norm(target))
        votes = votes_of(r, lines)
        correct += list(votes.values()).count(target)
        wrong += sum(word != target for word in votes.values())
        passed.append(passes(r, votes))
        if "image" in r:
            pairs.setdefault(r["image"], []).append(passed[-1])
    return dict(n=len(rows), top1=mean(first), top10=mean(hits), correct=correct, wrong=wrong,
                abstain=len(hits)-correct-wrong, passed=sum(passed),
                all_patches=sum(map(all, pairs.values())), images=len(pairs))


def report(name, results):
    path = Path(__file__).parent / "data" / (name + ".json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(results, indent=2) + "\n")
    print(path)


def main():
    rows = load_cases()
    head = Head()
    overlap = head.check(rows)
    print(f"Raw visit 44 top ten overlap with NDIF {overlap:.3f}")
    result = dict(overlap=overlap)
    for groups in (TEST, ("solid",), ("mosaic",), ("prefix",), ("shape",)):
        subset = select(rows, groups)
        decoded = {v:head.decode(head.logits(states(subset, v)[:, 0])) for v in VISITS}
        by_visit = {v:metrics(subset, {v:decoded[v]}) for v in VISITS}
        base = metrics(subset, {v:decoded[v] for v in BASE})
        result["+".join(groups)] = dict(baseline=base, visits=by_visit)
        print(groups, base, {v:s["passed"] for v,s in by_visit.items()}, flush=True)
    report("visual-baseline", result)


if __name__ == "__main__":
    main()
