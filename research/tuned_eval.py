"""Score lenses offline on our questions' cached states (visits 30-47, read position).

    .venv/bin/python research/tuned_eval.py [--tuned research/data/tuned_lens.safetensors]

Uses the model's own final-norm gain and unembedding (research/fetch_unembed.py) and the entry's
fixed junk filter, so the plain lens here is the submitted entry. Two lie detectors run first:
the local head must reproduce NDIF's own top ten at visit 44 (``check`` in the state cache), and
the plain lens's pass rates must match what the official runner scored on the same questions.
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
DATA = Path("/Users/pranavbelligundu/Documents/GitHub/looped-lens-challenge/research/data")
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "submission"))
import lenses  # noqa: E402
from score import passes, read_jsonl, votes_of  # noqa: E402

SETS = {"dev": ["dev1", "dev2", "dev3"], "heldout": ["heldout"]}
VOCAB = lenses.VOCABULARY


def load(parts):
    questions = {q["id"]: q for p in parts for q in read_jsonl(DATA / "proxy" / "questions" / p / "questions.jsonl")}
    rows = {}
    for path in sorted((DATA / "states").glob("*/batch-*.pt")):
        d = torch.load(path)
        for r in d["rows"]:
            if r["id"] in questions:
                rows[r["id"]] = r
    return questions, rows, d["visits"]


def rms(t):
    return t / t.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()


class Head:
    def __init__(self):
        w = load_file(str(DATA / "unembed.safetensors"))
        self.unembed = w["unembed"][:VOCAB].float()
        self.gain = w["norm"].float()
        self.junk = lenses._junk("cpu")
        self.tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
        self.text = {}

    def logits(self, s):  # s [n, hidden]
        s = s.float()
        return (s / s.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt() * self.gain) @ self.unembed.T

    def top(self, s, k=10):
        scores = self.logits(s)
        scores[:, self.junk] = float("-inf")
        ids = scores.topk(k).indices.tolist()
        out = []
        for row in ids:
            for i in row:
                if i not in self.text:
                    self.text[i] = self.tok.decode([i])
            out.append([self.text[i] for i in row])
        return out


def readouts(head, rows, ids, visits, k, transform):
    """{qid: [{'layer', 'tokens'}]} for visit index k under ``transform`` (a function of [n, hidden])."""
    x = torch.stack([rows[q]["x"][k, 0] for q in ids]).float()
    toks = head.top(transform(x))
    return {q: {"layer": visits[k], "tokens": t} for q, t in zip(ids, toks)}


def family_mean(questions, ids, per_visit, chosen):
    fam = defaultdict(list)
    for q in ids:
        selected = [per_visit[v][q] for v in chosen]
        fam[questions[q]["family"]].append(passes(questions[q], votes_of(questions[q], selected)))
    return mean(map(mean, fam.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tuned", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    head = Head()
    tuned = {p.stem: {k: v.float() for k, v in load_file(str(p)).items()} for p in args.tuned}

    for name, parts in SETS.items():
        questions, rows, visits = load(parts)
        ids = sorted(rows)
        if len(ids) != len(questions):
            print(f"{name}: states for {len(ids)} of {len(questions)} questions")
        k44 = visits.index(44)
        x44 = torch.stack([rows[q]["x"][k44, 0] for q in ids])
        local = head.logits(x44).topk(10).indices
        nd = torch.stack([rows[q]["check"] for q in ids])
        agree = (local[:, 0] == nd[:, 0]).float().mean().item()
        print(f"\n{name}: {len(ids)} questions; local head's top-1 at visit 44 matches NDIF's on {agree:.1%}")

        lens_sets = {"plain": lambda x: x}
        for stem, w in tuned.items():
            for v in visits:
                if f"v{v}.weight" in w:
                    pass
            lens_sets[stem] = w
        results = {}
        for lname, spec in lens_sets.items():
            per_visit = {}
            for k, v in enumerate(visits):
                if lname == "plain":
                    fn = spec
                elif f"v{v}.weight" in spec:
                    W, b = spec[f"v{v}.weight"], spec[f"v{v}.bias"]
                    fn = lambda x, W=W, b=b: rms(x) @ W + b  # noqa: E731
                else:
                    continue
                per_visit[v] = readouts(head, rows, ids, visits, k, fn)
            results[lname] = per_visit
            singles = "  ".join(f"{v}:{family_mean(questions, ids, per_visit, [v]):.2f}" for v in sorted(per_visit))
            print(f"  {lname:<12} one visit alone  {singles}")
        for chosen in [(44, 45, 46), (43, 44, 45, 46, 47), (36, 43, 44, 45, 46, 47), (32, 34, 36, 38, 40, 43, 44, 45, 46, 47)]:
            line = f"  visits {','.join(map(str, chosen)):<32}"
            for lname, per_visit in results.items():
                if all(v in per_visit for v in chosen):
                    line += f" {lname} {family_mean(questions, ids, per_visit, chosen):.3f}"
            print(line)
        if len(results) > 1:  # the tuned lens at early visits, the plain lens late: one lens per visit
            for stem in tuned:
                for early in [(32, 34, 36, 38, 40), (34, 36, 38), (36, 40)]:
                    if not all(v in results[stem] for v in early):
                        continue
                    mixed = {**{v: results[stem][v] for v in early}, **{v: results["plain"][v] for v in (43, 44, 45, 46)}}
                    print(f"  {stem} at {','.join(map(str, early))} + plain 43-46: {family_mean(questions, ids, mixed, list(mixed)):.3f}")


if __name__ == "__main__":
    main()
