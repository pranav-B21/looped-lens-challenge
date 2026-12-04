"""Score the J-lens (research/jlens_fit.py) against the logit lens and v8, locally, on saved states.

    .venv/bin/python research/jlens_eval.py --J research/data/jlens/J-P24-T64.pt

Uses the states already collected at visits 30-47 (research/data/states/, the inputs of those visits
at the read position and at the last "?") and the model's own final norm and unembedding
(research/data/unembed.safetensors). No NDIF time.

The J-lens reads the **input** of visit v, which is the output of visit v-1, except for visits 6,
18 and 30, whose input is the output of visit 5 (the prelude's output: passes 2 and 3 restart from
it). So input v uses J[v-1], or J[5] for v in {6, 18, 30}.

Pass rates by exact match, mean over families, on held-out families (never trained on by any of our
lenses), dev chat and dev plain, as in research/qmark_lens.py.
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from answer_lens import HERE, MODEL_ID, VOCAB, lenses, load_states, pass_rate, votes

POSITIONS = {"read": 0, "q": 1}


def j_index(visit):
    return 5 if visit in (6, 18, 30) else visit - 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--J", type=Path, default=HERE / "data" / "jlens" / "J-P24-T64.pt")
    parser.add_argument("--out", type=Path, default=None, help="where to write the results as JSON")
    args = parser.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    head = load_file(str(HERE / "data" / "unembed.safetensors"))
    unembed, gain = head["unembed"][:VOCAB].float().to(device), head["norm"].float().to(device)
    junk = torch.tensor(lenses.junk_ids(tokenizer, VOCAB))
    J = torch.load(args.J)["J"]
    v8 = {k.split(".")[-1]: v.float().to(device) for k, v in load_file(str(HERE / "data" / "publish" / "answer_lens_v3.safetensors")).items()}

    def jsonl(path):
        return {q["id"]: q for q in map(json.loads, open(path))}

    held_q = jsonl(HERE / "data" / "broad" / "heldout.jsonl")
    dev_q = jsonl(HERE / "data" / "dev" / "questions.jsonl")
    held_rows, visits = load_states(HERE / "data" / "states" / "heldout", held_q)
    dev_rows, _ = load_states(HERE / "data" / "states" / "dev", dev_q)
    splits = {
        "held-out": (held_rows, held_q),
        "dev chat": ([r for r in dev_rows if dev_q[r["id"]]["style"] == "chat"], dev_q),
        "dev plain": ([r for r in dev_rows if dev_q[r["id"]]["style"] == "plain"], dev_q),
    }
    print(f"held-out {len(splits['held-out'][0])}, dev chat {len(splits['dev chat'][0])}, dev plain {len(splits['dev plain'][0])}; visits {visits[0]}-{visits[-1]}", flush=True)

    def logits_of(s):
        s = s / s.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt() * gain
        return (s @ unembed.T).cpu().index_fill(1, junk, float("-inf"))

    cache = {}
    tables = {}  # (pos, split) -> {(visit, lens): votes}
    golds, fams = {}, {}
    for split, (rows, qs) in splits.items():
        ids = [r["id"] for r in rows]
        golds[split] = torch.tensor([qs[i]["options"].index(qs[i]["intermediate"]) for i in ids])
        fams[split] = [qs[i]["family"] for i in ids]
        for pname, pos in POSITIONS.items():
            X = torch.stack([r["x"][:, pos] for r in rows]).float().to(device)  # [N, visits, hidden]
            table = {}
            with torch.no_grad():
                for k, visit in enumerate(visits):
                    h = X[:, k]
                    table[(visit, "L")] = votes(logits_of(h).topk(10).indices, qs, ids, tokenizer, cache)
                    Jv = J[j_index(visit)].float().to(device)
                    table[(visit, "J")] = votes(logits_of(h @ Jv.T).topk(10).indices, qs, ids, tokenizer, cache)
                    if visit == 46:
                        t = h + (h @ v8["U"]) @ v8["V"].T + v8["b"]
                        table[(46, "T")] = votes(logits_of(t).topk(10).indices, qs, ids, tokenizer, cache)
            tables[(pname, split)] = table

    def score(pname, design):
        return {s: pass_rate(tables[(pname, s)], design, golds[s], fams[s]) for s in splits}

    results = {}
    print(f"\nsingle visits, one readout alone ({' / '.join(splits)}):")
    print(f"{'visit':>5}  {'pos':<4}  {'logit lens':>22}  {'J-lens':>22}")
    for visit in visits:
        for pname in POSITIONS:
            r = {lens: score(pname, [(visit, lens)]) for lens in ("L", "J")}
            results[f"{pname} {visit} alone"] = {lens: {s: r[lens][s][0] for s in splits} for lens in r}
            fmt = lambda x: " / ".join(f"{x[s][0]:.2f}" for s in splits)
            print(f"{visit:>5}  {pname:<4}  {fmt(r['L']):>22}  {fmt(r['J']):>22}", flush=True)

    late = [36, 43, 44, 45, 46, 47]
    mid = [34, 36, 38, 39, 40]
    designs = {
        "v8 (L 36,43-45,47 + T46)": [(v, "T" if v == 46 else "L") for v in late],
        "logit 36,43-47": [(v, "L") for v in late],
        "J 36,43-47": [(v, "J") for v in late],
        "J 34,36,38,39,40": [(v, "J") for v in mid],
        "logit 34,36,38,39,40": [(v, "L") for v in mid],
        "J 34,36,38-40 + v8's late": [(v, "J") for v in (34, 38, 39, 40)] + [(v, "T" if v == 46 else "L") for v in late],
        "J 30-41 (10 of them: 31-40)": [(v, "J") for v in range(31, 41)],
        "J 38-47": [(v, "J") for v in range(38, 48)],
        "v8 with J at 36": [(v, "J" if v == 36 else ("T" if v == 46 else "L")) for v in late],
    }
    print(f"\n{'design':<32} {'pos':<4} " + " ".join(f"{s:>9}" for s in splits) + f" {'mean':>6}")
    for label, d in designs.items():
        for pname in POSITIONS:
            r = score(pname, d)
            mean = sum(r[s][0] for s in splits) / len(splits)
            results[f"{pname} {label}"] = {s: r[s][0] for s in splits}
            print(f"{label:<32} {pname:<4} " + " ".join(f"{r[s][0]:9.3f}" for s in splits) + f" {mean:6.3f}", flush=True)

    # Greedy: add the (visit, lens) that most raises the mean of held-out and dev chat, up to 10
    # visits (one lens per visit). Optimistic: chosen on the sets it is scored on.
    for pname in POSITIONS:
        chosen = []
        best = -1.0
        while len(chosen) < 10:
            options = [(v, l) for v in visits for l in ("L", "J") + (("T",) if v == 46 else ()) if v not in {c[0] for c in chosen}]
            scored = []
            for o in options:
                r = score(pname, chosen + [o])
                scored.append(((r["held-out"][0] + r["dev chat"][0]) / 2, o))
            value, o = max(scored)
            if value <= best:
                break
            best = value
            chosen.append(o)
        r = score(pname, chosen)
        results[f"{pname} greedy"] = {"design": chosen, **{s: r[s][0] for s in splits}}
        print(f"greedy at {pname}: {chosen} -> " + " / ".join(f"{r[s][0]:.3f}" for s in splits))
        print("  held-out by family: " + " ".join(f"{f[:8]} {x:.2f}" for f, x in r["held-out"][1].items()))

    if args.out:
        args.out.write_text(json.dumps(results, indent=1, default=str))


if __name__ == "__main__":
    main()
