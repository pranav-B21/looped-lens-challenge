"""v8's hybrid design at the question's last "?", and a loss against the wrong options.

    .venv/bin/python research/qmark_lens.py [--epochs 40] [--lam 1.0] [--retrain]

Two untested ideas from agents/phase-1/methods.md, both within LENS_RULES.md:
- **Position:** read every visit of a prompt at its last "?" (the read position when it has none),
  a punctuation rule the rules list as allowed. v5 read there with a single trained readout and
  lost A and C; v8's hybrid (logit lens at several visits, one trained readout) was never tried
  there.
- **Loss:** the usual loss (the intermediate's single-token forms against the whole vocabulary)
  plus ``lam`` times a loss against the question's other options only, so the lens learns to rank
  the intermediate above same-type rivals.

Trains a lens per (position, loss, visit) for visits 43-47 on the first and broad training sets,
caches the weights in research/data/answer_lens-qmark-hybrid.safetensors, and scores, on held-out
families, dev chat and dev plain:
- the logit lens alone at 36 and 43-47, at each position;
- v8's design (logit lens at 36, 43-47, one trained visit) for every trained lens.
"""

import argparse
import json

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

from answer_lens import HERE, MODEL_ID, VOCAB, Lens, lenses, load_states, pass_rate, target_mask, variants, votes

WEIGHTS = HERE / "data" / "answer_lens-qmark-hybrid.safetensors"
LOGIT_VISITS = [36, 43, 44, 45, 46, 47]
TRAIN_VISITS = [43, 44, 45, 46, 47]
POSITIONS = {"read": 0, "q": 1}


def option_mask(tokenizer, questions, ids):
    """[N, vocab] bool: the single-token forms of every option of each question."""
    mask = torch.zeros(len(ids), VOCAB, dtype=torch.bool)
    for n, qid in enumerate(ids):
        forms, _ = variants(tokenizer, questions[qid]["options"])
        for f in forms:
            if f < VOCAB:
                mask[n, f] = True
    return mask


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--lam", type=float, default=1.0, help="weight of the loss against the other options")
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(0)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    head = load_file(str(HERE / "data" / "unembed.safetensors"))
    unembed, gain = head["unembed"][:VOCAB].float().to(device), head["norm"].float().to(device)
    junk = torch.tensor(lenses.junk_ids(tokenizer, VOCAB))

    def jsonl(path):
        return {q["id"]: q for q in map(json.loads, open(path))}

    train_q = {**jsonl(HERE / "data" / "train" / "questions.jsonl"), **jsonl(HERE / "data" / "broad" / "questions.jsonl")}
    held_q = jsonl(HERE / "data" / "broad" / "heldout.jsonl")
    dev_q = jsonl(HERE / "data" / "dev" / "questions.jsonl")
    train_rows, visits = load_states(HERE / "data" / "states" / "train", train_q)
    train_rows += load_states(HERE / "data" / "states" / "broad", train_q)[0]
    held_rows, _ = load_states(HERE / "data" / "states" / "heldout", held_q)
    dev_rows, _ = load_states(HERE / "data" / "states" / "dev", dev_q)
    print(f"train {len(train_rows)}, held-out {len(held_rows)}, dev {len(dev_rows)}", flush=True)

    def X(rows, pos):
        return torch.stack([r["x"][:, pos] for r in rows]).float()  # [N, visits, hidden]

    weights = load_file(str(WEIGHTS)) if WEIGHTS.exists() and not args.retrain else {}
    weights = {k: v.float().to(device) for k, v in weights.items()}
    ids_train = [r["id"] for r in train_rows]
    T_all = target_mask(tokenizer, train_q, ids_train)
    O_all = option_mask(tokenizer, train_q, ids_train)
    keep = T_all.any(1)
    T, O = T_all[keep].to(device), O_all[keep].to(device)
    for pname, pos in POSITIONS.items():
        X_train = None
        for loss_name in ("ce", "opt"):
            for visit in TRAIN_VISITS:
                key = f"{pname}.{loss_name}.v{visit}"
                if f"{key}.U" in weights:
                    continue
                if X_train is None:
                    X_train = X(train_rows, pos)[keep]
                lens = Lens(X_train.shape[-1], args.rank, unembed, gain).to(device)
                optimizer = torch.optim.AdamW(lens.parameters(), lr=args.lr, weight_decay=args.weight_decay)
                x = X_train[:, visits.index(visit)].to(device)
                for _ in range(args.epochs):
                    order = torch.randperm(len(x))
                    for start in range(0, len(x), 128):
                        idx = order[start : start + 128]
                        logits = lens(x[idx])
                        gold = torch.logsumexp(logits.masked_fill(~T[idx], float("-inf")), -1)
                        loss = (torch.logsumexp(logits, -1) - gold).mean()
                        if loss_name == "opt":
                            loss = loss + args.lam * (torch.logsumexp(logits.masked_fill(~O[idx], float("-inf")), -1) - gold).mean()
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                print(f"  trained {key}: final loss {loss.item():.2f}", flush=True)
                for n in "UVb":
                    weights[f"{key}.{n}"] = getattr(lens, n).detach()
                save_file({k: v.cpu().to(torch.bfloat16).contiguous() for k, v in weights.items()}, str(WEIGHTS))
        del X_train

    cache = {}

    def logits_of(h, w):
        s = h if w is None else h + (h @ w["U"]) @ w["V"].T + w["b"]
        s = s / s.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt() * gain
        return (s @ unembed.T).cpu().index_fill(1, junk, float("-inf"))

    splits = {
        "held-out": (held_rows, held_q),
        "dev chat": ([r for r in dev_rows if dev_q[r["id"]]["style"] == "chat"], dev_q),
        "dev plain": ([r for r in dev_rows if dev_q[r["id"]]["style"] == "plain"], dev_q),
    }
    results = {}  # (label) -> {split: (score, rates)}
    for split, (rows, qs) in splits.items():
        ids = [r["id"] for r in rows]
        gold = torch.tensor([qs[i]["options"].index(qs[i]["intermediate"]) for i in ids])
        fams = [qs[i]["family"] for i in ids]
        for pname, pos in POSITIONS.items():
            Xs = X(rows, pos).to(device)
            table = {}
            with torch.no_grad():
                for visit in LOGIT_VISITS:
                    table[(visit, "L")] = votes(logits_of(Xs[:, visits.index(visit)], None).topk(10).indices, qs, ids, tokenizer, cache)
                for loss_name in ("ce", "opt"):
                    for visit in TRAIN_VISITS:
                        w = {n: weights[f"{pname}.{loss_name}.v{visit}.{n}"] for n in "UVb"}
                        table[(visit, loss_name)] = votes(logits_of(Xs[:, visits.index(visit)], w).topk(10).indices, qs, ids, tokenizer, cache)
            designs = {f"{pname:<4} logit only": [(v, "L") for v in LOGIT_VISITS]}
            for loss_name in ("ce", "opt"):
                for tv in TRAIN_VISITS:
                    designs[f"{pname:<4} {loss_name:<3} trained at {tv}"] = [(v, loss_name if v == tv else "L") for v in LOGIT_VISITS]
                    designs[f"{pname:<4} {loss_name:<3} {tv} alone"] = [(tv, loss_name)]
            for label, d in designs.items():
                results.setdefault(label, {})[split] = pass_rate({k: table[k] for k in d}, d, gold, fams)

    print(f"\n{'design':<28} {'mean':>6} " + " ".join(f"{s:>9}" for s in splits))
    for label, r in results.items():
        mean = sum(r[s][0] for s in splits) / len(splits)
        print(f"{label:<28} {mean:6.3f} " + " ".join(f"{r[s][0]:9.3f}" for s in splits))
    print("\nper family, held-out:")
    for label, r in results.items():
        if "alone" not in label:
            print(f"  {label:<28} " + " ".join(f"{f[:8]} {x:.2f}" for f, x in r["held-out"][1].items()))


if __name__ == "__main__":
    main()
