"""Visit 46, fixed rank 16. Train on cached states and evaluate the full vocabulary."""
import json
from statistics import mean

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from answer_lens import Lens, MODEL_ID, VOCAB, lenses
from paired_lens import DATA, load_46
from phase2_visits import compare
from probe_visits import variants
from score import norm, read_jsonl, votes_of


def targets(tok, rows):
    # Only training examples supply candidate words. Never limit evaluation to this pool.
    ids, positives = set(), []
    for r in rows:
        tokens, owners = variants(tok, r["options"])
        positive = [t for t,o in zip(tokens, owners) if r["options"][o] == r["intermediate"] and t < VOCAB]
        if not positive:
            raise ValueError(f"Unrepresentable training label for {r['id']}")
        positives.append(positive)
        ids.update(t for t in tokens if t < VOCAB)
    ids.update(torch.randperm(VOCAB, generator=torch.Generator().manual_seed(1))[:2048].tolist())
    ids = sorted(ids)
    index = {t:j for j,t in enumerate(ids)}
    mask = torch.zeros(len(rows),len(ids),dtype=torch.bool)
    for i, tokens in enumerate(positives):
        mask[i, [index[t] for t in tokens]] = True
    return ids, mask


def unit(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


def train(x, ids, mask, head, gain, seed):
    torch.manual_seed(seed)
    model = Lens(x.shape[1], 16, head[ids], gain)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    for _ in range(10):
        for batch in torch.randperm(len(x)).split(128):
            logits = model(x[batch])
            good = logits.masked_fill(~mask[batch], -torch.inf)
            loss = (logits.logsumexp(1) - good.logsumexp(1)).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model


@torch.no_grad()
def evaluate(x, rows, head, gain, tok):
    decoded = {}
    ids = []
    for batch in x.split(64):
        scores = (unit(batch) * gain) @ head.T
        scores[:, lenses._junk(scores.device)] = -torch.inf
        ids.extend(scores.topk(10).indices.tolist())
    top1 = other = correct = 0
    for r, tokens in zip(rows, ids, strict=True):
        words = [tok.decode([t]) for t in tokens]
        lines = [dict(layer=46, tokens=words)]
        decoded[r["id"]] = lines
        top1 += norm(words[0]) == norm(r["intermediate"])
        votes = votes_of(r, lines)
        correct += votes.get(46) == r["intermediate"]
        other += bool(votes) and votes[46] != r["intermediate"]
    macro, both, pair_count, hit = compare(rows, decoded, (46,))
    return dict(n=len(rows), macro=macro, both=both, pairs=pair_count, hit10=hit,
                hit1=top1/len(rows), correct=correct, wrong=other, abstained=len(rows)-correct-other)


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    train_rows, train_x = [], []
    for part in ("train", "broad"):
        rows = read_jsonl(DATA / part / "questions.jsonl")
        train_x.append(load_46(part, rows))
        train_rows.extend(rows)
    test = read_jsonl(DATA / "proxy/questions/heldout/questions.jsonl")
    for key in ("family", "prompt", "id"):
        if {r[key] for r in test} & {r[key] for r in train_rows}:
            raise ValueError(f"Overlap on {key}")
    train_x = unit(torch.cat(train_x))
    test_x = unit(load_46("heldout", test))
    ids, mask = targets(tok, train_rows)
    weights = load_file(str(DATA / "unembed.safetensors"))
    head, gain = weights["unembed"][:VOCAB].float(), weights["norm"].float()
    results = dict(train=len(train_rows), pool=len(ids),
                   plain=evaluate(test_x, test, head, gain, tok))
    print(results, flush=True)
    for seed in range(3):
        model = train(train_x, ids, mask, head, gain, seed)
        results[seed] = evaluate(model.state(test_x), test, head, gain, tok)
        print(seed, results[seed], flush=True)
    results["mean_macro"] = mean(results[s]["macro"] for s in range(3))
    (DATA / "intermediate-pilot.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
