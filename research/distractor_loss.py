"""Paired three-seed ablation. Only the auxiliary option contrast changes."""
import json

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from answer_lens import Lens, MODEL_ID, VOCAB
from intermediate_pilot import evaluate, targets, train, unit
from paired_lens import DATA, load_46
from probe_visits import variants
from score import read_jsonl


def candidate_mask(rows, tok, ids):
    index = {t:i for i,t in enumerate(ids)}
    mask = torch.zeros(len(rows), len(ids), dtype=torch.bool)
    for i, r in enumerate(rows):
        tokens, _ = variants(tok, r["options"])
        mask[i, [index[t] for t in tokens if t in index]] = True
    return mask


def objective(logits, gold, options):
    # The first term is the original sampled likelihood. The second compares
    # only the supplied training options, marginalizing single-token spellings.
    good = logits.masked_fill(~gold, -torch.inf).logsumexp(1)
    choices = logits.masked_fill(~options, -torch.inf).logsumexp(1)
    return (logits.logsumexp(1) - good).mean() + (choices - good).mean()


def contrast(x, ids, mask, options, head, gain, seed):
    torch.manual_seed(seed)
    model = Lens(x.shape[1], 16, head[ids], gain)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    for _ in range(10):
        for batch in torch.randperm(len(x)).split(128):
            loss = objective(model(x[batch]), mask[batch], options[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    rows, inputs = [], []
    for part in ("train", "broad"):
        qs = read_jsonl(DATA / part / "questions.jsonl")
        inputs.append(load_46(part, qs))
        rows.extend(qs)
    x = unit(torch.cat(inputs))
    ids, mask = targets(tok, rows)
    options = candidate_mask(rows, tok, ids)
    if (mask & ~options).any():
        raise ValueError("Missing positive token")
    sets = {}
    for part, path in (("heldout", "proxy/questions/heldout"), ("dev", "dev")):
        qs = read_jsonl(DATA / path / "questions.jsonl")
        for key in (("id", "prompt", "family") if part == "heldout" else ("id", "prompt")):
            if {q[key] for q in qs} & {q[key] for q in rows}:
                raise ValueError(f"Leakage on {key}")
        z = unit(load_46(part, qs))
        for bridge in (True, False):
            idx = [i for i,q in enumerate(qs) if (q["intermediate"] != q["answer"]) == bridge]
            if idx:
                sets[part + ("_bridge" if bridge else "_direct")] = (z[idx], [qs[i] for i in idx])
    w = load_file(str(DATA / "unembed.safetensors"))
    head, gain = w["unembed"][:VOCAB].float(), w["norm"].float()

    @torch.no_grad()
    def score(model=None):
        return {k:evaluate(z if model is None else model.state(z), qs, head, gain, tok)
                for k,(z,qs) in sets.items()}

    results = {"plain":score()}
    for seed in range(3):
        results[f"control{seed}"] = score(train(x, ids, mask, head, gain, seed))
        results[f"contrast{seed}"] = score(contrast(x, ids, mask, options, head, gain, seed))
        print(f"Completed paired seed {seed}", flush=True)
    (DATA / "distractor.json").write_text(json.dumps(results, indent=2) + "\n")
    for key, scores in results.items():
        print(key, {k:(round(s["macro"],3),s["correct"],s["wrong"],s["both"]) for k,s in scores.items()})


if __name__ == "__main__":
    main()
