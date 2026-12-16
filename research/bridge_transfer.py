"""Remove all eight dev families from training, then compare losses on bridges."""
import json
from collections import Counter

from safetensors.torch import load_file
from transformers import AutoTokenizer

from answer_lens import MODEL_ID, VOCAB
from distractor_loss import candidate_mask, contrast
from intermediate_pilot import evaluate, targets, train, unit
from paired_lens import DATA, load_46
from score import read_jsonl


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    rows = read_jsonl(DATA / "broad/questions.jsonl")
    dev = read_jsonl(DATA / "dev/questions.jsonl")
    for key in ("family", "prompt", "id"):
        if {q[key] for q in rows} & {q[key] for q in dev}:
            raise ValueError(f"Overlap on {key}")
    x = unit(load_46("broad", rows))
    idx = [i for i,r in enumerate(dev) if r["answer"] != r["intermediate"]]
    test = [dev[i] for i in idx]
    z = unit(load_46("dev", dev)[idx])
    ids, mask = targets(tok, rows)
    options = candidate_mask(rows, tok, ids)
    w = load_file(str(DATA / "unembed.safetensors"))
    head, gain = w["unembed"][:VOCAB].float(), w["norm"].float()
    results = dict(train=len(rows), pool=len(ids), families=Counter(r["family"] for r in test),
                   plain=evaluate(z, test, head, gain, tok))
    for seed in range(3):
        base = train(x, ids, mask, head, gain, seed)
        aux = contrast(x, ids, mask, options, head, gain, seed)
        results[f"control{seed}"] = evaluate(base.state(z), test, head, gain, tok)
        results[f"contrast{seed}"] = evaluate(aux.state(z), test, head, gain, tok)
    (DATA / "bridge-transfer.json").write_text(json.dumps(results, indent=2) + "\n")
    print(results)


if __name__ == "__main__":
    main()
