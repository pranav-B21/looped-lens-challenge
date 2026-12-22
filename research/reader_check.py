"""Check the collected states and measure where we start: the plain lens and the model itself, by kind. Offline.

    .venv/bin/python research/reader_check.py [reader2]

"opens right" is the share of prompts with an answer whose likeliest next token is that answer, or its first three
digits. A reply that opens with "The" or "Let" counts as no, so it is a lower bound on what the model knows. A prompt passes when the gold has strictly more votes than each wrong option over our
seven visits; the other things it is right to show (``also``) count for nobody.
"""
from collections import Counter, defaultdict
import hashlib
import json
import sys

import torch
from transformers import AutoTokenizer

from kinds_score import OURS, Head
from reader_collect import STORE, VISITS, plan
from score import norm


def main():
    store = STORE.parent / (sys.argv[1] if len(sys.argv) > 1 else "reader")
    text = (store / "questions.jsonl").read_text()
    rows = {r["id"]: r for r in map(json.loads, text.splitlines())}
    stamp = hashlib.sha256(text.encode()).hexdigest()[:12]
    files = sorted((store / "states").glob("*.pt"))
    expect = {(r["id"], k) for r in rows.values() for k in r["positions"]}
    tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini", local_files_only=True)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    head, words, seen = Head(dev), {}, Counter()
    word = lambda i: words.setdefault(i, None) or words.__setitem__(i, norm(tok.decode([i]))) or words[i]
    votes, model = defaultdict(list), defaultdict(list)
    for f in files:
        d = torch.load(f, weights_only=False)
        assert d["questions"] == stamp and tuple(d["visits"]) == VISITS and d["x"].isfinite().all(), f
        assert d["x"].shape[0] == d["first"].shape[0] == len(d["cells"]) and len(d["prompts"]) == len(d["next"]), f
        seen.update(map(tuple, d["cells"]))
        for q, ids in zip(d["prompts"], d["next"].tolist()):
            r = rows[q]
            if r["answer"]:
                model[r["kind"]].append(word(ids[0]) in {norm(a)[:3] if norm(a).isdigit() else norm(a) for a in r["answer"]})
        tops = torch.stack([head.top(head.normed(d["x"][:, VISITS.index(v)].float().to(dev))).cpu() for v in OURS], 1).tolist()
        for (q, place), lines in zip(d["cells"], tops):
            r = rows[q]
            option = {norm(form): i for i, forms in reversed(list(enumerate([r["gold"], *r["wrong"]]))) for form in forms}
            count = Counter(next((option[w] for w in map(word, ids) if w in option), -1) for ids in lines)
            votes[r["kind"], place].append(count[0] > max(count[i] for i in range(1, 6)))
    print(len(files), "of", len(plan(list(rows.values()))), "files;", len(seen), "of", len(expect), "read positions; repeated", sum(n > 1 for n in seen.values()), "unknown", len(set(seen) - expect))
    print(f"{'kind':<24}{'opens right':>12}   plain lens at each read position")
    for kind in dict.fromkeys(r["kind"] for r in rows.values()):
        m = model[kind]
        print(f"{kind:<24}{sum(m) / len(m) if m else float('nan'):>12.2f}   " + "  ".join(f"{p}: {sum(v) / len(v):.2f} ({len(v)})" for (k, p), v in votes.items() if k == kind))


if __name__ == "__main__":
    main()
