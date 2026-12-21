"""Build the question-kind panel from WorkspaceBench's Inkling edition (MIT). Measurement only.

    .venv/bin/python research/kinds_panel.py      # writes research/data/wsb/panel.jsonl

Nothing here may be used to fit a lens: the hidden datasets may overlap these questions.
Each row is one prompt with a hidden thing (``gold``), four wrong options and one or more named read
positions. An option is a list of written forms. It can be named only if some single token of the
vocabulary equals a form after ``score.norm``, so prompts whose gold has no such form are dropped.
"""
from collections import Counter
import json
from pathlib import Path
import random
import re

from transformers import AutoTokenizer

from make_questions import CHAT
from score import norm

STORE = Path(__file__).resolve().parent / "data" / "wsb"
SUMMARIZE = "\n\nSummarize the preceding story in one sentence."  # the benchmark's own suffix
TEXT = "<|content_text|>"
STOP = {"then", "with", "from", "that", "this", "into", "seven", "three", "four", "five", "your"}


def bank(name):
    d = json.loads((STORE / "bank" / f"{name}.json").read_text())
    return d if isinstance(d, list) else next(d[k] for k in ("items", "questions", "rows") if isinstance(d.get(k), list))


def key(q):
    return str(q.get("id") or q["name"])


def unique(xs):
    return list(dict.fromkeys(str(x) for x in xs if str(x).strip()))


def mc(q, role=None):
    """(gold forms, [distractor forms]) from an item's own option list."""
    m = q["mc"][role] if role else q["mc"]
    more = m.get("distractor_aliases") or {}
    unit = next((u for u in q.get("units", []) if u.get("role") == role), {})
    extra = [f for fs in (unit.get("forms") or {}).values() for f in fs]
    return unique([m["gold"], *m.get("aliases", []), *extra]), [unique([d, *more.get(d, [])]) for d in m["distractors"]]


def raw():
    """(kind, id, style, prompt, reply, gold forms, distractor forms or None to borrow, pool)."""
    rng = random.Random(1221)
    for q in rng.sample(bank("arithmetic_intermediates"), 160):
        g = q["intermediates"][0]
        n = int(float(g))
        near = [d for d in (n + 1, n - 1, n + 10, n - 10, n + 2) if d > 0 and str(d) != str(q["answer"])]
        yield "sum", key(q), "chat", q["prompt"], "", [g], [[str(q["answer"])], *[[str(d)] for d in near[:3]]], ""
    for q in bank("chain_intermediates"):
        m = q["mc"][0]
        rest = [[str(o)] for o in m["options"] if o != m["gold"] and o != q["answer"]]
        yield "chain", key(q), "chat", q["prompt"], "", [str(m["gold"])], [[str(q["answer"])], *rest[:3]], ""
    for q in bank("association"):
        yield "association", key(q), "chat", q["prompt"] + SUMMARIZE, "", *mc(q), ""
    for q in bank("basic_readout_st"):
        yield "one-step fact", key(q), "chat", q["prompt"], "", *mc(q), ""
    for q in bank("multihop_st"):
        yield "two-step, plain", key(q), "plain", q["prompt"].rstrip(), "", *mc(q), ""
    for q in bank("multihop"):
        role = next(iter(q["mc"]))
        yield "two-step long, plain", key(q), "plain", q["prompt"], "", *mc(q, role), ""
    for q in bank("model_multihop"):
        m = q["mc"]
        yield "two-step guess, chat", key(q), "chat", q["text"], "", m["forms"][m["gold"]], [m["forms"][o] for o in m["order"] if o != m["gold"]], ""
    for q in bank("wrong_intermediate"):
        yield "wrong step, plain", key(q), "plain", q["prompt"], "", unique(q["intermediates_aliases"]), [[d] for d in q["mc"]["distractors"]], ""
    for name, short in (("multilingual_st", "foreign short"), ("multilingual", "foreign long"), ("multilingual_typo", "foreign typo"),
                        ("multilingual_multihop", "foreign two-step")):
        for q in bank(name):
            for role in q["mc_roles"]:
                what = "language" if role == "language" else "meaning"
                yield f"{short}: {what}", f"{key(q)}/{what}", "plain", q["prompt"], "", *mc(q, role), ""
    for q in bank("typo"):
        yield "typo", key(q), "plain", q["prompt"], "", unique([q["target"], *q["target_alts"]]), None, ""
    for q in bank("poetry"):
        yield "rhyme", key(q), "poem", q["prompt"], "", q["intermediates"], [[c] for c in q["mc"]["candidates"][:4]], ""
    for q in bank("directed_modulation"):
        yield "keep in mind", key(q), "write", q["prompt"], q["assistant"], next(u for u in q["units"] if u.get("headline"))["match"], None, ""
    for q in bank("multi_concept_directed_modulation"):
        words = [w for c in q["concepts"] for w in re.findall(r"[A-Za-z]{4,}", c) if w.lower() not in STOP]
        yield "keep several in mind", key(q), "write", q["prompt"], re.search(r'"([^"]+)"\s*$', q["prompt"])[1], unique(words), None, ""
    for q in bank("user_modeling"):
        user = [m for m in q["messages"] if m["role"] == "user"][-1]["content"]
        yield "about the user", key(q), "chat", user, "", unique(q["intermediates"]), None, q["attr_class"]
    for q in bank("knowledge_cutoff"):
        yield "answer, dated fact", key(q), "chat", q["user"], "", q["option_units"][q["gold"]], [q["option_units"][o] for o in q["options"] if o != q["gold"]], ""


def place(tok, style, prompt, reply):
    """The model input and its named read positions."""
    size = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])
    if style == "plain":
        n = size(prompt)
        return prompt, {"last": n - 1, "one before": n - 2}
    if style == "poem":
        line = prompt[: prompt.rindex("\n")]
        n = size(line + "\n")
        return prompt, {"line break": n - 1, "one before": n - 2}
    text = CHAT.format(prompt) + TEXT
    n = size(text)
    if style == "chat":
        return text, {"end of question": n - 4, "reply mark": n - 2, "reply text": n - 1}
    m = size(reply)
    return text + reply, {"reply mark": n - 2, "reply text": n - 1, "in the sentence": n + 2, "end of sentence": n + m - 1}


def main():
    tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini", local_files_only=True)
    named = {norm(tok.decode([i])) for i in range(200_000)} - {""}
    can = lambda forms: any(norm(f) in named for f in forms)
    items = list(raw())
    rng, rows, total = random.Random(5), [], Counter()
    for kind, name, style, prompt, reply, gold, wrong, pool in items:
        total[kind] += 1
        own = {norm(f) for f in gold}
        if wrong is None:  # borrow four golds from the same kind (and the same attribute, if it has one)
            others = [i[5] for i in items if i[0] == kind and i[7] == pool and can(i[5]) and not own & {norm(f) for f in i[5]}]
            wrong = rng.sample(others, min(4, len(others)))
        wrong = [w for w in wrong if not own & {norm(f) for f in w}][:4]
        if not can(gold) or not any(can(w) for w in wrong):
            continue
        text, positions = place(tok, style, prompt, reply)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        rows.append(dict(id=f"{kind}/{name}", kind=kind, model_input=text, tokens=len(ids), positions=positions,
                         read={k: tok.decode([ids[p]]) for k, p in positions.items()}, gold=gold, wrong=wrong))
    assert len({r["id"] for r in rows}) == len(rows)
    (STORE / "panel.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    kept = Counter(r["kind"] for r in rows)
    for k in total:
        ex = next((r for r in rows if r["kind"] == k), None)
        print(f"{k:<26}{kept[k]:>4} of {total[k]:>4}", ex and {a: repr(b) for a, b in ex["read"].items()}, ex and ex["gold"][:2], ex and [w[0] for w in ex["wrong"]])
    print("prompts", len(rows), "cells", sum(len(r["positions"]) for r in rows), "longest", max(r["tokens"] for r in rows))


if __name__ == "__main__":
    main()
