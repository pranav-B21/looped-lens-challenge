"""Candidate question families for the leaderboard proxy: kinds that differ from the practice set.

    .venv/bin/python research/proxy/make_candidates.py

Nothing in our first 13 families tracks Datasets A or C (agents/phase-1/findings.md, 12-04). This writes
two more question directories for research/proxy/run_versions.sh:

- ``broadtrain``: up to 40 questions from each family of research/data/broad/questions.jsonl
  (capitals, languages, opposites, plurals, counts, sequences, word problems, two-step kinds).
  v8 and v9 trained on these, which the fit has to keep in mind.
- ``forms``: the same facts in forms other than "<question>? Answer in one word.":
  - ``cloze``: a sentence to complete, with no question ("The capital of Peru is");
  - ``after_q``: a question followed by a long instruction, so that the "?" is far from the end;
  - ``foreign``: the question asked in French, Spanish or German;
  - ``fewshot``: a list of examples to continue ("France: Paris\\nItaly: Rome\\nPeru:");
  - ``story``: a short passage, then a question about it, with the other fact as a distractor;
  - ``mcq``: a multiple-choice question that lists the options;
  - ``hop_lang``: a two-step question whose middle step, a country, is never written
    ("What is the capital of the country where most people speak Hungarian?").

Every question is single-token in its intermediate and options (make_questions.single_token), half
in the chat format and half plain. Files go to research/data/proxy/questions/{broadtrain,forms}.
"""

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from make_broad_questions import CAPITALS, CONTINENTS, LANGUAGES, OPPOSITES, options_for  # noqa: E402
from make_questions import CHAT, MODEL_ID, single_token  # noqa: E402

DATA = HERE.parent / "data"
OUT = DATA / "proxy" / "questions"
PER_FAMILY = 40

FOREIGN = [
    ("Quelle est la capitale de {} ?", {"France": "la France", "Italy": "l'Italie", "Spain": "l'Espagne", "Germany": "l'Allemagne",
                                            "Japan": "le Japon", "Egypt": "l'Égypte", "Peru": "le Pérou", "Norway": "la Norvège",
                                            "Portugal": "le Portugal", "Greece": "la Grèce", "Austria": "l'Autriche", "Poland": "la Pologne",
                                            "Sweden": "la Suède", "Kenya": "le Kenya", "Cuba": "Cuba", "Chile": "le Chili"}),
    ("¿Cuál es la capital de {}?", {"France": "Francia", "Italy": "Italia", "Germany": "Alemania", "Japan": "Japón",
                                            "Egypt": "Egipto", "Norway": "Noruega", "Portugal": "Portugal", "Greece": "Grecia",
                                            "Austria": "Austria", "Poland": "Polonia", "Sweden": "Suecia", "Kenya": "Kenia",
                                            "Russia": "Rusia", "China": "China", "Canada": "Canadá", "Thailand": "Tailandia"}),
    ("Was ist die Hauptstadt von {}?", {"France": "Frankreich", "Italy": "Italien", "Spain": "Spanien", "Japan": "Japan",
                                        "Egypt": "Ägypten", "Peru": "Peru", "Norway": "Norwegen", "Portugal": "Portugal",
                                        "Greece": "Griechenland", "Poland": "Polen", "Sweden": "Schweden", "Kenya": "Kenia",
                                        "Russia": "Russland", "China": "China", "Canada": "Kanada", "Cuba": "Kuba"}),
]
NAMES = ["Maria", "Jonas", "Aiko", "Omar", "Lena", "Pedro", "Nadia", "Victor"]
JOBS = ["a baker", "a nurse", "a teacher", "a pilot", "an engineer", "a chef"]


def build(rng):
    rows = []  # (family, text, intermediate, options)
    caps = [(c, k) for c, k in CAPITALS.items()]
    cap_pool = list(CAPITALS.values())

    for country, capital in rng.sample(caps, PER_FAMILY):
        t = rng.choice(["The capital of {} is", "The capital city of {} is called", "{}'s capital is the city of"])
        rows.append(("cloze", t.format(country), capital, options_for(rng, capital, cap_pool)))

    for country, capital in rng.sample(caps, PER_FAMILY):
        instruction = rng.choice([
            " Please reply with only the name of the city, with no punctuation, no explanation and nothing else.",
            " I am filling in a crossword, so give just the single word that fits, spelled normally, and nothing more.",
            " Keep your answer short: one word, no full sentence, and do not repeat the question back to me.",
        ])
        rows.append(("after_q", f"What is the capital of {country}?" + instruction, capital, options_for(rng, capital, cap_pool)))

    for template, names in FOREIGN:
        for country, local in names.items():
            capital = CAPITALS[country]
            rows.append(("foreign", template.format(local), capital, options_for(rng, capital, cap_pool)))

    for _ in range(PER_FAMILY):
        shots = rng.sample(caps, 4)
        lines = "\n".join(f"{c}: {k}" for c, k in shots[:3])
        country, capital = shots[3]
        rows.append(("fewshot", f"{lines}\n{country}:", capital, options_for(rng, capital, cap_pool)))

    for _ in range(PER_FAMILY):
        (c1, k1), (c2, k2) = rng.sample(caps, 2)
        name, job = rng.choice(NAMES), rng.choice(JOBS)
        if rng.random() < 0.5:
            text = f"{name} grew up in {k1} and later moved to {k2}, where {name} worked as {job} for ten years. In which city did {name} grow up?"
            gold, other = k1, k2
        else:
            text = f"{name} grew up in {k1} and later moved to {k2}, where {name} worked as {job} for ten years. In which city did {name} work?"
            gold, other = k2, k1
        rows.append(("story", text, gold, options_for(rng, gold, cap_pool, extra=[other])))

    letters = "ABCDE"
    for country, capital in rng.sample(caps, PER_FAMILY):
        options = options_for(rng, capital, cap_pool)
        listed = " ".join(f"({letters[i]}) {o}" for i, o in enumerate(options))
        rows.append(("mcq", f"What is the capital of {country}? {listed}. Answer with the city's name.", capital, options))

    speakers = {}
    for country, language in LANGUAGES.items():
        if country in CAPITALS and list(LANGUAGES.values()).count(language) == 1:
            speakers[country] = language
    for country, language in speakers.items():
        for t in ("What is the capital of the country where most people speak {}?",
                  "Name the capital city of the country whose main language is {}."):
            rows.append(("hop_lang", t.format(language), country, options_for(rng, country, list(CAPITALS))))
    return rows


def write(directory, questions):
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / "questions.jsonl", "w") as f:
        for q in questions:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    counts = defaultdict(int)
    for q in questions:
        counts[q["family"]] += 1
    print(f"{directory.name}: {len(questions)} questions {dict(counts)}")


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    rng = random.Random(7)

    by_family = defaultdict(list)
    for line in open(DATA / "broad" / "questions.jsonl"):
        q = json.loads(line)
        by_family[q["family"]].append(q)
    sample = []
    for family, qs in sorted(by_family.items()):
        sample += rng.sample(qs, min(PER_FAMILY, len(qs)))
    write(OUT / "broadtrain", sample)

    forms, skipped = [], 0
    for n, (family, text, intermediate, options) in enumerate(build(rng)):
        if len(options) < 5 or not all(single_token(tokenizer, o) for o in options):
            skipped += 1
            continue
        style = "chat" if n % 2 == 0 else "plain"
        model_input = CHAT.format(text) if style == "chat" else text
        ids = tokenizer(model_input, add_special_tokens=False)["input_ids"]
        forms.append({"id": f"form-{family}-{n:04d}" + ("-plain" if style == "plain" else ""), "family": family, "style": style,
                      "prompt": text, "model_input": model_input, "read_position": len(ids) - 1,
                      "read_token": tokenizer.decode([ids[-1]]), "intermediate": intermediate,
                      "answer": CAPITALS[intermediate] if family == "hop_lang" else intermediate,
                      "options": options})
    write(OUT / "forms", forms)
    print(f"skipped {skipped} for options that are not single tokens")


if __name__ == "__main__":
    main()
