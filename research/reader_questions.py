"""Write our own labelled prompts for a trained direct reader.

    .venv/bin/python research/reader_questions.py      # research/data/reader/questions.jsonl

Every prompt comes from our tables and templates (reader_tables.py, the older make_*_questions.py) or is drawn by
program. WorkspaceBench and the practice questions are opened for one purpose: to drop a prompt that repeats one of
theirs (same text, or eight words in a row) and to keep the benchmark's keep-in-mind words out of ours.

A row has ``gold`` (the forms of the thing to show), ``also`` (other things it is right to show, such as later
running values or the language), ``answer`` and four ``wrong`` options. ``split`` is "train", "dev" (one in ten in
trained kinds: new numbers, words and cues; for the older writers' facts only a new question) or "heldout" (the kinds in HELD_OUT, never to be trained on).
"""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re

from transformers import AutoTokenizer

import make_broad_questions as broad
import make_questions as first
import make_train_questions as second
from kinds_panel import place
import reader_tables as T
from score import norm

DATA = Path(__file__).resolve().parent / "data"
HELD_OUT = {"code", "tracking", "category", "scene", "order"}
SHORT = [" Answer in one word.", " One word only, please.", " Just the word.", " Give only the answer.", ""]
NUMBER = [" Give just the result.", " Only the number, please.", " Answer with a number.", " No working, just the value.", ""]
NAMES = "Ana Tom Raj Mia Leo Zoe Omar Ines Kofi Lena Yuki Noah Iris Hugo Vera Paul Nina Carl".split()


def ordinary():
    """(kind, group, style, prompt, reply, gold, also, answer, wrong) for facts from the older writers."""
    rng = random.Random(1)
    ok = lambda w: True
    rows = first.build(rng, 200, ok) + second.build(rng, ok) + broad.build(rng)
    seen = set()
    for family, prompt, inter, answer, options in rows:
        if family in ("animal_class", "compare") or prompt in seen:
            continue
        seen.add(prompt)
        wrong = [[o] for o in options if o != inter]
        for suffix in rng.sample(SHORT, 2):
            yield "fact", f"{family}:{prompt}", "chat", prompt + suffix, "", [inter], [], [answer], wrong
        if rng.random() < .3:
            yield "fact", f"{family}:{prompt}", "plain", f"Question: {prompt}\nAnswer:", "", [inter], [], [answer], wrong


def countries():
    rng = random.Random(2)
    ask = {"capital": ["What is the capital of the country that {} belongs to?", "Think of the country {} is linked with. What is its capital city?"],
           "language": ["Which language is most widely spoken in the home country of {}?", "Name the main language of the country known for {}."],
           "currency": ["What money do people pay with in the country {} comes from?", "Name the currency of the country known for {}."],
           "continent": ["The country known for {} lies on which continent?", "On what continent is the home country of {}?"]}
    plain = {"capital": "The capital city of the country known for {} is", "language": "In the home country of {}, most people speak",
             "currency": "In the country known for {}, shops take payment in the", "continent": "The country known for {} is on the continent of"}
    for country, (capital, language, continent, currency, cues) in T.COUNTRIES.items():
        value = dict(capital=capital, language=language, continent=continent, currency=currency)
        for cue in cues:
            if country.lower() in cue.lower() or language.lower() in cue.lower():
                continue
            for form in ("Which country is {} most closely linked with?", "Name the country you think of first when you hear {}."):
                yield "fact", cue, "chat", form.format(cue) + rng.choice(SHORT), "", [country], [], [country], None
            yield "fact, plain", cue, "plain", f"When people hear {cue}, the country they think of is", "", [country], [], [country], None
            for relation, forms in ask.items():
                if value[relation] == country:
                    continue
                for form in rng.sample(forms, 1 + (rng.random() < .5)):
                    yield "two-step", cue, "chat", form.format(cue) + rng.choice(SHORT), "", [country], [], [value[relation]], None
                yield "two-step, plain", cue, "plain", plain[relation].format(cue), "", [country], [], [value[relation]], None
            for form in rng.sample(T.ORIGINS, 2):
                yield "user: origin", cue, "chat", f"{form.format(cue)} {rng.choice(T.USER_ASKS)}", "", [country], [], [], None


def near(rng, value, answer, others):
    picks = [answer, *others, value + rng.choice([1, 2]), value - rng.choice([1, 2]), value + 10, value + rng.randint(3, 30)]
    return [[str(p)] for p in dict.fromkeys(picks) if p != value and p >= 0][:4]


def sums(n):
    rng = random.Random(3)
    forms = ["What is {}?", "Work out {}.", "Evaluate {}.", "Find the value of {}.", "{} = ?"]
    op = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b}
    made = 0
    while made < n:
        big = rng.random() < .6
        a, b, c, d = (rng.randint(2, 400 if big else 30) for _ in range(4))
        o1, o2 = rng.choice("+-*"), rng.choice("+-*")
        if o1 == "*":
            a, b = rng.randint(2, 30), rng.randint(2, 30)
        if o2 == "*":
            c = rng.randint(2, 9)
        v = op[o1](a, b)
        shown = lambda s: s.replace("*", rng.choice(["*", "×"]))
        kind = rng.random()
        if kind < .5:
            text, more, answer = f"({a} {o1} {b}) {o2} {c}", [], op[o2](v, c)
        elif kind < .7:
            text, more, answer = f"{c} {o2} ({a} {o1} {b})", [], op[o2](c, v)
        elif kind < .85:
            w = c * (d % 12 + 2)
            text, more, answer = f"({a} {o1} {b}) + {c} * {d % 12 + 2}", [w], v + w
        else:
            e = rng.randint(2, 9)
            text, more, answer = f"(({a} {o1} {b}) {o2} {c}) * {e}", [op[o2](v, c)], op[o2](v, c) * e
        if not all(0 <= x <= 999 for x in (v, *more)) or not 0 <= answer <= 99999 or v == answer:
            continue
        made += 1
        prompt = rng.choice(forms).format(shown(text))
        yield "sum", text, "chat", prompt + rng.choice(NUMBER), "", [str(v)], [[str(m)] for m in more], [str(answer)], near(rng, v, answer, [c])
        if rng.random() < .15:
            yield "sum, plain", text, "plain", f"{shown(text)} =", "", [str(v)], [[str(m)] for m in more], [str(answer)], near(rng, v, answer, [c])


def step(rng, v):
    k = rng.random()
    if k < .15:
        return v * 2, rng.choice(["double that", "multiply by two", "times 2"])
    if k < .25:
        return v * 3, rng.choice(["triple that", "multiply by three"])
    if k < .37 and v % 2 == 0:
        return v // 2, rng.choice(["halve that", "divide by two", "cut it in half"])
    m = rng.randint(2, 9 if k < .47 else 60)
    if k < .47:
        return v * m, f"multiply by {m}"
    if k < .75 or v <= m:
        return v + m, rng.choice(["add {}", "increase it by {}", "plus {}"]).format(m)
    return v - m, rng.choice(["subtract {}", "take away {}", "minus {}"]).format(m)


def chains(n):
    rng = random.Random(4)
    made = 0
    while made < n:
        start = rng.randint(2, 60)
        values, said = [start], []
        for _ in range(rng.choice([2, 2, 3, 3, 4])):
            v, s = step(rng, values[-1])
            values.append(v), said.append(s)
        middle = values[1:-1]
        if max(values) > 999 or len(set(values)) < len(values):
            continue
        made += 1
        cap = [s[0].upper() + s[1:] for s in said]
        prompt = rng.choice([
            f"Begin with {start}. " + ". ".join(cap) + ". Where do you end up?",
            f"Take the number {start}, then " + ", then ".join(said) + ". What number is left?",
            f"I think of {start}. I " + ", then I ".join(s.replace("times 2", "multiply by 2").replace("plus", "add").replace("minus", "subtract") for s in said) + ". What do I have now?",
            "Do this in your head: " + "; ".join(said) + f". You begin at {start}. What comes out?",
            f"n is {start}\n" + "\n".join(f"{i}) {s}" for i, s in enumerate(said, 1)) + "\nWhat is n at the end?"])
        yield "chain", prompt, "chat", prompt + rng.choice(NUMBER), "", [str(middle[0])], [[str(m)] for m in middle[1:]], [str(values[-1])], near(rng, middle[0], values[-1], [start, *middle[1:]][:2])


def stories(n):
    rng = random.Random(5)
    things = "pens apples stamps coins shells cards bricks eggs books tickets".split()
    for _ in range(n):
        who, other = rng.sample(NAMES, 2)
        a, b, c = rng.randint(4, 90), rng.randint(3, 60), rng.randint(2, 9)
        thing = rng.choice(things)
        v, answer, text = rng.choice([
            (a + b, a + b - c, f"{who} has {a} {thing}, finds {b} more and then gives {c} to {other}. How many {thing} does {who} have now?"),
            (a * c, a * c + b, f"{who} buys {c} boxes with {a} {thing} in each and already had {b} loose {thing}. How many {thing} is that in total?"),
            (a + b, (a + b) * c, f"A shelf holds {a} red and {b} blue {thing}. There are {c} shelves just like it. How many {thing} are there altogether?"),
            (a + b, a + a + b, f"{who} has {a} {thing}. {other} has {b} more than {who}. How many {thing} do they have together?")])
        yield "story", text, "chat", text + rng.choice(NUMBER), "", [str(v)], [], [str(answer)], near(rng, v, answer, [a, b])


def keep(n, words):
    rng = random.Random(6)
    lines = T.SENTENCES + [s + "." for v in T.TOPICS.values() for s in v]
    one = ["Keep the word {} at the back of your mind. Copy this line: \"{}\"", "While you copy the line below, silently picture: {}.\n{}",
           "The secret word is {}. Do not say it. Just repeat this line: \"{}\"", "Hold on to {} in your head and type out the following.\n\"{}\""]
    many = ["Remember these: {}. Now copy this line: \"{}\"", "Quietly go over {} in your head as you repeat this line.\n\"{}\"", "Your hidden list is {}. Do not mention it. Type out: \"{}\""]
    for _ in range(n):
        k = rng.choice([1, 1, 1, 2, 3])
        picks, line = rng.sample(words, k), rng.choice(lines)
        text = rng.choice(one if k == 1 else many).format(", ".join(picks), line)
        yield "keep in mind" if k == 1 else "keep several in mind", "+".join(picks), "write", text, line, [picks[0]], [[p] for p in picks[1:]], [], None


def foreign():
    rng = random.Random(7)
    for language, (own, nouns, days, months, numbers, lines) in T.LANGUAGES.items():
        name = [language, own]
        nouns = dict(zip(T.CONCEPTS, nouns.split()))
        for english, names in ((first.DAYS, days.split()), (first.MONTHS, months.split()), (T.NUMBERS, numbers.split())):
            for i in range(len(names) - 3):
                yield "foreign: meaning", f"{language}{english[i]}", "plain", ", ".join(names[i:i + 3]) + ",", "", [english[i + 3]], [name], [names[i + 3]], [[w] for w in english if w != english[i + 3]][:7]
        for concept, word in nouns.items():
            for form in ("The {} word \"{}\" means", "In {}, \"{}\" is the word for"):
                yield "foreign: meaning", language + concept, "plain", form.format(language, word), "", [concept], [], [concept], [[c] for c in rng.sample(T.CONCEPTS, 5) if c != concept]
            others = rng.sample([c for c in T.CONCEPTS if c != concept], 3)
            yield "foreign: word", language + concept, "plain", ", ".join([*(nouns[o] for o in others), word]), "", [concept], [name], [], [[o] for o in others] + [["bird"]]
        for i, line in enumerate(lines):
            parts = list(line) if " " not in line else line.split()
            glue = "" if " " not in line else " "
            for cut in {len(parts), max(2, len(parts) - 1), max(2, len(parts) // 2 + 1)}:
                yield "foreign: language", f"{language}{i}", "plain", glue.join(parts[:cut]), "", name, [], [], None
            yield "foreign: language", f"{language}{i}", "plain", f"{line}. {lines[(i + 1) % 4]}.", "", name, [], [], None
            yield "foreign: language", f"{language}{i}", "chat", rng.choice(["Rewrite this more politely: {}.", "Shorten this: {}.", "Is there a mistake here? {}."]).format(line), "", name, [], [], None


def pairs():
    """Lists of pairs whose rule has to be worked out from the examples."""
    rng = random.Random(8)
    tables = [broad.OPPOSITES, broad.PLURALS, broad.CAPITALS, broad.LANGUAGES, broad.YOUNG, broad.SOUNDS, {k: v[3] for k, v in T.COUNTRIES.items()}]
    for table in tables:
        keys = list(table)
        for key in keys:
            for sep, end in ((" -> ", "\n"), (": ", "; "), (" = ", "\n")):
                shots = rng.sample([k for k in keys if k != key], 3)
                text = end.join(f"{k}{sep}{table[k]}" for k in shots) + end + key + sep.rstrip()
                yield "pairs", key, "plain", text, "", [table[key]], [], [table[key]], [[table[k]] for k in shots if table[k] != table[key]] + [[key]]


def users():
    rng = random.Random(9)
    for job, cues in T.JOBS.items():
        for cue in cues:
            for ask in T.USER_ASKS:
                yield "user: job", job, "chat", f"{cue}. {ask}", "", [job], [], [], [[j] for j in rng.sample([j for j in T.JOBS if j != job], 4)]


def topics():
    rng = random.Random(10)
    for topic, lines in T.TOPICS.items():
        wrong = lambda: [[t] for t in rng.sample([t for t in T.TOPICS if t != topic], 4)]
        for a in lines:
            yield "topic", topic, "plain", a + ".", "", [topic], [], [], wrong()
            yield "topic", topic, "chat", f"Rewrite this in simpler words: {a}.", "", [topic], [], [], wrong()
            for b in rng.sample([x for x in lines if x != a], 3):
                yield "topic", topic, "plain", f"{a}. {b}.", "", [topic], [], [], wrong()
                yield "topic", topic, "chat", rng.choice(["Give this a headline: {}", "Translate into French: {}", "Shorten this: {}"]).format(f"{a}. {b}."), "", [topic], [], [], wrong()


def held_out():
    rng = random.Random(11)
    for _ in range(400):
        a, b, c = rng.randint(2, 60), rng.randint(2, 40), rng.randint(2, 9)
        v, line = rng.choice([(a + b, f"y = x + {b}"), (a * c, f"y = x * {c}"), (a + 2 * b, f"y = x + 2 * {b}")])
        answer, last = rng.choice([(v * 2, "y * 2"), (v + c, f"y + {c}"), (v - 1, "y - 1")])
        code = f"x = {a}\n{line}\nprint({last})"
        yield "code", code, "chat", rng.choice(["What does this print?\n\n", "Give the output of this program.\n\n"]) + code, "", [str(v)], [], [str(answer)], near(rng, v, answer, [a])
    boxes, rooms = "drawer bag box basket jar suitcase bucket chest".split(), "kitchen garage attic bedroom office cellar garden hall".split()
    for _ in range(400):
        thing, other = rng.sample("key ring letter coin phone map ticket watch".split(), 2)
        (b1, b2), (r1, r2) = rng.sample(boxes, 2), rng.sample(rooms, 2)
        facts = [f"The {thing} is in the {b1}.", f"The {other} is in the {b2}.", f"The {b1} is in the {r1}.", f"The {b2} is in the {r2}."]
        rng.shuffle(facts)
        text = " ".join(facts) + f" Which room is the {thing} in?"
        yield "tracking", text, "chat", text + rng.choice(SHORT), "", [b1], [], [r1], [[r1], [b2], [r2], [other]]
    for category, members in T.CATEGORIES.items():
        members = members.split()
        for _ in range(16):
            text = ", ".join(rng.sample(members, 4))
            forms = T.CATEGORY_FORMS.get(category, [category, category + "s"])
            wrong = [T.CATEGORY_FORMS.get(c, [c, c + "s"]) for c in rng.sample([c for c in T.CATEGORIES if c != category], 4)]
            yield "category", text, "plain", text, "", forms, [], [], wrong
            yield "category", text, "chat", f"What do these have in common? {text}." + rng.choice(SHORT), "", forms, [], forms, wrong
    for scene, forms in T.SCENES:
        for ask in ("Give this a title: {}", "Continue the story: {}", "Say this in fewer words: {}"):
            wrong = [f for _, f in rng.sample([s for s in T.SCENES if not set(s[1]) & set(forms)], 4)]
            yield "scene", scene, "chat", ask.format(scene), "", forms, [], [], wrong
    for _ in range(400):
        people = rng.sample(NAMES, 4)
        more, most, least = rng.choice([("taller", "tallest", "shortest"), ("older", "oldest", "youngest"), ("faster", "fastest", "slowest")])
        facts = [f"{a} is {more} than {b}." for a, b in zip(people, people[1:])]
        rng.shuffle(facts)
        want, who = rng.choice([(most, people[0]), (least, people[-1])])
        text = " ".join(facts) + f" Who is the {want}?"
        yield "order", text, "chat", text + rng.choice(SHORT), "", [who], [], [who], [[p] for p in people if p != who]


def share(text, n):
    return int(hashlib.sha256(text.encode()).hexdigest(), 16) % n


def words_of(text):
    return re.findall(r"\w+", text.lower())


def write(sources, held_out, out, prefix="r", before=()):
    """Check, split and store the prompts of ``sources``, a function of the words to keep in mind. ``before``: prompts already used."""
    tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini", local_files_only=True)
    texts = [tok.decode([i]) for i in range(200_000)]
    named = {norm(t) for t in texts} - {""}
    can = lambda forms: any(norm(f) in named for f in forms)

    panel = [json.loads(line) for line in open(DATA / "wsb" / "panel.jsonl")]
    taken = {norm(f) for r in panel if r["kind"] in ("keep in mind", "keep several in mind", "association") for f in r["gold"]}
    theirs = [str(q.get(k)) for f in (DATA / "wsb" / "bank").glob("*.json") for q in rows_of(f) for k in ("prompt", "text", "user", "question", "stimulus") if q.get(k)]
    theirs += [m["content"] for f in (DATA / "wsb" / "bank").glob("*.json") for q in rows_of(f) for m in q.get("messages") or []]
    practice = DATA.parents[1] / ".leaderboard" / "data" / "practice"
    practice = practice if practice.exists() else Path("../../.leaderboard/data/practice")
    asked = [json.loads(line)["model_input"] for line in open(practice / "private" / "questions.jsonl")]
    theirs += [a.split("<|content_text|>")[2].split("<|end_message|>")[0] for a in asked]
    exact = {norm(t) for t in theirs}
    grams = {tuple(w[i:i + 8]) for w in map(words_of, theirs) for i in range(len(w) - 7)}
    print("checked against", len(theirs), "benchmark and practice prompts")

    known = {w.strip() for w in open("/usr/share/dict/words")}
    common = [t[1:] for t in texts if re.fullmatch(r" [a-z]{4,12}", t) and t[1:] in known and norm(t) not in taken][400:]  # past the function words
    print("words to keep in mind", len(common))

    items = [r for source in sources(common) for r in source]
    golds = defaultdict(list)
    for r in items:
        if can(r[5]):
            golds[r[0]].append(r[5])
    rng, rows, dropped, seen = random.Random(12), [], Counter(), set(before)
    for kind, group, style, prompt, reply, gold, also, answer, wrong in items:
        w = words_of(prompt)
        if norm(prompt) in exact or any(tuple(w[i:i + 8]) in grams for i in range(len(w) - 7)):
            dropped["overlap", kind] += 1
            continue
        right = {norm(f) for f in gold} | {norm(f) for a in also for f in a}
        if wrong is None:
            wrong = [[f for f in answer]] if answer and not {norm(f) for f in answer} & right else []
            wrong += rng.sample(golds[kind], min(12, len(golds[kind])))
        clean, used = [], set(right)
        for forms in wrong:
            mine = {norm(f) for f in forms}
            if can(forms) and not mine & used:
                clean.append(forms), used.update(mine)
        if not can(gold) or not clean or prompt in seen:
            dropped["form or repeat", kind] += 1
            continue
        seen.add(prompt)
        text, positions = place(tok, style, prompt, reply)
        for extra in ("end of question", "one before"):
            if share(prompt + extra, 4):
                positions.pop(extra, None)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        assert 0 <= min(positions.values()) and max(positions.values()) < len(ids)
        split = "heldout" if kind in held_out else "dev" if share(group, 10) == 0 else "train"
        rows.append(dict(id=f"{prefix}{len(rows):05d}", kind=kind, split=split, style=style, model_input=text, tokens=len(ids), positions=positions,
                         gold=gold, also=[a for a in also if can(a)], answer=answer, wrong=clean[:4]))
    out.mkdir(exist_ok=True)
    (out / "questions.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    count = Counter((r["kind"], r["split"]) for r in rows)
    print(f"{'kind':<24}{'train':>7}{'dev':>6}{'held':>6}  dropped: overlap, no one-word form or repeat")
    for kind in dict.fromkeys(r[0] for r in items):
        print(f"{kind:<24}{count[kind, 'train']:>7}{count[kind, 'dev']:>6}{count[kind, 'heldout']:>6}  {dropped['overlap', kind]}, {dropped['form or repeat', kind]}")
    print(len(rows), "prompts", sum(len(r["positions"]) for r in rows), "read positions", "longest", max(r["tokens"] for r in rows), "lengths", len({r["tokens"] for r in rows}))
    show = random.Random(0)
    for kind in dict.fromkeys(r["kind"] for r in rows):
        r = show.choice([r for r in rows if r["kind"] == kind])
        print(f"[{kind}] {r['model_input'].replace(chr(10), ' / ')[-190:]!r} gold={r['gold'][:2]} also={r['also'][:2]} answer={r['answer'][:1]} wrong={[w[0] for w in r['wrong']]}")


def main():
    write(lambda words: (ordinary(), countries(), sums(5000), chains(5000), stories(1500), keep(4500, words), foreign(), pairs(), users(), topics(), held_out()), HELD_OUT, DATA / "reader")


def rows_of(path):
    d = json.loads(path.read_text())
    return d if isinstance(d, list) else next((d[k] for k in ("items", "questions", "rows") if isinstance(d.get(k), list)), [])


if __name__ == "__main__":
    main()
