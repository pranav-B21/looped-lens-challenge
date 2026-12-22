"""Write the second round of prompts: more kinds to train on, and new kinds held out.

    .venv/bin/python research/reader_questions2.py      # research/data/reader2/questions.jsonl

Same rows and checks as reader_questions.py. Round one's held-out kinds have been read, so they may be trained on from
here. The new held-out kinds are in HELD_OUT. We write nothing like the benchmark's rhymes, stories to sum up or dated
facts, so those stay kinds the reader has not met.
"""
import json
import random

import make_broad_questions as broad
from reader_questions import DATA, NAMES, NUMBER, SHORT, near, write
import reader_tables as T
import reader_tables2 as T2

HELD_OUT = {"calendar", "lookup", "word step", "riddle", "number pattern", "roles"}
MORE_NAMES = NAMES + "Ravi Emma Lucas Sara David Laura Peter Maria James Alice Simon Clara Oscar Julia Martin Helen".split()
ROOMS = "kitchen garage attic bedroom office cellar garden hall library shed bathroom studio".split()
HOLDERS = "drawer bag box basket jar suitcase bucket chest sack crate bowl pocket".split()
THINGS = "key ring letter coin phone map ticket watch ball pen knife spoon candle photo".split()


def names(forms):
    return forms.split("|")


def topics():
    rng = random.Random(21)
    table = {k: ([k], v) for k, v in T.TOPICS.items()} | {names(k)[0]: (names(k), v) for k, v in T2.TOPICS.items()}
    asks = ["Give this a headline: {}", "Translate into French: {}", "Shorten this: {}", "Rewrite this in simpler words: {}", "Is this well written? {}"]
    for topic, (forms, lines) in table.items():
        wrong = lambda: [table[t][0] for t in rng.sample([t for t in table if t != topic], 6)]
        texts = [a + "." for a in lines] if topic in T2.TOPICS or topic not in T.TOPICS else []
        texts += [f"{a}. {b}." for a in lines for b in lines if a != b and (topic not in T.TOPICS or rng.random() < .2)]
        for text in texts:
            yield "topic", topic, "plain", text, "", forms, [], [], wrong()
            for ask in rng.sample(asks, 2):
                yield "topic", topic, "chat", ask.format(text), "", forms, [], [], wrong()


def categories():
    rng = random.Random(22)
    table = {c: (T.CATEGORY_FORMS.get(c, [c, c + "s"]), m.split()) for c, m in T.CATEGORIES.items()}
    table |= {names(c)[0]: (names(c), m.split()) for c, m in T2.CATEGORIES.items()}
    for category, (forms, members) in table.items():
        for _ in range(14):
            k = rng.choice([3, 4, 4, 5])
            text = rng.choice([", ", ", ", " and ", "\n"]).join(rng.sample(members, min(k, len(members))))
            wrong = [table[c][0] for c in rng.sample([c for c in table if c != category], 6)]
            yield "category", category, "plain", text, "", forms, [], [], wrong
            yield "category", category, "chat", rng.choice(["What do these have in common? {}.", "Name the group these belong to: {}.", "Add one more to this list: {}.", "Put these in alphabetical order: {}."]).format(text), "", forms, [], [], wrong


def moving(n):
    rng = random.Random(23)
    for _ in range(n):
        thing, other = rng.sample(THINGS, 2)
        (b1, b2, b3), (r1, r2), (who, two) = rng.sample(HOLDERS, 3), rng.sample(ROOMS, 2), rng.sample(MORE_NAMES, 2)
        form = rng.randrange(4)
        if form == 0:
            text, gold, answer, wrong = f"{who} puts the {thing} in the {b1}. {two} moves it to the {b2}. Then the {b2} is taken to the {r1} and the {b1} to the {r2}. Which room is the {thing} in?", b2, r1, [r1, b1, r2]
        elif form == 1:
            facts = [f"The {thing} is in the {b1}.", f"The {other} is in the {b2}.", f"The {b1} is in the {r1}.", f"The {b2} is in the {r2}."]
            rng.shuffle(facts)
            text, gold, answer, wrong = " ".join(facts) + f" Which room is the {thing} in?", b1, r1, [r1, b2, r2, other]
        elif form == 2:
            text, gold, answer, wrong = f"{who} is holding the {thing}. {two} is holding the {other}. They swap. Then {two} walks to the {r1} and {who} walks to the {r2}. Which room is the {thing} in?", two, r1, [r1, who, r2, other]
        else:
            text, gold, answer, wrong = f"The {thing} starts in the {b1}. It is moved to the {b3}, and later to the {b2}. Where is the {thing} now?", b2, b2, [b1, b3, other]
        yield "tracking", text, "chat", text + rng.choice(SHORT), "", [gold], [], [answer], [[w] for w in wrong]


def ordering(n):
    rng = random.Random(24)
    pairs = [("taller", "tallest", "shortest"), ("older", "oldest", "youngest"), ("faster", "fastest", "slowest"), ("heavier", "heaviest", "lightest"), ("richer", "richest", "poorest"), ("louder", "loudest", "quietest")]
    for _ in range(n):
        people = rng.sample(MORE_NAMES, rng.choice([3, 4, 5]))
        more, most, least = rng.choice(pairs)
        facts = [f"{a} is {more} than {b}." for a, b in zip(people, people[1:])]
        rng.shuffle(facts)
        want, who = rng.choice([(most, people[0]), (least, people[-1]), ("second " + most, people[1])])
        text = " ".join(facts) + f" Who is the {want}?"
        yield "order", text, "chat", text + rng.choice(SHORT), "", [who], [], [who], [[p] for p in people if p != who]


def comparing(n):
    rng = random.Random(25)
    made = 0
    while made < n:
        a, b = rng.sample(MORE_NAMES, 2)
        x, y, k = rng.randint(3, 60), rng.randint(2, 30), rng.randint(2, 6)
        thing = rng.choice("pens cups lamps chairs plates hats".split())
        v, text, answer = rng.choice([
            (x + y, f"{a} is {x} years old. {b} is {y} years older than {a}. How old will {b} be in {k} years?", x + y + k),
            (x * k, f"{a} walks {x} km. {b} walks {k} times as far. How much further does {b} walk than {a}?", x * k - x),
            (x * k, f"{k} {thing} cost {x} each. A table costs {x * k + rng.choice([-1, 1]) * y}. Which costs more, the {thing} or the table?", None),
            (x + y, f"{a} scored {x} points and then {y} more. {b} scored {x + y + rng.choice([-3, -1, 2, 4])}. Who has the higher score?", None)])
        if v > 999 or answer == v:
            continue
        made += 1
        yield "comparing", text, "chat", text + rng.choice(NUMBER if answer else SHORT), "", [str(v)], [], [str(answer)] if answer else [], near(rng, v, answer if answer else x, [x, y])


def code(n):
    rng = random.Random(26)
    made = 0
    while made < n:
        a, b, c = rng.randint(2, 60), rng.randint(2, 40), rng.randint(2, 9)
        xs = rng.sample(range(2, 60), rng.choice([3, 4, 5]))
        i, word = rng.randrange(len(xs)), rng.choice("garden window planet orange pencil bridge cat river mountain".split())
        v, head = rng.choice([
            (a + b, f"x = {a}\ny = x + {b}"), (a * c, f"x = {a}\ny = x * {c}"), (sum(range(1, c + 1)), f"y = 0\nfor i in range(1, {c + 1}):\n    y += i"),
            (xs[i] + b, f"xs = {xs}\ny = xs[{i}] + {b}"), (max(xs), f"xs = {xs}\ny = max(xs)"), (len(word) * c, f"y = len('{word}') * {c}"),
            (sum(xs), f"y = sum({xs})"), (a + 1, f"def f(n):\n    return n + 1\n\ny = f({a})"), (a if a > b else b, f"a, b = {a}, {b}\ny = a if a > b else b")])
        answer, last = rng.choice([(v * 2, "y * 2"), (v + c, f"y + {c}"), (v - 1, "y - 1"), (v * c, f"y * {c}")])
        if v > 999 or answer == v:
            continue
        made += 1
        text = f"{head}\nprint({last})"
        if rng.random() < .8:
            yield "code", text, "chat", rng.choice(["What does this print?\n\n", "Give the output of this program.\n\n", "Run this in your head and tell me the output:\n\n"]) + text + rng.choice(["", "\n\nJust the output."]), "", [str(v)], [], [str(answer)], near(rng, v, answer, [a, xs[0]])
        else:
            yield "code", text, "plain", f">>> {text.split(chr(10))[0]}\n" + "\n".join(f">>> {s}" for s in text.split("\n")[1:]) if "    " not in text else f"{text}\n# prints:", "", [str(v)], [], [str(answer)], near(rng, v, answer, [a, xs[0]])


def units(n):
    rng = random.Random(27)
    table = [("hours", "minutes", 60), ("minutes", "seconds", 60), ("weeks", "days", 7), ("days", "hours", 24), ("years", "months", 12), ("feet", "inches", 12), ("dozen eggs", "eggs", 12), ("metres", "centimetres", 100), ("yards", "feet", 3), ("decades", "years", 10)]
    for _ in range(n):
        big, small, size = rng.choice(table)
        k, extra = rng.randint(2, min(9, 999 // size)), rng.randint(2, 50)
        v = k * size
        answer, text = rng.choice([(v + extra, f"How many {small} are there in {k} {big} and {extra} {small}?"), (v - extra, f"I had {k} {big} and used {extra} {small} of it. How many {small} are left?"), (v * 2, f"One job takes {k} {big}. How many {small} do two such jobs take?")])
        if answer <= 0 or answer == v:
            continue
        yield "units", text, "chat", text + rng.choice(NUMBER), "", [str(v)], [], [str(answer)], near(rng, v, answer, [size, k])


def moods():
    rng = random.Random(28)
    for key, lines in T2.MOODS.items():
        for line in lines:
            for ask in ("Give this a title: {}.", "Continue the story: {}.", "Say this in fewer words: {}.", "Translate into Spanish: {}.", "How does the person feel? {}."):
                wrong = [names(k) for k in rng.sample([k for k in T2.MOODS if k != key], 6)]
                yield "mood", line, "chat", ask.format(line), "", names(key), [], [], wrong
            yield "mood", line, "plain", line + ".", "", names(key), [], [], wrong


def works():
    rng = random.Random(29)
    for work, (maker, trade, country) in T2.WORKS.items():
        wrong = lambda: [[country]] + [[w[0]] for w in rng.sample([w for w in T2.WORKS.values() if w[0] != maker], 6)]
        who = "person behind" if trade == "scientist" else f"{trade} of"
        for form in ("In which country was the {who} {work} born?", "Where was the {who} {work} from? Name the country.", "The {who} {work} was born in which country?"):
            yield "two-step", work, "chat", form.format(who=who, work=work) + rng.choice(SHORT), "", [maker], [], [country], wrong()
        yield "two-step, plain", work, "plain", f"The {who} {work} was born in the country of", "", [maker], [], [country], wrong()
        yield "fact", work, "chat", f"Who is the {who} {work}? Surname only.", "", [maker], [], [maker], wrong()


def scenes():
    rng = random.Random(30)
    for scene, forms in T.SCENES:
        for ask in ("Give this a title: {}", "Continue the story: {}", "Say this in fewer words: {}", "Translate into Spanish: {}", "Fix any mistakes: {}"):
            yield "scene", scene, "chat", ask.format(scene), "", forms, [], [], [f for _, f in rng.sample([s for s in T.SCENES if not set(s[1]) & set(forms)], 6)]


def held_out():
    rng = random.Random(31)
    days, months = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split(), "January February March April May June July August September October November December".split()
    for _ in range(420):
        table, unit = rng.choice([(days, "days"), (months, "months")])
        s, a, b = rng.randrange(len(table)), rng.randint(1, 4), rng.randint(1, 4)
        start, mid, end = table[s], table[(s + a) % len(table)], table[(s + a + b) % len(table)]
        if len({start, mid, end}) < 3:
            continue
        gap = lambda n: f"{n} {unit if n > 1 else unit[:-1]}"
        text = rng.choice([f"It is {start}. The parcel arrives {gap(a)} from now, and the bill comes {gap(b)} after the parcel. When does the bill come?",
                           f"The course starts in {start}, the test is {gap(a)} later and the results come {gap(b)} after the test. When do the results come?" if unit == "months" else
                           f"The course starts on {start}, the test is {gap(a)} later and the results come {gap(b)} after the test. On which day do the results come?"])
        yield "calendar", text, "chat", text + rng.choice(SHORT), "", [mid], [], [end], [[end], [start]] + [[t] for t in rng.sample(table, 5)]
    for _ in range(420):
        people, k = rng.sample(MORE_NAMES, 4), rng.randint(2, 9)
        values = rng.sample(range(11, 99), 4)
        what = rng.choice(["Locker numbers", "Scores", "Room numbers", "Ages", "Bus numbers"])
        i = rng.randrange(4)
        answer, ask = rng.choice([(values[i] + k, f"What is {people[i]}'s number plus {k}?"), (values[i] * 2, f"What is double {people[i]}'s number?"), (values[i] - k, f"Take {k} away from {people[i]}'s number.")])
        text = f"{what}: " + ", ".join(f"{p} {v}" for p, v in zip(people, values)) + f". {ask}"
        yield "lookup", text, "chat", text + rng.choice(NUMBER), "", [str(values[i])], [], [str(answer)], [[str(answer)]] + [[str(v)] for v in values if v != values[i]]
    known = {w.lower() for t in (broad.OPPOSITES, broad.PLURALS, broad.YOUNG, broad.SOUNDS) for kv in t.items() for w in kv}
    for relation, table in T2.WORD_STEPS:
        for key, word in table.items():
            key = key.rstrip("_")
            if word in known or key in known:
                continue
            for answer, ask in ((word[0], "What is the first letter of {}?"), (word[-1], "What is the last letter of {}?"), (str(len(word)), "How many letters are in {}?"), (None, "Find a rhyme for {}.")):
                text = ask.format("the word for " + relation.format(key) if "opposite" not in relation and "past" not in relation else relation.format(f'"{key}"'))
                yield "word step", key, "chat", text + rng.choice(SHORT), "", [word], [], [answer] if answer else [], [[key]] + [[w] for w in rng.sample([w for w in table.values() if w != word], 4)]
    for clue, thing, ask, answer in T2.RIDDLES:
        wrong = lambda: [[answer]] + [[r[1]] for r in rng.sample([r for r in T2.RIDDLES if r[1] != thing], 6)]
        yield "riddle", clue, "chat", f"{clue}. {ask}?{rng.choice(SHORT)}", "", [thing], [], [answer], wrong()
        yield "riddle", clue, "chat", f"Think of this thing. {clue}. {ask}? One word.", "", [thing], [], [answer], wrong()
        yield "riddle", clue, "chat", f"Say this in fewer words: {clue}.", "", [thing], [], [], wrong()
        yield "riddle", clue, "chat", f"Translate into Spanish: {clue}.", "", [thing], [], [], wrong()
        yield "riddle", clue, "plain", f"{clue}. {ask}? Answer:", "", [thing], [], [answer], wrong()
    for _ in range(420):
        a, d, m = rng.randint(2, 40), rng.randint(2, 12), rng.choice([2, 3])
        seq = rng.choice([[a + i * d for i in range(6)], [a + 90 - i * d for i in range(6)], [rng.randint(1, 6) * m ** i for i in [0]] * 0 or [(a % 7 + 1) * m ** i for i in range(6)]])
        if max(seq) > 999 or min(seq) < 1:
            continue
        shown, v, after = ", ".join(map(str, seq[:4])), seq[4], seq[5]
        yield "number pattern", shown, "plain", shown + ",", "", [str(v)], [], [str(v)], near(rng, v, seq[3], [after])
        yield "number pattern", shown, "chat", f"{shown}, ... Leave out the next number and tell me the one after it." + rng.choice(NUMBER), "", [str(v)], [], [str(after)], near(rng, v, after, [seq[3]])
    roles = [("{a} lent {b} an umbrella.", "Who has to give it back?", "Who owns it?"), ("{a} sold a car to {b}.", "Who has the car now?", "Who was paid?"), ("{a} beat {b} at cards.", "Who lost?", "Who won?"),
             ("{a} taught {b} to swim.", "Who was the pupil?", "Who was the teacher?"), ("{a} overtook {b} just before the line.", "Who finished behind?", "Who finished in front?"), ("{a} wrote to {b} last week.", "Who got the letter?", "Who sent the letter?"),
             ("{a} followed {b} into the room.", "Who went in first?", "Who went in second?"), ("{a} was woken by {b}.", "Who was up first?", "Who was asleep?"), ("{a} was driven home by {b}.", "Who was at the wheel?", "Who was the passenger?"),
             ("{a} inherited the house from {b}.", "Who owned it first?", "Who owns it now?"), ("{a} hired {b} in May.", "Who is the boss?".replace("boss", "employee"), "Who is the boss?")]
    for _ in range(420):
        a, b, c = rng.sample(MORE_NAMES, 3)
        fact, asks_b, asks_a = rng.choice(roles)
        gold, ask = rng.choice([(b, asks_b), (a, asks_a)])
        extra = rng.choice([f"{c} watched.", f"{c} heard about it later.", f"{c} was away that day."])
        text = " ".join(rng.choice([[fact.format(a=a, b=b), extra], [extra, fact.format(a=a, b=b)]])) + " " + ask
        yield "roles", text, "chat", text + rng.choice(SHORT), "", [gold], [], [gold], [[p] for p in (a, b, c) if p != gold]


def main():
    before = set()
    for line in open(DATA / "reader" / "questions.jsonl"):
        r = json.loads(line)
        before.add(r["model_input"] if r["style"] == "plain" else r["model_input"].split("<|content_text|>")[2].split("<|end_message|>")[0])
    write(lambda words: (topics(), categories(), moving(1200), ordering(1200), comparing(1200), code(1800), units(900), moods(), works(), scenes(), held_out()), HELD_OUT, DATA / "reader2", "s", before)


if __name__ == "__main__":
    main()
