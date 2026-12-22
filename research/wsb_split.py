"""Which WorkspaceBench questions a reader may train on. Fixed on 2026-12-21, before any fit used them.

A quarter is held out for measuring, by a hash of the item, so it never moves. Questions about the same sentence
(its language and its meaning, or a numbered variant) fall on the same side.

    .venv/bin/python research/wsb_split.py      # counts by kind
"""
import hashlib
import re


def item(name):
    """'foreign long: language/mlh-ar-vacuum-cleaner-2/language' -> 'mlh-ar-vacuum-cleaner'"""
    text = re.sub(r"/(meaning|language)$", "", name.split("/", 1)[1])
    return re.sub(r"-\d$", "", text) if text.startswith("ml") else text


def held_out(name):
    return int(hashlib.sha256(item(name).encode()).hexdigest(), 16) % 4 == 0


if __name__ == "__main__":
    from collections import Counter
    import json
    from pathlib import Path
    rows = [json.loads(line) for line in open(Path(__file__).parent / "data" / "wsb" / "panel.jsonl")]
    count = Counter((r["kind"], held_out(r["id"])) for r in rows)
    for kind in dict.fromkeys(r["kind"] for r in rows):
        print(f"{kind:<30} train {count[kind, False]:>4}   held out {count[kind, True]:>4}")
    print("all", sum(n for (_, h), n in count.items() if not h), sum(n for (_, h), n in count.items() if h))
