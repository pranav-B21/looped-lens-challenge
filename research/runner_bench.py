"""Run the entry through the organizers' runner on NDIF on held-out questions, and score it with our exact matching.

    runner_bench.py bench|heldout [N]      # the benchmark's held-out quarter, or N positions of round two's held-out kinds
"""
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

from transformers import AutoTokenizer

from score import norm
from wsb_split import held_out

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research" / "data"


def main():
    part, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None
    source = DATA / ("wsb/panel.jsonl" if part == "bench" else "reader2/questions.jsonl")
    rows = [r for r in map(json.loads, open(source)) if (held_out(r["id"]) if part == "bench" else r["split"] == "heldout")]
    tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini", local_files_only=True)
    asked = {}
    for r in rows:
        ids = tok(r["model_input"], add_special_tokens=False)["input_ids"]
        for place, at in r["positions"].items():
            asked[f"{r['id']}|{place}"] = (r, dict(id=f"{r['id']}|{place}", model_input=r["model_input"], read_position=at, read_token=tok.decode([ids[at]])))
    keys = list(asked) if n is None else random.Random(0).sample(list(asked), n)
    folder = DATA / "phase2" / f"runner-{part}"
    (folder / "out").mkdir(parents=True, exist_ok=True)
    (folder / "questions.jsonl").write_text("".join(json.dumps(asked[k][1], ensure_ascii=False) + "\n" for k in keys))
    t = time.time()
    env = dict(os.environ, DATASET_NAME="custom", DATASET_PATH=str(folder), OUTPUT_DIR=str(folder / "out"), MODEL_ID="thinkingmachines/Inkling-2-Mini", NDIF_HOST="https://api.ndif.us")
    with open(folder / "log.txt", "w") as log:
        subprocess.run([sys.executable, "../runner/lens.py", "submission.yaml"], env=env, cwd=ROOT / "submission", check=True, stdout=log, stderr=log)
    lines = [json.loads(line) for line in open(folder / "out" / "readouts.jsonl")]
    assert [q["id"] for q in lines] == keys and all(len(r["tokens"]) == 10 for q in lines for r in q["readouts"])
    ok, by = [], defaultdict(list)
    for q in lines:
        r = asked[q["id"]][0]
        options = {norm(f): i for i, o in reversed(list(enumerate([r["gold"], *r["wrong"]]))) for f in o}
        votes = [next((options[w] for w in map(norm, line["tokens"]) if w in options), -1) for line in q["readouts"]]
        count = [votes.count(i) for i in range(len(r["wrong"]) + 1)]
        ok.append(count[0] > max(count[1:], default=0))
        by[r["kind"]].append(ok[-1])
    print(f"{part}: {len(ok)} positions, pass {sum(ok) / len(ok):.3f}, {time.time() - t:.0f} s")
    print("  " + "  ".join(f"{k} {sum(v) / len(v):.2f} ({len(v)})" for k, v in by.items()))


if __name__ == "__main__":
    main()
