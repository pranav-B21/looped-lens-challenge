"""Run the entry with the official runner on one patch from each of 100 held-out photos."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from transformers import AutoProcessor

from make_questions import CHAT, MODEL_ID
from vg_data import COLOURS, STORE, colour_labels, crop, object_labels
from vg_fit import merge

ROOT = Path(__file__).resolve().parents[1]
rows = [r for r in json.loads((STORE / "rows.json").read_text()) if r["split"] == "heldout"][-100:]
proc = AutoProcessor.from_pretrained(MODEL_ID, local_files_only=True)
folder = Path(tempfile.mkdtemp(prefix="photo-run-", dir=STORE.parent))
(folder / "out").mkdir()
questions, truth = [], {}
for k, r in enumerate(rows):
    im, s, left, top = crop((STORE / "photos" / f"{r['image']}.jpg").read_bytes())
    im.save(folder / f"{r['image']}.png")
    text = CHAT.format(proc.image_token + "\nDescribe this image.") if k % 2 else proc.image_token
    ids = proc(text=text, images=[im], return_tensors="pt")["input_ids"][0].tolist()
    places = [i for i, t in enumerate(ids) if t == proc.image_token_id]
    p = r["patches"][k % 24]
    questions.append(dict(id=str(r["image"]), model_input=proc.tokenizer.decode(ids, clean_up_tokenization_spaces=False),
                          read_position=places[p], read_token=proc.image_token, images=[f"{r['image']}.png"]))
    names = object_labels(r, s, left, top)[p]
    share = colour_labels(im)[0][p]
    truth[str(r["image"])] = {merge(names | {n[:-1] for n in names})[n] for n in names} | {c for c, v in zip(COLOURS, share) if v >= .25}
(folder / "questions.jsonl").write_text("".join(json.dumps(q) + "\n" for q in questions))
env = dict(os.environ, DATASET_NAME="photos", DATASET_PATH=str(folder), OUTPUT_DIR=str(folder / "out"), MODEL_ID=MODEL_ID,
           NDIF_HOST="https://api.ndif.us")
start = time.time()
run = subprocess.run([sys.executable, "../runner/lens.py", "submission.yaml"], env=env, cwd=ROOT / "submission",
                     capture_output=True, text=True)
if run.returncode:
    sys.exit(run.stdout[-1500:] + run.stderr[-3000:])
hit, lines = {}, 0
for line in (folder / "out/readouts.jsonl").read_text().splitlines():
    d = json.loads(line)
    for r in d["readouts"]:
        words = [t.strip().lower() for t in r["tokens"]]
        assert len(words) == 10
        hit.setdefault(r["layer"], []).append(bool(truth[d["id"]] & set(words)))
        lines += 1
print("questions", len(questions), "lines", lines, "seconds", round(time.time() - start))
print({v: sum(h) / len(h) for v, h in hit.items()}, "mean", round(sum(map(sum, hit.values())) / lines, 3))
print("example", truth[d["id"]], d["readouts"][3]["tokens"])
