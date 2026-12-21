"""Prepare a six-photo execution check. Only --run launches the official NDIF runner."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from PIL import Image
from safetensors.torch import load_file
import torch
from transformers import AutoProcessor

from proxy.fit import checked_readouts
ROOT = Path(__file__).resolve().parents[1]
from candidate_check import collect_panel, questions, select, entry, JOINT
from r5_inputs import CHAT, DATA, MODEL, STORE, VISITS
from r4_audit import decode, lenses
from score import norm


def prepare(folder):
    names, rows, _ = select()
    states, _ = collect_panel(rows, questions())
    entry._weights = load_file(str(ROOT / "research/data" / entry.CHECKPOINT))
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    tok = processor.tokenizer
    weights = load_file(str(DATA / "unembed.safetensors"))
    weights["head"] = weights.pop("unembed")[:lenses.VOCABULARY].float().T
    edited = {}
    magnitude = torch.zeros(len(rows), 16)
    for v in JOINT:
        x = states[v][:16*len(rows)]
        edited[v] = torch.stack([entry._edit(h[0], h[1:], v) for h in x])
        magnitude += (edited[v].float()-x[:, 0].float()).norm(dim=1).view(-1, 16)
    cases, chosen = [], []
    for anchor in ("person", "dog", "couch", "pizza", "chair", "sparse"):
        i = max((j for j, row in enumerate(rows) if row["anchor"] == anchor),
                key=lambda j: float(magnitude[j].max()))
        tile = int(magnitude[i].argmax())
        chosen.append(16*i+tile)
        image = Image.open(STORE / rows[i]["filename"]).convert("RGB").resize((160,160), Image.Resampling.LANCZOS)
        filename = f"sample-{i}.png"
        image.save(folder / filename)
        prompt = CHAT.format(processor.image_token+"\nDescribe this image.")
        ids = processor(text=prompt, images=[image], return_tensors="pt")["input_ids"][0].tolist()
        pos = [k for k, token in enumerate(ids) if token == processor.image_token_id][tile]
        text = tok.decode(ids, clean_up_tokenization_spaces=False)
        if tok.encode(text, add_special_tokens=False) != ids:
            raise ValueError("Image token mismatch")
        cases.append(dict(id=f"sample-{i}", model_input=text, read_position=pos,
                          read_token=tok.decode([ids[pos]]), images=[filename]))
    (folder / "questions.jsonl").write_text("".join(json.dumps(c)+"\n" for c in cases))
    predictions = {v: [[tok.decode([t]) for t in line] for line in decode(y[chosen], weights).tolist()]
                   for v, y in edited.items()}
    print("Prepared", len(cases), "photos,", int((magnitude.flatten()[chosen]>0).sum()), "nonzero edits")
    return cases, predictions, {norm(name) for name in names}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    folder = Path(tempfile.mkdtemp(prefix="photo-check-", dir=ROOT / "research/data"))
    cases, predicted, labels = prepare(folder)
    if not args.run:
        return
    out = folder / "out"
    out.mkdir()
    env = dict(os.environ, DATASET_NAME="photos", DATASET_PATH=str(folder), OUTPUT_DIR=str(out),
               MODEL_ID=MODEL, NDIF_HOST="https://api.ndif.us")
    subprocess.run([sys.executable, "../runner/lens.py", "submission.yaml"], env=env,
                   cwd=ROOT / "submission", check=True)
    actual = checked_readouts(cases, out / "readouts.jsonl")
    def vote(line):
        return next((norm(t) for t in line if norm(t) in labels), None)
    agreements = dict.fromkeys(JOINT, 0)
    for i, case in enumerate(cases):
        lines = actual[case["id"]]
        if tuple(l["layer"] for l in lines) != VISITS or any(len(l["tokens"])!=10 for l in lines):
            raise ValueError("Incomplete output")
        for v in JOINT:
            agreements[v] += vote(lines[VISITS.index(v)]["tokens"]) == vote(predicted[v][i])
    print("Object vote agreements by visit", agreements, "of", len(cases), folder)


if __name__ == "__main__":
    main()
