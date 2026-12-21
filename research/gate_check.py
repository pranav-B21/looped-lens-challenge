"""RMS of the first stored block at every position of varied prompts, on NDIF: patches against text."""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from make_questions import CHAT
from vg_collect import MODEL
from vg_data import STORE, crop


def pictures():
    yield "white", Image.new("RGB", (320, 320), "white")
    yield "black", Image.new("RGB", (320, 320), "black")
    yield "red", Image.new("RGB", (320, 320), (220, 20, 20))
    yield "noise", Image.fromarray(np.random.default_rng(0).integers(0, 255, (320, 320, 3), dtype=np.uint8))
    page = Image.new("RGB", (640, 480), "white")
    for i in range(12):
        ImageDraw.Draw(page).text((20, 20 + 36 * i), "Total revenue 2024: 1,234 USD  invoice no. 77", fill="black")
    yield "document", page
    for r in json.loads((STORE / "rows.json").read_text())[-3:]:
        yield "photo", crop((STORE / "photos" / f"{r['image']}.jpg").read_bytes())[0]
        yield "photo-large", crop((STORE / "photos" / f"{r['image']}.jpg").read_bytes())[0].resize((1000, 900))


def main():
    import nnsight
    from nnsight import TransformersModel
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    model = TransformersModel(MODEL)
    texts = ["The capital of France is", "def f(x):\n    return x**2  # square\n", "日本の首都は東京です。", "Привет, как дела? 😀🎉", "3 + 4 = 7; 12 * 9 =",
             "\n\n\n   \t", CHAT.format("What day comes after Monday?"), "".join(proc.tokenizer.all_special_tokens)]
    cases = [("text", dict(proc.tokenizer(t, return_tensors="pt", add_special_tokens=False))) for t in texts]
    for k, (name, im) in enumerate(pictures()):
        t = CHAT.format(proc.image_token + "\nDescribe this image.") if k % 2 else proc.image_token
        cases.append((name, dict(proc(text=t, images=[im], return_tensors="pt"))))
    inputs = [c[1] for c in cases]
    with model.session(remote=True):
        out = []
        for tensors in inputs:
            with model.trace(tensors) as tracer:
                for _ in tracer.iter[0]:
                    block = model.model.language_model.layers[23].inputs[0][1]
                    out.append(block[0, :, 0].float().square().mean(-1).sqrt().cpu())
        out = nnsight.save(out)
    low = []
    for (name, x), r in zip(cases, out):
        patch = x["input_ids"][0] == proc.image_token_id
        if patch.any():
            print(f"{name:<12} patches {int(patch.sum()):>4} rms {r[patch].min():.3f}-{r[patch].max():.3f}")
        t = r[~patch]
        low += [(round(float(v), 3), proc.tokenizer.decode([int(i)])) for v, i in zip(t, x["input_ids"][0][~patch])]
    print("text positions", len(low), "lowest", sorted(set(low))[:12])


if __name__ == "__main__":
    main()
