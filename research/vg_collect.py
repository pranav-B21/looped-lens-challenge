"""Save patch states on NDIF: h at ten visits and the four stored blocks, 24 patches a photo.

``--shard i/n`` takes every n-th request, so shards can run side by side. Finished files are
skipped, so a rerun resumes. Nothing is published.
"""
import argparse
from pathlib import Path
import sys
import time

import torch

from vg_data import STORE, crop
import json

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runner.lens import visit_address

MODEL = "thinkingmachines/Inkling-2-Mini"
VISITS = (24, 29, 36, 40, 42, 43, 44, 45, 46, 47)
SIZE = 8
OUT = STORE / "states"


def inputs_of(proc, row, chat):
    from make_questions import CHAT
    image = crop((STORE / "photos" / f"{row['image']}.jpg").read_bytes())[0]
    text = CHAT.format(proc.image_token + "\nDescribe this image.") if chat else proc.image_token
    x = dict(proc(text=text, images=[image], return_tensors="pt"))
    places = (x["input_ids"][0] == proc.image_token_id).nonzero().flatten()
    if len(places) != 90:
        raise ValueError(f"{len(places)} patches, grid {x.get('image_grid_thw')}")
    return x, places[row["patches"]].tolist()


def collect(model, batch, addresses):
    import nnsight
    with model.session(remote=True):
        outputs = []
        for tensors, positions in batch:
            with model.trace(tensors) as tracer:
                states = []
                for visit, layer, run in addresses:
                    for _ in tracer.iter[run]:
                        given = model.model.language_model.layers[layer].inputs[0]
                        states.append(given[0][0, positions].detach().clone())
                        if visit == 47:
                            blocks = given[1][0, positions].detach().clone()
                merged = torch.cat([torch.stack([s.cpu() for s in states], 1), blocks.cpu()], 1)
            outputs.append(merged)
        outputs = nnsight.save(outputs)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    i, n = map(int, args.shard.split("/"))
    torch.set_num_threads(2)
    rows = json.loads((STORE / "rows.json").read_text())
    OUT.mkdir(exist_ok=True)
    jobs = [(s, rows[s:s + SIZE]) for s in range(0, len(rows), SIZE)][i::n]
    jobs = [(s, part) for s, part in jobs if not (OUT / f"{s:05d}.pt").exists()][:args.limit]
    print("requests to run", len(jobs), flush=True)
    from nnsight import TransformersModel
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    model = TransformersModel(MODEL)
    addresses = [(v, *visit_address(model.config.text_config, v)) for v in VISITS]
    for start, part in jobs:
        batch = [inputs_of(proc, r, (start + k) % 2) for k, r in enumerate(part)]
        for attempt in range(5):
            t = time.time()
            try:
                out = collect(model, batch, addresses)
                break
            except Exception as error:
                print(start, "attempt", attempt, str(error).strip().splitlines()[-1][:200], flush=True)
                if attempt == 4:
                    raise
                time.sleep(30 * 2 ** attempt)
        x = torch.stack(out)
        if x.shape != (len(part), 24, len(VISITS) + 4, 2304) or not x.isfinite().all():
            raise ValueError(f"Bad states {tuple(x.shape)}")
        tmp = OUT / f"{start:05d}.{i}.tmp"
        torch.save(dict(images=[r["image"] for r in part], visits=VISITS, x=x), tmp)
        tmp.replace(OUT / f"{start:05d}.pt")
        print(start, tuple(x.shape), x.dtype, round(time.time() - t, 1), "s", flush=True)


if __name__ == "__main__":
    main()
