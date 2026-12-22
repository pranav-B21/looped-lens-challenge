"""Collect the states of our own prompts (reader_questions.py) on NDIF.

    reader_collect.py --check             # batched states against one prompt at a time
    reader_collect.py --shard 0/2         # finished files are skipped, so a rerun resumes
    reader_collect.py --set reader2       # the second round of prompts

Prompts of one length share a batch, so nothing is padded. A file holds, for every read position, h at VISITS,
the first two stored blocks (the later ones are h at 24, 36 and 42) and, per prompt, the model's five likeliest
next tokens after its last token.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runner.lens import visit_address

STORE = Path(__file__).resolve().parent / "data" / "reader"
MODEL = "thinkingmachines/Inkling-2-Mini"
VISITS = (12, 24, 27, 29, 36, 42, 43, 44, 45, 46, 47)
BATCH, TRACES = 32, 8  # prompts in a forward pass, passes in a request


def plan(rows):
    """Requests of same-length batches, in an order that mixes the lengths."""
    lengths = defaultdict(list)
    for r in rows:
        lengths[r["tokens"]].append(r)
    batches = [part[i:i + BATCH] for _, part in sorted(lengths.items()) for i in range(0, len(part), BATCH)]
    random.Random(0).shuffle(batches)
    return [batches[i:i + TRACES] for i in range(0, len(batches), TRACES)]


def collect(model, jobs, addresses):
    import nnsight
    with model.session(remote=True):
        states, first, nexts = [], [], []
        with torch.no_grad():
            for ids, rows, places in jobs:
                with model.trace(dict(input_ids=ids, attention_mask=torch.ones_like(ids))) as tracer:
                    per = []
                    for visit, layer, run in addresses:
                        for _ in tracer.iter[run]:
                            given = model.model.language_model.layers[layer].inputs[0]
                            per.append(given[0][rows, places].detach().clone().cpu())
                            if visit == 47:
                                first.append(given[1][rows, places][:, :2].detach().clone().cpu())
                    states.append(torch.stack(per, 1))
                    nexts.append(model.lm_head.output[:, -1].float().topk(5).indices.cpu())
        out = nnsight.save(dict(x=torch.cat(states), first=torch.cat(first), next=torch.cat(nexts)))
    return out


def job(tok, batch):
    ids = torch.tensor([tok(r["model_input"], add_special_tokens=False)["input_ids"] for r in batch])
    cells = [(i, p) for i, r in enumerate(batch) for p in r["positions"].values()]
    return ids, [i for i, _ in cells], [p for _, p in cells]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--set", default="reader", choices=("reader", "reader2"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    shard, shards = map(int, args.shard.split("/"))
    torch.set_num_threads(2)
    store = STORE.parent / args.set
    text = (store / "questions.jsonl").read_text()
    rows, stamp = [json.loads(line) for line in text.splitlines()], hashlib.sha256(text.encode()).hexdigest()[:12]
    from nnsight import TransformersModel
    model = TransformersModel(MODEL)
    addresses = [(v, *visit_address(model.config.text_config, v)) for v in VISITS]
    requests = plan(rows)
    if args.check:
        batch = next(b for b in requests[0] if len(b) == BATCH)
        together = collect(model, [job(model.tokenizer, batch)], addresses)
        alone = collect(model, [job(model.tokenizer, [r]) for r in batch[:12]], addresses)
        n = len(alone["x"])
        for i, v in enumerate(VISITS):
            a, b = together["x"][:n, i].float(), alone["x"][:, i].float()
            print(v, "relative gap median %.4f max %.4f" % ((g := (a - b).norm(dim=1) / b.norm(dim=1)).median(), g.max()))
        print("same likeliest next token", (together["next"][:12, 0] == alone["next"][:, 0]).float().mean().item())
        return
    out_dir = store / "states"
    out_dir.mkdir(exist_ok=True)
    todo = [(i, r) for i, r in enumerate(requests) if i % shards == shard and not (out_dir / f"{i:04d}.pt").exists()][: args.limit]
    for i, request in todo:
        for attempt in range(5):
            t = time.time()
            try:
                out = collect(model, [job(model.tokenizer, b) for b in request], addresses)
                break
            except Exception as error:
                print(i, "attempt", attempt, str(error).strip()[-500:], flush=True)
                if attempt == 4 or args.limit:
                    raise SystemExit(1)
                time.sleep(20 * 2 ** attempt)
        prompts = [r["id"] for b in request for r in b]
        cells = [(r["id"], k) for b in request for r in b for k in r["positions"]]
        if out["x"].shape != (len(cells), len(VISITS), 2304) or not out["x"].isfinite().all() or len(out["next"]) != len(prompts):
            raise ValueError(f"Bad states {tuple(out['x'].shape)} for {len(cells)} cells")
        tmp = out_dir / f"{i:04d}.tmp"
        torch.save(dict(questions=stamp, cells=cells, prompts=prompts, visits=VISITS, **out), tmp)
        tmp.replace(out_dir / f"{i:04d}.pt")
        print("saved", i, "of", len(requests), tuple(out["x"].shape), round(time.time() - t, 1), "s", flush=True)


if __name__ == "__main__":
    main()
