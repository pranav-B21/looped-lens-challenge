"""Collect the panel's states on NDIF and, in the same requests, the exit-edit readouts.

    kinds_collect.py --shard 0/2 [--limit 1]     finished files are skipped, so a rerun resumes

A file holds, for each read position of up to SIZE prompts: h at VISITS and the first two stored blocks
(the later blocks are h at 24, 36 and 42), plus top-40 ids for every (visit, route, edit) in RUNS.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runner.lens import visit_address

STORE = Path(__file__).resolve().parent / "data" / "wsb"
MODEL = "thinkingmachines/Inkling-2-Mini"
VISITS = (12, 24, 27, 29, 36, 42, 43, 44, 45, 46, 47)
READ = VISITS[1:]
RUNS = [(v, r, e) for v in READ for r in (("coda", "block") if v < 42 else ("coda",)) for e in (None, f"X{v}")]
RUNS += [(v, "coda", f"NX{v}") for v in (36, 43, 44, 45, 46, 47)] + [(36, "block", "NX36")]
EDITS = "https://huggingface.co/SabaPivot/inkling2-mini-lens-translator/resolve/64aa310c3b/exit_v10.safetensors"
EDITS4 = "https://huggingface.co/SabaPivot/inkling2-mini-lens-translator/resolve/d8fecd955a/exit_v4.safetensors"
SIZE = 40


def blocks_at(h, first, visit):
    """The stored blocks a visit is handed, rebuilt from saved states. h: {visit: [n, d]}, first: [n, 2, d]."""
    later = [24] if visit in (27, 29) else [36] if visit == 42 else [36, 42] if visit > 42 else []
    return torch.cat([first, *[h[v][:, None].to(first.device) for v in later]], 1)


def fetch(url):
    import urllib.request
    import safetensors.torch
    with urllib.request.urlopen(url, timeout=120) as response:
        return safetensors.torch.load(response.read())


def collect(model, batch, addresses, decode):
    import nnsight
    import exit_run
    with model.session(remote=True):
        with model.trace(batch[0][0]) as tracer:  # which GPU each module is on
            where, lm = {}, model.model.language_model
            for i in range(12, 24):
                where[i] = lm.layers[i].inputs[0][0].device
            where["mix"] = lm.final_input.inputs[0][1].device
            where["norm"], where["head"] = lm.norm.input.device, model.lm_head.input.device
        states, first, check = [], [], []
        for tensors, positions in batch:
            with model.trace(tensors) as tracer:
                per = []
                for visit, layer, run in addresses:
                    for _ in tracer.iter[run]:
                        given = model.model.language_model.layers[layer].inputs[0]
                        per.append(given[0][0, positions].detach().clone().cpu())
                        if visit == 47:
                            b = given[1][0, positions].detach().clone().cpu()
                states.append(torch.stack(per, 1))
                first.append(b[:, :2])
                check.append(b[:, 2:])
        x, first, check = torch.cat(states), torch.cat(first), torch.cat(check)
        with torch.no_grad():
            h = {v: x[:, i] for i, v in enumerate(VISITS)}
            weights, v4 = fetch(EDITS), fetch(EDITS4)
            weights["X36.U"], weights["X36.V"], weights["X36.c"] = v4["X36.U"], v4["X36.V"], v4["X36.c"]
            tops = []
            for visit, route, name in RUNS:
                start = exit_run.edited(h[visit], weights, name)
                tops.append(exit_run.run(model, start, blocks_at(h, first, visit), visit, route, where, decode))
            tops = torch.stack(tops, 1)
        out = nnsight.save(dict(x=x, first=first, tops=tops, gap=(check - torch.stack([h[36], h[42]], 1)).abs().max()))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--decode", choices=("mix", "own"), default="mix")
    args = parser.parse_args()
    i, n = map(int, args.shard.split("/"))
    torch.set_num_threads(2)
    rows = [json.loads(line) for line in open(STORE / "panel.jsonl")]
    out_dir = STORE / ("states" if args.decode == "mix" else "states_own")
    out_dir.mkdir(exist_ok=True)
    jobs = [(s, rows[s:s + SIZE]) for s in range(0, len(rows), SIZE)][i::n]
    jobs = [j for j in jobs if not (out_dir / f"{j[0]:05d}.pt").exists()][: args.limit]
    import nnsight
    from nnsight import TransformersModel
    import exit_run
    nnsight.register(exit_run)
    model = TransformersModel(MODEL)
    addresses = [(v, *visit_address(model.config.text_config, v)) for v in VISITS]
    for start, part in jobs:
        batch = []
        for r in part:
            ids = model.tokenizer(r["model_input"], add_special_tokens=False)["input_ids"]
            batch.append((dict(input_ids=torch.tensor([ids]), attention_mask=torch.ones(1, len(ids), dtype=torch.long)), list(r["positions"].values())))
        for attempt in range(4):
            t = time.time()
            try:
                out = collect(model, batch, addresses, args.decode)
                break
            except Exception as error:
                print(start, "attempt", attempt, str(error).strip()[-700:], flush=True)
                if attempt == 3 or args.limit:
                    raise SystemExit(1)
                time.sleep(20 * 2 ** attempt)
        cells = [(r["id"], k) for r in part for k in r["positions"]]
        if out["x"].shape != (len(cells), len(VISITS), 2304) or not out["x"].isfinite().all():
            raise ValueError(f"Bad states {tuple(out['x'].shape)}")
        tmp = out_dir / f"{start:05d}.tmp"
        torch.save(dict(cells=cells, visits=VISITS, runs=RUNS, **out), tmp)
        tmp.replace(out_dir / f"{start:05d}.pt")
        print(start, tuple(out["x"].shape), "block gap", float(out["gap"]), round(time.time() - t, 1), "s", flush=True)


if __name__ == "__main__":
    main()
