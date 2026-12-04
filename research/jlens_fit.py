"""Stage 1 of agents/neuron-basis.md: fit the J-lens of Inkling 2 Mini at all 48 visits, on NDIF.

    .venv/bin/python research/jlens_fit.py --prompts 24 --tokens 64 --shard 0/2   # run two shards in parallel
    .venv/bin/python research/jlens_fit.py --prompts 24 --tokens 64 --assemble     # chunks -> one J file

    J_v = mean over prompts and source positions t of  sum over t' >= t of  d final[t'] / d out_v[t]

with out_v the output of visit v and `final` the input of the final norm (the output of
`final_input`), as in github.com/anthropics/jacobian-lens. Lens readout: lm_head(norm(J_v h)).
Method and costs: research/jlens_smoke.py and agents/log-2026-12-01-claude-j-lens.md (Stage 0).

**Jobs are split by output rows.** One NDIF request (a `model.session`) computes rows
[k*chunk, (k+1)*chunk) of every J_v, for every prompt, averaged on NDIF, and returns
[48, chunk, 2304] in float16. Each prompt is one trace, replicated --dim-batch times, with
chunk / dim-batch backward passes. Finished chunks are saved under research/data/jlens/fit-P{P}-T{T}/
and skipped on a rerun, so a failed request costs one chunk.

The fitting text is generic (WikiText-103 passages, research/data/jlens/wikitext_prompts.json): no
questions and no answers.
"""

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

import nnsight
import torch
from nnsight import TransformersModel
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "submission"))
import lenses  # noqa: E402

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
DATA = HERE / "data" / "jlens"
SKIP_FIRST = 16
HIDDEN = 2304


def run_chunk(model, addresses, prompts, positions, first_dim, chunk, B):
    """One NDIF request: rows first_dim .. first_dim+chunk of J at every visit, mean over prompts."""
    n_sub = chunk // B
    with model.session(remote=True):
        acc = None
        for ids in prompts:
            input_ids = torch.tensor([ids] * B)
            with model.trace({"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}) as tracer:
                probes = []
                for layer, run in addresses:  # every visit, in the order the model runs them
                    for _ in tracer.iter[run]:
                        out = lenses.layers(model)[layer].output
                        probe = torch.nn.Parameter(torch.zeros(out.shape, device=out.device, dtype=torch.float32))
                        lenses.layers(model)[layer].output = out + probe.to(out.dtype)
                        probes.append(probe)
                target = model.model.language_model.norm.input  # [B, T, hidden]
                if acc is None:
                    acc = torch.zeros(len(probes), chunk, HIDDEN, device=target.device, dtype=torch.float32)
                pos_t = torch.tensor(positions, device=target.device)
                rr = torch.arange(B, device=target.device)
                for p in range(n_sub):
                    cot = torch.zeros_like(target)
                    cot[rr[:, None], pos_t[None, :], (first_dim + p * B + rr)[:, None]] = 1.0
                    (target * cot).sum().backward(retain_graph=p < n_sub - 1)
                    rows = torch.stack([q.grad[:, pos_t.to(q.device), :].mean(1).to(target.device) for q in probes])
                    acc[:, p * B : (p + 1) * B] += rows
                    for q in probes:
                        q.grad = None
        result = (acc / len(prompts)).half().cpu().save()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompts", type=int, default=24)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--chunk", type=int, default=128, help="output rows per request (a multiple of --dim-batch)")
    parser.add_argument("--dim-batch", type=int, default=8)
    parser.add_argument("--shard", default="0/1", help="i/n: this process takes chunks k with k %% n == i")
    parser.add_argument("--session-timeout", type=int, default=900)
    parser.add_argument("--assemble", action="store_true")
    args = parser.parse_args()
    assert args.chunk % args.dim_batch == 0 and HIDDEN % args.chunk == 0
    out_dir = DATA / f"fit-P{args.prompts}-T{args.tokens}"
    n_chunks = HIDDEN // args.chunk

    if args.assemble:
        parts = [torch.load(out_dir / f"chunk-{k:02d}.pt") for k in range(n_chunks)]
        J = torch.cat([p["rows"] for p in parts], dim=1)  # [48, 2304 (output), 2304 (input)]
        torch.save({"J": J, "prompts": args.prompts, "tokens": args.tokens,
                    "note": "J[v] maps the output of visit v to the input of the final norm"}, DATA / f"J-P{args.prompts}-T{args.tokens}.pt")
        print(f"assembled {tuple(J.shape)}, finite: {bool(torch.isfinite(J).all())}")
        return

    shard, n_shards = map(int, args.shard.split("/"))
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = TransformersModel(MODEL_ID)
    nnsight.register(lenses)
    config = model.config.text_config
    n_visits = config.num_hidden_layers + (config.loop_layer_index_end - config.loop_layer_index_start) * (config.loop_num_passes - 1)
    addresses = [lenses.visit_address(config, v) for v in range(n_visits)]
    texts = json.load(open(DATA / "wikitext_prompts.json"))
    prompts = [tokenizer(t, add_special_tokens=False)["input_ids"][: args.tokens] for t in texts[: args.prompts]]
    assert all(len(p) == args.tokens for p in prompts)
    positions = list(range(SKIP_FIRST, args.tokens - 1))
    out_dir.mkdir(parents=True, exist_ok=True)

    for k in range(shard, n_chunks, n_shards):
        path = out_dir / f"chunk-{k:02d}.pt"
        if path.exists():
            continue
        began = time.monotonic()
        for attempt in range(4):
            box = {}

            def work():
                try:
                    box["rows"] = run_chunk(model, addresses, prompts, positions, k * args.chunk, args.chunk, args.dim_batch)
                except BaseException as error:  # reported below
                    box["error"] = error

            worker = threading.Thread(target=work, daemon=True)
            worker.start()
            worker.join(timeout=args.session_timeout)
            if "rows" in box:
                break
            reason = f"no answer after {args.session_timeout}s" if worker.is_alive() else f"{type(box['error']).__name__}: {str(box['error'])[-300:]}"
            print(f"chunk {k} failed (attempt {attempt + 1}): {reason}", flush=True)
            time.sleep(30 * (attempt + 1))
        else:
            sys.exit(f"chunk {k}: four failed requests; finished chunks are kept")
        rows = box["rows"]
        torch.save({"rows": rows, "first_dim": k * args.chunk}, path)
        print(json.dumps({"chunk": k, "seconds": round(time.monotonic() - began, 1), "finite": bool(torch.isfinite(rows).all()),
                          "shape": list(rows.shape)}), flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)  # an abandoned request's thread must not keep the process alive
