"""Stage 0 of agents/neuron-basis.md: can NDIF compute J-lens Jacobian rows through Inkling's loop?

    .venv/bin/python research/jlens_smoke.py --passes 1            # one backward: does it run at all?
    .venv/bin/python research/jlens_smoke.py --passes 4 --tokens 128

The J-lens (Gurnee et al. 2026; reference code github.com/anthropics/jacobian-lens) maps the state
at visit v to the model's final pre-norm state:

    J_v = mean over source positions t of  sum over t' >= t of  d final[t'] / d h_v[t]

and reads it as lm_head(norm(J_v h)). Here the source state h_v is the input of the layer at visit v
(what our lenses read, lenses.visit_address) and the target is the input of the final norm, the
output of `final_input`, where every block's path joins.

As in the reference code, the prompt is replicated --dim-batch times, and each backward pass takes a
one-hot cotangent per batch row, set at every valid target position, so one backward gives
--dim-batch rows of J at all 48 visits at once. The full matrix needs 2304 / dim-batch backward
passes per prompt; this script runs --passes of them and returns the rows, so that their cost
(NDIF's reported runtime and peak memory), finiteness and structure can be checked.
"""

import argparse
import json
import sys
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
OUT = HERE / "data" / "jlens"
SKIP_FIRST = 16  # attention-sink positions, as in the reference code

# Generic text: no questions, no answers.
TEXT = (
    "The river runs through a wide valley before it reaches the coast. In spring the snow on the "
    "mountains melts, and the water rises quickly, flooding the low fields along its banks. Farmers "
    "in the region have long planted crops that can survive a few weeks under water, and the old "
    "villages were built on small hills for the same reason. In the last century engineers built a "
    "series of dams upstream, which made the floods smaller but also changed the soil, because less "
    "silt now reaches the fields each year. Some families moved to the towns, where new factories "
    "offered steady work, while others stayed and changed what they grew. Today the valley is known "
    "for its orchards, its quiet roads and a small museum that tells the story of the floods."
)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--passes", type=int, default=1, help="backward passes to run (dim-batch rows each)")
    parser.add_argument("--dim-batch", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--first-dim", type=int, default=2024, help="the first output coordinate (2027 is Goodfire's)")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = TransformersModel(MODEL_ID)
    nnsight.register(lenses)
    config = model.config.text_config
    n_visits = config.num_hidden_layers + (config.loop_layer_index_end - config.loop_layer_index_start) * (config.loop_num_passes - 1)
    addresses = [lenses.visit_address(config, v) for v in range(n_visits)]

    ids = tokenizer(TEXT, add_special_tokens=False)["input_ids"][: args.tokens]
    T, B = len(ids), args.dim_batch
    assert T > SKIP_FIRST + 2, "the prompt is too short"
    input_ids = torch.tensor([ids] * B)
    positions = list(range(SKIP_FIRST, T - 1))  # valid source and target positions (the reference drops the last)
    dims = list(range(args.first_dim, args.first_dim + args.passes * B))
    print(f"{T} tokens x {B} rows, {n_visits} visits, {args.passes} backward pass(es), output dims {dims[0]}-{dims[-1]}", flush=True)

    began = time.monotonic()
    with model.trace({"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}, remote=True) as tracer:
        # A zero probe parameter is added to the output of every visit; the gradient of the target
        # with respect to a probe is the row of J for that visit's output state. (Reading .grad on
        # the activations themselves fails: the inputs of visits 6, 18 and 30 are one tensor, the
        # prelude's output, and NDIF refuses torch.autograd.grad.) The output of visit u is the
        # input of visit u+1, except at pass ends (17, 29), whose outputs reach later passes only
        # as messages; the input of visits 6, 18 and 30 is the output of visit 5.
        probes = []
        for n, (layer, run) in enumerate(addresses):
            for _ in tracer.iter[run]:
                out = lenses.layers(model)[layer].output
                if n == 0:
                    info = nnsight.save({})
                    info["dtype"] = str(out.dtype)
                    info["out_requires_grad"] = bool(out.requires_grad)
                probe = torch.nn.Parameter(torch.zeros(out.shape, device=out.device, dtype=torch.float32))
                lenses.layers(model)[layer].output = out + probe.to(out.dtype)
                probes.append(probe)
        target = model.model.language_model.norm.input  # final_input's output: [B, T, hidden], float32
        info["devices"] = sorted({str(q.device) for q in probes} | {str(target.device)})

        pos_t = torch.tensor(positions, device=target.device)
        rr = torch.arange(B, device=target.device)
        rows = nnsight.save([])  # per pass: [visits, B, hidden] float32 on the CPU
        for p in range(args.passes):
            cot = torch.zeros_like(target)
            cot[rr[:, None], pos_t[None, :], (dims[0] + p * B + rr)[:, None]] = 1.0
            (target * cot).sum().backward(retain_graph=p < args.passes - 1)
            rows.append(torch.stack([q.grad[:, pos_t.to(q.device), :].mean(1).to(target.device) for q in probes]).cpu())
            for q in probes:
                q.grad = None
    wall = time.monotonic() - began
    meta = tracer.backend.meta if hasattr(tracer.backend, "meta") else {}
    meta = dict(meta) if meta else {}

    J = torch.cat(list(rows), dim=1)  # [visits, rows, hidden]: J_v[dims, :]
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"smoke-T{T}-p{args.passes}"
    torch.save({"rows": J, "dims": dims, "tokens": T, "dim_batch": B}, OUT / f"{tag}.pt")

    report = {"tokens": T, "dim_batch": B, "passes": args.passes, "wall_s": round(wall, 1), "meta": {k: str(v) for k, v in meta.items()}, **dict(info)}
    finite = bool(torch.isfinite(J).all())
    norms = J.norm(dim=-1).mean(-1)  # per visit
    diag = torch.stack([J[:, i, d].abs() for i, d in enumerate(dims)], -1).mean(-1)
    off = J.abs().mean((-1, -2))
    report.update({"finite": finite,
                   "row_norm_by_visit": [round(float(x), 4) for x in norms],
                   "diag_over_mean_abs_by_visit": [round(float(d / o), 1) for d, o in zip(diag, off)]})
    # Same layer, three passes: the rows must differ, or tracer.iter did not pick the runs apart.
    layer10 = [v for v, (l, _) in enumerate(addresses) if l == 10]
    cos = lambda a, b: float(torch.nn.functional.cosine_similarity(J[a].flatten(), J[b].flatten(), dim=0))
    report["layer10_visits"] = layer10
    report["layer10_cosines"] = [round(cos(layer10[0], layer10[1]), 3), round(cos(layer10[1], layer10[2]), 3)]
    print(json.dumps(report, indent=1), flush=True)
    with open(OUT / "smoke.jsonl", "a") as f:
        f.write(json.dumps(report) + "\n")


if __name__ == "__main__":
    main()
