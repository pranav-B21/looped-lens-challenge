"""Train a swap-trained coda lens on NDIF, with NDIF's own backward pass.

    .venv/bin/python research/ndif_coda_train.py --pilot                 # 20 steps at visit 44, batch 8
    .venv/bin/python research/ndif_coda_train.py --visit 44 --steps 1200 # resumes from the saved weights

The lens at a coda visit v (42-47, layer v-24, run once): take the state entering visit v at the
prompt's one position p (its last "?", or the read position when it has none), apply

    x' = x + (x @ A) @ B + b          A [2304, r], B [r, 2304], b [2304]; B starts at zero

write x' back at p only, let the model run layers v-24..23 and its final mixing, norm and head, and
read the logits at p. With B = 0 the readout is the model's own prediction at p.

**Swap training:** a share of the rows (``--swap``) take the state at (v, p) from the previous
prompt in the session, and that prompt's target, so the edit is rewarded only for reading the state
it is given, not for re-answering the host prompt (agents/phase-1/run-on-lens.md, section 3).

**The loss** (interpretune's recipe): cross-entropy of the target's single-token forms against the
vocabulary, plus ``--lam`` times the same against the question's options only.

Each NDIF request is one ``model.session``: the parameters and the optimizer are built inside it
(agents: nnsight skill, remote-sessions-and-jobs), ``--session-steps`` optimizer steps run in it,
and the trained tensors come back. They are saved to research/data/coda_swap-v{visit}.safetensors after
every session, and the next session starts from them, so a failed request costs one session.
"""

import argparse
import json
import random
import os
import sys
import threading
import time
from pathlib import Path

import nnsight
import torch
from nnsight import TransformersModel
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "submission"))
import lenses  # noqa: E402
from collect_states import question_end  # noqa: E402
from probe_visits import variants  # noqa: E402

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
LOG = HERE / "data" / "coda_swap_train.jsonl"


def jsonl(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def prepare(tokenizer, questions):
    """Items with input ids, the one position, target forms and option forms."""
    items = []
    for q in questions:
        ids = tokenizer(q["model_input"], add_special_tokens=False)["input_ids"]
        if len(ids) - 1 != q["read_position"]:
            continue
        forms, owners = variants(tokenizer, q["options"])
        gold = q["options"].index(q["intermediate"])
        target = [f for f, o in zip(forms, owners) if o == gold]
        if not target:
            continue
        items.append({"id": q["id"], "ids": ids, "pos": question_end(tokenizer, ids, q["read_position"]),
                      "target": target, "options": forms})
    return items


def schedule(items, steps, batch, swap, rng):
    """The rows of one session, in order: (ids, pos, swapped, target forms, option forms). A swapped
    row's state and target come from the row before it."""
    rows = []
    for _ in range(steps):
        for item in rng.sample(items, batch):
            swapped = bool(rows) and rng.random() < swap
            source = rows[-1][5] if swapped else item  # the donor is the previous row's own item
            rows.append((item["ids"], item["pos"], swapped, source["target"], source["options"], item))
    return [r[:5] for r in rows]


def run_session(model, layer, rows, batch, init, lr, weight_decay, lam):
    """One NDIF request: len(rows) / batch optimizer steps. Returns the trained tensors and losses."""
    first_ids = torch.tensor([rows[0][0]])
    with model.session(remote=True):
        with model.trace({"input_ids": first_ids, "attention_mask": torch.ones_like(first_ids)}) as tracer:
            device = lenses.layers(model)[layer].input.device
            tracer.stop()
        A = torch.nn.Parameter(init["A"].to(device).float())
        B = torch.nn.Parameter(init["B"].to(device).float())
        b = torch.nn.Parameter(init["b"].to(device).float())
        optimizer = torch.optim.AdamW([A, B, b], lr=lr, weight_decay=weight_decay)
        losses = nnsight.save([])
        carried = None
        total = 0.0
        for n, (ids, pos, swapped, target, options) in enumerate(rows):
            ids = torch.tensor([ids])
            with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}):
                h = lenses.layers(model)[layer].input  # the state entering the visit: [1, tokens, hidden]
                own = h[0, pos].detach().float()
                x = carried if swapped else own
                edited = x + (x @ A) @ B + b
                mask = torch.zeros(h.shape[1], 1, device=h.device, dtype=torch.float32)
                mask[pos] = 1.0
                # Replace the input (a write into it would cut the graph): only position pos changes.
                lenses.layers(model)[layer].input = (h.float() + mask * (edited - own)).to(h.dtype)
                logits = model.output.logits[0, pos].float()
                target_ids = torch.tensor(target, device=logits.device)
                option_ids = torch.tensor(options, device=logits.device)
                gold = torch.logsumexp(logits[target_ids], -1)
                loss = (torch.logsumexp(logits, -1) - gold) + lam * (torch.logsumexp(logits[option_ids], -1) - gold)
                (loss / batch).backward()
                carried = own
            total += loss.item()
            if (n + 1) % batch == 0:
                optimizer.step()
                optimizer.zero_grad()
                losses.append(total / batch)
                total = 0.0
        trained_A = A.detach().cpu().save()
        trained_B = B.detach().cpu().save()
        trained_b = b.detach().cpu().save()
    return {"A": trained_A, "B": trained_B, "b": trained_b}, list(losses)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--visit", type=int, default=44, help="a coda visit, 42-47")
    parser.add_argument("--steps", type=int, default=1200, help="total optimizer steps for this visit")
    parser.add_argument("--session-steps", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--lam", type=float, default=1.0)
    parser.add_argument("--swap", type=float, default=0.5)
    parser.add_argument("--session-timeout", type=int, default=900, help="seconds before a session is abandoned and retried")
    parser.add_argument("--pilot", action="store_true", help="20 steps at batch 8, in one session; saves nothing")
    args = parser.parse_args()
    if args.pilot:
        args.steps, args.session_steps, args.batch = 20, 20, 8
    assert 42 <= args.visit <= 47, "a coda visit"

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = TransformersModel(MODEL_ID)
    nnsight.register(lenses)
    layer, run = lenses.visit_address(model.config.text_config, args.visit)
    assert run == 0
    questions = jsonl(HERE / "data" / "train" / "questions.jsonl") + jsonl(HERE / "data" / "broad" / "questions.jsonl")
    items = prepare(tokenizer, questions)
    print(f"visit {args.visit} (layer {layer}): {len(items)} training questions", flush=True)

    key = f"coda.v{args.visit}"
    WEIGHTS = HERE / "data" / f"coda_swap-v{args.visit}.safetensors"  # one file per visit: visits train in parallel
    saved = load_file(str(WEIGHTS)) if WEIGHTS.exists() else {}
    done = int(saved[f"{key}.steps"].item()) if f"{key}.steps" in saved and not args.pilot else 0
    if done and not args.pilot:
        init = {n: saved[f"{key}.{n}"].float() for n in ("A", "B", "b")}
    else:
        g = torch.Generator().manual_seed(args.visit)
        init = {"A": torch.randn(2304, args.rank, generator=g) / 2304**0.5, "B": torch.zeros(args.rank, 2304), "b": torch.zeros(2304)}
    rng = random.Random(1000 * args.visit + done)

    while done < args.steps:
        steps = min(args.session_steps, args.steps - done)
        rows = schedule(items, steps, args.batch, args.swap, rng)
        began = time.monotonic()
        for attempt in range(3):
            # A watchdog: NDIF has left jobs "dispatched" for hours with no answer (12-01 22:57).
            # A session that has not answered in --session-timeout seconds is abandoned (its thread
            # is left behind) and retried from the same weights.
            box = {}

            def work():
                try:
                    box["result"] = run_session(model, layer, rows, args.batch, init, args.lr, args.weight_decay, args.lam)
                except BaseException as error:  # reported below
                    box["error"] = error

            worker = threading.Thread(target=work, daemon=True)
            worker.start()
            worker.join(timeout=args.session_timeout)
            if "result" in box:
                init, losses = box["result"]
                break
            reason = f"no answer after {args.session_timeout}s" if worker.is_alive() else f"{type(box['error']).__name__}: {str(box['error'])[-400:]}"
            print(f"session failed (attempt {attempt + 1}): {reason}", flush=True)
            time.sleep(30 * (attempt + 1))
        else:
            sys.exit("three failed sessions; the saved weights are kept")
        seconds = time.monotonic() - began
        done += steps
        record = {"visit": args.visit, "steps_done": done, "seconds": round(seconds, 1), "per_step": round(seconds / steps, 2),
                  "loss_first": round(losses[0], 3), "loss_last": round(losses[-1], 3), "pilot": args.pilot,
                  "edit_norm": round(float(((init["A"] @ init["B"]).norm())), 3)}
        print(json.dumps(record), flush=True)
        print("  losses: " + " ".join(f"{x:.2f}" for x in losses), flush=True)
        with open(LOG, "a") as f:
            f.write(json.dumps(record) + "\n")
        if args.pilot:
            break
        saved = load_file(str(WEIGHTS)) if WEIGHTS.exists() else {}
        for n in ("A", "B", "b"):
            saved[f"{key}.{n}"] = init[n].float().contiguous()
        saved[f"{key}.steps"] = torch.tensor([done])
        save_file(saved, str(WEIGHTS))


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)  # an abandoned session's thread must not keep the process alive
