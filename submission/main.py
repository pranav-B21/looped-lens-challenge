"""Lens v9: one readout per question, at visit 46, read at the question's last "?".

The leaderboard starts this file once per dataset, with these environment variables set:

    DATASET_NAME   the dataset's name
    DATASET_PATH   a directory holding questions.jsonl, the questions to read (see questions.py)
    OUTPUT_DIR     where readouts.jsonl goes
    MODEL_ID       the model being read
    NDIF_API_KEY, NDIF_HOST, HF_TOKEN   your credentials; nnsight and huggingface_hub read them

**The position:** every question is read at one token position, its last "?" before the read
position, or the read position itself when it has none (a punctuation rule, as LENS_RULES.md
allows). The state there names the question's intermediate more often than the read position.

**The readout:** one, labelled 46. It fuses two lenses applied to the state entering visit 46 at
that position, in one forward pass of two copies of the prompt:
- the plain logit lens (lenses.logit_lens), on the untouched copy;
- the swap-trained coda lens: a trained low-rank edit of that state (lenses.coda_edit), written
  back at the position, after which the model runs its own remaining coda layers and head on the
  edited copy. It was trained on NDIF on our own questions, half of the time with another prompt's
  state swapped in and that prompt's target, so that it names what the state holds rather than
  answering the prompt again (research/ndif_coda_train.py; swap audit in research/ndif_coda_eval.py).
The two top-ten lists are fused locally (lenses.fuse, the logit lens weighted 2), with the same rule
for every question. Tokens that cannot name anything are left out (lenses.junk_ids).

The edit's weights (coda_v46.safetensors, about 0.3 MB) travel in each request.
"""

import os
import sys
from pathlib import Path
import threading
import time

import nnsight
import torch
from nnsight import TransformersModel
from safetensors.torch import load_file
from transformers import AutoTokenizer

import lenses
import questions

MODEL_ID = os.environ["MODEL_ID"]

# The one visit read, its coda lens, and how its two lenses are fused.
VISIT = 46
CODA_NAME = "coda.v46"
CODA_FILE = Path(__file__).resolve().parent / "coda_v46.safetensors"
LOGIT_WEIGHT = 2.0  # the logit lens's weight in the fusion; the coda lens's is 1
assert questions.MAX_LAYERS >= 1
# Tokens that cannot name an option (punctuation, whitespace, chat markup) are left out of every
# readout, so that the ten places go to tokens that can (lenses.junk_ids).
TOP = 10  # tokens reported
# One NDIF request runs this many forward passes. A scored dataset (90-100 questions) fits in one,
# so it waits in NDIF's queue once; only ten token ids per question come back. Overridden by
# LENS_QUESTIONS_PER_REQUEST, so that a local test can make the run send several requests.
QUESTIONS_PER_REQUEST = int(os.environ.get("LENS_QUESTIONS_PER_REQUEST", 50))  # 2 rows each; well under NDIF's 600 s job limit

# Robustness. The leaderboard gives all four datasets 45 minutes together and fails the whole
# submission if one run errors. A request that fails with an error is retried. One that has no
# answer yet is waited for until this dataset's budget runs out, not resent: a resent request
# joins the back of NDIF's queue, which under load only makes the wait longer. When the budget
# runs out the questions read so far are written and the run still exits cleanly.
ATTEMPTS = 3  # tries per request, after errors
DATASET_BUDGET = 10 * 60  # seconds for this whole dataset; four of them must fit in 45 minutes


STARTED = time.monotonic()
nnsight.register(lenses)  # the lens functions run on NDIF, so they are shipped with each request
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
items = questions.load(tokenizer)
model = TransformersModel(MODEL_ID)
# lm_head scores the unpadded vocabulary.
junk = torch.tensor(lenses.junk_ids(tokenizer, model.config.text_config.unpadded_vocab_size))


layer, run = lenses.visit_address(model.config.text_config, VISIT)  # layer 22, its only run
weights = load_file(str(CODA_FILE))  # sent with each request (about 0.3 MB)


def read_position(item) -> int:
    """The question's last "?" before its read position, or the read position when there is none."""
    for i in range(item.position - 1, -1, -1):
        if "?" in tokenizer.decode([item.ids[i]]):
            return i
    return item.position


def read_batch(batch):
    """One NDIF request: one forward pass of two copies per question; two top-ten lists back."""
    inputs = [(torch.tensor([item.ids]), read_position(item)) for item in batch]
    best = []
    with model.session(remote=True):
        for ids, position in inputs:
            rows = ids.repeat(2, 1)  # row 0 gets the coda lens's edit; row 1 stays untouched
            with model.trace({"input_ids": rows, "attention_mask": torch.ones_like(rows)}) as tracer:
                for _ in tracer.iter[run]:
                    h = lenses.layers(model)[layer].input  # the state entering visit 46: [2, tokens, hidden]
                    plain = lenses.top_tokens(lenses.logit_lens(model, h[1, position]), junk, TOP).cpu()
                    edited = h.clone()
                    edited[0, position] = lenses.coda_edit(h[0, position], weights, CODA_NAME)
                    lenses.layers(model)[layer].input = edited
                coda = lenses.top_tokens(model.output.logits[0, position], junk, TOP).cpu()
            best.append((coda, plain))
        best = nnsight.save(best)
    if len(best) != len(batch):
        raise RuntimeError(f"the request returned {len(best)} results for {len(batch)} questions")
    return best


abandoned = False  # whether a hung request was left running in a background thread


def read_with_retries(batch):
    """``read_batch`` with a timeout and retries. Returns None when every attempt failed."""
    global abandoned
    for attempt in range(1, ATTEMPTS + 1):
        remaining = DATASET_BUDGET - (time.monotonic() - STARTED)
        if remaining < 30:
            print(f"{questions.DATASET}: out of time, not sending more requests", flush=True)
            return None
        result = {}

        def run():
            try:
                result["best"] = read_batch(batch)
            except BaseException as error:  # reported below; a thread cannot raise into the caller
                result["error"] = error

        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        worker.join(timeout=remaining)
        if "best" in result:
            return result["best"]
        if worker.is_alive():
            abandoned = True
            print(f"{questions.DATASET}: no answer within the budget ({remaining:.0f}s)", file=sys.stderr, flush=True)
            return None
        reason = f"{type(result['error']).__name__}: {result['error']}"
        print(f"{questions.DATASET}: request failed (attempt {attempt} of {ATTEMPTS}): {reason}", file=sys.stderr, flush=True)
        if attempt < ATTEMPTS:
            time.sleep(5 * attempt)
    return None


readouts = {}
for start in range(0, len(items), QUESTIONS_PER_REQUEST):
    batch = items[start : start + QUESTIONS_PER_REQUEST]
    best = read_with_retries(batch)
    if best is None:
        print(f"{questions.DATASET}: giving up on questions {start} to {start + len(batch) - 1}", file=sys.stderr, flush=True)
        continue
    for item, (coda, plain) in zip(batch, best):
        fused = lenses.fuse(coda.tolist(), plain.tolist(), LOGIT_WEIGHT, TOP)
        readouts[item.id] = [{"layer": VISIT, "tokens": questions.token_strings(tokenizer, fused)}]
    print(f"{questions.DATASET}: read {min(start + QUESTIONS_PER_REQUEST, len(items))} of {len(items)} questions", flush=True)

questions.OUTPUT.parent.mkdir(parents=True, exist_ok=True)
questions.write(items, readouts)
print(f"{questions.DATASET}: wrote {len(readouts)} of {len(items)} questions at visit {VISIT} "
      f"(coda lens fused with the logit lens) in {time.monotonic() - STARTED:.0f}s", flush=True)
sys.stdout.flush()
sys.stderr.flush()
# A request abandoned while it hung, or a connection nnsight leaves open, can keep the interpreter
# from exiting; the readouts are written, so leave now.
os._exit(0)
