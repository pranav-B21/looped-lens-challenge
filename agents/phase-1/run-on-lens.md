# What it would take to build a run-on lens

A deep dive written on 2026-11-30, for deciding whether, and how, to build one. Nothing here is
built yet. The overview of other teams' methods is in `agents/phase-1/methods.md`. This file covers how
the run-on lens works in detail, what building one would require from us, and the risks.

**Bottom line:**
- A run-on lens needs four things we do not have:
  1. a GPU that holds the whole model and can backpropagate through it;
  2. about 10,000 training prompts the model answers correctly;
  3. a new NDIF readout that runs one batch row per visit;
  4. our own swap audit.
- We have about 4 days. Phase 1 closes Friday 2026-12-04 at 23:59 AoE, and **the last
  submission is the one that counts**, not the best.
- The method is allowed by the rules as written. But the method's own authors measured that, at
  visits 34–40, it does not read the state. `LENS_RULES.md` says to ask on the Discord before
  building anything near a line. **This is near a line.**

## Sources (all read 2026-11-30)

| Source | What it adds |
|---|---|
| The challenge page, "Rule clarifications" and "Updates" | The rule that allows running later layers. The Phase 1 deadline and "last submission counts". |
| interpretune, GitHub issue `interpretune/interpretune#1168` (19 comments; newest 2026-11-30 23:11 UTC) | The full research log. Hardware, the NDIF limits, entry-by-entry scores, the board's network failure. |
| `speediedan/looped-lens-20261130T1843` (V28), `…0953`, `…0952` model cards | Exact form, shapes, loss, steps and data of their mid-loop and skip-to-coda edits. |
| `mlyang721/inkling2-gated-translator-lens` model card (team mingly) | The original restart maps, **their own swap tests**, and swap-trained coda maps that do read the state. |
| `Luciano665/residual-scream-looped-lens` model card | A second implementation, trained on a rented A100 80 GB, with 47k prompts and a 0.914 board score. |
| `waka.mx/loops/state/` and `waka.mx/loops-snapshots/audit_lens.py` | The critique, and the four-check audit script. |
| `transformers/models/inkling2_loop/modeling_inkling2_loop.py` in our `.venv` | What a "state" is in code. |

## 1. What the lens computes

At one token position `p` (the read position, or the last `?` for chat questions) and one
visit `v` in the loop's third pass (visits 30–41, layers 6–17, `tracer.iter[2]`):

```
x   = output of layer L at pass 3, position p          # "the state leaving visit v", shape [2304]
x'  = x + (x @ A_v) @ B_v + b_v                         # A_v [2304,32], B_v [32,2304], b_v [2304]
      (mingly / Residual Scream work at unit RMS:  x' = rms(x) * (x/rms(x) + ((x/rms(x)) @ X) @ Y + z))
put x' back at position p, and let the model run on:
      the rest of pass 3 (layers L+1..17, with their cross-pass messages as the model computes them),
      the coda (layers 18..23), the final norm, the unembedding
readout(v) = top 10 of the model's final logits at position p    (junk filter as now)
```

- **With `A = B = b = 0`, the readout is the model's own next-token prediction.** All the
  "reading" is in the edit.
- **In code, the state is one tensor.** `Inkling2LoopSlidingDecoderLayer.forward` returns a
  single tensor, the partial block residual, so the edit is a write to
  `layers[L].output[row, p]` inside `tracer.iter[2]`.
  - The completed blocks (`block_states`) and the previous pass's messages at `p` are **not**
    edited. The later layers still see the host's versions of them, a second way for them to
    re-derive the answer (interpretune, issue comment of 2026-11-23).
- **Three variants have been published:**

  | Variant | Edit point | What runs after | Who |
  |---|---|---|---|
  | Mid-loop | output of layer L, pass 3 | layers L+1..17, then coda | interpretune V25/V28, mingly `general_u*`, Residual Scream |
  | Skip-to-coda | state from visit ≤ 41 written over layer 17's pass-3 output | coda 18..23 only | interpretune V23A2 (board 0.80, D 0.50) |
  | Coda | output of a coda layer (42–46) | the remaining coda layers | mingly `lens3`, swap-trained |

- **The visits the leaders use:**
  - interpretune V28: 36, 37, 38, 39, 40;
  - mingly and Residual Scream: 34, 36, 38, 39, 40.
  - Five readouts, all at one position. Each is labelled with its own visit, as the rules require.

## 2. Why it scores so much higher than our lens

interpretune ran the cleanest comparison: the same team, data and objective, changing only the
readout form.

| Entry | Readout | Board mean | A / B / C / D |
|---|---|---|---|
| V19 | trained logit-lens readers, visits 42–46 (our kind) | 0.625 | 0.57 / 0.91 / 0.79 / 0.23 |
| V23A2 | skip-to-coda, 34–41 | 0.803 | 0.75 / 1.00 / 0.96 / 0.50 |
| V25 | mid-loop at 36/38/40, 1,200 steps | 0.928 | 0.83 / 1.00 / 0.98 / 0.90 |
| V28 | mid-loop at 36–40 | 0.935 | 0.86 / 1.00 / 0.98 / 0.90 |

Our v8 is 0.586 (D 0.26), almost the same as their V19. That matches our own dead end at
visits 30–42 (`log-2026-11-30-claude-mid-visits.md`): interpretune's direct readers at 38–40
scored 0.170 on their held-out objective, against 0.586 at 42–46.

**Training longer mattered:** 1,200 steps against 300 moved D from 0.51 to 0.90.

## 3. Why it is contested: the measured evidence

This comes from the method's own inventor (mingly's card), not only from its critic:

| Map | Swap test: donor / host (share of pairs) | Edit size vs state |
|---|---|---|
| Restart maps, visits 34/38/40, plain arithmetic & two-hop | 0.00–0.02 / 0.84–1.00 | — |
| Restart maps, one-word chat questions & chat sums | 0.00 / 0.99–1.00 | — |
| `general_u3b5` restart maps, visits 34–40 | 0.00–0.01 / 0.79–1.00 | **1.6×–6.8×**, nearly the same for every prompt |
| Skip-to-coda, visits 24–40 | 0.00 / 0.95–1.00 | — |
| **Swap-trained coda maps, visits 44–46** | **0.92–1.00 / 0.00–0.08** | 0.5×–1.6× |

- **The swap test:** prompt A's state (the donor) is put into prompt B's forward pass (the host).
  A lens that reads the state should then name A's concept.
- **Restart maps name the host's concept.** They make the later layers answer the prompt again.
  mingly says so directly: a restart readout "does not show that the state at that visit holds
  the intermediate".
- **The edit is large and nearly constant.** That is close to a fixed instruction vector: "name
  the intermediate of whatever question you are looking at".
- **Swap-trained coda maps pass the test.** In half of their training batches the state came from
  another prompt, and the target was that prompt's concept. That is the honest version, at late
  visits.

**What the rules say today:**
- "A lens may run the model's own later layers on that state, as a coda lens does; the model's own
  attention then sees the other positions, which is fine."
- The organizers have not ruled on run-on lenses. Winners are "audited against the spirit".
- Phase 2 is announced 2026-12-07 and may tighten this. waka.mx proposes the swap test as the
  audit.

## 4. What we would need

### 4.1 Compute for training (the main blocker)

- **NDIF cannot train it.** An NDIF key without the trusted tag "can read, save and patch
  activations … but cannot read parameters or run a backward pass" (interpretune, issue body). The
  edit is trained by backpropagating through 7–14 frozen layers, so it needs the weights locally.
- **The weights:** about 19 GB on disk (NVFP4 / MXFP8 experts, already cached here in
  `~/.cache/huggingface/hub/models--thinkingmachines--inkling-2-mini`). transformers dequantizes
  the experts on load, to about 53 GB in bf16.
- **The local copy is the 19.5 GB quantized checkpoint** (`model-00001-of-00001.safetensors`):
  - the experts are NVFP4 (`nvfp4_e2m1`), the rest MXFP8 or bf16;
  - transformers runs NVFP4 only with a CUDA kernel (`integrations/nvfp4.py`), so on a Mac it
    must expand the experts to bf16, about 53 GB.
  - Having the files does not remove the memory limit. A custom loader that keeps the experts
    packed (about 13–15 GB) and expands one layer at a time would fit in 48 GB, but nobody has
    measured how fast it runs on MPS.
  - The local copy's best use is to debug the training and NDIF code before renting.
- **This Mac (M4 Pro, 48 GB unified memory) cannot hold the full model in bf16.** The only route here
  would be to load layers L..23 alone, about 11–12 of 24, roughly 23–27 GB. We would also have to
  collect the other inputs those layers need from NDIF: every position's state at visit L, the
  block states, and the pass-2 states that feed the messages. Then we would run MoE backward on
  MPS. That is a lot of fragile engineering with untested speed. **Not recommended in 4 days.**
- **What the others used:**
  - Residual Scream: one A100 80 GB, rented on Modal.
  - interpretune: two 32 GB GPUs.
  - mingly: "our own GPUs".
  - A local bf16 forward takes about 0.3 s (interpretune).
- **What we would rent:** one 80 GB GPU (A100 or H100), with the open weights loaded in bf16.
  - **Training:** about 1,200 steps of batch 16 per visit, five visits, under a few GPU-hours.
    Residual Scream ran 4,000 steps per visit.
  - **Gating:** about 10k greedy generations to keep only prompts the model gets right, about an
    hour.
  - **Budget:** roughly 10–20 GPU-hours, about $30–80.
- **The estimate, worked out (2026-11-30, from the config; to be checked by a one-hour pilot):**
  - Per layer: 128 experts × 3 × 2304 × 1152 ≈ 1.02B parameters (8 active per token, ≈ 64M) plus
    ≈ 19M of attention. Over 24 layers that is ≈ 49 GB in bf16 for experts alone, so it needs an
    80 GB card.
  - Active compute ≈ 83M parameters × 48 visits + a 0.46B head ≈ 4.4B per token, ≈ 9 GFLOP per
    token forward. A 60-token prompt is ≈ 0.5 TFLOP. Backward through the tail from visit 36
    (12 of 48 visits) adds about half again.
  - Training one visit (1,200 steps × batch 16 = 19,200 samples) ≈ 15 PFLOP; five visits ≈ 80 PFLOP.
    That is about 20 minutes at a good 60 TFLOP/s. HF's MoE code loops over experts and runs far
    below that, so plan for **3–6 GPU-hours** (consistent with interpretune's 0.3 s per local
    forward).
  - Gating about 8k of our own prompts with greedy generation: 1–2 hours. Evaluation and the swap
    audit: about 1 hour. Download, load and parity check: about 0.5 hours.
  - **Total ≈ 6–10 GPU-hours, doubled for debugging: 10–20 hours. At $2–4 an hour for an
    A100/H100 80 GB, that is about $25–80.** Residual Scream's scale (4,000 steps, 47k prompts)
    would be roughly 3× the training. Swap training adds about 20%.
  - Inference stays on NDIF at no cost to us: 5 rows × about 100 questions × 4 datasets ≈ 2,000
    forwards per submission.
- **Check first:** a local bf16 copy agrees with NDIF at about 0.956 top-1 per read location,
  about NDIF's agreement with itself across batch sizes (interpretune). Repeat that check once on
  our setup, and later check the trained readout on NDIF.

### 4.2 Training data

| Need | Detail |
|---|---|
| Size | About 9–12k rows (interpretune), up to 47k (Residual Scream). Ours: 1,518 train + 434 dev + the broad set. |
| Gating | Keep a prompt only if the model's own greedy answer is the intended one. We have not done this yet. |
| Targets | Answers for one-step items. For multi-step items, the unwritten intermediate: first step of an arithmetic chain, two-hop bridge, intended word behind a typo, couplet end word read after line one, a word kept in mind. Only targets with a one-token form. |
| Families that matter for D | Typos, couplets, word kept in mind. interpretune's V25 jumped on D after adding them. A family the edit never saw reads about 0.1, so coverage is what generalizes. |
| WorkspaceBench `adapted/inkling-2-mini` | Public (MIT), already gated on Inkling. Has `arithmetic_intermediates`, `multihop`, `typo`, `poetry`, `directed_modulation`, `user_modeling`, `association` and more. **Check first:** our checklist says weights are "fitted on our own prompts". The challenge is modelled on WorkspaceBench, so its items could overlap the hidden sets. Others use it, but ask on the Discord, or use only its *forms* with our own entities (as Residual Scream did). |

### 4.3 The training loop (on the rented GPU)

- **The model:** frozen, bf16. Only `A_v`, `B_v` and `b_v` are trained. Start at zero, so step 0
  equals the model's own answer.
- **The forward:** a hook on layer L's pass-3 call adds the edit at position `p`. Everything up to
  layer L runs under `no_grad`, and gradients flow only through layers L+1..23. A cheaper option
  is to cache "states and contexts" at visit L once per prompt and re-run only the tail.
- **The loss** (interpretune):
  - cross-entropy on the target's token forms, plus a five-way loss against the question's four
    other options;
  - rows whose target is an unwritten intermediate weighted to two thirds;
  - AdamW, learning rate 1e-3 constant, weight decay 0.1, batch 16, 1,200 steps, one edit per
    visit trained on its own.
- **Holding out:** whole families held out (leave-group-out refits), and keep a change only when
  its interval of gain is above zero. Our current dev split is by row, which overstates the score.
- **Swap training (our option, see section 5):** in half the batches, put another prompt's state
  at `p` and use that prompt's target.

### 4.4 The entry on NDIF

- **One batch row per visit.** Each readout needs its own run-on, so repeat the prompt as five
  rows. Row r gets the edit at its own visit and reads the final logits at `p`. This is still one
  `model.trace` per question and one forward pass of a five-row batch.
  - interpretune's public runtime (`interpretune/examples`, `components/looped-lens/looped_lens_runtime.py`,
    `remote_collect`) does the coda variant this way, with row 0 unpatched and rows patched from
    it.
- **The edit inside the trace:** `for _ in tracer.iter[2]: layers[L].output[r, p] = edited`, in
  ascending layer order across rows. Then `model.lm_head.output[r, p]` (or the logits) →
  `top_tokens`.
  - Load the nnsight skill before writing this. Writing a looped layer's output at one iteration
    is the part most likely to be wrong.
- **Weights:** five visits × (2304×32×2 + 2304) in bf16, about 1.5 MB. Publish them to the HF Hub
  and fetch them once per request, as now.
- **Run time is about 5× the compute per question.**
  - Keep requests short. interpretune lost a board run whose requests took about 10 minutes each;
    it ended at 619 s.
  - They now send 100 questions per request, in nnsight's **blocking** mode, with a print per
    question.
  - In non-blocking mode, the board's egress proxy blocks the result download, and every request
    fails (interpretune reproduced this).
- **Already a risk in today's entry:** `DATASET_BUDGET = 13*60` per dataset × **4** datasets
  (D was added on 11-28) = 52 min, more than the 45-minute total. Lower it to about 10 minutes
  before the next submission, whatever lens it carries.

### 4.5 Our own audit (before any submission)

Run waka.mx's `audit_lens.py` checks on our questions, and record the numbers in the weights'
card, as mingly did:

1. **Swap test:** donor/host rates, on same-family and unrelated-donor pairs.
2. **Constant output:** readouts from the mean state against readouts from each prompt's state.
3. **Causal vs no-effect swaps.**
4. **Pre-loop baseline:** the same decoder trained at an early visit.

## 5. The options, honestly

| Option | Expected score | Reads the state? | Rule risk | Effort in 4 days |
|---|---|---|---|---|
| **A. Plain run-on** (copy V28: mid-loop 36–40, no swap training) | about 0.9 (others' boards) | No: host 79–100% by its authors' own test | Allowed by the letter today. Our `LENS_RULES.md` says to ask on the Discord first. Audit risk at the end of Phase 1 and in Phase 2 | GPU rental + data + new entry: tight but possible |
| **B. Swap-trained run-on** (same form, half the batches swapped, kept only where the swap test passes) | Unknown. Likely high at coda visits 42–46, lower at 34–40 | Yes, where it passes | Lowest of the run-on forms: passes the proposed audit by construction | Same as A, plus the audit loop |
| **C. Uncontested upgrades to our lens** (`?` position, wrong-option loss, gating, held-out families) | small gains over 0.586 | Yes | None | Already queued |

**Recommendation:**
1. Post on the Discord today, asking whether a mid-loop run-on readout that fails a state-swap
   test counts as a lens, and whether WorkspaceBench's Inkling items may be training data.
2. Meanwhile, set up the GPU and build option B's machinery. It is the same pipeline as A.
3. Decide between A and B from the answer and our own swap numbers.
4. Fix `DATASET_BUDGET` for four datasets in any case.
5. Our last submission before 2026-12-04 23:59 AoE is our Phase 1 entry, so do not submit an
   experiment late.
