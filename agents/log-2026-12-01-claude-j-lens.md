# 2026-12-01, Claude: j-lens

This branch (`idea/j-lens`, worktree `.claude/worktrees/j-lens`) explores **Stages 0 and 1 (NDIF gradient smoke test, J-lens at all 48 visits)** of
`agents/neuron-basis.md`. It starts from `idea/neuron-basis` @ 41ec9d4.
Shared notes change on `idea/neuron-basis`; this log records only this family's work.
Sub-ideas get their own branches named `idea/j-lens/<idea>`.

## Status

Set up only. Nothing built or measured yet.

## First step

Stage 0: a backward from `final_input` to one visit's output inside `tracer.iter[2]` on 2–4 prompts. Measure gradient sanity, memory and runtime per backward against the 120 min/hour budget, then choose the full or low-rank J. Read `github.com/anthropics/jacobian-lens` first and settle the target-layer question.

## 2026-12-04: Stage 0 done (NDIF gradient smoke test), `research/jlens_smoke.py`

- **The reference code** (`anthropics/jacobian-lens`, Apache 2.0, read 12-04):
  - the target is the last block's output **before** the final norm, so here it is `language_model.norm.input`, the output of `final_input`. This settles the target-layer question;
  - J is computed with one forward per prompt (the prompt replicated `dim_batch` = 8 times) and `ceil(d / 8)` backward passes, each with a one-hot cotangent per row, set at every valid target position;
  - it takes the mean over source positions 16..T-2, a running mean over prompts and fp32 accumulators, with 128-token prompts by default;
  - the readout is `lm_head(norm(J h))` (+ softcap), with no rescaling.
- **What NDIF refuses, and what works:**
  - `torch.autograd.grad` is refused on untrusted requests ("use loss.backward() and read .grad").
  - Reading `.grad` on visit inputs fails with `OutOfOrderError`. **The inputs of visits 6, 18 and 30 are one tensor, the prelude's output** (passes 2 and 3 restart from it), so their hooks do not fire in forward order. A consequence for every lens that reads `layers[L].input`: **visits 18 and 30 read exactly the same state as visit 6.**
  - **What works:** add a zero `nn.Parameter` probe to the output of every visit (`tracer.iter`), call a plain `(target * cot).sum().backward()`, and read `probe.grad`. This covers every path: block states, the final mix, and cross-pass messages. The output of visit u is the input of visit u+1, except at pass ends (17 and 29, whose outputs reach later passes only as messages); the input of visits 6, 18 and 30 is the output of visit 5.
- **Sanity (dims 2024–2031, so including Goodfire's `d_2027`):**
  - every value is finite and non-zero;
  - **the output of visit 47 is a near-scaled identity:** the diagonal is 480–1,050× the mean |off-diagonal|;
  - diagonal dominance rises through pass 3 (5 at visit 30 → 26 at visit 41) and the coda (77 → 159). **Passes 1 and 2 (visits 6–23) show no diagonal at all (0.4–1.2)**: there J is far from identity;
  - **the three passes are told apart:** the layer-10 rows at visits 10, 22 and 34 have cosine 0.32 and 0.41.
- **Cost** (NDIF `tracer.backend.meta`):

  | Prompt × rows | Backward passes | Runtime | Peak memory per GPU |
  |---|---|---|---|
  | 64 tok × 8 | 1 | 2.3 s | 8.7 GB |
  | 64 tok × 8 | 4 | 4.4 s | 8.7 GB |
  | 64 tok × 8 | 16 | 11.7 s | 8.7 GB |
  | 128 tok × 4 | 4 | 2.5 s | 16.1 GB (a one-GPU replica) |
  | 128 tok × 8 | — | OOM (39 GB cap, two-GPU replica) | |

  - **About 0.61 s per backward of 512 token-rows,** and about 2 s per forward.
  - The full J (all 48 visits) costs about **2.75 ms × tokens per prompt**: 64 tokens ≈ 3 min, 128 tokens ≈ 6 min of runtime.
  - Keep `dim_batch × tokens ≤ 512`. Replicas differ (one or two GPUs), so plan for the smaller one.
- **Decision for Stage 1:**
  - **Full J, not low-rank, for a first pilot:** 16–32 generic prompts × 64 tokens is about 1–1.5 h of runtime.
  - **Split jobs by output rows, not by prompts:** each job computes one chunk of rows (e.g. 64 dims) over all prompts, summed on NDIF, so it downloads only [48, 64, 2304] (28 MB) and stays under the 600 s job limit.
  - **If the pilot helps and more prompts are needed:** take cotangents along the top-k right singular vectors of `W_U · diag(norm weight)`, which is what the readout sees (k = 512, about 4.5× cheaper).

## 2026-12-04: Stage 1 pilot, the J-lens from 24 generic prompts (`research/jlens_fit.py`, `research/jlens_eval.py`)

- **Fit:**
  - 24 WikiText-103 passages × 64 tokens (`research/data/jlens/wikitext_prompts.json`, every 800th passage of at least 600 characters);
  - 18 requests of 128 output rows, two shards in parallel, 188–279 s each, no failures; about 70 min of NDIF runtime and 35 min of wall time;
  - `research/data/jlens/J-P24-T64.pt` holds [48, 2304, 2304] in fp16 (not published).
- **Evaluation:** local, on the saved states at visits 30–47 (no NDIF), at the read position and at the last `?`. Checked first with J = I, which reproduces the logit lens and v8 exactly. Results in `research/data/jlens/eval-P24-T64.json`.
- **One readout alone, held-out / dev chat / dev plain, read position (logit lens → J-lens):**
  - **visits 32–35, where the logit lens is blind: 0.00–0.10 → 0.25–0.30 held-out, 0.27–0.34 dev chat.** Dev plain stays at 0 at the read position, and reaches 0.11–0.21 at the `?`. This is the first lens of ours that reads pass 3 before visit 36 on unseen families;
  - **visits 37–42 stay blind under both lenses (≈ 0).** Their inputs are partial sums of block 3 (layers 12–17) and the coda's first layer. Block 3's contribution reaches the output only through the frozen block states and the final mix, so its linear transport is small. Open question: read the mixed input (`attention_input` / `mlp_input`) instead of the partial sum;
  - **visits 43–47: small gains,** for example 43: 0.34 → 0.45 held-out, and 47: 0.34 → 0.42 dev plain. At the `?`, visit 46 drops from 0.70 to 0.63 held-out.
- **Designs:**

  | Design | Position | Held-out | Dev chat | Dev plain |
  |---|---|---|---|---|
  | v8 (L 36, 43–45, 47 + T46) | read | 0.590 | 0.777 | 0.575 |
  | logit 36, 43–47 | read | 0.580 | 0.541 | 0.372 |
  | J 36, 43–47 | read | 0.586 | 0.545 | 0.416 |
  | J 34, 36, 38–40 (the leaders' visits) | read | 0.309 | 0.363 | 0.013 |
  | J 34, 38–40 + v8's late visits | read | 0.598 | 0.762 | 0.575 |
  | greedy: T46 J44 J43 J47 L36 | read | **0.626** | **0.823** | 0.557 |
  | greedy: L46 L32 | `?` | 0.707 | 0.605 | 0.500 |

  The greedy rows are chosen on held-out + dev chat themselves, so they are optimistic.
- **Reading:** the untrained, generic J-lens beats the logit lens where the logit lens is blind (32–35), and helps a little late. It does **not** make the leaders' visits (34–41) readable: 0.31 against v8's 0.59. Swapping J into v8's late visits gives about +0.04 held-out and +0.05 dev chat (greedy, optimistic) and −0.02 plain. That is not enough to change the entry.
- **Next, in order of promise:**
  1. Why 37–42 are blind: J on the mixed input the layer reads (block states + partial sum) rather than the partial sum alone.
  2. More prompts, plus chat-format text: the paper's default is 1,000 × 128; we used 24 × 64.
  3. R-lens LRP rules (Stage 2), aimed at early visits.
  4. A J-lens *initialisation* for the trained answer lens (`h → J h` plus a low-rank correction).

## Step 1b (2026-12-07): are visits 37–42 blind because we read the wrong vector?

- **Idea.** Inkling's residual stream restarts at each 6-layer block (layers 0, 6, 12, 18). The `hidden_states` a layer receives, which our saved states and every lens so far read, is only the partial sum of the current block. The layer itself reads `attention_input(block_states, hidden_states)`: a softmax mix of the RMS-normalised finished blocks (embedding E, prelude P, block 1 B1, block 2 B2) and the partial, with a learned query per layer. The final readout is the same kind of mix (`final_input`).
- **Method.** `research/mixed_state_eval.py` rebuilds both mixes locally from the saved states. P, B1 and B2 are the inputs of visits 30, 36 and 42. The script fetches the 24 mixing queries, `embed_norm` and 3 embedding rows by range requests into `research/data/mix/`. It costs no NDIF time. Two readouts per visit:
  - **M**: the logit lens on the mix the layer reads. This is an activation inside visit v's layer.
  - **F**: the logit lens on the mix `final_input` would make of the same blocks.

  Results are in `research/data/jlens/mixed_eval.json`.
- **Mix weights (held-out, read position, layer's own query):**
  - 31–36 put 0.92–0.99 on the partial;
  - 37–39 split 0.35–0.39 on B1 and 0.58–0.60 on the partial;
  - 42 puts 0.52 on B1;
  - the coda puts 0.30–0.60 on B2.

  `final_input`'s query puts 0.5 on E at 31–36 and 0.7–0.9 on the partial from 37 on.
- **One readout alone at 37–42, read position, held-out / dev chat:**
  - M: 0.01–0.05 / 0.02–0.15, with 42 at 0.12 / 0.25;
  - F: ≈ 0;
  - L and J: ≈ 0.

  Dev plain stays at 0. At the `?`, M at 42 reaches 0.24 / 0.11 / 0.12. Late (43–47), M is worse than L, and F is about equal to L.
- **Designs:**
  - F 36, 43–47 at the `?`: 0.675 / 0.547 / 0.454, the same as logit at the `?` (0.668 / 0.545 / 0.451);
  - M at the leaders' visits (34, 36, 38–40): 0.23 / 0.36 / 0.04;
  - F 37–41 plus v8's late visits: 0.559 / 0.781 / 0.563, against v8's 0.590 / 0.777 / 0.575;
  - greedy, with M and F added to the options: T46 J44 J43 J47 M36 at 0.626 / 0.823 / 0.561, the same as without them, since M36 ≈ L36.
- **Reading.** No. The fuller state does not make 37–42 readable. The mixed input lifts dev chat a little at 38–42 and nothing on unseen families. At 37–41 the answer that a direct decoder can see lives in B1, which is visit 36's state and already in v8. Block 2's new contribution is not answer-shaped under any linear readout we have tried: logit, J, M or F. This agrees with the 11-30 finding that the leaders' gain at 34–41 comes from their lens type (run-on), not from the visits.
- **Rules note.** M and F were measured only and are not in the entry. M reads an activation inside one visit's layer. F computes the final mix from one visit's own inputs. Before either went into `submission/`, the user would need to confirm on Discord that this counts as "one lens on one visit".
