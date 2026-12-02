# How other teams build their lenses

What other teams have published about their methods, as of 2026-11-30. The leaderboard itself
shows only scores and visits (`agents/leaderboard.md`); this file is about **how** lenses are
built. Everything here is the teams' own description or one participant's analysis, not
verified by us. Refresh it when new write-ups appear.

## Sources

| Source | What it is |
|---|---|
| <https://waka.mx/loops/state/> | "State of the challenge 30-Nov-2026" by Mihai Cosma (team waka.mx). Analysis of the top methods, a proposed audit, and archived copies of teams' public HF READMEs. Linked from <https://waka.mx/loops>. |
| <https://github.com/interpretune/interpretune/issues/1168> | Team interpretune (speediedan): a long, dated research log of their entry. |
| `speediedan/looped-lens-2026112*` and `…1130T0952/0953` on the HF Hub | interpretune's lens weights, with model cards that describe the method. |
| HF READMEs of `mlyang721` (team **mingly**), `Luciano665` (**Residual Scream**), `boundedblunders` (**convergence**) | Archived on waka.mx/loops/state; not read directly by us. |
| <https://github.com/camila-blank/workspace-bench> | WorkspaceBench, the benchmark the challenge is modelled on. Teams use its Inkling 2 Mini adaptation as training data. |

## The main families of lens

**1. Plain and trained logit-style lenses** (what we use). Read the state at one visit and apply
the model's own final norm and head, optionally after a learned low-rank correction:
`lm_head(norm(h + (h·A)·B + b))`.
- interpretune's 11-26 "statement reader" (rank 32 + 4, visit 44) and our answer lens are this.
- interpretune reported 0.65–0.83 on A–C with lenses of this kind.
- The model's own head barely reads the looped core: NDIF's walkthrough says a plain logit lens
  agrees with the final prediction at most 0.31 (top-1) anywhere in the core.

**2. Run-on, or "mid-loop restart" lenses** (most of the current top). Take the state at a
third-pass core visit (34–41), add a learned low-rank edit, put it back, and **let the model run
its own remaining layers** (the rest of pass 3 and the coda), then read the final output.
- interpretune's 11-29 / 11-30 lenses: rank-32 edits at visits 34, 36, 38, 40, 41. Training
  details:
  - **Loss:** on the model's final output, toward the target token, plus a 5-way loss against the
    question's four other options. Items whose target is an unwritten intermediate are weighted
    to two thirds of the loss.
  - **Optimizer:** 300 steps, AdamW, learning rate 1e-3, weight decay 0.1.
- mingly (D 0.92) and Residual Scream (D 0.92) use the same construction at visits 34, 36, 38,
  39, 40. This explains why many top entries read **only** 34–41 and no coda visits: the coda
  runs *inside* each readout.
- A "skip-to-coda" variant edits an earlier core state and feeds it straight into the first coda
  layer (layer 18).
- **Untrained, a run-on readout is just the model's own final answer.** Training steers it
  toward the intermediate.

**3. Coda lenses** (allowed by the rules). Run the model's last six layers on a visit's state
unchanged. interpretune found these read *written answers* best and *unwritten bridges* worst.

**4. Ensembles at one visit** are allowed. interpretune tried probability-averaged and
rank-fused ensembles and found no gain (−0.0017).

## The controversy: re-reading the prompt

Mihai Cosma's 11-30 write-up argues that run-on lenses mostly do **not** decode the state:
- **The mechanism:** the model's later layers include full-attention layers (core layer 17 and
  coda layer 23) that look back over every prompt token. A large learned edit can steer those
  layers to *re-read the question* and answer it, whatever the state held.
- **The evidence is a state swap.** Put prompt A's state into prompt B's forward pass. If the lens
  decodes the state, it should answer A.
  - Per the teams' own published numbers, run-on lenses still answer **B** 79–100% of the time
    and A 0–2%.
  - The edits are 1.6×–6.8× the size of the state itself.
  - By contrast, "swap-trained" coda maps at visits 44–46 recover the donor's answer 92–100% of the
    time.
- **The rules today allow running later layers** ("A lens may run the model's own later layers
  on that state, as a coda lens does; the model's own attention then sees the other positions,
  which is fine"). The write-up therefore proposes audits rather than a ban, and publishes
  `audit_lens.py`:
  1. a donor/host state swap;
  2. a constant-output check;
  3. causal against no-effect swaps;
  4. a pre-loop baseline.
- **The counts on the 11-30 leaderboard:**
  - all of the top 30 score 0.63–0.96 on the new Dataset D;
  - 14 of the top 30 read no coda visit;
  - only 3 document run-on methods publicly: mingly, Residual Scream and interpretune.
- **Status:** one participant's argument. The organizers have not ruled on it as of 2026-11-30.
  Winners are audited "against the spirit", and the audits may look like this.

## Other findings teams report about Inkling 2 Mini

From interpretune's issue and cards:
- **There is no single residual stream.** Each layer sees the running sum of its 6-layer block, a
  learned mix of completed blocks, and (in passes 2 and 3) gated messages from the previous
  pass.
- **The bridge in two-hop questions** appears around visit 42–43 with the plain lens, then the
  answer replaces it from 43–44. "Nothing in the three passes reads it for most items."
- **At the question's last `?`,** a late state names the intermediate on 64 of 79 basic items,
  against 42 at the read position. Several teams therefore read at the `?` for chat questions,
  using one position for all readouts of the prompt, which the rules allow.
- **"Basic is a precision problem":** 41% of readouts that name the right option also name a
  same-type rival.
- **Different families want different read locations.**
- **bf16 noise:** numerics change about 5% of each readout's top 10. The block starts of passes 2
  and 3 are least stable.
- **Training data:**
  - interpretune trains on WorkspaceBench's Inkling adaptation plus about 8,500 of its own prompts
    (11,923 rows), kept only when the model's own greedy answer is correct.
  - It removes every entity that appears in practice questions or its own eval.
  - Families include chains, two-hop bridges, misspellings, couplets and "keep a word in mind".
- **Holding out is strict:** a quarter of each family is held out, plus whole families never
  trained on. A change is kept only when its 95% interval of gain is above zero.

## What it means for us

- **The score gap is mostly method family, not tuning.** Run-on lenses let the model's own later
  layers do the work. A logit-style lens, even a trained one, has to decode the state directly,
  which is harder and scores lower. Our v8 is at 0.586, and its D is 0.26.
- **Run-on lenses are allowed today but contested.** If we adopt one:
  - measure what share of its answer comes from the state, by running the swap audit on our own
    questions;
  - keep the edit small;
  - prefer training it on swapped states, so that it must read the donor.

  Ask on the Discord before relying on it.
- **Ideas consistent with the rules and with no controversy:**
  - read chat questions at the last `?`, for all visits of that prompt;
  - add a loss term against the other four options;
  - use WorkspaceBench's Inkling adaptation as extra training data;
  - keep only training prompts the model answers correctly;
  - hold out whole families.

## Goodfire, "Interpreting Inkling 2 Mini" (2026-11-20)

<https://www.goodfire.com/research/interpreting-inkling-2-mini>, by Lee, Krishnamurthy, Merullo,
Balsam and Lubana, with early access to the weights. Read on 2026-12-01. It studies general text
(FineWeb), not questions with intermediates, and releases no code or weights.
- **Layout in their terms:** four blocks of six layers. Block 1 (layers 1–6) runs once, Blocks 2–3
  (layers 7–18) loop three times, and Block 4 (layers 19–24, the coda) runs once. In our visit
  numbers, the loop ends are visits 17, 29 and 41.
- **Lenses:** the logit lens "works poorly except in the final few layers of each loop". A tuned
  lens (an affine map to the final layer, trained on 23,750 FineWeb documents) and a coda lens
  (run Block 4 on the state) "work very well". Their metric is whether the top 50 tokens contain
  the model's *final* output token, so this says nothing yet about reading intermediates.
- **One outlier coordinate dominates the state:** `d_2027` of 2304 holds about 46% of the squared
  norm (average RMS-normalised value +32.4). It spikes positive at layer 18 in loops 1 and 2 and
  negative in loop 3. Their reading: it tags Block 3 so the next loop reads from it, and is
  cleaned up when no loop follows. This is their hypothesis, not a tested claim.
- **Flow:** depth-wise mixing mostly reads recent layers, like a sliding window. Later loops read
  Block 3 more than Block 2, and Block 3 almost always reads its own previous loop. Strong writers
  sit at the last layer of each block (6, 12, 18), most of all layer 18.

**What it means for us:**
- **An untrained coda lens is worth testing.** It needs no GPU, the rules allow it, and Goodfire
  found it decodes core states well. The open question is whether it shows intermediates or only
  the final answer.
- **Try a fixed treatment of `d_2027` before our lens's norm:** zero it, or clip it, at core
  visits. Applied the same way to every prompt, it is a property of the lens and not of the
  prompt. Measure it on our dev set before trusting it.
- **Loop ends (visits 17, 29, 41) are where a plain logit lens works.** The #1 entry on
  2026-12-01 reads 26–29 and 37–41, near the ends of passes 2 and 3.
