# How other teams build their lenses

What other teams have published about their methods. The Phase 2 section, from 2026-12-15, comes
first. Everything after it is the Phase 1 picture as of 2026-11-30. The leaderboard itself
shows only scores and visits (`agents/leaderboard.md`); this file is about **how** lenses are
built. Everything here is the teams' own description or one participant's analysis, not
verified by us. Refresh it when new write-ups appear.

## Phase 2, as of 2026-12-15 (23:00 UTC board)

**The board.** 69 ranked teams. Leader Ruikai Peng 0.688 (A .95, B .90, C .64, D .93, E .02).
Us: 0.399, rank 60 (A .30, B .76, C .25, D .66, E .02). Medians: A .72, B .82, C .29, D .69,
E .02. E tops out at 0.10 for everyone.

**Dataset A is almost certainly image-patch reads.** Our inference, not an official statement:
- **Many teams jumped on A in one submission without changing visits.**
  - umdnn: 0.50, then 0.78, then 0.94, all at 43–47.
  - Dropout: 0.44 to 0.96.
  - waka.mx: 0.38 to 0.87.
  - interpretune: 0.41 to 0.88.
- **interpretune's jump (12-15 10:07 UTC) follows its image readers.** It fitted three
  image-patch readers that day. One card says "the challenge's image dataset asks something
  simpler: which words describe the patch".
- **Our own smoke run agrees.** Inside a blue image the plain lens reads "pure, blue, RGB" at 44
  and 45, and junk at the other visits.

**How teams read image patches** (speediedan/looped-lens-20261215T0010, T0139, T0649, T1319;
Rubixx982/looped-lens-weights):
- **Spot a patch from the state.** The first completed block state at an image patch is the
  patch's vision embedding. Its RMS is 0.07–0.27, against 0.74–1.54 at text tokens. interpretune
  routes on RMS < 0.5. This is a decision on the supplied state, not on the prompt. Still, ask
  the organizers before relying on it.
- **Fit a reader for patches.** interpretune's best is "patch words": a ridge map from five
  stacked unit-RMS states (h and four block states) to a fixed list of 709 words, later 1,302.
  - Training data: all 380k patches of 2,720 Visual Genome photos, labelled with GQA scene-graph
    objects and attributes, and colours taken from the pixels.
  - The prompt was the picture alone.
  - Each line holds 2 colours, 1 tone and 7 object words.
  - An earlier reader trained to answer VQA questions came first, and did not move A.
- **A z-scored logit lens is a cheaper route.** Divide each token's logit by its spread over
  reference states. 2andrew uses one, and LatentLens (arXiv 2602.00462) uses the same fix for
  image tokens.

**What else top teams read.** Every top-10 entry reads coda visits 42–47, mostly all six. Most
add some of 24, 27, 29 and 36. Ruikai Peng reads 12, 24, 27, 29 and 42–47.

**Lenses for text reads that beat the plain lens:**
- **A low-rank correction, trained with cross-entropy on the intermediate token.** Most use rank
  16–64 with `u = h/rms(h); u' = u + uAB + c`, then the model's norm and head.
  - loh0607: 0.64 against 0.58 for the plain lens, on its own held-out questions.
  - 2andrew: 232 against 209 of 254 questions from kinds held out of training.
  - siansari (Phase 1, team SA): rank 16 at 43–47, about 400 prompts.
- **Plain KL tuned lenses read the next token, not the intermediate.**
  - loh0607's KL tuned lens raises top-1 agreement with the final prediction from 12–71% to
    66–87%. Its card still says it "did not reveal hidden intermediate reasoning steps".
  - This matches our 12-15 KL result.
- **Edit the state, then run the coda on the single state** (interpretune `exit_edit`).
  - The edit is `h' = h + rms(h)(u·A·B + c)`, rank 128, at visits 29 and 42–47.
  - h' then runs through the model's remaining layers, then the block mix, norm and head.
  - Training: NLL of the answer on 88,552 questions in 31 families.
  - Gain: 0.534 to 0.554 on 904 WorkspaceBench prompts.
  - Phase 2 hands the lens one position, so attention in those layers sees only this state. The
    Phase 1 objection, that run-on lenses re-read the prompt, cannot apply.
- **Dedicated readers for one-step questions.** interpretune's sums and days/months readers sit
  behind a classifier on the state. Sums rose from 0.43 to 0.80 and days from 0.35 to 0.83 on
  its panel.
- **What made training generalize** (arihantbansal Phase 1 log; interpretune):
  - many families, with whole families held out;
  - an extra loss against the question's other options, which lifted visit 38 by 12.6 points;
  - simple rank-32 linear edits, which beat MLPs and higher ranks on unseen families.

**Research these build on:**
- the tuned lens (Belrose et al. 2023);
- the J-lens and J++ (Ayonrinde and Lindsey). J++ gets 55% recall@10 against 36% for the J-lens
  on Qwen. interpretune found no pooled gain on Inkling, and amcentag publishes Inkling J-lens
  matrices;
- WorkspaceBench, whose rule is to keep only items the model solves;
- latent two-hop work (Yang et al. 2024; Biran et al., "Hopping Too Late"): bridges are often
  resolved too late, or never written into vocabulary space;
- logit lens on image tokens (Neo et al., ICLR 2025): image tokens read as object words in late
  layers;
- waka.mx's "restart maps are function vectors": trained only on accuracy, they learn a constant.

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

## Discord discussion, 2026-12-02 (participants' opinions, not rulings)

- **Restart (run-on) readers are widely seen as not really lenses.** Several participants, including
  eekay, who builds one, say they rarely follow the donor in a swap. They call them "the model
  as its own black-box monitor": they say what the intermediate *should* be, not what the state
  holds. They are allowed under today's rules, but the critique is now mainstream, so an audit
  that looks at swaps would hurt them.
- **"You can train a restart reader to pass the swap test, but it doesn't fix anything"** (eekay).
  Our swap-trained coda lens is trained on swaps too. Our defence is that it reads a coda visit
  (42–47), not 34–40, and that its host rate stays low (0.04–0.11) on held-out families too.
- **eekay: restart readers generalize to held-out question types better than anything else.**
  Swap-resistant lenses are "high precision, low recall"; restart readers are the reverse.
  Our own data agrees: coda lenses gain on familiar families, not on unseen ones.
- **The datasets' intermediates are guesses** (wakamex): J-lens finds the expected numbers only
  sometimes. Part of the gap on D may be impossible for any lens that reads the state.
- **Two-hop bridges may never enter vocab space** (CARE, 300+ synthetic A→B→C prompts). Projecting
  out the J-lens directions for B barely changes the causal effect. B seems to be passed as a
  routing signal to later attention queries, keyed to *where* the fact sits in the prompt. If
  so, a vocab-space lens has a hard ceiling on bridge questions. That fits our results: arithmetic
  is unreadable, and our D score is 0.26.
- **Hint from wakamex:** some top teams read fewer than 10 visits. That matches our finding that
  extra readouts split the vote.
- **The scientific-contribution write-up** is being discussed, with timing open (before or after
  the Phase 1 deadline).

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
