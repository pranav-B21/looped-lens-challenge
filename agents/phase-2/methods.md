# Phase 2 methods

From the December 15 research notes in `c3710c6`. Team reports are leads for experiments. The leaderboard alone cannot identify how a team achieved its score.

## Phase 2, as of 2026-12-15 (23:00 UTC board)

**The board.** 69 ranked teams. Leader Ruikai Peng 0.688 (A .95, B .90, C .64, D .93, E .02).
Us: 0.399, rank 60 (A .30, B .76, C .25, D .66, E .02). Medians: A .72, B .82, C .29, D .69,
E .02. E tops out at 0.10 for everyone.

**Hypothesis — Dataset A may involve image patches.** Our inference, not an official statement:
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
  reference states. The earlier notes attribute this to 2andrew. [LatentLens](https://arxiv.org/abs/2602.00462) primarily retrieves contextual text neighbours. Its z-scoring experiments are a separate lead.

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
  - The December 15 session reported a similar failure on our KL pilot. This needs a controlled replay.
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

## Source trail

The [Phase 2 rules](https://ndif.us/looped-lens-challenge/#competition) describe the
activation contract. The earlier session cited [interpretune’s image reader](https://huggingface.co/speediedan/looped-lens-20261215T1319),
[2andrew](https://huggingface.co/2andrew/inkling-2-mini-tuned-lens) and
[loh0607](https://huggingface.co/loh0607/inkling-2-mini-tuned-lens).
Those reports have not been independently replicated. The [tuned lens](https://arxiv.org/abs/2303.08112)
and [LatentLens](https://arxiv.org/abs/2602.00462) motivate different decoding
objectives. Our own results are in [findings](findings.md).
