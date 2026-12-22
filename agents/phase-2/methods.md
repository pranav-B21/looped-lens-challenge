# Phase 2 methods

From the December 15 research notes in `c3710c6`. Team reports are leads for experiments. The leaderboard alone cannot identify how a team achieved its score.

## 12-21 research: why our reader does not transfer, and what the leaders do differently

Searched after our second reader missed its rule. Team numbers are their own, not replicated. Board snapshot 20261222T034141Z.

**Nobody we found reaches unseen kinds; the leaders cover more kinds.**
- interpretune (first, 0.708) trained on 127,745 questions in 69 kinds, from its own generators and public sets
  (TwoHopFact, LRE, MuSiQue, TriviaQA, GSM8K and others). Ours: about 44,000 prompts written, 25 kinds trained.
  [Card](https://huggingface.co/speediedan/looped-lens-20261216T1140).
- Its report: on five kinds in no fit, 210 questions, 1 won and 1 lost. A later card: "Nothing changes on a kind that no fit
  holds" ([card](https://huggingface.co/speediedan/looped-lens-20261216T1959)).
- New shapes of a trained kind do gain: kinds of text 0.10 to 0.72 on two shapes held out whole, relations 0.51 to 0.89 on relations
  held out whole ([1](https://huggingface.co/speediedan/looped-lens-20261218T0411), [2](https://huggingface.co/speediedan/looped-lens-20261218T0651)).
- Few distinct answers get memorised. prismane16's keep-in-mind part knew its 592 words and read others 4-10% of the time; 16,658
  words took it from .15 to .53 before the sentence ([card](https://huggingface.co/prismane16/inkling2-mini-corrected-lens)).
- So leaving out whole families is a harder test than the leaders themselves pass. New shapes of known kinds, plus a limit on harm, is the fairer bar.

**The leaders whose method is public edit the state and run the model's last layers on it.** interpretune, Dropout and abayb do.
prismane16 decodes directly with broad training: A .90, B .85, D .84, but C .27. Every top-12 team has C at .44 or more; not
all publish how. interpretune's C went .36 to .43-.52 in the entries after it refitted with WorkspaceBench rows (12-18), then .10 to .74 on
12-20 and 12-21 with no public card. The benchmark's authors ask that its items not be used for training. The user decided on 12-21 that we may; a fixed quarter stays held out (`research/wsb_split.py`), and any public card must say so.
Our rebuild of Dropout's lens did not beat prismane16 on the benchmark, so this is a lead, not a result.

**Research**
- [Activation Oracles](https://arxiv.org/abs/2512.15674) (ICML 2026): at a fixed 400,000 examples, giving 60% to a label-free task
  (predict nearby text) still improved most out-of-distribution scores; 1M examples did best.
- [J++ lens](https://www.lesswrong.com/posts/nc9dHfcB22JdMzGbr/paper-j-lens-jacobian-filtering-enables-more-faithful): label-free map from the model's own gradients, 55% against 36% for the
  J-lens. interpretune found no pooled gain from J-lenses on Inkling, so low priority.
- [Goodfire on Inkling 2 Mini](https://www.goodfire.com/research/interpreting-inkling-2-mini): the logit lens is poor except in the last layers of each loop; running the last block works very
  well. They ran it on the whole context and scored the final output, not hidden steps.
- [Probe subspaces](https://arxiv.org/abs/2609.02893): a few principal components carry what transfers, but finding them used target labels. Not usable as is.

**Feasible here.** Layers 18-23 of the public checkpoint are 5.68 GB, so an edit could be trained through them on this Mac. A lens may
call the model's modules on the state it is given. Phase 1's worry was that later layers re-read the prompt; Phase 2 clears
the inputs. An edit trained only on accuracy can still learn a constant, so keep the swap test.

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
