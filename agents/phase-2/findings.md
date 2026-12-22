# Phase 2 findings

## 12-21: editing the state and running the last layers helps at early visits, not everywhere

A local copy of layers 18-23 matches NDIF (0.94-0.985 of ten words shared), so edits can be trained on this Mac.

- **Everywhere, it loses on unseen families:** 0.264 against the direct reader's 0.277 (-0.013, 95% -0.019 to -0.006), while new questions of
  known kinds gain (0.547 against 0.492).
- **At early visits it wins on both.** Edit up to 42 and direct after: unseen 0.289, known 0.525.
- **The mix** (direct at 12, 44, 45, 47; edit at 24, 36, 42, 43, 46), trained on all kinds and 813 WorkspaceBench prompts, passes 0.601 on
  the 272 held-out ones: plain 0.214, reader 2 0.459, prismane16 v10 0.528. On six kinds in no fit: 0.343, plain 0.254, reader 2 0.304.
- **Benchmark training helps the benchmark's own kinds only** (+0.097 there, -0.003 on the six other kinds). Part of it is familiar
  answer words: +0.058 where the answer was new, +0.131 where it was not.
- Exact matching on our Mac, not the leaderboard's judge. Details in the [log](logs/log-2026-12-21-next-exploration.md).

## 12-21 Mixing the plain lens with the reader removes the harm and costs familiar kinds

`research/reader_mix.py`: four families of related training kinds (numbers, facts, themes, languages) left out in turn, 24,000
training positions each. At each visit the correction has strength 0 (plain), 0.5 or 1. Test set beforehand: chosen on three
families, the mix must score at least as well as the full reader on the fourth, and its worst kind must lose less. **Met, by a small margin.**

| Lens | Mean over left-out families | Worst kind against plain |
|---|---|---|
| Plain | 0.281 | |
| Full reader | 0.277 | -0.106 |
| Half strength at every visit | 0.295 | -0.028 |
| Mix chosen on the other three families | 0.292 | -0.022 |

- **With whole families left out, the full reader is no better than the plain lens.** Its gains elsewhere come from kinds with near
  relatives in training. By family, plain to full: numbers 0.062 to 0.059, facts 0.428 to 0.468, themes 0.317 to 0.316, languages 0.317 to 0.265.
- Keeping the plain lens only at the last visits does not help (0.278-0.282). At the first four or five it does (0.293-0.294).
- The mix chosen on all four families: 0.5 at 12, 24, 44 and 45, plain at 36, 43 and 46, full at 47.

The second reader's weights at other strengths, on sets that had all been read before (a diagnostic, not a new test):

| Read on | Plain | Half | Mix | Full |
|---|---|---|---|---|
| Six held-out kinds | 0.255 | 0.301 | 0.313 | 0.304 |
| New questions of trained kinds (dev, up to 60 a row) | 0.271 | 0.428 | 0.473 | 0.549 |
| WorkspaceBench panel | 0.210 | 0.315 | 0.353 | 0.439 |

- On the six held-out kinds the mix loses on none (worst +0.007, calendar), where the full reader lost 0.056 on number patterns. The
  mix was chosen without them, but the idea of mixing came from that loss, so fresh kinds are still needed.
- **The trade:** the full reader is better if the hidden questions resemble our training kinds, the mix if they do not.

## 12-21 Second direct reader: a clear overall gain on new kinds, but the rule is not met

Same settings and visits as the first (rank 64, visits 12, 24, 36, 43-47), fitted on both sets: 86,033 positions, 25 kinds.
Weights `research/data/reader2/reader_v2.safetensors` (not in git, not published). **Not met: number patterns lose 0.056, the
limit was 0.03.** The other half of the rule holds.

| Read on | Positions | Plain lens | Second reader | Gain (95%, over prompts) |
|---|---|---|---|---|
| Six new held-out kinds | 4,460 | 0.254 | 0.304 | +0.049 (+0.037 to +0.061) |
| WorkspaceBench panel (measure only) | 2,953 | 0.209 | 0.439 | +0.230 (+0.211 to +0.249) |
| Dev, both sets | 6,800 | 0.252 | 0.520 | +0.268 (+0.257 to +0.280) |

| Held-out kind, all its positions | Second reader | First reader, same questions |
|---|---|---|
| Who did what | +0.166 | +0.053 |
| Riddle | +0.124 | +0.095 |
| Table lookup | +0.070 | +0.056 |
| Word step | +0.022 | +0.040 |
| Calendar steps | -0.001 | +0.002 |
| Number pattern | -0.056 | -0.022 |
| All | +0.049 | +0.030 |

- **More variety helped some kinds, not all.** The largest rise over the first reader is who did what, whose answers are names, like
  the ordering questions added to training. Number patterns got worse.
- The first reader would pass this rule here, but it failed its own test on round one's held-out kinds, and it was
  read here only as a comparison. That is not a reason to pick it.
- **Where it loses:** mostly where the wanted word is about to be said and the plain lens already reads it. Number pattern at the
  last token 0.47 to 0.24 and at the reply text 0.77 to 0.61; dated facts on the benchmark at the reply text 0.69 to 0.58.
  Who did what gains at the same place, so this is a pattern, not a rule. The cause is untested.
- **Topics now carry over to unseen topics** (six on dev): 0.69 to 0.90 at the last token, 0.40 to 0.69 at the reply text.
- On benchmark kinds we wrote nothing like: association 31 wins and 1 loss of 168, rhyme 3 and 1 of 60, dated facts 15 and 10 of 156.
- Wrong lines rise on most kinds, which matters for the dataset judged line by line.
- These six kinds have now been read too.

## 12-21 Second training set, with six new held-out kinds

`research/reader_questions2.py` (tables in `reader_tables2.py`) writes 12,654 prompts read at 26,158 positions: 9,622 train,
933 dev, 2,099 held out. `reader_collect.py --set reader2` collected them in 54 requests (1.5 GB in `research/data/reader2/`,
not in git); `reader_check.py reader2` found every position present and finite.

- New training kinds: 59 more topics, 30 more categories, moved objects, ordering, comparing, code, units, moods, works and
  their makers. Round one's held-out kinds have been read, so they may be trained on now.
- Nothing is written like the benchmark's rhymes, stories to sum up or dated facts, so those stay unmet kinds there.
- Dev holds whole topics (6), categories (2) and moods (4).

Plain lens on the new held-out kinds, seven visits, strict plurality, exact matching:

| Kind | Reply mark | Reply text | Last plain token |
|---|---|---|---|
| Calendar steps | 0.02 | 0.57 | |
| Table lookup | 0.00 | 0.04 | |
| Word step (spelling) | 0.35 | 0.57 | |
| Riddle | 0.51 | 0.41 | 0.37 |
| Number pattern | 0.00 | 0.77 | 0.47 |
| Who did what | 0.05 | 0.44 | |

- None of the six is near its ceiling, unlike category in round one, so each can show a gain or a loss.
- **Rule set before training:** go on only if the gain over all held-out positions is above zero with its 95% interval, and no
  held-out kind loses more than 0.03.

## 12-21 Our first direct reader doubles the benchmark score but does not improve the held-out kinds

`research/reader_fit.py` fits, for each visit, a rank-64 correction of [h, stored blocks] added to the normed state
(softmax over about 25,000 candidate tokens, full vocabulary when scoring); `reader_eval.py` reads it. Weights
`research/data/reader/reader_v1.safetensors` (20 MB, not in git, not published). **The stop rule set beforehand is met:
no entry is built from it.**

| Read on | Positions | Plain lens | Reader | Gain (95%, over prompts) |
|---|---|---|---|---|
| Held-out kinds, all | 4,316 | 0.415 | 0.406 | -0.009 (-0.019 to -0.000) |
| WorkspaceBench panel (measure only) | 2,953 | 0.209 | 0.424 | +0.215 (+0.197 to +0.235) |
| New questions of trained kinds (dev) | 4,753 | 0.248 | 0.505 | +0.257 (+0.243 to +0.271) |

- **Held out by kind:** code +0.068, scene +0.041, tracking -0.009 (interval includes 0), order -0.023, category -0.067.
  Without category, which could only show harm, +0.017 (+0.006 to +0.028); that split was looked at afterwards.
- **Category is lost on bare word lists** (last token 0.85 to 0.66), with almost no wrong lines: the category word drops out
  of the ten tokens. The training set has lists whose label is the next word; that this is the cause is untested.
- **The benchmark gain is mostly on kinds we trained on.** On its kinds that we did not write, all positions together:
  association 17 wins and 0 losses of 168, rhyme 8 and 0 of 60, dated facts 11 and 6 of 156.
- prismane16's v10 has a mean over rows of 0.540 there, ours 0.423, plain 0.204. The widest gaps: chains at the reply
  text (0.97 against 0.25), keep one thing in mind at the reply text (1.00 against 0.06), language of a long text (0.93 against 0.37).
- **Topic fails on the one topic it was not trained on.** This kind's dev split is a single whole topic, politics (20
  prompts): 0.45 to 0.05 at the last token, 74-98% wrong lines. That fits a reader that learned the 14 training topics
  as a closed list, but one topic is thin evidence.
- **Settings hardly matter.** Rank 64 or 256, state only or with blocks, dropout, 3 or 8 epochs, learning rate: 0.280-0.299 on
  left-out training kinds (plain 0.200, visits 24, 44, 47). Dropping weak number labels: 0.285 against 0.292.
- Leaving out training kinds predicted a gain (0.231 to 0.347 with the chosen visits) that the held-out kinds did not show. Those folds
  leave near relatives in training (sums stay when chains go), so they overstate transfer.
- The held-out kinds have now been read. A second version needs new held-out kinds to be judged fairly.

## 12-21 Training set for our own direct reader, and where the plain lens starts

`research/reader_questions.py` (tables in `reader_tables.py`) writes 31,680 prompts read at 73,365 positions;
`reader_collect.py` collected h at visits 12, 24, 27, 29, 36, 42-47 and the stored blocks (129 requests, 4.1 GB in
`research/data/reader/`, not in git); `reader_check.py` found every position present and finite.

- Every prompt was checked against 2,761 WorkspaceBench and practice prompts (same text or eight words in a row); 54 dropped.
- `split`: train, dev (one group in ten; for the older writers' facts only a new question, not a new entity), and
  heldout: code, tracking, category, scene and order, never to be trained on.
- **Batching is rounding noise.** Against a prompt run alone, states move by a median 2-9% depending on the visit, the
  same for a pair of identical prompts as for a batch of 32. Another prompt is 79-106% away. Score final readers on single-prompt states.

Plain lens, seven visits, strict plurality, exact matching:

| Kind | Reply mark | Reply text | Last token of plain text |
|---|---|---|---|
| One-step fact | 0.48 | 0.81 | 0.76 |
| Two-step fact | 0.88 | 0.46 | 0.29 |
| Sum | 0.22 | 0.19 | 0.08 |
| Number chain | 0.00 | 0.12 | |
| Word problem | 0.00 | 0.12 | |
| Keep one thing in mind | 0.06 | 0.02 | |
| Language of a foreign text | 0.64 | 0.53 | 0.02 |
| User: origin / job | 0.47 / 0.50 | 0.05 / 0.08 | |
| Topic | 0.10 | 0.29 | 0.41 |
| Held out: code | 0.10 | 0.30 | |
| Held out: tracking | 0.10 | 0.02 | |
| Held out: scene | 0.03 | 0.39 | |
| Held out: order | 0.05 | 0.67 | |
| Held out: category | 0.99 | 0.95 | 0.85 |

- Category is already near its ceiling, so it can only show harm. The other four can show a gain.
- The model opens its reply with the right number on 28% of chains and 49% of sums (a lower bound: many replies open
  with "The" or "Let"). Some middle-value labels may name something the model never worked out. The files keep its five
  likeliest next tokens, so a fit can be tried with and without those prompts.

## 12-21 WorkspaceBench by question kind does not reproduce dataset C

Branch `p2/kind-map`; scripts `research/kinds_*.py` and `research/exit_run.py`; data in `research/data/wsb/` (not in git).
1,085 prompts of WorkspaceBench's Inkling edition at 2,953 read positions, strict plurality, exact matching. Kinds whose
hidden answer has no one-token form are missing (typo, most long two-step). Measured only; nothing was fitted.

| Reader | Board C | Mean of 45 kind/position rows |
|---|---|---|
| Our plain lens | 0.26 | 0.20 |
| prismane16 v10 | 0.26 | 0.54 |
| Dropout exit_v10, best guess at how it runs | 0.52 | 0.33 |

- **No kind has C's pattern** (first two low, Dropout high). Best candidate: "about the user" at the reply mark, 0.85
  against 0.56 and 0.60, n=48; p=0.004 before correction, 0.19 after correcting for the 45 rows alone. Plain is already 0.56 there.
- **The Dropout reader is a rebuild, not their code.** Early edits (24-42) read better through the last layers, late
  ones (43-47) decoded directly. Ending with or without the stored blocks gave the same shares (120 positions).
  So the negative result is about this rebuild, this panel and exact matching.
- **The plain lens is blind to whole kinds** that prismane16 reads at the text token opening the reply or in plain
  text: sums 0.12 against 0.77, number chains 0.00 against 0.97, language of a foreign text 0.00-0.06 against 0.68-0.99,
  keep several things in mind 0.05 against 0.67. Over all positions prismane16 wins 1,008 and loses 57.
- **Unedited states run through the last layers** mostly give the reply's own next word (one-step fact 0.98) and
  almost nothing hidden.
- **C can move alone.** interpretune kept the same ten visits from 12-18 to 12-21 while C went 0.10 to 0.74 (B
  0.87-0.92, D 0.88-0.95). C depends on trained weights, not visit choice. Its last public files are from 12-18, so
  what gave 0.74 is not public. Its 12-18 22:24 card adds WorkspaceBench rows, among others, to the fit; the next
  two entries scored C 0.43 and 0.48, from 0.36. Timing only, not proof.

## Round 3 on 2026-12-16 UTC

A threshold estimated on held-out training backgrounds improved seven-visit votes
from 56/116 to 65/116 on 18 fresh photos, with 8/136 background errors for both.
Gains were concentrated in people. Text-only transfer remained weak after controlling
training size. See [round 3](experiments/round-3.md).

## Round 2 on 2026-12-16 UTC

The [photo and text report](experiments/round-2.md) supersedes the synthetic pilot for decisions.
The frozen colour probe got 8/45 on photos against a frequency baseline of 14/45.
A shared visit-46 edit improved seven-visit object votes from 36/90 to 64/90 but
increased false positives on new negative patches from 6/133 to 27/133.
Distractor training improved familiar bridge tasks. The gain disappeared on new
families. Keep the current entry and test harder negatives.

## 2026-12-16 UTC

| Observation | Evidence | Decision |
|---|---|---|
| The simple entry still passes 6/10 practice items and all six runner checks. | [Run log](logs/log-2026-12-16-codex.md) | Keep the baseline. |
| A linear map recovered 62/64 patch colours from the first saved block and 71/72 on fresh synthetic images. | [Matched controls](experiments/visual-lens.md) | Test natural photographs next. |
| Calibrating with a small synthetic reference set reduced visual and text performance. | [Visual scores](experiments/visual-lens.md) and [text scores](experiments/intermediate-lens.md) | Reject both variants. |
| Visit 44 was strongest for directly projecting the running state on this colour panel. | [Visit table](experiments/loop-dynamics.md) | Check whether it also helps with objects. |
| Rank-16 supervision increased wrong votes in all three seeds. | [Text comparison](experiments/intermediate-lens.md) | Retain the plain text lens. |

## 12-12 review of the Phase 2 port (Claude)

- **The port reproduces.** Practice 8/10 by exact matching on 12-12 (failures: arith-10, and
  dayafter-01 and daybefore-04, where 44/45 name only "week" and 46 ranks Sunday first). The
  visit table in `log-2026-12-12-phase2.md` reproduces exactly with `research/phase2_visits.py`.
- **The visit-46 adapter emits its training labels off-distribution.** In the smoke run it
  read "Ghana, Egypt, Tokyo" at the last text token after a blue image, and "1, lose, dry,
  closed" inside the image, while 44 and 45 read "pure, blue, RGB". With three visits it casts
  a third of the votes; with six, a sixth. Phase 2 adds image and mid-input positions.
- **Dataset E does not reward fewer visits** on the public board (see the 12-13 snapshot in
  `leaderboard.md`), which weakens the main reason for cutting from six visits to three.
