# Phase 2 findings

## 12-21 Training set for our own direct reader, and where the plain lens starts

`research/reader_questions.py` (tables in `reader_tables.py`) writes 31,680 prompts read at 73,365 positions;
`reader_collect.py` collected h at visits 12, 24, 27, 29, 36, 42-47 and the stored blocks (129 requests, 4.1 GB in
`research/data/reader/`, not in git); `reader_check.py` found every position present and finite. No reader is trained yet.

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
