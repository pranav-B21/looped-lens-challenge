# Phase 2 findings

## Round 5 on 2026-12-18 UTC

The [independent comparison](experiments/round-5.md) confirmed 14 additional
correct patch votes, ten for people. Seven of 30 photos improved and none
declined. The 34 background errors and all 608 text outcomes were unchanged.
V2 passed the local criteria. Leaderboard transfer remains unknown.

## Round 4 on 2026-12-18 UTC

The frozen visit-46 edit gained 71 correct single lines, all for person, dog or
pizza. Reusing it at all visits added seven correct pluralities over submitted
v1. A separate five-label fit at 24 added 59, including 11 on patches with no
person area. It added one background error. These are reused photos. See the
[full comparison and missing text check](experiments/round-4.md).

## Tuned lens: a measured dead end (2026-12-15)

A per-visit correction trained on generic text, with no labels, reads intermediates worse than
the plain logit lens. Training data: 9,251 positions from 400 Wikitext and chat-wrapped Alpaca
texts, at 15 visits, about 1 h of NDIF. Scored offline on cached question states at the read
position, held-out families (174), visits 44–46:

| Lens | Held-out family mean |
|---|---|
| Plain logit lens (the entry) | **0.587** |
| Ridge toward identity, lambda 10 / lambda 0.1 | 0.558 / 0.510 |
| KL to the final distribution, rank 64 / no bias | 0.396 / 0.402 |
| Tuned 36, 40 + plain 43–46 | 0.491–0.574 |

- **Not underfitting:** on generic text the KL fit is 4–5x below the plain lens's at every visit.
- **Why:** a tuned lens learns the next token, and at the read position that isn't the
  intermediate. At 44 it drifts toward digits and the subject's own words, and drops the
  category words that name the answer ("orange", " birds").
- **Lie detectors passed:** local top-1 matches NDIF's on 99.4–99.8%, the plain lens reproduces
  the official runner within 0.02, and lambda 1e6 reproduces the plain lens exactly.
- **Decision:** don't chase "match the final prediction" objectives. Visits 30–42 stay
  unreadable by every direct readout tried (plain, tuned, `final_input` mix, J-lens pilot).
- **Evidence:** `agents/tuned-lens.md` and the code (`research/collect_acts.py`,
  `train_lens.py`, `train_tuned_kl.py`, `tuned_eval.py`) on branch `idea/tuned` @ `1a004b5`.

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
