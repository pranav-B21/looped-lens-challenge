# Phase 2 findings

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
