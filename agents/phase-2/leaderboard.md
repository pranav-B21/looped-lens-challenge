# Leaderboard notes

**Source:** `https://ndif-looped-lens-challenge.hf.space/api/leaderboard`, the public JSON that both the leaderboard and <https://waka.mx/loops> (Mihai Cosma, team waka.mx) read. To refresh, run `.venv/bin/python research/leaderboard.py`, which saves a snapshot to `research/data/leaderboard/` and prints a summary. Each entry reports only its scores, its run time and the visits it read. Nothing shows its lens or its read positions.

## How to use these notes

- **When to read them:** before choosing visits, picking the next lens idea, or deciding whether to submit. Read the newest snapshot first; the older ones are history.
- **Refreshing the data:** `.venv/bin/python research/leaderboard.py --top 15 --history 10`.
  - `--history N` prints every submission of the top N teams in time order: score, datasets, run time, flag, visits.
  - `--team "<name>"` prints one team's history; `--team "Pranav B"` is ours.
- **What the feed shows and doesn't:** it holds scores, run time, the union of visits read, and a `flagged` field. It never shows a lens, its positions or its code, so read the patterns as hints. Every idea taken from here still has to pass `LENS_RULES.md`.

## Snapshot on 2026-12-21 at 19:47 UTC

972 scored rows, 79 ranked teams, none flagged. Pranav B is **72nd at 0.4000**, unflagged;
we have not submitted since 12-16, so the drop from 62nd is other teams climbing.
The median team best is 0.5455. 10th is 0.638, 30th 0.582, 50th 0.515, 60th 0.448.
interpretune took first today at 0.706, with C 0.74, the highest C on the board.

| Entry | A | B | C | D | E | Overall |
|---|---:|---:|---:|---:|---:|---:|
| Photo v1 (us) | .30 | .76 | .26 | .66 | .02 | .4000 |
| Median team best | .8175 | .84 | .31 | .76 | .02 | .5455 |
| Leader (interpretune) | .96 | .89 | .74 | .94 | .00 | .706 |

- **We trail the median on every dataset but E.** A is the gap, 0.52 below the median.
  B, C and D are each 0.05–0.10 below it.
- **Visits:** all of the top 15 read 43–47, 13 of 15 read 42, and 12 of 15 read 24.
  Across all 972 entries, the mean-score difference with and without a visit is largest
  for 44 (+15.0 points), 45 (+9.2), 43 (+9.0), 42 (+8.2), 47 (+7.1) and 29 (+5.9). We read 24, 36 and 43–47,
  not 42 or 29. These differences are confounded by lens and are hints only.

## Snapshot on 2026-12-18 at 20:12 UTC

The [public feed](https://ndif-looped-lens-challenge.hf.space/api/leaderboard)
returned 716 scored rows and 70 ranked teams. The starter also carries a best
marker but has no rank. Earlier summaries included it in the team count.
Pranav B was **62nd at 0.4000**, unflagged. The median team best was 0.54175.
Dataset A had the largest difference from the median, 0.3000 against 0.79135.
No dataset identity follows from these numbers.

| Entry | A | B | C | D | E | Overall |
|---|---:|---:|---:|---:|---:|---:|
| Photo v1 | .3000 | .76 | .26 | .66 | .02 | .4000 |
| Simple | .3029 | .76 | .25 | .66 | .02 | .3986 |
| Leader | .95 | .90 | .64 | .93 | .02 | .6876 |

## Snapshot on 2026-12-15 at 23:00 UTC

The [earlier research](methods.md) recorded 69 ranked teams. Our simple entry was 60th.
These are historical values. Scores are rounded and overall uses the underlying precision.

| Entry | A | B | C | D | E | Overall |
|---|---:|---:|---:|---:|---:|---:|
| Simple | .303 | .76 | .25 | .66 | .02 | .399 |
| Hybrid | .367 | .70 | .23 | .58 | .02 | .379 |
| Organizers | .21 | .78 | .25 | .67 | .02 | .387 |
| Leader | .95 | .90 | .64 | .93 | .02 | .688 |

The A gap alone represents about 0.13 overall if all other scores stay fixed.
The dataset identities remain undisclosed. The [submission record](submissions.md) identifies our runs.

## Snapshot 2026-12-13 01:24 UTC: Phase 2 (187 scored entries, 52 teams)

- **Phase 2 scores five datasets.** `research/leaderboard.py` now prints E as well; before
  12-13 it showed only A–D, so the printed overall looked inconsistent with them.
- **Top five:** Ruikai Peng 0.650 (A .72, B .91, C .65, D .93, E .04), Razor R 0.600,
  Dropout 0.599, Chili 0.591, Amr Sobhy 0.588. Median team best is about 0.47.
- **Dataset E is near zero for everyone:** 0.00–0.10 on team bests, at most 0.16 on any entry.
  It barely separates teams, so A–D decide the ranking.
- **Fewer visits do not raise E on the board.** Mean E by visit count: 3 visits 0.028
  (17 entries), 4–7 visits 0.022–0.032, 10 visits 0.032 (67 entries). Mean A–D: 3 visits
  0.546, 8 visits 0.603, 10 visits 0.576. Confounded by lens, but no sign that trimming helps.
- **Teams on our candidate's visits:** carc.ai reads [44, 45, 46] and scores 0.427 and 0.415.
  lcb0b reads [43, 44, 45] and scores 0.449–0.468. Most of the top 15 read 8–10 visits,
  almost always including 42 or 43.
- **Starter visits** (15 entries) score 0.256–0.429.
- **Us:** no Phase 2 submission yet; one slot open in the current 6-hour window.
