# Leaderboard notes

**Source:** `https://ndif-looped-lens-challenge.hf.space/api/leaderboard`, the public JSON that both the leaderboard and <https://waka.mx/loops> (Mihai Cosma, team waka.mx) read. To refresh, run `.venv/bin/python research/leaderboard.py`, which saves a snapshot to `research/data/leaderboard/` and prints a summary. Each entry reports only its scores, its run time and the visits it read. Nothing shows its lens or its read positions.

## How to use these notes

- **When to read them:** before choosing visits, picking the next lens idea, or deciding whether to submit. Read the newest snapshot first; the older ones are history.
- **Refreshing the data:** `.venv/bin/python research/leaderboard.py --top 15 --history 10`.
  - `--history N` prints every submission of the top N teams in time order: score, datasets, run time, flag, visits.
  - `--team "<name>"` prints one team's history; `--team "Pranav B"` is ours.
- **What the feed shows and doesn't:** it holds scores, run time, the union of visits read, and a `flagged` field. It never shows a lens, its positions or its code, so read the patterns as hints. Every idea taken from here still has to pass `LENS_RULES.md`.

## Snapshot on 2026-12-22 at 19:17 UTC (1,056 scored entries, 80 teams)

| Entry | A | B | C | D | E | Overall |
|---|---:|---:|---:|---:|---:|---:|
| Ours, rank 24 | .93 | .86 | .36 | .82 | .04 | .602 |
| interpretune, 1st | .96 | .89 | .86 | .93 | .00 | .728 |
| umdnn, 2nd | .94 | .91 | .77 | .94 | .02 | .716 |
| waka.mx, 3rd | .96 | .88 | .76 | .94 | .02 | .712 |

Gaps to the leader: C .50, D .11, B .03, A .03. C alone is worth .10 overall, about four fifths of the .127 gap.
interpretune moved C from .24 to .86 between 12-21 01:15 and 12-22 13:17 UTC with the same ten visits, so its gain came from the lens, not the visits.
We read eight visits; most of the top 15 read ten, commonly adding 29, 34 or 40.

## Snapshot on 2026-12-22 at 03:50 UTC (1,005 scored entries, 80 teams)

| Entry | A | B | C | D | E | Overall |
|---|---:|---:|---:|---:|---:|---:|
| Ours, rank 47 | .93 | .76 | .26 | .67 | .02 | .527 |
| interpretune, 1st | .96 | .89 | .75 | .94 | .00 | .708 |
| Ruikai Peng, 2nd | .95 | .90 | .64 | .93 | .02 | .688 |
| Yelarys Yertaiuly, 3rd | .97 | .95 | .56 | .84 | .02 | .667 |

Our A now matches the top teams. Against the leader the gaps are C .49, D .27, B .13 and A .03,
so the text questions hold almost all the remaining score (about .18 overall). E is near zero for all.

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
