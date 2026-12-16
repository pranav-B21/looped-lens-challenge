# Lens and evaluation review, December 12

**Verdict.** Keep v8 as the historical baseline and keep the six-visit candidate for its lower
projection count. The fresh comparison found no accuracy gain. The biggest problem is how we select experiments.

## What worked and what failed

| Phase 1 entry | A | B | C | D | Public mean |
|---|---:|---:|---:|---:|---:|
| Starter, four datasets | .67 | .5556 | .76 | .25 | .5589 |
| v7 | .49 | .7444 | .73 | .23 | .5486 |
| v8 | .59 | .7444 | .75 | .26 | .5861 |
| v9 | .34 | .9000 | .49 | .09 | .4550 |
| v8 repeat | .59 | .7333 | .73 | .26 | .5783 |

Source: saved public snapshot `20261204T164535Z` and the v8 repeat recorded in `33069f3`.
These are public results, separate from any final hidden evaluation.

1. **Generalization is the main risk.** v9 beat v8 locally on all three splits below. It lost
   13.1 points on the public mean. The local families reward skills that transfer to B, while
   A and C often move in the opposite direction. Choosing fusion weights on the held-out
   families also made those scores optimistic. No single change explains the failure because
   v9 changed position, visit count and decoder together.
2. **Keep the trained vote at 46.** Omitting it from v8 lost 38 held-out passes and recovered
   none. As a standalone detector it was weak on unfamiliar families. Its value came from
   contributing evidence alongside the plain logit votes. The wider training and move from
   44 to 46 in v8 improved over v7, but that comparison cannot separate their effects.
3. **Keep the swap audit.** At visit 42 the coda lens followed the host more than the donor
   on unfamiliar families (20% vs 7%). At 46 it followed the donor more (51% vs 6%). Passing
   that check did not guarantee a high leaderboard score.
4. **Deprioritize visits 37–42 for direct readers.** The J-lens pilot showed some signal at
   32–35. Mixing block states still left 37–42 weak. The best late J-lens combination was
   selected on the same data used to report it. See `03d150e` on `idea/j-lens`.

## Replay of saved NDIF readouts

Run `.venv/bin/python research/proxy/ablate.py` with the local proxy cache. Each row averages
family pass rates equally. The counts show individual questions. All scores use exact matching.

| Split | v8 | v9 | v8 without 47 | Passes before → after removing 47 |
|---|---:|---:|---:|---:|
| Development | .6632 | .7737 | .6819 | 286 → 295 of 434 |
| Held-out families | .5918 | .7540 | .5918 | 89 → 89 of 174 |
| New prompt forms | .5306 | .8072 | .5306 | 100 → 100 of 173 |

Removing 47 recovered four arithmetic and five calendar questions. No question regressed.
Dropping 24 or 36 individually cost two or three held-out passes. The six-visit candidate
uses one fewer vocabulary projection per question. No end-to-end speedup was measured.
The share of individual lines voting correctly on held-out examples rose from 19.9% to
22.3%. This uses known options and cannot predict an open-ended judge.

## Evaluation fixes

Run `.venv/bin/python research/proxy/fit.py`. The default excludes the training sample, two
historical entries that used multiple positions and families with fewer than ten questions.
The size cutoff is a reporting choice. Use `--include-training --include-flagged --min-questions 1`
for the wider diagnostic. The script now checks each part for complete, unique question IDs
and valid readouts. All 54 archived parts passed. Older caches have no commit fingerprint.

With seven related versions, the sports correlation with B stays positive when dropping any
one version (0.96–0.99). The best positive A correlation is 0.40. C's few-shot correlation
ranges from −0.61 to 1.00. Only four versions have D scores. Treat these as sensitivity checks.
They do not identify hidden tasks.

## Validation

The branch's runner and an isolated copy of upstream `59aa1a3` both scored 8/10 on NDIF
practice. The legacy run made two requests of five. All ten questions had identical layer
votes across runs, though token rankings varied. The upstream runner also returned six
complete readouts for each of six original plain and chat prompts. This was a format test.
Five offline regression tests cover the manifest, cache, vote replay and proxy checks.
Run `.venv/bin/python -m unittest discover -s research/proxy`.

## Fresh check after choosing the visits

We ran the function entry on NDIF at seven visits, then replayed the six-visit candidate
on the same readouts. Each of 48 original questions was asked in chat and plain formats.
No input string matched the first or broad training sets. The targets and options have
single-token forms. All 96 outcomes were unchanged when dropping visit 47.

| Family | Chat passes / 12 | Plain passes / 12 | Both / 12 |
|---|---:|---:|---:|
| Quarter turns | 0 | 6 | 0 |
| Preceding item in a sequence | 0 | 3 | 0 |
| Word behind an initial | 8 | 0 | 0 |
| Larger operand before addition | 0 | 0 | 0 |
| **Total** | **8** | **9** | **0** |

Both designs passed 17/96 and 0/48 pairs. The six-visit readouts missed the exact target
entirely on 74 of 79 failures. A distractor ranked above it on the remaining five. A vote
change alone cannot recover an absent target under exact matching. Correct individual
votes rose from 8.18% to 8.51% of all lines, with a decline on the sequence task.
These are small synthetic tests of format sensitivity. They do not estimate a hidden score.

Reproduce with the local, untracked data using
`.venv/bin/python research/proxy/ablate.py --paired research/data/review/fresh/questions.jsonl research/data/review/fresh-output/readouts.jsonl`.

**Priority for training.** Train on paired plain and chat variants of the same latent task,
using the same prescribed position and intermediate label for each format. Keep each pair
together when splitting data. Reserve entire templates and operations for evaluation.
Measure target presence in the top ten before tuning votes. No submission was made.
