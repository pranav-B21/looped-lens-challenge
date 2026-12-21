# Round 5 | Independent validation of the visit-24 correction

December 18, 2026. The frozen five-label correction passed the four local checks.
We integrated it on `p2/candidate-v2` while retaining the same visit-46 reader,
other visits and fixed token filter. The public best remains [v1](round-3.md).
A gain on these photos cannot establish a gain on Dataset A.

## Fresh photos

Both readers received the same seven states per patch. Each prediction used the
running state of just that visit and position. After local decoding, the first
exact COCO name on each line voted. A strict plurality determined the winner.

| Measure | Submitted v1 | Candidate v2 |
|---|---:|---:|
| Correct winners on 212 eligible patches | 103 (48.6%) | 117 (55.2%) |
| Wrong winners on those patches | 46 | 42 |
| Ties or abstentions on those patches | 63 | 53 |
| Correct winners on 177 eligible patches with no person area | 92 | 96 |
| False winners on 147 backgrounds | 34 | 34 |
| Correct individual votes at visit 24 | 36 | 74 |

The gain was 6.6 percentage points. Seven photos improved, 23 were unchanged
and none declined. No previously correct patch was lost. Ten extra wins named
people, two named pizza and two named couches. The four wins without people
came from four photos. The other 23 photos and the unchanged dog and chair
totals limit the case for generalization. Patches from one photo are dependent.

A fixed seed selected 30 COCO validation images after excluding all 114 earlier
IDs. Image hashes also had to be disjoint. Four images each were selected for
person, dog, couch, pizza and chair, plus five other scenes and five sparse
scenes. Only the four person images could include annotated people. This is a
deliberately selected diagnostic. Of 480 patches, 121 had only partial coverage
or lacked a reachable positive and were outside both denominators. We kept the
[Round 4 mask and label rules](round-4.md).

## Labeled text

These were existing self-authored prompts with fresh states at all seven visits,
including the previously missing visit 24. We grouped equal-length inputs without
padding and used only each question's prescribed read position.

| Split | v1 passes | v2 passes | Top tens changed at 24 |
|---|---:|---:|---:|
| Direct development | 108/254 | 108/254 | 2 |
| Intermediate development | 88/180 | 88/180 | 0 |
| Held-out direct | 86/174 | 86/174 | 0 |

All 608 pass/fail outcomes agreed. Results use local exact matching. The local
raw top tens at 24 overlapped NDIF's by 98.56% on photos and 98.14% on text.
Both arms use the same cached states and local vocabulary projection.

## Decision

Before running, we required at least five percentage points more correct winners,
a positive gain without people, at most one point more background errors and
at most one point of regression per text split. All passed. V2 has two separate
static checkpoints. The added download is a deployment risk. Test that the
official runner loads both and reproduces selected patch decisions before any
submission. The [run log](../logs/log-2026-12-18-round-5.md) lists the checks.
