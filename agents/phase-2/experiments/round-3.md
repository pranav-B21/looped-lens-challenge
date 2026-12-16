# Round 3 | A more selective visual correction

2026-12-16 UTC. **The first candidate passed both offline panels.** It improved
object recovery without increasing measured background errors. Most of the extra
correct votes named people. The leaderboard showed no improvement on Dataset A.

## Official Phase 2 result

The [leaderboard](https://ndif-looped-lens-challenge.hf.space/) scored the candidate
at **0.4000**. Rank stayed at 60 of 69 teams. The organizer reported 448.14 seconds.

| Measure | Simple lens | Candidate | Change |
|---|---:|---:|---:|
| Overall | 0.3986 | 0.4000 | +0.0014 |
| A | 0.3029 | 0.3000 | −0.0029 |
| B | 0.7600 | 0.7600 | 0 |
| C | 0.2500 | 0.2600 | +0.0100 |
| D | 0.6600 | 0.6600 | 0 |
| E | 0.0200 | 0.0200 | 0 |

Only C increased. One comparison cannot distinguish that small change from run
variation. The local test measured five object labels with a strict plurality.
We do not know which tasks the organizers assign to A. Test broader vocabulary
and individual readouts on local data before relying on this proxy again.

## Why the threshold helps

An image patch can resemble an object even when that object is absent. The previous
reader turned these weak associations into votes. This time, we measured how strong
an association the reader can produce on background patches alone.

We split 42 training photos into six folds, keeping all 16 patches of each photo
together. Fit on five folds, predict the sixth, then rotate. On each of 377 patches
with zero annotated area from the five target categories, take the largest of the
five predicted scores. Their 97.5th percentile was **0.44494048**. Subtract this
fixed value from all five scores and apply ReLU. Below it the correction is zero.

We then refit on all 42 photos with 288 text controls. At visit 46 the same low-rank
map applies to every activation. It uses only the running state. All other visits
and the static token filter are unchanged. The threshold is a parameter of the
projection. The entry never chooses a reader or changes the filter by input type.

## What we tested

The [COCO validation source](https://huggingface.co/datasets/merve/coco/blob/main/annotations/instances_val2017.json)
provided 24 additional training photos, 24 initial evaluation photos and 18 fresh
confirmation photos. We combined the new training images with the earlier 18.
Across the three new splits there were 66 distinct photos and 1,056 patch positions.
Photo IDs and content hashes were checked. Selection intentionally included multiple
classes, mixed scenes and images without target labels. This is a selected diagnostic.

The five labels are person, dog, couch, pizza and chair. The eight-label diagnostic
adds cat, bus and car. Each visit returns ten tokens from the full vocabulary.
We count the first exact label per line, require a strict plurality across seven
visits and accept any object covering at least 20% of a patch. Background means
zero mask area from all labels in the panel. Partial overlaps below 20% do not
count as negatives. We count false object votes against those masks.

### First evaluation on 24 photos

| Visit-46 edit | Five correct / 158 | Five false / 173 | Eight correct / 186 | Eight false / 140 | Changed text top choices / 608 |
|---|---:|---:|---:|---:|---:|
| Plain | 56 | 10 | 77 | 16 | 0 |
| Previous full | 112 | 38 | 131 | 31 | 13 |
| Previous half | 88 | 19 | 108 | 20 | 9 |
| Refit with extra photos | 118 | 35 | 138 | 31 | 14 |
| Upweight difficult backgrounds | 118 | 35 | 138 | 31 | 15 |
| Eight labels, equal patch weights | 105 | 30 | 128 | 36 | 21 |
| Eight labels, balanced classes | 104 | 27 | 126 | 33 | 23 |
| Fixed offset of 0.15 | 106 | 17 | 127 | 22 | 1 |
| **Offset learned from training backgrounds** | **71** | **10** | **92** | **16** | **0** |

The working criteria in `83badcc:research/round3_protocol.md` were at least five
percentage points more recovery on both panels, at most one point more false
positives, and at most one point of text regression on any split. These are local
research criteria. The learned offset was a follow-up after evaluating the initial
methods, so the fresh panel matters. Hard-negative training quadrupled the weights
of 94 high-scoring background patches. Eight-class fits used only the 24 new
training images with all labels available. They have fewer training photos.

### Independent confirmation on another 18 photos

| Metric | Plain | Candidate |
|---|---:|---:|
| Five-label correct votes | 56/116 | **65/116** |
| Five-label wrong votes on positives | 5/116 | 4/116 |
| Five-label false votes on backgrounds | 8/136 | 8/136 |
| Eight-label correct votes | 56/117 | **65/117** |
| Eight-label false votes on backgrounds | 10/136 | 10/136 |

Six photos gained correct patches and twelve were unchanged on the five-label panel.
Person hits rose from 4/44 to 13/44. Dog gained one hit and pizza lost one.
The new panel has few cat patches and no qualifying bus or car patches. The two
panels overlap and cannot be counted as independent replications. Patch-level
results on a small set of photos cannot establish the leaderboard effect.

The candidate left all 608 cached text states unchanged at bfloat16 precision,
including 180 intermediate questions, 254 direct development prompts and 174
held-out direct inputs. Text evaluation covers visit 46. All photo scores use the
original seven visits. The local checkpoint and code checks are in the [run log](../logs/log-2026-12-16-round-3.md).

## Text transfer with a fixed training budget

Each model used 1,024 examples and three seeds. The familiar control samples from
the whole training pool. Each held-out fit removes the corresponding task and
related families before sampling. The weaker version retains a quarter of that
learned state correction. Scores are mean correct votes out of 60 inputs per family.

| Family | Plain | Familiar | Held out | Held out, quarter strength |
|---|---:|---:|---:|---:|
| Arithmetic | 15 | 42.3 | 2.7 | 16 |
| Calendar shifts | 16 | 32.7 | 17.7 | 16 |
| Country bridge | 46 | 58.3 | 39.7 | 45.3 |

The different folds are different models. Weakening the edit mostly restores the
plain result. Keep the baseline text reader. These are constructed intermediates on
previously examined prompts, with no claim that the model solved every example.
