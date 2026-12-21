# Round 6 | Reading stored blocks at the same position

December 21, 2026. **V3 recovered 128 of 212 eligible patches (60.4%) against
117 (55.2%) for v2.** All 608 text pass/fail outcomes matched v2. This is a
local test on previously examined photos, with fresh states. V3 has no public
score. Keep the submitted v1, the v2 checkpoint and the plain control intact.

## What changed

V2 adjusts the running state at 24 and 46. V3 uses the running state and the
stored blocks supplied to each of visits 24, 36 and 46. Each call normalizes
those vectors individually, concatenates them, and projects onto five object
directions. A threshold learned on training backgrounds suppresses weak
evidence. Only the running state receives the correction before the normal
vocabulary projection. Other visits, the fixed filter and the seven-visit
manifest stay unchanged. Calls share only static weights and token IDs.

The object labels are person, dog, pizza, chair and couch. The five directions
use the same token groups as the Round 4 refits. We kept the ridge penalty at
0.1, the strength at 0.25 and the threshold at the 97.5th percentile of the
largest background score in six whole-photo training folds.

## Matched comparison on 30 photos

Each reader used the same NDIF forward passes. Training used the 114 older
photos. The 30 photos in this table were excluded from fitting. We have seen
them in earlier experiments, so this is an exploratory comparison.

| Reader | Correct / 212 | Wrong winners | False on 147 backgrounds | Correct without person area / 177 |
|---|---:|---:|---:|---:|
| Frozen v2 | 117 | 41 | 33 | 96 |
| Running state with generic text controls | 125 | 41 | 33 | 99 |
| Running state, photo training only | 126 | 39 | 33 | 100 |
| **V3 with stored blocks, photo training only** | **128** | **38** | **33** | **100** |

V3 gained 12 patches and lost one. Seven photos gained correct patches, one
lost a patch and 22 were unchanged. Net gains were seven person, two pizza
and two couch. The larger fit and changing the set of corrected visits account
for much of the gain over v2. Only two net hits separate the matched running
state and block readers in this table.

Both v2 and v3 passed 110/254 direct development, 89/180 intermediate and
88/174 held-out direct text prompts. Two lines on direct development questions
changed their top ten. All pass/fail outcomes matched. Exact matching omits
the public judge's broader rules.

## Rotating the test photos

We split the earlier 72 evaluation photos into three groups of 24. In each
fold, the matched block and running-state versions used the original 42
training photos plus the other 48. Each photo was scored once with a reader
that excluded it from training and calibration. These are three fits.

| Reader | Correct / 585 | Wrong winners | False / 256 | Correct without person area / 315 |
|---|---:|---:|---:|---:|
| V2 | 320 | 89 | 54 | 192 |
| Running state only | 346 | 88 | 53 | 193 |
| Running state and blocks | 363 | 80 | 52 | 198 |

Against the matched running-state reader, adding blocks gained 27 patches
and lost 10. Eighteen photos improved and six declined. Resampling 72 whole
photos 10,000 times gave a 95% percentile interval of +5 to +30 net patches.
This describes variability within this selected set with fixed predictions.
It does not account for refitting, method selection or the hidden tasks.

## Other checks

- The initial five-way probe on 42 training and 72 evaluation images improved
  from 356/430 to 378/430 at 24 and 343/430 to 366/430 at 46 with the blocks.
  This restricted test motivated the full-vocabulary comparison.
- The running-state sweep compared two label counts, two threshold rules and
  three visit combinations. On the original Round 5 states, the strongest
  reached 126/212. The five-label refit with generic text controls gained
  34 correct votes across three rotating folds, including 30 additional
  training images from Round 5. The more complex 26-label fits did not win.
- Separately, merging whitespace and case variants in the top ten of v2 gained
  four text passes on balance and one photo patch, with one additional background
  error. Only one net text gain was on held-out families. V3 retains the original
  filter and ranking to keep the comparisons separate.

## Decision

V3 passed the local five-point gain, non-person gain, background and text
criteria. There is still limited evidence for gains on objects other than
people. Test the frozen checkpoint on genuinely new images before claiming
generalization. See the [run log](../logs/log-2026-12-21-round-6.md).
