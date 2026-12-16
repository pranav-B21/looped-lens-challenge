# Paired training plan for the six-visit lens

**Phase 1 pilot complete.** The [Phase 2 entry](../phase-2/logs/log-2026-12-12-phase2.md) keeps the
original adapter at 46 and uses three visits. The harder-format advantage on
seed 0 did not repeat. See [the three-seed report](logs/log-2026-12-12-paired.md) for the
measurements, training-weight caveat and follow-up experiment.

**Research question**

Does giving more training weight to the weaker format of each
question help the lens find the intermediate in both formats on unfamiliar tasks?

The [December 12 review](logs/log-2026-12-12-review.md) found that the exact target was absent
from every readout on 74 of 79 failures. Keep visits 24, 36, 43, 44, 45 and 46, the
prescribed position, the token filter and the five plain logit readouts fixed. Change only
the training of the rank-64 adapter at 46. Keep the published v8 weights as the reference.

## 1. Reproduce the baseline offline

- [x] Join the cached training rows by prompt. There are 1,612 distinct prompts, with
  459 complete chat/plain pairs and 1,153 chat-only prompts. Check that paired rows agree
  on their target and options. Keep both versions in the same split.
- [x] Use the prescribed position from the cached states. Visit 46 is available for all
  2,071 training, 434 development and 174 held-out inputs. The state cache starts at
  visit 30. Reuse the five unchanged readouts from the archived v8 runs, including 24.
- [x] Reproduce the saved six-visit scores by omitting 47. Then replace only the 46
  readout using the local head and original weights. Report any changes in votes or
  scores from numerical differences. Compare all new adapters against this local control.

| Diagnostic split | Both formats pass | Chat only passes | Plain only passes | Neither passes |
|---|---:|---:|---:|---:|
| Development | 113 | 52 | 17 | 35 |
| Held-out families with both formats | 8 | 14 | 1 | 15 |
| December stress test | 0 | 8 | 9 | 31 |

The table uses saved v8 votes without visit 47. The held-out row includes 38 complete
pairs. Keep all 174 inputs for the separate per-family pass rate. The December stress
test is now diagnostic because we have inspected its failures.

## 2. Run one controlled training comparison

- [x] Reuse the loss and adapter in `research/answer_lens.py` and the training recipe
  in `research/broad_lens.py`. Preserve the old checkpoints. Write new outputs under
  `research/data/` with the seed and training configuration.
- [x] Use identical batches of prompt groups for both runs. For a paired prompt, the
  control averages the two target losses. The candidate gives 75% weight to the higher
  loss and 25% to the lower one. Singletons get their usual loss in both runs.
  Match initialization, update count, optimizer and data order. Start with one seed.
- [x] Measure how often the target appears in the top ten at 46 and across all six
  visits. Also report passes in each format, passes in both, gains and losses by family,
  and the number of cases where a distractor outranks a present target.
- [x] If coverage and paired passes improve together on development without a drop
  greater than two percentage points in the held-out family mean, repeat with two
  more seeds. Otherwise inspect the failures before collecting more data.

## 3. Decide where to spend new compute

| Pilot result | Next action |
|---|---|
| Better coverage and more pairs pass across seeds | Freeze the recipe and test it on new families. |
| Coverage improves but votes still fail | Inspect distractor ranks at 46. Test a ranking loss only if this explains a substantial share of misses. |
| Coverage stays flat or falls | Collect missing plain counterparts for a balanced sample across families. Refit the control first to isolate the effect of additional data. |
| Both formats still miss the same latent targets | Add original tasks with unwritten intermediate labels. Compare a J-lens initialization with the existing adapter only after testing the data change alone. |

## 4. Confirm transfer before promoting a candidate

- [ ] Set aside 200 new pairs across four unseen task families, 50 per family. Reserve
  whole operations and templates, check for overlap with earlier inputs, and verify
  single-token labels. Lock the questions before comparing models.
- [ ] Collect the shared readouts and visit-46 state once per input. Compare the frozen
  candidate with the six-visit baseline on the same states. Score a pair only when both
  variants pass. Report a paired 95% bootstrap interval by resampling whole pairs within
  each family. Report individual family results alongside the average.
- [ ] Proposed promotion criteria are a gain of at least five percentage points in
  paired passes, a positive lower confidence bound, and no more than a two-point loss
  in the existing held-out family mean. These are working thresholds. An inconclusive
  result leaves the six-visit baseline in place. Keep this set out of future tuning.
- [ ] Before any release, check the applicable runner, verify local and NDIF agreement,
  and run practice, custom prompts and regression tests. Obtain approval before
  publishing weights or submitting. No leaderboard runs are needed for the pilot.
