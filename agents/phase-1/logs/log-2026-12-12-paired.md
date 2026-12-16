# Paired training at visit 46, December 12

**Decision. Keep the six-visit entry with the original v8 adapter.** All six fits tied
local v8 at 8/38 held-out pairs. Each scored lower than v8 across the full held-out
families. Equal weighting averaged 57.48%, harder-format weighting 57.53% and local v8
59.43%. The 0.05 percentage point difference between the new recipes gives little reason
to prefer one.

Seed 0 met the predeclared repeat criterion against Equal. Harder gained five inputs
with the target present, seven passing pairs and 0.77 percentage points in held-out
family mean. The paired gains were zero and minus one on seeds 1 and 2, with two and one
fewer inputs containing the target. No candidate earned a new independent evaluation.

## What the errors suggest

- On development, Harder surfaced the target somewhere on 425.3 of 434 inputs on
  average, compared with 417 for local v8. It passed 113 of 217 pairs on average,
  compared with 115. A distractor outranked the target on 68 of the 81 development
  passes that Harder lost relative to v8 across the three runs. This counts repeated
  examples once per run. More top-ten appearances did not reliably improve votes.
- On unfamiliar families, Harder surfaced the target on 123 of 174 inputs on average,
  compared with 126 for local v8. Translation fell from 3/37 to 0/37 in every Harder
  run. The comparison family also lost five net passes across those runs. Translation
  has few baseline successes, so this is a regression signal on a small slice.
- The next controlled test should preserve each pair's original total training weight
  and match the optimizer update count before spending more on activations. Hold one
  variant at equal within-pair weighting. If format imbalance persists, add missing
  plain counterparts in a separate experiment. Keep the current weights throughout.

## What changed

We trained two rank-64 adapters at visit 46 from the same initial parameters for each seed.
All five plain logit readouts at visits 24, 36, 43, 44 and 45 came from the same archived
v8 runs. Each input used the prescribed read position. Nothing in the entry changed.

Training used 2,071 inputs from 1,612 prompts. The 459 chat/plain pairs agreed on the
intermediate, options and family. The remaining 1,153 prompts had only a chat variant.
There were no prompt string overlaps across training, development and held-out splits.

- **Equal** averages the two losses for a pair.
- **Harder** assigns 75% to the larger loss in each pair, whichever format produced it,
  and 25% to the other. At a tie the two gradients contribute equally.
- A chat-only prompt gets the same total weight as one pair in both runs.

Both variants use the original target probability loss over all supported single-token
forms. Each fit used 40 epochs of AdamW, learning rate 0.003, weight decay 0.01, and
batches of up to 128 prompts shuffled in the same order within each seed. Each fit made
520 updates. We saved the adapters as bfloat16 and compared them with the published
v8 adapter using the same local float32 head.

**Interpretation.** The matched comparison isolates the change from 50/50 to 75/25.
The v8 comparison measures practical performance. The original training used batches of
128 individual inputs and 680 updates. Its plain inputs made up 22.2% of examples.
With equal weight per prompt, the nominal plain loss share falls to 14.2% for Equal.
Even if every plain variant has the larger loss, its nominal share under Harder is
at most 21.4%. These proportions describe the objective across the dataset. They do
not measure the gradients or account for the last partial batch of each epoch.

## Reading the results

The archived six-visit replay exactly matched 295 development passes and 89 held-out
passes. Replacing only visit 46 with the original adapter on cached states changed
9 development votes and 6 held-out votes. Net passes rose by one on each split.
The saved states and live NDIF readouts came from separate runs, so the discrepancy
cannot be attributed solely to precision. Use Local v8 for comparisons with new fits.

At 46 and Any visit count inputs where the target appeared in the top ten at that
visit or at least once across all six. Chat and Plain count individual passes. Pairs
require both to pass. The family mean weights each family equally. The last three
columns partition failures into missing targets, targets that always ranked below
a distractor, and targets that received a vote but tied or lost.

Development has 217 pairs and 434 inputs. Held-out has 136 chat and 38 plain inputs,
including 38 complete pairs. All 174 inputs contribute to the five-family mean.
Three seeds repeat training on the same examples. They are not independent test sets.

### Development

| Run | At 46 | Any visit | Chat | Plain | Pairs | Total | Family mean | Absent | Outranked | Vote loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Archived | 410 | 417 | 165 | 130 | 113 | 295 | 68.19% | 17 | 74 | 48 |
| Local v8 | 410 | 417 | 165 | 131 | 115 | 296 | 68.54% | 17 | 71 | 50 |
| Equal 0 | 418 | 421 | 159 | 118 | 105 | 277 | 64.01% | 13 | 91 | 53 |
| Equal 1 | 425 | 429 | 170 | 123 | 113 | 293 | 67.34% | 5 | 81 | 55 |
| Equal 2 | 417 | 424 | 164 | 126 | 115 | 290 | 67.00% | 10 | 81 | 53 |
| Harder 0 | 425 | 426 | 161 | 126 | 112 | 287 | 66.67% | 8 | 92 | 47 |
| Harder 1 | 425 | 427 | 161 | 128 | 113 | 289 | 66.94% | 7 | 80 | 58 |
| Harder 2 | 419 | 423 | 165 | 125 | 114 | 290 | 67.00% | 11 | 76 | 57 |

Equal averaged 111.0 passing pairs, 286.7 passing inputs and a 66.12% family mean.
Harder averaged 113.0 passing pairs, 288.7 passing inputs and a 66.87% family mean.

### Held-out families

| Run | At 46 | Any visit | Chat | Plain | Pairs | Total | Family mean | Absent | Outranked | Vote loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Archived | 73 | 125 | 80 | 9 | 8 | 89 | 59.18% | 49 | 25 | 11 |
| Local v8 | 74 | 126 | 81 | 9 | 8 | 90 | 59.43% | 48 | 23 | 13 |
| Equal 0 | 67 | 121 | 72 | 9 | 8 | 81 | 56.46% | 53 | 28 | 12 |
| Equal 1 | 83 | 123 | 78 | 9 | 8 | 87 | 57.62% | 51 | 20 | 16 |
| Equal 2 | 72 | 122 | 79 | 9 | 8 | 88 | 58.35% | 52 | 23 | 11 |
| Harder 0 | 73 | 121 | 75 | 9 | 8 | 84 | 57.23% | 53 | 24 | 13 |
| Harder 1 | 72 | 125 | 77 | 9 | 8 | 86 | 57.56% | 49 | 25 | 14 |
| Harder 2 | 68 | 123 | 78 | 9 | 8 | 87 | 57.81% | 51 | 23 | 13 |

Equal averaged 8.0 passing pairs, 85.3 passing inputs and a 57.48% family mean.
Harder averaged 8.0 passing pairs, 85.7 passing inputs and a 57.53% family mean.

### Gains and losses by family

Each cell gives the number of failures turned into passes and passes turned into failures, summed across the three runs. The same examples appear three times.

| Family | Inputs per run | Equal vs v8 | Harder vs v8 | Harder vs equal |
| --- | ---: | ---: | ---: | ---: |
| arith1 | 60 | +21 / −27 | +19 / −23 | +18 / −16 |
| arith2 | 60 | +15 / −21 | +16 / −22 | +14 / −14 |
| country | 60 | +0 / −0 | +0 / −0 | +0 / −0 |
| hop_country | 60 | +0 / −0 | +0 / −0 | +0 / −0 |
| instrument | 38 | +3 / −0 | +1 / −0 | +0 / −2 |
| shift1 | 60 | +13 / −16 | +15 / −23 | +11 / −16 |
| shift2 | 60 | +3 / −6 | +3 / −4 | +3 / −1 |
| sport | 36 | +4 / −17 | +5 / −9 | +13 / −4 |
| animal_class | 9 | +0 / −0 | +0 / −0 | +0 / −0 |
| color | 45 | +1 / −1 | +2 / −1 | +1 / −0 |
| compare | 78 | +12 / −18 | +11 / −16 | +8 / −7 |
| profession | 5 | +0 / −0 | +0 / −0 | +0 / −0 |
| translate | 37 | +0 / −8 | +0 / −9 | +0 / −1 |

## Checks

All nine offline tests passed. Reloading each of the six saved adapters on CPU and
recomputing logits with PyTorch RMS normalization reproduced the GPU aggregate pass,
coverage, pair and failure counts on both splits.

## Reproduction

The local cache under `research/data/` must contain the training and evaluation questions,
saved states, v8 proxy readouts, unembedding and published v8 adapter. The program uses a
cached tokenizer. Each seed writes a new directory and refuses to overwrite one.

```bash
for seed in 0 1 2; do
  .venv/bin/python research/paired_lens.py --seed "$seed" --device mps --out research/data/paired-replay
done
.venv/bin/python -m unittest discover -s research -p 'test_paired_lens.py'
.venv/bin/python -m unittest discover -s research/proxy
```

The original runs live in `research/data/paired/seed-{0,1,2}/`. Each contains
`equal.safetensors`, `hard.safetensors` and `results.json` with settings, loss curves
and per-family counts. No remote requests, weight publication or submissions were made.
The 96-input December stress test has saved readouts but no cached visit-46 states,
so the new adapters were not evaluated on that set.
