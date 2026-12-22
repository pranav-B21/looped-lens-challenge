# Round 8: a wider and better-labelled patch reader (2026-12-21)

**Why.** The first patch reader took Dataset A from .30 to .69. We looked for what held it back.

**What we checked**
- Picture size: the submitted reader did about as well on whole photos at 640 pixels (objects 80-81%, against 82%). Not the cause. A 960 test was started and stopped, so it has no result.
- Colours: the old labels called dull pixels gray. It named a vivid main colour about 25% of the time.
- Picture types: a photo-only reader finds a right word on few patches of drawn charts, pages and patterns.

**What changed.** Colours labelled by hue. Objects labelled from COCO panoptic outlines (full weight)
plus Visual Genome boxes (half weight). 2,400 more photos, two thirds of them whole at 640 pixels.
600 drawn pictures. Words are ranked by lift over how common they are (power .5). Penalty .1, rank 256,
both chosen on 400 validation pictures. The lens code is the same, only the weights file differs.

**Test: 150 new photos and 100 new drawings, visit 44**

| Measure | Submitted, photos | New, photos | Submitted, drawings | New, drawings |
|---|---|---|---|---|
| First colour on the patch | .536 | .642 | .438 | .870 |
| Vivid main colour named | .254 | .656 | .284 | .656 |
| First object outlined on the patch | .415 | .723 | .001 | .979 |
| Any object outlined on the patch | .756 | .933 | .067 | 1.000 |
| Same, words moved to another picture | .215 | .185 | .048 | .495 |

One fixed line for every photo patch gets .526 on "any object".

**Limits**
- The new labels define the truth here and the new reader was trained on them, which favours it. On
  outlines or boxes together the photo gain is smaller: .853 to .901.
- The test drawings come from the same generator as the training ones. Real charts will be harder.
- The test ran twice. After the first run we repaired cut words ("bu", "leave") seen on the example
  sheet. No setting was changed from test scores, and the numbers moved by at most .003.
- Shape words sometimes leak onto photos (a barrel read as "shape", "square").
- None of this predicts the judge's score.

**Checks.** The lens gives the same ten words as the fit on 2,932 of 2,940 lines (the rest are
near-ties from half-precision rounding), fetches once, and the filter check passes. Patches measure
at most .29 against the gate of .5. Official runner: practice 6/10 (same as before), smoke 6/6, 100
held-out photos all complete in 76 s with 91.3% of lines holding a true word by the old labels (95.1%
for the first reader, which was trained on those labels). By the new labels a true colour or object is
on .973 of test photo lines (.954 before), and both are on .742 (.608 before).

Files: `research/wide.py`, `graphics.py`, `patch_labels.py`, `v2_final.py`, `v2_check.py`.
Weights: `patch-reader-72434d7d3be2.safetensors`, on Hugging Face since commit `a07df02a`.

**Official score: 0.5271** (`20261222T034120-52834b07`), from 0.4731. A .9257, B .76, C .26, D .67, E .02.
Rank 47 of 80, not flagged. Only the patch weights changed, so the A gain (.686 to .926) is theirs.
Labels, photos, drawings and ranking changed together, so we cannot say how much each one gave.
