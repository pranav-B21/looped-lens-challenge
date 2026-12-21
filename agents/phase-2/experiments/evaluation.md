# Evaluation and local replay

## What the scores mean

- Count the top-ranked option named by each line with the repository’s exact
  normalization. A tie or no votes fails. Track right, wrong and abstaining lines.
- Track exact top-one and top-ten hits separately. An earlier distractor can defeat
  a hit. Use family means for text and require both formats for complete pairs.
- For the colour diagnostic, all eight colour options are fixed before evaluation.
  Count every patch and also require all patches in an image to pass. Eight-way
  classification is a separate experiment from the full-vocabulary top ten.
- Repeated visits and patches from the same image are dependent. Treat the image
  as the unit of replication. Avoid deriving a leaderboard score from these numbers.
- The open-ended judge, translations and hidden question families are outside
  the scope of exact matching.

## Replaying from this checkout

Run `.venv/bin/python research/run_phase2.py --jobs 2` from the roadmap worktree.
The [worktree table](../status.md) lists each script and its output. Replays write
fresh timestamped logs and replace the per-idea JSON summary. They never submit.

Each local tree links `.venv` to the repository environment. Individual inputs link
to the main checkout under `research/data/`. Keep the output directories separate.

| Cached input | Used by |
|---|---|
| unembed.safetensors | Local checkpoint head for decoding and training |
| phase2/visual-v1/ | 40 synthetic inputs stored as states, metadata and visit-44 checks |
| transfer-v1.pt | Eight fresh synthetic images stored as block states and labels |
| states/, proxy/, train/, broad/ | Earlier self-authored text questions and activations |
| phase2/photos-v1/ | COCO archive, 36 photo states and 12 shared audit caches. See the [round 2 log](../logs/log-2026-12-16-round-2.md). |

These files are ignored. A fresh clone needs the environment, cached Inkling
processor, public checkpoint projection and appropriate local data. Use the
existing text caches where possible. From the visual-pilot worktree, run
`.venv/bin/python research/visual_pilot.py` to verify the processor grid offline.
Adding `--collect` requests missing states on NDIF. From visual-transfer,
`.venv/bin/python research/visual_transfer.py --collect` requests eight images
if its cache is missing. Neither collection is needed for the current replay.

## Round 4 prerequisites

Both experiments read from `.worktrees/r4-control/research/data/`. Link
`phase2`, `unembed.safetensors`, `acts-p2`, `states`, `dev` and `proxy` there from
the main cache. Include all 114 photos, COCO128-seg, validation annotations and
the 80 generic text shards. Keep the v1 checkpoint and source in the candidate-v1
tree as described in the [Round 3 log](../logs/log-2026-12-16-round-3.md).
If `r4-base.pt` is absent or inputs change, first run
`.venv/bin/python research/r4_control.py` in the r4-control tree. The refit
imports the shared evaluator from that tree and writes its own results.
See [replay and tests](../logs/log-2026-12-18-round-4.md).

## Before changing the entry

Compare one change against the frozen control on disjoint images or question
families. Require fewer errors on the intended task without a material regression
on other tasks. Use new confirmation examples after choosing a design. Record
failure modes, compute and any possible rule ambiguity. Follow the [entry checklist](../../../LENS_RULES.md)
and get approval before each submission. Keep activations, labels, inputs, judged
runs and credentials out of Git and out of the competition package.
