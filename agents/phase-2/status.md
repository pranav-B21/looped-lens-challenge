# Phase 2 status

Updated 2026-12-16 UTC. The best recorded entry remains **0.399**, the simple lens at
`b668c03`. Practice reproduced 6/10 by exact match. The official runner returned all
seven visits and ten tokens per visit on six custom inputs. No experimental code is
in `submission/`.

**Stage 5 — candidate passed the official runner checks.** The [third round](experiments/round-3.md)
candidate at `.worktrees/candidate-v1` loaded the published checkpoint on NDIF.
It matched all ten baseline practice outcomes, completed six custom inputs and
reproduced the expected visit-46 object votes on 18 selected photo patches.
The roadmap checkout retains the original baseline. No leaderboard attempt was made.

See [findings](findings.md), [the plan](plan.md) and the [latest run log](logs/log-2026-12-16-round-3.md).

## Working copies

The main checkout is `p2/roadmap`. Each row has a separate local branch and worktree at
`.worktrees/<idea>`. Code checkpoints below precede any documentation merges.
Inputs are shared by symlink. Each tree writes its own logs and metrics under `research/data/`.

| Idea | Branch | Code | Offline script in research/ | Report |
|---|---|---|---|---|
| visual-pilot | p2/visual-pilot | aa0f10e | visual_eval.py | visual-baseline.json |
| calibration | p2/calibration | d79ff20 | calibrate_visual.py | calibration.json |
| scale-only | p2/scale-only | 003a4a4 | scale_visual.py | scale-only.json |
| visual-ridge | p2/visual-ridge | ebe3f77 | visual_ridge.py | ridge.json |
| visual-transfer | p2/visual-transfer | fe43e36 | visual_transfer.py | transfer.json |
| loops | p2/loops | d106ee7 | visual_loops.py | loops.json |
| text | p2/text | f2a7501 | intermediate_pilot.py | intermediate-pilot.json |
| natural-images | p2/natural-images | dbbe89d | natural_images.py | natural.json |
| photo-colour | p2/photo-colour | a0ff97d | photo_colour.py | photo-colour.json |
| object-reader | p2/object-reader | 0402544 | object_reader.py | objects.json |
| distractor-loss | p2/distractor-loss | 2d6572e | distractor_loss.py | distractor.json |
| bridge-transfer | p2/bridge-transfer | 42b35ad | bridge_transfer.py | bridge-transfer.json |
| universal-reader | p2/universal-reader | 45c88ee | universal_reader.py | universal.json |
| universal-audit | p2/universal-audit | 4b6b187 | universal_audit.py | audit.json |
| weak-correction | p2/weak-correction | f7cadd4 | weaker.py | universal.json and audit.json |
| photo-validation | p2/photo-validation | 0853c92 | round3_eval.py | validation.json |
| hard-negatives | p2/hard-negatives | 053d2bd | hard_negatives.py | hard-negatives.json |
| regularized-reader | p2/regularized-reader | da10a3a | regularized_reader.py | regularized.json |
| balanced-objects | p2/balanced-objects | 7feffe5 | balanced_objects.py | balanced.json |
| bridge-generalization | p2/bridge-generalization | 617a098 | bridge_folds.py | bridge-folds.json |
| crossfit-shrink | p2/crossfit-shrink | b072c0d | crossfit_reader.py | crossfit.json |
| confirm-reader | p2/confirm-reader | cf88cf3 | confirm_reader.py | confirmation.json |
| candidate-v1 | p2/candidate-v1 | cd25963 | candidate_check.py | candidate-check.json |

From the roadmap checkout, replay all 23 or a subset. Two workers keep memory use
down when different processes load the vocabulary projection.

```sh
.venv/bin/python research/run_phase2.py --jobs 2
.venv/bin/python research/run_phase2.py crossfit-shrink confirm-reader candidate-v1
```

The runner checks the branch in each tree. It has no collection or submission mode.
A branch alone does not contain ignored data. See [local prerequisites](experiments/evaluation.md).
