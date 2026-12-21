# Phase 2 status

Updated 2026-12-18 UTC. **0.4000, rank 62 of 70 teams** on the
[public board](leaderboard.md). The [first photo reader](experiments/round-3.md)
scored 0.0014 above the simple control, with no gain on Dataset A. The roadmap
checkout still holds that simple control.

**Round 5 validated locally.** Candidate v2 keeps v1 at 46 and adds one
correction at visit 24. On 30 independent photos it improved 103/212 to
117/212 with background errors unchanged. All 608 text outcomes matched v1.
The new checkpoint needs publication approval before official runner tests.
No new submission.

See the [comparison](experiments/round-5.md), [plan](plan.md) and
[run log](logs/log-2026-12-18-round-5.md).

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
| r4-control | p2/r4-control | 140cb40 | r4_audit.py | r4-audit.json |
| r4-refit | p2/r4-refit | 80d5f8f | r4_refit.py | r4-five.json and r4-wide.json |
| r5-validation | p2/r5-validation | ec13920 | r5_eval.py | r5-result.json |
| candidate-v2 | p2/candidate-v2 | 634636f | candidate_check.py | candidate-check.json |

From the roadmap checkout, replay all 27 or a subset. Two workers keep memory use
down when different processes load the vocabulary projection.

```sh
.venv/bin/python research/run_phase2.py --jobs 2
.venv/bin/python research/run_phase2.py r5-validation candidate-v2
```

The runner checks the branch in each tree. It has no collection or submission mode.
A branch alone does not contain ignored data. See [local prerequisites](experiments/evaluation.md).
