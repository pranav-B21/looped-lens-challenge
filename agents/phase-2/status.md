# Phase 2 status

Updated 2026-12-16 UTC. The best recorded entry remains **0.399**, the simple lens at
`b668c03`. Practice reproduced 6/10 by exact match. The official runner returned all
seven visits and ten tokens per visit on six custom inputs. No experimental code is
in `submission/`.

**Current stage — Stage 5, offline integration.** The [round 2 experiments](experiments/round-2.md)
tested colour and object recovery on photographs, a shared text/image correction,
false positives and transfer of the distractor loss. The current candidate adds
too many object labels to unrelated patches. Next test harder negatives.

See [findings](findings.md), [the plan](plan.md), [round 1](logs/log-2026-12-16-codex.md)
and [round 2](logs/log-2026-12-16-round-2.md).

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

From the roadmap checkout, replay all fifteen or a subset. Two workers keep memory use
down when different processes load the vocabulary projection.

```sh
.venv/bin/python research/run_phase2.py --jobs 2
.venv/bin/python research/run_phase2.py universal-audit weak-correction
```

The runner checks the branch in each tree. It has no collection or submission mode.
A branch alone does not contain ignored data. See [local prerequisites](experiments/evaluation.md).
