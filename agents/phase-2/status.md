# Phase 2 status

Updated 2026-12-16 UTC. The best recorded entry remains **0.399**, the simple lens at
`b668c03`. Practice reproduced 6/10 by exact match. The official runner returned all
seven visits and ten tokens per visit on six custom inputs. No experimental code is
in `submission/`.

**Next decision.** A small probe found local colour information in the first saved
block. Test the frozen probe on real photographs before investing in larger training.
Keep the text baseline. Both simple calibration variants and the first supervised
text pilot lost votes. Dataset A's identity is still a hypothesis.

See [findings](findings.md), [the plan](plan.md) and [the run log](logs/log-2026-12-16-codex.md).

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

From the roadmap checkout, replay all seven or a subset. Two workers keep memory use
down when different processes load the vocabulary projection.

```sh
.venv/bin/python research/run_phase2.py --jobs 2
.venv/bin/python research/run_phase2.py visual-ridge loops
```

The runner checks the branch in each tree. It has no collection or submission mode.
A branch alone does not contain ignored data. See [local prerequisites](experiments/evaluation.md).
