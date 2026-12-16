# 2026-12-01: swap-trained coda lens, trained on NDIF (branch `idea/swap-coda`)

Plan: `~/.claude/plans/pasted-content-id-efce-here-n-wise-cosmos-of-404b6ebd-c7ac-494c-8f5a-5767e1da9642.md` (approved by the user).

- **Why:** NDIF now runs backward passes for every account (120 min of runtime per hour). That removes the blocker in `run-on-lens.md` §4.1. The user chose the swap-trained coda lens (it reads the state; mingly's swap test: donor 0.92–1.00), with no v9 safety submission first. Top 50 needs about 0.72 (11-30).
- **The lens:**
  - at a coda visit v (42–47, layer v−24), edit the state entering the visit at the question's last `?`: `x + (x·A)·B + b`, rank 32, B starts at 0;
  - run layers v−24..23 and the final head, and read the logits there;
  - half the training rows take the previous prompt's state and target (swap training).
- **NDIF facts learned:**
  - a backward pass through the coda works remotely;
  - **every job is cut off at 600 s** (`RemoteError: Your job exceeded the execution timeout of 600.0s`);
  - a step at batch 16 takes 9–14 s, slower at earlier visits and when two jobs run at once;
  - sessions are now 30 steps (about 4–7 min).
- **Pilot** (`research/ndif_coda_train.py --pilot`, 1407008): loss 19 → 4 in 20 steps at visit 44, batch 8, 4.2 s/step.
- **Training running:** chain A 44 → 42, chain B 46 → 43 → 45; 800 steps each, 600 for 45. Weights in `research/data/coda_swap-v{v}.safetensors`, logs in `research/data/coda_train-{A,B}.log` and `coda_swap_train.jsonl`.
- **Eval check** (`research/ndif_coda_eval.py`, `research/coda_report.py`, d30581c): 20 held-out questions at visit 46 after 80 steps. The pipeline works, and the **swap audit gives donor 0.80, host 0.00.**
- **Open:**
  - full evaluation of 44 and 46 when they finish (about 23:00 CST);
  - the gate: held-out ≥ 0.69, dev not below v8, donor ≥ 0.8;
  - then the entry. `DATASET_BUDGET` must drop from 13 to 10 min.
  - Phase 1 closes 12-04 23:59 AoE.

## 22:30 CST: visits 44 and 46 trained and evaluated

- **Training:** both reached 800 steps; loss about 19–22 → about 0.5–1.7. Two sessions timed out at the 600 s limit and were retried. NDIF's queue grew to 47 jobs in the evening.
- **Results** in `findings.md`. The best design is **one readout at visit 46: the coda lens and the logit lens fused (w = 2), at 0.754 / 0.770 / 0.777** (v8 0.590 / 0.777 / 0.575).
- **The gate:**
  - held-out ≥ 0.69: passed;
  - dev not below v8: chat −0.007 (one question, noise), plain +0.20;
  - donor ≥ 0.8: 0.79 on dev, 0.51 on held-out, with the host rate at 0.04–0.06, so the lens does not re-answer the prompt.
- **Next:**
  - build the entry in a separate worktree, because the training chains (42, 43, 45) read `submission/lenses.py` from disk;
  - re-score when 43 and 45 finish overnight.

## 12-02: the overnight run, visits 42 and 43, and the coda lens at the read position

- **The overnight stall:** the Mac deep-slept on battery with the lid closed, which froze training and orphaned NDIF jobs. Visits 42 and 43 sat at step 360 from 23:00 to 10:14.
  - `caffeinate` cannot prevent sleep with the lid closed on battery.
  - A supervisor (`$CLAUDE_JOB_DIR/tmp/supervise.sh`) restarts a visit after 20 min without a step.
- **Visits 42 and 43, at the `?` after 800 steps:**

  | Visit | Coda lens alone (held-out / dev chat / dev plain) | Swap audit, held-out: donor vs host |
  |---|---|---|
  | 42 | 0.517 / 0.958 / 0.958 | 0.07 vs 0.21 |
  | 43 | 0.666 / 0.989 / 0.973 | 0.31 vs 0.07 |

  - **C42 fails the swap audit:** it names the host more often than the donor, i.e. it re-answers the prompt. Exclude it.
  - Best design at the `?` (including 42): F42 C43 F46 L47, 0.785 / 0.939 / 0.908.
- **The visit-46 coda lens at the read position** (`ndif_coda_eval.py --at read`, results in `research/data/coda_eval_read`):

  | Design (read position) | Held-out | Dev chat | Dev plain |
  |---|---|---|---|
  | logit 36, 43–47 | 0.556 | 0.512 | 0.365 |
  | logit 36, 43, 44, 45, 47 + C46 | 0.606 | 0.790 | 0.571 |
  | C46 alone | 0.563 | 0.891 | 0.730 |

  - Swap audit there: host 0.15 held-out, 0.06 dev. Weaker than at the `?`, but the lens still mostly reads the state.
  - **The coda lens transfers to the read position, but adding it to the read-position logit set gives about v8's offline numbers** (v8: 0.590 / 0.777 / 0.575). v8's trained answer lens at 46 already gave that much, so this "option (b)" is not expected to beat v8's 0.586.

## 12-02 15:00: visit 45, and all five lenses compared (at the `?`)

- **C45** (600 steps): held-out 0.681, dev chat 0.899, dev plain 0.811. Swap audit, held-out: donor 0.37, host 0.11 (passes).
- **Swap audit, held-out donor vs host:** v42 0.07 vs 0.20 (**fails**), v43 0.31 vs 0.07, v44 0.31 vs 0.10, v45 0.37 vs 0.11, v46 0.51 vs 0.06.
- **Best designs with v42, which is excluded:** F42 C43 F46 L47, 0.777 / 0.939 / 0.916.
- **Best designs without v42:**

  | Design | Held-out | Dev chat | Dev plain |
  |---|---|---|---|
  | C43 C45 F46 | 0.751 | 0.945 | 0.894 |
  | L45 F46 L47 | 0.758 | 0.731 | 0.707 |
  | F46 alone (v9) | 0.754 | 0.770 | 0.777 |

- **Caveat:** every one of these is read at the `?`, like v9 (offline 0.75 / 0.77 / 0.78, leaderboard 0.455).
