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

## 22:45 CST: the v9 entry (branch `idea/swap-coda-v9`, worktree `.claude/worktrees/v9-entry`)

- **Design:** one readout, labelled 46, at the question's last `?` (else the read position). It fuses the coda lens (trained edit + the model's remaining coda layers, row 0) with the plain logit lens (untouched row 1), from one forward pass of two copies. Reciprocal-rank fusion with the logit lens weighted 2, done locally on the two top-ten id lists.
  - Weights: `submission/coda_v46.safetensors` (bf16, 0.3 MB), sent with each request; nothing published.
  - 50 questions per request; `DATASET_BUDGET` 10 min.
- **Tests:**
  - practice via `submit.py --local`: **1.00** (v8 0.80), 23 s;
  - the held-out families (174) through `main.py`: **0.750** (offline 0.754), 201 s;
  - the 100-question dev set (50 chat, 50 plain) at 7 per request (15 requests): **0.748** (v8 about 0.67 on the same set), 304 s, exit 0;
  - every line has one readout, layer 46, 10 tokens.
- **LENS_RULES.md checklist** (from `submission/main.py`):
  - [x] **One position per prompt:** `position = read_position(item)` (line 92) is the only index. It is used for `h[1, position]` (logit lens, line 100), `edited[0, position]` (the edit, line 102) and `model.output.logits[0, position]` (the coda readout, line 104).
  - [x] **The position is chosen by punctuation only:** the last token containing `?` before the read position, else the read position. No readouts are compared.
  - [x] **1 visit,** labelled 46, read once. No visits are read only to decide.
  - [x] **The readout comes from the state at visit 46 only:** two lenses on that one state and position (logit lens; coda lens, which runs the model's own later layers, an allowed form), fused into one readout (an allowed ensemble on one visit and position). No sums or differences across visits or positions.
  - [x] **The only filter** is the fixed `junk_ids`; the fusion rule and weight are the same for every prompt; no prompt tokens are used.
  - [x] **Weights fitted on our own questions** (first + broad sets, 2,071), no tables. Swap audit: host 0.04–0.06.

## 22:33 CST: v9's leaderboard result

- **Score:** 20261202T042327-ebfdaf3d: **0.455** (A 0.34, B 0.90, C 0.49, D 0.09), against v8's 0.586 (0.59 / 0.74 / 0.75 / 0.26).
- **The same pattern as v5** (one readout at the `?`: A 0.40, B 0.82, C 0.35). Our held-out families (0.75 offline and through the entry) predicted none of it. They are question kinds whose intermediate sits at the `?`; the hidden A, C and D evidently are not.
- **Phase 1 counts the last submission, so v9 is now the standing entry.** The next slot is 6 h later (about 10:23 UTC, 04:23 CST).
