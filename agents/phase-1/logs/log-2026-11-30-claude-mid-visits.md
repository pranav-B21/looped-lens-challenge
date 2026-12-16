# 2026-11-30: middle visits (branch `idea/mid-visits`)

- **Why:** the 11-30 leaderboard snapshot (`agents/phase-1/leaderboard.md`): entries that read 34–40 score 7–10 points above those that do not; 43–46 go with −9 to −10. v8 reads 24, 36, 43–47.
- **No new collection was needed:** `research/collect_states.py` had already saved visits 30–47 at the read position and the `?`.
- **`research/mid_lens.py`** trains one read-position lens per visit 30–47 (rank 64, 40 epochs, first + broad training sets; weights in `research/data/answer_lens-mid.safetensors`, not published) and scores single visits, fixed designs and a greedy search on held-out families, dev chat and dev plain.
- **Result: a dead end for our lens type.** Details in `agents/phase-1/findings.md`. Held-out families: v8 0.561; the leaders' visits 0.14–0.24; the best mixed design ties v8. The leaders' advantage at 34–41 comes from run-on lenses (`agents/phase-1/methods.md`, cherry-picked as 49465da), which we do not build until the organizers rule on them.
- **Open, in order:**
  1. read chat questions at the last `?` for every visit (states collected; uncontested);
  2. a loss against the four wrong options;
  3. training only on prompts the model answers correctly (needs one collection);
  4. WorkspaceBench's Inkling data as extra training questions;
  5. run-on lenses only after a Discord answer, with our own swap audit.

## 2026-11-30, later: what a run-on lens would take (research only, nothing built)

- **Read:** the challenge page's rules and updates; all 19 comments of interpretune#1168; the
  model cards of speediedan V28 (`…1130T1843`), `…0952` and `…0953`, mingly
  (`mlyang721/inkling2-gated-translator-lens`) and Residual Scream; waka.mx's write-up and
  `audit_lens.py`; the model's decoder-layer code.
- **Wrote `agents/phase-1/run-on-lens.md`.** Main points:
  - Phase 1 closes 2026-12-04 23:59 AoE, and the *last* submission counts.
  - NDIF cannot run a backward pass for us, so training needs a rented 80 GB GPU.
  - mingly's own swap tests show restart maps at 34–40 name the host (79–100%). Swap-trained coda
    maps at 44–46 name the donor (92–100%).
  - Our `DATASET_BUDGET` (13 min × 4 datasets) exceeds the 45-minute limit.
- **Open:** ask the Discord (run-on with a failed swap test; WorkspaceBench items as training
  data), then decide between options A, B and C in that file.

## 2026-12-01: the `?` position and the wrong-option loss (branch `idea/qmark-hybrid`)

- **`research/qmark_lens.py`** (356f059): 20 lenses = {read position, last `?`} × {usual loss, + loss against the other options} × visits 43–47, each scored alone and inside v8's design. The first run stalled when a `krillion-bot` MLX job filled the Mac's memory; the user had it rerun once that job finished.
- **Results** in `agents/phase-1/findings.md`. Held-out families / dev chat / dev plain:
  - v8 (trained 46, read position): 0.590 / 0.777 / 0.575;
  - logit lens only at the `?`: **0.668** / 0.545 / 0.451;
  - logit lens at the `?` + trained 47: 0.639 / 0.714 / 0.642.
- **The wrong-option loss** does not help inside the hybrid; dropped.
- **Open:** pick v9 between "logit only at the `?`" and "`?` + trained 47" (the user decides), publish weights if trained, change `submission/main.py` to read at the last `?`, test, run the checklist, ask before submitting.
