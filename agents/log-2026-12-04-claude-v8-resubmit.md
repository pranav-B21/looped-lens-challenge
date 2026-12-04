# 2026-12-04: resubmitting v8 as the Phase 1 entry (branch `idea/broad-training`)

- **Why:** Phase 1 counts the **last** submission. That is v9 (0.455), while v8 scored 0.586. The user asked on 12-04 to resubmit v8 before Phase 1 closes (12-04 23:59 AoE).
- **What:** `submission/` exactly as at dc88c6b (`git diff dc88c6b HEAD -- submission/` is empty). It was submitted from a separate worktree, `.claude/worktrees/v8-resubmit`, with `research/submit_entry.sh idea/broad-training`.
- **Known risk, unchanged from 11-29:** `DATASET_BUDGET` is 13 min per dataset, which across 4 datasets exceeds the 45-min limit if NDIF is congested. v8 ran in 441 s on 11-29.

### LENS_RULES.md checklist (answered from the code)
- [x] **One position:** the only read is `lenses.layers(model)[layer].input[0, position]` (`main.py:94`), with the same `position` (the item's read position) for every visit.
- [x] **No per-prompt choice:** `position` is always the official read position; no candidate positions are compared.
- [x] **7 visits** (24, 36, 43, 44, 45, 46, 47), none read only to decide. Each readout is labelled with its own visit number, with no repeats (`main.py:150`).
- [x] **One visit per readout:** the logit lens or the answer lens on that visit's state; no sums or differences across visits or positions.
- [x] **One filter, the same for every prompt:** `lenses.junk_ids` (no letter or digit, or chat markup); no prompt tokens.
- [x] **Trained weights** (`answer_lens_v3.safetensors`, visit 46) were fitted on our own 2,071 questions; no answer tables.

### Result
- **20261204T163636-34ffb5fd: 0.578** (A 0.59, B 0.733, C 0.73, D 0.26), 224 of 390 questions. Same code as 11-29 (0.586): the difference is 3 questions, i.e. judge noise. This is now our Phase 1 entry.
