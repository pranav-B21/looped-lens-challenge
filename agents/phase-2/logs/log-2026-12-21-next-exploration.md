# December 21, 2026 | What to explore next (Claude)

Reviewed the Cursor (Grok) conversation against all branches, the 22:15 UTC board and public cards.
No NDIF jobs, submissions or lens changes.

## Corrections to the Cursor plan

- It was written from `idea/simple` and does not mention Rounds 2 to 7 on `p2/roadmap` and `p2/patch-reader`.
- Its step 1 is already running in `.worktrees/patch-reader` (`research/wide.py`: large photos and drawn
  charts, documents and patterns).
- A is the dataset scored line by line. E is the paired one: an even percent in all 984 entries, while
  A x 100 x visits is a whole number in all 984 and A alone is not a whole percent in 599.
- waka.mx's masking result (0.874 to 0.175) used a Phase 1 map trained to re-read the prompt. It does not
  measure an edit trained on the single state, so it should not be the reason to stop that test.

## Board evidence on C

- prismane16 decodes states directly, with broad training (sums, chains, two-step facts, languages,
  keep-in-mind). Over ten entries A reached 0.90, B 0.87, D 0.84. C stayed at 0.23 to 0.28.
- Its v10 changed only keep-in-mind questions (0.15 to 0.53 on its benchmark items). C went 0.27 to 0.26.
- Dropout (SabaPivot) uploaded `exit_v4` on 12-13 at 14:56 UTC: rank-128 edits at 24, 27, 29, 36, 42-47. Its
  15:21 entry took C from 0.33 to 0.50, with D 0.93 to 0.80. Visit 27 was added too, so the cause is not isolated.
- waka.mx read visit 43 alone on 12-20: D 0.97, C 0.13.
- Hypothesis, not a result: C rewards running the model's own late layers on an edited state.
- Against it: our v9 also ran the coda after a trained edit and scored 0.455 in Phase 1.

## Proposed exploration

Score readers by question kind on WorkspaceBench's Inkling edition (github.com/camila-blank/workspace-bench,
MIT, `adapted/inkling-2-mini`): 2,583 items in 29 kinds, 1,441 with answer options. We have never run it.
Measure only: fit nothing on it, since the hidden sets may overlap it. Readers: our plain lens, prismane16
v10 and Dropout `exit_v4`, whose C scores are 0.25, 0.26 and 0.50. Kinds where only the third wins are the
best local stand-in for C. Their weights are for measurement, not for our entry.

## Result of the exploration (same day)

Ran on NDIF for measurement only: 28 requests for the panel and a few trials. No training, submission or lens change.
Branch `p2/kind-map` in `.worktrees/kind-map`. Numbers are in that branch's `agents/phase-2/findings.md`.

- The stop rule was met: no question kind separates Dropout's lens from the other two.
- What it did show: a broadly trained direct reader beats our plain lens on most kinds.
- Open, for the user: train our own direct reader on questions we write, with whole kinds held out. Do not train on
  WorkspaceBench, although interpretune says it does.

## Training questions for our own direct reader (same day)

The user approved writing the questions and collecting their states. Done: 31,680 prompts, 73,365 read positions,
129 NDIF requests, all checked. The user asked for the work to be committed; it is on `p2/kind-map`, not pushed.
Nothing trained or submitted.

Next: fit a reader per visit from h and the stored blocks, offline. Judge it on dev, on the held-out kinds and on the
WorkspaceBench panel (measure only) against the plain lens. Stop if the held-out kinds do not improve.
