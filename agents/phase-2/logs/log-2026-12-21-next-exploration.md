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

## First direct reader (same day)

The user approved training it on this Mac. Offline only: no NDIF, nothing published or submitted.

- Settings and visits (12, 24, 36, 43-47) were chosen on left-out training kinds. Held-out kinds and benchmark were read
  once for the decision; a breakdown by kind and visit list followed.
- Held-out kinds 0.415 to 0.406: the stop rule is met, so no entry from this reader. Benchmark 0.209 to 0.424.
- Open, for the user: a second round with more kinds (word lists by category, comparisons, tracking, many more topics) and
  new held-out kinds.

## Second training set (same day)

The user approved writing it and collecting its states. Done: 12,654 prompts, 26,158 read positions, 54 NDIF requests, no failed
attempts, all checked. Not trained on, committed, published or submitted.

## Second direct reader (same day)

The user approved training it. Held-out kinds 0.254 to 0.304, but number patterns lost 0.056 against a limit of 0.03: the
rule is not met, so no entry. Not committed, published or submitted.

## Mixing the plain lens with the reader (same day)

The user approved the test. Offline only. The mix passes the test set for it, but the gain on left-out families is small (0.277 for
the full reader, 0.292 for the mix, 0.281 plain), and it gives up part of the gain on familiar kinds. Not committed, published or submitted.

Open, for the user: a small set of fresh held-out kinds, read once by the fixed mix, before any entry.

## Online research (same day)

The user asked for it because the reader gains little. Written up in `methods.md`. Main points: leaders win by covering many more
kinds, not by reaching unseen ones; those with public methods train an edit through the model's last layers. Suggested next: train such an edit on
the prompts we already have and compare it with the direct reader on the same left-out families, before writing more.

## Edit through the last layers: the rule, written before any result

The user approved training on WorkspaceBench questions and using the model's last layers locally.
`research/coda_local.py` runs layers 18-23 on this Mac from the cached public checkpoint. It matches NDIF on
the same states: 0.94-0.985 of the ten words shared, first word the same 0.93-0.99 (192 positions, all visits).

**Comparison** (`research/exit_fit.py`): same questions, labels, loss and left-out families as the direct reader
of round two. No WorkspaceBench questions in this step.

The edit replaces the direct reader only if both hold, with 95% intervals over prompts:
1. **Unseen families:** its pass rate over the four left-out families beats the direct reader's (interval above
   zero), and is not below the plain lens (lower end above -0.01).
2. **Known kinds, new questions:** not below the direct reader (lower end above -0.02).

It must also pass the swap test: a line holds its own prompt's label clearly more often than another's.
Settings are picked on a small trial on one family (facts), so that family is slightly favoured; it is also
reported apart.

**Settings trial** (facts left out, 12,000 training positions, three passes; share of lines naming the gold):

| Visit | Lens | Unseen kinds | Known kinds, new questions |
|---|---|---|---|
| 24 | plain / direct / edit | 0.077 / 0.119 / 0.233 | 0.040 / 0.167 / 0.254 |
| 44 | plain / direct / edit | 0.421 / 0.453 / 0.382 | 0.180 / 0.346 / 0.386 |

Edit rows are for lr 0.003, pull 1. Pull 0.1 and 0.01 and lr 0.01 were not better on unseen kinds at 24; at 44 all four were
0.355-0.383. Used for the full run: lr 0.003, pull 1, 12,000 positions for both readers.

A first check of the local layers wrongly showed 0.6 of the words shared for unedited late states: it ranked
the public file's padding rows, which NDIF's head does not have. Fixed.

WorkspaceBench split fixed in `research/wsb_split.py`: 813 of the panel's prompts may be trained on, 272 are held out.

**From the patch-reader session (checked against its branch).** The wider patch reader scored 0.5271, rank 47 of 80:
A .9257, B .76, C .26, D .67, E .02 (`20261222T034120-52834b07`). Its text positions use the plain lens, so B .76, C .26 and
D .67 are what a text reader has to beat. This branch started before it. **Before preparing any entry here:** commit, merge
`p2/patch-reader` (464d32f; the reader is e56c28a), and check that `submission/lenses.py` names checkpoint `72434d7d3be2`.
With the old patch reader A was .686, about .05 of the total score.

**Result of the full replacement: rule not met** (`exit_eval.py`; 9,323 unseen-kind positions, 10,149 known-kind).

| Reader | Unseen kinds | Known kinds, new questions |
|---|---|---|
| Plain | 0.273 | 0.274 |
| Direct | 0.277 | 0.492 |
| Edit through the last layers | 0.264 | 0.547 |
| Edit to 42, direct after | 0.289 | 0.525 |
| Mix picked on three families, read on the fourth | 0.288 | 0.544 |

Edit minus direct: unseen -0.013 (95% -0.019 to -0.006), known +0.055 (+0.045 to +0.065). Swap test passed: over the families a line
holds its own label 0.09-0.40 of the time, another prompt's 0.003-0.036.
The mixes (`exit_mix.py`) meet both conditions. "Edit to 42, direct after" minus direct: unseen +0.011 (+0.007 to +0.016), known +0.032
(+0.025 to +0.039). The early/late idea came from the settings trial, which used the facts family, before the full run.

**Next fit, design and rule written before it is trained.** Visits: direct at 12, 44, 45, 47; edit at 24, 36, 42, 43, 46 (the commonest
picks weighing unseen and known kinds equally). Trained on every training kind (about 24,000 positions, even over kinds), once with and once
without the 813 WorkspaceBench training prompts. Read on the 272 held-out prompts.
1. The mix with WorkspaceBench beats reader 2 on the held-out 272 (95% interval over prompts above zero).
2. On round two's six held-out kinds it is not below the plain lens (lower end above -0.01). These kinds have been read before.
3. If training on WorkspaceBench does not beat the same mix without it on the held-out 272, leave the benchmark out.

**Result of the mix: all three conditions met** (`exit_final.py`; weights `research/data/reader2/mix_wsb.safetensors`, `mix_own.safetensors`, not published).

| Read on | Plain | Reader 2 | Mix, own questions | Mix with WorkspaceBench | prismane16 v10 |
|---|---|---|---|---|---|
| WorkspaceBench, held-out quarter (752 positions, 272 prompts) | 0.214 | 0.459 | 0.504 | 0.601 | 0.528 |
| Round two's six held-out kinds (4,460) | 0.254 | 0.304 | 0.346 | 0.343 | - |

1. Mix with the benchmark minus reader 2, held-out quarter: +0.142 (95% +0.101 to +0.184).
2. Minus plain, six held-out kinds: +0.088 (+0.077 to +0.100). By kind, calendar level (0.28), the others up; number pattern 0.36 to 0.40.
3. Training on the benchmark: +0.097 (+0.057 to +0.136) on the held-out quarter, -0.003 (-0.012 to +0.005) on the six kinds.

Cautions. The held-out quarter has the same kinds and templates as the training part, so it shows new questions of known kinds.
Checked afterwards: where the answer was never an answer in the benchmark's training part for that kind (347 positions), its gain over the
mix without it is +0.058 (+0.009 to +0.108); where it was, +0.131. So part of the gain is familiar answer words, not all.
Chains and dated facts got worse there on small counts. prismane16's own training data may overlap the benchmark; not checked.

## The text reader as an entry

The user approved committing, merging `p2/patch-reader`, publishing the weights and running the checks. Not submitted.

- **Entry:** `lenses.reader` at 24, 36 and 42-47. Weights `text-reader-dd3d860de57b.safetensors` on Hugging Face, with WorkspaceBench training disclosed.
- **Image map for visit 42** fitted as in round 8 (`research/patch_extra.py`); refitting visit 44 gave its published numbers.
- **Two faults the runner found, both fixed.** NDIF gives each function its own globals, so weights loaded in one function were
  missing in another. At visit 42 `h` and `block_states` can be on different GPUs. How NDIF spreads the model changes between runs.
- **Visit 12 dropped.** On kinds in no fit it held its own prompt's label 0.033 of the time and another prompt's 0.025: a memorised list. Without it:
  0.618 from 0.612 on the benchmark quarter, 0.345 from 0.340 on 400 held-out positions. This was seen on the held-out sets, so those two numbers are slightly favoured.
- **Checks on the final version:** practice 9/10 (exact matching), smoke 6/6, filter ok, 100 held-out photos with a true word on 0.914 of lines
  (0.913 for the entry before). Nine visits took 128 s for 200 questions, the entry before 112 s. The organizers' pytest suite was not run: pytest is not installed, and their code is unchanged.
- **Parity:** the lens gives the fitting code's ten words 0.984-0.998 of the time on this Mac (160 positions).

## Leaderboard result, December 22

The user approved submitting the entry as it stood, so that the text reader's effect could be seen apart from the coming image reader.
Submission `20261222T190559-1a10e699` (`e6148be`): **0.6015**, rank 24, from 0.5271 and rank 47. A .9275, B .86, C .36, D .82, E .04. It ran in 486 s.
B, C and D rose by .10, .10 and .15. The next slot opens at about 01:06 UTC on December 23.

**Next.** Merge the improved image reader when its branch is done, with a map for visit 42, and rerun the checks. A has at most about .04 to give, which is
.01 overall. C has .50 to the leader, .10 overall, so the text side is where the score is.
