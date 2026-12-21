# Branches and worktrees

On December 21, 2026 we cut 58 local branches and 44 worktrees to **11 branches and 9 worktrees**.
A branch is a line of commits. A worktree is a folder with one branch checked out. Everything
retired is kept as a tag, `archive/<old branch name>`, so older notes that name a branch such as
`idea/phase2` now mean `archive/idea/phase2`.

Update this file when a branch is opened or closed. For scores see the
[Phase 2 versions](phase-2/versions.md) and [Phase 1 versions](phase-1/versions.md).

## Live: 9 worktrees

Start here. Folders are under `.worktrees/`, named after the part following `p2/`.

| Branch | Purpose | State |
|---|---|---|
| `p2/roadmap` (main checkout) | The notes, the replay script and the simple control entry | Home |
| `p2/patch-reader` | New reader for image patches, trained on many more photos | In progress, uncommitted scripts. Same commit as v3 so far |
| `p2/candidate-v3` | Entry that also reads the stored blocks, at visits 24, 36, 46 | Passed local checks, unsubmitted |
| `p2/candidate-v2` | Entry with photo corrections at visits 24 and 46 | Passed local checks, unsubmitted |
| `p2/candidate-v1` | Entry with one photo correction at visit 46 | **Best public score, 0.4000** |
| `p2/r6-accuracy` | Round 6: block readers against v2 | Done. v3 and patch-reader use its files |
| `p2/r5-validation` | Round 5: checked the visit-24 correction on 30 new photos | Done. Round 6 uses its files |
| `p2/r4-refit` | Round 4: fitted a correction separately at each visit | Done. Round 5 and v2 use its files |
| `p2/r4-control` | Round 4: measured where v1 helps | Done. Rounds 4 and 5 use its files |

These folders read files from one another, so removing one can break another's replay.

Two more branches have no folder: `main`, the fork's default branch, still at Phase 1, and
`idea/simple`, the plain-lens control that scored 0.399.

## Opening an archived one

- Look at a file: `git show archive/p2/calibration:research/calibrate_visual.py`.
- Bring back the branch, folder and saved results:
  `.venv/bin/python research/restore_worktree.py p2/calibration`.
- List them all: `git tag -l 'archive/*'`.

Git does not track results. They were copied to `research/data/archive/<folder>/`, which exists
only on the Mac that archived them. Before removing any other worktree, copy its
`research/data/` and `.leaderboard/` there and tag its branch.

## Archived: 23 finished Phase 2 experiments

Tags are `archive/p2/<name>`. Results are in `phase-2/experiments/`.

| Name | Question | Answer |
|---|---|---|
| `visual-pilot` | What does the plain lens see in image patches? | 41 of 64 colours. The baseline for the rest |
| `calibration` | Does z-scoring token scores help? | No, 9 of 64 |
| `scale-only` | Does scaling alone help? | No, 8 of 64 |
| `visual-ridge` | Can a trained map read colour? | Yes, 62 of 64 from the first stored block |
| `visual-transfer` | Does that map work on new synthetic images? | Yes, 71 of 72 |
| `natural-images` | Does it work on real photos? | No, 8 of 45 |
| `photo-colour` | Does refitting on photos fix it? | No, 14 to 16 of 45 against 14 for guessing the commonest |
| `loops` | Which visits and blocks carry colour? | Visit 44 is best for the plain lens |
| `object-reader` | Can a trained map read objects? | Yes, 86 of 99 against 76 |
| `universal-reader` | Can one correction serve photos and text? | More objects found, but more false ones |
| `universal-audit` | How many false objects, over seven visits? | 13 of 64 backgrounds, against 3 for plain |
| `weak-correction` | Does half strength fix that? | Partly: fewer false objects, fewer right ones |
| `photo-validation` | Do the readers hold up on 24 more photos? | The shared Round 3 test for the next four |
| `hard-negatives` | Does extra weight on hard backgrounds help? | No change |
| `regularized-reader` | Does a fixed offset cut false objects? | Yes, but still above plain (17 against 10) |
| `balanced-objects` | Do eight balanced classes help? | No |
| `crossfit-shrink` | Can the offset be learned from backgrounds? | Yes, no added false objects |
| `confirm-reader` | Does that hold on 18 fresh photos? | Yes, 65 against 56 of 116. Became v1 |
| `text` | Does training at visit 46 help on text? | No, more wrong votes |
| `distractor-loss` | Does penalizing wrong options help? | Only on familiar question families |
| `bridge-transfer` | Does it carry to unseen families? | No reliable evidence |
| `bridge-generalization` | Same, with equal training sizes? | No, plain is still better overall |

`p2/r6-diversity`, the 23rd, asked whether merging case and whitespace variants helps. It gained
four text passes and one photo patch, with one more false object. It was not adopted.

## Archived: 12 older worktrees

Tags are `archive/<branch>`. Saved results use the folder name.

| Folder | Branch | Purpose | State |
|---|---|---|---|
| `notes-1221` | `notes/leaderboard-2026-12-21` | December 21 leaderboard snapshot and status log | Merged into roadmap |
| `phase2-methods` | `notes/phase2-methods` | How other teams read Phase 2 | Copied into `phase-2/methods.md` in edited form |
| `p2-retry` | `idea/phase2` | First Phase 2 entry, the v8 hybrid | Scored 0.379 |
| `simple-submit` | `idea/tuned` | Tuned lens, five versions. The folder also submitted the simple entry | Did not beat plain |
| `v8-resubmit` | `idea/broad-training` | v8, broad training | Phase 1 best, 0.586 |
| `v9-entry` | `idea/swap-coda-v9` | v9, one fused readout | Phase 1, 0.455 |
| `notes-other-teams` | `notes/other-teams` | How other teams built Phase 1 lenses | Phase 1 |
| `neuron-basis` | `idea/neuron-basis` | Plan and findings for the next four | Phase 1 |
| `j-lens` | `idea/j-lens` | Jacobian lens | Piloted. Reads visits 32–35, too weak to use |
| `r-lens` | `idea/r-lens` | J-lens with different backward rules | Set up, never started |
| `jpp-lens` | `idea/jpp-lens` | J-lens with filtering | Set up, never started |
| `neuron-goodfire` | `idea/neuron-goodfire` | Reading individual neurons | Set up, never started |

## Archived: 12 branches that had no folder

| Branch | Purpose | Commits already in roadmap? |
|---|---|---|
| `audit/instruction-fixes` | Fixes to `CLAUDE.md` | Yes |
| `idea/one-position` | v4, first entry within the rules | Yes |
| `idea/answer-lens` | v5, trained lens alone | Yes |
| `idea/hybrid` | v6, trained plus plain | Yes |
| `idea/one-trained` | v7, one trained readout | Yes |
| `idea/mid-visits` | Tested visits 30–42. No help | Yes |
| `idea/qmark-hybrid` | Reading at the question mark. Paused | Yes |
| `idea/swap-coda` | The training behind v9 | Yes |
| `idea/leaderboard-proxy` | Tried to build questions that predict the leaderboard | Yes |
| `version1` | v1 to v3. v2 was flagged for reading two positions | No, 4 commits |
| `idea/tuned-lens` | First tuned-lens attempt, replaced by `idea/tuned` | No, 2 commits |
| `cursor/optimized-inkling-lens-v1-9655` | Cursor's first entry. Reads two positions, against the rules | No, 1 commit |

One more tag, `archive/cursor/optimized-inkling-lens-v1-96b6`, holds a sibling of Cursor's first
entry that existed only on GitHub. The fork now lists three branches: `main`, `idea/simple` and
`p2/roadmap`.
