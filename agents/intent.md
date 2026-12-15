# Intent: what we are actually trying to do

Written 2026-12-15 from every message the user typed on this project (99 messages, Nov 23 to
Dec 15, newest weighted most), the notes in `agents/`, the code and the public leaderboard.
Read this first. When a plan, note or rule here disagrees with it, this file wins until the user
changes it.

## The north star

> I want to climb the Phase 2 leaderboard with a lens that really reads Inkling: one I
> understand, can explain, and that never gets flagged. First get a real score on the board,
> then make gains that hold up on the hidden questions, not just on our own test questions.

What matters, in order:

1. **Clean before score.** We were flagged once in Phase 1. Since then, "are we following the
   rules" has come before every step. `LENS_RULES.md` is the rulebook.
2. **Climb, steadily.** The target moved from "top 10" (Nov 24) to "top 50" (Dec 2) to "just keep
   working at it" (Dec 3). The exact rank never mattered; going up does.
3. **Understand it.** About a third of the user's messages ask "explain", "how does", "why". A
   score the user can't explain isn't the goal.
4. **The user controls the expensive things:** each submission, and long NDIF runs.

What is noise: specific visit numbers, copying the top teams' visit lists, the top-10 and top-50
targets, and the branch-per-idea and log-everything routine. Those were ways of getting there,
not the goal.

## Where we stand (2026-12-15, updated 23:30 UTC)

| Entry | A | B | C | D | E | Overall |
|---|---|---|---|---|---|---|
| Our v8 hybrid, visits 44, 45, 46 (`idea/phase2` @ `bd7a5e6`) | 0.37 | 0.70 | 0.23 | 0.58 | 0.02 | **0.379** |
| Simple entry: plain logit lens + filter, visits 24, 36, 43–47 (`idea/simple` @ `b668c03`) | 0.30 | 0.76 | 0.25 | 0.66 | 0.02 | **0.399** |
| Organizers' reference: plain logit lens, 10 visits, no filter | 0.21 | 0.78 | 0.25 | 0.67 | 0.02 | 0.387 |
| Leader (Ruikai Peng), 10 visits | 0.95 | 0.90 | 0.64 | 0.93 | 0.02 | 0.688 |

- Submission `20261215T061300-8373a6d9`, rank 62 of 66 teams. The Dec 13 attempt of the same lens
  stopped on Dataset A. The rerun added retries to the weights download and ran cleanly, so the
  download was the likely cause. That is not proven, because the leaderboard hides the log.
- **Our trained lens scores below the organizers' untrained one.** It is better on A
  (0.37 against 0.21) and worse on B and D. It reads 3 visits where the reference reads 10, so
  part of the gap may be the visit count.

**Update, 12-15 evening.** The simple entry (`20261215T225336-f299b523`) scored 0.399: our best,
and above the reference. Against the hybrid, removing the adapter cost A 0.07 and gained B 0.06
and D 0.08. Every untrained variant sits at 0.38–0.40, so the gap to the leader is the lens itself.
The user approved building the tuned lens (option 4) next: generic-text states are being collected
on NDIF, and `research/tuned_eval.py` scores it offline against the plain lens before any
submission.

## The five things to question, ranked

1. **The trained adapter at visit 46 earns nothing on new kinds of question.** On 174 questions
   from topics it never trained on, the plain logit lens at 44, 45 and 46 scores 0.572 to 0.595,
   against 0.571 for the hybrid. Its big gain (0.46 to 0.70) shows up only on its own training
   topics. It also needs a download in every request, and on an image it read
   "Ghana, Egypt, Tokyo" for a blue picture.
2. **Our own test questions don't predict the leaderboard.** v5 scored 0.935 locally and 0.524 on
   the board. v9 scored 0.754 and 0.455. None of our question sets ever tracked Dataset A, and the
   Phase 2 datasets are new. A submission is the only trustworthy measurement, and we get 4 a day.
   Each one should test one change.
3. **Picking visits and optimizing for Dataset E are both noise.** Every reasonable visit set for
   the plain lens scores 0.495 to 0.511 locally. Dataset E is at most 0.06 for any team's best
   entry. The cut from 6 visits to 3 was made for E.
4. **Every lens we trained learned our labelled questions, and overfit them.** The standard tuned
   lens trains each visit to match the model's own final prediction on ordinary text, with no
   answer labels. It was planned on Nov 23 and never built. It is the one trained method designed
   to carry over to new kinds of question.
5. **The project is mostly Phase 1 leftovers:** 18 notes files (2,745 lines), 31 research scripts
   (about 4,800 lines), 22 branches and 9 worktrees. Many notes describe Phase 1 rules. The
   worktrees blocked a branch switch on Dec 13.

## Gaps

**Missing**
1. Test questions shaped like Phase 2's: read in the middle of a prompt, inside an image, or in
   pairs. All of ours read at the last token.
2. The Phase 2 close date, and whether the best or the last submission counts. Neither the
   challenge page nor the README says.
3. An answer from the organizers on the failed Dec 13 run (`20261213T012359-26ab0eed`). The
   README says a run that fails because the leaderboard broke does not count.

**We think we have it, but don't**
1. A trained lens that helps. It helps only on its own training topics.
2. A local stand-in for the leaderboard. For Dataset A the best match was r = 0.5, which is no
   evidence.

**Never discussed**
1. Dataset A is the biggest gap on the board: 0.21 for the reference, 0.95 for the leaders. We
   don't know what is in it.
2. The $500 best-scientific-contribution prize. Our J-lens results, and the finding that visits
   37 to 42 are blind to every direct readout we tried, could go toward it.

## Options, from safest to wildest

1. **The simple entry** (`idea/simple` @ `b668c03`): the plain logit lens with the fixed junk
   filter at visits 24, 36 and 43 to 47. No trained weights, no download. It is the closest thing
   we have to the reference entry, plus a filter. Its score sets the floor every later change is
   measured against.
2. **Keep the hybrid** and add visits. That keeps a part that only helps its own training topics.
3. **Use the model's own parts, untrained.** Tested on 2026-12-15: mixing in the set-aside block
   states (`final_input`) scores worse than `h` alone (0.481 against 0.504 at 44 to 46), so it is
   dropped. Running the last six layers on the single token is untested.
4. **A tuned lens** trained to match the model's own final prediction, one correction per visit,
   weights downloaded with retries. This is the real bet for climbing.
5. **Treat rank as secondary** and aim for the science prize with a write-up of what can and
   can't be read in a looped model.

**Recommended:** 1 at the next slot, then 4, changing one thing per submission against the
floor. 5 can run alongside if the user wants it.

## Simplification plan

| Thing | Before | After |
|---|---|---|
| Lens code, excluding the filter table | about 105 lines, 6 functions, 1 download | about 25 lines, 3 functions, no download (done on `idea/simple`) |
| Notes in `agents/` | 18 files, 2,745 lines | about 5 files: status, findings, versions, the user's guide, leaderboard |
| Research scripts | 31 | about 6 for Phase 2, the rest kept in git history under a tag |
| Branches and worktrees | 22 and 9 | 3 and 0, after committing the uncommitted edits in 3 worktrees |
| Rules | `CLAUDE.md`, `AGENTS.md`, `LENS_RULES.md` and 8 memory files that overlap | `LENS_RULES.md` as the one source, a short `CLAUDE.md`, 5 memory files |

Deleting branches, worktrees and notes waits for the user's go-ahead.

## Checks behind this file

| Claim | Status | How |
|---|---|---|
| The Dec 13 failure came from the runner, not the scorer | Proven | The scorer voids single bad questions. Only the runner exits with code 1. |
| The weights download caused it | Likely, not proven | The rerun with retries ran cleanly. The log is hidden. |
| The simple entry's filter matches the old one | Proven | 5,751 ids, identical sets. Padding ids can no longer come out. |
| The simple entry runs on every input type | Proven | Practice 6/10. Plain, chat, inside an image and after an image all return 7 readouts of 10 tokens. |
| Plain lens on our 781 cached questions | Proven | Official runner: dev 0.463, held-out topics 0.577, new prompt forms 0.493. |
| Any of this transfers to the hidden datasets | Unknown | Only a submission can show it. |

## Open questions for the user

1. ~~Submit `idea/simple` at the next slot?~~ Done 12-15: 0.399.
2. Delete the 19 old branches and 9 worktrees, after committing their uncommitted edits and
   tagging everything as `phase1-archive`?
3. Move the Phase 1 notes and scripts out of the working tree, kept in git history?
4. Ask the organizers on Discord about the failed Dec 13 run?
5. ~~Spend NDIF runtime collecting activations for the tuned lens?~~ Approved 12-15; running.
6. Go for the science prize?
