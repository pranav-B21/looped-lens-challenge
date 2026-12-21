# Intent: what we are actually trying to do

Written 2026-12-15 from every message the user typed on this project (99 messages, Nov 23 to
Dec 15, newest weighted most), the notes in `agents/`, the code and the public leaderboard.
Updated 2026-12-18 with the latest results. Read this first. When a plan, note or rule disagrees
with it, this file wins until the user changes it.

## 1. The north star

> I want to climb the Phase 2 leaderboard with a lens that really reads Inkling: one I
> understand, can explain, and that never gets flagged. First get a real score on the board,
> then make gains that hold up on the hidden questions, not just on our own test questions.

What matters, in order:

1. **Clean before score.** We were flagged once in Phase 1, for reading two positions in one
   prompt. Since then, "are we following the rules" has come before every step.
   `LENS_RULES.md` is the rulebook.
2. **Climb, steadily.** The target moved from "crack the top 10" (Nov 24) to "push for top 50"
   (Dec 2) to "the goal is to just keep working at it" (Dec 3). The exact rank never mattered;
   going up does.
3. **Understand it.** About a third of the user's messages ask "explain", "how does", "why did
   we". The user asked for plain-language notes, not code. A score the user can't explain isn't
   the goal.
4. **Real interpretability, not tricks.** The user pasted the Discord debate about restart
   readers "not really being a lens" and wanted the Anthropic and Goodfire lens methods to push
   the research. The lens should genuinely read the model's state.
5. **The user controls the expensive things:** each submission, and long NDIF runs ("I will
   tell you when to run this training").

Who sees the result: the organizers, who audit winners; the Discord crowd and the public, since
every submission is published under MIT with the user's name on it; and the user. Each should come
away thinking it is legitimate, well thought out, and that the user knows what they are doing.

**What is noise:** specific visit numbers, copying the top teams' visit lists, the top-10 and
top-50 targets, and the branch-per-idea and log-everything routine. Those were ways of getting
there, not the goal.

**Where the user's words and intent differ:**

- "Something that doesn't require training" (Dec 2): the intent is a better lens. Phase 1 and the
  Discord thread both say good lenses need training on made-up questions, so training is not
  ruled out; long NDIF runs are asked about first.
- "I'll tell you when to run" against "just keep working at it": do cheap local work without
  asking; ask before heavy NDIF runs and before every submission.
- "Log everything, a branch per idea": the intent is to pick up where we left off. It grew to 22
  branches and 9 worktrees and blocked a branch switch on Dec 13. Keep fewer, current notes.

## 2. Where we stand (2026-12-18)

| Entry | A | B | C | D | E | Overall |
|---|---|---|---|---|---|---|
| v8 hybrid, visits 44, 45, 46 (`idea/phase2` @ `bd7a5e6`) | 0.37 | 0.70 | 0.23 | 0.58 | 0.02 | 0.379 |
| Simple control, visits 24, 36, 43–47 (`idea/simple` @ `b668c03`) | 0.30 | 0.76 | 0.25 | 0.66 | 0.02 | 0.3986 |
| **Photo v1**, same visits, edit at 46 (`p2/candidate-v1` @ `cd25963`) | 0.30 | 0.76 | 0.26 | 0.66 | 0.02 | **0.4000** |
| Organizers' reference: plain logit lens, 10 visits, no filter | 0.21 | 0.78 | 0.25 | 0.67 | 0.02 | 0.387 |
| Leader (Ruikai Peng), 10 visits | 0.95 | 0.90 | 0.64 | 0.93 | 0.02 | 0.688 |

- **Our best is 0.4000, rank 62 of 70 teams** ([snapshot](phase-2/leaderboard.md), 2026-12-18 20:12 UTC).
  Photo v1 gained 0.0014 over the control and did not improve A. The simple entry
  is the plain logit lens with a fixed junk filter: no trained weights, no download.
- **The Dec 13 failure** (`20261213T012359-26ab0eed`, Dataset A exited with code 1) did not
  recur once the hybrid's download retried. The download was the likely cause; the hidden log
  means that can't be proven.
- **The hybrid's adapter helped A** (0.37 against 0.30) **and hurt B and D** (0.70 against 0.76,
  0.58 against 0.66). The two entries also differ in visits, so the adapter's effect can't be
  isolated from these two scores.
- **The simple entry landed at the bottom of the guess** (0.40–0.47). It beats the reference by
  0.012, mostly on A.

## 3. The big things to question, ranked

1. **We had no Phase 2 score after 6 days.** *Resolved 12-15:* the hybrid scored 0.379, then the
   simple entry 0.399.
2. **The trained adapter at visit 46 is dead weight on new kinds of question.** On 174 questions
   from topics it never trained on, the plain lens at visits 44, 45, 46 scores 0.595 on cached
   Phase 1 readouts and 0.572 on a fresh run, against 0.571 for the hybrid. Its big gain
   (0.46 to 0.70) appears only on its own training topics. It was the entry's only download,
   and on an image it read "Ghana, Egypt, Tokyo" for a blue picture. *Since:* on the board it
   helped A and hurt B and D, so it is not simply dead weight there, but it is not a net win.
3. **Our own test questions don't predict the leaderboard.** v5 scored 0.935 locally and 0.524
   on the board; v9 scored 0.754 and 0.455. None of our question sets ever tracked Dataset A, and
   the Phase 2 datasets are new (the reference scores D 0.67 now against 0.25 for the same kind
   of lens in Phase 1). The only trustworthy measurement is a submission, 4 a day, so each one
   should test one change.
4. **Picking visits and optimizing for Dataset E are both noise.** Every reasonable visit set for
   the plain lens scores 0.495–0.511 locally. Dataset E (judged line by line, no options) is at
   most 0.06 for any team's best entry. The Phase 2 port cut from 6 visits to 3 to help E, a
   dataset nobody scores on.
5. **The project was mostly Phase 1 leftovers:** 18 notes files (2,745 lines), 31 research
   scripts (about 4,800 lines), 22 branches and 9 worktrees, with many notes describing Phase 1
   rules. *Since:* notes were split into `agents/phase-1/` (archive) and `agents/phase-2/`.

## 4. Gaps

**Missing**

1. Test questions shaped like Phase 2's: read in the middle of a prompt, inside an image, or in
   pairs. All of our older sets read at the last token. *Since:* photo-patch sets were built for
   the visual experiments.
2. The Phase 2 close date, and whether the best or the last submission counts. Neither the
   challenge page nor the README says. Phase 1 counted the last.
3. An answer from the organizers on the failed Dec 13 run. The README says a run that fails
   because the leaderboard broke doesn't count, and organizers can give the attempt back.

**We thought we had it, but don't**

1. A trained lens that helps. It helps only on its own training topics, and on the board it
   traded A for B and D.
2. A local stand-in for the leaderboard. For Dataset A the best match was r = 0.5 across nine
   versions, which is no evidence.

**Should be good, was bad**

1. The hybrid downloaded its weights in every request with no retry, and didn't block the
   padding token ids past the tokenizer's vocabulary. *Fixed in `bd7a5e6`.*
2. `CLAUDE.md` pointed to the Phase 1 submit script and to a run-on plan that waits on the
   organizers. Phase 2 makes run-on lenses impossible: the lens gets one state at one position.

**Never discussed until now**

1. **Dataset A is the biggest gap on the board:** 0.21 for the reference, 0.95 for the leaders.
   We don't know what is in it. Our best A is 0.37, from the trained adapter.
2. **The $500 best-scientific-contribution prize.** We have measured results: what visits 43–46
   carry, that visits 30–42 are blind to every direct readout we tried, the J-lens pilot, and
   why a tuned lens fails here.
3. **Prizes:** $3,000, $2,000 and $1,000 for the top three, $500 for the top of the public
   board, $500 for the best scientific contribution. One prize per participant per phase.

## 5. Options, safest to wildest, with what happened

| # | Option | Outcome |
|---|---|---|
| 1 | **Simple entry:** plain logit lens, fixed junk filter, no weights | Scored **0.399** on December 15. Use it as the control. |
| 2 | **Fix the hybrid** (retry the download) and submit | Submitted 12-15: 0.379. Ran cleanly. |
| 3 | **Use the model's own parts, untrained** | The model's own block mix (`final_input`) scored worse: 0.481 against 0.504 at 44–46. Dropped. Running the last six layers on the single token is untested. |
| 4 | **Tuned lens:** one correction per visit, trained to match the model's final prediction on ordinary text | **Measured dead end (12-15).** Held-out 0.396–0.558 against 0.587 for the plain lens. It learns the next token, which at the read position isn't the intermediate. See `phase-2/findings.md`. |
| 5 | **Treat rank as secondary** and aim for the science prize with a write-up of what can and can't be read in a looped model | Open. The user hasn't chosen. |

What the five tell us: the plain lens at visits 43–46 is hard to beat with anything that maps the
state toward the model's output. Gains have to come from a different kind of signal, such as
what images put in the state (the current visual work), or from training data that looks like
the hidden questions without overfitting our own.

## 6. Simplification plan

| Thing | Before (12-15) | Target | State |
|---|---|---|---|
| Lens code, excluding the filter table | about 105 lines, 6 functions, 1 download | about 25 lines, 3 functions, no download | Done in `b668c03` |
| Notes in `agents/` | 18 files, 2,745 lines, Phase 1 and 2 mixed | a short Phase 2 set: status, plan, findings, versions, the user's guide, leaderboard | Split into `phase-1/` and `phase-2/` |
| Research scripts | 31 | about 6 for Phase 2, the rest in git history under a tag | Not done |
| Branches and worktrees | 22 and 9 | one per live idea, removed when the idea is closed | Done 12-21: 58 and 44 cut to 11 and 9. See [branches](branches.md) |
| Rules | `CLAUDE.md`, `AGENTS.md`, `LENS_RULES.md` and 8 memory files that overlap | `LENS_RULES.md` as the one source, a short `CLAUDE.md` | Partly done |

Deleting branches, worktrees, notes or scripts waits for the user's go-ahead. The user gave it
for the branches and worktrees archived on 12-21.

## 7. Checks behind these claims

| Claim | Status | How |
|---|---|---|
| The Dec 13 failure came from the runner, not the scorer | Proven | The scorer voids single bad questions; only the runner exits with code 1. |
| The weights download caused it | Likely | The rerun with retries ran cleanly. The log is hidden. |
| The simple entry's filter matches the old one | Proven | 5,751 ids, identical sets. Padding ids can't come out. |
| The simple entry runs on every input type | Proven | Practice 6/10. Plain, chat, inside an image and after an image all return 7 readouts of 10 tokens. |
| Plain lens on our 781 cached questions | Proven | Official runner: dev 0.463, held-out topics 0.577, new prompt forms 0.493. |
| The adapter adds nothing on unseen topics | Proven locally | 0.571 hybrid against 0.572–0.595 plain, 174 questions. On the board it helped A and hurt B and D. |
| The tuned lens fails, and not from underfitting | Proven locally | Fit 4–5x better than plain on generic text; local readouts match NDIF's top token on 99.4–99.8%. |
| Local gains transfer to the hidden datasets | Unknown | Only a submission can show it. |

## 8. Open questions for the user

1. *Done 12-21, one `archive/` tag per branch.* Delete the old Phase 1 branches and worktrees, after committing any uncommitted edits and
   tagging everything as `phase1-archive`?
2. Move the Phase 1 research scripts out of the working tree, kept in git history?
3. Ask the organizers on Discord about the failed Dec 13 run (`20261213T012359-26ab0eed`), the
   Phase 2 close date, and whether the best or the last submission counts? The unsent rules
   question in `phase-2/plan.md` could go in the same message.
4. Go for the science prize?

## 9. How to work now

**Work in parallel.** Give each idea its own Git branch and worktree. Use the same baseline and
frozen inputs for comparable results, with separate outputs per worktree.

**Current direction.** Keep the simple 0.399 entry as the control.
[Round 6](phase-2/experiments/round-6.md) on December 21 put the block reader
v3 ahead of v2 locally. Confirm on new photos, particularly scenes without people.
V3 is local and unsubmitted.

**Previous step.** [Round 5](phase-2/experiments/round-5.md)
confirmed the visit-24 correction on new photos without changing the 608 text
outcomes. Most gains were on people. Candidate v2 awaits checkpoint publication
approval and official validation. Continue
with intermediate reasoning after the visual check. Study loop and block
structure in both. See the
[active plan](phase-2/plan.md), [status](phase-2/status.md) and the
[earlier assessment](phase-2/logs/2026-12-15-intent.md).
