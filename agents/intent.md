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

**Work in parallel.** Give each idea its own Git branch and worktree. Use the same baseline and frozen inputs for comparable results, with separate outputs per worktree.

## Current direction

Preserve the simple 0.399 entry as the control. Investigate visual information first, then intermediate reasoning. Check loop and block structure in both. See the [active plan](phase-2/plan.md), [status](phase-2/status.md) and [previous assessment](phase-2/logs/2026-12-15-intent.md).
