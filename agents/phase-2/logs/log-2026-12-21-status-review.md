# December 21, 2026 | Status review and leaderboard refresh (Claude)

- Read every Phase 2 note and the recent session transcripts to answer "where are we".
- Committed Codex's finished Round 4 and 5 notes, still uncommitted on `p2/roadmap` since 12-18,
  as `c63acd4`, with the `leaderboard.py` rank fix. Pushed to the fork.
  Left `research/run_phase2.py` uncommitted: Codex is adding `r6-accuracy` and `r6-diversity` to it.
- Refreshed the leaderboard and added the [12-21 snapshot](../leaderboard.md): we are 72nd of
  79 at 0.4000, down from 62nd only because others climbed. No submission since 12-16.
- Round 6 (`.worktrees/r6-accuracy`, uncommitted) and candidate v2 belong to Codex, which is
  working on them. Not written up here. What its results file showed on 12-21: none of the 12
  reader variants cleared the 5-point bar over v2 (best +9 of 212 patches, adding visit 36).
  Adding block states to the five-label probe raised mean average precision from 0.61 to 0.68
  at visit 24 and from 0.56 to 0.68 at 46; that is a diagnostic probe, not an entry.

## Open

1. User approval to publish the v2 visit-24 checkpoint, then official runner checks.
2. Separate approval for any submission; a slot has been open since 12-16.
3. Direction: Dataset A (0.30 against a 0.82 median) remains the largest gap.
4. The unsent questions for the organizers in `plan.md` and `intent.md` section 8.
