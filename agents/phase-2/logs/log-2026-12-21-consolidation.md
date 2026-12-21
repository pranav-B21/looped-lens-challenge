# December 21, 2026 | Branches and worktrees consolidated (Claude)

The user asked for this and approved the removals. No lens code changed, no NDIF jobs, no submissions.

- Fast-forwarded `p2/roadmap` to `notes/leaderboard-2026-12-21`.
- Tagged 47 branches as `archive/<branch>`, then deleted them. 11 remain.
- Copied results Git does not track from 35 worktrees to `research/data/archive/` (checksums
  matched), then removed the worktrees. 9 remain. `p2/patch-reader` was not touched.
- `research/run_phase2.py` now defaults to experiments that have a worktree.
- Added `research/restore_worktree.py`. Restoring and replaying `p2/calibration` reproduced its
  saved `calibration.json` byte for byte. It was then removed again.

The guide is [branches.md](../../branches.md).
