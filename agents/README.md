# Research notebook

Start with [intent](intent.md) and the [current status](phase-2/status.md).
[Branches and worktrees](branches.md) says what each one is for.
The [Phase 2 notebook](phase-2/README.md) contains the active experiments.
The [Phase 1 archive](phase-1/README.md) keeps earlier results under the rules that applied then.
Only `submission/` goes to the competition.

## Conventions

- **Add a log entry before ending a session:** what changed (commits, branches), what was measured (with numbers), and what is next.
- **Write absolute dates and UTC times.**
- **Record a claim with its evidence:** a command, a file under `research/data/`, or a commit.
- **Never paste API keys, tokens or hidden-question text here.**
- **One agent at a time in this checkout.** Two agents switching branches in one working tree overwrite each other's files. A second agent works in its own `git worktree`.
