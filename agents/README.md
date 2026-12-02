# Agent work logs

Notes that agents (Claude Code, Cursor, …) keep while working on this entry, so that the next session, or another agent, can pick up where the last one stopped. These notes are not part of the entry: `submission/` is what gets uploaded.

| File | What it holds |
|---|---|
| [`leaderboard.md`](leaderboard.md) | What the public leaderboard (and waka.mx/loops) shows: scores, visits other teams read, how the top teams improved over time, and what we take from it. Newest snapshot first. Refresh with `.venv/bin/python research/leaderboard.py --top 15 --history 10`. |
| [`methods.md`](methods.md) | How other teams build their lenses, from their public write-ups (waka.mx/loops/state, interpretune's issue and HF cards), the run-on controversy, and what it means for us. |
| [`run-on-lens.md`](run-on-lens.md) | What building a run-on lens would take: the exact method, the swap-test evidence, the compute, data and entry changes we would need, and the options. |
| [`neuron-basis.md`](neuron-basis.md) | The plan for Jacobian lenses (J-lens, R-lens, J++) and neuron-basis research: sources, formulas, how to adapt them to Inkling, stages, and the worktree and branch for each lens family. |
| [`versions.md`](versions.md) | **Every version of our entry in one place:** design, branch and commit, leaderboard scores, and the lesson from each. Add each new version here. |
| [`submissions.md`](submissions.md) | One row per submission, appended by `research/submit_entry.sh`. |
| [`findings.md`](findings.md) | What we know about Inkling 2 Mini and about lenses on it, with the evidence for each claim. |
| [`research.md`](research.md) | **For people.** What we are doing, in plain words: the forward pass, what a lens is, the answer lens and why, how scoring works, the rules, a glossary, and the user's questions with answers. Keep it free of code references, and add new questions and answers at the bottom. |
| [`technical-notes.md`](technical-notes.md) | **For agents.** The same topics at code level: which files and functions do what, the answer-lens pipeline, and the scoring code. |
| `log-YYYY-MM-DD-<agent>.md` | One log per agent per day: what was done, what was found, what is open. |

## Conventions

- **Add a log entry before ending a session:** what changed (commits, branches), what was measured (with numbers), and what is next.
- **Write absolute dates and UTC times.**
- **Record a claim with its evidence:** a command, a file under `research/data/`, or a commit.
- **Never paste API keys, tokens or hidden-question text here.**
- **One agent at a time in this checkout.** Two agents switching branches in one working tree overwrite each other's files. A second agent works in its own `git worktree`.
