@AGENTS.md

# Competition rules for this entry

The organizers clarified the rules on 2026-11-24 and flagged one of our entries for reading two
positions in one prompt. Follow them strictly; never trade a rule for score.

@LENS_RULES.md

# Before calling an entry done

Use the `verify` skill (`.claude/skills/verify/`) after any change to `submission/` and before asking to submit.

# Resources to read before deciding what to build

Read `agents/intent.md`, `agents/phase-2/status.md` and `agents/phase-2/plan.md` first.
Keep each experiment in its own branch and worktree. Run offline comparisons with
`research/run_phase2.py` from the roadmap checkout. Record results in the Phase 2 notebook.
The [Phase 1 archive](agents/phase-1/README.md) describes the old runner.

- **`agents/phase-2/findings.md`**: what we have measured about Inkling 2 Mini and our lenses, each claim with its evidence. Read it before proposing an idea, so as not to repeat a measured dead end. Add new measurements here.
- **`agents/phase-2/leaderboard.md`**: what the public leaderboard, and waka.mx/loops, which charts it, show about other teams. It covers their scores per dataset, the visits they read, and how the top teams improved over time, with what that means for our lens. Read its newest snapshot before choosing visits, picking the next idea or deciding to submit. Refresh it with `.venv/bin/python research/leaderboard.py --top 15 --history 10` after each of our submissions and about daily, and add a dated snapshot.
- **`agents/phase-2/research.md`**: the user's plain-language guide to the project. Keep it free of code references. When the user asks a conceptual question, answer it and add the question and a simple answer to the guide. When the plan changes, update the guide in plain words.
- **`agents/phase-2/technical-notes.md`**: how a lens works at code level, the answer-lens pipeline, and how a lens is scored (the format check, the judge, the vote, local scoring against the leaderboard). Read it before changing the lens or what a readout contains, and update its status line when the plan moves.
- **`agents/phase-2/versions.md`**: every version of our entry in one place: its design, branch and commit, leaderboard scores and lesson. Read it at the start of a session to see where the entry stands. Add a row and a section for each new version, and fill in its score once it is scored.
- **`agents/phase-2/submissions.md`**: record Phase 2 results from `submit.py` here. The old shell helper is for Phase 1. Keep it in step with `versions.md`.
- **`agents/phase-2/methods.md`**: how other teams build their lenses, from their public write-ups, and the run-on controversy. Read it before choosing a lens family; refresh it when new write-ups appear.
- **`agents/phase-1/run-on-lens.md`**: what building a run-on lens would take, its risks and the options. Read it before any run-on work, which waits for an answer from the organizers.
- **`agents/phase-2/logs/log-*.md`**: what each session did and what is open. Add an entry before ending a session.

Ideas taken from other teams' results are hints, never a reason to bend `LENS_RULES.md`.
