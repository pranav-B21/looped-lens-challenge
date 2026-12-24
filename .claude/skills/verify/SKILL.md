---
name: verify
description: Check a Looped Lens entry end to end before calling it done, comparing it with another version, publishing it or asking to submit. Use after any change to submission/, after merging an entry branch, and whenever asked whether an entry works or is ready.
---

# Verify the entry

A lens change is not finished until this passes on the exact commit you would submit. Submissions
are one every 6 hours, return no log when they fail, and a crash on one dataset loses the whole
score. The first Phase 2 entry scored 8/10 on practice and then failed on Dataset A.

**This skill never submits and never publishes weights.** Both need Pranav's yes, each time.

## 1. Run the checks

Work in the entry's own worktree, with `submission/` committed. A new worktree in `.worktrees/` has
no `.venv` or `research/data`, so link them, from inside it:

```bash
ln -s ../../.venv .venv
ln -s ../../kind-map/research/data research/data   # only if research/data does not exist
```

The second link points at the `kind-map` worktree's own files. Removing that worktree deletes them.

```bash
.venv/bin/python .claude/skills/verify/verify.py
```

It takes a few minutes, nearly all of it waiting on NDIF. Do not edit `submission/` meanwhile:
nnsight reads the lens from disk for every request.

| Stage | What passing shows |
|---|---|
| `offline` | Manifest loads, the entry is committed, no credentials in it, the organizers' files are untouched, the junk filter is current, and the weights are public with the digest the lens checks |
| `practice` | `submit.py --local` runs and scores at least 0.80 |
| `smoke` | Plain, chat and image inputs all give ten tokens at every visit |
| `scale` | 120 questions work across two NDIF requests, and a repeated question reads the same within a request |

While fixing something, run only the stage that failed (`verify.py scale`), then run everything
once at the end. If `offline` fails, the NDIF stages are skipped. The script checks the worktree it
sits in. Logs go to `research/data/verify/`, and each `smoke` run leaves a small folder in
`research/data/phase2/`.

NDIF does not compute every request identically: near-tied tokens can swap places between two runs of
the same entry. `scale` prints that as a note. It is not a failure, and not an improvement either.

**A partial run is not a pass.** Say which stages did not run, and why.

## 2. Check the rules by reading

A script cannot settle these. Read the diff of `submission/` against
[`LENS_RULES.md`](../../../LENS_RULES.md) and answer each with a line of code as evidence:

- Does each call use only its own visit's `h` and `block_states`?
- Do module globals hold only static data (weights, the vocabulary filter), nothing from a question?
- Is the token filter the same for every call?
- Does any branch depend on the input? Name it. The image-or-text choice in `reader` is one Pranav
  has already accepted; anything new goes to Pranav before it is built on.
- Were the weights trained without the practice answers or anything copied from the scored sets?

A rule problem outranks any score. Stop and report it.

## 3. If the change is meant to score better, compare it

The checks above prove the entry runs, not that it is better. Practice is ten questions, so one
question is 0.10.

Run the held-out sets on this commit and on the current best entry in its own worktree, with the
same arguments:

```bash
.venv/bin/python research/runner_bench.py bench        # held-out quarter of the benchmark
.venv/bin/python research/runner_bench.py heldout 400  # kinds of question used in no fit
```

- Run one at a time, and write down each score before starting the next. `runner_bench.py` always
  writes to the same folder in `research/data/phase2/`, which linked worktrees share.
- Compare on the same questions, never with a number from an older run or another `N`.
- Set the bar before looking. If it misses, the change is dropped, however good one family looks.
- If either set was used to choose the design, say so: its number is then flattering.
- Local scores use exact matching and do not predict Dataset E, which has an open-ended judge.

These need `research/data/`, which is not in git. Without it, report the comparison as not done.

## 4. Report

Lead with **ready** or **not ready**. Then give the branch and commit, each stage's result, the rules
answers, the comparison with both numbers, and anything not run. Add the result to
`agents/phase-2/versions.md` for a new version. If it is ready, ask Pranav whether to submit.

## When a stage fails

| Symptom | Likely cause |
|---|---|
| Weights not public, or a different digest | The file was not uploaded, or `CHECKPOINT` and `DIGEST` were not changed together |
| `KeyError` or `None` weights only on NDIF | NDIF gives each function its own globals: return the weights from the loader instead of reading a global |
| Tensors on different devices | `h` and `block_states` can be on different GPUs, and the split changes between runs: move everything to `h.device` |
| A `null` or empty token | Ids from 200,058 up are padding: mask them |
| `Failed to send request`, a queue error or a timeout | NDIF or the connection. Rerun that stage once. If it fails again, report it as an outage, not as a pass |
| The repeated question reads differently within a request | State kept between calls. Treat it as a rule problem until shown otherwise |
| The filter is stale | `research/phase2_filter.py --write`, then commit |
