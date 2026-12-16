# Review of the Phase 2 port (commit 2320cc6), 2026-12-12 (Claude)

Reviewed Codex's `idea/phase2` work: `submission/lenses.py`, `submission.yaml` (visits 44, 45,
46), the rewritten `LENS_RULES.md` and the helper scripts. No submission was made.

## Correctness and rules

- `hybrid_lens` reads only `h` at the supplied position, one visit per call. The logit lens
  is used at 44 and 45 and the v8 adapter at 46. It caches only the fetched weights and the
  static filter, and keeps nothing from one question to the next.
- The filter is fixed for every question: tokens with no letter or digit, tokens over 64
  characters, and `<|…|>` control tokens. Number tokens survive. `research/phase2_filter.py`
  confirms 5,751 IDs and 47,332 bytes of source, well under the request limit.
- The `LENS_RULES.md` rewrite matches the README. It drops the old preamble, "score never
  justifies breaking these", but CLAUDE.md still states it.
- Tests: 6 pass. `proxy/test_review.py` only imports when it is run from `research/proxy/`.

## Measurements rerun

- `submit.py --local`: 8/10, as Codex reported. Three visits, ten tokens each, on every question.
- `phase2_visits.py`: Codex's table reproduces exactly.
- Leaderboard: Phase 2 top is 0.650, and the median team best is about 0.47. Dataset E is
  near zero for everyone. See the 12-13 snapshot in `leaderboard.md`. `research/leaderboard.py`
  now prints dataset E.

## Assessment

The port is sound. The case for three visits rests on the per-line dataset, and the board
shows no benefit from fewer visits on E. On the held-out families, six visits are slightly
ahead (59.18% vs 57.14%, 8 vs 7 pairs). That gap is within noise. The adapter at 46 is the
weakest component off its training distribution (image positions in the smoke run), and three
visits give it more weight in the vote. Recommendation: make the first Phase 2 submission with
the six visits 24, 36, 43, 44, 45, 46, or with 44–46 if the user prefers, but submit one of
them. A real Phase 2 score is worth more than further offline comparison.

## Open

- Waiting for the user's choice of visits and approval before submitting.

## Why submission 20261213T012359-26ab0eed failed on Dataset A (investigated 12-13 UTC)

The leaderboard withholds the log. Dataset A ran about 7.5 minutes (17:23:59 to 17:31:29
Pacific) and then the runner exited with code 1, so the lens had loaded and finished several
requests first. Upstream has no commits after `59aa1a3`, so the leaderboard runs our runner.

- **Ruled out: out-of-vocabulary ids.** The model's head has 201,024 rows and the tokenizer
  200,058, and our filter does not cover the 966 padding ids. One would be written as a
  `null` token, but the scorer then voids only that question (`tokens must be strings`),
  so it cannot fail a dataset. No saved readout contains one.
- **Ruled out: images.** Through the official runner, 12 questions on three full-size images
  (up to 2000×1500, read inside images, at their edges, at token 0 and at the end) all
  returned complete readouts. A 100-question batch with 24 images failed before the lens
  ran: the roughly 264 MB request timed out while uploading from a home connection
  (`RemoteError: Failed to send request: The write operation timed out`). That affects any
  entry, not ours in particular.
- **Remaining causes:** (1) a failed NDIF request: upload, server or queue error;
  (2) a failed download of our weights inside one request. The lens downloads them once per
  request, and that download is the entry's only network dependency. The lens has no
  value-dependent code path that can raise.
- **Fix if resubmitting:** retry the weight download with backoff, and cut the scores to the
  tokenizer's 200,058 ids. Ask the organizers, with the submission ID, what the log shows and
  whether an infrastructure failure would be refunded.
