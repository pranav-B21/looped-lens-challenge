# Our lens versions

One place for every version of our entry: what it read, how it was built, how it scored, and what
we learned. Details and evidence stay in the session logs (`log-*.md`) and in `findings.md`; this
file points to them. **Add a row and a section for every new version, and fill in its leaderboard
result once it is scored.**

## Summary

Leaderboard scores per dataset. **Overall (3)** is the mean of A–C, the score before Dataset D was
added on 2026-11-28. **Overall (4)** is the mean of A–D, today's score; entries from before 11-28
count D as 0, so their overall (4) is low by construction.

| Version | Submitted (UTC) | Branch @ commit | A | B | C | D | Overall (3) | Overall (4) | Status |
|---|---|---|---|---|---|---|---|---|---|
| Cursor entry | 11-23 23:50 | `cursor/optimized-inkling-lens-v1-9655` @ ddaf605 | 0.58 | 0.61 | 0.79 | – | 0.660 | 0.495 | Reads two positions; now against the rules |
| v1 | not submitted | `version1` @ 2488c5c | | | | | | | Superseded by v2 |
| v2 | 11-24 22:20 | `version1` @ 79afc61 | 0.66 | 0.77 | 0.71 | – | 0.712 | 0.534 | **Flagged**: two positions |
| v3 | not submitted | `version1` @ de04c4e | | | | | | | Stopped: two positions |
| v4 | 11-25 05:40 | `idea/one-position` @ da67f01 | 0.68 | 0.57 | 0.75 | – | 0.666 | 0.499 | First within the rules |
| v5 | 11-27 03:40 | `idea/answer-lens` @ 65e097f | 0.40 | 0.82 | 0.35 | – | 0.524 | 0.393 | Within the rules |
| v6 | 11-27 08:04 | `idea/hybrid` @ a1dd228 | 0.49 | 0.72 | 0.74 | – | 0.651 | 0.488 | Within the rules |
| v7 | 11-28 17:56 | `idea/one-trained` @ a5bd0fc | 0.49 | 0.74 | 0.73 | 0.23 | 0.655 | 0.549 | Within the rules |
| **v8** | 11-29 02:25 | `idea/broad-training` @ dc88c6b | 0.59 | 0.74 | 0.75 | 0.26 | 0.695 | **0.586** | **Current best**, rank 96 of 149 on 11-30 |
| v9 | 12-02 04:23 | `idea/swap-coda-v9` @ bc07a29 | 0.34 | 0.90 | 0.49 | 0.09 | 0.577 | **0.455** | Within the rules; **worse than v8**: B up, A/C/D down (v5's pattern) |

All scores are from the public leaderboard feed (`research/leaderboard.py --team "Pranav B"`).

## Each version

### Cursor entry: dual-position logit lens (11-23)
- **Design:** the logit lens at 10 visits (24, 34–36, 40, 41, 43–46). A second read position was chosen with a word list ("day", "month", …).
- **Offline:** practice 0.90.
- **Leaderboard:** 0.660, the same as the starter.
- **Lesson:** practice (10 questions) is a poor guide. The word list is a rule keyed on the prompt's text, which the rules forbid.
- **Log:** `log-2026-11-23-claude.md`.

### v1: late visits plus the `?` (11-23, not submitted)
- **Design:** the logit lens at visits 44, 45, 47 at the read position, and 46 at the question's last `?`. Chosen by a search over visits 40–47 on our dev set.
- **Offline:** dev chat 0.711, plain 0.393 (starter 0.550 / 0.382); practice 0.90.
- **Log:** `log-2026-11-23-claude.md`.

### v2: v1 plus a junk filter (11-24) — flagged
- **Design:** v1, with tokens that cannot name an option (punctuation, whitespace, chat markup) removed from every readout.
- **Leaderboard:** 0.712 (A 0.66, B 0.77, C 0.71), then **flagged**. On 11-24 the organizers ruled that every readout of a prompt must come from one position, and v2 read 46 at the `?` and the rest at the read position.
- **Lesson:** the B gain came from the `?` readout. See `LENS_RULES.md`.

### v3: (11-24, not submitted)
- **Design:** visits 24, 36, 43–45, 47 at the read position and 46 at the `?`. Stopped before submission when the rules were clarified.

### v4: one position, the logit lens (11-25)
- **Design:** the logit lens at visits 24, 36, 43–47, **all at the read position**; the junk filter. No training.
- **Leaderboard:** 0.666 (A 0.68, B 0.57, C 0.75), the starter's level.
- **Lesson:** without the `?`, visit choice alone does not beat the starter. The lens has to improve.
- **Log:** `log-2026-11-23-claude.md`.

### v5: the answer lens alone (11-27)
- **Design:** one trained readout per prompt. Visit 46 at the last `?` with a lens trained there; visit 44 at the read position when a prompt has no `?`. Trained on 1,518 of our own questions in 8 families.
- **Offline:** dev chat 0.935 for visit 46 at the `?`.
- **Leaderboard:** 0.524 (A 0.40, **B 0.82**, C 0.35).
- **Lesson:** the trained lens helps question kinds like ours (B) but fails on unfamiliar ones (A, C). One readout is too fragile.
- **Log:** `log-2026-11-26-claude-answer-lens.md`.

### v6: the hybrid (11-27)
- **Design:** read position. The logit lens at 24, 36, 43, 45, 47; the trained lens at 44 and 46.
- **Leaderboard:** 0.651 (A 0.49, B 0.72, C 0.74).
- **Lesson:** two trained readouts agreeing on the same wrong option outvote the logit lens on A.

### v7: one trained readout (11-28)
- **Design:** read position. The logit lens at 24, 36, 43, 45, 46, 47; the trained lens at 44 only.
- **Offline:** practice 0.80; dev chat 0.720, plain 0.479.
- **Leaderboard:** 0.549 with the new Dataset D (A 0.49, B 0.74, C 0.73, D 0.23).
- **Lesson:** on A the logit lens rarely names any option, so the one trained readout often casts the only vote, and it is usually wrong. The lens needed broader training.

### v8: broad training, trained readout at 46 (11-29) — current best
- **Design:** read position. The logit lens at 24, 36, 43, 44, 45, 47; a lens trained on 2,071 questions (8 first families + 11 new ones) at visit 46. Weights `answer_lens_v3.safetensors` on `pranavbelligundu/inkling-looped-lens`.
- **Offline:** unseen families 0.594 (logit only 0.580); dev chat 0.798, plain 0.532; practice 0.80.
- **Leaderboard:** **0.586** (A 0.59, B 0.74, C 0.75, D 0.26), rank 96 of 149 on 11-30.
- **Lesson:** a trained readout at 46 does not hurt unseen families, unlike one at 44. A improved by 0.10.
- **Log:** `log-2026-11-26-claude-answer-lens.md`.

### Experiments after v8 (not versions)
- **Middle visits 30–42** (`idea/mid-visits`, 11-30): our lens type cannot read them. The leaders' visit set scores 0.14–0.24 on unseen families against v8's 0.56. The leaders' gain there comes from run-on lenses (`methods.md`).
- **The `?` position and a wrong-option loss** (`idea/qmark-hybrid`, 12-01): reading every visit at the last `?` lifts unseen families (logit only 0.58 → 0.67). The loss does not help.
- **Log:** `log-2026-11-30-claude-mid-visits.md`; numbers in `findings.md`.

### v9 candidates (not built; paused 12-01)
Same visits as v8 (24, 36, 43–47), all read at the question's last `?` (the read position when there is none). Offline, against v8 (unseen families / dev chat / dev plain = 0.590 / 0.777 / 0.575):
- **Option 1:** the logit lens only. 0.668 / 0.545 / 0.451.
- **Option 2:** the logit lens plus a lens trained at the `?` at visit 47. 0.639 / 0.714 / 0.642.

### v9: swap-trained coda lens, fused with the logit lens at visit 46 (12-01)
- **Design:** one readout, labelled 46, at the question's last `?`.
  - A rank-32 edit of the state, trained on NDIF with swaps (half the rows use another prompt's state and target), followed by the model's own remaining coda layers.
  - Fused with the plain logit lens at the same visit and position (reciprocal-rank fusion, logit weight 2).
- **Offline:** unseen families 0.754, dev chat 0.770, dev plain 0.777 (v8 0.590 / 0.777 / 0.575). Through the entry: unseen families 0.750, dev-100 0.748, practice 1.00.
- **Swap audit at 46:** host 0.04–0.06; donor 0.79 on dev, 0.51 on unseen families.
- **Leaderboard:** **0.455** (A 0.34, B **0.90**, C 0.49, D 0.09), submission 20261202T042327-ebfdaf3d.
- **Lesson:** the offline held-out families (0.75) did not predict A, C or D at all. v9 repeats v5's pattern: one readout at the `?` lifts B and sinks A, C and D. Both v5 and v9 had a single readout at the `?`, so either cause, or both, may be to blame. Every entry that held A and C (v4, v8) read many visits at the read position.
- **Log:** `log-2026-12-01-claude-swap-coda.md`.
