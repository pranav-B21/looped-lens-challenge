# Our lens versions

One place for every version of our entry: what it read, how it was built, how it scored, and what
we learned. Details and evidence stay in the session logs (`log-*.md`) and in `findings.md`; this
file points to them. **Add a row and a section for every new version, and fill in its leaderboard
result once it is scored.**

## Phase 2

| Version | Branch | Visits | Practice | Public A–E | Status |
|---|---|---|---|---|---|
| P2 v8 hybrid | `idea/phase2` @ `2320cc6` | 44, 45, 46 | 8/10 | Unscored | Dataset A exited with code 1 |
| P2 v8 hybrid, retry | `idea/phase2` @ `bd7a5e6` | 44, 45, 46 | 8/10 | 0.37 / 0.70 / 0.23 / 0.58 / 0.02 = **0.379** | First Phase 2 score; rank 62 of 66 on 12-15 |
| P2 simple | `idea/simple` @ `b668c03` | 24, 36, 43–47 | 6/10 | 0.30 / 0.76 / 0.25 / 0.66 / 0.02 = **0.399** | Plain logit lens + fixed filter, no weights. Control |
| P2 photo v1 | `p2/candidate-v1` @ `cd25963` | 24, 36, 43–47 | 6/10 | .30 / .76 / .26 / .66 / .02 = **0.4000** | Best public score |
| P2 photo v2 | `p2/candidate-v2` @ `634636f` | 24, 36, 43–47 | Pending | Unsubmitted | Local comparison passed |
| P2 block v3 | `p2/candidate-v3` @ `38a8dda` | 24, 36, 43–47 | Pending | Unsubmitted | Matched local checks passed |

### P2 block v3, December 21

At visits 24, 36 and 46 the lens uses both the running state and the blocks
supplied at the same position. One local checkpoint contains all three fits.
See the [Round 6 results](experiments/round-6.md).

### P2 photo v2, December 18

Retain the v1 edit at 46 and add a separately fitted five-label correction at
24. [Independent validation](experiments/round-5.md) gained 14 correct photo
patches without changing any text outcomes. Official runner checks are pending.

### P2 photo v1, December 16

A five-label correction at visit 46 left the other six visits unchanged.
[Official results](experiments/round-3.md) show a 0.0014 gain over the simple
control. Only C rose. [Round 4](experiments/round-4.md) tests how often the
reader recovered objects on individual lines.

### P2 simple, December 15

The plain logit lens on `h` with the fixed junk filter (5,751 ids, plus the padding rows of
`lm_head` past id 200,057). No trained weights and no download. Chosen because on our 174
held-out-family questions the v8 adapter added nothing over the plain lens (0.571 vs 0.572–0.595).
Mixing `block_states` with `final_input` before the head was measured and dropped (0.481 vs 0.504).

**Leaderboard (12-15):** 0.399, above the hybrid (0.379) and the organizers' baseline (0.387,
the same lens at 10 visits without a filter).

**Interpretation.** The simple entry gained 0.020 overall relative to the hybrid. Both the visits and the decoder changed. We cannot isolate the effect of the adapter or filter from those submissions.

### P2 v8 hybrid, December 12

Merged upstream `59aa1a3` in `0b36a3a`. The official runner calls one function. Visits
44 and 45 use plain logit projections. Visit 46 retains the public v8 checkpoint.
All use a fixed list of excluded vocabulary IDs. The old script runner and position
selection are gone. The short list improves exact target presence per line on the
development, held-out and prompt-form sets, with one fewer held-out pair passing.
Submission `20261213T012359-26ab0eed` failed on Dataset A. The unchanged entry
scored 8/10 again on practice. See [Phase 2 validation](logs/log-2026-12-12-phase2.md).

**The retry (12-15, `bd7a5e6`)** added two guards: the weights download retries up to four times, and lm_head's padding ids (200058 and above) are never returned. Submission `20261215T061300-8373a6d9` scored **0.379**: A 0.37, B 0.70, C 0.23, D 0.58, E 0.02. That is rank 62 of 66 teams; the median is 0.483 and the top 0.688.
- Every top-12 team reads 7–10 visits, almost all of 42–47 plus 24, 27 or 29; we read three.
- They reach A 0.81–0.96 against our 0.37.
- E is about 0.0 for nearly everyone.
