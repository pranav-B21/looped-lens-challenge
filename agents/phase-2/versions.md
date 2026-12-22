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
| P2 simple | `idea/simple` @ `b668c03` | 24, 36, 43–47 | 6/10 | 0.30 / 0.76 / 0.25 / 0.66 / 0.02 = **0.399** | Plain logit lens + fixed filter, no weights. Phase 2 best |
| P2 patch reader | `p2/patch-reader` @ `f0ee091` | 24, 36, 43–47 | 6/10 | .686 / .75 / .26 / .67 / .00 = **0.4731** | Best public score |
| P2 wider patch reader | `p2/patch-reader` @ `e56c28a` | 24, 36, 43–47 | 6/10 | .926 / .76 / .26 / .67 / .02 = **0.5271** | A is near its ceiling |
| P2 text reader | `p2/kind-map` @ `e6148be` | 24, 36, 42–47 | 9/10 | .928 / .86 / .36 / .82 / .04 = **0.6015** | Best score so far; rank 24 on 12-22 |

### P2 text reader, December 21

Image patches as in the wider patch reader, with one new map for visit 42. Text positions: a trained rank-64 correction per visit. At
44, 45 and 47 it is added to the normed state; at 24, 36, 42, 43 and 46 it edits the state, which the model's own layers 18-23 then read.
Trained on our own prompts and 813 WorkspaceBench prompts (the user's decision; disclosed on the model card). Through the official runner: 0.618 of
positions on 272 held-out WorkspaceBench prompts (plain lens 0.214), 0.345 on 400 positions of six kinds in no fit. 
**Leaderboard (12-22):** 0.6015. B .76 to .86, C .26 to .36, D .67 to .82, E .02 to .04, A level at .93. The image reader changed only by one
added visit, so the gain on B to D comes from the new text reader (with visit 42 added for text too).
Weights `text-reader-dd3d860de57b.safetensors`. Details in the [log](logs/log-2026-12-21-next-exploration.md).

### P2 wider patch reader, December 21

Same lens code with new weights: colours by hue, exact outlines, 3,900 photos and 600 drawings.
See [Round 8](experiments/round-8.md). A rose from .686 to .926 with only the patch weights changed. Rank 47 of 80.

### P2 patch reader, December 21

At an image patch one linear map per visit names two colours, a tone and seven objects from the
running state and stored blocks. All other positions use the plain lens of the 0.399 entry.
See [Round 7](experiments/round-7.md). A rose from .300 to .686 with only image patches
read differently, which confirms that A reads image patches. B to E moved by at most .02.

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
