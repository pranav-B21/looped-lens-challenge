# Phase 2 roadmap

The goal is to surface information encoded at the supplied position, with a result
we can reproduce and explain. Use [one worktree per idea](status.md). Run independent
comparisons against the same inputs. Hold the submitted control fixed until a candidate
passes the [evaluation checks](experiments/evaluation.md).

| Stage | State | Decision or next test |
|---|---|---|
| 0. Organize | Done | Keep the [Phase 1 archive](../phase-1/README.md) separate. |
| 1. Establish baseline | Done | Keep the seven-visit 0.399 entry. |
| 2. Inspect visual states | Done for pilot | Studied 48 pilot photos and 66 additional photos in Round 3. |
| 3. Calibrate logits | Rejected | Both variants reduced patch and text recovery. |
| 4. Fit a visual probe | Photo pilot done | Colour transfer failed. Object maps beat both matched controls. |
| 5. Integrate | Scored 0.4000 | [Official result](experiments/round-3.md) for `p2/candidate-v1`. Rank unchanged. |
| 6. Read text intermediates | Three rounds tested | Fixed-budget domain holdouts still favor the plain reader overall. |
| 7. Study loop structure | Photo sweep complete | Retain seven visits. Only visit 46 changes. |
| 8. Report results | Updated | [Round 3](experiments/round-3.md) includes the first official photo score. |
| 9. Compare individual readouts | Done offline | [Round 4](experiments/round-4.md) tested 49 reachable names and seven visits. |
| 10. Validate the visit-24 edit | Passed locally | [Round 5](experiments/round-5.md) tested 30 new photos and 608 labeled prompts. |
| 11. Integrate v2 | Local checks passed | Two frozen corrections, unchanged seven visits. |
| 12. Compare and integrate v3 | Local checks passed | [Round 6](experiments/round-6.md) adds block states at visits 24, 36 and 46. |

## Next steps

Test frozen v3 on new photos with emphasis on objects other than people.
V3 is the current local candidate. Retain v2 for matched comparisons.

1. Get approval before publishing the new checkpoint. Verify the anonymous download.
2. Run [practice and custom checks](logs/log-2026-12-21-round-6.md) on candidate v3.
3. Get separate explicit approval before each leaderboard submission.
   Keep the simple control in the main checkout.

The v3 reader applies one fixed transformation per corrected visit.
The question below only applies to a separate routing design.

## Unsent question for the organizers

> In Phase 2, may a lens choose between two trained projections using only the RMS
> of a supplied block state at the current visit and position? Both projections
> would use the same vocabulary filter and fixed visits. Neither would see the
> prompt, input type, dataset, other positions or prior calls.

No external message has been sent. The experiments so far measure each reader separately.
