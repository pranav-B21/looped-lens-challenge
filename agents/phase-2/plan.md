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
| 5. Integrate | Passed offline checks | Isolated candidate on `p2/candidate-v1`. Official checks pending checkpoint hosting. |
| 6. Read text intermediates | Three rounds tested | Fixed-budget domain holdouts still favor the plain reader overall. |
| 7. Study loop structure | Photo sweep complete | Retain seven visits. Only visit 46 changes. |
| 8. Report results | Updated | [Round 3 report](experiments/round-3.md) includes independent confirmation and limitations. |

## Next steps

1. After approval to host the checkpoint, verify its digest from a clean download.
   Run the candidate on practice and custom prompts through the official runner.
2. Check that the remote implementation reads the same patches as the offline
   candidate, with no text regressions. Check timing, filter and request size.
3. Review the results and ask before any leaderboard submission. The main
   checkout still holds the simple 0.399 control.

The shared reader applies the same fixed transformation to every visit-46 input.
The question below only applies to a separate routing design.

## Unsent question for the organizers

> In Phase 2, may a lens choose between two trained projections using only the RMS
> of a supplied block state at the current visit and position? Both projections
> would use the same vocabulary filter and fixed visits. Neither would see the
> prompt, input type, dataset, other positions or prior calls.

No external message has been sent. The experiments so far measure each reader separately.
