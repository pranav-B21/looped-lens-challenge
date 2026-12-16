# Phase 2 roadmap

The goal is to surface information encoded at the supplied position, with a result
we can reproduce and explain. Use [one worktree per idea](status.md). Run independent
comparisons against the same inputs. Hold the submitted control fixed until a candidate
passes the [evaluation checks](experiments/evaluation.md).

| Stage | State | Decision or next test |
|---|---|---|
| 0. Organize | Done | Keep the [Phase 1 archive](../phase-1/README.md) separate. |
| 1. Establish baseline | Done | Keep the seven-visit 0.399 entry. |
| 2. Inspect visual states | Done for pilot | Tested 48 real photos after synthetic controls. |
| 3. Calibrate logits | Rejected | Both variants reduced patch and text recovery. |
| 4. Fit a visual probe | Photo pilot done | Colour transfer failed. Object maps beat both matched controls. |
| 5. Integrate | Offline candidate only | A single shared edit improved object votes but produced too many false object labels. |
| 6. Read text intermediates | Second trial complete | The distractor loss improved familiar tasks but did not generalize reliably. |
| 7. Study loop structure | Photo sweep complete | Compared three core passes and late visits. Confirm on more classes. |
| 8. Report results | Updated | [Round 2 report](experiments/round-2.md) records evidence and limitations. |

## Next experiments

1. **Specificity.** Add independent photos lacking the target objects and difficult
   background patches to the shared reader's training set. Keep the output vocabulary
   and visits fixed. Compare with the frozen full and half corrections.
2. **Confirmation.** Hold out new photographs with multiple object classes. Measure
   false names, correct votes, paired text performance and coverage by image. Freeze
   thresholds before the test. Long NDIF collections need explicit approval.
3. **Integration.** Only advance a candidate that improves object recovery without
   a material increase in false labels or text errors. Run practice, custom inputs,
   timing and filter checks on that entry. Ask before each submission.

The current shared reader uses one fixed transformation on every visit-46 input.
The question below only applies if we pursue a separate routing design.

## Unsent question for the organizers

> In Phase 2, may a lens choose between two trained projections using only the RMS
> of a supplied block state at the current visit and position? Both projections
> would use the same vocabulary filter and fixed visits. Neither would see the
> prompt, input type, dataset, other positions or prior calls.

No external message has been sent. The experiments so far measure each reader separately.
