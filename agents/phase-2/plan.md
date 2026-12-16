# Phase 2 roadmap

The goal is to surface information encoded at the supplied position, with a result
we can reproduce and explain. Use [one worktree per idea](status.md). Run independent
comparisons against the same inputs. Hold the submitted control fixed until a candidate
passes the [evaluation checks](experiments/evaluation.md).

| Stage | State | Decision or next test |
|---|---|---|
| 0. Organize | Done | Keep the [Phase 1 archive](../phase-1/README.md) separate. |
| 1. Establish baseline | Done | Keep the seven-visit 0.399 entry. |
| 2. Inspect visual states | Pilot done | Test the first saved block on natural images. |
| 3. Calibrate logits | Two variants rejected | Both reduced patch and text recovery. |
| 4. Fit a visual probe | Synthetic transfer passed | Compare colour, object and attribute decoding with image-level holdouts. |
| 5. Integrate | Pending | Clarify activation-based routing before implementing it. Keep the vocabulary filter fixed. |
| 6. Read text intermediates | First trial rejected | Try a separate distractor-loss experiment on true intermediate tasks. |
| 7. Study loop structure | Initial measurements done | Extend to object labels and the same physical layer across passes. |
| 8. Report results | Started | Keep negative results and distinguish local measurements from leaderboard evidence. |

## Next experiments

1. **Photographs.** Freeze the colour probe and evaluate a small labelled photo set.
   Use a separate development split to decide how to handle ambiguous patches. Count
   coverage and report results by image. Only expand collection after a review of
   runtime, labelling quality and the user's approval for a long NDIF run.
2. **Object words.** Fit a multilabel map on independent annotated images. Compare h,
   the first saved block and all supplied states. Require an improvement over both the
   existing full-vocabulary lens and a frequency-only control on unseen photographs.
3. **Text.** Keep the rank, training pool and example order fixed while testing an
   additional loss against wrong options. Separate bridge facts from direct answers.
4. **Combined entry.** Compare on plain text, chat, middle positions, patches and
   post-image text. Test both pair failures and wrong votes. Recheck the official
   runner, request size and runtime. Obtain approval for each submission.

## Unsent question for the organizers

> In Phase 2, may a lens choose between two trained projections using only the RMS
> of a supplied block state at the current visit and position? Both projections
> would use the same vocabulary filter and fixed visits. Neither would see the
> prompt, input type, dataset, other positions or prior calls.

No external message has been sent. The experiments so far measure each reader separately.
