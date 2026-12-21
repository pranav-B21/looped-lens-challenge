# December 21, 2026 | Dataset A is scored line by line (Claude)

Read all Claude and Codex chats and the Phase 2 notes to recommend a direction. No NDIF jobs,
uploads or submissions. No lens code changed.

## Which dataset is which

- **A is the image dataset, scored line by line.** All 976 scored entries fit A = accepted lines
  / (100 x visits), against 161 of 456 for a wrong visit count (entries whose count is not 1, 2,
  5 or 10). B to E are whole percents in all 976. `final-evals/lens_eval/scoring.py` scores by
  line only when a question has `judge_images`. The organizers have not said this themselves.
- **E is the paired dataset.** Every E score is an even percent, which fits 50 pairs. Notes that
  call E the line-judged dataset are wrong, including the reason for cutting to three visits.
- On A, a line naming nothing scores the same as a wrong line. Suppressing weak evidence, as
  v1 to v3 do on backgrounds, gains nothing there.

## Our candidates scored per line

30 held-out photos from Round 6, 233 patches with a COCO object covering at least 20%. A line
counts if any of its ten tokens names an object on the patch. Colours and textures are not counted.
Run `research/line_score.py`.

| Reader | Lines naming a true object | Lines changed |
|---|---:|---:|
| Plain | 26.3% | 0 |
| V1 | 27.3% | 2.3% |
| V2 | 29.6% | 5.2% |
| V3 | 35.4% | 9.9% |
| Constant line, seven commonest names | 67.4% | |
| Ridge on first stored block, top seven of 80 names | 90.6% | |
| Ridge on running state and blocks, top seven, visits 24 / 36 / 46 | 91.4 / 91.8 / 91.8% | |

The photo set is skewed toward a few objects, hence the high constant baseline. The ridge
penalty (1.0) was read off the same 30 photos. These are not estimates of A.

The first stored block has RMS at most 0.224 on 480 patches and at least 0.997 on 608 text
positions, and is identical at 24, 36 and 46.

## Open

1. Ask the organizers whether a lens may use a separate reader when the state looks like an image patch.
2. Approve collecting patch states for about 1,500 photos.
3. Keep v3 as a comparison. It is not expected to move A much.
