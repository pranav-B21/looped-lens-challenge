# December 21, 2026 | Independent check of the Round 7 patch reader

Read-only verification of `p2/patch-reader` at `3e1a340`. No NDIF jobs, uploads or submissions.
The main checkout stayed on `idea/simple`.

## Collection

All 213 NDIF batches are present under `research/data/vg/states/`. Shapes are
`(8, 24, 14, 2304)` except the last batch, `(4, 24, 14, 2304)`. No retries in the collect logs.

The collector stores the four blocks from visit 47 and reuses them at every visit. On the
Round 6 photo cache (480 patches), the two stored blocks at visits 24 and 36 are identical
to the first two blocks at visit 46 (`max abs diff` 0). So the reused blocks match what the
runner supplies at 24 and 36.

## Held-out scores

Rescored from `research/data/patch-reader.safetensors` on the 200 held-out photos.
A line counts if it names a true object or a colour covering at least a quarter of the patch.

| Line | True object | True colour | Either |
|---|---:|---:|---:|
| Same common words every time | 48.2% | 71.7% | 84.7% |
| Patch reader, visits 24 / 36 / 43–47 | 81.5–82.6% | 88.1–88.6% | 95.7–96.0% |

`research/patch_check.py`: 6,720 of 6,720 lines match the fitted reader, one weight fetch,
95.5% of those lines hold a true word. Text-sized states went to the plain lens, 3 of 3.

Checkpoint SHA-256 `3b35c0b00ffa5fd747ac0735b20459acd35e33c1dc35a3b23690a8b1d9e09fa8`,
37,844,944 bytes, 353 unique token ids. Filter: 5,751 junk ids.

On the 40,800 collected patches, first-block RMS is 0.065–0.298, all below the 0.5 gate.

## Still open

1. Official practice, smoke and photo runs need the checkpoint on Hugging Face.
2. Separate approval before any leaderboard submission.
3. The RMS split between patch and text is a decision on the supplied state. The organizers
   have not approved it. `LENS_RULES.md` says to ask when a method is unclear.
