# Round 7 | A reader for image patches

December 21, 2026. Branch `p2/patch-reader`. Checkpoint published December 21 with the user's approval. Not submitted.
Why: Dataset A looks like the image set, scored line by line ([evidence](../logs/log-2026-12-21-line-scoring.md)).

## Data

1,700 Visual Genome photos under CC BY 2.0, none used in earlier rounds, cropped to 400 x 360
(90 patches of 40 pixels). 24 random patches a photo, `h` at ten visits and the four stored blocks.
Half the prompts are the picture alone, half the chat format. 213 NDIF requests, about 17 minutes,
no failures. 1,500 photos train, 200 are held out. Labels: boxes covering half the patch, nearest
of 11 colours per pixel, mean lightness.

## Reader

If the first stored block has RMS below 0.5 the position is a patch. One linear map per visit then
reads `h` and that visit's stored blocks, each divided by its RMS, and returns two colours, light
or dark, and seven of 340 object words. Any other position gets the plain lens of the 0.399 entry.
Visits are unchanged. Penalty, vocabulary floor and rank (256) were chosen on 250 training photos.

## Held-out photos

A line counts if it holds a true object or a colour covering a quarter of the patch.

| Line | True object | True colour | Either |
|---|---:|---:|---:|
| Plain lens, mean of our seven visits (80 photos) | | | 16.7% |
| Same ten common words every time | 48.2% | 71.7% | 84.7% |
| **Patch reader, range over seven visits** | 81.5-82.6% | 88.1-88.6% | **95.7-96.0%** |

- First colour right 70% against 46% for the constant line; first object right 50% against 9%.
- Stored first block alone 82.9% on objects at 24, state and blocks 82.5%, `h` alone 74-80%
  over visits. The blocks carry most of it: this is largely a reading of the image embedding.
- Only about 17% of the seven object words match a label on that patch (labels are incomplete).

## Checks

- Patch RMS 0.06-0.25 on blank, document and photo images at two sizes. Text at least 0.864 over
  190 positions. Random-noise images reach 0.5-1.0 and fall back to the plain lens.
- Entry code equals the fitted reader on 6,720 of 6,720 lines, with one weight fetch.

## Limits

The judge's rule for a line is not public. "Either" is generous: a constant line reaches 85%.
The user accepted the separate patch reader because interpretune's is unflagged; the organizers
have not approved it. Photos only: charts, printed text and textures are untested for accuracy.

## Rerun

`research/vg_data.py`, `vg_collect.py`, `vg_fit.py`, `vg_final.py`, `vg_plain.py`, `patch_check.py`,
`gate_check.py` (NDIF). Checkpoint `patch-reader-3b35c0b00ffa.safetensors`, 37.8 MB, in `research/data/`.

## Official runner, after publication

- Signed-out download matches the digest. Hugging Face commit `f1d15cbc`, with photo credits.
- Practice 6/10, same as the plain entry. Six custom inputs complete (plain, chat, inside and after an image).
- 100 held-out photos, one patch each: 95.1% of 700 lines hold a true object or colour, 94-97% by
  visit, 69 seconds (`research/photo_runner.py`).

## Official result

`20261221T213947-4e52c6f1`: **0.4731**, from 0.4000. A .6857 (.3000), B .75 (.76), C .26 (.26),
D .67 (.66), E .00 (.02). A accepted 480 of 700 lines. Only image patches changed, so A reads
image patches. Our 95% on photos overstated A by about 27 points: the judge is stricter, or A holds
pictures unlike our photos. The seven lines at a patch are nearly the same, so they mostly pass or
fail together.

## Next

Find which of those two it is before refitting: test on charts, printed text, drawings and
textures, and measure how many of a line's words are right, not only whether one is.
