# Visual reading

Can a probe distinguish the colour of the current patch from the other colours in
the same picture? These are synthetic controls with eight known colour categories.

## Test design

- Fit on 8 solid and 8 four-colour mosaic images, 64 patch states total.
- Evaluate on 16 unseen split images, 8 vertical and 8 horizontal. Swap the two
  colours in matched images and change the shades from training. There are 64
  test positions. Group by image when counting complete successes.
- Keep four prefixed repeats and four centred shapes as diagnostics. They do not
  enter the train or colour test counts.
- For transfer, freeze the first-block reader and its penalty. Use visit 44 on
  eight 3×3 mosaics with new shades, grayscale noise and new neighbours. Each
  position sees each category once. No refitting on the 72 positions.

## Results on 16 split images

The full-vocabulary baseline passed 41/64 positions by exact vote and completed
0/16 images. Each line could return ten tokens. With z-scoring fitted per visit
on the 64 reference positions, passes dropped to 9/64. Scaling by standard
deviation alone gave 8/64. Both used a standard deviation floor of 0.0001.
These small homogeneous reference sets may be unsuitable for estimating the
spread of 200,058 token scores.

For a matched eight-way comparison, the plain head chooses the colour with the
largest score among single-token spellings. Ridge uses one-hot targets, unit-length
features after per-state RMS normalization, an unpenalized intercept and penalty
0.1. Both cast one vote per visit. Ties fail.

| Input | Plain eight-way | Ridge | Ridge complete images | Shuffled training labels |
|---|---:|---:|---:|---:|
| Running state | 48/64 | 49/64 | 3/16 | 7/64 |
| First saved block | 30/64 | **62/64** | **14/16** | 10/64 |
| All available states | — | 56/64 | 9/16 | 8/64 |

The first block alone also scored 62/64 at visit 44, without voting. Its repeated
appearances are correlated. A single shuffle with seed 17 is a sanity check.

## Frozen transfer

The same reader got **71/72** positions and **7/8** whole images right. It missed
one orange patch. Rotating labels by one position inside each image gave 0/72.
All eight colour categories were seen in training. These results establish limited
transfer across synthetic layouts, shades and textures. They do not establish
open-vocabulary object recovery or a leaderboard gain.

Next test photographs and out-of-palette colours. Compare against a patch-shuffled
control within each photograph. Keep the source image and all its crops in one split.
