# Round 4 | Where does the photo reader help?

December 18, 2026. **Test a separate correction at visit 24 next.** Keep the
submitted reader at visit 46 and the other five visits unchanged. This comparison
isolates one change. Adding it recovered 59 more patches on balance, with one
additional false vote on background. Of those 59, only 11 came from patches
without any annotated person. The result needs new photos and labeled text at 24.

## What the submitted reader changes

The [submitted reader](round-3.md) changes visit 46 only. There, 285 of 1,152
patch states changed, 236 returned a different top ten and 71 gained a correct
first object vote. None lost one at that visit. Of the 71, 44 named person,
20 pizza and 7 dog. Across the seven visits together, 39 patches gained a
correct plurality and one lost it. Applying that same checkpoint everywhere
added only seven more correct pluralities and cost one held-out text question.

Each cell below counts correct first object votes out of 585 eligible patches.
The last two columns fit each visit independently.

| Visit | Plain | Frozen visit-46 edit applied here | Five labels | Fourteen labels |
|---|---:|---:|---:|---:|
| 24 | 66 | 66 | 215 | 194 |
| 36 | 114 | 114 | 233 | 197 |
| 43 | 166 | 175 | 236 | 218 |
| 44 | 153 | 174 | 225 | 204 |
| 45 | 141 | 171 | 210 | 195 |
| 46 | 138 | 209 | 212 | 214 |
| 47 | 20 | 23 | 102 | 108 |

## Seven-visit results

The wrong column counts wrong winners on eligible patches. Ties and abstentions
are failures and are excluded from that column. Background counts false winners
on 256 patches with zero annotated area across all 80 COCO classes.

| Reader | Correct / 585 | Wrong | Background / 256 | Correct with zero person area / 315 |
|---|---:|---:|---:|---:|
| Plain | 223 | 106 | 53 | — |
| Submitted v1 | 261 | 101 | 53 | 181 |
| Same v1 edit at all visits | 268 | 101 | 53 | — |
| v1 plus five-label edit at 24 | 320 | 89 | 54 | 192 |
| v1 plus fourteen-label edit at 24 | 309 | 92 | 54 | 192 |
| v1 plus five-label edit at 36 | 313 | 94 | 53 | 186 |
| v1 plus fourteen-label edit at 36 | 290 | 95 | 53 | 183 |
| Separate five-label fit at every visit | 346 | 80 | 55 | 194 |
| Separate fourteen-label fit at every visit | 328 | 85 | 54 | 195 |

The extra visit-24 five-label edit gained 60 patches and lost one relative to
v1. Twenty-six photos improved, one declined and 45 were unchanged. On patches
without people the gains came from six photos and one photo declined. Refitting
every visit gave the largest total, but added just two more correct patches
without people compared with adding only the five-label edit at 24. These
comparisons were chosen after inspecting the visit results. Dashes mark
comparisons omitted from the follow-up. Patches in one photo are dependent.

## Controls and limitations

- Reused 42 training and 72 other photos from Rounds 2 and 3. Reconstructed
  masks from both local COCO sources, including the crowd mask. All earlier
  mask columns matched exactly. The prior 18-photo check reproduced 56/116
  versus 65/116. These images are disjoint from training but already studied.
- An object must cover at least 20% of a patch. The full filtered vocabulary
  can name 49 of 80 categories exactly in one token under local normalization.
  Of those, 37 occur above threshold. Any of the 49 can cast a wrong vote.
  Border patches and unreachable-only positives are excluded from both
  denominators. The open-ended judge, translations and hidden options can
  behave differently. Dataset A's contents remain unknown.
- Each model uses only the running state of its own visit and patch. The
  frozen control uses the actual v1 edit and verified checkpoint. The new fits
  use ridge regularization 0.1, six whole-photo folds, the 97.5th percentile
  of held-out training background maxima and strength 0.25. The wider fit
  includes every reachable name covering a qualifying patch in at least two
  training photos. Both refits use 469 generic text controls and average all
  matching token forms for each direction. The original v1 used different
  text controls and token forms. Its separately refitted counterpart is a
  distinct model.
- The cached local projection had 99.31% top-ten overlap with NDIF at visit 44.
  With six available visits (36 and 43–47), both per-visit refits preserved the
  plain aggregate 195/434 development and 84/174 held-out text passes. Copying
  v1 to all six gave 195 and 83. **Labeled text has no visit 24 in this cache.**
  On 8,782 generic positions outside the fit, the new five-label visit-24
  reader changed 26 ordered top tens and one first token. The fourteen-label
  reader changed six ordered top tens and no first token. This checks output
  drift only. Neither reader has run on the leaderboard.

## Next comparison

Freeze the five-label visit-24 fit and v1. On new photos deliberately include
non-person objects and backgrounds. Report per-photo gains and losses, false
votes, and results with zero person area. Check the missing visit on labeled
direct and intermediate text before considering integration. Keep the simple
control unchanged. See the [run log](../logs/log-2026-12-18-round-4.md).
