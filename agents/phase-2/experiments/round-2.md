# Round 2 | Photographs and hidden reasoning steps

2026-12-16 UTC. The strongest result is that a single learned correction can improve
object names at image patches without a modality switch. It also produces more
incorrect object names on negative patches. Keep the current entry.

## One reader applied to text and photos

At visit 46, train a linear map from the normalized running state to five label
directions. The targets come from polygon masks for person, dog, couch, pizza and chair.
Use 288 photo patches and 288 text states with zero target correction. Derive the
directions offline from the public checkpoint. Apply the same fixed rank-five edit to
every state at this visit, then decode the full vocabulary with the usual static filter.
The remaining six visits stay plain. There is no input-type switch, cross-visit memory
or question-specific vocabulary. All results below are offline.

For each readout, take the first exact match to a label. Require a strict plurality
across the seven visits. A patch can have multiple valid labels. A negative is a
patch with zero annotated area from every target class. Exclude partial overlaps
below 20% from the negative count. False positives are measured against these masks,
which may omit objects. The hidden judge may score these words differently.

| Seven-visit reader | Correct on 90 labelled patches | Wrong on those 90 | False on 64 negatives | Correct on 33 new positives | False on 133 new negatives |
|---|---:|---:|---:|---:|---:|
| Unchanged baseline | 36 | 10 | 3 | 3 | 6 |
| Full correction, 0.25 | 64 | 13 | 13 | 21 | 27 |
| Half correction, 0.125 | 46 | 9 | 5 | 12 | 14 |

The 12 additional photos were excluded from the initial 36. Six contain eligible
patches, all labelled person. Six have none of the five labels anywhere. On those
96 fully negative patches, false votes rose from 3 to 19 with the full correction
and to 8 at half strength. The latter is exploratory because we had already seen the
full-strength results. More labelled hits alone would overstate the benefit.

On 174 held-out text inputs at visit 46, correct votes were 81, 82 and 81 in the
same order. The five object words appeared in 3, 8 and 3 top-ten lists. On 180 bridge
and 254 direct development inputs, all three readers gave 77 and 97 correct votes
respectively. Text checks cover one visit. Only the image panel has all seven visits.

## The photo set

We used the [COCO128-seg sample](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco128-seg.yaml)
and made our own splits. The original configuration points training and validation
to the same directory. We selected photos with repeated object categories and
reserved 18 for training, six for development and 12 for testing. Image IDs and
byte hashes are disjoint. This is a small selected panel, not a random sample.

The processor received a 160 × 160 version of each photo, giving a 4 × 4 grid.
We checked pixel ordering and scaled the masks to the same grid. A class qualifies
at 20% coverage, using the union of its masks. Images are the independent units.
The 12 test photos provided 192 patches. The local top-ten overlap with NDIF at
visit 44 was 99.1% on that split.

## Colour transfer failed

An eight-colour HSV proxy assigns a label only when at least 55% of a patch's
pixels meet one colour rule. These are automatic labels. Only 45/192 test patches
across ten photos met the threshold. On these, the frozen synthetic probe scored
8/45. Its average over 15 within-photo rotations was 7.4. The frequency baseline
got 14/45 and the plain running-state head restricted to eight colours got 11/45.
The synthetic 71/72 result did not carry over.

The exploratory photo-only refit used just 40 eligible training patches, 30 black.
Four colours had zero examples. It got 14/45 with each input type. Pooling photo
and synthetic labels reached 16/45 on block 0. Recheck with balanced data before
drawing conclusions about the best representation.

## Which states contain object information?

This diagnostic selects among the same classes for both readers. A multilabel ridge
map fits all training patches including negatives. The plain comparison takes the
highest logit among each word's single-token spellings. The tokenizer lacks a literal
single token for motorcycle, so we report the six-class version with “bike” as an
approximation and a separate five-class version dropping this class. The shared
reader above used only the five literal labels.

| Visit 44 | Six classes, correct / 99 | Five literal classes, correct / 90 |
|---|---:|---:|
| Training frequency | 54 | 54 |
| Plain head restricted to the same classes | 76 | 72 |
| Ridge on running state | 86 | 78 |
| Ridge on first block | 83 | 77 |
| Ridge on all supplied states | 84 | 76 |

For the six-class running-state map, rotating predictions within the photo averaged
67.5 correct. Mean average precision over all 192 patches, including negatives, was
0.597 versus 0.439 for the restricted head. The running state scored 85, 84 and
80 at visits 12, 24 and 36 on corresponding loop passes. The highest observed
joint-state count was 88 at visit 45. The sweep is exploratory. Visits and patches
within an image do not provide independent replications.

## Does a distractor loss transfer?

Keep the visit-46 rank-16 adapter, training examples, random negatives, initializations,
batch order and ten epochs fixed within each pair. Add one equally weighted option
cross-entropy term that sums over valid spellings. Decode over the full vocabulary.
Report means across seeds 0–2, weighting each task family equally.

| Panel | Plain | Trained control | With distractor loss |
|---|---:|---:|---:|
| 180 new bridge prompts from familiar families | .428 | .691 | .731 |
| 254 direct prompts from familiar families | .394 | .712 | .726 |
| 174 direct prompts from unseen families | .536 | .513 | .502 |
| Same 180 bridges, all their families excluded from training | .428 | .422 | .430 |

On familiar bridges, the auxiliary loss reduced wrong votes from 55.7 to 48.0
and improved complete pairs from 42.7 to 47.7 out of 90. The held-out-family
follow-up retrained on only 553 broad inputs instead of 2,071 combined inputs.
It changes training volume too. The auxiliary loss then got 72–81 correct votes
versus 77 plain. Complete pairs averaged 11.7 versus 18 plain. We have no reliable
evidence of transfer. The 174 earlier held-out examples all ask for the final answer
as their intermediate. These diagnostics use constructed labels and do not establish
that the model solved each task internally.

## Decision

Keep the 0.399 entry. The next comparison should add independent negative photos
and hard background patches during fitting. Freeze the training protocol before
testing on new multi-class images. Compare both extra correct votes and extra false
votes by source image, then run the full entry checks if a candidate passes.
