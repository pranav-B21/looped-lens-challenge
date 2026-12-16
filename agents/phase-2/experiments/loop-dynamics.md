# Loop and block measurements

Compare corresponding layer inputs at visits 12, 24 and 36, then the six coda
visits. These are independent readouts at the supplied positions. We compare
their results offline. The decoder never combines visits.

| Visit | h | Block 0 | Block 1 | Block 2 | Block 3 |
|---|---:|---:|---:|---:|---:|
| 12 | 8 | 4 | 0 | — | — |
| 24 | 7 | 4 | 0 | — | — |
| 36 | 21 | 4 | 0 | — | — |
| 42 | 12 | 4 | 0 | 21 | — |
| 43 | 29 | 4 | 0 | 21 | 12 |
| 44 | **41** | 4 | 0 | 21 | 12 |
| 45 | 39 | 4 | 0 | 21 | 12 |
| 46 | 32 | 4 | 0 | 21 | 12 |
| 47 | 0 | 4 | 0 | 21 | 12 |

Entries are correct first colour votes out of 64 from the full-vocabulary top ten.
A dash means that state does not exist at that visit. Direct projection of block 0
was poor. The [trained map](visual-lens.md) recovered colour from that same block.

At visit 44, adding a request to describe colours before the image gave a mean
cosine similarity of 1.000 for block 0 and 0.928 for h across 16 matched positions.
Swapping the two colours gave 0.880 and 0.851 on the split images. These measures
describe similarity, not causal use. The h vectors on successive core passes had
mean cosine similarities of 0.845 and 0.894. Repeat with objects before changing
the submission's visit list.
