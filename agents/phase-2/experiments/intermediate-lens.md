# Intermediate supervision at visit 46

Can a small learned correction surface more correct intermediates on unfamiliar
question families? This first trial uses existing labelled examples. These contain
a mixture of direct answers and genuine intermediate steps.

The training set has 2,071 cached inputs from the train and broad splits.
The evaluation set has 174 inputs from five held-out families. The script rejects
overlap in family, exact prompt or ID. Prior work has already examined these families,
so a new confirmation set would be required before promoting a design.

Use the prescribed position and RMS-normalized h. Train an identity-plus-rank-16
map with bias for ten epochs using AdamW at 0.003. Approximate the cross-entropy
denominator with 2,926 candidate tokens from training options and random negatives.
Sum probability over supported single-token spellings. Evaluate against the full
vocabulary with the fixed filter.

| Reader | Family mean | Top 1 | Top 10 | Right | Wrong | No vote | Complete pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain | .536 | .293 | .511 | 81 | 22 | 71 | 5/38 |
| Seed 0 | .512 | .345 | .540 | 77 | 35 | 62 | 6/38 |
| Seed 1 | .525 | .305 | .575 | 75 | 36 | 63 | 4/38 |
| Seed 2 | .501 | .299 | .563 | 73 | 40 | 61 | 5/38 |

Mean family score fell to .513. Every seed increased top-ten coverage and wrong
votes. Do not promote this adapter. This experiment only tests one visit and one
sampled training objective. The seven-visit entry remains unchanged.

Using the visual reference distribution at visit 46 reduced correct text votes
from 81 to 21 with centering and scaling, or 51 with scaling alone. Avoid applying
that calibration globally.

Next compare a distractor-aware loss against the same seeds and controls. Build a
fresh set where the bridge and final answer differ. Report model-solved and unsolved
items separately. Keep the previous KL experiment on hold.
