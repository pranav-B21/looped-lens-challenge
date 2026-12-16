# Tuned lens on Inkling 2 Mini: a measured dead end for reading intermediates (2026-12-15)

**Question.** Does a tuned lens, a per-visit correction trained to make the early state predict
what the model finally predicts, read the hidden step better than the plain logit lens?

**Answer: no.** Five versions, all trained on generic text with no labels, all score below the
plain lens on held-out-topic questions, and the closer a version matches the final prediction,
the worse it reads the intermediate.

## Data

- **Training:** 9,251 random positions from 400 texts (Wikitext, and Alpaca instructions in the
  chat format), states at 15 visits and the final norm's input. `research/collect_acts.py`,
  about 1 h of NDIF, data in `research/data/acts-p2/`.
- **Scoring:** `research/tuned_eval.py` on cached question states at the read position
  (dev 434, held-out families 174), with the model's own head and the entry's junk filter.
  Lie detectors: local top-1 matches NDIF's at visit 44 on 99.8% / 99.4%; the plain lens
  reproduces the official runner within 0.02; the identity-anchored fit at lambda 1e6
  reproduces the plain lens exactly.

## Results (family mean, exact match)

| Lens | Dev, 44–46 | Held-out, 44–46 | Held-out, tuned 36,40 + plain 43–46 |
|---|---|---|---|
| Plain logit lens (the submitted entry) | 0.468 | **0.587** | 0.587 |
| Ridge toward zero (pilot, 2.3k positions) | 0.108 | 0.080 | – |
| Ridge toward identity, lambda chosen (0.1) | 0.460 | 0.510 | 0.491 |
| Ridge toward identity, lambda 10 | 0.477 | 0.558 | 0.574 |
| KL to the final distribution, rank 64 | 0.306 | 0.396 | 0.503 |
| KL, no bias | 0.345 | 0.402 | 0.501 |

On generic text the fits are good (held-out KL 4-5x lower than the plain lens at every visit;
cosine to the final state 0.18 -> 0.86 at visit 32), so the failure is not underfitting.

## Why

A tuned lens learns to predict the next token. At the read position the next token is a format
or connective token, not the intermediate. The readouts show it: at visit 44 the KL lens drifts
toward digits ("2", "1", "10") and the subject's own words, and drops the category words that
name the intermediate ("orange", " birds"). The plain lens reads the intermediate at 43–46
precisely because those visits have not yet turned into the final prediction.

## Implications

- Do not chase "match the final distribution" objectives for this challenge.
- Visits 30–42 stay unreadable by any direct readout we tried (plain, tuned, mixed with
  `final_input`, J-lens pilot). Reading them needs a different signal, not a better map to the
  output.
- Code: `research/collect_acts.py`, `research/train_lens.py`, `research/train_tuned_kl.py`,
  `research/tuned_eval.py` on branch `idea/tuned`.
