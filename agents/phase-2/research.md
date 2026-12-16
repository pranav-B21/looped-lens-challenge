# Reading Inkling in Phase 2

## How can a lens miss information the model has?

Think of the model’s usual output layer as a translator trained to predict the next word.
If the model sees part of a blue object, it may store the colour in a way that helps
it process the picture without making “blue” a likely next word.

We can test that by holding the picture and layer fixed and changing just the translator.
When both readers could choose from eight colours, the usual translator recovered 30 of
64 patch colours from the first saved block. A small trained map recovered 62. On another
eight images with new shades and textures, the map got 71 of 72. Giving each patch the
label of its neighbour made every prediction wrong. The location matters.

That tells us colour can be read from this representation. We still have to test objects,
real photographs and broader vocabularies. We also do not know how the model uses the
colour signal when it reasons about an image.

## Why does better recall sometimes lower a score?

Imagine that the right intermediate is Argentina. If the readout ranks another option
above Argentina, it casts a vote for that other option even though it contains the
correct word. Our small text experiment did this more often after training. We therefore
track wrong votes and complete pairs alongside the number of correct words surfaced.

## Earlier design decisions

**Phase 2 candidate, December 12.** We use the model’s own translator at visits 44 and 45
and v8’s learned adjustment at 46. Each visit reads only its own active state. The model
also supplies earlier blocks at that position. Our earlier tests of simple blends gave little
benefit, so we leave those blocks unused. The paired training pilot did not beat the original
adjustment on unfamiliar families.

**Phase 2 averages five dataset scores.** Three score individual questions by voting.
Another groups questions in pairs and requires both to pass. The fifth gives the judge no
options. It scores each line separately and averages the share accepted. A weak visit can
cost points there even when it usually abstains in a vote.

**Why we chose three visits for Phase 2.** On the 96-input diagnostic, visits 5, 36,
46 and 47 passed 10 questions. Visits 44–46 passed 17, matching the six-visit entry.
Across the 174 held-out inputs, reducing six visits to three raised the share of lines
containing the exact target from 28.3% to 37.7%. The family average fell from 59.2% to
57.1%, and complete pairs fell from 8 to 7 out of 38. The open-ended judge may value
different things. These figures are local tradeoffs and cannot predict our board score.
