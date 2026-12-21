# Phase 2 technical notes

## Status on December 21

[Candidate v3](experiments/round-6.md) stacks the running state and all supplied
blocks at visits 24, 36 and 46. Each row is normalized separately. The resulting
feature widths are 6,912, 6,912 and 11,520. A separate affine projection and
ReLU cutoff per visit use a shared five-row output matrix. One request-local
cache holds only static weights. See the [local checks](logs/log-2026-12-21-round-6.md).

## Status on December 18

The public best is photo v1 at 0.4000. [Candidate v2](experiments/round-5.md)
keeps its visit-46 correction and adds one at visit 24. Its two fixed parameter
sets are cached independently. The new checkpoint is local pending publication. See [replay requirements](experiments/evaluation.md).

## Current control

`b668c03` uses `lenses.logit_lens` on h at visits 24, 36 and 43–47.
The single fixed filter excludes 5,751 tokens and padding. Use the [rules](../../LENS_RULES.md)
and the [evaluation protocol](experiments/evaluation.md) for changes.

The visual collector follows `runner.lens.visit_address` and reads layer inputs through
`tracer.iter[run]`. The processor identifies image positions. At each visit the offline
cache holds a tensor shaped [sampled positions, 1 + saved blocks, 2304]. Row zero on the
second axis is h. Row one is the first saved block. There are two saved blocks at visits
12, 24 and 36, three at 42 and four at 43–47. A later visit can therefore expose
a different number of features. Each prediction uses one position at one visit.

The local projection uses the cached public checkpoint in `research/data/unembed.safetensors`
for research only. It normalizes in float32 and rounds the normalized vectors and scores
to bfloat16. Near ties may differ from NDIF. At visit 44 the mean overlap of the raw top
ten with the remote head was 99.3% over 148 positions. No model weights enter the submission.

## Phase 2 entry on 2026-12-12

The merged runner at `59aa1a3` calls `lenses.hybrid_lens(model, h, block_states, layer)`
after the forward pass and input cleanup. The manifest fixes visits 44, 45 and 46.
Only 46 uses the published v8 adapter. The other calls use the logit lens. All three
use the static filter verified by `research/phase2_filter.py`. See the
[Phase 2 checks](logs/log-2026-12-12-phase2.md) and [rules](../../LENS_RULES.md).
