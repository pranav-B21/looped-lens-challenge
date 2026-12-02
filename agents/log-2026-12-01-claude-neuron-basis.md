# 2026-12-01, Claude: the neuron-basis research plan

## What was done

- **Read the sources** (through fetched copies of the pages):
  - the J-lens paper, arXiv 2607.15495, and the HF blog summary;
  - the R-lens post (Blank, Bhatia & Nanda, LessWrong 2026-08-05);
  - the J++ post (Ayonrinde & Lindsey, LessWrong 2026-10-08) and its model card;
  - Goodfire's "Interpreting Inkling 2 Mini" (2026-11-20).
- **Recorded the NDIF change** the user relayed: backward passes for every account, with 120
  minutes of model runtime per hour (`findings.md`).
- **Wrote the plan** in `agents/neuron-basis.md`: sources and formulas, how to adapt each lens to
  Inkling's looped blocks, how to compute J on NDIF, Stages 0–5 with exit tests, the rules lens by
  lens, compute and deadlines, and open questions.
- **Plain-language version:** `research.md` section 10, a section 9 Q&A on the three lenses,
  pointers in sections 4 and 6, and an update to the 12-01 top-50 Q&A (no GPU rental needed now).
- **Brought in** the Goodfire section of `methods.md` and the top-50 Q&A from `notes/other-teams`
  (cherry-picks of 1daf692 and cf763e0).
- **Set up a worktree and branch per lens family** (`neuron-basis.md` section 9).
- `agents/run-on-lens.md` is untracked in the main checkout and belongs to another session, so it
  was not changed. Its blocker 4.1 (no backward on NDIF) is now lifted; whoever owns it should
  note that.

## Unverified, to check against the code

- The J-lens target layer (final or penultimate).
- J++'s combination equations (2a–2c).
- The R-lens SwiGLU rule's exact formula.

## Next

- **Stage 0** on `idea/j-lens`: the NDIF gradient smoke test through `tracer.iter`, with memory and
  runtime measured.
- **Stage 4a** on `idea/neuron-goodfire`: `d_2027` on our prompts. It is cheap and needs no
  gradients.
- Nothing was submitted, and `submission/` is unchanged.
