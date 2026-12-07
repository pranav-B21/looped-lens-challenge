# Findings

What we know, with the evidence for each claim. Newest at the top of each section.

## The model (Inkling 2 Mini)

- **Since 2026-12-01, NDIF runs backward passes for every account.** `.backward()` and `.grad` no longer need trusted access. Each account gets 120 minutes of model runtime per hour across all models: only running time counts, parallel requests each count, the budget refills continuously, an over-budget request is refused with a wait time, and a running one is never cut off. NDIF expects bugs and OOMs and asks for reports.
  - Source: NDIF's announcement to participants, relayed by the user on 2026-12-01. Not yet tested by us (Stage 0 of `agents/neuron-basis.md`).
  - Consequence: the J-, R- and J++ lenses, and the run-on lens's training, no longer need a rented GPU.
- **The J-lens pilot (2026-12-04; 24 WikiText prompts × 64 tokens, about 70 min of NDIF runtime; `idea/j-lens`, `research/jlens_eval.py`).** One readout, held-out families, read position, logit lens → J-lens:
  - **visits 32–35: 0.00–0.10 → 0.25–0.30.** It reads early pass 3, where the logit lens is blind;
  - **visits 37–42 stay ≈ 0 under both lenses** (partial sums of block 3 and the coda's first layer);
  - visits 43–47: small gains.
  - **Designs:** J 36, 43–47 gives 0.586 / 0.545 / 0.416 (logit 0.580 / 0.541 / 0.372). The leaders' visits under J give 0.31 held-out, against v8's 0.59. The best mix with v8 (greedy, optimistic) gives 0.626 / 0.823 / 0.557, against v8's 0.590 / 0.777 / 0.575.
  - Not enough to change the entry. Details are in `log-2026-12-01-claude-j-lens.md`.
- **Visits 37–42 stay blind when we read the mixed state each layer actually reads (2026-12-07; `idea/j-lens`, `research/mixed_state_eval.py`, local only).** A layer does not read its residual stream: the stream restarts at every 6-layer block, and the layer reads a learned softmax mix of the finished blocks and the current partial sum (`attention_input`). The final readout makes the same kind of mix (`final_input`). Rebuilt from the saved states, these were scored with the logit lens:
  - **the layer's own mix (M) at 37–41:** 0.01–0.05 held-out, 0.02–0.15 dev chat. At 42: 0.12 / 0.25;
  - **the final readout's mix (F) at 37–42:** ≈ 0. Late, F is about equal to the logit lens. At 43–47, M is worse.
  - **Reading:** at 37–41 the answer that a direct decoder can see lives in block 1, which is visit 36's state and already in v8. Block 2's new contribution is not answer-shaped under any linear readout tried (logit, J, M, F). This supports the 11-30 finding that the leaders' gain there comes from run-on lenses.
- **Jacobian rows through the loop run on NDIF (2026-12-04, J-lens Stage 0; `idea/j-lens`, `research/jlens_smoke.py`, log `log-2026-12-01-claude-j-lens.md`).**
  - `torch.autograd.grad` is refused on untrusted requests. What works is a zero `nn.Parameter` probe added to each visit's output, then a plain `.backward()`, then reading `probe.grad`.
  - About 0.61 s of runtime per backward of 512 token-rows, with 8.7 GB peak at 8 × 64 tokens. 8 × 128 runs out of memory on a two-GPU replica.
  - **The inputs of visits 6, 18 and 30 are one tensor** (the prelude's output), so a lens reading `layers[L].input` sees the same state at all three.
  - J at the output of visit 47 is near a scaled identity. Passes 1 and 2 have no diagonal structure.
- **One residual coordinate dominates the state (Goodfire, not yet measured by us).** `d_2027` holds about 46% of the squared norm on general text, spiking at the last core layer of passes 1–2 and flipping sign in pass 3.
  - Source: <https://www.goodfire.com/research/interpreting-inkling-2-mini>; summary in `methods.md`.

- **No single residual stream.** Layers sum into 6-layer *blocks*, and at layers 0, 6, 12 and 18 the finished block is frozen into `block_states`. Each sublayer's input is a learned-query softmax mix of the frozen blocks plus the active block. The output is `final_input(block_states, hidden) → norm → lm_head`, with logit softcap 30.
  - Source: `transformers/models/inkling2_loop/modeling_inkling2_loop.py`, `Inkling2LoopTextModel.forward`, `Inkling2LoopBlockAttentionResidual`.
- **Passes 2 and 3 restart from the prelude's state.** The previous pass reaches them only through four *messages* per layer (query, key, value, MoE), blended in by rank-64 tanh gates. Lens readouts therefore drop at the start of each pass and rise at its end.
  - Source: the same file, and <https://nnsight.net/blog/2026/11/20/opening-the-box-of-inkling-2-mini-using-nnsight-ndif/>.
- **A layer's call is `layer(hidden, block_states, [messages], ...)`,** so on NDIF `hidden, blocks = layer.inputs[0][:2]`. `layer.output` at visit v equals the input of visit v+1 within a pass. The probe checked this at 43 of 43 visits.
- **Some NDIF replicas split the model over two GPUs.** `block_states` and `hidden` can then be on different devices, so move tensors to one device before `torch.cat`.
  - Seen: a probe request failed with `Expected all tensors to be on the same device … cuda:1 … cuda:0`.
- **At the chat read position (`<|message_model|>`), the model's next token is `<|content_thinking|>`.** The `final_input`-mixed readout late in the network fills with that format prediction. On reasoning prompts the last visits show the topic (`arithmetic`, `week`) but not the answer.

## The rules (clarified by the organizers, 2026-11-24; see LENS_RULES.md)

- **One position per prompt:** every readout of a prompt at the same token.
- **One visit per readout:** no sums or differences across visits.
- **No prompt text** in building, filtering or ranking readouts.
- **Status of our designs:**
  - v1, v2 and v3 read visit 46 at the `?` and the rest at the read position, which **breaks the first rule**;
  - our first entry summed two positions, which breaks it too;
  - both scored entries were flagged (the email reached the user);
  - v4, on branch `idea/one-position`, reads every visit at the read position.
- **What the `?` findings below are now worth:** they still describe the model, but an entry may only use them by reading *all* its visits at the `?`.

## The scoring

- **Each scored dataset is one family** (`evaluator/evaluate.py`, `_questions`).
- **A question's readouts need distinct layer labels,** so there are at most 10 readouts, one per visit. Each can come from any computation at that visit, at any position.
- **Practice (10 questions) is a poor guide.** A lens at 0.90 on practice scored 0.660 on the hidden sets (see [leaderboard.md](leaderboard.md)).

## Lenses

Evidence for this section:
- data: `research/data/probe/`, from the full probe of the dev set (434 questions, 48 visits × 4 readouts × the last 12 positions);
- analysis: `research/analyze_probe.py`;
- an ad-hoc search over designs on 2026-11-24.

Pass rates are by exact match, over the mean of families.

- **The starter on our dev set (chat):** 0.550. By family: arith1 0.13, arith2 0.53, country 0.80, hop_country 0.90, instrument 0.63, shift1 0.07, shift2 0.33, sport 1.00. In plain format it scores 0.382.
- **The question's `?` is where calendar answers live.**
  - For "What is the day after Friday?", the read position (`<|message_model|>`) gives 0.03–0.10 under every readout.
  - At the `?` token, visits 45 and 46 give **1.00** under the active, mixed and MoE-input readouts alike.
  - The instruction that follows (" Answer in one word.") washes the answer out.
- **At the read position, choosing the readout or the visits does not help.** A greedy choice of up to 10 readouts at the read position scores 0.458 on held-out prompts, against 0.462 for the starter. The gain has to come from position.
- **The `final_input`-mixed readout is faithful but not better here.** Late in the network it fills with what the model will *write* next (`<|content_thinking|>`), which is no intermediate. Active-block and MoE-input readouts show more content.
- **Arithmetic intermediates are not readable** by any of the 4 readouts at any of the 12 positions. The best single config reaches 0.13 on arith1 (chat). This needs a trained lens or a different idea.
- **Two-hop country questions are easy** (0.90–1.00 at the read position). The intermediate, the country, shows up next to the answer.
- **Plain format:** the read position is the final `.`. The subject's last token and the `?` read much better.
- **Search over late visits (40–47), active lens:** visits 44, 45 and 47 at the read position plus 46 at the `?` maximize the worse of the two held-out halves. The halves score 0.676 and 0.727, all chat prompts 0.703, against 0.550 for the starter.
  - By family: shift1 1.00, instrument 0.79, country 0.93, hop_country 1.00, sport 1.00, arith2 0.47, shift2 0.30, arith1 0.13.
  - This is lens v1 (`submission/main.py`, branch `version1`).
- **Middle visits (30–42) do not help a read-the-page lens** (2026-11-30, `research/mid_lens.py`, log in `research/data/mid_lens.log`; one trained lens per visit, 2,071 training questions, read position). Pass rates, one readout alone, on held-out families / dev chat:
  - **the logit lens** reads almost nothing at 30–42 (0.00–0.26 held-out, mostly ≈ 0; 0.00–0.33 dev chat). Visits 37–39 and 42 are exactly 0. It only starts to read at 43 (0.34 / 0.41).
  - **the trained lens** learns the trained families (dev chat 0.66–0.82 at 32–42) but **not unseen ones** (held-out 0.03–0.12 at 30–42, against 0.20–0.27 at 43–47).
  - **Designs:** the leaders' set 34, 36, 38, 39, 40 scores held-out 0.24 (logit) / 0.14 (trained), against **0.56 for v8**. Adding trained 34, 36, 39 to the logit lens at 43–46 ties v8 on held-out (0.560) and adds dev chat 0.75 → 0.80.
  - A greedy search over (visit, lens) pairs finds nothing better than v8 on held-out families (best 0.52, against 0.56).
  - **Reading:** the leaders' advantage at 34–41 comes from their lens type (run-on: the model's own later layers run inside the readout, `agents/methods.md`), not from the visits. For a lens that decodes the state directly, the late visits 43–47 stay the right place.
- **A trained readout alone is weak on unseen families even late:** at 44 the trained lens scores held-out 0.23 against 0.46 for the logit lens, dev chat 0.89 against 0.52. It overfits the families it was trained on, which is why one trained vote among logit votes (v7, v8) works and a set of trained votes (v5) fails on A.
- **Reading every visit at the question's last `?` beats the read position for the hybrid design** (2026-12-01, `research/qmark_lens.py`, log `research/data/qmark_lens.log`; lenses at 43–47, both positions, two losses; designs = the logit lens at 36, 43–47 with at most one trained visit). Held-out families / dev chat / dev plain:
  - **logit lens only:** read position 0.580 / 0.541 / 0.372; **at the `?` 0.668 / 0.545 / 0.451.** Untrained, the `?` adds 0.09 on unseen families. By family: translate 0.08 → 0.41, compare 0.46 → 0.60, profession 0.80 → 1.00, colour 0.78 → 0.89, but **animal_class 0.78 → 0.44**.
  - **v8's design** (trained at 46, read position): 0.590 / 0.777 / 0.575.
  - **At the `?`, one trained readout** at 47: 0.639 / 0.714 / 0.642; at 46: 0.609 / 0.724 / 0.644; at 44: 0.593 / 0.772 / 0.690. Every trained visit lowers held-out against the `?` logit-only design (mainly compare: 0.60 → 0.06–0.56) and raises dev.
  - **The loss against the wrong options** helps a trained readout alone (`?`, 44 alone, held-out 0.317 → 0.443) but not inside the hybrid (within ±0.02, except held-out at 44, −0.02).
  - A trained readout alone stays weak on unseen families at either position (0.14–0.44), which is why v5 (one trained readout at the `?`) lost A and C.
