# Findings

What we know, with the evidence for each claim. Newest at the top of each section.

## The model (Inkling 2 Mini)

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
  - **Reading:** the leaders' advantage at 34–41 comes from their lens type (run-on: the model's own later layers run inside the readout, `agents/phase-1/methods.md`), not from the visits. For a lens that decodes the state directly, the late visits 43–47 stay the right place.
- **A trained readout alone is weak on unseen families even late:** at 44 the trained lens scores held-out 0.23 against 0.46 for the logit lens, dev chat 0.89 against 0.52. It overfits the families it was trained on, which is why one trained vote among logit votes (v7, v8) works and a set of trained votes (v5) fails on A.
- **Reading every visit at the question's last `?` beats the read position for the hybrid design** (2026-12-01, `research/qmark_lens.py`, log `research/data/qmark_lens.log`; lenses at 43–47, both positions, two losses; designs = the logit lens at 36, 43–47 with at most one trained visit). Held-out families / dev chat / dev plain:
  - **logit lens only:** read position 0.580 / 0.541 / 0.372; **at the `?` 0.668 / 0.545 / 0.451.** Untrained, the `?` adds 0.09 on unseen families. By family: translate 0.08 → 0.41, compare 0.46 → 0.60, profession 0.80 → 1.00, colour 0.78 → 0.89, but **animal_class 0.78 → 0.44**.
  - **v8's design** (trained at 46, read position): 0.590 / 0.777 / 0.575.
  - **At the `?`, one trained readout** at 47: 0.639 / 0.714 / 0.642; at 46: 0.609 / 0.724 / 0.644; at 44: 0.593 / 0.772 / 0.690. Every trained visit lowers held-out against the `?` logit-only design (mainly compare: 0.60 → 0.06–0.56) and raises dev.
  - **The loss against the wrong options** helps a trained readout alone (`?`, 44 alone, held-out 0.317 → 0.443) but not inside the hybrid (within ±0.02, except held-out at 44, −0.02).
  - A trained readout alone stays weak on unseen families at either position (0.14–0.44), which is why v5 (one trained readout at the `?`) lost A and C.
- **The swap-trained coda lens (2026-12-01, trained on NDIF; `research/ndif_coda_train.py`, `ndif_coda_eval.py`, `coda_report.py`, `coda_designs.py`; results in `research/data/coda_eval/`).** Visits 44 and 46, 800 steps at batch 16, read at the last `?`. Held-out families (174) / dev chat / dev plain; v8 = 0.590 / 0.777 / 0.575:
  - **coda lens alone:** 44: 0.587 / **0.914 / 0.895**; 46: 0.648 / 0.887 / 0.868. A large gain on familiar kinds and none on unseen families.
  - **plain logit lens at the `?`, alone:** 46: **0.708** / 0.590 / 0.478; 45: 0.553; 44: 0.477; 43: 0.405; 42: 0.000; 47: 0.315; 36: 0.289.
  - **Adding readouts lowers the mean:** coda lenses and logit lenses split the vote. Coda 44 + coda 46: 0.582 / 0.840 / 0.825.
  - **Fusing the two lenses at visit 46 into one readout** (reciprocal-rank fusion of the coda lens's and the logit lens's top ten, with the logit lens weighted w; the same rule for every prompt; allowed as an ensemble on one visit and position):
    - w = 0.5: 0.658 / 0.870 / 0.868;
    - w = 1: 0.676 / 0.804 / 0.849;
    - **w = 2: 0.754 / 0.770 / 0.777.**
    - Chosen among 3 weights on the held-out set, so it is slightly optimistic.
  - **Swap audit** (donor / host, unrelated-family donors):
    - dev: v44 0.75 / 0.10, v46 0.79 / 0.04;
    - held-out: v44 0.31 / 0.10, v46 0.51 / 0.06.
    - The host rate stays low, so the lens does not re-answer the prompt. On unseen families it often names neither.

## 12-04: which of our question families behave like the hidden datasets (leaderboard proxy)

**Method:** nine past entries (the starter, the Cursor entry, v2 and v4–v9), each run as submitted on our 13 families (608 questions). For each family, the correlation across versions between its pass rate and each dataset's leaderboard score. Code: `research/proxy/run_versions.sh`, `research/proxy/fit.py`; output in `research/data/proxy/fit-9.txt`.

- **B has a stand-in.** `sport` (r +0.92, rho +0.90, and about as hard: gap 0.08) and `shift1` (r +0.91, rho +0.94) track B. B behaves like the practice set's kind of question.
- **Nothing we have tracks A.** The best are `animal_class` and `color` at r +0.50, which is no evidence with nine versions.
- **C has at most a weak stand-in.** `color` (r +0.71) and `animal_class` (+0.67) correlate on raw scores, but not on ranks (rho +0.27, +0.33), so one version (v5) drives them.
- **A and C fall wherever our trained families rise.**
  - Every dev family, i.e. the practice kind, which our lenses are trained on, correlates negatively with A and C. `instrument` vs C is r −0.93; `sport` vs A is r −0.86.
  - So our trained lenses learn something that costs A and C. Our offline sets are mostly B-like, which is why they predicted v9's B (0.90) but not its A or C.
- **D:** only three versions were scored on it, too few to correlate.
- **The official starter loses readouts over several requests** (an unbound `nnsight.save(best)`; it kept 50 of 145 here). For this measurement the copies of the starter and the Cursor entry were run with one request per set and the save bound. The lens is unchanged.

**12-07, a second round of candidates** (`research/proxy/make_candidates.py`; fit in `research/data/proxy/fit-candidates.txt`):
- **The families:** 11 from the broad training set (v8 and v9 trained on them), and 7 new forms of the capital facts: cloze, instruction after the `?`, foreign-language, few-shot list, story with a distractor, multiple choice, and a two-step with an unwritten country. 20–40 questions each.
- **A: still no stand-in.** The best is r +0.50 (`animal_class`, `color`). Among about 30 families and nine versions, |r| near 0.5 can arise by chance.
- **B: more stand-ins.** `hop_capital` (r +0.92) joins `sport` and `shift1`.
- **C: only leads.**
  - `fewshot` (r +0.75, rho +0.49) and `cloze` (r +0.71, rho +0.43) are completion forms with no question. Their correlations rest on v5, which scores 0.00 and 0.04 on them.
  - The pattern: C behaves like prompts where a trained answer lens breaks and the plain logit lens works.
  - `hop_color`'s +0.81 rests on one question; ignore it.
- **D:** no family shows D's pattern (v7 0.23, v8 0.26, v9 0.09).
- **Conclusion:** varying content and question form does not reproduce A. A probably differs in something we have not varied, such as the prompt wrapper (system prompt, effort level, a started reply) or the kind of task.

## 12-12 review of the Phase 1 proxy and visit 47

- The December 4 snapshot includes a starter run on D (0.25). That brings D to four measured versions. The proxy now excludes the two historical two-position entries and the 300 training rows by default. All 300 had exact training-input matches.
- Across seven remaining versions, sport tracks B (Pearson 0.98, range 0.96–0.99 when omitting one version). The few-shot family on C falls from 0.77 to as low as −0.61. The few-shot result is too unstable to use for selection.
- The v8 replay without visit 47 gained nine passes out of 434 development questions and lost none. All 174 held-out and 173 new-form outcomes stayed the same. See [the review](logs/log-2026-12-12-review.md) for the table and commands.
- On 48 fresh plain/chat pairs (96 inputs), both visit sets passed the same 17 inputs and zero pairs. The exact target was absent from all six readouts on 74 of 79 failures. Improving target coverage takes priority over further vote tuning.

## 12-12 paired training at visit 46

The [three-seed comparison](logs/log-2026-12-12-paired.md) found no reliable gain from putting
75% weight on the higher loss in each pair. Compared with equal weighting, the change in
development pairs passing was +7, 0 and −1. All fits passed 8/38 held-out pairs. The
held-out family mean was 57.48% with equal weighting and 57.53% with harder-format
weighting, below the locally reconstructed v8 adapter at 59.43%. Keep the original adapter.
The paired runs also used fewer updates and less total weight on plain inputs than v8.
