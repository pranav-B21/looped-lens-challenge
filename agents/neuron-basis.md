# Neuron-basis research: Jacobian lenses (J, R, J++) and Goodfire's leads

A research plan written on 2026-12-01. Nothing here is built yet. It covers rebuilding
Anthropic's J-lens, the R-lens and the J++ lens on Inkling 2 Mini, and following Goodfire's
report into the neuron basis (single residual coordinates and MoE expert neurons). The
plain-language version is section 10 of `agents/research.md`. Run-on lenses stay in
`agents/run-on-lens.md`; this plan does not depend on them.

## 1. Why now

- **NDIF now allows backward passes for every account** (announcement relayed by the user,
  2026-12-01; recorded in `findings.md`). `.backward()` and `.grad` no longer need trusted
  access. The cost is a runtime budget: **120 minutes of model runtime per hour per account**,
  across all models. Only running time counts, not queue time; parallel requests each count; the
  budget refills continuously; an over-budget request is refused with a wait time, and a running
  one is never cut off. NDIF expects bugs and OOMs and asks for reports.
- **Every lens in this plan needs backward passes to fit.** Until 2026-12-01 that meant a rented
  GPU. Now it runs on NDIF.
- **These lenses target our weak spots.** The R-lens and J++ papers score on multihop,
  multilingual, typo, association and poetry items adapted from WorkspaceBench, the benchmark
  this challenge is modelled on. They claim the biggest gains at early and middle layers, which
  for us are visits 30–42, a measured dead end for read-the-page lenses
  (`log-2026-11-30-claude-mid-visits.md`), and on families like those in Dataset D (ours 0.26).

## 2. The sources

All read on 2026-12-01, through fetched copies of the pages. Items marked **unverified** could
not be read in full and must be checked against the code before use.

### 2.1 J-lens (Anthropic)

- **Source:** Gurnee et al. 2026, "Verbalizable Representations Form a Global Workspace in
  Language Models", <https://arxiv.org/abs/2607.15495>, also
  <https://transformer-circuits.pub/2026/workspace/index.html>. Summary:
  <https://huggingface.co/blog/dlouapre/j-space>.
- **Code:** <https://github.com/anthropics/jacobian-lens> (Apache 2.0 per the HF blog; repo not
  yet read). **Lenses for open models:** <https://huggingface.co/neuronpedia/jacobian-lens>.
  Explorer: <https://www.neuronpedia.org/jlens>.
- **Definition:** `J_ℓ = E_{prompt, t, t'≥t} [∂h_{L,t'} / ∂h_{ℓ,t}]`, a d×d matrix per layer,
  the Jacobian of later final-layer residuals with respect to the residual at layer ℓ, averaged
  over prompts, source positions and later positions (mean by default; median also tested).
  Readout: `softmax(W_U · norm(J_ℓ h_ℓ))`. The rows of `W_U·J_ℓ` are per-token "J-lens vectors".
- **Target layer: unverified.** The main text says final layer L; the appendix text says the
  default target is the penultimate layer, while its pseudocode says final.
- **Fit data:** default 1,000 sequences × 128 tokens; "beats the logit lens and tuned lens
  baselines with as few as 10 prompts"; about 100 generic contexts give most of the gain.
  Optional filters: drop outlier-norm positions, the first few tokens, and outlier-Jacobian
  prompts.
- **Fit cost:** a forward pass, then one backward pass per output dimension (autodiff).
- **Results:** beats the logit and tuned lens on every prompt distribution (pass@k, figure only);
  ablating J directions roughly doubles output KL against logit- or tuned-lens directions on
  multihop. Its next-token KL is the worst of the three, by design: it is not trying to predict
  the next token.
- **"J-space":** sparse non-negative combinations of ≤ 25 J-lens vectors; the "workspace"
  occupies roughly the middle of the network (about 38–92 on a 0–100 depth scale).
- **Neuron-level material in the paper:** MLP neurons' weights projected through the lens
  (A.24.3), MLP-neuron alignment with J-lens vectors (A.19.1), "broadcast heads" that move J-space
  content across positions (§4.3.2).

### 2.2 R-lens (Blank, Bhatia & Nanda)

- **Source:** "R-lens: Making J-lens More Faithful on Early Layers", LessWrong, 2026-08-05,
  <https://www.lesswrong.com/posts/nv8oedrnLXKRzNEL9/r-lens-making-j-lens-more-faithful-on-early-layers>.
- **Lenses:** <https://huggingface.co/camilablank/workspace-lenses> (R- and J-lenses). No code
  repository is linked.
- **Idea:** gradient errors accumulate over many layers, so early-layer J-lens readouts are noisy.
  The R-lens is the J-lens fit "exactly as before but with LRP rules installed in the backward
  pass", following Relevance Patching (RelP), so what is averaged is a relevance coefficient,
  not a raw gradient.
- **Rules:**
  - residual-stream RMSNorm: replace the forward with a copy whose normalisation factor is
    detached (LN rule);
  - gated MLP: the SiLU's backward becomes `sigmoid(z)` (identity rule), and relevance is split
    evenly between gate and up paths (half rule). The exact formula rendered garbled in our copy:
    **unverified**;
  - unchanged: linear layers, attention, q/k norms;
  - MoE: the rules inside every routed expert, routing weights frozen, the shared expert's output
    scaled by a constant (swept); DeepSeek's mHC mixing coefficients frozen.
- **Results:** beats the J-lens on pass@10 averaged over the first half of layers and over all
  layers, for every model except the smallest dense and MoE ones; the advantage grows with size
  and is largest on DeepSeek-V4-Flash (MoE). Surfaces concepts much earlier (e.g. "Japan" at
  layer 2 against 14). Its directions ablate with larger accuracy loss than J- or logit-lens
  directions. Numbers are in figures only.

### 2.3 J++ lens (Ayonrinde & Lindsey)

- **Source:** "J++ Lens: Jacobian Filtering Enables More Faithful Workspace Lenses", LessWrong,
  2026-10-08, <https://www.lesswrong.com/posts/nc9dHfcB22JdMzGbr> (read through
  <https://www.greaterwrong.com/posts/nc9dHfcB22JdMzGbr/j-lens-jacobian-filtering-enables-more-faithful-workspace>).
- **Code:** <https://github.com/safety-research/jpp_lens> (licence not checked; the model card's
  example points to `github.com/koayon/jpp_lens`). **Lenses:**
  <https://huggingface.co/koayon/jpp-lenses>, Apache 2.0, `torch.save` dicts with
  `parameters["jacobians"] = {layer: Tensor[d, d]}` and a `config` (`lrp_mode: "rlens"`).
- **Three changes to the J-lens:**
  1. **Jacobian filtering.** Per layer, k-means with E = 8 clusters on unit-normalised, centred,
     PCA-64 activations (fit on 1,000 WikiText records). One LRP Jacobian per cluster from that
     cluster's source positions; a cluster with fewer than 50 positions falls back to the pooled
     Jacobian. The 8 "expert" Jacobians are combined into **one** map per layer with signed weights
     of unit L2 norm, learned on a small dev set (disjoint from evaluation) to maximise a
     surrogate of recall@10 (Adam, lr 0.05: from a summary, **unverified**). The weights mostly
     decide which clusters get zero or negative weight.
  2. **LRP backward pass**, the R-lens rules.
  3. **Readout filtering:** rank only tokens containing a letter or digit.
- **The combination formula (eqs. 2a–2c) could not be loaded: unverified.** Our reconstruction
  is `J̃_ℓ = Σ_k w_k J_ℓ^(k)`; check the normalisation in the code before relying on it.
- **Fit data:** the first 64 WikiText-103 train records of ≥ 600 characters, truncated to 128
  tokens; the first 16 positions and the last are dropped, leaving 7,104 source positions. About
  9 H200-hours for Qwen3.6-27B.
- **Results, recall@10 of the intermediate at any of 7 equally spaced layers, Qwen3.6-27B:**

  | Lens | Multihop | Multilingual | Typo | Association | Poetry | Macro |
  |---|---|---|---|---|---|---|
  | J++ | 67.3 | 74.6 | 91.7 | 37.3 | 4.9 | 55.2 |
  | R-lens | 59.2 | 47.4 | 66.7 | 12.7 | 2.5 | 37.7 |
  | J-lens | 56.1 | 47.4 | 60.4 | 10.8 | 3.7 | 35.7 |

  Ablations on the same model: without Jacobian filtering 43.5, without LRP 48.6, without readout
  filtering 52.3. Across six models J++ has a median macro recall@10 of 55.1. Intermediate-swap
  top-1: J++ 59.7%, R-lens 50.7%, J-lens 49.3%. No logit- or tuned-lens numbers are given.
- **Limits stated:** single tokens only; tokeniser-dependent (numbers split into digits defeated
  their arithmetic eval); poetry stays hard for every lens; no looped models tested.

### 2.4 Goodfire, "Interpreting Inkling 2 Mini"

- **Source:** Lee, Krishnamurthy, Merullo, Balsam, Lubana, 2026-11-20,
  <https://www.goodfire.com/research/interpreting-inkling-2-mini>. Summary in `methods.md`. No
  code or weights released.
- **What we take from it:**
  - The logit lens works only at the ends of each loop pass (visits 17, 29, 41); a tuned lens
    (trained on 23,750 FineWeb documents) and a coda lens "work very well", judged by recovering
    the model's *final* token in the top 50.
  - **Coordinate `d_2027`** (of 2304) holds about 46% of the state's squared norm on average
    (RMS-normalised value +32.4). It spikes positive at layer 18 (1-indexed) in loops 1 and 2 and
    negative in loop 3. Their hypothesis: it tags Block 3 so the next loop reads it.
  - Cross-loop readers at the first layer of Block 3 in loop 2 draw 6–19% of their signal from
    `d_2027`; the top 5 coordinates give 30–62%.
  - Strong MoE "writers" sit at the last layer of each block, most of all layer 18.
  - They list the J-lens on looped models as future work. Nobody has published one.

## 3. Adapting the lenses to Inkling

- **The source state `h_ℓ`:** the layer output at visit v, `layers[L].output` inside
  `tracer.iter[pass]` (the partial block residual). It is the state our lenses read today
  (`submission/lenses.py`, `visit_address`), so a J-lens is a drop-in replacement for the logit
  lens there.
- **The target `h_L`:** the output of `final_input(block_states, hidden)`, before the final norm.
  It is the one place where every path joins. Check the paper's final-vs-penultimate question in
  `anthropics/jacobian-lens` first; the analogue of "penultimate" here would be the input of the
  last coda layer.
- **What autograd covers:** a nudge at visit v reaches the target through the running block sum,
  later `block_states`, the block-attention-residual mixes, and the cross-pass messages of later
  passes. Taking the gradient of the real forward pass covers all of these, so nothing has to be
  modelled by hand.
- **Readout:** `lm_head(norm(J_v h))` with the model's own norm and head (logit softcap 30), then
  our junk filter, then top 10. For J++ also its letter/digit filter, the same for every prompt.
- **LRP rules (R-lens, J++), mapped to Inkling's parts:**

  | Part | Rule |
  |---|---|
  | RMSNorms on the residual path | detach the normalisation factor |
  | Expert SwiGLU MLPs | identity rule on the SiLU, half rule between gate and up |
  | MoE router weights | frozen (detached) |
  | Block-attention-residual softmax mix weights | frozen, like DeepSeek's mHC coefficients |
  | Cross-pass message tanh gates | frozen |
  | Attention, linear layers, q/k norms | unchanged |

  The last two rows are our own choices: no paper covers a looped model. Test each by its effect
  on dev recall.
- **Reuse, don't rewrite:** take the fit loop and the LRP rules from `anthropics/jacobian-lens`
  and `safety-research/jpp_lens`, and adapt only the hooks to nnsight on NDIF.

## 4. Computing J on NDIF

- **One backward per output coordinate gives every source position.** Causality means the
  gradient of `Σ_{t'} h_{L,t'}[i]` with respect to `h_{ℓ,t}` is already `Σ_{t'≥t} ∂h_{L,t'}[i]/∂h_{ℓ,t}`.
  Summing over the batch gives the prompt average too.
- **And every visit at once,** if the gradients at all wanted visits are taken in the same
  backward pass.
- **The full matrix needs d = 2304 backward passes per batch.** Batch them through vector-Jacobian
  products (several output coordinates per pass with `is_grads_batched`-style batching if nnsight
  allows it remotely).
- **If Stage 0 shows this exceeds the runtime budget,** estimate a rank-k approximation from k
  random probe directions (k = 256–512), 5–9× cheaper.
- **Keep everything on NDIF:** accumulate `J_v` there and save one 2304×2304 matrix per visit
  (about 10 MB in bf16, 21 MB in fp32). Never save per-token gradients.
- **Fit data:** 64–1,000 generic 128-token contexts (WikiText-style), first 16 positions dropped,
  plus our own chat-format prompts so the chat template's states are in the average. Generic text
  carries no answers, which keeps the lens clear of the "answer table" rule.

## 5. Stages

Each stage has an exit test. Record every measurement in `findings.md`.

**Stage 0: NDIF gradient smoke test (half a day).**
- A backward from `final_input`'s output to one visit's output inside `tracer.iter[2]`, on 2–4
  prompts.
- Check that the gradients are non-zero and finite; that the gradient lands on the right pass of
  the looped layer; peak memory (report any OOM to NDIF, as they asked); and runtime per backward
  against the 120 min/hour budget.
- Sanity: J at visit 47 should be close to a scaled identity, since only the final block mix lies
  between it and the target.
- **Exit:** a measured cost per backward, and a decision between the full and low-rank J.

**Stage 1: J-lens at all 48 visits.**
- Fit as in section 4.
- Score per visit and per family on our dev set (434 questions under `research/data/`, with
  `research/score.py` and `research/eval_designs.py`):
  - recall@10 of the intermediate at each visit;
  - the vote pass rate of the best ≤ 10 visits at one position, at the read position and at the
    last `?`.
- Baselines: the logit lens and v8 (0.586 on the board).
- **Exit:** beats v8 on held-out families, above all at visits 30–42. If it does, it can become a
  Phase 1 entry (Stage 5).

**Stage 2: R-lens.**
- The same fit with the LRP rules of section 3, written as value-preserving rewrites: detached
  norm factors and `x * (f(x)/x).detach()`-style substitutions, reached through nnsight's
  `.source`.
- If that does not work remotely, validate the rules locally on the coda first: the six coda
  layers are about 13 GB in bf16, which fits in the Mac's 48 GB.
- **Exit:** higher dev recall than the J-lens, expected mostly at early and middle visits.

**Stage 3: J++.**
- Per visit: k-means (E = 8) on unit-normalised PCA-64 states, one R-lens Jacobian per cluster
  (pooled fallback below 50 positions), and 8 signed unit-norm weights fit on a dev split that
  holds out whole families. Readout filtering to letter/digit tokens.
- Inference cost equals the J-lens: still one matrix per visit.
- **Exit:** higher held-out-family recall than the R-lens.

**Stage 4: the neuron basis (Goodfire's leads).** Research first; it feeds the entry only through
lens changes like (a).
- **(a) `d_2027`.** Its value per visit on our prompts, and the effect of zeroing or clipping it
  before the norm, in the logit lens and the J-lens.
- **(b) Which coordinates carry intermediates.** Per family, each coordinate's contribution to the
  J-lens score of the right option against its rivals.
- **(c) Expert neurons through the lens** (as in the J-lens paper's A.24.3). Project MoE expert
  down-projection columns through `W_U·J_v` and find the experts whose neurons write the option
  tokens of each family.
- **(d) Goodfire's writer/reader analysis,** from the local quantized weights
  (`~/.cache/huggingface/hub/models--thinkingmachines--inkling-2-mini`), dequantized one layer at
  a time on the Mac. No NDIF time needed.

**Stage 5: into the entry.**
- The best lens per visit, ≤ 10 visits, one position per prompt.
- Publish the matrices to the HF Hub and fetch them once per request. Ten full matrices are about
  100 MB in bf16, so prefer a low-rank form (rank 256: about 2.4 MB per visit).
- Run `--local`, our own questions, a batch size below 10, the four-dataset time budget, and the
  `LENS_RULES.md` checklist. Submit only with the user's OK.

## 6. The rules, lens by lens

- **J-lens, R-lens, J++:** each is one fixed linear map applied to one state, at one visit and one
  position, the same for every prompt. That is the same category as a tuned lens, which the rules
  allow.
- **J++'s weighted combination is still one map per visit.** Choosing a cluster's Jacobian per
  prompt from that visit's own state also reads as allowed (a lens may be any function of the
  state), but it is new: ask on Discord before using it.
- **Fit data:** generic text and our own prompts. The J++ weights are fit on our own dev
  prompts, not on answers. WorkspaceBench data stays pending the organizers' answer.
- **Readout filtering** keeps tokens by their own characters, the same for every prompt: allowed.
- **`d_2027` changes** apply the same fixed edit to every prompt: a property of the lens.

## 7. Compute and time

- **Budget:** 120 minutes of NDIF model runtime per hour. Stage 0 replaces every estimate below
  with a measurement.
- **Deadlines:** Phase 1 closes 2026-12-04 23:59 AoE, and the last submission counts. Only Stage 1
  can realistically reach a Phase 1 entry. Stages 2–4 aim at Phase 2 (announced 2026-12-07).
- **Order of work:** Stage 0 → Stage 1 → (Stage 4a in parallel, it is cheap) → Stage 2 → Stage 3
  → Stage 4b–d.

## 8. Open questions

- The J-lens target: final layer or penultimate (section 2.1)?
- The J++ combination equations (section 2.3).
- Do gradients flow correctly through a looped layer's `tracer.iter` on NDIF, and what is the
  memory ceiling for a backward through 48 visits?
- Is the frozen-gate choice for cross-pass messages right, or should relevance flow through the
  gates?
- Can our 2304×2304 matrices travel to NDIF reliably per request, or must we go low-rank?

## 9. Worktrees and branches

Each lens family has its own worktree and branch, all created on 2026-12-01 from
`idea/neuron-basis` (this plan). Work on a family happens only in its worktree, and is committed
to its branch.

| Family | Stages | Branch | Worktree |
|---|---|---|---|
| Shared plan and notes | — | `idea/neuron-basis` | `.claude/worktrees/neuron-basis` |
| J-lens, with the NDIF gradient smoke test | 0, 1 | `idea/j-lens` | `.claude/worktrees/j-lens` |
| R-lens | 2 | `idea/r-lens` | `.claude/worktrees/r-lens` |
| J++ lens | 3 | `idea/jpp-lens` | `.claude/worktrees/jpp-lens` |
| Neuron basis (Goodfire's leads) | 4 | `idea/neuron-goodfire` | `.claude/worktrees/neuron-goodfire` |

**How to work across them:**
- **One agent per worktree at a time.** Two agents in one worktree overwrite each other's files.
- **Inside a worktree, branch further for sub-ideas.** Name them `idea/<family>/<idea>`, for
  example `idea/j-lens/low-rank`. Merge back into the family branch when one wins.
- **The lenses build on each other.** The R-lens reuses the J-lens fit with different backward
  rules, and J++ reuses the R-lens. When the J-lens fit code lands on `idea/j-lens`, merge it into
  `idea/r-lens`; do the same from `idea/r-lens` into `idea/jpp-lens`.
- **Shared notes change on `idea/neuron-basis` only.** That covers this file, `research.md`
  section 10, `findings.md` and `methods.md`. Merge it into the family branches. Each family keeps
  its own `agents/log-YYYY-MM-DD-claude-<family>.md`, which avoids conflicts.
- **The Python environment lives in the main checkout.** In a worktree, run
  `../../../.venv/bin/python` (or symlink `.venv` into the worktree; it is gitignored).
- **Nothing reaches `submission/` until Stage 5,** and only from the winning branch, after the
  `LENS_RULES.md` checklist.
