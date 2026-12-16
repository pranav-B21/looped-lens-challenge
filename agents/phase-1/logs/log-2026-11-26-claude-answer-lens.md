# 2026-11-26/27, Claude (session "looped-lense-challenge-planning"): the answer lens

Branch `idea/answer-lens`, started from the compliant v4 (`idea/one-position`, da67f01). Times are UTC.

## Done

- **19:36 Leaderboard check.**
  - The top score is 0.990, the 10th team is at 0.906, and the median team at 0.769.
  - The official starter baseline is unchanged at 0.662, so the evaluation did not change.
  - Our v2 (0.712) shows `flagged: true`. v4 (0.666) is not flagged.
  - The conclusion, in agreement with the "looped-lense research" session: top teams improved their *lens*, not their visits.
- **Trained lenses are allowed.** LENS_RULES.md permits "trained weights fitted on our own prompts, with no answer tables".
- **The unembedding** (`research/fetch_unembed.py`): `model.llm.unembed.weight` [201024, 2304] bf16 and `model.llm.norm.weight`, fetched by HTTP range request from the public checkpoint (12 s, 0.93 GB). The local head reproduces NDIF's logit lens top 10 **exactly**, checked on 2 questions at visit 44.
- **Training questions** (`research/make_train_questions.py`): 1,518 questions in 8 families, chat format (about 25% also plain).
  - New entities and new phrasings; 0 dev prompts. 16 clashes with dev were dropped.
  - Calendar facts repeat (7 days, 12 months), so dev is only partly independent for shift1 and shift2.
- **State collection** (`research/collect_states.py`): visits 30–47 at the read position and at the `?`, in bf16, 40 questions per request. A compliant lens later uses one of the two positions for *all* its visits.
- **The trainer** (`research/answer_lens.py`, 43937a8):
  - the map: `h + (h U) V^T + b` per visit (rank 64, starting as the plain logit lens), then the model's own RMS norm and unembedding;
  - the loss: the log-probability of any single-token form of the intermediate;
  - visits are chosen on held-out *training* questions and reported on dev.
- **Small test** (240 training and 40 dev questions, 3 families, 5 epochs, 24 s on MPS): the trained lens beats the logit lens at almost every visit.
  - Single-readout hit rates on dev: v36 0.77 vs 0.62; v40 0.43 vs 0.00; v44 0.88 vs 0.80; v46 0.85 vs 0.70.
  - Small sample only; not a result.
- **Judge:** `research/judge_score.py --provider xai --model <grok model>` sends the official judge prompts to Grok. It needs `XAI_API_KEY` in `.env`, which is not there yet. The user has no OpenAI access.
- **HF token:** the user's `looped-lense-2` token can write (`repo.write`) under `pranavbelligundu`, enough to publish lens weights.

## Incidents

- **20:02 Data loss, recovered.** The checkout was switched to `main` in GitHub Desktop. `main`'s `.gitignore` doesn't ignore `research/data/`, so Desktop stashed all 118 data files as "!!GitHub_Desktop<main>", and the folder vanished mid-collection.
  - Restored with `git archive stash@{0} research/data | tar -x`. The stash is left in place.
  - `research/data/` is now in `.git/info/exclude`, so it is ignored on every branch.
- **20:15–01:28 The collection hung.** All 4 collectors sat on NDIF requests that never answered, for more than 5 hours. At 00:31 I misreported it as about a third done: those were old batch counts, not live progress.
  - Fixed: each request now times out (`--timeout`, 600 s here) and is sent again, and the script ends with `os._exit(0)`.
  - Restarted at 01:30. The 13 training and 5 dev batches already collected are kept.
  - The fix is committed as 06a0516. Committing does not change the file the running collectors read.
- **The other session's commits on this branch:** ed572e4 (agents/phase-1/research.md, technical-notes.md) and 5c9c7ee (a `CLAUDE.md` addition pointing agents to the notes). The user has been told about the `CLAUDE.md` change, and it is the user's call.

## Now (01:30)

- **Collection** is running: 13/38 training and 5/11 dev batches.
- **The user's instruction:** don't train until every batch is in.

## Next

1. **Train on all 8 families**, at the read position and at the `?`. Choose visits on held-out training questions; compare with the logit lens on dev.
2. **Publish** the weights to a public HF repo.
3. **Wire** the lens into `submission/` (fetch with `lenses.fetch`, apply per visit, keep the junk filter).
4. **Run the full tests** and the LENS_RULES.md checklist, then submit.

## 01:50 The collection stalled again: large downloads stopped coming back

- **What happened:** after the restart, all 4 requests (40 questions each, about 6.6 MB of results) reached "RUNNING" within 10–40 s on NDIF and then returned nothing for 600 s. A 4-question request (about 0.7 MB) finished in 226 s. NDIF reports the model running.
  - The upstream repository recently added "Stream large downloads through the egress proxy", which fits large results failing to come back.
- **The change:**
  - the questions not yet collected (998 training, 234 dev) are in `research/data/states/{train,dev}-rest/questions.jsonl`;
  - they are collected **10 per request** (about 1.7 MB), with 6 training and 2 dev collectors in parallel;
  - `research/answer_lens.py` reads `states/train*` and `states/dev*`, one row per question id.
- **Expected time:** 124 requests over 8 collectors is about 16 rounds of about 4 min, so roughly 60–70 min if NDIF holds.

## ~02:10 The collection is complete

- **All 1,518 training and all 434 dev questions** have states, with none missing and no failed requests. Checked by question id over `states/{train,train-rest,dev,dev-rest}`.
- **The 10-question requests took 1.5–4 min each.** The 8 collectors finished the remaining 124 requests in about 20 min.

## 02:15 User questions answered and added to the notes

- **Are we allowed to collect states for our own questions?** Yes: AGENTS.md "Training a lens" describes exactly this. The answer is in research.md section 9.
- **What are we training?** The lens, not the model. Answered in research.md section 9.
- **Is publishing to HF and fetching on NDIF allowed?** Yes: the README and AGENTS.md describe this route, and LENS_RULES.md allows tuned lenses on one visit at one position.
  - The gray area: the unembedding was downloaded locally for training. The rule against reading weights applies to code on NDIF, and the entry only calls `model.lm_head`. The user may confirm on Discord.
- **Which stage is trained, where it is stored, why it should help:** added to research.md section 4 (plain words) and to technical-notes.md (formula, tensors, storage). Commit 4c2110a.

## 02:30 First full training run: every visit at the read position

`research/answer_lens.py --position read --epochs 40` trained on 1,518 questions and was scored on 217 dev chat questions. Weights are in `research/data/answer_lens-read.safetensors`.

- **Single-readout hit rate on dev, trained vs. plain logit lens:**

  | Visits | Trained | Logit lens |
  |---|---|---|
  | 30–35 | 0.38–0.77 | 0.00–0.16 |
  | 36 | 0.79 | 0.29 |
  | 37–42 | 0.55–0.66 | 0.00–0.05 |
  | 43 | **0.90** | 0.37 |
  | 44 | 0.86 | 0.49 |
  | 45 | 0.81 | 0.47 |
  | 46 | 0.85 | 0.43 |
  | 47 | 0.67 | 0.04 |

- **Visits chosen on held-out training questions:** `[44]` only (val 0.810). No second readout improved the held-out pass rate.
- **Dev (chat) for that design:**
  - **trained 0.868:** arith1 0.73, arith2 0.97, country 1.00, hop_country 1.00, instrument 0.84, shift1 0.50, shift2 0.90, sport 1.00;
  - **logit lens at the same visit, 0.521:** arith1 0.17, arith2 0.43, country 0.73, hop_country 0.80, instrument 0.63, shift1 0.00, shift2 0.40, sport 1.00.
  - For reference, v4's 7-visit design with the logit lens scores about 0.55.
- **Readings:**
  - this is the first lens that reads arithmetic (0.17 → 0.73) and two-step questions (arith2 0.97, shift2 0.90);
  - shift1 (0.50) is the weak spot;
  - the greedy choice stopped at one readout. Next, test designs with several strong visits (43–46), which may help the hidden sets even when the held-out set says one is enough.
- **Caveat:** calendar facts overlap between training and dev, with different wording, so shift1 and shift2 dev scores may be optimistic.
- **Running:** the same training with every visit at the `?`.

## The answer-lens pipeline (reference)

Where the trained part sits in the leaderboard's pipeline for each hidden question. Only the
correction box is trained; Inkling and its norm and unembedding stay frozen.

```
 hidden question (we never see it)
        │
        ▼
 Inkling 2 Mini runs on NDIF  ─────────────  FROZEN (nobody can change it)
        │   at each chosen visit, at ONE position:
        ▼
 hidden state h (2,304 numbers)
        │
        ▼
 ┌──────────────────────────────┐
 │  correction for this visit    │  ◀── THE ONLY PART WE TRAIN
 │  h + (h·U)·Vᵀ + b             │      (U, V: 2,304 × 64;  b: 2,304)
 └──────────────────────────────┘
        │
        ▼
 Inkling's own final norm + unembedding ─── FROZEN (called on NDIF as model.lm_head)
        │
        ▼
 scores for 200,058 tokens → junk filter → top 10 tokens = one readout
        │
        ▼
 up to 10 readouts → leaderboard judge → each readout votes → pass / fail
```

## 02:50 Second full training run: every visit at the `?`, and the design choice

The `?`-position weights are in `research/data/answer_lens-qmark.safetensors`. Single-readout hit rates on dev (chat), trained vs. logit lens:

| Visits | Trained | Logit lens |
|---|---|---|
| 30–36 | 0.39–0.76 | about 0.0–0.1 |
| 37–42 | 0.55–0.60 | 0.00–0.04 |
| 43 | 0.82 | 0.44 |
| 44 | 0.90 | 0.50 |
| 45 | 0.90 | 0.51 |
| 46 | **0.93** | 0.55 |
| 47 | 0.78 | 0.22 |

**The `?` lens at visit 46 alone:** held-out training questions 0.860, dev chat **0.935**, dev plain 0.779.
- By family (dev chat): arith1 0.80, arith2 0.80, country 1.00, hop_country 1.00, instrument 0.95, shift1 1.00, shift2 0.93, sport 1.00.
- The logit lens at the same visit and position scores 0.580.

**Multi-visit designs** (`research/eval_designs.py`, which scores designs offline from the saved weights):

| Design | Held-out training questions | Dev, chat | Dev, plain |
|---|---|---|---|
| `?`, [46] | **0.860** | 0.935 | **0.779** |
| `?`, [34, 36, 44, 45, 46] | 0.814 | 0.946 | 0.764 |
| `?`, [44, 45, 46] | 0.796 | 0.939 | 0.723 |
| read, [44] | 0.810 | 0.868 | 0.673 |
| read, best searched (36, 39, 43, 44, 47) | 0.821 | 0.869 | 0.549 |

**Choice, by the rule fixed in advance** (choose on held-out training questions, only report on dev):
- **visit 46 at the question's last `?`;**
- **when a prompt has no `?`:** visit 44 at the read position, with the read-position lens. One position per prompt either way.
- **To try next if the leaderboard disagrees:** the 5-visit `?` design.

## 02:40 Published the lens, wired it into the entry

- **Published** to <https://huggingface.co/pranavbelligundu/inkling-looped-lens>, a public model repo, with the user's `looped-lense-2` token.
  - The file is `answer_lens_v1.safetensors` (1.2 MB, bf16): `qmark.v46.{U,V,b}` and `read.v44.{U,V,b}`. It holds no Inkling weights and no questions, and the repo has a README model card.
  - `lenses.fetch` downloads it **with no token** and returns tensors identical to the local file.
- **Checked:** the model's final norm is `weight * x * rsqrt(mean(x^2) + eps)`, the same as the local head used in training.
- **`submission/lenses.py`:** `answer_lens(model, h, weights, name)` computes `logit_lens(model, h + (h@U)@V.T + b)` in float32, with the weights moved to `h.device`.
- **`submission/main.py`:**
  - per prompt, `plan(item)`: the last `?` → `qmark.v46` at visit 46; no `?` → `read.v44` at visit 44 at the read position;
  - **one readout per prompt, at one position;**
  - weights fetched with `lenses.fetch` inside the session, before the first trace;
  - the junk filter is kept.
- **Practice, direct run of `main.py`: 10/10 (1.000),** including arith-10 (`7`), dayafter, daybefore and monthafter. 173 s.

## 03:30 Full test suite: the lens works, NDIF congestion is the risk

- **`submit.py --local`:** practice **10/10 (1.000)**, layer read: 46.
- **Dev through the entry:** only 100 of 434 questions were read within the 13-min budget. Requests sat at NDIF queue positions 41–81 for up to 20 min.
  - On those 100 (country, instrument and sport only, since the file is in family order): chat **0.982**, plain **0.885**. That matches or beats the local prediction, so NDIF computes the lens as trained.
- **Small batches (3 per request):** exit 0, but only 3/10 were read. One request hit a server-side `ValidationError for ResponseModel`; the others ran out of time in the queue.
- **Format checks:** OK.
- **The risk:** throughput, not the lens. Our timeout resent a request after 300 s, which put it at the back of NDIF's queue.
- **The change in `submission/main.py`:**
  - a request with no answer is waited for until the dataset's budget runs out, never resent; errors are still retried up to 3 times;
  - `QUESTIONS_PER_REQUEST` goes from 25 to **100**, so a scored dataset (90–100 questions) waits in the queue once. Only 10 token ids per question come back.
- **Testing:** one 100-question request through the entry, on a random mix of all 8 dev families, chat and plain (`research/data/dev-100`).

## 03:40 One 100-question request works; the rules checklist; submitting as v5

- **One request with 100 mixed dev questions** (all 8 families, chat and plain): all 100 written in 584 s, about 9 min of it at NDIF queue position 77.
  - Score: chat 0.883 and plain 0.730. That's noisy, with 3–13 per family; the full offline dev score is chat 0.935.
- **v5 = the answer lens:** visit 46 at the last `?` (`qmark.v46`), or visit 44 at the read position (`read.v44`) when a prompt has no `?`. Weights at `pranavbelligundu/inkling-looped-lens`; 100 questions per request; no resending.

### LENS_RULES.md checklist (answered from the code)
- [x] **One position per prompt:** the only read is `main.py:103`, `lenses.layers(model)[layer].input[0, position]`, once per prompt.
- [x] **The position is chosen by punctuation only:** `question_end` finds the last `?` (an example the rules list as allowed), else the read position. No comparison of readouts.
- [x] **1 visit per prompt** (46, or 44), labelled with its number; no decision visits.
- [x] **The readout comes from that visit's state only:** `answer_lens` corrects `h` and applies `lm_head(norm(.))`. No sums or differences across visits or positions.
- [x] **The only filter** is `lenses.junk_ids`: a fixed tokenizer list, the same for every prompt. Prompt ids are used only as model input and to locate the `?`.
- [x] **Weights** fitted on our own 1,518 questions; low-rank, no answer tables; public.

## 05:26 v5 result: 0.524 (A 0.40, B 0.82, C 0.35). B up, A and C collapsed

- Submitted 03:40 from `idea/answer-lens` (65e097f). Run time 979 s, all datasets read. "Layers read: 44, 46" means some hidden prompts have **no `?`** and took the visit-44 fallback.
- **Against v4** (plain logit lens, 7 visits at the read position: A 0.68, B 0.57, C 0.75):
  - **B +0.25:** the trained lens works on questions like ours (calendar and recall);
  - **A −0.28 and C −0.40:** on question kinds unlike our training families, one trained readout is far worse than the plain logit lens.
- **Readings:**
  1. The lens fitted our families' intermediates rather than a general reading of the state. Dev (0.935) shares our families, so it could not see this.
  2. A single readout has no fallback: when it is wrong, the question fails.
  3. A and C, which decide the ranking, are probably not phrased like the practice set (some have no `?`).
- **Lessons for the next design:**
  - **keep the plain logit lens's readouts,** which hold A 0.68 and C 0.75;
  - **add the trained lens alongside them,** not instead of them;
  - **train on more varied question kinds** and wordings, including prompts with no `?`;
  - **treat dev as a check on B-type questions only.**

## 05:40 v6, the hybrid (branch `idea/hybrid`, the user's choice)

- **Design:** every prompt read at its **read position** (no `?` rule).
  - visits **24, 36, 43, 45, 47** with the plain logit lens, which held v4's A 0.68 and C 0.75;
  - visits **44, 46** with the read-position answer lens (`read.v44`, `read.v46`).
  - The 5 logit readouts outvote 2 wrong trained ones on unfamiliar questions. Where the logit lens names nothing, as on calendar questions, the trained ones decide.
- **Offline dev**, from the collected states. Visit 24 is not in them, so it is left out:

  | Dev | v4 design (logit 36, 43–47) | Hybrid (logit 36, 43, 45, 47 + trained 44, 46) |
  |---|---|---|
  | chat | 0.541 | 0.767 |
  | plain | 0.372 | 0.525 |

  The hybrid's dev chat by family: arith1 0.60, arith2 0.83, country 1.00, hop_country 1.00, instrument 0.74, shift1 0.30, shift2 0.67, sport 1.00.
- **Published** `answer_lens_v2.safetensors` (`read.v44`, `read.v46`; v1 kept). Fetched without a token, identical to the local file.
- **Testing:** `submit.py --local`, the 100-question mixed dev set in one request, practice at 5 per request, and format checks.

## 06:40 v6 hybrid tests pass; morning submission script

- **Tests:**
  - practice via `submit.py --local`: **0.70** (7/10; v4 0.60, v5 1.00);
  - the 100-question mixed dev set in one request: all 100 read in 203 s; chat **0.731** and plain **0.496**, matching the offline prediction (0.767 / 0.525);
  - practice at 5 per request: 10/10 lines, exit 0;
  - format OK.
- **Lower practice than v5:** v6 reads calendar questions at the read position, where the trained lens is weaker. That is the price of reading every prompt at the read position, and it keeps v4's 5 logit readouts for A and C.

### LENS_RULES.md checklist (answered from the code)
- [x] **One position per prompt:** the only read is `main.py:93`, `.input[0, position]`, with `position = item.position` (the read position) for every visit.
- [x] **The position is not chosen per prompt:** always the read position.
- [x] **7 visits** (24, 36, 43, 44, 45, 46, 47), labelled with their numbers, no repeats, no decision visits.
- [x] **Each readout comes from one visit's state:** the logit lens at 24, 36, 43, 45, 47; the answer lens (`read.v44`, `read.v46`) at 44 and 46. No sums or differences across visits or positions.
- [x] **The only filter** is the fixed `junk_ids`. Prompt ids are used only as model input.
- [x] **Weights** fitted on our own questions; low-rank, no tables; public (`answer_lens_v2.safetensors`).

### `research/submit_entry.sh`, for the user to run in the morning
- **Command:** `research/submit_entry.sh [BRANCH]`, default `idea/hybrid`.
- **Steps:**
  1. switches branch, and refuses if `submission/` has uncommitted changes;
  2. checks the entry reads the model in exactly one place;
  3. fetches the weights without a token;
  4. `submit.py --local` must reach `MIN_PRACTICE` (default 0.65);
  5. waits for the slot;
  6. `submit.py --wait`;
  7. appends to `agents/phase-1/submissions.md` and prints a leaderboard snapshot.
- **The log** goes to `research/data/submissions/<UTC>.log`.

## 08:04 v6 submitted by the user with research/submit_entry.sh

- **The submission:** `20261127T080417-284ea6a3` (`idea/hybrid` at 9dbd10f; `submission/` identical to a1dd228). Steps 1–5 passed (practice 0.70) and it queued at "12 ahead".
- **A script bug:** step 6 captured `submit.py --wait`'s output in a variable under `set -e` and `pipefail`. When the watcher exited early, the script ended silently, without the score.
  - The submission was unaffected.
  - Fixed: it now streams the output and follows the submission by its id, with retries.
- **I'm following it** with `submit.py --status 20261127T080417-284ea6a3`.

## 09:21 v6 result: 0.651 (A 0.49, B 0.72, C 0.74)

- **Run:** queued from 08:04, ran 08:48–09:21. The leaderboard server dropped polling connections ("Remote end closed connection without response"), which is what stopped `submit_entry.sh`'s watcher; the submission was unaffected.
- **Against v4** (A 0.68, B 0.57, C 0.75; 0.666) **and v5** (A 0.40, B 0.82, C 0.35; 0.524):
  - **C** is back to v4's level;
  - **B** keeps most of v5's gain;
  - **A** falls by 0.19.
- **Reading:** on A, the two trained readouts (visits 44 and 46) seem to agree on the same wrong option. The five logit readouts split or name nothing, so two correlated wrong votes win the plurality.
  - Overall 0.651, just below v4. Our best compliant score stays at v4's 0.666.
- **Lessons:**
  - trained readouts must not outvote a well-spread logit lens on unfamiliar questions;
  - one way: fewer trained readouts (one), or an ensemble at the same visit (average the logit lens and the trained lens into one readout);
  - the root problem is the training families. A and C need training questions closer to the hidden kinds, which our dev set still can't see.

## 2026-11-28: v7, one trained readout (branch `idea/one-trained`)

- **Design:** every prompt at its read position. The plain logit lens at visits **24, 36, 43, 45, 46, 47**, and the read-position answer lens at visit **44** only (`read.v44`, `answer_lens_v2.safetensors`).
- **Why:** v6's two trained readouts outvoted the logit lens on A (0.68 → 0.49). One trained vote cannot outvote six when they agree, but it decides questions where the logit lens names nothing.
- **Choosing 44 over 46,** on held-out training questions (173), offline:

  | Design | Held-out training | Dev chat | Dev plain |
  |---|---|---|---|
  | v4 | 0.482 | 0.541 | 0.372 |
  | trained at 46 | 0.634 | 0.761 | 0.532 |
  | **trained at 44** | **0.671** | **0.790** | 0.522 |
  | v6 (for reference) | | 0.767 | 0.525 |

  Visit 24 is not in the collected states, so it is left out of these numbers.
- **Testing:** `submit.py --local`, the 100-question mixed dev set in one request, practice at 5 per request, and format checks.
- **Tests:**
  - practice via `submit.py --local`: **0.80** (v6 0.70, v4 0.60);
  - the 100-question mixed dev set in one request: all read in 59 s; chat 0.720, plain 0.479, about v6's on this small sample;
  - practice at 5 per request: 10/10 lines, exit 0;
  - format OK.
- **LENS_RULES.md checklist:**
  - [x] one read (`main.py:94`, `.input[0, position]`) at the read position for all 7 visits;
  - [x] no position choice;
  - [x] 7 visits, labelled with their numbers, no repeats, no decision visits;
  - [x] each readout from one visit's state: the logit lens at 24, 36, 43, 45, 46, 47 and `read.v44` at 44;
  - [x] the fixed `junk_ids` filter only;
  - [x] weights fitted on our own questions, published, no tables.
- **Submitting** with `research/submit_entry.sh idea/one-trained`.

## 2026-11-28 18:06 v7 result, and a fourth dataset

- **The evaluation changed:** a **Dataset D** was added, for 390 questions in all. Overall is now the mean of four datasets.
  - Entries submitted before D count D as 0, so every older overall score dropped.
  - The official starter was rerun: 0.559 (A 0.67, B 0.556, C 0.76, D 0.25).
  - The submission limit is now **one per 6 hours**.
- **v7** (`20261128T1756…`, `idea/one-trained` a5bd0fc, run 396 s): **0.549**, with A 0.49, B 0.744, C 0.73, D 0.23. Our best now, at rank 104 of 131.
  - The top 10 score 0.87–0.985, with D at 0.65–0.94.
- **Reading:**
  - A stayed at 0.49 (v6 0.49, v4 0.68), so the A loss is not about outvoting. On A the logit lens rarely names any option, so the one trained readout often casts the only vote, and it is usually wrong. Any vote from the current lens hurts A.
  - B rises to 0.74; C stays at the logit lens's level.
  - D is at the starter's level.
- **Conclusion:** our weak spots are A and D. The current trained lens knows only our 8 families and cannot fix them. Next comes broader training (Step 3), plus a way to keep a trained readout from voting when it is unsure, such as a confidence threshold applied the same way to every prompt.
- **`research/leaderboard.py`** now shows a D column.

## 2026-11-28: Step 3, broad training (branch `idea/broad-training`)

- **Why:** v5, v6 and v7 show the first-generation lens helps on question kinds like ours (B) and hurts on others (A, and D, added on 11-28). It knows only our 8 families.
- **New questions** (`research/make_broad_questions.py`, d28224f):
  - **553 training questions in 11 families:** capital, language, opposite, plural, animal_sound, count, sequence, word_problem, hop_capital, hop_color, hop_animal;
  - **174 held-out questions in 5 families never trained on:** color, profession, translate, animal_class, compare;
  - four phrasings of the instruction, including none at all (prompts that end in `.`), chat format plus about 30% plain;
  - 295 dropped because an option was not a single token.
- **The held-out families stand in for A and D.** Test: does the first-generation lens hurt them against the logit lens, as it hurt A on the leaderboard?
- **The gate:** at the trained visit, use the trained lens's top ten only when its top token has probability ≥ τ, else the logit lens's top ten at the same visit and position. That is one readout from an ensemble of lenses on one visit, with the same τ for every prompt.
- **`research/broad_lens.py`:** trains on the first set plus the broad set, then scores logit-only, first-generation and broad lenses, each with a sweep over τ, on the held-out families and on dev.
- **Collecting** on NDIF: 56 + 18 requests of 10, 8 collectors.

### Broad training results (`research/broad_lens.py --visit 44 46`)

- **Setup:** trained on 2,071 questions (1,518 first set + 553 broad). Each design reads 36 and 43–47 at the read position, with the logit lens everywhere except one trained visit.

| Design | Held-out families (174) | Dev chat | Dev plain |
|---|---|---|---|
| logit only | **0.580** | 0.541 | 0.372 |
| first-gen lens at 44 (= v7) | 0.539 | 0.790 | 0.522 |
| broad lens at 44 | 0.536 | 0.813 | 0.525 |
| first-gen lens at 46 | 0.592 | 0.761 | 0.532 |
| **broad lens at 46** | **0.590** | 0.777 | **0.575** |

- **The held-out families reproduce the leaderboard's A failure:** the lens at 44 hurts them, mainly on compare (0.46 → 0.21). That matches v6 and v7's A drop, so the held-out set is a usable stand-in.
- **A trained readout at 46 does not hurt unseen families** (0.590–0.592, against 0.580) and keeps most of the gain on familiar ones.
- **Broad training helped familiar and plain-format questions** (46: plain 0.532 → 0.575; 44: dev chat 0.790 → 0.813), **not unseen families.**
- **The confidence gate (τ 0.2–0.8)** trades dev gains for little or no held-out gain. Best ungated.
- **translate** is about 0.08 under every lens.
- **Next, v8:** the logit lens at 24, 36, 43, 44, 45, 47 + the **broad lens at 46**, for the slot at about 23:56 UTC.

## 19:40 v8 ready: the broad lens at visit 46

- **Design:** the logit lens at 24, 36, 43, 44, 45, 47 and the broad-trained read-position lens at 46 (`answer_lens_v3.safetensors`, published; fetched without a token, identical to the local file).
- **Tests:**
  - practice 0.80;
  - the 100-question dev set in one request: chat **0.798**, plain **0.532** (v7: 0.720 / 0.479);
  - **the held-out families through the real entry: 0.594** (offline 0.590; logit only 0.580);
  - small batches OK; format OK.
- **LENS_RULES.md checklist:**
  - [x] one read (`main.py:94`) at the read position for all 7 visits;
  - [x] no position choice;
  - [x] 7 visits, labelled with their numbers, no repeats, no decision visits;
  - [x] each readout from one visit's state;
  - [x] fixed `junk_ids` only;
  - [x] weights fitted on our own questions, published, no tables.
- **Queued:** `research/submit_entry.sh idea/broad-training` started at 19:40. It waits for the 6-hour slot (about 23:56 UTC), then submits.
