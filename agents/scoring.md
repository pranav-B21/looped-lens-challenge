# How a lens is scored

How the leaderboard turns `readouts.jsonl` into `pass_rate`, read from the scoring code on
2026-11-26, and what that means for the lens we build. The code is the authority. The organizers
may change the judge, its prompts or the scoring while the competition runs, so recheck these
files when a score moves without our entry changing:

| Part | File |
|---|---|
| Frame: reads each dataset, checks it, calls the judge, builds the result | `evaluator/evaluate.py` |
| Checking each line of `readouts.jsonl` | `final-evals/lens_eval/data.py` (`clean_submission`) |
| The judge's prompts | `final-evals/judge_prompts/system_mc.txt`, `user_mc.txt` |
| Building the prompt (what the judge sees) | `final-evals/lens_eval/prompts.py` |
| Judge model and limits | `final-evals/lens_eval/config.py` (`JUDGE_MODEL = "gpt-6-luna"`, 10 readouts, 10 tokens, 64 characters) |
| Votes and pass/fail | `final-evals/lens_eval/scoring.py` |
| The exact-match judge used locally | `final-evals/lens_eval/judge.py` (`StringMatchJudge`) |

## The pipeline in short

1. **The format check** (`data.py`) runs on every line.
2. **The judge**, an LLM, is shown one question's readout and five options. It lists which tokens name which options.
3. **Code checks those citations**, gives each readout one vote, and passes the question if the intermediate has strictly the most votes.
4. **Scores:** a dataset's score is the share of its questions that pass. `pass_rate` is the mean of datasets A, B and C, and it decides the ranking.

## Stage 1: The format check

| Problem | Cost |
|---|---|
| No line for a question | That question fails (`missing`) |
| Empty readouts, or more than 10 | That question fails (`invalid`) |
| A layer label twice in one question | That question fails |
| A token over 64 characters | That question fails |
| More than 10 tokens in a readout | Tokens after the tenth are dropped |
| Two lines for one question, or a line that is not JSON | **The whole dataset is not scored** |
| No `readouts.jsonl`, or a non-zero exit | The whole submission fails |

The code accepts any integer or string as a layer label. **The rules require visit numbers 0–47**, labelled with the visit read (LENS_RULES.md).

## Stage 2: The judge

Each question is one call. The prompt is built in `prompts.py`:

```
TASK TYPE: the model was asked which sport a famous athlete plays ...   <- the kind of task only

READOUT (top 10 tokens per layer, best first):
[α] hockey | ice | sport | skating | ...
[β] NHL | hockey | Hockey | ...
[γ] , | and | the | ...

OPTIONS:
A. tennis
B. hockey
C. golf
D. sumo
E. karate
```

**What the judge never sees:**
- the question's text, or which option is right;
- our layer numbers. The lines are relabelled α, β, γ…, so a label carries no information;
- other questions. Each is judged alone.

**What it does:** for every line, it lists every option that some token on that line *names*, with the token. That is its only job; it does not judge the lens.

**A token names an option if it is:**
- the option itself, in any case, inflection or spelling;
- an established alias, or a faithful translation in any language or script (`星期六` names Saturday);
- a word formed from the option's own word (`Turkish` names Turkey, `golfer` names golf, `guitarist` names guitar);
- a fragment of at least 4 characters that can only start that option (`gymn` for gymnastics);
- for a number option, a single token that writes the whole number.

**These do not name an option:**
- clues: a related place, person or thing (`Istanbul` and `Ottoman` for Turkey, `NHL` for hockey);
- a category (`sport` for boxing), a symbol, a definition, or a calculation (`9-2` for 7);
- a word made by joining tokens. Each token is judged on its own, so `Sat` + `urday` names nothing.

**Each dataset brings its own extra rules** (the `{rules}` slot) and a task-type line. The practice questions show theirs; the hidden datasets' are not published.

## Stage 3: Votes (`scoring.py`)

1. **Citations are checked** (`verified_mapping`). A citation whose token is not actually on that line is dropped. Each remaining one records the token's rank on its line, 1 being first.
2. **One vote per readout** (`layer_votes`). Each readout votes for the option named by its highest-ranked naming token. The tokens below that one change nothing. A readout that names nothing does not vote. If one top token names two options equally, that readout casts no vote.
3. **Pass or fail** (`plurality`). The question passes only if the intermediate has **strictly more** votes than every other single option. A tie fails.

### A worked example

"What is the day after Friday?" The intermediate is Saturday.

| Line (visit) | Tokens, best first | Highest naming token | Vote |
|---|---|---|---|
| α (36) | ` week`, ` Saturday`, ` Sunday` | `Saturday` (rank 2) | Saturday |
| β (43) | ` Sunday`, ` Saturday` | `Sunday` (rank 1) | **Sunday** |
| γ (44) | ` 星期六`, ` days` | `星期六` (a translation) | Saturday |
| δ (47) | `,`, ` the` | none | none |

Saturday has 2 votes and Sunday 1, so the question **passes**. If δ had led with Sunday, it would be 2–2, a tie, and it would **fail**.

## Local scoring and the leaderboard

| | `submit.py --local` | Leaderboard |
|---|---|---|
| Questions | 10 practice questions, all one kind | 290 hidden questions in datasets A, B and C |
| Judge | Exact match, ignoring case, spaces and punctuation (`StringMatchJudge`), unless `OPENAI_API_KEY` is set | Always the LLM judge |
| Translations and inflections | Not counted | Counted |
| Noise | None | The judge changes its verdict on 1–2 questions in a few hundred between runs |

**What this means for measuring:**
- **A local score can be off in either direction.** Exact match undercounts translations (`星期六`) and inflections. To use the real judge locally, run `uv sync --group evaluator` and set `OPENAI_API_KEY`. `research/judge_score.py` also sends the judge prompts to other providers.
- **Practice moves in steps of 0.10,** one question each. We have seen a lens score 0.90 on practice and 0.660 on the leaderboard, so measure on our own dev set (`research/data/dev/`).
- **On the leaderboard, treat differences under about 0.01 as noise.** Identical resubmissions by other teams move by 0.004–0.01.

## What this means for the lens

- **The only thing that counts is which option a line names first.** Each line comes down to its highest-ranked token that names an option. Ranking the intermediate above every distractor on a line matters more than anything else in its top 10.
- **Junk tokens cost nothing but waste places.** `,` or `\n\n` never name an option. They only push naming tokens out of the top 10, which is why the junk filter (`lenses.junk_ids`) helps. The filter is the same for every prompt, so the rules allow it.
- **A readout that votes wrong cancels a right one.** More readouts help only when they agree. Dropping visits that often lead with a distractor can raise the score, which is why strong entries read 6–8 visits.
- **Two-step questions are the trap.** Where the intermediate is a step the model never writes, the model's final answer is usually one of the distractors. Late visits that have moved on to that answer vote against us.
- **Translations count on the leaderboard,** so a visit whose tokens are non-English can score there and not locally.
- **The judge never sees layer numbers or the question.** Nothing in a label or a readout can help except tokens that name the intermediate.

## Related

- `LENS_RULES.md`: what a lens may and may not do. Scoring never overrides it.
- `agents/leaderboard.md`: how other teams score per dataset.
- `agents/findings.md`: what our measurements say about where the intermediates are readable.
