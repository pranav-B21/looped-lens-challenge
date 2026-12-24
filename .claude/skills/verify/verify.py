"""Check the entry in submission/ end to end, the way the leaderboard will run it. Never submits.

    .venv/bin/python .claude/skills/verify/verify.py             # every stage, a few minutes
    .venv/bin/python .claude/skills/verify/verify.py offline     # no NDIF: seconds
    .venv/bin/python .claude/skills/verify/verify.py smoke scale # only the stages named

Stages:
  offline   manifest, clean commit, no secrets, organizers' files unchanged, package size,
            fixed filter, weights public with the digest the lens expects
  practice  submit.py --local: ten questions, scored by exact matching
  smoke     research/phase2_smoke.py: plain, chat and image inputs, every visit complete
  scale     120 questions through runner/lens.py, so that a second NDIF request runs. One
            question is asked twice in each request and must read the same both times.

Exit code 0: every stage that was asked for passed. 1: one failed. A JSON report and the full
log of each stage go to research/data/verify/<UTC time>/.
"""

import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SUBMISSION = ROOT / "submission"
MODEL_ID = "thinkingmachines/Inkling-2-Mini"
ORGANIZERS = "59aa1a3"  # the upstream commit LENS_RULES.md describes; move both together
ORGANIZER_FILES = ["submit.py", "competition.py", "competition.yaml", "runner", "evaluator", "final-evals"]
MAX_LENS_BYTES = 900_000  # NDIF takes requests up to about 1 MB and the lens travels in each one
SECRET = re.compile(r"hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,}|gsk_[A-Za-z0-9]{20,}|xox[a-z]-[A-Za-z0-9-]{10,}"
                    r"|(?i:api_?key|token|secret)\s*=\s*[\"'][A-Za-z0-9_-]{16,}[\"']")
CHAT = ("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|>"
        "<|content_text|>{}<|end_message|><|message_model|>")
SCALE = 120  # runner/lens.py puts at most 100 questions in a request
PROBES = ((0, 99), (100, 119))  # the same question, first and last in each of the two requests
STAGES = ("offline", "practice", "smoke", "scale")


class Failed(Exception):
    pass


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def fingerprint():
    digest = hashlib.sha256()
    for path in sorted(p for p in SUBMISSION.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        digest.update(str(path.relative_to(SUBMISSION)).encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()[:16]


def manifest():
    sys.path.insert(0, str(ROOT))
    from runner.lens import EntryError, load_entry

    try:
        return load_entry(SUBMISSION / "submission.yaml")
    except (EntryError, OSError) as error:
        raise Failed(f"submission.yaml: {error}") from None


def run(command, log, minutes, cwd=ROOT, env=None):
    """Run a command with its output in a log file. On failure, raise with the last lines."""
    with open(log, "w") as out:
        try:
            code = subprocess.run([str(c) for c in command], cwd=cwd, env=env, stdout=out, stderr=subprocess.STDOUT, timeout=60 * minutes).returncode
        except subprocess.TimeoutExpired:
            raise Failed(f"stopped after {minutes} minutes, probably waiting on the network. Log: {log}") from None
    # NDIF redraws its status line in place: keep the lines a person would read.
    text = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", log.read_text(errors="replace"))
    lines = [s for s in re.split(r"[\r\n]+", text) if s.strip() and not re.search(r"\b(RECEIVED|QUEUED|DISPATCHED|RUNNING)\b", s)]
    if code:
        raise Failed(f"exit code {code}\n" + "\n".join(lines[-12:]) + f"\nfull log: {log}")
    return lines


# ---------------------------------------------------------------- offline --


def constants(path):
    """The module-level string constants of a Python file, without importing it."""
    found = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            found.update({t.id: node.value.value for t in node.targets if isinstance(t, ast.Name)})
    return found


def published_digest(repository, filename):
    """The SHA-256 the Hub holds for a file, asked for without a token, as a stranger would."""
    class Stay(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args):
            return None

    url = f"https://huggingface.co/{repository}/resolve/main/{filename}"
    for attempt in range(3):
        try:
            headers = urllib.request.build_opener(Stay).open(urllib.request.Request(url, method="HEAD"), timeout=30).headers
        except urllib.error.HTTPError as error:
            if error.code in (401, 403, 404):
                raise Failed(f"{filename} is not public in {repository} (HTTP {error.code}). Publishing it needs Pranav's yes") from None
            headers = error.headers  # the redirect to the file carries its digest
        except OSError as error:
            if attempt == 2:
                raise Failed(f"could not reach Hugging Face for {filename}: {error}") from None
            time.sleep(2 ** attempt)
            continue
        if digest := (headers.get("X-Linked-Etag") or "").strip('"'):
            return digest
        time.sleep(2 ** attempt)
    raise Failed(f"Hugging Face gave no digest for {filename}")


def offline(folder):
    lens, visits = manifest()
    notes = [f"{lens} at visits {visits}"]
    problems = []

    if dirty := git("status", "--porcelain", "--", "submission").stdout.strip():
        problems.append(f"submission/ has uncommitted changes, so no commit describes this entry:\n{dirty}")

    files = [p for p in SUBMISSION.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    for path in files:
        for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            if SECRET.search(line):  # name the place, never print the match
                problems.append(f"possible credential at {path.relative_to(ROOT)}:{number}. Everything in submission/ becomes public")
    size = sum(p.stat().st_size for p in files)
    if size > 200e6:
        problems.append(f"submission/ is {size / 1e6:.0f} MB; the limit is 200 MB")
    module = SUBMISSION / (lens.rpartition(".")[0].replace(".", "/") + ".py")
    if module.is_file() and module.stat().st_size > MAX_LENS_BYTES:
        problems.append(f"{module.name} is {module.stat().st_size:,} bytes; it travels in every NDIF request, which holds about 1 MB")

    if git("cat-file", "-e", ORGANIZERS).returncode:
        problems.append(f"organizers' commit {ORGANIZERS} is not in this clone: run `git fetch upstream`")
    elif changed := git("diff", "--name-only", ORGANIZERS, "--", *ORGANIZER_FILES).stdout.split():
        problems.append(f"differs from the organizers' copy, so local runs may disagree with the leaderboard: {', '.join(changed)}")

    if module.is_file():
        values = constants(module)
        checkpoints = [n for n in values if n.endswith("CHECKPOINT")]
        for name in checkpoints:
            digest = values.get(name.removesuffix("CHECKPOINT") + "DIGEST")
            if "REPOSITORY" not in values or not digest:
                problems.append(f"{name} has no matching REPOSITORY and DIGEST in {module.name}")
                continue
            try:
                if published_digest(values["REPOSITORY"], values[name]) != digest:
                    problems.append(f"{values[name]} on the Hub does not have the digest in {module.name}")
                else:
                    notes.append(f"{values[name]} is public and matches")
            except Failed as error:
                problems.append(str(error))
        if not checkpoints:
            notes.append("no *CHECKPOINT constant found: if this lens fetches weights, check by hand that they are public")
        if "_JUNK_RANGES" in module.read_text():
            try:
                notes.append(run([sys.executable, "research/phase2_filter.py"], folder / "filter.log", 2)[-1])
            except Failed as error:
                problems.append(f"filter check: {error}")
    if problems:
        raise Failed("\n".join(problems))
    return notes


# ------------------------------------------------------------------- NDIF --


def practice(folder, minimum):
    lines = run([sys.executable, "submit.py", "--local"], folder / "practice.log", 20)
    rates = [float(m[1]) for s in lines if (m := re.match(r"\s*practice\s+([01]\.\d+)", s))]
    if not rates:
        raise Failed(f"no practice score in the output; see {folder / 'practice.log'}")
    if rates[-1] < minimum:
        raise Failed(f"practice {rates[-1]:.2f} is below {minimum:.2f}. Compare .leaderboard/outputs/practice/readouts.jsonl with "
                     ".leaderboard/data/practice/private/questions.jsonl")
    return [f"practice {rates[-1]:.2f} (one question is 0.10; it proves the entry runs, not that it is better)"]


def smoke(folder):
    return [run([sys.executable, "research/phase2_smoke.py"], folder / "smoke.log", 20)[-1]]


def scale_questions(tokenizer):
    probe = "The capital of the country directly north of Spain is"
    repeats = {i for pair in PROBES for i in pair}
    rows = []
    for i in range(SCALE):
        text = probe if i in repeats else f"{i} plus {i % 7 + 2} is"
        text = text if i in repeats or i % 2 else CHAT.format(f"What is {i} plus {i % 7 + 2}? Answer with a number.")
        ids = tokenizer.encode(text, add_special_tokens=False)
        rows.append(dict(id=f"scale-{i:03d}", model_input=text, read_position=len(ids) - 1, read_token=tokenizer.decode([ids[-1]])))
    return rows


def check_readouts(rows, readouts, visits):
    """Every question once and in full, and the repeated question read the same within a request.
    Returns the visits where the two requests differ: NDIF does not compute every request
    identically, so near-tied tokens can swap between requests without anything being wrong."""
    if [r["id"] for r in readouts] != [r["id"] for r in rows]:
        raise Failed(f"expected {len(rows)} questions in order, got {len(readouts)}")
    for row in readouts:
        if [r["layer"] for r in row["readouts"]] != visits:
            raise Failed(f"{row['id']}: visits do not match submission.yaml")
        for r in row["readouts"]:
            if len(r["tokens"]) != 10 or any(not isinstance(t, str) or not 0 < len(t) <= 64 for t in r["tokens"]):
                raise Failed(f"{row['id']} visit {r['layer']}: not ten tokens of 1 to 64 characters")
    def differ(a, b):
        return [x["layer"] for x, y in zip(readouts[a]["readouts"], readouts[b]["readouts"]) if x["tokens"] != y["tokens"]]

    if changed := sorted({visit for pair in PROBES for visit in differ(*pair)}):
        raise Failed(f"the same question read differently within one request at visits {changed}. Look for state kept between calls (LENS_RULES.md)")
    return differ(PROBES[0][0], PROBES[1][0])


def scale(folder):
    from transformers import AutoTokenizer

    _, visits = manifest()
    rows = scale_questions(AutoTokenizer.from_pretrained(MODEL_ID))
    data, output = folder / "scale", folder / "scale/out"
    output.mkdir(parents=True)
    (data / "questions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    env = dict(os.environ, DATASET_NAME="verify", DATASET_PATH=str(data), OUTPUT_DIR=str(output), MODEL_ID=MODEL_ID, NDIF_HOST="https://api.ndif.us")
    start = time.time()
    run([sys.executable, "../runner/lens.py", "submission.yaml"], folder / "scale.log", 20, cwd=SUBMISSION, env=env)
    drift = check_readouts(rows, [json.loads(s) for s in (output / "readouts.jsonl").read_text().splitlines()], visits)
    notes = [f"{SCALE} questions in two requests, {time.time() - start:.0f} s; the repeated question read the same within each"]
    if drift:
        notes.append(f"between the requests its tokens differ at visits {drift}: NDIF variation, not a failure")
    return notes


# ------------------------------------------------------------------- main --


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stages", nargs="*", metavar="STAGE", help=f"from: {', '.join(STAGES)} (default: all)")
    parser.add_argument("--practice-min", type=float, default=0.8, help="lowest practice score that passes (default 0.8; the 0.6015 entry had 0.9)")
    args = parser.parse_args()
    if unknown := set(args.stages) - set(STAGES):
        parser.error(f"unknown stage: {', '.join(sorted(unknown))}")
    wanted = [s for s in STAGES if s in (args.stages or STAGES)]

    folder = ROOT / "research/data/verify" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    folder.mkdir(parents=True)
    before = fingerprint()
    commit = git("rev-parse", "--short", "HEAD").stdout.strip()
    print(f"verifying {git('branch', '--show-current').stdout.strip() or 'detached'} @ {commit}, submission {before}", flush=True)
    calls = {"offline": lambda: offline(folder), "practice": lambda: practice(folder, args.practice_min),
             "smoke": lambda: smoke(folder), "scale": lambda: scale(folder)}
    results = {}

    def attempt(stage):
        start = time.time()
        try:
            ok, notes = True, calls[stage]()
        except Failed as error:
            ok, notes = False, str(error).splitlines()
        except Exception as error:  # a stage that breaks has not passed
            ok, notes = False, [f"{type(error).__name__}: {error}"]
        results[stage] = dict(ok=ok, seconds=round(time.time() - start), notes=notes)
        print(f"\n{'PASS' if ok else 'FAIL'}  {stage}  ({results[stage]['seconds']} s)\n      " + "\n      ".join(notes), flush=True)

    if "offline" in wanted:
        attempt("offline")
    remote = [s for s in wanted if s != "offline"]
    if remote and not results.get("offline", {"ok": True})["ok"]:
        print(f"\nNOT RUN  {', '.join(remote)}: fix the offline failures first, or name the stages to run them anyway")
    elif remote:
        with ThreadPoolExecutor(len(remote)) as pool:  # each waits on NDIF, not on this machine
            list(pool.map(attempt, remote))

    steady = fingerprint() == before
    if not steady:
        print("\nFAIL  submission/ changed during the run, so these results describe no single entry. Run again")
    passed = steady and all(results.get(s, {}).get("ok") for s in wanted)
    left = [s for s in STAGES if s not in results]
    report = dict(commit=commit, submission=before, passed=passed, stages=results, not_run=left)
    (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n{'PASSED' if passed else 'FAILED'}" + (f" (not run: {', '.join(left)})" if left else "") + f"   report: {folder.relative_to(ROOT) / 'report.json'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
