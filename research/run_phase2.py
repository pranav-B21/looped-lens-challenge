"""Replay cached experiments in independent Git worktrees. Never launches NDIF jobs."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = {
    "visual-pilot": "visual_eval.py",
    "calibration": "calibrate_visual.py",
    "scale-only": "scale_visual.py",
    "visual-ridge": "visual_ridge.py",
    "visual-transfer": "visual_transfer.py",
    "loops": "visual_loops.py",
    "text": "intermediate_pilot.py",
    "natural-images": "natural_images.py",
    "photo-colour": "photo_colour.py",
    "object-reader": "object_reader.py",
    "distractor-loss": "distractor_loss.py",
    "bridge-transfer": "bridge_transfer.py",
    "universal-reader": "universal_reader.py",
    "universal-audit": "universal_audit.py",
    "weak-correction": "weaker.py",
    "photo-validation": "round3_eval.py",
    "hard-negatives": "hard_negatives.py",
    "regularized-reader": "regularized_reader.py",
    "balanced-objects": "balanced_objects.py",
    "bridge-generalization": "bridge_folds.py",
    "crossfit-shrink": "crossfit_reader.py",
    "confirm-reader": "confirm_reader.py",
    "candidate-v1": "candidate_check.py",
    "r4-control": "r4_audit.py",
    "r4-refit": "r4_refit.py",
    "r5-validation": "r5_eval.py",
    "candidate-v2": "candidate_check.py",
    "r6-accuracy": "r6_replay.py",
    "r6-diversity": "r6_diversity.py",
    "candidate-v3": "candidate_check.py",
}


def check_tree(name):
    path = ROOT / ".worktrees" / name
    if not path.exists():
        raise ValueError(f"{name} is archived. Run research/restore_worktree.py p2/{name} first")
    if not (path / ".git").is_file() or not (path / "research" / SCRIPTS[name]).is_file():
        raise ValueError(f"Missing {path} or experiment script")
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=path, text=True).strip()
    if branch != f"p2/{name}":
        raise ValueError(f"Expected p2/{name} in {path}, found {branch}")
    return path


def run(name, path, stamp):
    log = path / "research/data" / f"replay-{stamp}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, HF_HUB_OFFLINE="1", OMP_NUM_THREADS="2", VECLIB_MAXIMUM_THREADS="2")
    print(f"Starting {name} in {path.name}", flush=True)
    with log.open("x") as out:
        result = subprocess.run([sys.executable, "research/" + SCRIPTS[name]], cwd=path,
                                stdout=out, stderr=subprocess.STDOUT, env=env)
    print(f"{name} exited {result.returncode}  {log.relative_to(ROOT)}", flush=True)
    return result.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2, help="concurrent local processes")
    parser.add_argument("ideas", nargs="*", help="defaults to those with a worktree, from " + ", ".join(SCRIPTS))
    args = parser.parse_args()
    names = args.ideas or [n for n in SCRIPTS if (ROOT / ".worktrees" / n).exists()]
    if args.jobs < 1 or len(set(names)) != len(names) or set(names) - SCRIPTS.keys():
        parser.error("use a positive worker count and distinct known ideas")
    try:
        trees = {name:check_tree(name) for name in names}
    except ValueError as error:
        parser.error(str(error))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run, name, path, stamp) for name, path in trees.items()]
        codes = [f.result() for f in as_completed(futures)]
    return int(any(codes))


if __name__ == "__main__":
    sys.exit(main())
