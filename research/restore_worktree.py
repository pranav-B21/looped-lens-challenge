"""Bring back an archived experiment: its branch, folder, saved results and data links.

    .venv/bin/python research/restore_worktree.py p2/calibration

``git tag -l 'archive/*'`` lists what can be restored. Saved results exist only on the machine
that archived them, under research/data/archive/.
"""
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
# Folders whose name differed from their branch when they were archived.
FOLDERS = {
    "notes/leaderboard-2026-12-21": "notes-1221",
    "notes/other-teams": "notes-other-teams",
    "idea/phase2": "p2-retry",
    "idea/tuned": "simple-submit",
    "idea/broad-training": "v8-resubmit",
    "idea/swap-coda-v9": "v9-entry",
}


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    branch = sys.argv[1].removeprefix("archive/")
    tree = ROOT / ".worktrees" / branch.split("/")[-1]
    subprocess.run(["git", "worktree", "add", "-b", branch, str(tree), f"refs/tags/archive/{branch}"],
                   cwd=ROOT, check=True)
    saved = ROOT / "research/data/archive" / FOLDERS.get(branch, branch.split("/")[-1])
    links = saved / "LINKS.txt"
    for name in ("research/data", ".leaderboard"):
        if (saved / name).is_dir():
            shutil.copytree(saved / name, tree / name, dirs_exist_ok=True)
    for line in links.read_text().splitlines() if links.is_file() else ():
        name, target = line.split(" -> ", 1)
        path = tree / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_symlink() and not path.exists():
            path.symlink_to(target)
    if not (tree / ".venv").is_symlink():
        (tree / ".venv").symlink_to(ROOT / ".venv")
    print(f"Restored {branch} in {tree.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
