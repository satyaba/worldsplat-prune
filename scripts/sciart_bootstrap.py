#!/usr/bin/env python3
"""Bootstrap the headless SciArt job on a fresh Colab VM.

This file is sent to the VM by the official Colab CLI::

    colab exec -s sciart --timeout 0 -f scripts/sciart_bootstrap.py

It deliberately imports nothing from the repository at module scope: the repo
may not exist yet.  It clones/updates the configured branch, then runs
``scripts/sciart_job.py supervise``.

Environment knobs (all optional):

    SCIART_REPO_DIR   default /content/worldsplat-prune
    SCIART_REPO_URL   default: this repo's origin
    SCIART_BRANCH     default simplify/paper-method
    SCIART_PHASE      smoke|tier0|tier1|full|selection|recovery
    SCIART_FORCE=1    take over a fresh runner heartbeat (VM was lost)
    SCIART_KEEP_DONE=1
"""

from __future__ import annotations

import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

REPO_DIR = Path(os.environ.get("SCIART_REPO_DIR", "/content/worldsplat-prune"))
BRANCH = os.environ.get("SCIART_BRANCH", "simplify/paper-method")
REPO_URL = os.environ.get(
    "SCIART_REPO_URL",
    "https://github.com/satyaba/worldsplat-prune.git")


def _log(msg: str) -> None:
    print(f"[bootstrap] {msg}", flush=True)


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    _log("$ " + " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def main() -> None:
    if not Path("/content/drive/MyDrive").exists():
        raise SystemExit(
            "Google Drive is not mounted. Run `colab drivemount -s <session>` "
            "(or the notebook mount cell) before starting the job.")

    if REPO_DIR.exists() and not (REPO_DIR / ".git").exists():
        _log(f"removing non-git directory {REPO_DIR}")
        shutil.rmtree(REPO_DIR, ignore_errors=True)

    if not REPO_DIR.exists():
        _log(f"cloning {REPO_URL} ({BRANCH}) -> {REPO_DIR}")
        _run(["git", "clone", "-b", BRANCH, REPO_URL, str(REPO_DIR)])
    else:
        _log(f"updating {REPO_DIR} to origin/{BRANCH}")
        _run(["git", "-C", str(REPO_DIR), "fetch", "origin", BRANCH])
        _run(["git", "-C", str(REPO_DIR), "checkout", BRANCH])
        _run(["git", "-C", str(REPO_DIR), "reset", "--hard",
              f"origin/{BRANCH}"])

    os.chdir(REPO_DIR)
    sys.path.insert(0, str(REPO_DIR))
    try:
        head = subprocess.check_output(
            ["git", "-C", str(REPO_DIR), "log", "-1", "--oneline"],
            text=True).strip()
        branch = subprocess.check_output(
            ["git", "-C", str(REPO_DIR), "rev-parse", "--abbrev-ref", "HEAD"],
            text=True).strip()
        _log(f"VM repo: {branch} | {head}")
    except Exception as exc:
        _log(f"warning: could not read VM git HEAD: {exc}")

    job = REPO_DIR / "scripts" / "sciart_job.py"
    if not job.exists():
        raise SystemExit(
            f"{job} is missing. Push the branch that contains the headless "
            f"job scripts (currently {BRANCH}).")

    argv = [str(job), "supervise"]
    phase = os.environ.get("SCIART_PHASE")
    if phase:
        argv += ["--phase", phase]
    if os.environ.get("SCIART_FORCE") == "1":
        argv.append("--force")
    if os.environ.get("SCIART_KEEP_DONE") == "1":
        argv.append("--keep-done")
    if os.environ.get("SCIART_ONLY"):
        for pat in os.environ["SCIART_ONLY"].split(","):
            if pat.strip():
                argv += ["--only", pat.strip()]

    _log("running: " + " ".join(argv))
    sys.argv = argv
    runpy.run_path(str(job), run_name="__main__")


if __name__ == "__main__":
    main()
