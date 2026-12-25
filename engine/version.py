"""Which version of the engine made a result."""

from __future__ import annotations

import subprocess
from pathlib import Path


def engine_commit() -> str:
    root = Path(__file__).resolve().parent.parent

    def git(*args: str) -> str:
        res = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True)
        return res.stdout.strip()

    try:
        dirty = git("status", "--porcelain", "--", "engine")
        return git("rev-parse", "HEAD") + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
