"""Record local launch context. Command arguments may contain local paths."""

import platform
import subprocess
import sys
from pathlib import Path

from .data import sha


def provenance():
    def git(*args):
        return subprocess.check_output(
            ["git", *args], text=True, stderr=subprocess.DEVNULL
        ).strip()

    try:
        commit = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain"))
    except (OSError, subprocess.CalledProcessError):
        commit = dirty = None

    return {
        "commit": commit,
        "dirty": dirty,
        "python": platform.python_version(),
        "platform": platform.system(),
        "architecture": platform.machine(),
        "command": sys.orig_argv,
        "sha256": {
            name: sha(Path(name)) for name in ("uv.lock", "baseline-manifest.json")
        },
    }
