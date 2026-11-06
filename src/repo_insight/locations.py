# locations.py
"""Where Repo-Insight keeps what it writes about a repository: outside it.

A map holds every name, docstring, summary and route in the code. Inside the
repository it could be committed, packed into an image or archive, or served
with the code, and one that arrived with a clone would be read as if we had
built it. So each repository gets a private folder (700) in the user's data
folder: $REPO_INSIGHT_DATA_DIR, else $XDG_DATA_HOME/repo-insight, else
~/.local/share/repo-insight; then maps/<folder name>-<hash of its path>/.
"""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

DATA_DIR_ENV = "REPO_INSIGHT_DATA_DIR"


def maps_home() -> Path:
    configured = os.environ.get(DATA_DIR_ENV)
    if configured:
        base = Path(configured).expanduser()
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "repo-insight"
    return base.resolve() / "maps"


def map_dir(repo_root: str | Path) -> Path:
    """The folder of *repo_root*'s map and its own settings. Keyed by path, so a
    moved checkout starts a fresh map."""
    root = Path(repo_root).resolve()
    digest = hashlib.sha256(str(root).encode("utf-8", "surrogateescape")).hexdigest()[:16]
    name = re.sub(r"[^A-Za-z0-9._-]", "_", root.name)[:60] or "root"
    return maps_home() / f"{name}-{digest}"


def make_private_dir(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(folder, 0o700)
