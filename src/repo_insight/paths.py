# paths.py
"""Keeping file access inside the repository.

Paths reach this code from places that are not trustworthy: an index file that
came with a cloned repository, a symlink inside one, an argument from an agent.
Everything that opens a file by such a path goes through `inside`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional


def inside(root: str | Path, relative: str | Path) -> Optional[Path]:
    """*relative* resolved under *root*, or None if it would land outside it.

    Symlinks are followed before checking, so a link out of the repository is
    outside it.
    """
    root = Path(root).resolve()
    try:
        candidate = (root / relative).resolve()
    except (OSError, RuntimeError, ValueError):        # loops, NUL bytes, over-long names
        return None
    if candidate == root or root in candidate.parents:
        return candidate
    return None


__all__ = ["inside"]
