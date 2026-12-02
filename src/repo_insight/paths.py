# paths.py
"""Keeping file access inside the repository.

Paths reach this code from places that are not trustworthy: an index file that
came with a cloned repository, a symlink inside one, an argument from an agent.
Everything that opens a file by such a path goes through `inside`.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Mapping, Optional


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


__all__ = ["inside", "launchable", "child_env", "is_secret_name"]


def launchable(command: list[str], env: Optional[Mapping[str, str]] = None) -> list[str]:
    """*command* as the operating system can start it. On Windows `npm`, `npx` and most
    tools are `npm.cmd` or `.exe` files a shell would find through PATHEXT but process
    creation does not: look the program up on the command's own PATH."""
    if os.name != "nt" or not command:
        return command
    found = shutil.which(command[0], path=(env or os.environ).get("PATH"))
    return [found, *command[1:]] if found else command


# Credentials an agent-written test command (trace_failing_test) must not see: the MCP
# server's environment holds the user's keys. Commands the user runs from the CLI
# (observe, trace) keep their whole environment.
_SECRET_SUFFIXES = ("_API_KEY", "_TOKEN", "_SECRET", "_PASSWORD")
_SECRET_PREFIXES = ("AWS_", "ANTHROPIC_", "OPENAI_", "GITHUB_", "GH_")
_SECRET_NAMES = {"GOOGLE_API_KEY", "GEMINI_API_KEY",
                 "REPO_INSIGHT_SUMMARY_KEY", "REPO_INSIGHT_EMBED_KEY"}


def is_secret_name(name: str) -> bool:
    upper = name.upper()
    return (upper in _SECRET_NAMES or upper.endswith(_SECRET_SUFFIXES)
            or upper.startswith(_SECRET_PREFIXES))


def child_env(base: Optional[Mapping[str, str]] = None) -> dict[str, str]:
    """The environment for a user's test command: *base* (default os.environ) without
    API keys, tokens, secrets, passwords or cloud credentials."""
    return {k: v for k, v in (os.environ if base is None else base).items()
            if not is_secret_name(k)}
