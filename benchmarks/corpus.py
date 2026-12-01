# benchmarks/corpus.py
"""Real repositories to measure against, pinned so numbers are comparable.

    python -m benchmarks.corpus [DIR]      # clone what is missing, print the paths

These are projects SWE-bench draws its tasks from, so measuring them is also the
groundwork for the agent benchmark. Clones are shallow and go to DIR (default
~/.cache/repo-insight/corpus), never into this repository.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

CORPUS = [            # name, url, tag
    ("requests", "https://github.com/psf/requests", "v2.32.3"),
    ("flask", "https://github.com/pallets/flask", "3.0.3"),
    ("pytest", "https://github.com/pytest-dev/pytest", "8.3.3"),
    ("scikit-learn", "https://github.com/scikit-learn/scikit-learn", "1.5.2"),
    ("sympy", "https://github.com/sympy/sympy", "sympy-1.13.3"),
    ("django", "https://github.com/django/django", "5.1.2"),
]
DEFAULT_DIR = Path.home() / ".cache" / "repo-insight" / "corpus"


def ensure(directory: Path = DEFAULT_DIR, names: list[str] | None = None) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, url, tag in CORPUS:
        if names and name not in names:
            continue
        target = directory / name
        if not (target / ".git").exists():
            print(f"cloning {name} at {tag} …", file=sys.stderr)
            result = subprocess.run(["git", "clone", "--quiet", "--depth", "1", "--branch", tag,
                                     url, str(target)], capture_output=True, text=True, encoding="utf-8", errors="replace")
            if result.returncode != 0:
                print(f"  {name}: {result.stderr.strip().splitlines()[-1][:160]}", file=sys.stderr)
                continue
        paths.append(target)
    return paths


if __name__ == "__main__":
    for path in ensure(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DIR):
        print(path)
