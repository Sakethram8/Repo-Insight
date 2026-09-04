# parse/__init__.py
"""Language dispatch and file discovery for the parse layer."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Iterator, Optional

from tree_sitter import Language, Parser

from ..model import ParsedFile
from .javascript import parse_javascript
from .python import PY_LANGUAGE, parse_python

logger = logging.getLogger(__name__)

# Directories that never contain first-party source worth mapping.
SKIP_DIRS = frozenset({
    "__pycache__", ".git", ".hg", ".svn", ".venv", "venv", "env", "node_modules",
    "dist", "build", ".next", ".nuxt", "out", "target", "vendor", "third_party",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", ".tox", "site-packages",
    ".repo-insight", "coverage", ".idea", ".vscode", "migrations",
})

_JS_LANGUAGE: Optional[Language] = None
_TS_LANGUAGE: Optional[Language] = None
_TSX_LANGUAGE: Optional[Language] = None

try:
    import tree_sitter_javascript as tsjavascript

    _JS_LANGUAGE = Language(tsjavascript.language())
except ImportError:  # pragma: no cover - depends on optional install
    logger.info("tree-sitter-javascript not installed; .js/.jsx files will be skipped")

try:
    import tree_sitter_typescript as tstypescript

    _TS_LANGUAGE = Language(tstypescript.language_typescript())
    _TSX_LANGUAGE = Language(tstypescript.language_tsx())
except ImportError:  # pragma: no cover - depends on optional install
    logger.info("tree-sitter-typescript not installed; .ts/.tsx files will be skipped")


# extension → (language label, tree-sitter Language or None)
_EXTENSIONS: dict[str, tuple[str, Optional[Language]]] = {
    ".py":  ("python", PY_LANGUAGE),
    ".pyi": ("python", PY_LANGUAGE),
    ".js":  ("javascript", _JS_LANGUAGE),
    ".jsx": ("javascript", _JS_LANGUAGE),
    ".mjs": ("javascript", _JS_LANGUAGE),
    ".cjs": ("javascript", _JS_LANGUAGE),
    ".ts":  ("typescript", _TS_LANGUAGE),
    ".tsx": ("typescript", _TSX_LANGUAGE),
}

SUPPORTED_EXTENSIONS = frozenset(ext for ext, (_, lang) in _EXTENSIONS.items() if lang is not None)

_parsers: dict[str, Parser] = {}


def _parser_for(ext: str) -> tuple[str, Parser]:
    label, language = _EXTENSIONS.get(ext, (None, None))
    if language is None:
        raise ValueError(f"unsupported extension: {ext!r}")
    key = f"{label}:{ext}"
    if key not in _parsers:
        _parsers[key] = Parser(language)
    return label, _parsers[key]


def language_of(path: str | Path) -> Optional[str]:
    """Return the language label for a path, or None if it isn't parseable."""
    label, language = _EXTENSIONS.get(Path(path).suffix, (None, None))
    return label if language is not None else None


def parse_file(file_path: Path, repo_root: Path) -> ParsedFile:
    """Parse one source file. Never raises on malformed source — tree-sitter
    error-recovers, and unreadable files come back with parse_error set."""
    file_path = Path(file_path)
    repo_root = Path(repo_root)
    rel_path = str(file_path.relative_to(repo_root)).replace("\\", "/")

    label, parser = _parser_for(file_path.suffix)

    try:
        source_bytes = file_path.read_bytes()
    except OSError as exc:
        return ParsedFile(file_path=rel_path, language=label, parse_error=str(exc))

    if label == "python":
        return parse_python(source_bytes, rel_path, parser)
    return parse_javascript(source_bytes, rel_path, parser, label)


def iter_source_files(repo_root: Path, extensions: Optional[set[str]] = None) -> Iterator[Path]:
    """Yield parseable source files under *repo_root*.

    Inside a git repository this defers to `git ls-files`, so .gitignore is
    honoured for free and vendored trees stay out. Falls back to a filesystem
    walk otherwise.
    """
    repo_root = Path(repo_root).resolve()
    wanted = extensions if extensions is not None else set(SUPPORTED_EXTENSIONS)

    tracked = _git_listed_files(repo_root)
    if tracked is not None:
        for rel in tracked:
            path = repo_root / rel
            if path.suffix not in wanted:
                continue
            if any(part in SKIP_DIRS for part in Path(rel).parts):
                continue
            if path.is_file():
                yield path
        return

    for path in sorted(repo_root.rglob("*")):
        if path.suffix not in wanted or not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.relative_to(repo_root).parts):
            continue
        yield path


def _git_listed_files(repo_root: Path) -> Optional[list[str]]:
    """Files git knows about (tracked + untracked-but-not-ignored), or None."""
    try:
        out = subprocess.run(
            ["git", "-C", str(repo_root), "ls-files", "--cached", "--others",
             "--exclude-standard"],
            capture_output=True, text=True, timeout=30, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return sorted({line for line in out.stdout.splitlines() if line.strip()})


def parse_directory(repo_root: Path, extensions: Optional[set[str]] = None) -> list[ParsedFile]:
    """Parse every supported source file under *repo_root*."""
    results: list[ParsedFile] = []
    for source_file in iter_source_files(repo_root, extensions):
        try:
            results.append(parse_file(source_file, Path(repo_root)))
        except (ValueError, OSError) as exc:
            logger.debug("skipping %s: %s", source_file, exc)
    return results


__all__ = [
    "SKIP_DIRS",
    "SUPPORTED_EXTENSIONS",
    "iter_source_files",
    "language_of",
    "parse_directory",
    "parse_file",
]
