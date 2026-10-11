# parse/__init__.py
"""Language dispatch and file discovery for the parse layer."""

from __future__ import annotations

import logging
import os
import re
import subprocess
from pathlib import Path
from typing import Iterator, Optional

from tree_sitter import Language, Parser

from ..model import ParsedFile
from ..paths import inside
from .javascript import parse_javascript
from .python import PY_LANGUAGE, parse_python

logger = logging.getLogger(__name__)

# Never first-party source, whoever committed it.
ALWAYS_SKIP = frozenset({
    "__pycache__", ".git", ".hg", ".svn", ".venv", "venv", "node_modules",
    ".next", ".nuxt", "vendor", "third_party", ".mypy_cache", ".pytest_cache",
    ".ruff_cache", ".tox", "site-packages", ".repo-insight", ".idea", ".vscode",
})
# Usually build output, but also ordinary package names (pypa's `build`,
# coverage.py's `coverage`). Left out unless git tracks the file: a project that
# commits them is saying they are its own.
USUALLY_GENERATED = frozenset({"dist", "build", "out", "target", "env", "coverage"})
SKIP_DIRS = ALWAYS_SKIP | USUALLY_GENERATED
# Django-style generated migrations (0001_initial.py). The folder name alone is
# not enough: django/db/migrations is the migration framework itself.
_GENERATED_MIGRATION = re.compile(r"^\d{4}_\w*\.py$")


def _left_out(parts: tuple[str, ...], tracked: bool) -> bool:
    folders = parts[:-1]
    if any(part in ALWAYS_SKIP for part in folders):
        return True
    if not tracked and any(part in USUALLY_GENERATED for part in folders):
        return True
    return "migrations" in folders and bool(_GENERATED_MIGRATION.match(parts[-1]))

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

    label, _ = _parser_for(file_path.suffix)

    try:
        source_bytes = file_path.read_bytes()
    except OSError as exc:
        return ParsedFile(file_path=rel_path, language=label, parse_error=str(exc))
    return parse_source(source_bytes, rel_path)


def parse_source(source_bytes: bytes, rel_path: str) -> ParsedFile:
    """Parse source that is not (or not only) on disk, e.g. a file at a git revision."""
    label, parser = _parser_for(Path(rel_path).suffix)
    if label == "python":
        return parse_python(source_bytes, rel_path, parser)
    return parse_javascript(source_bytes, rel_path, parser, label)


# Files past this size are bundles, generated tables or data, not code someone
# reads: they cost seconds to parse and add nothing to the map.
MAX_FILE_BYTES = int(os.environ.get("REPO_INSIGHT_MAX_FILE_BYTES", 2_000_000))


def _worth_parsing(path: Path, skipped: Optional[list[str]], rel: str) -> bool:
    if ".min." in path.name:
        reason = "minified"
    else:
        try:
            size = path.stat().st_size
        except OSError:
            return True                       # let the parser report it
        if size <= MAX_FILE_BYTES:
            return True
        reason = f"{size / 1e6:.1f} MB, over the {MAX_FILE_BYTES / 1e6:.0f} MB limit"
    if skipped is not None:
        skipped.append(f"{rel}: {reason}")
    return False


def iter_source_files(repo_root: Path, extensions: Optional[set[str]] = None,
                      skipped: Optional[list[str]] = None) -> Iterator[Path]:
    """Yield parseable source files under *repo_root*.

    Inside a git repository this defers to `git ls-files`, so .gitignore is
    honoured for free and vendored trees stay out. Falls back to a filesystem
    walk otherwise. Oversized and minified files are left out, and named in
    *skipped* when a list is given.
    """
    repo_root = Path(repo_root).resolve()
    wanted = extensions if extensions is not None else set(SUPPORTED_EXTENSIONS)

    # Resolving a path touches the disk once per component, and the staleness check
    # walks every file every few seconds. Folders are resolved once each; a file is
    # resolved only when it is itself a link.
    folder_ok: dict[Path, bool] = {repo_root: True}

    def within(path: Path, rel: str) -> bool:
        folder = path.parent
        if folder not in folder_ok:
            folder_ok[folder] = inside(repo_root, folder) is not None
        return folder_ok[folder] and (not path.is_symlink() or inside(repo_root, rel) is not None)

    listed = _git_listed_files(repo_root)
    if listed is not None:
        committed: Optional[set[str]] = None
        for rel in listed:
            path = repo_root / rel
            if path.suffix not in wanted:
                continue
            parts = Path(rel).parts
            if committed is None and any(part in USUALLY_GENERATED for part in parts[:-1]):
                committed = _git_listed_files(repo_root, only_tracked=True) or set()   # asked once, and only if needed
            if _left_out(parts, tracked=committed is not None and rel in committed):
                continue
            if path.is_file() and within(path, rel) and _worth_parsing(path, skipped, rel):
                yield path
        return

    for path in sorted(repo_root.rglob("*")):
        if path.suffix not in wanted or not path.is_file():
            continue
        if _left_out(path.relative_to(repo_root).parts, tracked=False):
            continue
        # A link (or a file under a linked folder) that leads out of the repo
        # is someone else's code, and possibly someone else's secrets.
        rel = str(path.relative_to(repo_root))
        if not within(path, rel):
            continue
        if _worth_parsing(path, skipped, rel):
            yield path


def _git_listed_files(repo_root: Path, only_tracked: bool = False) -> Optional[list[str]]:
    """Files git knows about (tracked + untracked-but-not-ignored), or None."""
    which = ["--cached"] if only_tracked else ["--cached", "--others", "--exclude-standard"]
    try:
        out = subprocess.run(
            ["git", "-C", str(repo_root), "ls-files", *which],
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
    "parse_source",
]
