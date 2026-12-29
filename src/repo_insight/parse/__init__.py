# parse/__init__.py
"""Language dispatch and file discovery for the parse layer."""

from __future__ import annotations

import fnmatch
import logging
import os
import re
import subprocess
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional

from tree_sitter import Parser

from ..model import ParsedFile
from ..paths import inside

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

def _registry():
    from ..languages import registry
    return registry


# What the installed grammars can parse (languages/: one adapter per language).
SUPPORTED_EXTENSIONS = _registry().extensions()

_parsers: dict[str, Parser] = {}


def _parser_for(ext: str) -> tuple[str, Parser]:
    adapter = _registry().for_path("x" + ext)
    if adapter is None:
        raise ValueError(f"unsupported extension: {ext!r}")
    key = f"{adapter.name}:{ext}"
    if key not in _parsers:
        _parsers[key] = Parser(_registry().grammar(ext))
    return adapter.name, _parsers[key]


def language_of(path: str | Path) -> Optional[str]:
    """Return the language label for a path, or None if it isn't parseable."""
    adapter = _registry().for_path(path)
    return adapter.name if adapter is not None else None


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


def _plain_lines(source_bytes: bytes) -> bytes:
    """Windows line ends as \\n: the same file must give the same map wherever it was checked
    out. (Lines and columns stay as they are; nothing keeps byte offsets.)"""
    return source_bytes.replace(b"\r\n", b"\n") if b"\r\n" in source_bytes else source_bytes


def parse_source(source_bytes: bytes, rel_path: str) -> ParsedFile:
    """Parse source that is not (or not only) on disk, e.g. a file at a git revision."""
    source_bytes = _plain_lines(source_bytes)
    label, parser = _parser_for(Path(rel_path).suffix)
    try:
        return _registry().for_path(rel_path).parse_file(rel_path, source_bytes, parser)
    except Exception as exc:                  # our mistake, on a line nobody thought of: not worth the whole map
        if os.environ.get("REPO_INSIGHT_STRICT"):
            raise
        logger.exception("could not read %s", rel_path)
        return ParsedFile(file_path=rel_path, language=label, parse_error=f"{type(exc).__name__}: {exc}")


def read_declarations(source_bytes: bytes, rel_path: str) -> ParsedFile:
    """What a file declares, its function bodies left unread (languages/typed.py: the files
    around the ones that changed)."""
    _, parser = _parser_for(Path(rel_path).suffix)
    source_bytes = _plain_lines(source_bytes)
    return _registry().for_path(rel_path).parse_file(rel_path, source_bytes, parser, bodies=False)


def first_syntax_error(source_bytes: bytes, rel_path: str) -> Optional[int]:
    """The line (from 1) of the first thing the grammar could not read, or None."""
    source_bytes = _plain_lines(source_bytes)
    _, parser = _parser_for(Path(rel_path).suffix)
    choose = getattr(_registry().for_path(rel_path), "parser_for", None)       # a .h file may be C++
    node = (choose(rel_path, source_bytes, parser) if choose else parser).parse(source_bytes).root_node
    if not node.has_error:
        return None
    while not (node.is_error or node.is_missing):
        inner = next((child for child in node.children if child.has_error or child.is_missing), None)
        if inner is None:
            break
        node = inner
    return node.start_point[0] + 1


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


class _Glob:
    """One repo-relative exclude pattern, matched folder by folder.

    Patterns can come from a cloned repository's shared settings, so matching must stay
    cheap whatever they say: translated to one regular expression, `*a*a*a…b` against a
    long file name backtracked for hours. Here `fnmatch` compiles each path segment
    without backtracking, and `**` (any number of folders) goes back only to the last one.

        benchmarks          that file or folder, and everything in it
        benchmarks/**       everything under it
        *.pb.py             a file name, in any folder (no slash)
        src/**/gen_*.py     `*` and `?` never cross a slash; `**` as a whole segment does
    """
    __slots__ = ("segments",)

    def __init__(self, segments: list[Optional[Callable]]):
        self.segments = segments                 # None stands for `**`

    @classmethod
    def parse(cls, pattern: str) -> Optional["_Glob"]:
        pat = pattern.strip().replace("\\", "/")
        while pat.startswith("./"):
            pat = pat[2:]
        parts = [part for part in pat.split("/") if part]
        if not parts:
            return None
        if pat.endswith("/") or not any(ch in pat for ch in "*?"):
            parts.append("**")                   # a plain name also covers what is in it
        elif len(parts) == 1 and "/" not in pat.lstrip("/"):
            parts.insert(0, "**")                # a file name, wherever it is
        # `[` is an ordinary character here (Next.js names files `[id].tsx`)
        return cls([None if part == "**" else
                    re.compile(fnmatch.translate(part.replace("[", "[[]"))).match for part in parts])

    def matches(self, path_parts: list[str]) -> bool:
        segments, at, here = self.segments, 0, 0
        star = resume = -1                       # the last `**`, and where it stopped eating
        while here < len(path_parts):
            if at < len(segments) and segments[at] is None:
                star, resume = at, here
                at += 1
            elif at < len(segments) and segments[at](path_parts[here]):
                at += 1
                here += 1
            elif star >= 0:
                resume += 1
                at, here = star + 1, resume
            else:
                return False
        return all(segment is None for segment in segments[at:])


def compile_excludes(patterns: Iterable[str]) -> Callable[[str], bool]:
    """A test for repo-relative POSIX paths: does any of *patterns* leave this one out?"""
    globs = [glob for glob in (_Glob.parse(p) for p in patterns if isinstance(p, str)) if glob]
    if not globs:
        return lambda rel: False

    def excluded(rel: str) -> bool:
        parts = rel.split("/")
        return any(glob.matches(parts) for glob in globs)
    return excluded


def iter_source_files(repo_root: Path, extensions: Optional[set[str]] = None,
                      skipped: Optional[list[str]] = None, *,
                      exclude: Optional[Iterable[str]] = None,
                      missing_languages: Optional[dict[str, int]] = None) -> Iterator[Path]:
    """Yield parseable source files under *repo_root*.

    Inside a git repository this defers to `git ls-files`, so .gitignore is
    honoured for free and vendored trees stay out. Falls back to a filesystem
    walk otherwise. Configured `index.exclude` globs (or *exclude*) are left out.
    Oversized and minified files are left out, and named in *skipped* when a list
    is given. Files matching an adapter whose grammar is not installed are counted
    in *missing_languages* when a dict is given.
    """
    from ..config import exclude_patterns

    repo_root = Path(repo_root).resolve()
    reg = _registry()
    wanted = extensions if extensions is not None else set(reg.extensions())
    missing = reg.missing_extensions() if extensions is None and missing_languages is not None else {}
    is_excluded = compile_excludes(exclude_patterns(repo_root) if exclude is None else exclude)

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
            suffix = path.suffix
            if suffix not in wanted and suffix not in missing:
                continue
            rel_posix = rel.replace("\\", "/")
            if is_excluded(rel_posix):
                continue
            parts = Path(rel).parts
            if committed is None and any(part in USUALLY_GENERATED for part in parts[:-1]):
                committed = _git_listed_files(repo_root, only_tracked=True) or set()   # asked once, and only if needed
            if _left_out(parts, tracked=committed is not None and rel in committed):
                continue
            if not (path.is_file() and within(path, rel)):
                continue
            if suffix not in wanted:
                lang = missing[suffix]
                missing_languages[lang] = missing_languages.get(lang, 0) + 1
                continue
            if _worth_parsing(path, skipped, rel):
                yield path
        return

    for path in sorted(repo_root.rglob("*")):
        suffix = path.suffix
        if (suffix not in wanted and suffix not in missing) or not path.is_file():
            continue
        rel = path.relative_to(repo_root).as_posix()
        if is_excluded(rel):
            continue
        if _left_out(path.relative_to(repo_root).parts, tracked=False):
            continue
        # A link (or a file under a linked folder) that leads out of the repo
        # is someone else's code, and possibly someone else's secrets.
        if not within(path, rel):
            continue
        if suffix not in wanted:
            lang = missing[suffix]
            missing_languages[lang] = missing_languages.get(lang, 0) + 1
            continue
        if _worth_parsing(path, skipped, rel):
            yield path


def _git_listed_files(repo_root: Path, only_tracked: bool = False) -> Optional[list[str]]:
    """Files git knows about (tracked + untracked-but-not-ignored), or None."""
    which = ["--cached"] if only_tracked else ["--cached", "--others", "--exclude-standard"]
    try:
        out = subprocess.run(
            ["git", "-C", str(repo_root), "ls-files", *which],
            capture_output=True, text=True, timeout=30, check=False, encoding="utf-8", errors="replace"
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
