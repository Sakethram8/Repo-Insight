# languages/base.py
"""What a language brings to the map, behind one interface.

The graph, search, ranking and MCP layers never ask which language a node is in;
everything that depends on it lives in an adapter:

    grammar             the tree-sitter grammar for each of its extensions
    parse_file          source bytes → ParsedFile (functions, classes, calls, imports)
    resolve_imports     after every file is parsed: imports → the modules they name
    recorder            how calls are seen running (observe, trace), or None

Recorders come in two shapes. An in-process recorder (Python's profiler, Node's
sampler) is switched on through the environment of the user's own command, so one
run records every language it starts. A per-test recorder (Go's coverage profiles)
runs the tests itself, one at a time.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Protocol, runtime_checkable

from ..model import ParsedFile

# A function as a recorder sees it: (file relative to the repository, first line, name).
Key = tuple[str, int, str]
Pairs = dict[tuple[Key, Key], int]          # caller → callee → times seen


@runtime_checkable
class InProcessRecorder(Protocol):
    name: str                                # recorders shared by languages are set up once

    def prepare(self, hook_dir: Path, out_dir: Path, env: dict[str, str]) -> None:
        """Write what the command's processes load, and point *env* at it."""

    def pairs(self, out_dir: Path, repo_root: Path) -> tuple[Pairs, int]:
        """(caller → callee pairs inside the repository, processes recorded)."""


@runtime_checkable
class LanguageAdapter(Protocol):
    name: str                                # the language label nodes carry
    extensions: tuple[str, ...]
    supports_runtime_trace: bool

    def grammar(self, extension: str):
        """The tree-sitter Language for *extension*, or None if its grammar is not installed."""

    def parse_file(self, path: Path | str, content: bytes, parser=None) -> ParsedFile:
        """Parse one file; *path* is relative to the repository."""

    def resolve_imports(self, files: list[ParsedFile], module_map: dict[str, str],
                        repo_root: Path) -> None:
        """Point this language's imports in *files* at the modules they name, in place."""

    def recorder(self) -> Optional[InProcessRecorder]:
        """How calls in this language are seen running, or None."""
