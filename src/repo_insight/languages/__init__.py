# languages/__init__.py
"""The languages the map understands, each behind a LanguageAdapter (base.py).

    from repo_insight.languages import registry
    adapter = registry.for_path("src/app.ts")        # TypeScriptAdapter
    registry.extensions()                             # what can be parsed here

Adding a language is one adapter registered here; the graph, search, ranking and
MCP layers do not change.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

from .base import InProcessRecorder, Key, LanguageAdapter, Pairs
from .go import GoAdapter
from .javascript import JavaScriptAdapter, NodeRecorder, TypeScriptAdapter
from .python import PythonAdapter, PythonRecorder
from .typed import TypedAdapter, typed_adapters


class LanguageRegistry:
    def __init__(self, adapters: Iterable[LanguageAdapter] = ()):
        self._adapters: list[LanguageAdapter] = []
        self._by_extension: dict[str, LanguageAdapter] = {}
        self._grammars: dict[str, object] = {}
        for adapter in adapters:
            self.register(adapter)

    def register(self, adapter: LanguageAdapter) -> None:
        self._adapters = [a for a in self._adapters if a.name != adapter.name] + [adapter]
        for extension in adapter.extensions:
            self._by_extension[extension] = adapter
            self._grammars.pop(extension, None)

    @property
    def adapters(self) -> list[LanguageAdapter]:
        return list(self._adapters)

    def by_name(self, name: str) -> Optional[LanguageAdapter]:
        return next((a for a in self._adapters if a.name == name), None)

    def for_path(self, path: str | Path) -> Optional[LanguageAdapter]:
        """The adapter for *path*, if its grammar is installed."""
        extension = Path(str(path)).suffix
        adapter = self._by_extension.get(extension)
        return adapter if adapter is not None and self.grammar(extension) is not None else None

    def grammar(self, extension: str):
        if extension not in self._grammars:
            adapter = self._by_extension.get(extension)
            self._grammars[extension] = adapter.grammar(extension) if adapter else None
        return self._grammars[extension]

    def extensions(self) -> frozenset[str]:
        """Extensions whose grammar is installed."""
        return frozenset(e for e in self._by_extension if self.grammar(e) is not None)

    def missing_extensions(self) -> dict[str, str]:
        """Extensions of registered adapters whose grammar is not installed."""
        return {e: adapter.name for e, adapter in self._by_extension.items()
                if self.grammar(e) is None}

    def recorders(self) -> list[InProcessRecorder]:
        """Each in-process recorder once (JavaScript and TypeScript share Node's)."""
        seen: dict[str, InProcessRecorder] = {}
        for adapter in self._adapters:
            recorder = adapter.recorder()
            if recorder is not None and recorder.name not in seen:
                seen[recorder.name] = recorder
        return list(seen.values())

    def resolve_imports(self, files, module_map: dict[str, str], repo_root: Path) -> None:
        """Each adapter's resolver over its own files; adapters sharing a resolver (JavaScript
        and TypeScript import each other) run it once over all of theirs."""
        groups: dict[object, tuple[LanguageAdapter, list]] = {}
        for adapter in self._adapters:
            mine = [pf for pf in files if pf.language == adapter.name]
            if not mine:
                continue
            key = getattr(adapter, "family", None) or type(adapter).resolve_imports
            if key in groups:
                groups[key][1].extend(mine)
            else:
                groups[key] = (adapter, mine)
        for adapter, mine in groups.values():
            adapter.resolve_imports(mine, module_map, repo_root)


    def also_reread(self, store, parsed, touched: set[str], current, module_map: dict[str, str]) -> set[str]:
        """Unchanged files an adapter needs read again because of what changed (optional
        adapter method `also_reread`; languages resolved across files, like Go)."""
        extra: set[str] = set()
        for adapter in self._adapters:
            hook = getattr(adapter, "also_reread", None)
            if hook is not None:
                extra |= hook(store, parsed, touched, current, module_map)
        return extra


registry = LanguageRegistry([PythonAdapter(), JavaScriptAdapter(), TypeScriptAdapter(), GoAdapter(),
                             *typed_adapters()])

__all__ = ["LanguageAdapter", "LanguageRegistry", "InProcessRecorder", "registry", "Key", "Pairs",
           "PythonAdapter", "JavaScriptAdapter", "TypeScriptAdapter", "GoAdapter", "TypedAdapter", "PythonRecorder", "NodeRecorder"]
