# agents/base.py
"""What every agent connector shares.

A connector knows three things about one coding agent: whether it is installed,
where its MCP configuration lives for each scope, and how to add or remove the
repo-insight entry without disturbing anything else in that configuration.

File edits parse, merge and rewrite. They never touch another server's entry,
keep a one-time backup of the original file, and refuse to rewrite a file whose
comments they would lose — returning the snippet to paste instead.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import tomlkit

SERVER_NAME = "repo-insight"
PROJECT = "project"
USER = "user"
BACKUP_SUFFIX = ".repo-insight.bak"


# ---------------------------------------------------------------------------
# The machine and the server being registered
# ---------------------------------------------------------------------------


def _run(argv: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(argv, capture_output=True, text=True, timeout=60, encoding="utf-8", errors="replace")


@dataclass
class Host:
    """The parts of the machine a connector looks at. Swapped out in tests."""

    home: Path
    environ: Mapping[str, str]
    platform: str = sys.platform
    which: Callable[[str], Optional[str]] = shutil.which
    run: Callable[[list[str]], subprocess.CompletedProcess] = _run

    @classmethod
    def current(cls) -> "Host":
        return cls(home=Path.home(), environ=os.environ)


@dataclass
class ServerSpec:
    """How to launch the MCP server.

    *repo* is None when the agent starts servers inside the project directory,
    so one registration serves every repository. Otherwise it pins the server
    to one repository.
    """

    command: str
    repo: Optional[str] = None
    env: dict[str, str] = field(default_factory=dict)
    name: str = SERVER_NAME
    base_args: tuple[str, ...] = ("-m", "repo_insight.mcp")
    python: Optional[str] = None

    @classmethod
    def local(cls, repo: Optional[str | Path] = None) -> "ServerSpec":
        """The server as installed in this interpreter."""
        return cls(command=sys.executable, repo=str(repo) if repo is not None else None)

    @classmethod
    def portable(cls, repo: Optional[str | Path] = None) -> "ServerSpec":
        """A machine-independent entry (`repo-insight serve`) for shared configs."""
        return cls(command="repo-insight", repo=str(repo) if repo is not None else None,
                   base_args=("serve",), python=sys.executable)

    @property
    def hook_python(self) -> str:
        """Interpreter for local-only hook files (`-m repo_insight.hooks`)."""
        return self.python or self.command

    @property
    def args(self) -> list[str]:
        args = list(self.base_args)
        if self.repo is not None:
            args += ["--repo", self.repo]
        return args

    def pinned(self, repo: str | Path) -> "ServerSpec":
        return ServerSpec(command=self.command, repo=str(repo), env=dict(self.env),
                          name=self.name, base_args=self.base_args, python=self.python)

    def entry(self, **extra: Any) -> dict[str, Any]:
        """The common `{command, args, env}` shape most agents use."""
        data: dict[str, Any] = {**extra, "command": self.command, "args": self.args}
        if self.env:
            data["env"] = dict(self.env)
        return data


@dataclass
class Detection:
    installed: bool
    evidence: str = ""


@dataclass
class Outcome:
    """What a connector did, or would do under a dry run."""

    agent: str
    scope: str
    target: str                 # the config file, or the command that was run
    action: str                 # created | updated | unchanged | removed | absent | manual | failed
    diff: str = ""
    snippet: str = ""           # what to add by hand, when action is "manual"
    notes: list[str] = field(default_factory=list)
    dry_run: bool = False

    @property
    def ok(self) -> bool:
        return self.action not in ("manual", "failed")


def same_entry(existing: Any, entry: Mapping[str, Any]) -> bool:
    """Whether an existing entry already launches the server the same way.

    Keys the agent adds on its own (a type field, timeouts) don't count.
    """
    if not isinstance(existing, Mapping):
        return False
    return (existing.get("command") == entry.get("command")
            and list(existing.get("args") or []) == list(entry.get("args") or [])
            and dict(existing.get("env") or {}) == dict(entry.get("env") or {}))


# ---------------------------------------------------------------------------
# Config file formats
# ---------------------------------------------------------------------------


class Unwritable(Exception):
    """The file exists but can't be rewritten safely."""


class JsonServers:
    """A JSON file holding servers under one top-level key."""

    def __init__(self, key: str = "mcpServers"):
        self.key = key

    def parse(self, text: str) -> dict:
        if not text.strip():
            return {}
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            try:
                json.loads(_strip_jsonc(text))
            except json.JSONDecodeError:
                raise Unwritable("is not valid JSON")
            raise Unwritable("contains comments, which rewriting would drop")
        if not isinstance(data, dict):
            raise Unwritable("does not hold a JSON object")
        if not isinstance(data.get(self.key, {}), dict):
            raise Unwritable(f'has a "{self.key}" value that is not an object')
        return data

    def read(self, text: str) -> dict:
        """Parse for reading only, tolerating comments."""
        try:
            return self.parse(text)
        except Unwritable:
            try:
                data = json.loads(_strip_jsonc(text))
            except json.JSONDecodeError:
                raise Unwritable("is not valid JSON")
            if not isinstance(data, dict) or not isinstance(data.get(self.key, {}), dict):
                raise Unwritable("does not hold a JSON object")
            return data

    def get(self, doc: dict, name: str) -> Any:
        return (doc.get(self.key) or {}).get(name)

    def put(self, doc: dict, name: str, entry: dict) -> None:
        doc.setdefault(self.key, {})[name] = entry

    def delete(self, doc: dict, name: str) -> None:
        del doc[self.key][name]

    def dump(self, doc: dict, original: str = "") -> str:
        return _dump_json(doc, _json_indent(original)) + "\n"

    def snippet(self, name: str, entry: dict) -> str:
        return json.dumps({self.key: {name: entry}}, indent=2)


class TomlServers:
    """A TOML file holding servers as `[<table>.<name>]` tables."""

    def __init__(self, table: str = "mcp_servers"):
        self.table = table

    def parse(self, text: str) -> tomlkit.TOMLDocument:
        try:
            doc = tomlkit.parse(text)
        except tomlkit.exceptions.ParseError as exc:
            raise Unwritable(f"is not valid TOML ({exc})")
        if self.table in doc and not isinstance(doc[self.table], dict):
            raise Unwritable(f"has a {self.table} value that is not a table")
        return doc

    read = parse

    def get(self, doc: tomlkit.TOMLDocument, name: str) -> Any:
        servers = doc.get(self.table)
        found = servers.get(name) if servers is not None else None
        return found.unwrap() if hasattr(found, "unwrap") else found

    def put(self, doc: tomlkit.TOMLDocument, name: str, entry: dict) -> None:
        if self.table not in doc:
            doc[self.table] = tomlkit.table(is_super_table=True)
        table = tomlkit.table()
        for key, value in entry.items():
            if not isinstance(value, dict):
                table[key] = value
        for key, value in entry.items():
            if isinstance(value, dict):
                table[key] = value
        doc[self.table][name] = table

    def delete(self, doc: tomlkit.TOMLDocument, name: str) -> None:
        del doc[self.table][name]
        if not doc[self.table]:
            del doc[self.table]

    def dump(self, doc: tomlkit.TOMLDocument, original: str = "") -> str:
        # Removing a table leaves its blank separator line behind.
        text = tomlkit.dumps(doc).rstrip("\n")
        return text + "\n" if text else ""

    def snippet(self, name: str, entry: dict) -> str:
        doc = tomlkit.document()
        self.put(doc, name, entry)
        return tomlkit.dumps(doc).strip()


def _strip_jsonc(text: str) -> str:
    """Remove // and /* */ comments outside strings, and trailing commas."""
    out, i, in_string = [], 0, False
    while i < len(text):
        char = text[i]
        if in_string:
            out.append(char)
            if char == "\\" and i + 1 < len(text):
                out.append(text[i + 1])
                i += 1
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
            out.append(char)
        elif text.startswith("//", i):
            end = text.find("\n", i)
            i = len(text) if end == -1 else end
            continue
        elif text.startswith("/*", i):
            end = text.find("*/", i + 2)
            i = len(text) if end == -1 else end + 2
            continue
        else:
            out.append(char)
        i += 1
    return re.sub(r",(\s*[}\]])", r"\1", "".join(out))


def _dump_json(value: Any, indent: int, level: int = 0) -> str:
    """JSON the way people write MCP configs: nested objects on their own lines,
    short arrays of plain values kept on one line."""
    pad, inner = " " * (indent * level), " " * (indent * (level + 1))
    if isinstance(value, dict):
        if not value:
            return "{}"
        items = [f"{inner}{json.dumps(key, ensure_ascii=False)}: {_dump_json(item, indent, level + 1)}"
                 for key, item in value.items()]
        return "{\n" + ",\n".join(items) + f"\n{pad}}}"
    if isinstance(value, list):
        if not any(isinstance(item, (dict, list)) for item in value):
            flat = json.dumps(value, ensure_ascii=False)
            if len(flat) + len(inner) <= 100:
                return flat
        if not value:
            return "[]"
        items = [inner + _dump_json(item, indent, level + 1) for item in value]
        return "[\n" + ",\n".join(items) + f"\n{pad}]"
    return json.dumps(value, ensure_ascii=False)


def _json_indent(original: str) -> int:
    """Keep the file's own indentation when there is one."""
    match = re.search(r"\n( +)\S", original)
    return len(match.group(1)) if match else 2


# ---------------------------------------------------------------------------
# Connectors
# ---------------------------------------------------------------------------


class Connector:
    """One coding agent."""

    id: str = ""
    display_name: str = ""
    aliases: tuple[str, ...] = ()
    scopes: tuple[str, ...] = (PROJECT, USER)
    binaries: tuple[str, ...] = ()
    home_markers: tuple[str, ...] = ()      # paths under $HOME that show it is installed
    # Whether the agent is known to start MCP servers inside the project it is
    # working on. If not, a user-scope entry still names no repository — a pinned
    # one would silently answer about the wrong project — and the server asks the
    # agent to pass `repo` when it can't tell where it is.
    launches_in_project_dir: bool = True

    def __init__(self, host: Optional[Host] = None):
        self.host = host or Host.current()

    def detect(self) -> Detection:
        for binary in self.binaries:
            path = self.host.which(binary)
            if path:
                return Detection(True, path)
        for marker in self.home_markers:
            path = self.host.home / marker
            if path.exists():
                return Detection(True, str(path))
        return Detection(False)

    @property
    def default_scope(self) -> str:
        return self.scopes[0]

    def spec_for(self, spec: ServerSpec, scope: str, repo_root: Path) -> tuple[ServerSpec, list[str]]:
        """Adapt the server spec to this agent and scope; also returns notes."""
        if scope == PROJECT:
            return spec.pinned(repo_root), []
        if not self.launches_in_project_dir:
            return spec, [
                f"{self.display_name} may start servers outside the project; if so, the "
                "server asks the agent to pass the repository path with each call"
            ]
        return spec, []

    def install(self, spec: ServerSpec, scope: str, repo_root: Path,
                dry_run: bool = False, hooks: bool = False, briefing: bool = True) -> Outcome:
        raise NotImplementedError

    def remove(self, scope: str, repo_root: Path, dry_run: bool = False,
               name: str = SERVER_NAME) -> Outcome:
        raise NotImplementedError

    def registered(self, scope: str, repo_root: Path, name: str = SERVER_NAME) -> Optional[dict]:
        """The current entry for the server in *scope*, if any."""
        raise NotImplementedError

    def _check_scope(self, scope: str) -> None:
        if scope not in self.scopes:
            raise ValueError(f"{self.display_name} has no {scope} scope "
                             f"(supported: {', '.join(self.scopes)})")


class FileConnector(Connector):
    """An agent configured through a JSON or TOML file."""

    format: JsonServers | TomlServers = JsonServers()

    def config_path(self, scope: str, repo_root: Path) -> Path:
        raise NotImplementedError

    def render(self, spec: ServerSpec, scope: str) -> dict:
        """This agent's entry for *spec*."""
        return spec.entry()

    def install(self, spec: ServerSpec, scope: str, repo_root: Path,
                dry_run: bool = False, hooks: bool = False, briefing: bool = True) -> Outcome:
        self._check_scope(scope)
        spec, notes = self.spec_for(spec, scope, repo_root)
        entry = self.render(spec, scope)
        path = self.config_path(scope, repo_root)
        outcome = self._edit(path, scope, dry_run, lambda doc: self._put(doc, spec.name, entry))
        if outcome.action == "manual":
            outcome.snippet = self.format.snippet(spec.name, entry)
        outcome.notes = notes + outcome.notes
        return outcome

    def remove(self, scope: str, repo_root: Path, dry_run: bool = False,
               name: str = SERVER_NAME) -> Outcome:
        self._check_scope(scope)
        path = self.config_path(scope, repo_root)
        return self._edit(path, scope, dry_run, lambda doc: self._delete(doc, name))

    def registered(self, scope: str, repo_root: Path, name: str = SERVER_NAME) -> Optional[dict]:
        path = self.config_path(scope, repo_root)
        if not path.exists():
            return None
        try:
            found = self.format.get(self.format.read(path.read_text(encoding="utf-8")), name)
        except Unwritable:
            return None
        return found if isinstance(found, dict) else None

    # -- editing -------------------------------------------------------------

    def _put(self, doc: Any, name: str, entry: dict) -> str:
        existing = self.format.get(doc, name)
        if same_entry(existing, entry):
            return "unchanged"
        self.format.put(doc, name, entry)
        return "updated" if existing is not None else "created"

    def _delete(self, doc: Any, name: str) -> str:
        if self.format.get(doc, name) is None:
            return "absent"
        self.format.delete(doc, name)
        return "removed"

    def _edit(self, path: Path, scope: str, dry_run: bool,
              change: Callable[[Any], str]) -> Outcome:
        outcome = Outcome(agent=self.id, scope=scope, target=str(path), action="", dry_run=dry_run)
        original = path.read_text(encoding="utf-8") if path.exists() else ""
        try:
            doc = self.format.parse(original)
        except Unwritable as exc:
            outcome.action = "manual"
            outcome.notes.append(f"{path} {exc}; add the entry by hand")
            return outcome

        outcome.action = change(doc)
        if outcome.action in ("unchanged", "absent"):
            return outcome

        updated = self.format.dump(doc, original)
        outcome.diff = "".join(difflib.unified_diff(
            original.splitlines(keepends=True), updated.splitlines(keepends=True),
            fromfile=str(path), tofile=str(path),
        ))
        if not dry_run:
            _write(path, original, updated)
        return outcome


def _write(path: Path, original: str, updated: str) -> None:
    """Back up the first version we touch, then replace the file atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    backup = path.with_name(path.name + BACKUP_SUFFIX)
    if path.exists() and not backup.exists():
        backup.write_text(original, encoding="utf-8")
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(updated, encoding="utf-8")
    os.replace(temp, path)


__all__ = [
    "Host", "ServerSpec", "Detection", "Outcome", "Connector", "FileConnector",
    "JsonServers", "TomlServers", "Unwritable", "same_entry",
    "SERVER_NAME", "PROJECT", "USER", "BACKUP_SUFFIX",
]
