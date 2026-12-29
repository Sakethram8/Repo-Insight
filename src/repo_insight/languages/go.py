# languages/go.py
"""Go: tree-sitter-go, packages resolved through go.mod, and per-test coverage.

A Go package is a directory, and any file in it may define what `store.Get()` calls.
So Go calls are resolved here, once every file's declarations are known: the parser
keeps calls as written, and this pass rewrites each one it can place to the id of the
function it reaches.

    m.New()            an import of this module (go.mod) → that directory's New
    helper()           this directory's helper
    r.Find()           the receiver's type → its method (methods may sit in any file)
    r.log.Printf()     a field's declared type → that type's method
    p.Save()           a parameter's declared type → that type's method
    MemRepo{…}         constructing the type

A type whose methods cover an interface's (the module's own interfaces, by name)
gets that interface as a base, so a call through the interface DISPATCHES to it, as
an `implements` would. Imports from outside the module stay external. Calls through local
variables, results and chains (`NewRouter().Handle()`) are followed by value_types.py.

Calls seen running: Go has no in-process sampler here. Each test is run on its own with
`-coverprofile` (Go's own coverage), and the functions its covered blocks fall in are
recorded as reached by that test: what `test --diff`, `who_calls` and `trace` need.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Mapping, Optional

from ..model import ParsedFile

_MODULE = re.compile(r"^\s*module\s+(\S+)", re.M)
_SKIP = {"vendor", "node_modules", ".git", "testdata"}


def go_modules(repo_root: Path) -> list[tuple[str, str]]:
    """(directory relative to the repository, module path) for every go.mod, deepest first."""
    found = []
    for folder, dirs, files in os.walk(repo_root):
        dirs[:] = [d for d in dirs if d not in _SKIP and not d.startswith(".")]
        if "go.mod" in files:
            try:
                match = _MODULE.search((Path(folder) / "go.mod").read_text(errors="replace", encoding="utf-8"))
            except OSError:
                continue
            if match:
                rel = os.path.relpath(folder, repo_root).replace("\\", "/")
                found.append(("" if rel == "." else rel, match.group(1).strip('"')))
    return sorted(found, key=lambda item: -len(item[0]))


def package_dir(import_path: str, modules: list[tuple[str, str]]) -> Optional[str]:
    """The repository directory an import path names, if it is this repository's own."""
    for folder, module in modules:
        if import_path == module or import_path.startswith(module + "/"):
            rest = import_path[len(module):].strip("/")
            return "/".join(p for p in (folder, rest) if p)
    return None


@dataclass
class _Package:
    names: dict[str, str] = field(default_factory=dict)          # top-level name → id
    methods: dict[str, str] = field(default_factory=dict)        # "Type.Method" → id
    variables: dict[str, str] = field(default_factory=dict)      # package-level var → its module's name
    # (Type, field) → (type as written, the file declaring it: its imports read the type)
    fields: dict[tuple[str, str], tuple[str, str]] = field(default_factory=dict)
    embedded: dict[str, list[tuple[str, str]]] = field(default_factory=dict)  # struct → [(type, file)]
    interfaces: dict[str, list[str]] = field(default_factory=dict)     # Type → method names
    structs: set[str] = field(default_factory=set)
    _all: Optional[dict[str, str]] = None

    def all_names(self) -> dict[str, str]:
        if self._all is None:
            self._all = {**self.variables, **self.names}
        return self._all


class _Index:
    def __init__(self, files: dict[str, ParsedFile], module_map: dict[str, str]):
        self.packages: dict[str, _Package] = defaultdict(_Package)
        self.file_imports: dict[str, list] = {}
        for rel, pf in files.items():
            folder = str(PurePosixPath(rel).parent)
            folder = "" if folder == "." else folder
            module = module_map.get(rel)
            if module is None:
                continue
            pkg = self.packages[folder]
            for cls in pf.classes:
                pkg.names.setdefault(cls.name, f"{module}.{cls.name}")
                kind = cls.decorators[0] if cls.decorators else ""
                if kind == "struct":
                    pkg.structs.add(cls.name)
                    pkg.embedded[cls.name] = [(base, rel) for base in cls.bases]
                elif kind == "interface":
                    pkg.interfaces[cls.name] = [f.name for f in pf.functions if f.class_name == cls.name]
            for where, name, _ in pf.value_notes:              # var defaultRouter = New()
                if where == "<module>" and "@" not in name:
                    pkg.variables.setdefault(name, f"{module}.{name}")
            for fn in pf.functions:
                if fn.is_method:
                    pkg.methods.setdefault(fn.qualname, f"{module}.{fn.qualname}")
                else:
                    pkg.names.setdefault(fn.name, f"{module}.{fn.name}")
            for owner, name, kind in pf.field_types:
                pkg.fields[(owner, name)] = (kind, rel)


class GoResolver:
    def __init__(self, repo_root: Path, files: list[ParsedFile], module_map: dict[str, str]):
        self.modules = go_modules(repo_root)
        self.module_map = module_map
        everything = {pf.file_path: pf for pf in files}
        for rel in module_map:                    # files not read this run: their declarations
            if rel.endswith(".go") and rel not in everything:
                pf = _parse_declarations(repo_root / rel, rel)
                if pf is not None:
                    everything[rel] = pf
        self.files = everything
        self.index = _Index(everything, module_map)
        self._alias_cache: dict[str, dict[str, Optional[str]]] = {}

    def package_module(self, folder: str) -> Optional[str]:
        """The module an import of *folder* links to: the file with the package's doc
        comment, else the file named like the package (store/store.go), else the first."""
        prefix = folder + "/" if folder else ""
        files = sorted(rel for rel in self.module_map if rel.startswith(prefix) and rel.endswith(".go")
                       and "/" not in rel[len(prefix):] and not rel.endswith("_test.go"))
        if not files:
            return None
        documented = [rel for rel in files if self.files.get(rel) is not None and self.files[rel].docstring]
        named = prefix + PurePosixPath(folder or ".").name + ".go"
        best = documented[0] if documented else named if named in files else files[0]
        return self.module_map[best]

    def _aliases(self, pf: Optional[ParsedFile]) -> dict[str, Optional[str]]:
        """Import name → package directory (None: outside the repository)."""
        if pf is None:
            return {}
        if pf.file_path not in self._alias_cache:
            self._alias_cache[pf.file_path] = {imp.alias: package_dir(imp.module, self.modules)
                                               for imp in pf.imports if imp.alias and imp.alias != "."}
        return self._alias_cache[pf.file_path]

    def _type(self, text: str, here: str, aliases) -> Optional[tuple[str, str]]:
        """`store.Repo` or `Repo` → (package directory, type name)."""
        from ..parse.go import type_name
        name = type_name(text)
        if not name:
            return None
        if "." in name:
            alias, _, rest = name.partition(".")
            folder = aliases.get(alias)
            return (folder, rest) if folder is not None else None
        return here, name

    def _field(self, owner: tuple[str, str], name: str, depth: int = 0) -> Optional[tuple[str, str]]:
        """The type a field of *owner* holds, its own or promoted from an embedded type."""
        folder, kind = owner
        pkg = self.index.packages[folder]
        found = pkg.fields.get((kind, name))
        if found is not None:
            return self._type(found[0], folder, self._aliases(self.files.get(found[1])))
        for embedded, rel in pkg.embedded.get(kind, []):
            inner = self._type(embedded, folder, self._aliases(self.files.get(rel)))
            if inner is None:
                continue
            if inner[1] == name:                           # the embedded value itself: a.MemRepo
                return inner
            if depth < 3:
                promoted = self._field(inner, name, depth + 1)
                if promoted is not None:
                    return promoted
        return None

    def _method_of(self, owner: tuple[str, str], name: str, depth: int = 0) -> Optional[str]:
        """A method of *owner*, its own or promoted from an embedded type."""
        folder, kind = owner
        pkg = self.index.packages[folder]
        found = pkg.methods.get(f"{kind}.{name}")
        if found is not None or depth >= 3:
            return found
        for embedded, rel in pkg.embedded.get(kind, []):
            inner = self._type(embedded, folder, self._aliases(self.files.get(rel)))
            if inner is not None:
                found = self._method_of(inner, name, depth + 1)
                if found is not None:
                    return found
        return None

    def method_names(self, owner: tuple[str, str], depth: int = 0) -> set[str]:
        """A type's method set by name, promoted methods included."""
        folder, kind = owner
        pkg = self.index.packages[folder]
        names = {m.split(".", 1)[1] for m in pkg.methods if m.startswith(kind + ".")}
        if depth < 3:
            for embedded, rel in pkg.embedded.get(kind, []):
                inner = self._type(embedded, folder, self._aliases(self.files.get(rel)))
                if inner is not None:
                    names |= self.method_names(inner, depth + 1)
        return names

    def _method(self, owner: tuple[str, str], chain: list[str]) -> Optional[str]:
        """Follow fields from *owner* along *chain*; its last element is the method."""
        for name in chain[:-1]:
            owner = self._field(owner, name)
            if owner is None:
                return None
        return self._method_of(owner, chain[-1])

    def rewrite(self, pf: ParsedFile) -> None:
        here = str(PurePosixPath(pf.file_path).parent)
        here = "" if here == "." else here
        aliases = self._aliases(pf)
        pkg = self.index.packages[here]
        params = {fn.qualname: fn.param_types for fn in pf.functions}
        pf.package_names = pkg.all_names()
        pf.imported_packages = {alias: self.index.packages[folder].all_names() if folder is not None else None
                                for alias, folder in aliases.items()}
        for call in pf.calls:
            expr = call.callee_expr
            target = None
            if expr.startswith("@"):                              # through the receiver
                owner, _, chain = expr[1:].partition(".")
                target = self._method((here, owner), chain.split("."))
                if target is None and owner in pkg.names and not chain:
                    target = pkg.names[owner]
            else:
                head, _, rest = expr.partition(".")
                if not rest:
                    target = pkg.names.get(head) if not call.local else None
                elif head in aliases:
                    folder = aliases[head]
                    if folder is not None:
                        first, _, more = rest.partition(".")
                        target = (self.index.packages[folder].names.get(first) if not more
                                  else None)
                elif head in params.get(call.caller_qualname, {}):
                    owner = self._type(params[call.caller_qualname][head], here, aliases)
                    if owner is not None:
                        target = self._method(owner, rest.split("."))
            if target is not None:
                call.callee_expr = target
            elif expr.startswith("@"):
                call.callee_expr = expr[1:]                       # readable, and external
        # A type's bases are the module's interfaces whose methods it has (its own and
        # promoted), so calls through them DISPATCH here as `implements` would. Embedding
        # is not a base: Go has no override, so MemRepo.Save never dispatches to an
        # embedder's Save. An interface's embedded interfaces stay its bases.
        for cls in pf.classes:
            kind = cls.decorators[0] if cls.decorators else ""
            if kind == "interface":
                resolved = []
                for base in cls.bases:
                    owner = self._type(base, here, aliases)
                    found = self.index.packages[owner[0]].names.get(owner[1]) if owner else None
                    resolved.append(found or base)
                cls.bases = resolved
            else:                          # a struct, or a named type: type matchers []string
                mine = self.method_names((here, cls.name))
                cls.bases = [other.names[iface]
                             for folder, other in sorted(self.index.packages.items())
                             for iface, wanted in sorted(other.interfaces.items())
                             if wanted and set(wanted) <= mine and iface in other.names]


def _parse_declarations(path: Path, rel: str) -> Optional[ParsedFile]:
    try:
        from ..parse import parse_source
        return parse_source(path.read_bytes(), rel)
    except (OSError, ValueError):
        return None


# -- per-test coverage ---------------------------------------------------------------


@dataclass
class GoTest:
    package: str                   # import path
    name: str
    failed: bool
    covered: dict[str, set[int]] = field(default_factory=dict)    # repo file → lines run


def is_go_test_command(command: list[str]) -> bool:
    return bool(command) and Path(command[0]).name in ("go", "go.exe") and command[1:2] == ["test"]


# Flags the recorder sets itself, and flags whose value is the next argument.
_OURS = {"-run", "-coverprofile", "-coverpkg", "-count", "-list", "-json", "-cover", "-covermode"}
_TAKES_VALUE = {"-run", "-coverprofile", "-coverpkg", "-count", "-list", "-covermode", "-tags",
                "-timeout", "-p", "-parallel", "-cpu", "-ldflags", "-gcflags", "-mod", "-exec", "-o",
                "-bench", "-benchtime", "-shuffle", "-skip", "-modfile", "-overlay", "-pgo"}


def _packages(command: list[str]) -> tuple[list[str], list[str]]:
    """(the package patterns, the flags to keep) of a `go test …` command."""
    patterns, flags = [], []
    args = command[2:]
    i = 0
    while i < len(args):
        arg = args[i]
        if arg.startswith("-"):
            name = "-" + arg.lstrip("-").split("=", 1)[0]
            value = [] if "=" in arg or name not in _TAKES_VALUE or i + 1 >= len(args) else [args[i + 1]]
            if name not in _OURS:
                flags += [arg, *value]
            i += 1 + len(value)
            continue
        patterns.append(arg)
        i += 1
    return patterns or ["./..."], flags


def run_go_tests(command: list[str], repo_root: Path, cwd: Optional[Path] = None,
                 timeout: Optional[float] = None,
                 env: Optional[Mapping[str, str]] = None) -> tuple[int, list[GoTest], str]:
    """Run *command* (`go test …`) for each test's outcome, then each test alone with
    -coverprofile. Returns (exit code of the first run, tests, its output).

    *timeout* bounds the whole run, not each `go test`: tests not reached by then are
    left out. *env* is the environment to start from (default: this process's)."""
    go = shutil.which(command[0]) or command[0]
    cwd = Path(cwd or repo_root)
    patterns, flags = _packages(command)
    base = os.environ if env is None else env
    env = {**base, "GOFLAGS": base.get("GOFLAGS", "")}
    deadline = None if timeout is None else time.monotonic() + timeout
    # No stdin: inside the MCP server it carries the protocol.
    first = subprocess.run([go, "test", "-json", "-count=1", *flags, *patterns], cwd=cwd, env=env,
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")
    outcome: dict[tuple[str, str], bool] = {}
    output = []
    for line in first.stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("Output"):
            output.append(event["Output"])
        test = event.get("Test")
        if test and "/" not in test and event.get("Action") in ("pass", "fail", "skip"):
            outcome[(event["Package"], test)] = event["Action"] == "fail"
    modules = go_modules(repo_root)
    tests = []
    with tempfile.TemporaryDirectory(prefix="ri-go-") as tmp:
        for i, ((package, name), failed) in enumerate(sorted(outcome.items())):
            left = None if deadline is None else deadline - time.monotonic()
            if left is not None and left <= 0:
                break
            profile = Path(tmp) / f"cover.{i}.out"
            try:
                subprocess.run([go, "test", "-count=1", *flags, f"-run=^{re.escape(name)}$",
                                f"-coverprofile={profile}", "-coverpkg=./...", package],
                               cwd=cwd, env=env, stdin=subprocess.DEVNULL, capture_output=True,
                               text=True, timeout=left, encoding="utf-8", errors="replace")
            except subprocess.TimeoutExpired:
                break
            tests.append(GoTest(package, name, failed, _covered(profile, modules)))
    return first.returncode, tests, "".join(output) + first.stderr


def _covered(profile: Path, modules: list[tuple[str, str]]) -> dict[str, set[int]]:
    """Lines run, by repository file, from a coverprofile (`file:l1.c1,l2.c2 stmts count`)."""
    lines: dict[str, set[int]] = defaultdict(set)
    try:
        text = profile.read_text(encoding="utf-8")
    except OSError:
        return {}
    for row in text.splitlines()[1:]:
        try:
            location, _, count = row.rsplit(" ", 2)
            if int(count) == 0:
                continue
            path, _, span = location.rpartition(":")
            start, end = span.split(",")
            first, last = int(start.split(".")[0]), int(end.split(".")[0])
        except ValueError:
            continue
        folder = package_dir(str(PurePosixPath(path).parent), modules)
        if folder is None:
            continue
        rel = "/".join(p for p in (folder, PurePosixPath(path).name) if p)
        lines[rel].update(range(first, last + 1))
    return dict(lines)


def test_node(store, test: GoTest, modules) -> Optional[str]:
    folder = package_dir(test.package, modules)
    if folder is None:
        return None
    from ..store import like_text

    prefix = like_text(folder + "/") if folder else ""
    row = store.conn.execute(
        "SELECT id FROM nodes WHERE kind = 'function' AND name = ? AND is_test = 1 "
        "AND file_path LIKE ? ESCAPE '!' AND file_path NOT LIKE ? ESCAPE '!' ORDER BY file_path LIMIT 1",
        (test.name, prefix + "%!_test.go", prefix + "%/%")).fetchone()
    return row["id"] if row else None


def covered_functions(store, covered: dict[str, set[int]]) -> set[str]:
    """The innermost function holding each covered line."""
    found = set()
    for rel, lines in covered.items():
        spans = store.conn.execute(
            "SELECT id, start_line, end_line FROM nodes WHERE file_path = ? AND kind = 'function' "
            "AND is_test = 0", (rel,)).fetchall()
        for line in lines:
            inside = [r for r in spans if r["start_line"] <= line <= r["end_line"]]
            if inside:
                found.add(min(inside, key=lambda r: r["end_line"] - r["start_line"])["id"])
    return found


class GoAdapter:
    name = "go"
    extensions = (".go",)
    supports_runtime_trace = True            # per-test coverage

    def grammar(self, extension: str):
        try:
            import tree_sitter_go as grammar
        except ImportError:                  # the optional `go` extra
            return None
        from tree_sitter import Language
        return Language(grammar.language())

    def parse_file(self, path, content: bytes, parser=None) -> ParsedFile:
        from ..parse.go import parse_go
        if parser is None:
            from tree_sitter import Parser
            parser = Parser(self.grammar(".go"))
        return parse_go(content, str(path), parser)

    def resolve_imports(self, files: list[ParsedFile], module_map: dict[str, str], repo_root: Path) -> None:
        resolver = GoResolver(repo_root, files, module_map)
        for pf in files:
            resolver.rewrite(pf)                  # reads the import paths: first
        for pf in files:
            pf.imports = [imp for imp in pf.imports if imp.alias != "."]
            for imp in pf.imports:
                folder = package_dir(imp.module, resolver.modules)
                if folder is not None:            # this module's package: one of its files
                    imp.module = resolver.package_module(folder) or imp.module

    def recorder(self):
        return None                          # no in-process recorder: see run_go_tests

    def also_reread(self, store, parsed: list[ParsedFile], touched: set[str], current,
                    module_map: dict[str, str]) -> set[str]:
        """Files to read again because a touched Go file's declarations changed.

        Which interfaces a struct satisfies, and where `store.Get()` or a method in another
        file lives, are worked out across the whole module: when a method, type or
        interface method is added, removed or moved, every Go file is read again so a fresh
        build and an incremental one agree. A body edit declares nothing new: no re-reads."""
        mine = sorted(rel for rel in touched if rel.endswith(".go"))
        if not mine:
            return set()
        before = {row["id"] for chunk in (mine[i:i + 400] for i in range(0, len(mine), 400))
                  for row in store.conn.execute(
                      f"SELECT id FROM nodes WHERE kind IN ('class', 'function') AND file_path IN "
                      f"({','.join('?' * len(chunk))})", chunk)}
        now = {f"{module_map.get(pf.file_path, '')}.{d.qualname}" for pf in parsed
               if pf.file_path in touched and pf.language == "go" for d in pf.functions + pf.classes}
        if before == now:
            return set()
        return {rel for rel in current if rel.endswith(".go")} - set(touched)
