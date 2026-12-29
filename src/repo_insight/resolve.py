# resolve.py
"""Resolution: raw syntactic names from the parser → canonical FQNs.

Sits between the parse layer and the indexer. Operates entirely in memory —
no store, no file I/O.

Ported from the v1 resolver (covered by the existing resolver test suite) and
extended to understand JavaScript/TypeScript module specifiers, which are
paths ("./db", "../lib/util") rather than dotted names.

Public API:
    build_module_fqn_map(parsed_files)                          → {file_path: module_fqn}
    resolve_js_imports(parsed_files, module_fqn_map)            → None (mutates imports)
    build_symbol_table(pf, module_fqn, map)                     → SymbolTable
    build_reexport_map(parsed_files, module_fqn_map)            → {alias_fqn: canonical_fqn}
    canonicalize_fqn(fqn, reexport_map)                         → str
    enrich_star_imports(parsed_files, symbol_tables, fqn_map)   → None (mutates tables)
    resolve_callee(expr, caller_qualname, table, known_fqns)    → str | None
    resolve_base_class(name, table)                             → str | None
"""

from __future__ import annotations

import logging
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Callable, Iterable, Optional

if TYPE_CHECKING:
    from .model import ParsedFile

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# SymbolTable
# ---------------------------------------------------------------------------

@dataclass
class SymbolTable:
    module_fqn: str
    names: dict[str, str] = field(default_factory=dict)   # local_name → absolute_fqn
    has_star_import: bool = False                          # from X import * found
    # Imports inside a function bind only there: {function qualname: {name: fqn}}.
    local: dict[str, dict[str, str]] = field(default_factory=dict)

    def resolve(self, name: str, scope: Optional[str] = None) -> Optional[str]:
        """*name* as seen from *scope* (a qualname): the function's own imports, then
        those of the functions around it, then the module's."""
        while scope and self.local:
            found = self.local.get(scope, {}).get(name)
            if found is not None:
                return found
            outer = scope.rsplit(".<locals>.", 1)[0] if ".<locals>." in scope else None
            scope = outer
        return self.names.get(name)


# ---------------------------------------------------------------------------
# Module FQN map
# ---------------------------------------------------------------------------

def build_module_fqn_map(parsed_files: list["ParsedFile"],
                        package_dirs: Optional[set[str]] = None) -> dict[str, str]:
    """Return {file_path: module_fqn} for every parsed file.

    Examples:
        fastapi/routing.py      → fastapi.routing
        fastapi/__init__.py     → fastapi
        mypackage/sub/utils.py  → mypackage.sub.utils
        src/pkg/mod.py          → pkg.mod        (given package_dirs)
    """
    result: dict[str, str] = {}
    for pf in parsed_files:
        result[pf.file_path] = _file_path_to_module_fqn(pf.file_path, package_dirs)
    return result


def module_ids(file_paths: Iterable[str]) -> dict[str, str]:
    """{file path: module id} for a whole repository, no two files the same.

    Two files can earn one name: `app/main.py` in each of two services, `tests/` packages
    in several projects, `gate.py` beside `gate.ts`. Sharing the id, one file replaced the
    other in the map (198 of AiSOC's 3,662 were missing). The name stays with the file whose
    path it is, or with the only one that is not a test; otherwise nobody gets it, so that
    `import app.main` from outside both services links to neither. The rest are named by
    their path."""
    paths = sorted({path.replace("\\", "/") for path in file_paths})
    packages = find_package_dirs(paths)
    ids = {path: _file_path_to_module_fqn(path, packages) for path in paths}
    sharing: dict[str, list[str]] = {}
    for path, name in ids.items():
        sharing.setdefault(name, []).append(path)
    taken = set(sharing)
    for name in sorted(name for name, files in sharing.items() if len(files) > 1):
        files = sorted(sharing[name], key=lambda path: (path.endswith(".pyi"), _in_tests(path), path))
        code = [path for path in _python_modules(files) if not _in_tests(path)]
        keeper = next((path for path in files if _file_path_to_module_fqn(path) == name),
                      code[0] if len(code) == 1 else None)
        for path in files:
            if path == keeper:
                continue
            by_path = _file_path_to_module_fqn(path)
            choices = [by_path, f"{by_path}_{path.rpartition('.')[2]}"]
            new, number = next((c for c in choices if c not in taken), None), 2
            while new is None:
                candidate = f"{choices[1]}_{number}"
                new, number = (candidate if candidate not in taken else None), number + 1
            taken.add(new)
            ids[path] = new
    return ids


def _in_tests(path: str) -> bool:
    return any(part in ("test", "tests", "testing", "fixtures", "examples") for part in path.split("/")[:-1])


def find_package_dirs(file_paths: Iterable[str]) -> set[str]:
    """Directories that are Python packages: those with an __init__.py, and folders
    without one that sit inside a package (namespace packages, PEP 420).

    Without the second kind, one missing __init__.py broke the chain and every module
    below it got its path for a name: 412 of Sentry's modules became `src.sentry.…`
    beside the `sentry.…` everything else imports, so calls into them looked external.
    A folder outside any package keeps its path-based identity, as before."""
    file_paths = [path.replace("\\", "/") for path in file_paths]
    regular = {str(PurePosixPath(path).parent) for path in file_paths if path.endswith("__init__.py")}
    packages = set(regular)
    for path in file_paths:
        if not path.endswith((".py", ".pyi")):
            continue
        parts = PurePosixPath(path).parent.parts
        inside = False
        for depth in range(1, len(parts) + 1):
            folder = "/".join(parts[:depth])
            if folder in regular:
                inside = True
            elif inside:
                packages.add(folder)
    return packages


def _stands_for_its_folder(path: PurePosixPath) -> bool:
    """A Python package's __init__.py, or a JS/TS index file. (Python's own index.py is an
    ordinary module: treated as a package file, it replaced its package in the map.)"""
    return path.stem == ("__init__" if path.suffix in (".py", ".pyi") else "index") and path.suffix not in _NO_INDEX


_NO_INDEX = (".go", ".c", ".h", ".cc", ".cpp", ".cxx", ".c++", ".hh", ".hpp", ".hxx", ".h++", ".ipp", ".tpp", ".inl",
             ".java", ".cs", ".rs", ".php", ".rb", ".rake", ".kt", ".kts", ".swift")
_SOURCE_SUFFIXES = (".py", ".pyi", ".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", *_NO_INDEX)


def _file_path_to_module_fqn(file_path: str,
                             package_dirs: Optional[set[str]] = None) -> str:
    """Convert a relative file path to a dotted module FQN.

    Examples:
        fastapi/routing.py     → fastapi.routing
        fastapi/__init__.py    → fastapi
        src/lib/utils.ts       → src.lib.utils
        src/lib/index.ts       → src.lib
        src/pkg/mod.py         → pkg.mod       (when package_dirs is supplied)

    With *package_dirs* the Python rule is applied: a directory contributes to
    the module path only if it is a package. That drops the `src/` of a src-layout
    project, so an FQN matches what you would actually import — which is what an
    agent will type.
    """
    path = PurePosixPath(file_path.replace("\\", "/"))
    stem = path.stem if path.suffix in _SOURCE_SUFFIXES else path.name
    dirs = list(path.parent.parts)
    tail: list[str] = [] if _stands_for_its_folder(path) else [stem]

    # Only trim when the file actually sits in a package. A test or script in a
    # plain directory keeps its full path as its identity, so two same-named
    # files in different directories cannot collide into one node.
    in_package = bool(dirs) and package_dirs is not None and "/".join(dirs) in package_dirs
    if in_package and path.suffix in (".py", ".pyi"):
        root = 0
        index = len(dirs)
        while index > 0:
            if "/".join(dirs[:index]) in package_dirs:
                index -= 1
            else:
                root = index
                break
        dirs = dirs[root:]

    # An index.js or __init__.py at the top of the repository has no folder to be named after.
    return ".".join(p for p in dirs + tail if p and p != ".") or stem




# ---------------------------------------------------------------------------
# Python relative imports under a source root
# ---------------------------------------------------------------------------

def _python_modules(paths: Iterable[str]) -> list[str]:
    """The Python files among *paths*, without a .pyi stub whose .py is there too."""
    paths = {path for path in paths if path.endswith((".py", ".pyi"))}
    return sorted(path for path in paths if not (path.endswith(".pyi") and path[:-1] in paths))


_PROJECT_FILES = ("pyproject.toml", "setup.py", "setup.cfg")


class ImportNames:
    """What `import a.b.c` can mean when no module has that id.

    An id uses only the folders that are packages, but code also imports through folders
    without an __init__.py (`repowise/cli/…` split over packages/cli/src and
    packages/core/src) and through a `src/` that has one. Of 19 repositories created in
    2026, three lost 94-98% of their own imports that way, and with them the links between
    files. Here every Python file is listed under each name it has from an *import root*:

    - a project root: a folder with a pyproject.toml, setup.py or setup.cfg, or named src;
      its modules can be imported from anywhere;
    - any other folder that is not itself a package, for the files beside or below it
      (a script and its helpers).

    A folder inside a package is no root: in `openharness/mcp/types.py`, `mcp.types` is
    the installed library, not that file."""

    def __init__(self, module_fqn_map: dict[str, str], repo_root: Optional[Path] = None) -> None:
        paths = _python_modules(module_fqn_map)
        packages = {path.rpartition("/")[0] for path in paths if path.endswith("__init__.py")}
        self.known = {module_fqn_map[path] for path in paths}
        project: dict[str, bool] = {}

        def is_project(folder: str) -> bool:
            if folder not in project:
                project[folder] = folder.rpartition("/")[2] == "src" or (
                    folder not in packages and repo_root is not None
                    and any((Path(repo_root) / folder / name).is_file() for name in _PROJECT_FILES))
            return project[folder]

        # name -> [(root folder, first folder or file under it, is a project root, module id,
        #           that first folder is a package)]
        self.places: dict[str, list[tuple[str, str, bool, str, bool]]] = {}
        for path in sorted(paths):
            *folders, file = path.split("/")
            stem = file.rpartition(".")[0]
            parts = folders if stem == "__init__" else [*folders, stem]
            for cut in range(len(parts)):
                root = "/".join(folders[:cut])
                if is_project(root) or root not in packages:
                    top = "/".join(parts[:cut + 1])
                    self.places.setdefault(".".join(parts[cut:]), []).append(
                        (root, top, is_project(root), module_fqn_map[path], top in packages))

    def find(self, module: str, importer: str) -> Optional[str]:
        """The id of the module *importer* means by *module*, or None when it is outside
        the repository or could be more than one."""
        places = self.places.get(module)
        if not places or module.partition(".")[0] in sys.stdlib_module_names:
            return None
        if module in self.known and len({place[3] for place in places}) == 1:
            return None                                   # its id already, and nobody else's
        near = [place for place in places
                if (not place[0] or importer.startswith(place[0] + "/"))
                and (place[2] or place[4] or not importer.startswith(place[1] + "/"))]
        if near:
            closest = max(len(place[0]) for place in near)
            found = {place[3] for place in near if len(place[0]) == closest}
        else:
            found = {place[3] for place in places if place[2]}
        return found.pop() if len(found) == 1 else None

    def changed_since(self, before: "ImportNames") -> set[str]:
        """Names, and ids behind them, that another set of files gives another meaning."""
        names = {name for name in self.places.keys() | before.places.keys()
                 if self.places.get(name) != before.places.get(name)}
        return names | {place[3] for name in names
                        for place in (*self.places.get(name, ()), *before.places.get(name, ()))}


def remap_python_imports(
    parsed_files: list["ParsedFile"],
    module_fqn_map: dict[str, str],
    repo_root: Optional[Path] = None,
) -> None:
    """Rewrite path-derived import targets to package-aware FQNs, in place.

    The parser resolves `from .store import X` using the file's path, which in a
    src-layout project yields `src.pkg.store`. Node ids use the importable name,
    `pkg.store`, so without this pass every relative import would look external.
    Mirrors resolve_js_imports, which does the same job for path specifiers.
    """
    alias = {}
    for file_path in _python_modules(module_fqn_map):
        module_fqn = module_fqn_map[file_path]
        path_derived = _file_path_to_module_fqn(file_path)
        if path_derived != module_fqn:
            alias[path_derived] = module_fqn
    names = ImportNames(module_fqn_map, repo_root)

    # Longest aliased prefix first, found by walking up the dotted name: a handful of
    # lookups per import. (Scanning every alias for every import was 465 million
    # string comparisons on Sentry, whose src/ layout aliases all 8,000 modules.)
    for pf in parsed_files:
        if pf.language != "python":
            continue
        for imp in pf.imports:
            parts = imp.module.split(".")
            for cut in range(len(parts), 0, -1):
                prefix = ".".join(parts[:cut])
                if prefix in alias:
                    imp.module = ".".join([alias[prefix], *parts[cut:]])
                    break
            else:
                found = names.find(imp.module, pf.file_path)
                if found is None and imp.imported_name not in (None, "*") and imp.module not in names.known:
                    # `from fromager import resolver`, fromager/ a folder with no __init__.py:
                    # there is no module of that name, but there is a fromager/resolver.py.
                    part = names.find(f"{imp.module}.{imp.imported_name}", pf.file_path)
                    if part is not None:
                        imp.module, imp.alias, imp.imported_name = part, imp.alias or imp.imported_name, None
                        continue
                imp.module = found or imp.module


# ---------------------------------------------------------------------------
# JavaScript / TypeScript module specifiers
# ---------------------------------------------------------------------------

# Extension-less imports ("./db") may land on any of these files, in this order.
_JS_CANDIDATE_SUFFIXES = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs")


def resolve_js_imports(
    parsed_files: list["ParsedFile"],
    module_fqn_map: dict[str, str],
    aliases=None,
) -> None:
    """Rewrite JS/TS import specifiers into module FQNs, in place.

    `import { Database } from './db'` inside src/service.ts becomes an import of
    module `src.db` when that file exists in the repo. A bare specifier is resolved
    through the project's own aliases (parse/js_aliases.py: tsconfig paths, workspace
    packages) when one matches; otherwise it is external ("react", "@scope/pkg"),
    which is what marks it as outside the graph later on.

    Paths resolve against every file in the repository (*module_fqn_map*), not just
    the ones parsed this run: an edited file importing an unchanged one is the
    usual case on an incremental run.
    """
    known_paths = set(module_fqn_map) | {pf.file_path for pf in parsed_files}
    for pf in parsed_files:
        if pf.language == "python":
            continue
        for imp in pf.imports:
            resolved = resolve_js_specifier(imp.module, pf.file_path, known_paths, aliases)
            if resolved is not None:
                imp.module = module_fqn_map.get(resolved, _file_path_to_module_fqn(resolved))


def resolve_js_specifier(
    specifier: str,
    importer_path: str,
    known_paths: set[str],
    aliases=None,
) -> Optional[str]:
    """Resolve a JS/TS specifier to a repo file path, or None.

    Follows Node resolution far enough to be useful: exact file, then each
    candidate extension, then the directory's index file. Relative specifiers
    resolve from the importer; bare ones only through *aliases*.
    """
    if not specifier.startswith("."):
        if not aliases:
            return None   # bare specifier — an external package
        from .parse.js_aliases import apply_alias
        given = apply_alias(specifier, aliases) if isinstance(aliases, list) \
            else aliases.candidates(specifier, importer_path.replace("\\", "/"))
        for candidate in given:
            found = _existing_js_file(candidate, known_paths)
            if found is not None:
                return found
        return None

    base = PurePosixPath(importer_path.replace("\\", "/")).parent
    target = base
    for part in PurePosixPath(specifier).parts:
        if part == ".":
            continue
        if part == "..":
            target = target.parent
        else:
            target = target / part
    found = "/".join(part for part in target.parts if part not in (".", ".."))
    return _existing_js_file(found, known_paths)


def _existing_js_file(candidate: str, known_paths: set[str]) -> Optional[str]:
    if candidate in known_paths:
        return candidate
    # `import "./db.js"` in TypeScript names what db.ts is compiled to.
    stem, dot, extension = candidate.rpartition(".")
    for source in {"js": ("ts", "tsx"), "jsx": ("tsx",), "mjs": ("mts",), "cjs": ("cts",)}.get(extension, ()):
        if f"{stem}.{source}" in known_paths:
            return f"{stem}.{source}"
    for suffix in _JS_CANDIDATE_SUFFIXES:
        if f"{candidate}{suffix}" in known_paths:
            return f"{candidate}{suffix}"
    folder = f"{candidate}/" if candidate else ""             # `from "."` at the top
    for suffix in _JS_CANDIDATE_SUFFIXES:
        if f"{folder}index{suffix}" in known_paths:
            return f"{folder}index{suffix}"
    return None

# ---------------------------------------------------------------------------
# Symbol table construction
# ---------------------------------------------------------------------------

def build_symbol_table(
    pf: "ParsedFile",
    module_fqn: str,
    module_fqn_map: dict[str, str],
) -> SymbolTable:
    """Build a {local_name: absolute_fqn} table for a single module.

    Sources (in order applied, last wins for collisions):
      1. Import statements (from X import Y, import X as Z)
      2. Own top-level class definitions
      3. Own top-level function definitions
    """
    table = SymbolTable(module_fqn=module_fqn)

    for imp in pf.imports:
        _process_import(imp, module_fqn, module_fqn_map, table)

    # Own top-level definitions — these shadow any imported name with the same spelling
    for cls in pf.classes:
        # Top-level only: qualname has no "." (e.g., "Foo" not "Outer.Foo")
        if "." not in cls.qualname:
            table.names[cls.name] = f"{module_fqn}.{cls.name}"

    for func in pf.functions:
        # Top-level only: qualname equals name (no enclosing class or function)
        if func.qualname == func.name:
            table.names[func.name] = f"{module_fqn}.{func.name}"

    # Fix E: resolve assignment aliases in __init__.py files.
    # e.g. `Model = _Model` where `_Model` was imported → `Model` gets same canonical FQN.
    # Must run after imports are processed so table.names is populated.
    if pf.file_path.endswith("__init__.py"):
        for alias_name, source_name in pf.top_level_aliases:
            if alias_name in table.names:
                continue  # already defined (own class/func wins)
            if source_name in table.names:
                table.names[alias_name] = table.names[source_name]
            else:
                # source_name is a local definition not yet in table (e.g., defined in this file)
                table.names[alias_name] = f"{module_fqn}.{source_name}"

    return table


def _process_import(imp, module_fqn: str, module_fqn_map: dict[str, str], table: SymbolTable) -> None:
    """Add a single ImportRef's bindings to the symbol table."""
    # Star import — we can't enumerate names, just flag it
    if imp.imported_name == "*":
        table.has_star_import = True
        return
    names = table.local.setdefault(imp.scope, {}) if getattr(imp, "scope", None) else table.names

    if imp.imported_name is not None:
        # from X import name [as alias]
        # Binds: alias (or name) → X.name
        local_name = imp.alias if imp.alias else imp.imported_name
        absolute_fqn = f"{imp.module}.{imp.imported_name}"
        names[local_name] = absolute_fqn
    else:
        # import X [as alias]
        # Binds: alias (or first component of X) → X
        if imp.alias:
            names[imp.alias] = imp.module
        else:
            # `import os.path` binds the name "os", not "os.path"
            top_level = imp.module.split(".")[0]
            names[top_level] = imp.module


# ---------------------------------------------------------------------------
# Re-export map  (Fix 1 — __init__.py re-exports)
# ---------------------------------------------------------------------------

# (alias fqn, canonical fqn, the module a star import took it from or None)
ReexportEntry = tuple[str, str, Optional[str]]


JS_LANGUAGES = frozenset({"javascript", "typescript", "tsx", "jsx"})


def barrel_reexports(
    parsed_files: list["ParsedFile"],
    module_fqn_map: dict[str, str],
    public_names_of: Optional[Callable[[str], list[str]]] = None,
) -> dict[str, tuple[list[ReexportEntry], set[str]]]:
    """For each parsed __init__.py: its re-export entries, and the modules it star-imports
    (it must be re-read when one of those changes).

    *public_names_of* answers for a star-imported module that was not parsed this run
    (the indexer reads it from the stored map); without it such a star adds nothing."""
    by_module = {module_fqn_map[pf.file_path]: pf for pf in parsed_files
                 if pf.file_path in module_fqn_map}

    ours = set(module_fqn_map.values())

    def public_names(module: str, seen: frozenset[str] = frozenset()) -> list[str]:
        """What `from <module> import *` brings in: its __all__, else its public
        top-level classes and functions and what it imported from this repository itself
        (pde/grids/__init__.py defines nothing: it imports CartesianGrid from .cartesian)."""
        source = by_module.get(module)
        if source is None:
            return public_names_of(module) if public_names_of else []
        if source.language in JS_LANGUAGES:
            # `export *` passes on what the module exports itself and what it re-exports,
            # by another `export *` too: zod's z.string goes through three of them.
            names = [*source.exports, *source.export_aliases]
            for imp in source.imports:
                if not imp.reexport:
                    continue
                if imp.imported_name != "*":
                    names += [name for name in (imp.alias or imp.imported_name,) if name]
                elif imp.module != module and imp.module not in seen:
                    names += public_names(imp.module, seen | {module})
            return [name for name in dict.fromkeys(names) if name != "default"]
        if source.exports:
            return list(source.exports)
        names = [c.name for c in source.classes if "." not in c.qualname]
        names += [f.name for f in source.functions if f.qualname == f.name]
        for imp in source.imports if source.language == "python" else ():
            if imp.scope or imp.module not in ours or imp.imported_name is None:
                continue
            if imp.imported_name != "*":
                names.append(imp.alias or imp.imported_name)
            elif imp.module != module and imp.module not in seen:
                names += public_names(imp.module, seen | {module})
        return [name for name in dict.fromkeys(names) if not name.startswith("_")]

    result: dict[str, tuple[list[ReexportEntry], set[str]]] = {}
    for pf in parsed_files:
        if pf.file_path not in module_fqn_map:
            continue
        python = pf.language == "python"
        if python and not pf.file_path.endswith("__init__.py"):
            continue
        pkg_module = module_fqn_map[pf.file_path]   # e.g. "django.db.models"
        entries: list[ReexportEntry] = []
        stars: set[str] = set()
        if not python and pf.default_export:
            # `import Page from './page'` binds page.default: name the real node.
            entries.append((f"{pkg_module}.default", _local_target(pf, pkg_module, pf.default_export), None))
        if not python and pf.api_names:
            # CommonJS: require('./reply') is what the file hands out, `import x from` it too.
            entries.append((pkg_module, f"{pkg_module}.default", None) if pf.default_export else
                           (f"{pkg_module}.default", pkg_module, None))
        if not python:
            # const numberType = ZodNumber.create; export { numberType as number }
            entries += [(f"{pkg_module}.{alias}", _local_target(pf, pkg_module, name), None)
                        for alias, name in pf.export_aliases.items() if alias != name]
            # import * as z from "./external.js"; export { z }
            handed = {imp.alias or imp.imported_name for imp in pf.imports if not imp.reexport and not imp.scope}
            for name in pf.exports:
                target = _local_target(pf, pkg_module, name) if name in handed else None
                if target is not None and target != f"{pkg_module}.{name}":
                    entries.append((f"{pkg_module}.{name}", target, None))
        for imp in pf.imports:
            if not python and not imp.reexport:
                continue                             # JS: only `export … from` re-exports
            if python and imp.scope:
                continue                             # an import inside a function exports nothing
            if imp.imported_name is None:
                if imp.alias == "module.exports":    # module.exports = require('m')
                    entries.append((pkg_module, imp.module, None))
                elif not python and imp.alias:       # export * as ns from 'm'
                    entries.append((f"{pkg_module}.{imp.alias}", imp.module, None))
                continue
            if imp.imported_name == "*":
                stars.add(imp.module)
                entries += [(f"{pkg_module}.{name}", f"{imp.module}.{name}", imp.module)
                            for name in public_names(imp.module)]
            else:
                entries.append((f"{pkg_module}.{imp.alias or imp.imported_name}",
                                f"{imp.module}.{imp.imported_name}", None))
        if not python:                               # exported values: public, though not in the map
            named = {alias for alias, _, _ in entries} | {f"{pkg_module}.{one.qualname}"
                                                          for one in (*pf.classes, *pf.functions)}
            entries += [(name, name, None) for one in pf.exports if (name := f"{pkg_module}.{one}") not in named]
        result[pf.file_path] = (entries, stars)
    return result


def _local_target(pf: "ParsedFile", module: str, name: str) -> str:
    """What *name* means at the top of *pf*: an import's target, else its own node."""
    for imp in pf.imports:
        if (imp.alias or imp.imported_name) == name and imp.imported_name != "*" and not imp.reexport:
            return f"{imp.module}.{imp.imported_name}" if imp.imported_name else imp.module
    return f"{module}.{name}"


def reexport_map_from(entries: Iterable[ReexportEntry], modules: set[str]) -> dict[str, str]:
    """alias fqn → canonical fqn. An explicit import wins over a star import of the
    same name, and a name that is a real module is never an alias: without that, an
    import inside a function of django/__init__.py (`from django.apps import apps`)
    made "django.apps" mean "django.apps.apps", and every name under the package was
    rewritten round after round.

    Nor is a module under such a name part of the alias: src/index.ts with
    `export {compile} from './compile/compile.js'` makes "src.compile" the function, and
    src/compile/data/parse.ts stays what it is. It stands in the map as itself, so that the
    longest known name wins. In vega-lite every link into src/compile/ was lost to this."""
    entries = list(entries)
    reexport_map: dict[str, str] = {}
    for explicit in (True, False):
        for alias_fqn, canonical_fqn, star in entries:
            if (star is None) != explicit or alias_fqn == canonical_fqn or alias_fqn in modules:
                continue
            if explicit:
                reexport_map[alias_fqn] = canonical_fqn
            else:
                reexport_map.setdefault(alias_fqn, canonical_fqn)
    aliases = set(reexport_map)
    for module in modules:
        above = module.rpartition(".")[0]
        while above:
            if above in aliases:
                reexport_map.setdefault(module, module)
                break
            above = above.rpartition(".")[0]
    return reexport_map


def shadowed_names(entries: Iterable[ReexportEntry], modules: set[str]) -> dict[str, str]:
    """The re-exports reexport_map_from leaves out because a module has that name too:
    `pkg/ops/__init__.py` with `from pkg.ops.resize import resize`. As a module the name is
    pkg/ops/resize.py, but `resize(img)` runs the function. toqito is laid out like this
    throughout: every call of its public functions led to a module."""
    found: dict[str, str] = {}
    for alias_fqn, canonical_fqn, _ in entries:
        if alias_fqn in modules and canonical_fqn != alias_fqn:
            found.setdefault(alias_fqn, canonical_fqn)
    return found


def build_reexport_map(
    parsed_files: list["ParsedFile"],
    module_fqn_map: dict[str, str],
) -> dict[str, str]:
    """Scan __init__.py files and return alias_fqn → canonical_fqn.

    When django/db/models/__init__.py does `from .base import Model`, any
    caller that resolves `django.db.models.Model.save` actually needs the
    node at `django.db.models.base.Model.save`.  This map enables that fix.

    Example output:
        {"django.db.models.Model": "django.db.models.base.Model"}
    """
    per_file = barrel_reexports(parsed_files, module_fqn_map)
    return reexport_map_from((entry for entries, _ in per_file.values() for entry in entries),
                             set(module_fqn_map.values()))


def canonicalize_fqn(fqn: str, reexport_map: dict[str, str]) -> str:
    """Replace any aliased prefix in *fqn* with its canonical form.

    Matches the longest prefix first; handles chained re-exports via
    one recursive call.

    Examples:
        "django.db.models.Model.save"     → "django.db.models.base.Model.save"
        "django.db.models.Model"          → "django.db.models.base.Model"
        "myapp.utils.helper"              → unchanged (no alias)
    """
    if not reexport_map:
        return fqn
    seen = {fqn}
    current = fqn
    for _ in range(16):   # max 16 hops — handles chains, prevents infinite loops
        parts = current.split(".")
        matched = False
        for i in range(len(parts), 0, -1):
            prefix = ".".join(parts[:i])
            if prefix in reexport_map:
                canonical_prefix = reexport_map[prefix]
                if canonical_prefix.startswith(prefix + ".") and (current + ".").startswith(canonical_prefix + "."):
                    # src.createQueries → src.createQueries.svelte.createQueries (the file is
                    # createQueries.svelte.ts): the full name starts with its own alias.
                    continue
                suffix = ".".join(parts[i:])
                candidate = f"{canonical_prefix}.{suffix}" if suffix else canonical_prefix
                if candidate == current or candidate in seen:
                    # Cycle or self-reference — stop here
                    return current
                seen.add(candidate)
                current = candidate
                matched = True
                break
        if not matched:
            break
    return current


# ---------------------------------------------------------------------------
# Star import enrichment  (Fix 2 — within-repo star imports)
# ---------------------------------------------------------------------------

def enrich_star_imports(
    parsed_files: list["ParsedFile"],
    symbol_tables: dict[str, "SymbolTable"],
    module_fqn_map: dict[str, str],
    reexport_map: Optional[dict[str, str]] = None,
) -> None:
    """Resolve within-repo star imports by enumerating source module exports.

    For `from mypackage.utils import *` where mypackage.utils is in our parsed
    file set, this adds all of utils' top-level names to the importing file's
    symbol table so they can be resolved to full FQNs.

    External package star imports (os, django.shortcuts, etc.) are left
    unresolved — the Jedi pass handles those.
    """
    # Build module_fqn → set of top-level exported names
    module_exports: dict[str, set[str]] = {}
    # Fix D: also record explicit __all__ restrictions per module
    module_all: dict[str, set[str]] = {}
    for pf in parsed_files:
        mod = module_fqn_map[pf.file_path]
        names: set[str] = set()
        for cls in pf.classes:
            if "." not in cls.qualname:          # top-level only
                names.add(cls.name)
        for func in pf.functions:
            if func.qualname == func.name:       # top-level only
                names.add(func.name)
        module_exports[mod] = names
        if pf.exports:
            module_all[mod] = set(pf.exports)
    # `from pkg import *` in a script or test: what the package re-exports counts too.
    for alias in reexport_map or ():
        package, _, name = alias.rpartition(".")
        if not name.startswith("_"):
            module_exports.setdefault(package, set()).add(name)

    for pf in parsed_files:
        table = symbol_tables[pf.file_path]
        if not table.has_star_import:
            continue
        for imp in pf.imports:
            if imp.imported_name != "*":
                continue
            if imp.module not in module_exports:
                continue   # external package — leave for Jedi
            names_to_add = module_exports[imp.module]
            # Fix D: respect __all__ when defined — only add names listed there
            if imp.module in module_all:
                names_to_add = names_to_add & module_all[imp.module]
            for name in names_to_add:
                if name not in table.names:      # don't shadow explicit imports
                    table.names[name] = f"{imp.module}.{name}"


# ---------------------------------------------------------------------------
# Callee resolution
# ---------------------------------------------------------------------------

def resolve_callee(
    callee_expr: str,
    caller_qualname: str,
    table: SymbolTable,
    known_fqns: set[str],
) -> Optional[str]:
    """Resolve a raw callee expression to an absolute FQN.

    Returns None if unresolvable — the caller should pass this to the Jedi pass.

    Resolution strategy:
      1. self / cls  → current class in same module
      2. head in symbol table → substitute and append tail
      3. head is a known local FQN → use directly
      4. → None (Jedi)

    Args:
        callee_expr:     Full expression from parser, e.g. "self.connect", "os.path.join", "helper"
        caller_qualname: Scope of the call site, e.g. "DBManager.connect" or "MyClass.__classbody__"
        table:           Symbol table for the module containing the call
        known_fqns:      Set of all Function/Class FQNs written to the graph so far
    """
    if not callee_expr:
        return None

    # `Notifier().send`, `sessions.Session(config).request`: a method on an object
    # built right there, so its type is in the text.
    on_new = _method_on_new_object(callee_expr)
    if on_new is not None:
        constructor, method = on_new
        cls = resolve_callee(constructor, caller_qualname, table, known_fqns)
        return f"{cls}.{method}" if cls in known_fqns else None

    parts = callee_expr.split(".", maxsplit=1)
    head = parts[0]
    tail = parts[1] if len(parts) > 1 else None

    # --- Case 0: a function defined inside an enclosing function ---
    # `def _inner(): …` then `_inner()`: the nested definition shadows any import.
    nested = enclosing_local(head, caller_qualname, table.module_fqn, known_fqns)
    if nested is not None:
        return f"{nested}.{tail}" if tail else nested

    # --- Case 1: self / cls / super().method, and JavaScript's this ---
    if head in ("self", "cls", "this") or head.startswith("super("):
        if not tail:
            return None  # bare `self` or `cls` is not a call target
        class_name = _extract_class_from_qualname(caller_qualname)
        if not class_name:
            return None
        candidate = f"{table.module_fqn}.{class_name}.{tail}"
        # Accept even if not in known_fqns — may be inherited; Jedi will upgrade if wrong
        return candidate

    # --- Case 2: head found in symbol table ---
    resolved_head = table.resolve(head, caller_qualname)
    if resolved_head is not None:
        if tail:
            return f"{resolved_head}.{tail}"
        return resolved_head

    # --- Case 3: head is a locally-defined name (not yet in symbol table entries) ---
    local_candidate = f"{table.module_fqn}.{head}"
    if local_candidate in known_fqns:
        if tail:
            return f"{local_candidate}.{tail}"
        return local_candidate

    # --- Unresolvable → Jedi ---
    return None


_DOTTED = re.compile(r"[A-Za-z_][\w.]*")
_METHOD = re.compile(r"\.([A-Za-z_]\w*)")


def _method_on_new_object(expr: str) -> Optional[tuple[str, str]]:
    """("Notifier", "send") for "Notifier(x).send"; None for anything else, including
    chains (`a(b).c(d).e`) and calls on a call's result that is not a constructor."""
    start = expr.find("(")
    if start <= 0 or not _DOTTED.fullmatch(expr[:start]) or expr[:start] == "super":
        return None                    # super().method has its own rule
    depth = 0
    for position in range(start, len(expr)):
        if expr[position] == "(":
            depth += 1
        elif expr[position] == ")":
            depth -= 1
            if depth == 0:
                method = _METHOD.fullmatch(expr[position + 1:])
                return (expr[:start], method.group(1)) if method else None
    return None


def is_own_name(name: str, scope_qualname: str, bound: dict[str, set[str]]) -> bool:
    """Whether the function *scope_qualname*, or one around it, gives *name* a value itself
    (see parse/bound.py): it then means nothing else in there."""
    while scope_qualname and scope_qualname != "<module>":
        if name in bound.get(scope_qualname, ()):
            return True
        scope_qualname = scope_qualname.rpartition(".<locals>.")[0]
    return False


def enclosing_local(name: str, scope_qualname: str, module_fqn: str,
                    known_fqns: set[str]) -> Optional[str]:
    """The node id of *name* defined inside the function *scope_qualname* or one
    enclosing it: `outer.<locals>._inner` for `_inner()` called in `outer` (or in
    `outer.<locals>.other`). None when no enclosing function defines it."""
    if not name or not scope_qualname or "." in name or scope_qualname.startswith("<"):
        return None
    parts = scope_qualname.split(".")
    while parts:
        if parts[-1] != "<locals>" and not parts[-1].startswith("__classbody__"):
            candidate = f"{module_fqn}.{'.'.join(parts)}.<locals>.{name}"
            if candidate in known_fqns:
                return candidate
        parts.pop()
    return None


def _extract_class_from_qualname(qualname: str) -> Optional[str]:
    """Extract the class name from a method's qualname.

    Examples:
        "MyClass.my_method"       → "MyClass"
        "Outer.Inner.method"      → "Outer.Inner"
        "standalone_function"     → None
        "<module>"                → None
        "MyClass.__classbody__"   → "MyClass"
        "MyClass.method.<locals>.inner"  → "MyClass"  (`self` in a closure is the method's)
        "mixin.<locals>.Inner.method"    → "mixin.<locals>.Inner"
    """
    if not qualname or qualname in ("<module>", "<locals>"):
        return None
    while qualname:
        around, _, name = qualname.rpartition(".<locals>.")
        class_part = name.rpartition(".")[0]
        if class_part:
            return f"{around}.<locals>.{class_part}" if around else class_part
        qualname = around
    return None


# ---------------------------------------------------------------------------
# Base class resolution
# ---------------------------------------------------------------------------

def resolve_base_class(base_name: str, table: SymbolTable) -> Optional[str]:
    """Resolve a raw base class name to an absolute FQN.

    Examples (given appropriate symbol table):
        "Animal"    → "zoo.Animal"         (if Animal imported from zoo)
        "BaseModel" → "pydantic.BaseModel" (if BaseModel imported from pydantic)
        "dict"      → "builtins.dict"      (builtin)
        "Unknown"   → None                 (not in table, not a builtin)

    Returns None if unresolvable — callee stored with unresolved flag.
    """
    if not base_name:
        return None

    # Handle dotted base names like `module.ClassName`
    parts = base_name.split(".", maxsplit=1)
    head = parts[0]
    tail = parts[1] if len(parts) > 1 else None

    resolved = table.resolve(head)
    if resolved is not None:
        return f"{resolved}.{tail}" if tail else resolved

    # Check builtins
    if base_name in _PYTHON_BUILTINS:
        return f"builtins.{base_name}"

    # Not resolvable
    return None


# Common Python builtins that appear as base classes
_PYTHON_BUILTINS = frozenset({
    "object", "int", "float", "str", "bytes", "bool", "list", "dict",
    "tuple", "set", "frozenset", "type", "Exception", "BaseException",
    "ValueError", "TypeError", "KeyError", "AttributeError", "RuntimeError",
    "NotImplementedError", "StopIteration", "GeneratorExit", "OSError",
    "IOError", "FileNotFoundError", "PermissionError", "IndexError",
    "OverflowError", "ZeroDivisionError", "MemoryError", "RecursionError",
    "ImportError", "ModuleNotFoundError", "NameError", "UnboundLocalError",
    "AssertionError", "ArithmeticError", "LookupError", "SyntaxError",
    "UnicodeError", "UnicodeDecodeError", "UnicodeEncodeError",
    "enum.Enum", "enum.IntEnum", "enum.Flag",
})
