# boundaries.py
"""Entry points and exit points: where control arrives from outside the codebase,
and where it leaves.

A codebase has no first page. These are the places a reader can start
(entry points) and the places a route through the code ends (exit points). They
are what the reading tree (docs/design/entry-points.md) hangs from.

    entry  script | console | cli | route | handler | api | test
    exit   network | database | filesystem | process | output | library

Every row carries the evidence that made it one, so a reader can judge it:
"[project.scripts] flask = flask.cli:main", "@app.route('/login')".

Rebuilt in full from the stored graph after every index run, like the hierarchy,
so it can never drift from the code. Python is covered in depth; for JavaScript and
TypeScript only package.json (`bin`, `main`) is read so far.

Functions nothing else reaches ("probable" entry points) are left to the reading
tree, which knows what the definite entry points already cover.
"""
from __future__ import annotations

import configparser
import json
import logging
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from .store import GraphStore

logger = logging.getLogger(__name__)

BOUNDARIES_VERSION = "5"          # bump when the rules change, so stored rows are rebuilt

ENTRY_KINDS = ("script", "console", "cli", "route", "handler", "api", "test")
EXIT_KINDS = ("network", "database", "filesystem", "process", "output", "library")


@dataclass(frozen=True, slots=True)
class Boundary:
    node_id: str           # the first-party function, class or module
    direction: str         # entry | exit
    kind: str              # one of ENTRY_KINDS or EXIT_KINDS
    target: str = ""       # exits: what is called outside the repo ("subprocess.run")
    evidence: str = ""     # why this is one, in the reader's terms
    line: int = 0


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------

# Decorators, by the last part of the decorator's dotted name (arguments stripped).
_ROUTE_METHODS = {"route", "get", "post", "put", "patch", "delete", "head", "options",
                  "websocket", "api_route", "add_url_rule"}
_CLI_DECORATORS = {"command", "group"}                       # click, typer, cyclopts
_HANDLER_DECORATORS = {"task", "shared_task", "receiver", "periodic_task", "actor",
                       "on_event", "subscriber"}
# Objects a route decorator hangs off. `@property.getter` and `@cache.get` are not routes.
_ROUTE_OWNERS = re.compile(r"(^|_)(app|bp|blueprint|router|api|route[rs]?|web|server|"
                           r"application|site|ns|namespace)$", re.I)

# Framework hooks: functions a framework calls by name. (path pattern, function names)
_HOOKS: list[tuple[re.Pattern, frozenset[str]]] = [
    # Home Assistant integrations and their platforms
    (re.compile(r"(^|/)homeassistant/components/[^/]+/[^/]+\.py$"),
     frozenset({"async_setup", "async_setup_entry", "async_unload_entry", "async_remove_entry",
                "async_migrate_entry", "async_setup_platform", "setup", "setup_platform",
                "async_get_config_entry_diagnostics", "async_get_device_diagnostics"})),
    # Django app configuration
    (re.compile(r"(^|/)apps\.py$"), frozenset({"ready"})),
]

# Exit categories by module prefix. Longest prefix wins; builtins listed by name.
_EXIT_PREFIXES: dict[str, str] = {}
for _kind, _names in {
    "network": ["socket", "ssl", "http.client", "http.server", "urllib.request", "urllib3",
                "requests", "httpx", "aiohttp", "websocket", "websockets", "grpc", "smtplib",
                "ftplib", "imaplib", "poplib", "paramiko", "zeroconf", "paho", "bleak",
                "serial", "asyncio.open_connection", "asyncio.start_server"],
    "database": ["sqlite3", "psycopg", "psycopg2", "pymysql", "MySQLdb", "mysql.connector",
                 "sqlalchemy", "redis", "pymongo", "motor", "asyncpg", "aiosqlite", "peewee",
                 "cx_Oracle", "oracledb", "cassandra", "elasticsearch", "influxdb",
                 "influxdb_client"],
    "filesystem": ["open", "io.open", "shutil", "tempfile", "glob", "zipfile", "tarfile",
                   "os.remove", "os.unlink", "os.rename", "os.replace", "os.makedirs",
                   "os.mkdir", "os.rmdir", "os.listdir", "os.scandir", "os.walk", "os.stat",
                   "os.chmod", "os.chown", "os.open", "os.path.exists", "os.path.isfile",
                   "os.path.isdir", "os.path.getsize", "os.path.getmtime", "pathlib",
                   "aiofiles"],
    "process": ["subprocess", "os.system", "os.popen", "os.execv", "os.execvp", "os.execve",
                "os.execl", "os.execlp", "os.spawnv", "os.spawnl", "os.fork", "os.kill",
                "multiprocessing", "asyncio.create_subprocess_exec",
                "asyncio.create_subprocess_shell", "pty"],
    "output": ["print", "input", "logging", "sys.stdout", "sys.stderr", "warnings.warn"],
}.items():
    for _name in _names:
        _EXIT_PREFIXES[_name] = _kind

_STDLIB = frozenset(getattr(sys, "stdlib_module_names", ())) | {"builtins"}
# `logger.info(...)`, `_LOGGER.debug(...)`: a module's logger, by convention.
_LOGGER_NAME = re.compile(r"^_?(log|logger|LOGGER|LOG)$")


def classify_exit(target: str, imported_roots: set[str]) -> Optional[str]:
    """The exit kind of a call to *target* outside the repo, or None when it is not
    one: a pure builtin (`len`), a pure standard-library helper (`json.dumps`), or a
    method on an object the parser could not type (`conn.cursor`), which may well
    be first-party code."""
    parts = target.split(".")
    for i in range(len(parts), 0, -1):
        kind = _EXIT_PREFIXES.get(".".join(parts[:i]))
        if kind:
            return kind
    root = parts[0]
    if len(parts) > 1 and _LOGGER_NAME.match(root):
        return "output"
    if root in imported_roots and root not in _STDLIB:
        return "library"
    return None


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------

def _decorator_name(text: str) -> str:
    return text.split("(", 1)[0].strip()


def _entry_from_decorator(text: str, imports: set[str] = frozenset()) -> Optional[str]:
    """The entry kind a decorator makes, given the top-level modules its file imports."""
    name = _decorator_name(text)
    parts = name.split(".")
    last = parts[-1]
    if len(parts) >= 2 and last in _ROUTE_METHODS and _ROUTE_OWNERS.search(parts[-2]):
        return "route"
    # `@click.command()`, `@cli.command()`, or a bare `@command` imported from click:
    # many projects have a `command` decorator of their own.
    if last in _CLI_DECORATORS and len(parts) <= 2 and ({"click", "typer"} & imports):
        return "cli"
    # `@instrumented_task(...)`: projects wrap Celery's @task under their own name.
    if last in _HANDLER_DECORATORS or last.endswith("_task"):
        return "handler"
    return None


def _read_toml(path: Path) -> dict:
    """A TOML file as plain data: tomllib on Python 3.11+, tomlkit (a dependency) before.
    On 3.10 this silently read nothing, and every console script went unseen."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return {}
    try:
        import tomllib
        return tomllib.loads(text)
    except ImportError:
        pass
    except ValueError:
        return {}
    try:
        import tomlkit
        return tomlkit.parse(text).unwrap()
    except Exception:              # tomlkit's parse errors share no base class worth naming
        return {}


def _script_specs(repo_root: Path) -> list[tuple[str, str, str]]:
    """(script name, "module:attr", source file) from packaging metadata."""
    specs: list[tuple[str, str, str]] = []
    pyproject = repo_root / "pyproject.toml"
    if pyproject.is_file():
        data = _read_toml(pyproject)
        project = data.get("project", {})
        for table in ("scripts", "gui-scripts"):
            for name, spec in (project.get(table) or {}).items():
                specs.append((name, str(spec), f"[project.{table}] in pyproject.toml"))
        poetry = data.get("tool", {}).get("poetry", {}).get("scripts") or {}
        for name, spec in poetry.items():
            if isinstance(spec, str):
                specs.append((name, spec, "[tool.poetry.scripts] in pyproject.toml"))
    setup_cfg = repo_root / "setup.cfg"
    if setup_cfg.is_file():
        parser = configparser.ConfigParser()
        try:
            parser.read(setup_cfg, encoding="utf-8")
            block = parser.get("options.entry_points", "console_scripts", fallback="")
        except configparser.Error:
            block = ""
        for line in block.splitlines():
            if "=" in line:
                name, spec = (part.strip() for part in line.split("=", 1))
                specs.append((name, spec, "console_scripts in setup.cfg"))
    setup_py = repo_root / "setup.py"
    if setup_py.is_file():
        text = setup_py.read_text(encoding="utf-8", errors="replace")
        for name, spec in re.findall(r"""["']\s*([\w.-]+)\s*=\s*([\w.]+:[\w.]+)\s*["']""", text):
            specs.append((name, spec, "console_scripts in setup.py"))
    return specs


def _package_json_entries(repo_root: Path) -> list[tuple[str, str, str]]:
    """(kind, file path relative to the repo, evidence) from the root package.json and
    every workspace package's: in a monorepo the app starts in a package
    (Sentry's frontend: static/app/package.json "main": "./index.tsx")."""
    from .parse.js_aliases import _workspace_dirs

    found: list[tuple[str, str, str]] = []
    for folder in [repo_root, *_workspace_dirs(repo_root)]:
        path = folder / "package.json"
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        prefix = str(folder.relative_to(repo_root)).replace("\\", "/").strip(".").strip("/")
        where = f"{prefix}/package.json" if prefix else "package.json"

        def at(file: str) -> str:
            file = file.lstrip("./") if file.startswith("./") else file
            return f"{prefix}/{file}" if prefix else file

        bins = data.get("bin")
        if isinstance(bins, str):
            found.append(("console", at(bins), f"bin in {where}"))
        elif isinstance(bins, dict):
            found += [("console", at(file), f'bin "{name}" in {where}') for name, file in bins.items()
                      if isinstance(file, str)]
        if isinstance(data.get("main"), str):
            found.append(("api", at(data["main"]), f"main in {where}"))
    return found


def detect(store: GraphStore, repo_root: str | Path) -> list[Boundary]:
    """Every entry and exit point the rules find in the stored graph."""
    repo_root = Path(repo_root)
    conn = store.conn
    rows = conn.execute(
        "SELECT id, kind, name, qualname, module, parent, file_path, start_line, decorators, "
        "is_test FROM nodes WHERE kind IN ('module', 'class', 'function')").fetchall()
    nodes = {row["id"]: row for row in rows}
    found: dict[tuple[str, str, str, str], Boundary] = {}

    def add(node_id: str, direction: str, kind: str, evidence: str, target: str = "",
            line: int = 0) -> None:
        key = (node_id, direction, kind, target)
        if key not in found:
            found[key] = Boundary(node_id, direction, kind, target, evidence,
                                  line or (nodes[node_id]["start_line"] if node_id in nodes else 0))

    def lookup(module: str, attr: str) -> Optional[str]:
        candidate = f"{module}.{attr}" if attr else module
        if candidate in nodes:
            return candidate
        hit = conn.execute("SELECT id FROM nodes WHERE module = ? AND qualname = ?",
                           (module, attr)).fetchone()
        return hit["id"] if hit else (module if module in nodes else None)

    # -- console scripts from packaging metadata ------------------------------
    for name, spec, source in _script_specs(repo_root):
        module, _, attr = spec.partition(":")
        node_id = lookup(module.strip(), attr.strip().split(".")[0] if "." not in attr
                         else attr.strip())
        if node_id:
            add(node_id, "entry", "console", f"{source}: {name} = {spec}")
    module_by_file = {row["path"]: row["module_fqn"] for row in
                      conn.execute("SELECT path, module_fqn FROM files")}
    for kind, file, evidence in _package_json_entries(repo_root):
        rel = file[2:] if file.startswith("./") else file
        module = module_by_file.get(rel)
        if module is None:     # "bin/cli" for "bin/cli.js"
            module = next((m for p, m in module_by_file.items()
                           if p.rsplit(".", 1)[0] == rel.rsplit(".", 1)[0]), None)
        if module and module in nodes:
            add(module, "entry", kind, evidence)

    # -- `if __name__ == "__main__":` blocks and __main__.py ------------------
    for row in conn.execute(
            "SELECT s.src, s.dst, s.line, s.guard FROM flow_sites s JOIN nodes n ON n.id = s.src "
            "WHERE n.kind = 'module' AND s.kind = 'CALLS' AND instr(s.guard, '__name__') > 0 "
            "AND instr(s.guard, '__main__') > 0"):
        if nodes[row["src"]]["is_test"]:
            continue
        target = row["dst"] if row["dst"] in nodes else row["src"]
        add(target, "entry", "script",
            f'called under `if __name__ == "__main__"` in {nodes[row["src"]]["file_path"]}',
            line=row["line"])
    for node_id, row in nodes.items():
        if row["kind"] == "module" and row["file_path"].endswith("__main__.py") and not row["is_test"]:
            add(node_id, "entry", "script", f"run by `python -m {row['module'].rsplit('.', 1)[0]}`")

    imported_roots: dict[str, set[str]] = defaultdict(set)   # module → top-level imports
    for row in conn.execute("SELECT src, dst FROM edges WHERE kind = 'IMPORTS' AND external = 1"):
        imported_roots[row["src"]].add(row["dst"].split(".")[0])

    # -- decorators, framework hooks, management commands, tests --------------
    for node_id, row in nodes.items():
        if row["kind"] == "module":
            continue
        path = row["file_path"] or ""
        if row["is_test"]:
            if row["kind"] == "function" and row["name"].startswith("test"):
                add(node_id, "entry", "test", f"test in {path}")
            continue
        for text in json.loads(row["decorators"] or "[]"):
            kind = _entry_from_decorator(text, imported_roots.get(row["module"], set()))
            if kind:
                add(node_id, "entry", kind, f"@{text.strip()[:80]}")
        if row["kind"] == "function":
            for pattern, names in _HOOKS:
                if row["name"] in names and pattern.search(path) and row["parent"] == row["module"]:
                    add(node_id, "entry", "handler",
                        f"{row['name']} is called by the framework ({path})")
            if (row["name"] == "handle" and "/management/commands/" in f"/{path}"
                    and (row["parent"] or "").endswith(".Command")):
                command = Path(path).stem
                add(node_id, "entry", "cli", f"management command `{command}` ({path})")

    # -- Django URLconfs: views named in urls.py ------------------------------
    # A view is passed as a value (`path("x/", views.checkout)`) or, for a class,
    # through `as_view()`. Functions *called* there (`static()`, `include()`) build
    # URL patterns; they are not views. Call sites, not edges: when as_view is
    # inherited, every `XEndpoint.as_view()` lands on the base class's method and
    # their edges merge; each site keeps the class it was called on.
    urlconfs = {node_id for node_id, row in nodes.items()
                if row["kind"] == "module" and not row["is_test"]
                and (row["file_path"] == "urls.py" or row["file_path"].endswith("/urls.py"))}
    if urlconfs:
        marks = ",".join("?" * len(urlconfs))
        for row in conn.execute(f"SELECT src, dst, line FROM edges WHERE kind = 'REFERS' "
                                f"AND src IN ({marks})", sorted(urlconfs)):
            dst = nodes.get(row["dst"])
            if dst is not None and dst["kind"] in ("function", "class") and not dst["is_test"]:
                add(row["dst"], "entry", "route", f"named in {nodes[row['src']]['file_path']}",
                    line=row["line"])
        for row in conn.execute(f"SELECT src, dst, detail, line FROM flow_sites WHERE kind = 'CALLS' "
                                f"AND src IN ({marks}) AND dst LIKE '%.as_view'", sorted(urlconfs)):
            view = row["detail"] if row["detail"] in nodes else row["dst"].removesuffix(".as_view")
            dst = nodes.get(view)
            if dst is not None and dst["kind"] == "class" and not dst["is_test"]:
                add(view, "entry", "route", f"named in {nodes[row['src']]['file_path']}",
                    line=row["line"])

    # -- the public surface: what packages re-export ---------------------------
    # A library is entered through its API, and that lives in subpackages too:
    # django.db.models exports QuerySet and Model, django.http HttpResponse.
    packages = {node_id for node_id, row in nodes.items()
                if row["kind"] == "module" and row["file_path"].endswith("__init__.py")
                and not row["is_test"]}
    top_packages = {node_id for node_id in packages if "." not in node_id}
    for row in conn.execute("SELECT src, dst, detail FROM edges WHERE kind = 'IMPORTS' "
                            "AND external = 0 AND detail IS NOT NULL"):
        if row["src"] not in packages:
            continue
        # One edge per pair of modules: its detail lists every imported name.
        for name in row["detail"].split(", "):
            if name.startswith("_") or name == "*":
                continue
            node_id = f"{row['dst']}.{name}"
            if node_id in nodes and nodes[node_id]["kind"] in ("function", "class"):
                add(node_id, "entry", "api", f"exported by the `{row['src']}` package")
    for node_id, row in nodes.items():
        if (row["parent"] in top_packages and row["kind"] in ("function", "class")
                and not row["name"].startswith("_")):
            add(node_id, "entry", "api", f"defined in the `{row['parent']}` package")

    # -- exits: calls that leave the repository -------------------------------
    first_party_roots = {node_id.split(".")[0] for node_id, row in nodes.items()
                         if row["kind"] == "module"}
    for row in conn.execute(
            "SELECT e.src, e.dst, e.line, n.module, n.is_test FROM edges e JOIN nodes n ON n.id = e.src "
            "WHERE e.kind = 'CALLS' AND e.external = 1"):
        if row["is_test"] or row["dst"].split(".")[0] in first_party_roots:
            continue          # tests are not the program; an unresolved first-party call is not an exit
        # `subprocess.check_output([...]).strip` → the call that leaves: subprocess.check_output
        target = row["dst"].split("(", 1)[0]
        kind = classify_exit(target, imported_roots.get(row["module"], set()))
        if kind:
            add(row["src"], "exit", kind, f"calls {target}", target=target, line=row["line"])

    return list(found.values())


def build_boundaries(store: GraphStore, repo_root: str | Path, commit: bool = True) -> dict[str, int]:
    """Replace the stored entry and exit points; returns counts per kind."""
    found = detect(store, repo_root)
    store.conn.execute("DELETE FROM boundaries")
    store.conn.executemany(
        "INSERT INTO boundaries (node_id, direction, kind, target, evidence, line) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        [(b.node_id, b.direction, b.kind, b.target, b.evidence, b.line) for b in found])
    store.set_meta("boundaries_version", BOUNDARIES_VERSION)
    if commit:
        store.commit()
    counts: dict[str, int] = defaultdict(int)
    for b in found:
        counts[f"{b.direction}:{b.kind}"] += 1
    return dict(counts)


def stored(store: GraphStore, direction: str, kinds: Optional[Iterable[str]] = None) -> list[Boundary]:
    query = "SELECT node_id, direction, kind, target, evidence, line FROM boundaries WHERE direction = ?"
    args: list = [direction]
    if kinds:
        kinds = list(kinds)
        query += f" AND kind IN ({', '.join('?' * len(kinds))})"
        args += kinds
    return [Boundary(*row) for row in store.conn.execute(query + " ORDER BY kind, node_id", args)]
