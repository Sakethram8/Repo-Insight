# mcp/workflow.py
"""The five workflow tools agents are offered: one call per question, plain text back.

    codebase_search  a task, question or bug → the likeliest functions and classes,
                     by meaning, name and graph, each with its evidence, route from an
                     entry point, one hop of callers and callees, and top test. The first
                     ones with their code.
    read_symbol      one function, class, module or folder: summary, contents or
                     numbered source, and on request its callers/importers and tests.
    blast_radius     everything a change to a function, class or module affects: who
                     uses it directly, what that reaches, subclasses, and the tests to run.
    trace_bug        codebase_search after running a failing test command with every test
                     profiled. It runs a command, so it is a tool of its own: a host
                     that approves tools by name never lets "always allow" on the
                     read-only search approve running commands too.
    check_changes    working-tree or branch changes against git: changed definitions,
                     AST logic-flow diffs, callers at risk, and ranked runnable tests.

Each is named for what it does. 0.7's first names (debug_context, inspect_symbol,
trace_failing_test) said little to a model choosing between them and grep: a 9B model
offered them in 56 runs called one in 2. The old names still answer (OLD_NAMES).

Every result says how the map knows it:
    [ran]      it ran in a failing test
    [named]    the query names it, names a function it calls, or names its file
    [similar]  only its words or meaning are close to the query's: check it
"""
from __future__ import annotations

from pathlib import Path
import json
import re
import shlex
from typing import TYPE_CHECKING, Container, Optional

from ..graph import _words as query_words
from ..languages.typed import TYPED_EXTENSIONS
from ..store import like_text
from ..summarize.skeleton import extract_source
from .reading import STRUCTURE_SOURCES, _node, _resolve, rank_issue, start_here, you_are_here

if TYPE_CHECKING:
    from .service import RepoInsightService

TRACE_TIMEOUT = 120          # seconds a failing-test command may run
NEIGHBOURS = 3               # callers and callees shown per suspect
SOURCE_LINES = 400           # longer bodies are cut: inspect a method instead
WHOLE_LINES = 120            # a class longer than this is outlined, not printed
WHOLE_FILE_LINES = 250       # and a file: shown an outline of 169 lines, a model asked five times, then used cat
OUTLINE_ROWS, LOOSE_LINES = 80, 25
OUTPUT_LINES = 15            # lines of a failing command's output shown
CHILDREN_SHOWN = 20          # items listed when inspecting a module or folder

# On 71 older fixes, with the short queries a 9B model really types (about 60 characters,
# never the issue it was told to paste), the right function was somewhere in the answer 40
# times with five places and no names, 49 with ten places, and 60 with three places and
# these names, which is the size of ten places.
SEARCH_PLACES, OUTLINE_FILES, OUTLINE_NAMES = 3, 6, 15
# The first places come with their code: the right function is the first place in 42% of 166
# real issues and among the first two in 53%, and reading it was the model's next step.
# In characters for all of them together, and lines for one.
SHOWN_CODE, CODE_PLACES, EXCERPT_LINES = 3_600, 3, 45

LEGEND = ("[ran] = ran in a failing test; [named] = the query names it, a function it calls or its "
          "file; [similar] = close in meaning only, so check it before trusting it")

# What each agent puts in front of a server's tool names, by the name it connects with.
_HOST_PREFIX = {"opencode": "repo-insight_", "claude-code": "mcp__repo-insight__"}


def _tool(service: "RepoInsightService", name: str) -> str:
    """*name* as the calling agent knows it. "next: read_symbol(symbol)" in an answer made a
    9B model call `read_symbol`, which OpenCode rejects: there it is `repo-insight_read_symbol`."""
    return _HOST_PREFIX.get((service.client_name or "").lower(), "") + name


def _next_step(service: "RepoInsightService") -> str:
    return (f"next: {_tool(service, 'read_symbol')}(symbol) for any other code, "
            f"{_tool(service, 'blast_radius')}(symbol) before changing it")


_OVERVIEW_QUERY = re.compile(
    r"\b(overview|architecture|entry\s*points?|where\s+to\s+start|project\s+structure|"
    r"how\s+(?:is|does)\s+this\s+(?:repo|repository|project|codebase))\b",
    re.I,
)
_SOURCE_EXTS = frozenset({".py", ".pyi", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".go", *TYPED_EXTENSIONS})


def _where(node) -> str:
    return f"{node.file_path}:{node.start_line}" if node is not None and node.file_path else "?"


def _span(node) -> str:
    """`src/a.py:12-40`: enough to read or edit it without looking it up again."""
    if node is None or not node.file_path:
        return "?"
    end = f"-{node.end_line}" if node.end_line and node.end_line != node.start_line else ""
    return f"{node.file_path}:{node.start_line}{end}"


def _test_id(node) -> str:
    """A runnable id: `tests/test_auth.py::TestAuth::test_x`, `./internal/store:TestFind`."""
    if node.language in ("python", "go") and node.qualname:
        from ..affected import _runnable
        return _runnable(node)
    return f"{node.id} ({_where(node)})"


def _top_test(service: "RepoInsightService", node_id: str) -> str:
    hits = service.graph.tests_reaching(node_id, limit=1)
    return _test_id(hits[0].node) if hits and hits[0].node is not None else "-"


def _callers(service: "RepoInsightService", node_id: str, limit: int) -> list[str]:
    out = []
    for hit in service.graph.blast_radius(node_id, max_depth=1):
        if hit.node is None or hit.node.is_test:
            continue
        out.append(f"{hit.id} ({_where(hit.node)})" + (f" [{hit.link}]" if hit.link != "code" else ""))
        if len(out) >= limit:
            break
    return out


def _callers_line(service: "RepoInsightService", node_id: str, limit: int = 10) -> str:
    """`callers: 2 in the code: … | 1 in tests: …`; what is left out is said."""
    hits = [hit for hit in service.graph.blast_radius(node_id, max_depth=1) if hit.node is not None]
    parts = []
    for name, some in (("in the code", [h for h in hits if not h.node.is_test]), ("in tests", [h for h in hits if h.node.is_test])):
        if some:
            shown = [f"{h.id} ({_where(h.node)})" + (f" [{h.link}]" if h.link != "code" else "") for h in some[:limit]]
            parts.append(f"{len(some)} {name}: " + ", ".join(shown) + (f", … +{len(some) - limit} more ({_tool(service, 'blast_radius')} "
                                                    "lists them)" if len(some) > limit else ""))
    return "callers: " + (" | ".join(parts) if parts else "none in the map")


def _callees(service: "RepoInsightService", node_id: str, limit: int) -> list[str]:
    edges = sorted((e for e in service.graph.out.get(node_id, ())
                    if e.kind in ("CALLS", "INITS") and not e.external),
                   key=lambda e: (e.first_seq is None, e.first_seq or 0))
    names = []
    for edge in edges:
        if edge.dst not in names and service.graph.node(edge.dst) is not None:
            names.append(edge.dst)
        if len(names) >= limit:
            break
    return names


def _evidence(node_id: str, sources: dict[str, set[str]], ran_failing: dict[str, int]) -> str:
    if ran_failing.get(node_id):
        return "ran"
    if sources.get(node_id, set()) & set(STRUCTURE_SOURCES):
        return "named"
    return "similar"


def _max_results(value) -> int:
    return max(1, min(int(value), 10))


def _entry_overview_lines(service: "RepoInsightService") -> list[str]:
    info = start_here(service, per_kind=2)
    groups = info.get("entry_points") or {}
    if not groups:
        return []
    lines = ["# entry points:"]
    for kind, group in groups.items():
        for item in group.get("top", [])[:2]:
            why = f" — {item['why']}" if item.get("why") else ""
            lines.append(f"- [{kind}] {item['fqn']} ({item.get('file') or '?'}) "
                         f"leads to {item['leads_to']}{why}")
    return lines


def codebase_search(service: "RepoInsightService", query: str, max_results: int = SEARCH_PLACES) -> str:
    """The code a task, question or bug is about, from the map alone. Runs nothing."""
    max_results = _max_results(max_results)
    if not (query or "").strip():
        return "error: query is empty; describe the behaviour, or paste the issue"
    ordered, sources, _ = rank_issue(service, query)
    lines: list[str] = []
    if _OVERVIEW_QUERY.search(query) or not ordered:
        lines.extend(_entry_overview_lines(service))
    from .fields import named_in
    answer = _suspects(service, lines, ordered, sources, {}, max_results, outlines=True, query=query)
    if named := named_in(service, query):
        answer += f"\nstruct fields the text names: {', '.join(named)}; {_tool(service, 'blast_radius')} on one shows who writes and reads it"
    if left := not_mapped(service):
        answer += f"\n{left}"
    return answer


_IMPORT_LINE = re.compile(r"\s*(import\s|from\s+\S+\s+import\b|package\s|#|//|\"\"\"|\'\'\')")
_STATEMENT = re.compile(r"(?!try\b|except\b|else\b|finally\b)[A-Za-z_$]")
_SHELL_OPERATORS = frozenset({"&&", "||", "|", "|&", ";", ";;", "&", ">", ">>", ">|",
                              "<", "<<", "<<<", "&>", "&>>", ">&", "<&"})
_ENV_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")


def _shell_syntax(text: str, command: list[str]) -> Optional[str]:
    """The first piece of *text* only a shell would understand: a control, pipe or
    redirect operator (quoted ones are arguments: -k "a|b"), or a leading VAR=1."""
    if _ENV_ASSIGNMENT.match(command[0]):
        return command[0]
    lexer = shlex.shlex(text, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True             # split at operators even with no spaces: x;y
    try:
        for token in lexer:
            if token in _SHELL_OPERATORS or (token and set(token) <= set(";&|<>")):
                return token
    except ValueError:
        return None
    return None


def trace_bug(service: "RepoInsightService", failing_test_cmd: str, issue_text: str = "",
              max_results: int = 5) -> str:
    """Run *failing_test_cmd* with every test profiled, then rank what the failing tests
    ran together with the issue's words."""
    from ..paths import child_env
    from ..trace import trace
    max_results = _max_results(max_results)
    try:
        command = shlex.split(failing_test_cmd or "")
    except ValueError as exc:
        return f"error: could not read failing_test_cmd: {exc}"
    if not command:
        return "error: failing_test_cmd is empty"
    shell = _shell_syntax(failing_test_cmd, command)
    if shell:
        return (f"error: failing_test_cmd runs directly without a shell (found '{shell}'); "
                "pass a plain test command like 'pytest tests/test_x.py'")
    ordered, sources, _ = rank_issue(service, issue_text)
    # The command came from an agent: it starts without the server's keys and tokens.
    report = trace(service.store, command, cwd=service.repo_root, shown=max_results,
                   text=ordered[:50], capture=True, timeout=TRACE_TIMEOUT, env=child_env())
    # TODO(#4): this is the worker thread's own service (workspace.py SLOW_TOOLS), so
    # the event-loop service's caches are not dropped. Harmless while trace writes only
    # meta keys; if trace ever stores graph or observed-call data, invalidate the main
    # service too (e.g. bump RepoState._generation after a slow tool).
    service.invalidate()                         # trace stored what it ran
    if report.not_started:
        return (f"error: {report.not_started}; failing_test_cmd must start with a test "
                "runner this repository can run, like 'pytest tests/test_x.py'")
    failing = report.failing
    lines = [f"trace: {report.tests} tests ran, {len(failing)} failed"
             + (": " + ", ".join(failing[:3]) + (" …" if len(failing) > 3 else "") if failing else "")]
    lines += [f"note: {note}" for note in report.notes]
    if report.output and (failing or not report.tests):
        tail = [line for line in report.output.splitlines() if line.strip()][-OUTPUT_LINES:]
        lines += ["output (last lines):"] + ["  " + line[:200] for line in tail]
    ranked, ran_failing = ordered, {}
    if report.suspects:
        ranked = [s.id for s in report.suspects]
        ran_failing = {s.id: s.failing_ran for s in report.suspects}
    return _suspects(service, lines, ranked, sources, ran_failing, max_results)


def _outlines(service: "RepoInsightService", ranked: list[str], shown: list[str]) -> list[str]:
    """What else the likeliest files hold, by name.

    The search often finds the file and misses the function: a helper the fix belongs in
    rarely shares a word with the issue ("better jump tables": `_is_relocatable`). The model
    knows what such a name does; it only has to see it. Kept when a file holds more than
    fit: what the search ranked, then what the places shown call or are called by."""
    files = list(dict.fromkeys(node.file_path for node in (_node(service, n) for n in ranked)
                               if node is not None and node.file_path))[:OUTLINE_FILES]
    place = {node_id: i for i, node_id in enumerate(ranked)}
    near = {edge.dst for n in shown for edge in service.graph.out.get(n, ())}
    near |= {edge.src for n in shown for edge in service.graph.inc.get(n, ())}
    lines = []
    for file in files:
        rows = [row for row in service.store.conn.execute(
            "SELECT id, name, qualname, start_line FROM nodes WHERE file_path = ? AND is_test = 0 "
            "AND kind IN ('function', 'class') ORDER BY start_line, id", (file,))
            if row["id"] not in shown and "<locals>" not in row["id"]]
        first = sorted(rows, key=lambda row: (place.get(row["id"], len(place)), row["id"] not in near,
                                              row["start_line"]))[:OUTLINE_NAMES]
        if not first:
            continue
        kept = {row["id"] for row in first}
        names = [row["qualname"] or row["name"] for row in rows if row["id"] in kept]
        more = f", … {len(rows) - len(names)} more" if len(rows) > len(names) else ""
        lines.append(f"- {file}: {', '.join(names)}{more}")
    if lines:
        lines.insert(0, "# also in the likeliest files (when none of the places above fits, "
                        "the right one is often here):")
    return lines


def _excerpt(service: "RepoInsightService", node, words: set[str], room: int) -> Optional[list[str]]:
    """The code of *node*, numbered: all of it when short, else its first lines and the part
    that shares most words with the query. None when that takes more than *room* characters."""
    source = extract_source(node, service.repo_root, max_lines=SOURCE_LINES * 5) if node.file_path else None
    if not source:
        return None
    first, body = max(node.start_line or 1, 1), source.splitlines()
    numbered = [f"{first + i}: {line[:200]}" for i, line in enumerate(body)]
    if len(body) > EXCERPT_LINES:
        head, window = 4, EXCERPT_LINES - 6
        found = [words & query_words(line) for line in body]
        # Rare words say more: one that is on every other line of the function says nothing.
        often: dict[str, int] = {}
        for one in found:
            for word in one:
                often[word] = often.get(word, 0) + 1
        def worth(start: int) -> float:
            return sum(1 / often[word] for word in set().union(*found[start:start + window]))
        start = max(range(head, max(head + 1, len(body) - window + 1)), key=lambda i: (round(worth(i), 6), -i))
        after = len(body) - (start + window)
        numbered = (numbered[:head] + ([f"… {start - head} lines …"] if start > head else [])
                    + numbered[start:start + window]
                    + ([f"… {after} more lines: {_tool(service, 'read_symbol')}({node.id})"] if after > 0 else []))
    return numbered if sum(len(line) + 1 for line in numbered) <= room else None


def _suspects(service: "RepoInsightService", lines: list[str], ranked: list[str],
              sources: dict[str, set[str]], ran_failing: dict[str, int], max_results: int,
              outlines: bool = False, query: str = "") -> str:
    everything = ranked
    ranked = [n for n in ranked if _node(service, n) is not None][:max_results]
    if not ranked:
        lines.append(f"nothing found: try the words the code would use, or {_tool(service, 'trace_bug')} "
                     "with a failing test command")
        return "\n".join(lines)

    lines.append("# likeliest first: evidence | symbol | file:lines | top test")
    room, words = SHOWN_CODE if query else 0, query_words(query)
    for i, node_id in enumerate(ranked, 1):
        node = _node(service, node_id)
        lines.append(f"{i}. [{_evidence(node_id, sources, ran_failing)}] | {node_id} | "
                     f"{_span(node)} | {_top_test(service, node_id)}")
        if node.summary:
            lines.append(f"   {node.summary[:120]}")
        route = you_are_here(service, node_id)
        if route and " → " in route:             # one step alone says only where it is
            lines.append(f"   route: {route}")
        callers = _callers(service, node_id, NEIGHBOURS)
        if callers:
            lines.append("   callers: " + ", ".join(callers))
        code = _excerpt(service, node, words, room) \
            if room and i <= CODE_PLACES and node.kind == "function" else None
        if code:
            room -= sum(len(line) + 1 for line in code)
            lines += code
            continue
        if i == 1 and node.kind == "function":
            room = 0                                     # its code did not fit: a later one's would mislead
        callees = _callees(service, node_id, NEIGHBOURS)
        if callees:
            lines.append("   calls: " + ", ".join(callees))
    if outlines:
        lines += _outlines(service, everything, ranked)
    lines += [LEGEND, _next_step(service)]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# read_symbol: functions, classes, modules, folders and <repo>
# ---------------------------------------------------------------------------


_FILE_AND = re.compile(r"^(?P<file>[^:#]*\.\w+)(?:::|:|#)(?P<rest>.+)$")
_LINES = re.compile(r"^L?(\d+)(?:[-:,].*)?$")


def _in_file(service: "RepoInsightService", file: str) -> list[str]:
    """The mapped files a path can mean: that path, or every one that ends with it."""
    path = file.replace("\\", "/").removeprefix("./").strip("/")
    if not path:
        return []
    conn = service.store.conn
    found = [r["file_path"] for r in conn.execute(
        "SELECT DISTINCT file_path FROM nodes WHERE file_path = ?", (path,))]
    if not found:
        found = [r["file_path"] for r in conn.execute(
            "SELECT DISTINCT file_path FROM nodes WHERE file_path LIKE ? ESCAPE '!' "
            "ORDER BY length(file_path), file_path LIMIT 6", ("%/" + like_text(path),))]
    if not found:                       # an absolute path: the longest mapped file it ends with
        parts = path.split("/")
        for start in range(1, len(parts)):
            found = [r["file_path"] for r in conn.execute(
                "SELECT DISTINCT file_path FROM nodes WHERE file_path = ?", ("/".join(parts[start:]),))]
            if found:
                break
    return found


def _written_loosely(service: "RepoInsightService", text: str) -> tuple[Optional[str], list[str]]:
    """What a name that is no exact id most likely means, or the candidates when that is
    unclear. Models write `path/file.py::name`, `file.py:150`, `name()`, `renderOutput`,
    or a name with its leading underscore dropped, and an error sends them back to grep."""
    conn = service.store.conn
    text = re.sub(r"\(.*\)$", "", text.strip().strip("`'\"").strip())
    files: list[str] = []
    split = _FILE_AND.match(text)
    if split:
        files, text = _in_file(service, split["file"]), split["rest"].replace("::", ".").strip("` ")
        lines = _LINES.match(text)
        if lines and len(files) == 1:
            row = conn.execute(
                "SELECT id FROM nodes WHERE file_path = ? AND ((start_line <= ? AND end_line >= ?) "
                "OR kind = 'module') ORDER BY kind = 'module', end_line - start_line LIMIT 1",
                (files[0], int(lines[1]), int(lines[1]))).fetchone()
            return (row["id"] if row else None), []
        if lines or not files:
            return None, files if lines else []
    elif Path(text).suffix in _SOURCE_EXTS or "/" in text:
        modules = [r["id"] for f in _in_file(service, text) for r in conn.execute(
            "SELECT id FROM nodes WHERE file_path = ? AND kind = 'module'", (f,))]
        return (modules[0], []) if len(modules) == 1 else (None, modules[:5])

    wanted = [part.replace("_", "").lower() for part in re.split(r"[.:/#]+", text) if part]
    if not wanted or len(wanted[-1]) < 2:
        return None, []
    where, args = "", []
    if files:
        where, args = f" AND file_path IN ({','.join('?' * len(files))})", list(files)
    last = text.replace("::", ".").rsplit(".", 1)[-1]
    scored = []
    for row in conn.execute("SELECT id, name, is_test, fan_in FROM nodes WHERE kind IN ('function', 'class', 'module') "
                            "AND replace(lower(name), '_', '') = ?" + where, [wanted[-1], *args]):
        have, same = [part.replace("_", "").lower() for part in row["id"].split(".")], 0
        while same < min(len(have), len(wanted)) and have[-1 - same] == wanted[-1 - same]:
            same += 1
        scored.append((-same, row["name"] != last, row["is_test"], -row["fan_in"], row["id"]))
    scored.sort()
    if scored:
        best = [s for s in scored if s[:3] == scored[0][:3]]
        # The parts before the name must agree too, unless the file already settled it.
        agrees = -best[0][0] >= min(2, len(wanted)) or bool(files)
        if len(best) == 1 and agrees:
            return best[0][-1], []
        return None, [s[-1] for s in scored[:5]]
    near = [r["id"] for r in conn.execute(
        "SELECT id FROM nodes WHERE kind IN ('function', 'class') AND is_test = 0 AND length(name) > 4 "
        "AND (instr(replace(lower(name), '_', ''), ?) OR instr(?, replace(lower(name), '_', '')))" + where
        + " ORDER BY instr(replace(lower(name), '_', ''), ?) = 0, abs(length(name) - ?), fan_in DESC, id LIMIT 5",
        [wanted[-1], wanted[-1], *args, wanted[-1], len(last)])] if len(wanted[-1]) > 4 else []
    return None, near


def _resolve_target(service: "RepoInsightService", symbol_id: str) -> tuple[Optional[str], Optional[dict]]:
    text = (symbol_id or "").strip()
    path_like = (text in ("", ".", "./", "/", "<repo>")
                 or "/" in text or "\\" in text
                 or text.startswith("dir:")
                 or Path(text).suffix in _SOURCE_EXTS)
    if path_like:
        node_id, error = service.locate(text or ".")
    else:
        node_id, error = _resolve(service, text)
        if node_id is None:
            node_id = service.locate(text)[0]
    if node_id is not None:
        return node_id, None
    node_id, candidates = _written_loosely(service, text)
    if node_id is not None:
        return node_id, None
    return None, {**(error or {}), **({"did_you_mean": candidates} if candidates else {})}


def _namesakes(service: "RepoInsightService", symbol: str, node: "Node") -> str:
    """A line naming the other definitions when *symbol* was a bare name several share, so
    an answer about one of them is not taken for the only one."""
    if symbol.strip() != node.name:
        return ""
    others = [r["id"] for r in service.store.conn.execute(
        "SELECT id FROM nodes WHERE name = ? AND id != ? AND is_test = 0 AND kind IN ('function', 'class') "
        "AND NOT (file_path = ? AND qualname = ?) ORDER BY fan_in DESC, id LIMIT 6",      # nor its overload stubs
        (node.name, node.id, node.file_path, node.qualname))]
    return f"others with this name (ask again with the one you mean): {', '.join(others[:5])}{', …' if len(others) > 5 else ''}" if others else ""


def _module_callers(service: "RepoInsightService", module_id: str, limit: int = 10) -> list[str]:
    conn = service.store.conn
    importers = [f"{r['src']} (imports)" for r in conn.execute(
        "SELECT e.src FROM edges e JOIN nodes n ON n.id = e.src "
        "WHERE e.kind = 'IMPORTS' AND e.dst = ? AND n.is_test = 0 "
        "ORDER BY e.count DESC, e.src LIMIT ?", (module_id, limit))]
    seen = set(importers)
    members = [r["id"] for r in conn.execute(
        "SELECT id FROM nodes WHERE module = ? AND kind IN ('function', 'class') "
        "ORDER BY fan_in DESC LIMIT 15", (module_id,))]
    for member_id in members:
        for hit in service.graph.blast_radius(member_id, max_depth=1):
            if hit.node is None or hit.node.is_test or hit.node.module == module_id:
                continue
            label = f"{hit.id} ({_where(hit.node)})"
            if label not in seen:
                seen.add(label)
                importers.append(label)
            if len(importers) >= limit:
                return importers
    return importers[:limit]


def _module_tests(service: "RepoInsightService", module_id: str, limit: int = 6) -> list[str]:
    from ..affected import is_test_case
    conn = service.store.conn
    tests: list[str] = []
    seen: set[str] = set()
    members = [r["id"] for r in conn.execute(
        "SELECT id FROM nodes WHERE module = ? AND kind IN ('function', 'class') "
        "ORDER BY fan_in DESC, start_line LIMIT 15", (module_id,))]
    for member_id in members:
        for hit in service.graph.tests_reaching(member_id, limit=3):
            if hit.node is not None and hit.id not in seen:
                seen.add(hit.id)
                tests.append(_test_id(hit.node))
                if len(tests) >= limit:
                    return tests
    for row in conn.execute(
            "SELECT e.src FROM edges e JOIN nodes n ON n.id = e.src "
            "WHERE e.kind = 'IMPORTS' AND e.dst = ? AND n.is_test = 1 ORDER BY e.src", (module_id,)):
        mod = service.graph.node(row["src"])
        if mod is not None and is_test_case(mod) and mod.id not in seen:
            seen.add(mod.id)
            tests.append(_test_id(mod))
        for child in service.store.iter_nodes(file_path=mod.file_path if mod else None):
            if is_test_case(child) and child.id not in seen:
                seen.add(child.id)
                tests.append(_test_id(child))
                if len(tests) >= limit:
                    return tests
    return tests[:limit]


def _inspect_container(service: "RepoInsightService", node, include_source: bool,
                       include_callers: bool, include_tests: bool) -> str:
    conn = service.store.conn
    where = (node.file_path + "/" if node.kind == "directory" and node.file_path
             else (node.file_path or "."))
    lines = [f"{node.id} | {node.kind} | {where}"]
    if node.summary:
        lines.append(node.summary[:200])

    if node.kind == "module":
        kids = [r for r in conn.execute(
            "SELECT id, kind, name, start_line, fan_in FROM nodes "
            "WHERE parent = ? AND kind IN ('class', 'function') "
            "ORDER BY fan_in DESC, start_line", (node.id,)).fetchall()]
        if kids:
            shown = [f"{'class ' if r['kind'] == 'class' else ''}{r['name']} (:{r['start_line']})"
                     for r in kids[:CHILDREN_SHOWN]]
            more = f", … +{len(kids) - CHILDREN_SHOWN} more" if len(kids) > CHILDREN_SHOWN else ""
            lines.append("defines: " + ", ".join(shown) + more)
        if include_callers:
            callers = _module_callers(service, node.id)
            lines.append("callers: " + (", ".join(callers) if callers else "none in the map"))
        if include_tests:
            tests = _module_tests(service, node.id)
            lines.append("tests: " + (", ".join(tests) if tests else "none reach it in the map"))
        if include_source and node.file_path:
            outline = _outline(service, node)
            if outline and node.id in _outlined(service):       # it has the outline, and still wants the file
                return "\n".join(lines[:1] + _file_lines(service, node.file_path, 1, WHOLE_FILE_LINES))
            if outline:
                _outlined(service).add(node.id)
            source = None if outline else extract_source(node, service.repo_root, max_lines=SOURCE_LINES)
            if outline:
                lines = [line for line in lines if not line.startswith("defines: ")] + outline
            elif source is None:
                lines.append(f"(could not read {node.file_path})")
            else:
                first = max(node.start_line or 1, 1)
                lines += [f"{first + i}: {line}" for i, line in enumerate(source.splitlines())]
                total = (node.end_line or first) - first + 1
                if total > SOURCE_LINES:
                    lines.append(f"… {total - SOURCE_LINES} more lines; inspect one of its definitions")
        return "\n".join(lines)

    # directory or <repo>
    kids = conn.execute(
        "SELECT n.id, n.kind, n.name, n.child_count, n.summary FROM edges e "
        "JOIN nodes n ON n.id = e.dst WHERE e.src = ? AND e.kind = 'CONTAINS' "
        "ORDER BY CASE WHEN n.kind = 'directory' THEN 0 ELSE 1 END, n.fan_in DESC, n.name",
        (node.id,)).fetchall()
    if kids:
        lines.append(f"contains ({len(kids)}):")
        for r in kids[:CHILDREN_SHOWN]:
            suffix = "/" if r["kind"] == "directory" else ""
            count = f" ({r['child_count']} items)" if r["child_count"] else ""
            summary = f" — {r['summary'][:90]}" if r["summary"] else ""
            lines.append(f"- {r['id']}{suffix}{count}{summary}")
        if len(kids) > CHILDREN_SHOWN:
            lines.append(f"… +{len(kids) - CHILDREN_SHOWN} more")
    deps = conn.execute(
        "SELECT dst, count FROM edges WHERE src = ? AND kind = 'DEPENDS_ON' "
        "ORDER BY count DESC LIMIT 8", (node.id,)).fetchall()
    if deps:
        lines.append("depends on: " + ", ".join(f"{r['dst']} ×{r['count']}" for r in deps))
    if include_callers:
        users = conn.execute(
            "SELECT src, count FROM edges WHERE dst = ? AND kind = 'DEPENDS_ON' "
            "ORDER BY count DESC LIMIT 8", (node.id,)).fetchall()
        lines.append("callers: " + (", ".join(f"{r['src']} ×{r['count']}" for r in users)
                                    if users else "none in the map"))
    if include_tests:
        prefix = (node.file_path.rstrip("/") + "/") if node.file_path else ""
        clause = "AND file_path LIKE ? ESCAPE '!'" if prefix else ""
        params = (like_text(prefix) + "%",) if prefix else ()
        targets = [r["id"] for r in conn.execute(
            f"SELECT id FROM nodes WHERE kind IN ('function', 'class') AND is_test = 0 {clause} "
            "ORDER BY fan_in DESC LIMIT 15", params)]
        tests: list[str] = []
        seen: set[str] = set()
        for target_id in targets:
            for hit in service.graph.tests_reaching(target_id, limit=2):
                if hit.node is not None and hit.id not in seen:
                    seen.add(hit.id)
                    tests.append(_test_id(hit.node))
                    if len(tests) >= 6:
                        break
            if len(tests) >= 6:
                break
        lines.append("tests: " + (", ".join(tests) if tests else "none reach it in the map"))
    return "\n".join(lines)


def _outline(service: "RepoInsightService", node) -> list[str]:
    """What a long class or file holds, a line for each definition: its lines, parameters
    and purpose, then the code outside them. Empty when the whole source is short enough to print.

    Printing 400 lines cost a small model up to 8,000 of its 30,000 free tokens; after a few
    of those it had forgotten the task. It needs one function, and this says which."""
    first = max(node.start_line or 1, 1)
    most = WHOLE_FILE_LINES if node.kind == "module" else WHOLE_LINES
    if (node.end_line or first) - first + 1 <= most or not node.file_path:
        return []
    rows = [row for row in service.store.conn.execute(
        "SELECT id, kind, name, qualname, params, summary, start_line, end_line FROM nodes "
        "WHERE file_path = ? AND kind IN ('function', 'class') AND id != ? AND start_line >= ? AND end_line <= ? "
        "ORDER BY start_line, end_line DESC, id", (node.file_path, node.id, first, node.end_line or first))
        if "<locals>" not in row["id"]]
    if not rows:
        return []
    lines = [f"# {len(rows)} definitions in {(node.end_line or first) - first + 1} lines; "
             f"{_tool(service, 'read_symbol')}(name) shows the code of one, "
             f"(\"{node.file_path}:{first}-{first + WHOLE_FILE_LINES - 1}\") any lines:"]
    for row in rows[:OUTLINE_ROWS]:
        name = row["qualname"] or row["name"]
        if node.kind == "class":
            name = name.removeprefix((node.qualname or node.name) + ".")
        if row["kind"] == "function":
            args = [str(a) for a in json.loads(row["params"] or "[]") if a not in ("self", "cls")]
            name += "(" + ", ".join(args[:5]) + (", …" if len(args) > 5 else "") + ")"
        gist = " ".join((row["summary"] or "").split())
        lines.append(f"{row['start_line']}-{row['end_line']}: {'class ' if row['kind'] == 'class' else ''}{name}"
                     + (f" - {gist[:90]}" if gist else ""))
    if len(rows) > OUTLINE_ROWS:
        lines.append(f"… +{len(rows) - OUTLINE_ROWS} more: " + ", ".join(r["name"] for r in rows[OUTLINE_ROWS:][:60]))
    source = extract_source(node, service.repo_root, max_lines=1_000_000) or ""
    inside = {n for row in rows for n in range(row["start_line"], (row["end_line"] or row["start_line"]) + 1)}
    # The first line of each statement: constants and tables, not what they or an import hold.
    told = {line.strip().strip("\"'") for line in (node.docstring or "").splitlines()}
    source_lines = source.splitlines()
    margin = 0 if node.kind == "module" else min(
        (len(line) - len(line.lstrip()) for line in source_lines[1:] if line.strip()), default=0)
    loose = [f"{n}: {line[:160]}" for n, line in enumerate(source_lines, first)
             if n not in inside and (n > first or node.kind == "module") and _STATEMENT.match(line[margin:])
             and not line[:margin].strip() and not _IMPORT_LINE.match(line) and line.strip().strip("\"'") not in told]
    if loose:
        lines.append("# other statements" + (f" (first {LOOSE_LINES} of {len(loose)} lines)" if len(loose) > LOOSE_LINES else "") + ":")
        lines += loose[:LOOSE_LINES]
    return lines


_LINE_RANGE = re.compile(r"^(?P<path>[^:\s]+):(?:L)?(?P<first>\d+)\s*[-–:]\s*(?:L)?(?P<last>\d+)$")


def _outlined(service: "RepoInsightService") -> set[str]:
    """The files this session was given the outline of."""
    if not hasattr(service, "outlined_files"):
        service.outlined_files = set()
    return service.outlined_files


def _file_lines(service: "RepoInsightService", rel_path: str, first: int, last: int) -> list[str]:
    """Lines *first* to *last* of a file in the map, numbered, at most SOURCE_LINES, and how to go on."""
    try:
        text = (Path(service.repo_root) / rel_path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return [f"(could not read {rel_path})"]
    first, last = max(first, 1), min(last, len(text), max(first, 1) + SOURCE_LINES - 1)
    if first > len(text):
        return [f"({rel_path} has {len(text)} lines)"]
    more = [f"… {len(text) - last} more lines: {_tool(service, 'read_symbol')}"
            f"(\"{rel_path}:{last + 1}-{min(last + WHOLE_FILE_LINES, len(text))}\")"] if last < len(text) else []
    return [f"{n}: {line}" for n, line in enumerate(text[first - 1:last], first)] + more


def _file_named(service: "RepoInsightService", path: str) -> Optional[str]:
    """The one file of the map that *path* names: whole, by its end, or without its extension."""
    path = path.strip().replace("\\", "/").removeprefix(str(service.repo_root).replace("\\", "/") + "/").removeprefix("./")
    rows = {row[0] for row in service.store.conn.execute(
        "SELECT file_path FROM nodes WHERE kind = 'module' AND (file_path = ? OR file_path LIKE ? ESCAPE '!' "
        "OR file_path LIKE ? ESCAPE '!')", (path, "%/" + like_text(path), like_text(path) + ".%"))}
    return path if path in rows else next(iter(rows)) if len(rows) == 1 else None


def not_mapped(service: "RepoInsightService") -> str:
    """Said when files were left out because their language's grammar is not installed."""
    left = json.loads(service.store.get_meta("missing_languages") or "{}")
    if not left:
        return ""
    return ("warning: not in the map: " + ", ".join(f"{n} {lang} file(s)" for lang, n in sorted(left.items()))
            + "; their grammar packages are missing where Repo-Insight is installed (reinstall repo-insight-mcp). Use grep for those")


def _not_in_map(service: "RepoInsightService", symbol: str, error: Optional[dict]) -> str:
    did = (error or {}).get("did_you_mean")
    if left := not_mapped(service):
        return f"error: '{symbol}' is not in the map" + (f"; did you mean: {', '.join(did)}" if did else "") + f"\n{left}"
    return (f"error: '{symbol}' is not in the map; "
            + (f"did you mean: {', '.join(did)}" if did else
               f"call {_tool(service, 'codebase_search')} with words from the task to find it"))


def _field(service: "RepoInsightService", symbol: str) -> Optional[str]:
    """The answer when *symbol* is a struct field or a global variable of C or C++ code."""
    from .fields import about_field, find_field
    if "/" in (symbol or ""):
        return None
    found, others = find_field(service, symbol)
    if found is None or (("->" not in symbol) and service.store.conn.execute(
            "SELECT 1 FROM nodes WHERE id = ? OR (name = ? AND kind IN ('function', 'class'))", (symbol.strip(), symbol.strip())).fetchone()):
        return None
    return about_field(service, *found, others)


def read_symbol(service: "RepoInsightService", symbol: str, include_source: bool = True,
                include_callers: bool = False, include_tests: bool = False) -> str:
    if (asked := _LINE_RANGE.match((symbol or "").strip())) and (path := _file_named(service, asked["path"])) and not (
            # the lines of one definition, as a search result gives them: that definition
            service.store.conn.execute("SELECT 1 FROM nodes WHERE file_path = ? AND start_line = ? AND end_line = ? "
                                       "AND kind IN ('function', 'class')", (path, int(asked["first"]), int(asked["last"]))).fetchone()):
        return "\n".join([path] + _file_lines(service, path, int(asked["first"]), int(asked["last"])))
    if field := _field(service, symbol):
        return field
    node_id, error = _resolve_target(service, symbol)
    if (error or node_id is None) and "/" in (symbol or "") and (path := _file_named(service, symbol)):
        node_id, error = _resolve_target(service, path)
    if error or node_id is None:
        return _not_in_map(service, symbol, error)
    node = _node(service, node_id)
    if node.kind in ("module", "directory", "repo"):
        return _inspect_container(service, node, include_source, include_callers, include_tests)

    head = f"{node_id} | {node.kind} | " + (f"{node.file_path}:{node.start_line}-{node.end_line}"
                                           if node.file_path else "?")
    lines = [head]
    if same := _namesakes(service, symbol, node):
        lines.append(same)
    if node.summary:
        lines.append(node.summary[:200])
    if include_callers:
        lines.append(_callers_line(service, node_id))
    if include_tests:
        tests = [_test_id(hit.node) for hit in service.graph.tests_reaching(node_id, limit=5)
                 if hit.node is not None]
        lines.append("tests: " + (", ".join(tests) if tests else "none reach it in the map"))
    if include_source:
        outline = _outline(service, node) if node.kind == "class" else []
        source = extract_source(node, service.repo_root, max_lines=SOURCE_LINES) \
            if node.file_path and not outline else None
        if outline:
            lines += outline
        elif source is None:
            lines.append(f"(could not read {node.file_path})")
        else:
            # Each line with its number in the file, so an edit can be anchored without
            # reading the file again.
            first = max(node.start_line or 1, 1)
            lines += [f"{first + i}: {line}" for i, line in enumerate(source.splitlines())]
            total = (node.end_line or first) - first + 1
            if total > SOURCE_LINES:
                lines.append(f"… {total - SOURCE_LINES} more lines; inspect one of its methods")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# blast_radius: everything a change to one symbol affects
# ---------------------------------------------------------------------------


def _call_line(service: "RepoInsightService", src: str, dst: str) -> Optional[int]:
    """The first line of *src* that uses *dst*, when the map recorded it."""
    return next(iter(_call_lines(service, src, dst)), None)


def _call_lines(service: "RepoInsightService", src: str, dst: str) -> list[int]:
    lines = [site.line for site in service.store.flow_sites(src=src, dst=dst) if site.line]
    # A property read, or a call linked by its name, has its line on the link alone.
    lines = lines or [row["line"] for row in service.store.conn.execute(
        "SELECT line FROM edges WHERE src = ? AND dst = ? AND line > 0", (src, dst))]
    return sorted(set(lines))


def _used_at(service: "RepoInsightService", hit, member: str, most: int = 5) -> str:
    """`shop/cart.py:12,40`: every line of a direct user that uses it."""
    lines = _call_lines(service, hit.id, member)
    if not lines:
        return _where(hit.node)
    if hit.node.kind == "module":                    # stores.counter is a file here, not a function
        return f"{hit.node.file_path}, outside any function: line " + ", ".join(map(str, lines[:most]))
    return f"{hit.node.file_path}:" + ",".join(map(str, lines[:most])) + (f",… +{len(lines) - most}" if len(lines) > most else "")


def _external_roots(service: "RepoInsightService") -> set[str]:
    """Top-level names of packages the code imports from outside: `numpy`, `os`."""
    return {row[0].split(".", 1)[0] for row in service.store.conn.execute(
        "SELECT DISTINCT dst FROM edges WHERE kind = 'IMPORTS' AND external = 1")}


def _possible_users(service: "RepoInsightService", node, inside: set[str],
                    known: Container[str] = ()) -> tuple[dict[str, list[int]], int]:
    """({file: [lines]} of calls that may be to *node* or its methods, how many definitions
    share those names): `x.to(…)` where the map cannot tell what x is. Not in the functions
    *known* to use it.

    Leaving them out made the answer wrong, not just short: astropy's Quantity.to has 5
    callers the map is sure of and 129 more calls to a `.to()` it cannot place. For a
    class, only methods no other class defines: `.get()` would match everything."""
    conn = service.store.conn

    def definitions(name: str) -> int:
        return conn.execute("SELECT COUNT(*) FROM nodes WHERE name = ? AND kind IN ('function', 'class') "
                            "AND is_test = 0", (name,)).fetchone()[0]

    names: dict[str, int] = {}
    if node.kind == "function":
        names[node.name] = definitions(node.name)
    elif node.kind == "class":
        for member in inside - {node.id}:
            name = member.rsplit(".", 1)[-1]
            if member == f"{node.id}.{name}" and not name.startswith("__") and definitions(name) == 1:
                names[name] = 1
    names = {n: c for n, c in names.items() if not (n.startswith("__") and n.endswith("__"))}
    if not names:
        return {}, 0
    outside, found = _external_roots(service), {}
    for name in names:
        for row in conn.execute(
                "SELECT s.src, s.dst, n.file_path, s.line FROM flow_sites s JOIN nodes n ON n.id = s.src "
                "WHERE s.kind = 'CALLS' AND s.resolved = 0 AND n.is_test = 0 AND COALESCE(s.detail, '') != '(outside)' "
                "AND (s.dst = ? OR s.dst LIKE ? ESCAPE '!') ORDER BY n.file_path, s.line", (name, f"%.{like_text(name)}")):
            if row["src"] in inside or row["src"] in known or not row["dst"].endswith(name) or row["dst"].split(".", 1)[0] in outside:
                continue
            lines = found.setdefault(row["file_path"], [])
            if row["line"] not in lines:
                lines.append(row["line"])
    return found, max(names.values())


def _callers_of_base(service: "RepoInsightService", base: str, override: str, limit: int = 6) -> Optional[str]:
    """When *base* is the method that *override* overrides: the callers of *base*, with lines."""
    if service.store.conn.execute("SELECT 1 FROM edges WHERE src = ? AND dst = ? AND kind = 'DISPATCHES'",
                                  (base, override)).fetchone() is None:
        return None
    callers = sorted((hit for hit in service.graph.blast_radius(base, max_depth=1)
                      if hit.node is not None and not hit.node.is_test), key=lambda hit: hit.id)
    said = [f"{hit.id} ({hit.node.file_path}:{_call_line(service, hit.id, base) or hit.node.start_line})"
            for hit in callers[:limit]]
    return ", ".join(said) + (f", … +{len(callers) - limit} more" if len(callers) > limit else "")


def blast_radius(service: "RepoInsightService", symbol: str, depth: int = 3,
                 max_results: int = 10) -> str:
    """Who uses *symbol*, directly and through others, its subclasses, and the tests to run."""
    from ..affected import is_test_case
    from ..hooks import test_command

    depth, limit = max(1, min(int(depth), 6)), _max_results(max_results)
    if field := _field(service, symbol):
        return field
    node_id, error = _resolve_target(service, symbol)
    if error or node_id is None:
        return _not_in_map(service, symbol, error)
    node, graph, conn = _node(service, node_id), service.graph, service.store.conn
    if node.kind in ("directory", "repo"):
        return (f"error: '{symbol}' is a folder; ask about a function, class or module in it "
                f"({_tool(service, 'read_symbol')} lists what it holds)")

    # A class changes with its methods, a module with everything it defines.
    inside = {node_id}
    if node.kind == "class":
        inside |= {r["id"] for r in conn.execute("SELECT id FROM nodes WHERE file_path = ? AND id LIKE ? ESCAPE '!'",
                                                 (node.file_path, like_text(node_id) + ".%"))}
    elif node.kind == "module":
        inside |= {r["id"] for r in conn.execute("SELECT id FROM nodes WHERE file_path = ?", (node.file_path,))}
    elif node.is_method:
        # A property is one thing to its users: who sets it matters as much as who reads it.
        inside |= {r["id"] for r in conn.execute(
            "SELECT id, decorators FROM nodes WHERE file_path = ? AND qualname = ? AND kind = 'function'",
            (node.file_path, node.qualname)) if ".setter" in (r["decorators"] or "") or ".deleter" in (r["decorators"] or "")}

    nearest: dict[str, tuple] = {}                    # id -> (hit, the member it leads to)
    testers: dict[str, tuple] = {}                    # the same, for tests that use it themselves
    for member in sorted(inside):
        for hit in graph.blast_radius(member, max_depth=depth):
            if hit.id in inside or hit.node is None:
                continue
            if hit.node.is_test:
                if hit.distance == 1:
                    testers.setdefault(hit.id, (hit, member))
                continue
            if hit.id not in nearest or hit.distance < nearest[hit.id][0].distance:
                nearest[hit.id] = (hit, member)
    children = [r["src"] for r in conn.execute(
        "SELECT e.src FROM edges e JOIN nodes n ON n.id = e.src WHERE e.kind = 'INHERITS' "
        "AND e.dst = ? AND n.is_test = 0 ORDER BY e.src", (node_id,))] if node.kind == "class" else []
    importers = [r["src"] for r in conn.execute(
        "SELECT e.src FROM edges e JOIN nodes n ON n.id = e.src WHERE e.kind = 'IMPORTS' "
        "AND e.dst = ? AND n.is_test = 0 ORDER BY e.src", (node_id,))] if node.kind == "module" else []
    direct = sorted((v for v in nearest.values() if v[0].distance == 1),
                    key=lambda v: (v[0].link == "inferred", -v[0].node.fan_in, v[0].id))
    further = [v[0] for v in nearest.values() if v[0].distance > 1]
    # The base's method is no user of its override: a call to it may run this one.
    overridden = [(hit, through) for hit, member in direct
                  if (through := _callers_of_base(service, hit.id, member)) is not None]
    direct = [v for v in direct if v[0].id not in {hit.id for hit, _ in overridden}]

    possible, sharing = _possible_users(service, node, inside, {hit.id for hit, _ in direct})
    unsure = sum(len(v) for v in possible.values())
    files = {hit.node.file_path for hit, _ in nearest.values()}
    lines = [f"blast radius of {node_id} | {node.kind} | {_span(node)}",
             f"{len(direct) + len(testers)} direct user(s)" + (f": {len(direct)} in the code and {len(testers)} in tests" if testers else "")
             + f", {len(further)} more within {depth} steps, "
             f"in {len(files)} file(s)" + (f"; {len(children)} subclass(es)" if children else "")
             + (f"; {unsure} possible user(s) to check" if unsure else "")]
    if same := _namesakes(service, symbol, node):
        lines.append(same)
    if direct:
        lines.append("# direct users: they call or name it themselves (each must still work after the change):")
        for hit, member in direct[:limit]:
            where = _used_at(service, hit, member)
            uses = f" uses {member[len(node_id) + 1:]}" if member != node_id and member.startswith(node_id) else ""
            lines.append(f"- {hit.id} ({where}){uses}" + (f" [{hit.link}]" if hit.link != "code" else ""))
        if len(direct) > limit:
            lines.append(f"… +{len(direct) - limit} more direct users (max_results shows more)")
    for hit, through in overridden[:limit]:
        lines.append(f"# it overrides {hit.id} ({_where(hit.node)}); calls to that may run this one: " + (through or "none in the code"))
    if testers:
        lines.append(f"# direct users in tests ({len(testers)}): they call or name it themselves too:")
        lines += [f"- {hit.id} ({_used_at(service, hit, member)})" for hit, member in list(testers.values())[:limit]]
        if len(testers) > limit:
            lines.append(f"… +{len(testers) - limit} more direct users in tests (max_results shows more)")
    if children:
        lines.append("# subclasses: " + ", ".join(f"{c} ({_where(_node(service, c))})" for c in children[:limit])
                     + (f", … +{len(children) - limit} more" if len(children) > limit else ""))
    if importers:
        lines.append("# imported by: " + ", ".join(importers[:limit])
                     + (f", … +{len(importers) - limit} more" if len(importers) > limit else ""))
    if further:
        by_file: dict[str, list[str]] = {}
        for hit in sorted(further, key=lambda h: (h.distance, h.id)):
            by_file.setdefault(hit.node.file_path, []).append(hit.node.qualname or hit.node.name)
        lines.append("# indirect: these do not use it themselves, only through the direct users; by file:")
        for path, names in list(by_file.items())[:limit]:
            lines.append(f"- {path}: " + ", ".join(names[:4]) + (f", … +{len(names) - 4}" if len(names) > 4 else ""))
        if len(by_file) > limit:
            lines.append(f"… +{len(by_file) - limit} more files")

    if possible:
        what = f".{node.name}()" if node.kind == "function" else "its methods"
        lines.append(f"# possible users: {unsure} more call(s) to {what} on values whose type the map cannot tell"
                     + (f" ({sharing} definitions share the name)" if sharing > 1 else "") + ", so check them:")
        home = node.file_path.rsplit("/", 1)[0]
        order = sorted(possible, key=lambda p: (p != node.file_path, not p.startswith(home), -len(possible[p]), p))
        for path in order[:limit]:
            at = possible[path]
            lines.append(f"- {path}:" + ",".join(map(str, at[:6])) + (f",… +{len(at) - 6}" if len(at) > 6 else ""))
        if len(possible) > limit:
            lines.append(f"… +{len(possible) - limit} more files")

    from .fields import through_fields
    if node.kind == "function":
        lines += through_fields(service, node_id)
    elif node.kind == "class" and (some := conn.execute("SELECT name FROM field_defs WHERE owner = ? LIMIT 1", (node_id,)).fetchone()):
        lines.append(f"# who writes and reads one of its fields: {_tool(service, 'blast_radius')} on {node.name}.{some['name']}, and so on")

    tests: dict[str, object] = {hit.id: hit.node for hit, _ in testers.values() if is_test_case(hit.node)}
    busiest = sorted(inside, key=lambda m: (m != node_id, -(getattr(_node(service, m), "fan_in", 0) or 0), m))
    for member in busiest[:12]:
        for hit in graph.tests_reaching(member, limit=limit * 2):
            if hit.node is not None and is_test_case(hit.node):
                tests.setdefault(hit.id, hit.node)
    if tests:
        shown = list(tests.values())[:limit]
        others = {i: t for i, t in tests.items() if i not in testers}
        if others:
            count = f"{len(others)}{'+' if len(others) >= limit else ''}"
            lines.append(f"# tests that reach it only through others ({count}):" if testers else
                         f"# no test uses it directly; tests that reach it through others ({count}):")
            lines += [f"- {_test_id(t)}" for t in list(others.values())[:limit]]
        command = test_command(service.repo_root, shown)
        if command:
            lines.append(f"run: {command}")
    else:
        lines.append("tests: none reach it in the map")
    if not nearest and not testers and not children and not importers and not possible:
        lines.append("nothing in the map uses it: an entry point, dead code, or called only through "
                     "dynamic dispatch (check with grep)")
    elif not service.store.get_meta("observed_at"):
        lines.append("note: read from the code; uses through getattr, registries or string names can be missing")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# check_changes: working-tree or branch diff, logic changes, callers & tests
# ---------------------------------------------------------------------------


def _format_behaviour_diff(diff: dict) -> str:
    parts = []
    if diff.get("steps_added"):
        added = ", ".join(f"{s['kind']} {s['step']}" for s in diff["steps_added"][:3])
        parts.append(f"added {added}")
    if diff.get("steps_removed"):
        removed = ", ".join(f"{s['kind']} {s['step']}" for s in diff["steps_removed"][:3])
        parts.append(f"removed {removed}")
    if diff.get("condition_changes"):
        conds = ", ".join(c["step"] for c in diff["condition_changes"][:3])
        parts.append(f"guard changed on {conds}")
    if diff.get("reordered"):
        parts.append("steps reordered")
    return "; ".join(parts)


def _working_logic_diff(repo_root: Path, base_ref: str, node, cache: dict) -> str:
    from ..git_impact import _source_at, _steps, compare_steps
    from ..parse import language_of, parse_source

    if node is None or not node.file_path:
        return "changed"
    if not (repo_root / node.file_path).is_file():
        return "file deleted"
    if node.kind != "function" or language_of(node.file_path) is None:
        return f"{node.kind} edited"

    def parsed(rev: Optional[str]):
        key = (rev, node.file_path)
        if key not in cache:
            raw = _source_at(repo_root, rev, node.file_path)
            cache[key] = parse_source(raw, node.file_path) if raw is not None else None
        return cache[key]

    before, after = parsed(base_ref), parsed(None)
    if before is None or not any(f.qualname == node.qualname for f in before.functions):
        return "new function"
    if after is None:
        return "body edited"
    diff = compare_steps(_steps(before, node.qualname), _steps(after, node.qualname))
    return _format_behaviour_diff(diff) or "body edited (same call flow)"


def _deleted_lines(service: "RepoInsightService", deleted: list, limit: int) -> list[str]:
    """What the change removed, those something still refers to first."""
    if not deleted:
        return []
    lines = [f"# deleted ({len(deleted)}): symbol | file | what still uses it"]
    for item in sorted(deleted, key=lambda d: not d["still_used_by"])[:limit]:
        users = item["still_used_by"]
        shown = ", ".join(f"{user} ({_where(service.graph.node(user))})" for user in users[:5])
        more = f", … +{len(users) - 5} more" if len(users) > 5 else ""
        lines.append(f"- {item['fqn']} | {item['file']} | "
                     + (f"STILL USED BY {shown}{more}" if users else "nothing in the map"))
    if len(deleted) > limit:
        lines.append(f"… +{len(deleted) - limit} more deleted definitions")
    return lines


def _by_file(service: "RepoInsightService", ids: list[str], most: int = 60) -> list[str]:
    """Names and lines only, one line a file: nothing a change touched goes unsaid."""
    by_file: dict[str, list[str]] = {}
    for node_id in ids[:most]:
        node = _node(service, node_id)
        if node is not None:
            by_file.setdefault(node.file_path or "?", []).append(f"{node.qualname or node.name}:{node.start_line}")
    return [f"- {path} | " + ", ".join(names) for path, names in by_file.items()] + (
        [f"… +{len(ids) - most} more"] if len(ids) > most else [])


def check_changes(service: "RepoInsightService", base_ref: str = "HEAD",
                  max_results: int = 5) -> str:
    """Review working-tree or commit-range changes: logic diffs, callers and tests."""
    from ..affected import run_command, select_tests
    from ..git_impact import GitError, check_revision, diff_impact

    max_results = _max_results(max_results)
    ref = (base_ref or "HEAD").strip() or "HEAD"
    try:
        check_revision(ref)
    except GitError as exc:
        return f"error: {exc}"

    if ".." in ref:
        try:
            impact = diff_impact(service.store, service.repo_root, ref, depth=2, graph=service.graph)
        except GitError as exc:
            return f"error: {exc}"
        changed_items = impact.get("changed") or []
        deleted = impact.get("deleted") or []
        if not changed_items and not deleted:
            return f"no indexed code changes in {ref}"
        by_fqn = {b["fqn"]: _format_behaviour_diff(b) for b in (impact.get("behaviour_changes") or [])}
        lines = [f"changes in {ref}: {len(changed_items)} definition(s) changed, "
                 + (f"{len(deleted)} deleted, " if deleted else "")
                 + f"{impact.get('at_risk_count', 0)} downstream symbol(s) at risk"]
        lines += _deleted_lines(service, deleted, max_results)
        if changed_items:
            lines.append("# changed: symbol | file:line | logic diff")
        for i, entry in enumerate(changed_items[:max_results], 1):
            logic = by_fqn.get(entry["fqn"]) or "edited"
            lines.append(f"{i}. {entry['fqn']} | {entry['file']} | {logic}")
            callers = _callers(service, entry["fqn"], NEIGHBOURS)
            if callers:
                lines.append("   callers: " + ", ".join(callers))
        if len(changed_items) > max_results:
            lines.append(f"# also changed ({len(changed_items) - max_results}):")
            lines += _by_file(service, [entry["fqn"] for entry in changed_items[max_results:]])
        test_ids = impact.get("tests_affected") or []
        if test_ids:
            lines.append(f"# affected tests ({len(test_ids)}):")
            for tid in test_ids[:max_results * 2]:
                tnode = _node(service, tid)
                lines.append(f"- {_test_id(tnode) if tnode else tid}")
        return "\n".join(lines)

    try:
        selection = select_tests(service, base=ref, depth=2)
    except GitError as exc:
        return f"error: {exc}"

    if not selection.changed_files:
        return f"no changes against {ref}"
    deleted = [item.to_dict() for item in selection.deleted]
    if not selection.changed and not selection.tests and not deleted:
        return (f"changes against {ref}: {len(selection.changed_files)} file(s) changed, "
                "no indexed code definitions affected")

    lines = [f"changes against {ref}: {len(selection.changed_files)} file(s), "
             f"{len(selection.changed)} definition(s) changed, "
             + (f"{len(deleted)} deleted, " if deleted else "")
             + f"{selection.affected} downstream caller(s)"]
    lines += _deleted_lines(service, deleted, max_results)
    if selection.changed:
        lines.append("# changed: symbol | file:line | logic diff")
        cache: dict = {}
        for i, node_id in enumerate(selection.changed[:max_results], 1):
            node = _node(service, node_id)
            logic = _working_logic_diff(service.repo_root, ref, node, cache)
            lines.append(f"{i}. {node_id} | {_where(node)} | {logic}")
            callers = _callers(service, node_id, NEIGHBOURS)
            if callers:
                lines.append("   callers: " + ", ".join(callers))
        if len(selection.changed) > max_results:
            lines.append(f"# also changed ({len(selection.changed) - max_results}):")
            lines += _by_file(service, selection.changed[max_results:])

    from ..call_sites import broken, said, unfinished
    try:
        lines += [f"# {line}" for line in broken(service, ref)]
        lines += [f"# {line}" if line.startswith("The parameters") else line for line in said(service, unfinished(service, ref))]
    except GitError:
        pass

    from ..affected import changed_lines
    from .fields import written_in
    lines += written_in(service, changed_lines(service.repo_root, ref))

    if selection.tests:
        lines.append(f"# affected tests ({len(selection.tests)}):")
        for test in selection.tests[:max_results * 2]:
            lines.append(f"- {test.runnable} ({test.reason})")
        if len(selection.tests) > max_results * 2:
            lines.append(f"… +{len(selection.tests) - max_results * 2} more tests")
        cmd = run_command(service.repo_root, selection.tests[:max_results * 2])
        if cmd:
            lines.append("run: " + shlex.join(cmd))
    else:
        lines.append("affected tests: none in the map")
    for note in selection.notes:
        lines.append(f"note: {note}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 0.7's first names: no longer offered, still answered, so a saved prompt, an approval
# rule or an agent mid-session that knows them keeps working.
# ---------------------------------------------------------------------------


def _debug_context(service: "RepoInsightService", issue_text: str, max_results: int = 5) -> str:
    return codebase_search(service, issue_text, max_results)


def _trace_failing_test(service: "RepoInsightService", issue_text: str, failing_test_cmd: str,
                        max_results: int = 5) -> str:
    return trace_bug(service, failing_test_cmd, issue_text, max_results)


def _inspect_symbol(service: "RepoInsightService", symbol_id: str, include_source: bool = True,
                    include_callers: bool = False, include_tests: bool = False) -> str:
    return read_symbol(service, symbol_id, include_source, include_callers, include_tests)


OLD_NAMES = {"debug_context": _debug_context, "trace_failing_test": _trace_failing_test,
             "inspect_symbol": _inspect_symbol}
