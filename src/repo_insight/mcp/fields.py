# mcp/fields.py
"""Who reads and writes a struct field or a global variable (C and C++).

`dev->ready` set in one function and tested in another links the two as surely as a call
does, and no call graph shows it. languages/typed.py finds the uses; this file says them.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from .service import RepoInsightService

_WRITES, _FIELD = ("w", "m"), re.compile(r"^&?\*?\(?\*?([\w.:\[\]]+?)\)?(?:->|\.|::)(\w+)$")


def _short(owner: str) -> str:
    return owner.rpartition(".")[2]


def find_field(service: "RepoInsightService", symbol: str) -> tuple[Optional[tuple[str, str]], list[str]]:
    """((owner, name), others): what `dev->ready`, `device.ready`, `a.b.device.ready` or `ready` means."""
    conn, said = service.store.conn, re.sub(r"\[[^\]]*\]", "", (symbol or "").strip().strip("`'\" ")).replace("struct ", "")
    whole = _FIELD.match(said)
    head, name = (re.split(r"->|::|\.", whole[1])[-1], whole[2]) if whole else ("", said)
    if not re.fullmatch(r"[A-Za-z_]\w*", name):
        return None, []
    owners = [r["owner"] for r in conn.execute("SELECT owner FROM field_defs WHERE name = ? GROUP BY owner", (name,))]
    if whole and "->" not in said:
        exact = [o for o in owners if f"{o}.{name}" == said] or [o for o in owners if _short(o).lower() == head.lower()]
        if exact:
            owners = exact
        elif conn.execute("SELECT 1 FROM nodes WHERE name = ? AND kind IN ('function', 'class')", (name,)).fetchone():
            return None, []                             # path.function, not a field
    if not owners:
        return None, []
    counts = {o: conn.execute("SELECT COUNT(*) FROM field_uses WHERE name = ? AND owner = ?", (name, o)).fetchone()[0] for o in owners}
    owners.sort(key=lambda o: (-counts[o], o))
    return (owners[0], name), [f"{o}.{name}" for o in owners[1:]]


def _uses(service: "RepoInsightService", owner: str, name: str) -> dict[str, dict[str, list[int]]]:
    """{function: {how: [lines]}}, the whole struct being written included."""
    out: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for row in service.store.conn.execute(
            "SELECT src, line, how, name, sure FROM field_uses WHERE owner = ? AND name IN (?, '*') ORDER BY path, line", (owner, name)):
        out[row["src"]]["*" if row["name"] == "*" else row["how"] + ("" if row["sure"] else "?")].append(row["line"])
    return out


def _lines(lines, most: int = 6) -> str:
    lines = sorted(set(lines))
    return ",".join(map(str, lines[:most])) + (f",… +{len(lines) - most}" if len(lines) > most else "")


def _of(found: dict[str, list[int]], kinds) -> list[int]:
    return [line for how, lines in found.items() if how.rstrip("?") in kinds for line in lines]


def too_early(service: "RepoInsightService", owner: str, name: str, uses=None) -> list[tuple[str, int, int, str]]:
    """Functions that call something that reads the field, before the line where they write it:
    that call saw the old value: (function, line of the call, line of the write, in words). (Reading it oneself first, `if (!x) x = 1`, is what code does.)"""
    conn, uses, out = service.store.conn, uses or _uses(service, owner, name), []
    readers = {src for src, found in uses.items() if _of(found, ("r", "c"))}
    through: dict[str, str] = {src: src for src in readers}
    for src in sorted(readers):                         # and what calls a reader
        for row in conn.execute("SELECT src FROM edges WHERE dst = ? AND kind = 'CALLS'", (src,)):
            through.setdefault(row["src"], src)
    for src, found in uses.items():
        if not (written := _of(found, _WRITES)):
            continue
        last = max(written)
        node = service.graph.node(src)
        for row in conn.execute("SELECT DISTINCT dst, line FROM flow_sites WHERE src = ? AND kind = 'CALLS' AND line < ? ORDER BY line", (src, last)):
            if row["dst"] in through and row["dst"] != src and not _of(uses.get(row["dst"], {}), _WRITES):
                by = through[row["dst"]]
                later = min(line for line in written if line > row["line"])
                out.append((src, row["line"], later, f"{_short(src)} ({node.file_path if node else '?'}): line {row['line']} calls {_short(row['dst'])}, which reads it"
                           + (f" through {_short(by)}" if by != row["dst"] else "") + f"; line {later} writes it afterwards"))
                break
    return out


def about_field(service: "RepoInsightService", owner: str, name: str, others: list[str], limit: int = 20) -> str:
    conn = service.store.conn
    limit = max(limit, 20)
    place = conn.execute("SELECT path, line, type FROM field_defs WHERE owner = ? AND name = ? ORDER BY path, line", (owner, name)).fetchone()
    node = service.graph.node(owner)
    variable = node is None or node.kind == "module"
    uses = _uses(service, owner, name)
    order = lambda src: (bool((n := service.graph.node(src)) is not None and n.is_test), src)
    writers = sorted((s for s, f in uses.items() if _of(f, _WRITES)), key=order)
    readers = sorted((s for s, f in uses.items() if _of(f, ("r", "c"))), key=order)
    handed = sorted((s for s, f in uses.items() if _of(f, ("a",))), key=order)
    whole = sorted((s for s, f in uses.items() if "*" in f), key=order)
    lines = [f"{owner}.{name} | {'variable' if variable else 'field'}" + (f" of type {place['type']}" if place["type"] else "")
             + f" | {place['path']}:{place['line']}",
             f"written in {len(writers)} function(s), read in {len(readers)}"]
    if others:
        lines.append("other structs have a field of this name (ask with the struct's): " + ", ".join(others[:5]) + (", …" if len(others) > 5 else ""))

    def listed(title: str, found: list[str], kinds) -> None:
        if found:
            lines.append(title)
            by_file: dict[str, list[str]] = defaultdict(list)
            for src in found[:limit]:
                node = service.graph.node(src)
                at = _lines(uses[src]["*"] if kinds == "*" else _of(uses[src], kinds))
                named = "outside any function" if node is None or node.kind == "module" else node.qualname or node.name
                by_file[(node.file_path if node is not None else "?") + (" [test]" if node is not None and node.is_test else "")].append(f"{named}:{at}")
            lines.extend(f"- {path} | " + "; ".join(said) for path, said in by_file.items())
            if len(found) > limit:
                lines.append(f"… +{len(found) - limit} more")

    listed("# written by:", writers, _WRITES)
    listed("# its address is taken, so it may be written there or in what is called:", handed, ("a",))
    listed("# the whole struct is written at once (memset, assignment) by:", whole, "*")
    listed("# read by (each sees what the writers above left):", readers, ("r", "c"))
    if early := too_early(service, owner, name, uses):
        lines.append("# used through a call before it is written, in the same function (is the old value meant?):")
        lines += [f"- {one[3]}" for one in early[:8]] + ([f"… +{len(early) - 8} more"] if len(early) > 8 else [])
    unknown: dict[str, list[int]] = defaultdict(list)
    for row in conn.execute("SELECT path, line FROM field_uses WHERE owner = '' AND name = ? ORDER BY path, line", (name,)):
        unknown[row["path"]].append(row["line"])
    if unknown:
        lines.append(f"# possible: {sum(map(len, unknown.values()))} more use(s) of .{name} on a struct the map cannot name:")
        lines += [f"- {path}:{_lines(at)}" for path, at in list(unknown.items())[:5]] + ([f"… +{len(unknown) - 5} more files"] if len(unknown) > 5 else [])
    held = [r["dst"] for r in conn.execute(
        "SELECT DISTINCT e.dst FROM edges e JOIN field_uses u ON u.src = e.src AND u.line = e.line WHERE u.owner = ? AND u.name = ? "
        "AND u.how = 'c' AND e.kind = 'CALLS' AND e.resolved = 1 ORDER BY e.dst", (owner, name))]
    if held:
        lines.append("# functions a call through it runs: " + ", ".join(held[:12]) + (f", … +{len(held) - 12}" if len(held) > 12 else ""))
    if not uses and not unknown:
        lines.append("nothing in the map reads or writes it (code that macros make is not followed)")
    return "\n".join(lines)


def _others(service: "RepoInsightService", owner: str, name: str, but: set[str], kinds: tuple[str, ...]) -> list[str]:
    marks = ",".join("?" * len(kinds))
    return [r["src"] for r in service.store.conn.execute(
        f"SELECT u.src FROM field_uses u JOIN nodes n ON n.id = u.src WHERE u.owner = ? AND u.name = ? AND u.how IN ({marks}) "
        "AND n.is_test = 0 GROUP BY u.src ORDER BY COUNT(*) DESC, u.src", (owner, name, *kinds)) if r["src"] not in but]


def _named(service: "RepoInsightService", found: list[str], most: int = 4) -> str:
    return ", ".join(_short(f) for f in found[:most]) + (f" +{len(found) - most}" if len(found) > most else "")


def through_fields(service: "RepoInsightService", node_id: str, limit: int = 6) -> list[str]:
    """What a function does to others through fields: those it writes that others read, and
    those its own answer rests on."""
    lines = []
    for title, mine, theirs, verb in (
            ("# fields it writes that others read (they change with it, with no call between):", _WRITES, ("r", "c"), "read by"),
            ("# fields it reads that others write:", ("r", "c"), _WRITES, "written by")):
        marks, rows = ",".join("?" * len(mine)), []
        for row in service.store.conn.execute(
                f"SELECT owner, name, MIN(line) AS line FROM field_uses WHERE src = ? AND owner != '' AND name != '*' AND how IN ({marks}) "
                "GROUP BY owner, name", (node_id, *mine)):
            if found := _others(service, row["owner"], row["name"], {node_id}, theirs):
                rows.append((len(found), row["line"], f"- {_short(row['owner'])}.{row['name']}: {verb} {_named(service, found)}"))
        rows.sort()                                     # few users: the telling ones; a field everybody reads says little
        if rows:
            lines += [title, *(said for _, _, said in rows[:limit])] + ([f"… +{len(rows) - limit} more fields"] if len(rows) > limit else [])
    return lines


def written_in(service: "RepoInsightService", ranges: dict[str, list[tuple[int, int]]], limit: int = 6) -> list[str]:
    """For a change: the fields its lines write, who reads them, and reads that come too early."""
    fields: dict[tuple[str, str], set[str]] = defaultdict(set)
    near: dict[tuple[str, str], set[str]] = defaultdict(set)
    touched = lambda src, *at: (node := service.graph.node(src)) is not None and any(
        first <= line <= last for first, last in ranges.get(node.file_path, ()) for line in at)
    for path, spans in ranges.items():
        for row in service.store.conn.execute(
                "SELECT owner, name, src, line FROM field_uses WHERE path = ? AND owner != '' AND name != '*' AND how IN ('w', 'm')", (path,)):
            if any(first <= row["line"] <= last for first, last in spans):
                fields[(row["owner"], row["name"])].add(row["src"])
        # A call added before the line that sets what it reads: the write itself is an old line.
        if service.store.conn.execute("SELECT 1 FROM field_uses WHERE path = ? LIMIT 1", (path,)).fetchone():
            for node in service.store.conn.execute("SELECT id, start_line, end_line FROM nodes WHERE file_path = ? AND kind = 'function'", (path,)):
                if any(first <= node["end_line"] and last >= node["start_line"] for first, last in spans):
                    for row in service.store.conn.execute("SELECT DISTINCT owner, name FROM field_uses WHERE src = ? AND owner != '' "
                                                          "AND name != '*' AND how IN ('w', 'm')", (node["id"],)):
                        near[(row["owner"], row["name"])].add(node["id"])
    rows, early = [], []
    for (owner, name), by in fields.items():
        if found := _others(service, owner, name, by, ("r", "c")):
            rows.append((len(found), owner, name, f"- {_short(owner)}.{name}: read by {_named(service, found, 6)}"))
    for (owner, name), by in near.items():
        early += [f"- {_short(owner)}.{name}: {said}" for src, call, write, said in too_early(service, owner, name)
                  if src in by and touched(src, call, write)]
    rows.sort()
    lines = []
    if rows:
        lines += ["# fields the changed lines write, and who else reads them (check that each still holds):", *(r[-1] for r in rows[:limit])]
        lines += [f"… +{len(rows) - limit} more fields"] if len(rows) > limit else []
    if early:
        lines += ["# used through a call before it is written, in a changed function (is the old value meant?):", *early[:limit]]
        lines += [f"… +{len(early) - limit} more"] if len(early) > limit else []
    return lines


def named_in(service: "RepoInsightService", query: str, limit: int = 3) -> list[str]:
    """Fields a task names outright."""
    out = []
    for word in dict.fromkeys(re.findall(r"\b[A-Za-z]\w*_\w+\b", query or "")):
        rows = service.store.conn.execute("SELECT owner, path, line FROM field_defs WHERE name = ? LIMIT 2", (word,)).fetchall()
        if len(rows) == 1:
            out.append(f"{_short(rows[0]['owner'])}.{word} ({rows[0]['path']}:{rows[0]['line']})")
    return out[:limit]
