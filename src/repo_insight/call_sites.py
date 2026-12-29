# call_sites.py
"""Every place that calls a function, and which of them a change of its parameters has
not reached yet.

A small model finds the callers and then stops halfway: on five trial tasks ("add a
parameter and update every call") it missed 20 calls, and had seen about 18 of them. So
the list comes with the source of each line, and after an edit the places still
untouched are named again.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from .mcp.service import RepoInsightService
    from .model import Node

SHOWN = 40                  # places listed in full
NEXT = 6                    # places named again after a later edit
_LONGEST_CALL = 80          # lines a call's arguments may run over
_CALL_LINES = 8             # of them shown
_WIDTH = 200
_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def sites_of(service: "RepoInsightService", node: "Node") -> dict[str, list[int]]:
    """{file: [lines]} of the calls to *node*, its own calls to itself among them. For a
    constructor, the places that create its class."""
    conn, ids = service.store.conn, [node.id]
    if node.name in ("__init__", "constructor") and "." in node.id:
        ids.append(node.id.rsplit(".", 1)[0])
    found: dict[str, set[int]] = {}
    for node_id in ids:
        rows = conn.execute(
            "SELECT s.src, s.line, n.file_path FROM flow_sites s JOIN nodes n ON n.id = s.src "
            "WHERE s.dst = ? AND s.kind IN ('CALLS', 'RECURSES') AND s.line > 0", (node_id,)).fetchall()
        exact = {row["src"] for row in rows}
        # A call linked by its name alone has its line on the link.
        rows += [row for row in conn.execute(
            "SELECT e.src, e.line, n.file_path FROM edges e JOIN nodes n ON n.id = e.src "
            "WHERE e.dst = ? AND e.kind IN ('CALLS', 'INITS') AND e.line > 0", (node_id,)) if row["src"] not in exact]
        for row in rows:
            found.setdefault(row["file_path"], set()).add(row["line"])
    return {path: sorted(lines) for path, lines in sorted(found.items())}


def _names(node: "Node") -> tuple[str, ...]:
    """What a call to *node* is written as: a constructor's calls carry its class's name."""
    if node.name in ("__init__", "constructor") and "." in node.id:
        return node.id.rsplit(".", 2)[-2], node.name
    return (node.name,)


def _call_end(lines: list[str], line: int, names: tuple[str, ...] = ()) -> int:
    """The last line of the call that starts on *line* (from 1): where the bracket after the
    name closes. What else is open on the line (`if err := f(); err != nil {`) is not the call's."""
    last, start = min(len(lines), line + _LONGEST_CALL), (line, 0)
    if names:
        word = re.compile(rf"(?<![\w$])(?:{'|'.join(map(re.escape, names))})(?![\w$])")
        for at in range(line, min(last, line + 9) + 1):
            if match := word.search(lines[at - 1]):
                start = (at, match.end())
                break
    depth = 0
    for at in range(start[0], last + 1):
        quote, skip = "", False
        for char in lines[at - 1][start[1] if at == start[0] else 0:]:
            if skip:
                skip = False
            elif quote:
                skip, quote = char == "\\", "" if char == quote else quote
            elif char in "\"'`":
                quote = char
            elif char == "(" or (depth and char in "[{"):
                depth += 1
            elif depth and char in ")]}":
                depth -= 1
                if not depth:
                    return at
    return line


def _stale(service: "RepoInsightService", path: str, data: bytes) -> bool:
    from .indexer import content_hash
    row = service.store.conn.execute("SELECT content_hash FROM files WHERE path = ?", (path,)).fetchone()
    return row is None or row["content_hash"] != content_hash(data)


def listed(service: "RepoInsightService", sites: dict[str, list[int]], most: int = SHOWN,
           mapped: bool = False, names: tuple[str, ...] = ()) -> list[str]:
    """`path` and under it `  line: source`, indented as in the file, for up to *most* places. A
    call over several lines is shown whole: given its first line only, a model made up the rest
    and broke the file. *mapped*: the lines are the map's, so say which files are no longer as it
    read them."""
    out, left = [], most
    for path, lines in sites.items():
        if left <= 0:
            break
        try:
            data = (service.repo_root / path).read_bytes()
        except OSError:
            data = b""
        source = [text.rstrip("\r") for text in data.decode("utf-8", "replace").split("\n")]
        stale = mapped and _stale(service, path, data)
        out.append(path + (" (changed since it was mapped: lines may have moved)" if stale else ""))
        for line in lines[:left]:
            if not 0 < line <= len(source):
                out.append(f"  {line}:")
                continue
            end = _call_end(source, line, names)
            for at in range(line, min(end, line + _CALL_LINES - 1) + 1):
                text = source[at - 1]
                out.append(f"  {at}: {text[:_WIDTH]}" + (" …(cut)" if len(text) > _WIDTH else ""))
            if end >= line + _CALL_LINES:
                out.append(f"  … to line {end}")
        if not stale:
            out += _alike(source, lines)
        left -= len(lines)
    total = sum(map(len, sites.values()))
    if total > most:
        out.append(f"… +{total - most} more places")
    return out


def _alike(source: list[str], lines: list[int]) -> list[str]:
    """Calls whose line stands in the file more than once: an edit that names only that line fails."""
    out, wanted = [], set(lines)
    for text in dict.fromkeys(source[line - 1].strip() for line in lines if 0 < line <= len(source)):
        same = [at for at, whole in enumerate(source, 1) if text in whole]
        if len(same) < 2:
            continue
        others = [at for at in same if at not in wanted]
        numbers = ", ".join(str(at) for at in same if at in wanted)
        out.append(f"  (lines {numbers} read the same, and nothing else in the file does: one replace-all edit of that text does them all)"
                   if not others else
                   f"  (line {numbers}: the same text is at {', '.join(map(str, others[:4]))} too, which the map does not link to this function: include a neighbouring line in the edit)")
    return out[:4]


def why_linked(service: "RepoInsightService", node: "Node", sites: dict[str, list[int]]) -> Optional[str]:
    """What the listed calls are made on, and how the map knows: `agent` is the imported package,
    `this.removedSymbolIds` holds a StableKeyMap. Told only that a line is a call, a small model
    took it for another function's and left it as it was, in 2 of 12 runs."""
    owner = node.id.rsplit(".", 1)[0]
    row = service.store.conn.execute("SELECT name FROM nodes WHERE kind = 'class' AND id = ?", (owner,)).fetchone()
    word = re.compile(rf"([A-Za-z_$][\w$]*(?:\??\.[A-Za-z_$][\w$]*)*)\??\.{re.escape(node.name)}\s*[(<\[]")
    # Only links the code itself settles, not those made by the name alone.
    sure = {one["file_path"] for one in service.store.conn.execute(
        "SELECT n.file_path FROM edges e JOIN nodes n ON n.id = e.src WHERE e.dst = ? AND e.kind = 'CALLS' AND e.resolved = 1", (node.id,))}
    seen: dict[str, str] = {}
    for path, lines in sites.items():
        if path not in sure:
            continue
        try:
            source = (service.repo_root / path).read_text(encoding="utf-8", errors="replace").split("\n")
        except OSError:
            continue
        for line in lines:
            if 0 < line <= len(source) and (match := word.search(source[line - 1])) and match.group(1) not in ("self", "this", "cls", "super"):
                seen.setdefault(match.group(1), f"{path}:{line}")
    if not seen:
        return None
    shown = ", ".join(f"`{name}`" for name in list(seen)[:8]) + (" …" if len(seen) > 8 else "")
    if row is None:
        name, place = next(iter(seen.items()))
        return (f"`{name}.{node.name}` ({place}) is this same function: the name before the dot is the module or "
                "package it is imported from, not an object.")
    return (f"In these calls {shown} {'is' if len(seen) == 1 else 'are each'} a {row['name']} (or a subclass): the map followed where "
            f"the value comes from, not its name, so they do run {row['name']}.{node.name}.")


@dataclass
class Unfinished:
    node: "Node"
    total: int
    left: dict[str, list[int]] = field(default_factory=dict)      # as the files are now
    unknown: list[str] = field(default_factory=list)              # changed since they were mapped
    unlinked: dict[str, list[int]] = field(default_factory=dict)  # edited calls of that name the map gives to no or another function

    @property
    def count(self) -> int:
        return sum(map(len, self.left.values()))


def _is_the_mapped(row, source: Optional[bytes]) -> bool:
    """Whether the map read *source*. git keeps lines ended by \\n; on Windows the file it
    checked out, which the map read, has \\r\\n."""
    from .indexer import content_hash
    if row is None or source is None:
        return False
    return row["content_hash"] == content_hash(source) or (
        b"\r\n" not in source and row["content_hash"] == content_hash(source.replace(b"\n", b"\r\n")))


def _hunks(root: Path, ref: str) -> dict[str, list[tuple[int, int, int, int]]]:
    """{file: [(old start, old length, new start, new length)]} of the working tree against *ref*."""
    from .git_impact import _git
    out: dict[str, list[tuple[int, int, int, int]]] = {}
    current: Optional[list] = None
    for line in _git(root, "diff", "--unified=0", "--no-color", "--end-of-options", ref, "--").splitlines():
        if line.startswith("+++ "):
            current = out.setdefault(line[6:].strip(), []) if line.startswith("+++ b/") else None
        elif current is not None and (match := _HUNK.match(line)):
            a, b, c, d = match.groups()
            current.append((int(a), int(b) if b is not None else 1, int(c), int(d) if d is not None else 1))
    return out


def _reached(first: int, last: int, spans: list[tuple[int, int]]) -> bool:
    """Whether an edit is inside the lines *first* to *last*. A span of no lines lies
    between its line and the next: text added there, or taken away."""
    return any(first <= start < last if not length else start <= last and start + length > first
               for start, length in spans)


def _now(line: int, hunks: list[tuple[int, int, int, int]]) -> int:
    """Where an unchanged line of the old file is in the new one."""
    moved = 0
    for start, length, _, new_length in hunks:
        if start + max(length, 1) <= line or (length == 0 and start < line):
            moved += new_length - length
    return line + moved


def unfinished(service: "RepoInsightService", ref: str = "HEAD") -> list[Unfinished]:
    """The functions whose parameters differ from *ref*, each with the calls to it that no
    edit has touched since."""
    from .git_impact import _source_at
    from .indexer import content_hash
    from .parse import language_of, parse_source

    root, found = service.repo_root, []
    changes = _hunks(root, ref)
    for path in changes:
        if language_of(path) is None:
            continue
        before, after = _source_at(root, ref, path), _source_at(root, None, path)
        if before is None or after is None:
            continue

        def parameters(raw: bytes) -> dict[tuple[str, int], list[str]]:
            seen: dict[str, int] = {}
            out = {}
            for f in sorted(parse_source(raw, path).functions, key=lambda f: f.start_line):
                name = f.qualname or f.name
                out[(name, seen.get(name, 0))] = list(f.params)
                seen[name] = seen.get(name, 0) + 1
            return out

        old, new = parameters(before), parameters(after)
        changed = [key for key in new if key in old and old[key] != new[key]]
        if not changed:
            continue
        nodes: dict[str, list[str]] = {}
        for row in service.store.conn.execute("SELECT id, qualname FROM nodes WHERE file_path = ? AND kind = 'function' "
                                              "ORDER BY start_line", (path,)):
            nodes.setdefault(row["qualname"], []).append(row["id"])
        for name, nth in changed:
            if nth >= len(nodes.get(name, [])):
                continue
            node = service.store.get_node(nodes[name][nth])
            if node is None:
                continue
            sites = sites_of(service, node)
            item = Unfinished(node, sum(map(len, sites.values())))
            for file, lines in sites.items():
                hunks = changes.get(file, [])
                if not hunks:
                    item.left[file] = lines
                    continue
                row = service.store.conn.execute("SELECT content_hash FROM files WHERE path = ?", (file,)).fetchone()
                was, now = _source_at(root, ref, file), _source_at(root, None, file)
                if row is None or now is None:
                    continue
                if row["content_hash"] == content_hash(now):              # the map has the file as it is
                    source, spans, place = now, [(s, n) for _, _, s, n in hunks], (lambda line, _h: line)
                elif _is_the_mapped(row, was):
                    source, spans, place = was, [(s, n) for s, n, _, _ in hunks], _now
                else:
                    item.unknown.append(file)
                    continue
                text = source.decode("utf-8", "replace").split("\n")
                left = [place(line, hunks) for line in lines
                        if not _reached(line, _call_end(text, line, _names(node)), spans)]
                if left:
                    item.left[file] = left
            if item.total:
                item.unlinked = _edited_elsewhere(service, node, sites, changes, ref)
                found.append(item)
    return found


def _edited_elsewhere(service: "RepoInsightService", node: "Node", sites: dict[str, list[int]],
                      changes: dict[str, list[tuple[int, int, int, int]]], ref: str) -> dict[str, list[int]]:
    """Calls to something of the same name that an edit changed and the map does not link to *node*."""
    from .git_impact import _source_at
    from .indexer import content_hash
    from .parse import language_of
    names, out = _names(node), {}
    word = re.compile(rf"(?<![\w$])(?:{'|'.join(map(re.escape, names))})\s*\(")
    defines = re.compile(rf"\b(?:def|func|function|class)\b[^=]*(?<![\w$])(?:{'|'.join(map(re.escape, names))})\s*\(")
    for path, hunks in changes.items():
        if language_of(path) is None:
            continue
        was, now = _source_at(service.repo_root, ref, path), _source_at(service.repo_root, None, path)
        if was is None or now is None:
            continue
        known = set(sites.get(path, []))
        row = service.store.conn.execute("SELECT content_hash FROM files WHERE path = ?", (path,)).fetchone()
        fresh = row is not None and row["content_hash"] == content_hash(now)       # whose line numbers the map has
        if not fresh and not _is_the_mapped(row, was):
            continue
        starts = {r["start_line"] for r in service.store.conn.execute(
            "SELECT start_line FROM nodes WHERE file_path = ? AND name = ?", (path, node.name))}
        old, new = ([line.rstrip("\r") for line in raw.decode("utf-8", "replace").split("\n")] for raw in (was, now))
        for a, b, c, d in hunks:
            if b != d:                                                # lines added or removed: not told apart safely
                continue
            for at in range(b):
                before, after = old[a + at - 1], new[c + at - 1]
                line = c + at if fresh else a + at
                if (word.search(before) and word.search(after) and before != after and line not in known
                        and not defines.search(before) and not any(line - 3 <= start <= line for start in starts)):
                    out.setdefault(path, []).append(c + at)
    return out


def said(service: "RepoInsightService", items: list[Unfinished], in_full: bool = True) -> list[str]:
    """What is still to do, one block for each function."""
    out = []
    for item in items:
        name = item.node.qualname or item.node.name
        if item.unlinked:
            others = [(path, line) for path, lines in item.unlinked.items() for line in lines]
            out.append(f"Your edits also changed {len(others)} call(s) that the map does not link to {name}: "
                       + ", ".join(f"{path}:{line}" for path, line in others[:NEXT]) + (" …" if len(others) > NEXT else "")
                       + f". They may belong to another {item.node.name}: check what each is called on, and undo those that do.")
        if not item.count:
            out.append(f"The parameters of {name} changed. Every call the map knows ({item.total}) has been edited"
                       + (f", except that these files could not be checked: {', '.join(item.unknown[:4])}" if item.unknown else "") + ".")
            continue
        out.append(f"The parameters of {name} changed: {item.count} of its {item.total} calls have not been edited since. "
                   "Update those the change concerns:")
        out += listed(service, item.left, SHOWN if in_full else NEXT, names=_names(item.node))
        if because := why_linked(service, item.node, item.left):
            out.append(because)
    return out


def broken(service: "RepoInsightService", ref: str = "HEAD", paths: Optional[list[str]] = None) -> list[str]:
    """The changed files that could be parsed at *ref* and no longer can, one line for each."""
    from .git_impact import _source_at
    from .parse import first_syntax_error, language_of

    root, out = service.repo_root, []
    for path in _hunks(root, ref) if paths is None else paths:
        if language_of(path) is None:
            continue
        now, was = _source_at(root, None, path), _source_at(root, ref, path)
        if now is None or (line := first_syntax_error(now, path)) is None:
            continue
        if was is not None and first_syntax_error(was, path) is not None:      # not this change's doing, or a construct the parser lacks
            continue
        text = now.decode("utf-8", "replace").split("\n")
        out.append(f"{path} has a syntax error since your edits, at or just before line {line}: "
                   f"{text[line - 1].strip()[:120] if line <= len(text) else ''}")
    return out
