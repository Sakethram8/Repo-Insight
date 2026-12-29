# text_links.py
"""Tests that name another language's functions in a string.

A Python test may cut a C function out of its file and compile it, `extract(source,
"static int probe(")`, or run a binary and look for it. No call shows that, so a change to
the C function seemed to have no test. The test names it: that is the link, a guess.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

from .graph import IN_TEXT as DETAIL
from .languages.typed import TYPED

_LONG = re.compile(r'"""(?:[^\\]|\\.)*?"""|\'\'\'(?:[^\\]|\\.)*?\'\'\'', re.S)         # fixtures: they define stand-ins
_COMMENT_OR_STRING = re.compile(r'#[^\n]*|"((?:[^"\\\n]|\\.)*)"|\'((?:[^\'\\\n]|\\.)*)\'')
_NAME = re.compile(r"[A-Za-z_]\w{5,}")


def derive_text_links(store, repo_root: Path) -> int:
    """Worked out afresh from the whole map on every index, like the other derived links."""
    conn = store.conn
    conn.execute("DELETE FROM edges WHERE kind = 'REFERS' AND detail = ?", (DETAIL,))
    marks = ",".join("?" * len(TYPED))
    named: dict[str, list[str]] = defaultdict(list)
    for row in conn.execute(f"SELECT id, name, decorators FROM nodes WHERE kind = 'function' AND is_test = 0 AND language IN ({marks})",
                            tuple(sorted(TYPED))):
        if '"macro"' not in (row["decorators"] or ""):
            named[row["name"]].append(row["id"])
    # A plain word is no evidence: only names nobody writes by chance, and only one function's.
    wanted = {name: ids[0] for name, ids in named.items() if len(ids) == 1 and ("_" in name.strip("_") or re.search(r"[a-z][A-Z]", name))}
    if not wanted:
        return 0
    rows = {}
    spans: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    for row in conn.execute("SELECT id, file_path, start_line, end_line FROM nodes WHERE is_test = 1 AND language = 'python' "
                            "AND kind = 'function' ORDER BY file_path, start_line"):
        spans[row["file_path"]].append((row["start_line"], row["end_line"], row["id"]))
    for path, functions in spans.items():
        try:
            source = (Path(repo_root) / path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        source = _LONG.sub(lambda m: '""' + re.sub(r"[^\n]", " ", m[0][2:]), source)
        starts = [f[0] for f in functions]
        for number, text in enumerate(source.split("\n"), 1):
            if '"' not in text and "'" not in text:
                continue
            for found in _COMMENT_OR_STRING.finditer(text):
                for name in _NAME.findall(found[1] or found[2] or ""):
                    if name not in wanted:
                        continue
                    inside = [f for f in functions[:bisect_right(starts, number)] if f[1] >= number]
                    if inside:                             # the innermost
                        rows.setdefault((inside[-1][2], wanted[name]), (path, number))
    conn.executemany("INSERT OR IGNORE INTO edges (src, dst, kind, file_path, line, count, resolved, external, detail) "
                     "VALUES (?, ?, 'REFERS', ?, ?, 1, 0, 0, ?)", [(src, dst, path, line, DETAIL) for (src, dst), (path, line) in rows.items()])
    return len(rows)
