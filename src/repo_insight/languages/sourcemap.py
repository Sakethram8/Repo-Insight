# languages/sourcemap.py
"""Source map v3: a position in compiled JavaScript → the source line it came from.

Used for Node frames whose maps Node itself did not load (the recorder asks Node
first). Reads the `//# sourceMappingURL=` the compiled file names: a sibling `.map`
file or an inline `data:` URL. Nothing is fetched over the network.
"""
from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path
from typing import Optional
from urllib.parse import unquote

_B64 = {c: i for i, c in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/")}
_URL = re.compile(rb"//[#@]\s*sourceMappingURL=(\S+)\s*$")


def decode_vlq(segment: str) -> list[int]:
    values, value, shift = [], 0, 0
    for char in segment:
        digit = _B64[char]
        value += (digit & 31) << shift
        if digit & 32:
            shift += 5
            continue
        values.append(-(value >> 1) if value & 1 else value >> 1)
        value, shift = 0, 0
    return values


class SourceMap:
    """One map: lines[generated line] = [(generated column, source path, source line), ...]."""

    def __init__(self, data: dict, base: Path):
        root = data.get("sourceRoot") or ""
        self.sources = [str((base / root / unquote(s)).resolve()) if not s.startswith("/") else s
                        for s in data.get("sources", [])]
        self.lines: list[list[tuple[int, int, int]]] = []
        src = src_line = 0
        for text in data.get("mappings", "").split(";"):
            column, row = 0, []
            for segment in filter(None, text.split(",")):
                fields = decode_vlq(segment)
                column += fields[0]
                if len(fields) >= 4:
                    src += fields[1]
                    src_line += fields[2]
                    row.append((column, src, src_line))
            self.lines.append(row)

    def original(self, line: int, column: int) -> Optional[tuple[str, int]]:
        """(source path, 0-based line) for a 0-based generated position."""
        if not 0 <= line < len(self.lines):
            return None
        row = self.lines[line]
        best = None
        for seg_column, src, src_line in row:
            if seg_column <= column:
                best = (src, src_line)
            else:
                break
        if best is None and row:
            best = (row[0][1], row[0][2])             # a function starts before its first mapping
        if best is None or best[0] >= len(self.sources):
            return None
        return self.sources[best[0]], best[1]


class SourceMaps:
    """Maps found next to compiled files, read once each."""

    def __init__(self):
        self._maps: dict[str, Optional[SourceMap]] = {}

    def original(self, js_path: str, line: int, column: int) -> Optional[tuple[str, int]]:
        if js_path not in self._maps:
            self._maps[js_path] = _load(Path(js_path))
        found = self._maps[js_path]
        return found.original(line, column) if found is not None else None


def _load(js: Path) -> Optional[SourceMap]:
    try:
        with open(js, "rb") as handle:
            handle.seek(max(0, os.path.getsize(js) - 64 * 1024))
            tail = handle.read().rstrip().splitlines()
    except OSError:
        return None
    match = _URL.search(tail[-1]) if tail else None
    if not match:
        return None
    url = match.group(1).decode("utf-8", "replace")
    try:
        if url.startswith("data:"):
            meta, _, payload = url.partition(",")
            text = base64.b64decode(payload).decode() if ";base64" in meta else unquote(payload)
            data = json.loads(text)
        else:
            if "://" in url:
                return None                              # only files beside the code
            data = json.loads((js.parent / unquote(url)).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return SourceMap(data, js.parent)
