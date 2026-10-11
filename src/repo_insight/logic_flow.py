# logic_flow.py
"""Logic flow: how a function proceeds, not just what it calls.

The parser records every call, write, raise and conditional return with the
condition and blocks around it (parse/flow.py). The indexer resolves their
targets; this module turns those into:

  sites     FlowSite rows, numbered in source order within each function
  edges     aggregates on the matching edge — first position, and whether every
            site is conditional, in a loop, or in an exception handler
  outlines  a readable step list for functions with enough logic to need one:

              cache.get → if not cached: query_user → if user is None: raises AuthError
              → each: send (on TimeoutError: retry)

`seq` is source order. Loops and early returns mean it is not a promise about
execution order, and every consumer says so.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Iterable, Optional

from .model import Edge, FlowContext, FlowSite

OUTLINE_CHARS = 240
GUARD_IN_OUTLINE = 48
_KIND_ORDER = {"CALLS": 0, "MUTATES": 1, "RAISES": 2, "RETURNS_EARLY": 3}

# Calls that are bookkeeping rather than steps: builtins, logging, type checks.
_NOISE_CALLS = frozenset({
    "len", "range", "print", "str", "int", "float", "bool", "list", "dict", "set", "tuple",
    "isinstance", "issubclass", "getattr", "setattr", "hasattr", "super", "sorted", "reversed",
    "min", "max", "enumerate", "zip", "map", "filter", "any", "all", "sum", "repr", "type",
    "iter", "next", "id", "hash", "format", "round", "abs", "vars", "callable",
    "String", "Number", "Boolean", "Array.isArray", "Object.keys", "Object.values",
    "Object.entries", "JSON.stringify", "JSON.parse", "parseInt", "parseFloat",
})
_NOISE_HEADS = frozenset({"logger", "logging", "log", "console", "warnings"})
# Methods of built-in strings, collections and paths, when called on something the
# resolver could not place: `path.strip()`, `items.append(x)`. Housekeeping, not steps.
_NOISE_METHODS = frozenset({
    "strip", "lstrip", "rstrip", "split", "rsplit", "splitlines", "join", "replace", "lower",
    "upper", "startswith", "endswith", "format", "encode", "decode", "partition", "rpartition",
    "removeprefix", "removesuffix", "find", "count", "index", "isdigit", "isalpha",
    "get", "items", "keys", "values", "pop", "popleft", "append", "appendleft", "extend",
    "insert", "remove", "discard", "add", "update", "setdefault", "clear", "copy", "sort",
    "exists", "is_file", "is_dir", "resolve", "relative_to", "read_text", "read_bytes",
    "write_text", "write_bytes", "mkdir", "unlink", "with_name", "with_suffix", "as_posix",
    "push", "slice", "splice", "concat", "includes", "indexOf", "trim", "toString",
    "toLowerCase", "toUpperCase", "hasOwnProperty",
})
_ARGUMENTS = re.compile(r"\([^()]*\)")


def make_site(src: str, dst: str, kind: str, file_path: str, line: int, column: int,
              flow: FlowContext, resolved: bool = True, detail: Optional[str] = None) -> FlowSite:
    return FlowSite(src=src, dst=dst, kind=kind, file_path=file_path, line=line, column=column,
                    guard=flow.guard, blocks=list(flow.blocks), handler=flow.handler,
                    is_await=flow.is_await, deferred=flow.deferred, resolved=resolved,
                    detail=detail)


def number_sites(sites: Iterable[FlowSite]) -> list[FlowSite]:
    """Assign source-order `seq` within each function; drop exact duplicates."""
    by_src: dict[str, dict[tuple, FlowSite]] = defaultdict(dict)
    for site in sites:
        by_src[site.src].setdefault((site.kind, site.line, site.column, site.dst), site)
    numbered: list[FlowSite] = []
    for group in by_src.values():
        ordered = sorted(group.values(),
                         key=lambda s: (s.line, s.column, _KIND_ORDER.get(s.kind, 9), s.dst))
        for seq, site in enumerate(ordered):
            site.seq = seq
            numbered.append(site)
    return numbered


def aggregate_onto_edges(edges: dict[tuple[str, str, str], Edge],
                         sites: Iterable[FlowSite]) -> None:
    """Fill each edge's first_seq / conditional / in_loop / in_handler from its sites."""
    grouped: dict[tuple[str, str, str], list[FlowSite]] = defaultdict(list)
    for site in sites:
        grouped[(site.src, site.dst, site.kind)].append(site)
    for key, group in grouped.items():
        edge = edges.get(key)
        if edge is None:
            continue
        edge.first_seq = min(site.seq for site in group)
        edge.conditional = all(site.conditional for site in group)
        edge.in_loop = any("loop" in site.blocks for site in group)
        edge.in_handler = any("handler" in site.blocks for site in group)


# ---------------------------------------------------------------------------
# Outlines
# ---------------------------------------------------------------------------


def is_step(site: FlowSite) -> bool:
    """Whether a site is worth a place in an outline."""
    if site.kind != "CALLS" or site.resolved:
        return True
    head, _, method = site.dst.rpartition(".")
    first = site.dst.split(".", 1)[0]
    return (site.dst not in _NOISE_CALLS and first not in _NOISE_HEADS
            and not (head and method in _NOISE_METHODS))


def qualifies(steps: list[FlowSite]) -> bool:
    """Enough logic that a step list says more than the call list does."""
    if any("handler" in s.blocks or s.kind == "RETURNS_EARLY" for s in steps):
        return True
    if len(steps) >= 3:
        return True
    return len(steps) >= 2 and any(s.conditional for s in steps)


def outline(sites: Iterable[FlowSite]) -> Optional[str]:
    """A one-line step list, or None when the function doesn't qualify."""
    ordered = sorted(sites, key=lambda s: s.seq)
    guards = " ".join(site.guard for site in ordered if site.guard)
    raise_lines = {site.line for site in ordered if site.kind == "RAISES"}
    # A call that is itself part of a later condition (`if same_entry(a, b): …`)
    # is already shown by that condition, and `raise Error(...)` by its raise.
    steps = [site for site in ordered if is_step(site)
             and not (site.kind == "CALLS" and not site.guard
                      and f"{_call_text(site)}(" in guards)
             and not (site.kind == "CALLS" and site.line in raise_lines)]
    if not qualifies(steps):
        return None

    groups: list[tuple[str, list[str]]] = []
    for site in steps:
        prefix, label = _prefix(site), _label(site)
        if groups and groups[-1][0] == prefix:
            if groups[-1][1][-1] != label:
                groups[-1][1].append(label)
        else:
            groups.append((prefix, [label]))

    parts = [(f"{prefix}: " if prefix else "") + ", ".join(labels) for prefix, labels in groups]
    text = ""
    for index, part in enumerate(parts):
        candidate = part if not text else f"{text} → {part}"
        if len(candidate) > OUTLINE_CHARS:
            return text + (" → …" if index < len(parts) else "")
        text = candidate
    return text


def _prefix(site: FlowSite) -> str:
    bits = []
    if site.deferred:
        bits.append("later")
    if "loop" in site.blocks:
        bits.append("each")
    if site.handler:
        bits.append(f"on {site.handler}")
    if site.guard:
        guard = site.guard if len(site.guard) <= GUARD_IN_OUTLINE else site.guard[:GUARD_IN_OUTLINE - 1] + "…"
        bits.append(f"if {guard}")
    return " ".join(bits)


def _label(site: FlowSite) -> str:
    if site.kind == "RAISES":
        return f"raises {short_name(site.dst, site.resolved)}" if site.dst else "re-raises"
    if site.kind == "RETURNS_EARLY":
        return f"returns {site.dst}" if site.dst and len(site.dst) <= 20 else "returns"
    if site.kind == "MUTATES":
        return f"sets {site.dst.rsplit('.', 1)[-1]}.{site.detail}" if site.detail else "sets state"
    return ("await " if site.is_await else "") + short_name(site.dst, site.resolved)




def _call_text(site: FlowSite) -> str:
    """How the call most likely reads in source: its last one or two name parts."""
    return site.dst.rsplit(".", 1)[-1] if site.resolved else site.dst

def short_name(target: str, resolved: bool) -> str:
    """`app.models.User.display` → `User.display`; `app.db.query` → `query`;
    `Searcher(store).embed_missing` → `Searcher.embed_missing`."""
    target = _ARGUMENTS.sub("", target)
    parts = target.split(".")
    if len(parts) >= 2 and parts[-2][:1].isupper():
        return ".".join(parts[-2:])
    if not resolved:
        return ".".join(parts[-2:])
    return parts[-1]


__all__ = ["make_site", "number_sites", "aggregate_onto_edges", "outline", "is_step",
           "qualifies", "short_name"]
