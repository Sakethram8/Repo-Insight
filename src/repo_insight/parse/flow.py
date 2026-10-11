# parse/flow.py
"""Shared pieces of logic-flow extraction: guard text and how it is joined.

Each language walker climbs from a call, write, raise or return up to the
function it belongs to, collecting the conditions and blocks it passes through.
What they collect is plain source text; nothing is ever evaluated or simplified
beyond removing a double negation.
"""

from __future__ import annotations

import re
from typing import Optional

from ..model import FlowContext

GUARD_CHARS = 120
_SIMPLE = re.compile(r"^[\w.\[\]'\"()]+$")


def clean(text: str) -> str:
    """Whitespace-normalised source text."""
    return " ".join(text.split())


def negate(condition: str) -> str:
    condition = clean(condition)
    if condition.startswith("not (") and condition.endswith(")") and _balanced(condition[5:-1]):
        return condition[5:-1]
    if condition.startswith("not ") and _SIMPLE.match(condition[4:]):
        return condition[4:]
    if condition.startswith("!") and _SIMPLE.match(condition[1:]):
        return condition[1:]
    return f"not {condition}" if _SIMPLE.match(condition) else f"not ({condition})"


def unwrap_parens(text: str) -> str:
    text = clean(text)
    while text.startswith("(") and text.endswith(")") and _balanced(text[1:-1]):
        text = text[1:-1].strip()
    return text


class ContextBuilder:
    """Accumulates one site's context while climbing from it to its function."""

    def __init__(self) -> None:
        self.levels: list[list[str]] = []   # guards per syntax level, innermost first
        self.blocks: list[str] = []         # innermost first
        self.handler: Optional[str] = None
        self.deferred = False
        self.is_await = False

    def guard(self, *conditions: str) -> None:
        parts = [clean(c) for c in conditions if c and clean(c)]
        if parts:
            self.levels.append(parts)

    def block(self, name: str) -> None:
        self.blocks.append(name)

    def caught(self, type_text: Optional[str]) -> None:
        self.blocks.append("handler")
        if self.handler is None:
            self.handler = clean(type_text) if type_text else "*"

    def build(self) -> FlowContext:
        conditions = [c for level in reversed(self.levels) for c in level]
        guard = " and ".join(conditions) if conditions else None
        if guard and len(guard) > GUARD_CHARS:
            guard = guard[:GUARD_CHARS - 1].rstrip() + "…"
        return FlowContext(guard=guard, blocks=list(reversed(self.blocks)),
                           handler=self.handler, is_await=self.is_await,
                           deferred=self.deferred)


def same_node(a, b) -> bool:
    return (a is not None and b is not None and a.type == b.type
            and a.start_byte == b.start_byte and a.end_byte == b.end_byte)


def _balanced(text: str) -> bool:
    depth = 0
    for char in text:
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


__all__ = ["ContextBuilder", "clean", "negate", "unwrap_parens", "same_node", "GUARD_CHARS"]
