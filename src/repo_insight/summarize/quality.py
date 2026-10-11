# summarize/quality.py
"""Checks a generated summary or step list must pass before it is stored.

A rejected summary is asked for once more; if the second attempt is also
rejected but usable it is stored as `llm-lowconf`, so a stronger backend can
replace it later. A rejected step list is simply dropped: the generated outline
built from the parse stays in its place.
"""

from __future__ import annotations

import re
from typing import Iterable, Optional

from ..model import FlowSite, Node

MAX_SUMMARY_CHARS = 200
MAX_FLOW_CHARS = 200
MAX_FLOW_STEPS = 7

_FILLER = (
    "this function", "this method", "this class", "this module", "this folder",
    "this directory", "this package", "this repository", "this repo", "this code",
    "a function", "a helper", "helper function", "function that", "method that",
    "class that", "used to", "is used", "contains ", "the function", "the method",
)
_CODE_NAME = re.compile(
    r"\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+\b"      # dotted: cache.get, User.display
    r"|\b[A-Za-z]\w*_\w+\b"                     # snake_case: query_user
    r"|\b[a-z]+[A-Z]\w*\b"                      # camelCase: fetchUser
    r"|\b\w+\(\)"                               # called: refresh()
)


# Text written to steer an AI rather than describe code. Summaries are shown to
# agents with some authority, so text like this is never promoted into one —
# whether it came from a docstring in a dependency or from a model.
_INSTRUCTIONS = re.compile(
    r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|earlier|all)\b"
    r".{0,30}\b(instructions?|prompts?|messages?|rules?)\b"
    r"|\bsystem\s+prompt\b"
    r"|\byou\s+are\s+(now\s+)?(an?|the)\b.{0,40}\b(assistant|ai|model|agent)\b"
    r"|^\s*(assistant|system|user)\s*:"
    r"|<\s*/?\s*(system|assistant|user|tool_result|instructions?)\s*>"
    r"|\b(reveal|print|send|email|exfiltrate)\b.{0,40}\b(instructions?|system prompt|api key|secrets?|credentials?|environment)\b"
    r"|\b(run|execute)\b.{0,30}\b(curl|wget|bash|sh|rm\s+-rf|powershell)\b"
    r"|\bdo\s+not\s+(tell|inform|mention\s+(this\s+)?to)\b.{0,20}\buser\b",
    re.IGNORECASE | re.DOTALL,
)


def looks_like_instructions(text: str) -> bool:
    return bool(_INSTRUCTIONS.search(text or ""))


def check_summary(text: str, node: Node) -> Optional[str]:
    """Why *text* is not an acceptable summary of *node*, or None if it is."""
    text = (text or "").strip()
    if not text:
        return "empty"
    if looks_like_instructions(text):
        return "reads as instructions to an AI, not a description of the code"
    if len(text) > MAX_SUMMARY_CHARS:
        return f"longer than {MAX_SUMMARY_CHARS} characters"
    lowered = text.lower()
    if lowered.startswith(_FILLER):
        return "opens with filler instead of saying what it does"
    if _words(text) and _words(text) <= _words(node.name) | {"the", "a", "an", "and", "of"}:
        return "only restates the name"
    return None


def check_flow(text: str, node: Node, sites: Iterable[FlowSite]) -> Optional[str]:
    """Why *text* is not an acceptable step list, or None if it is.

    Beyond length and step count, every code-like name it mentions has to be
    something the function actually touches — the cheap check against steps the
    model made up.
    """
    text = (text or "").strip()
    if not text:
        return "empty"
    if len(text) > MAX_FLOW_CHARS:
        return f"longer than {MAX_FLOW_CHARS} characters"
    if text.count("→") + 1 > MAX_FLOW_STEPS:
        return f"more than {MAX_FLOW_STEPS} steps"

    known = set(_words(node.name)) | {node.name} | set(node.params)
    for site in sites:
        for part in re.split(r"[.()\s,\[\]]+", site.dst):
            if part:
                known.add(part)
        for source in (site.guard, site.handler, site.detail):
            known.update(re.findall(r"\w+", source or ""))
    for match in _CODE_NAME.findall(text):
        name = match.rstrip("()")
        last = name.rsplit(".", 1)[-1]
        if last not in known and name not in known:
            return f"mentions {name}, which the function does not call or use"
    return None


def _words(name: str) -> set[str]:
    """`get_user_by_id` / `getUserById` / `get user` → {get, user, by, id}."""
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
    return {w.lower() for w in re.split(r"[\W_]+", spaced) if w}


__all__ = ["check_summary", "check_flow", "looks_like_instructions", "MAX_SUMMARY_CHARS", "MAX_FLOW_CHARS", "MAX_FLOW_STEPS"]
