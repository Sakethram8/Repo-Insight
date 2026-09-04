# summarize/__init__.py
"""Turning a structural graph into a readable one.

Summaries are what make this a map rather than an index: a node summary says
what a function does, an edge summary says what actually moves across a
relationship ("passes the parsed body for validation" beats "calls validate").

Three sources, cheapest first:

  docstring  free, immediate, and often already correct — the first sentence.
  llm        a batched pass over code skeletons, cached by body hash so each
             version of a function is paid for once.
  agent      a coding agent that just read the code writes back what it learnt.

Nothing here re-summarizes a node whose body has not changed.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional

from ..model import Edge, Node
from ..store import GraphStore
from .llm import PRICING, SummaryBackend, get_summary_backend
from .skeleton import build_code_skeleton, extract_source, token_estimate

logger = logging.getLogger(__name__)

MAX_SUMMARY_CHARS = 200
SKELETON_CHAR_BUDGET = 1400        # per node, before the batch is assembled

NODE_SYSTEM = """\
You write one-line summaries for a code map that engineers and coding agents read.

Rules:
- State what the code does and which data it touches. Be concrete.
- Do not restate the name: "Validates a JWT and returns its claims", never
  "This function validates the JWT".
- No filler openings ("This function", "A helper that", "Used to").
- One sentence, under 18 words, no trailing period.
- If the code's purpose is genuinely unclear, describe its mechanics instead of guessing.
"""

EDGE_SYSTEM = """\
You describe what flows across one relationship in a code map.

Rules:
- Say what actually moves or happens, not that a call exists: "passes the parsed
  request body for schema validation", never "calls validate".
- For READS/MUTATES, name the value's role: "reads the configured database URL".
- Under 12 words, lower case, no trailing period.
"""

_NODE_SCHEMA = {
    "type": "object",
    "properties": {
        "summaries": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "summary": {"type": "string"},
                },
                "required": ["id", "summary"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["summaries"],
    "additionalProperties": False,
}


@dataclass
class SummaryReport:
    nodes_summarized: int = 0
    edges_summarized: int = 0
    from_docstrings: int = 0
    skipped_cached: int = 0
    backend: Optional[str] = None
    usage: Optional[str] = None
    errors: list[str] = field(default_factory=list)

    def summary_line(self) -> str:
        parts = [f"{self.nodes_summarized} node summaries"]
        if self.edges_summarized:
            parts.append(f"{self.edges_summarized} edge summaries")
        if self.from_docstrings:
            parts.append(f"{self.from_docstrings} from docstrings")
        if self.usage:
            parts.append(self.usage)
        return ", ".join(parts)


# ---------------------------------------------------------------------------
# Free tier: docstrings
# ---------------------------------------------------------------------------


def apply_docstring_summaries(store: GraphStore) -> int:
    """Give every documented node a summary for free. Returns how many."""
    applied = 0
    for node in store.nodes_needing_summary(("function", "class", "module")):
        if not node.docstring:
            continue
        summary = _first_sentence(node.docstring)
        if not summary:
            continue
        store.set_summary(node.id, summary, source="docstring", body_hash=node.body_hash)
        applied += 1
    store.commit()
    return applied


def _first_sentence(text: str) -> str:
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return ""
    for stop in (". ", "! ", "? "):
        if stop in cleaned:
            cleaned = cleaned.split(stop)[0]
            break
    return cleaned.rstrip(".")[:MAX_SUMMARY_CHARS]


# ---------------------------------------------------------------------------
# LLM tier
# ---------------------------------------------------------------------------


def estimate_cost(store: GraphStore, repo_root: Path, model: str,
                  limit: Optional[int] = None,
                  include_documented: bool = False) -> dict:
    """Estimate what summarizing the pending nodes would cost, before spending."""
    pending = store.nodes_needing_summary(("function", "class"), limit=limit,
                                          include_documented=include_documented)
    input_tokens = 0
    for node in pending:
        source = extract_source(node, repo_root) or ""
        skeleton = build_code_skeleton(source, node.language)[:SKELETON_CHAR_BUDGET]
        input_tokens += token_estimate(skeleton) + 60
    output_tokens = len(pending) * 25

    price = PRICING.get(model)
    cost = None
    if price:
        cost = (input_tokens / 1e6) * price[0] + (output_tokens / 1e6) * price[1]
    return {
        "pending_nodes": len(pending),
        "estimated_input_tokens": input_tokens,
        "estimated_output_tokens": output_tokens,
        "model": model,
        "estimated_cost_usd": round(cost, 4) if cost is not None else None,
    }


def summarize_repository(
    store: GraphStore,
    repo_root: str | Path,
    backend: Optional[SummaryBackend] = None,
    *,
    limit: Optional[int] = None,
    batch_size: int = 12,
    include_edges: bool = True,
    edge_limit: int = 200,
    use_docstrings: bool = True,
    include_documented: bool = False,
    progress: Optional[Callable[[str], None]] = None,
) -> SummaryReport:
    """Summarize nodes (and significant edges) that need it."""
    repo_root = Path(repo_root)
    report = SummaryReport()

    def say(message: str) -> None:
        if progress:
            progress(message)

    if use_docstrings:
        report.from_docstrings = apply_docstring_summaries(store)
        if report.from_docstrings:
            say(f"{report.from_docstrings} summaries taken from docstrings")

    backend = backend or get_summary_backend()
    if backend is None:
        say("no LLM backend configured — docstring summaries only")
        return report
    report.backend = backend.name

    pending = store.nodes_needing_summary(("function", "class"), limit=limit,
                                          include_documented=include_documented)
    if not pending:
        say("all summaries are current")
        report.usage = getattr(backend, "usage", None) and backend.usage.describe()
        return report

    say(f"summarizing {len(pending)} nodes via {backend.name}")
    for start in range(0, len(pending), batch_size):
        batch = pending[start:start + batch_size]
        try:
            written = _summarize_node_batch(store, repo_root, backend, batch)
            report.nodes_summarized += written
        except Exception as exc:
            report.errors.append(f"batch at {start}: {exc}")
            logger.warning("node batch failed: %s", exc)
            continue
        say(f"summarized {min(start + batch_size, len(pending))}/{len(pending)} nodes")
    store.commit()

    if include_edges:
        try:
            report.edges_summarized = summarize_edges(
                store, backend, limit=edge_limit, batch_size=batch_size, progress=progress,
            )
        except Exception as exc:
            report.errors.append(f"edges: {exc}")
            logger.warning("edge summarization failed: %s", exc)

    store.set_meta("summary_model", getattr(backend, "model", backend.name))
    store.commit()
    if hasattr(backend, "usage"):
        report.usage = backend.usage.describe()
    return report


def _summarize_node_batch(store: GraphStore, repo_root: Path,
                          backend: SummaryBackend, batch: list[Node]) -> int:
    items = []
    for node in batch:
        source = extract_source(node, repo_root) or ""
        skeleton = build_code_skeleton(source, node.language)[:SKELETON_CHAR_BUDGET]
        entry = {
            "id": node.id,
            "kind": node.kind,
            "signature": node.signature(),
            "module": node.module,
            "language": node.language,
            "code": skeleton,
        }
        if node.docstring:
            entry["docstring"] = node.docstring.strip()[:200]
        if node.raises:
            entry["raises"] = node.raises[:4]
        items.append(entry)

    user = (
        "Summarize each item. Return one entry per id, using the id verbatim.\n\n"
        + json.dumps(items, indent=1)[:60000]
    )
    max_tokens = min(16000, 200 * len(batch) + 1000)
    data = backend.complete_json(NODE_SYSTEM, user, _NODE_SCHEMA, max_tokens=max_tokens)

    by_id = {node.id: node for node in batch}
    written = 0
    for entry in data.get("summaries", []):
        node = by_id.get(entry.get("id", ""))
        summary = (entry.get("summary") or "").strip()
        if node is None or not summary:
            continue
        store.set_summary(node.id, summary[:MAX_SUMMARY_CHARS], source="llm",
                          model=getattr(backend, "model", None), body_hash=node.body_hash)
        written += 1
    return written


def summarize_edges(store: GraphStore, backend: SummaryBackend, *,
                    limit: int = 200, batch_size: int = 12,
                    progress: Optional[Callable[[str], None]] = None) -> int:
    """Summarize the edges that carry the most meaning.

    Cross-module calls and data-flow edges are where a reader actually loses the
    thread, so those are summarized first; a call between two functions in the
    same file rarely needs prose.
    """
    candidates = _significant_edges(store, limit)
    if not candidates:
        return 0

    node_ids = {e.src for e in candidates} | {e.dst for e in candidates}
    nodes = store.get_nodes(node_ids)
    written = 0

    for start in range(0, len(candidates), batch_size):
        batch = candidates[start:start + batch_size]
        items = []
        for index, edge in enumerate(batch):
            src, dst = nodes.get(edge.src), nodes.get(edge.dst)
            if src is None or dst is None:
                continue
            items.append({
                "id": str(start + index),
                "relationship": edge.kind,
                "from": {"name": src.signature(), "does": src.summary or ""},
                "to": {"name": dst.signature(), "does": dst.summary or ""},
                "value": edge.detail or "",
            })
        if not items:
            continue

        user = ("Describe what flows across each relationship. Use the id verbatim.\n\n"
                + json.dumps(items, indent=1)[:40000])
        data = backend.complete_json(EDGE_SYSTEM, user, _NODE_SCHEMA,
                                     max_tokens=min(8000, 120 * len(items) + 500))

        for entry in data.get("summaries", []):
            try:
                edge = batch[int(entry.get("id", -1)) - start]
            except (ValueError, IndexError):
                continue
            summary = (entry.get("summary") or "").strip()
            if not summary:
                continue
            store.set_edge_summary(edge.src, edge.dst, edge.kind,
                                   summary[:MAX_SUMMARY_CHARS], source="llm")
            written += 1
        if progress:
            progress(f"summarized {min(start + batch_size, len(candidates))}/{len(candidates)} edges")

    store.commit()
    return written


def _significant_edges(store: GraphStore, limit: int) -> list[Edge]:
    """Edges worth prose: cross-module, in-repo, and not already summarized."""
    rows = store.conn.execute(
        """
        SELECT e.* FROM edges e
        JOIN nodes s ON s.id = e.src
        JOIN nodes d ON d.id = e.dst
        WHERE e.external = 0
          AND (e.summary IS NULL OR e.summary = '')
          AND e.kind IN ('CALLS', 'READS', 'MUTATES', 'RETURNS', 'RAISES')
          AND (s.module <> d.module OR e.kind <> 'CALLS')
          AND s.is_test = 0
        ORDER BY (d.fan_in + e.count) DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    from ..store import _row_to_edge
    return [_row_to_edge(row) for row in rows]


# ---------------------------------------------------------------------------
# Agent write-back
# ---------------------------------------------------------------------------


def store_agent_summary(store: GraphStore, node_id: str, summary: str) -> bool:
    """Record a summary written by a coding agent. Returns False if unknown node."""
    node = store.get_node(node_id)
    if node is None:
        return False
    store.set_summary(node_id, summary.strip()[:MAX_SUMMARY_CHARS], source="agent",
                      body_hash=node.body_hash)
    store.commit()
    return True


__all__ = [
    "SummaryReport", "summarize_repository", "summarize_edges",
    "apply_docstring_summaries", "store_agent_summary", "estimate_cost",
    "get_summary_backend", "build_code_skeleton", "extract_source",
]
