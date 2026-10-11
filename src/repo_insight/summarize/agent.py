# summarize/agent.py
"""Summaries written by the user's own coding agent, through the MCP server.

The agent is the model, so there is no API to call: the server hands out work
and checks what comes back.

    summary_work       a batch of what needs writing — code skeletons for
                       functions and classes, contents for modules and folders —
                       each with a lease
    submit_summaries   the agent's summaries (and step lists), checked like any
                       generated summary, stored as written by the agent

Work goes bottom-up, one level at a time: functions and classes, then modules,
then folders deepest first, then the repository. A level is handed out only once
nothing below it is left, so every roll-up reads its children's final text.

A lease holds a node for LEASE_SECONDS, so two sessions never write the same
summary. It records the node's body hash (a folder's: its children digest) at
hand-out, so a summary of code that changed since is refused.

Tokens are the agent's to spend, so a session is capped
(summaries.max_agent_nodes_per_session), and none of this is offered unless the
user chose `summaries.mode = "agent"`.
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any, Iterable, Optional

from ..hierarchy import children_digest
from ..model import Node
from ..store import GraphStore
from .quality import check_flow, check_summary
from .rollup import _describe, pending_rollups
from .skeleton import build_code_skeleton, extract_source

LEASE_SECONDS = 15 * 60
DEFAULT_SESSION_LIMIT = 300
MAX_BATCH = 25
AGENT_LEVELS = ("symbols", "modules", "folders", "repo")
KEPT_OUTLINE = "heuristic-kept"

RULES = {
    "symbols": (
        "For each item write `summary`: one sentence, under 18 words, saying what the code "
        "does and which data it touches — no filler openings (\"This function\"), no "
        "restating the name. When an item has `flow_outline`, also write `flow`: the step "
        "list rewritten as \"step → step\", at most 7 steps, conditions as \"if …\"/\"on …\", "
        "naming only calls in the outline. Items marked `summary_needed: false` need only `flow`."
    ),
    "modules": ("For each item write `summary`: one sentence, under 25 words, saying what the "
                "module is responsible for as a whole — not a list of its parts, no filler "
                "openings (\"This module\")."),
    "folders": ("For each item write `summary`: one sentence, under 25 words, saying what the "
                "folder is responsible for as a whole — not a list of its parts, no filler "
                "openings (\"This folder\")."),
    "repo": ("Write `summary`: one sentence, under 30 words, saying what the repository is "
             "and its most important capability."),
}


def summary_work(store: GraphStore, repo_root: Path, *, limit: int = 12,
                 level: Optional[str] = None, written_this_session: int = 0,
                 session_limit: int = DEFAULT_SESSION_LIMIT,
                 now: Optional[float] = None) -> dict[str, Any]:
    """The next batch of summaries for an agent to write, leased to it."""
    now = time.time() if now is None else now
    left = session_limit - written_this_session
    if left <= 0:
        return {"done": True, "reason": f"this session has written {written_this_session} "
                "summaries, its limit (summaries.max_agent_nodes_per_session)"}
    if level is not None and level not in AGENT_LEVELS:
        return {"error": f"unknown level {level!r}", "levels": list(AGENT_LEVELS)}

    leased = store.leased_nodes(now)
    queues = _queues(store)
    order = [level] if level else list(AGENT_LEVELS)
    # The first level with work left is the only one handed out: the levels
    # above it summarize from its results.
    for name in order:
        pending = queues[name]
        if not pending:
            continue
        available = [node for node in pending if node.id not in leased]
        if not available:
            return {"done": False, "status": "waiting",
                    "message": f"the remaining {name} are being written by another session",
                    "retry_after_seconds": 60}
        if name == "folders":
            deepest = max(node.depth for node in available)
            available = [node for node in available if node.depth == deepest]
        batch = available[:max(1, min(limit, MAX_BATCH, left))]
        items = [_item(store, repo_root, name, node, queues["_flow_only"], now) for node in batch]
        store.commit()
        return {
            "level": name,
            "items": items,
            "rules": RULES[name],
            "remaining": sum(len(queues[n]) for n in AGENT_LEVELS) - len(items),
            "session_budget_left": left,
            "then": "call submit_summaries with [{id, lease, summary, flow?}], then summary_work again",
        }
    return {"done": True, "message": "every summary is current"}


def submit_summaries(store: GraphStore, items: Iterable[dict], *, client: Optional[str] = None,
                     now: Optional[float] = None) -> dict[str, Any]:
    """Check and store what an agent wrote. Returns what was accepted and why the rest wasn't."""
    now = time.time() if now is None else now
    flow_only = {node.id for node in _flow_only_nodes(store)}
    accepted, rejected, written = [], [], 0      # written: items fully accepted
    for item in items:
        node_id = item.get("id") if isinstance(item, dict) else None
        node = store.get_node(node_id) if node_id else None
        if node is None:
            rejected.append({"id": node_id, "reason": "not a node in this index"})
            continue
        lease = store.get_lease(node.id)
        if lease is None or lease["lease"] != item.get("lease") or lease["expires_at"] <= now:
            rejected.append({"id": node.id, "reason": "no current lease for this id: call "
                             "summary_work again"})
            continue
        current = _content_hash(store, node)
        if current != lease["body_hash"]:
            store.release_lease(node.id)
            rejected.append({"id": node.id, "reason": "the code changed after this was handed "
                             "out: call summary_work again"})
            continue

        problems, stored = [], False
        summary = (item.get("summary") or "").strip()
        if node.id not in flow_only:
            problem = check_summary(summary, node)
            if problem:
                problems.append(f"summary {problem}")
            else:
                _store_summary(store, node, summary, client, current)
                stored = True

        outline = _outline(node)
        if outline:
            flow = (item.get("flow") or "").strip()
            if not flow:
                # Declined: keep the generated outline and don't offer it again.
                store.set_flow_summary(node.id, outline, KEPT_OUTLINE, node.body_hash)
            elif (problem := check_flow(flow, node, store.flow_sites(src=node.id))):
                problems.append(f"flow {problem}")
            else:
                store.set_flow_summary(node.id, flow, "agent", node.body_hash)
                stored = True

        if problems:
            # Not counted against the session budget: the agent will resubmit,
            # and one node should not cost two of its budget.
            rejected.append({"id": node.id, "reason": "; ".join(problems),
                             "retry": "fix and resubmit with the same lease"})
        else:
            store.release_lease(node.id)
            accepted.append(node.id)
            written += stored
    store.commit()
    return {"accepted": len(accepted), "rejected": rejected, "written": written}


# ---------------------------------------------------------------------------


def _queues(store: GraphStore) -> dict[str, list[Node]]:
    needing = store.nodes_needing_summary(("function", "class"))
    needing_ids = {node.id for node in needing}
    flow_only = [node for node in _flow_only_nodes(store) if node.id not in needing_ids]
    rollups = pending_rollups(store, ("modules", "folders", "repo"))
    return {"symbols": needing + flow_only, "_flow_only": {n.id for n in flow_only},
            "modules": rollups["modules"], "folders": rollups["folders"], "repo": rollups["repo"]}


def _flow_only_nodes(store: GraphStore) -> list[Node]:
    from ..store import _row_to_node

    return [_row_to_node(row) for row in store.conn.execute(
        "SELECT * FROM nodes WHERE kind = 'function' AND flow_source = 'heuristic' "
        "AND flow_body_hash = body_hash AND flow_summary IS NOT NULL "
        "AND summary IS NOT NULL AND summary <> '' AND summary_body_hash = body_hash "
        "ORDER BY fan_in DESC, id")]


def _item(store: GraphStore, repo_root: Path, level: str, node: Node, flow_only: set[str],
          now: float) -> dict[str, Any]:
    lease = uuid.uuid4().hex[:16]
    store.take_lease(node.id, lease, _content_hash(store, node), now + LEASE_SECONDS)
    if level != "symbols":
        return {**_describe(store, repo_root, node), "lease": lease}
    source = extract_source(node, repo_root) or ""
    item: dict[str, Any] = {
        "id": node.id, "lease": lease, "kind": node.kind, "signature": node.signature(),
        "file": f"{node.file_path}:{node.start_line}",
        "code": build_code_skeleton(source, node.language)[:1400],
    }
    if node.docstring:
        item["docstring"] = node.docstring.strip()[:200]
    if (outline := _outline(node)):
        item["flow_outline"] = outline
    if node.id in flow_only:
        item["summary_needed"] = False
        item["summary"] = node.summary
    return item


def _outline(node: Node) -> Optional[str]:
    if node.kind == "function" and node.flow_summary and node.flow_source == "heuristic" \
            and node.flow_body_hash == node.body_hash:
        return node.flow_summary
    return None


def _content_hash(store: GraphStore, node: Node) -> Optional[str]:
    """What a summary of *node* depends on: its body, or for a folder its children."""
    if node.kind in ("directory", "repo"):
        return children_digest(store, node.id)[0]
    return node.body_hash


def _store_summary(store: GraphStore, node: Node, summary: str, client: Optional[str],
                   content_hash: Optional[str]) -> None:
    if node.kind in ("directory", "repo"):
        digest, basis = children_digest(store, node.id)
        store.conn.execute("UPDATE nodes SET body_hash = ? WHERE id = ?", (digest, node.id))
        store.set_summary(node.id, summary, source="agent", model=client, body_hash=digest,
                          basis=basis)
    else:
        store.set_summary(node.id, summary, source="agent", model=client, body_hash=content_hash)


def pending_counts(store: GraphStore) -> dict[str, int]:
    queues = _queues(store)
    return {level: len(queues[level]) for level in AGENT_LEVELS}


__all__ = ["summary_work", "submit_summaries", "pending_counts", "RULES", "AGENT_LEVELS",
           "LEASE_SECONDS", "DEFAULT_SESSION_LIMIT"]
