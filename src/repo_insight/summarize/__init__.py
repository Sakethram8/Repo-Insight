# summarize/__init__.py
"""Turning a structural graph into a readable one.

Summaries are what make this a map rather than an index: a node summary says
what a function does, an edge summary says what actually moves across a
relationship ("passes the parsed body for validation" beats "calls validate"),
and roll-ups say what a module, folder or repository is for.

Three sources, cheapest first:

  docstring  free, immediate, and often already correct — the first sentence.
  llm        batched requests, cached by body hash so each version of a
             function is paid for once. Levels, in order: symbols (with their
             step lists), significant edges, modules, folders deepest first,
             and the repository — each level reading the one below it.
  agent      a coding agent that just read the code writes back what it learnt.

Every generated summary passes summarize/quality.py first. Nothing here
re-summarizes a node whose body — or, for a roll-up, whose contents — has not
changed.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from ..model import Edge, Node
from ..store import GraphStore, _row_to_node
from .llm import PRICING, BackendError, SummaryBackend
from .quality import MAX_SUMMARY_CHARS, check_flow, check_summary, looks_like_instructions
from .skeleton import build_code_skeleton, extract_source, token_estimate

logger = logging.getLogger(__name__)

SKELETON_CHAR_BUDGET = 1400        # per node, before the batch is assembled
LEVELS = ("symbols", "edges", "modules", "folders", "repo")
LOWCONF = "llm-lowconf"
KEPT_OUTLINE = "heuristic-kept"      # a generated step list a model was shown and did not improve

NODE_SYSTEM = """\
You write one-line summaries for a code map that engineers and coding agents read.

Rules for "summary":
- State what the code does and which data it touches. Be concrete.
- Do not restate the name: "Validates a JWT and returns its claims", never
  "This function validates the JWT".
- No filler openings ("This function", "A helper that", "Used to").
- One sentence, under 18 words, no trailing period.
- If the code's purpose is genuinely unclear, describe its mechanics instead of guessing.

Rules for "flow": when an item has a flow_outline, rewrite it as a short step list
of what the function does and when: steps joined with " → ", at most 7 steps,
conditions as "if …" or "on …", under 160 characters, naming only calls that are
in the outline. When an item has no flow_outline, set "flow" to "".
"""

EDGE_SYSTEM = """\
You describe what flows across one relationship in a code map.

Rules:
- Say what actually moves or happens, not that a call exists: "passes the parsed
  request body for schema validation", never "calls validate".
- For READS/MUTATES, name the value's role: "reads the configured database URL".
- Under 12 words, lower case, no trailing period.
"""

ROLLUP_SYSTEM = """\
You write one-line summaries of modules, folders and whole repositories for a code
map that engineers and coding agents read. Each item lists what it contains, with
their own summaries.

Rules:
- Say what the unit is responsible for as a whole — not a list of its parts.
- Name its most important capability concretely.
- No filler openings ("This module", "This folder", "Contains").
- One sentence, under 25 words (30 for a repository), no trailing period.
"""


def _schema(fields: tuple[str, ...]) -> dict:
    return {
        "type": "object",
        "properties": {"summaries": {"type": "array", "items": {
            "type": "object",
            "properties": {name: {"type": "string"} for name in ("id", *fields)},
            "required": ["id", *fields],
            "additionalProperties": False,
        }}},
        "required": ["summaries"],
        "additionalProperties": False,
    }


_NODE_SCHEMA = _schema(("summary", "flow"))
_TEXT_SCHEMA = _schema(("summary",))


@dataclass
class SummaryReport:
    nodes_summarized: int = 0
    flows_summarized: int = 0
    edges_summarized: int = 0
    rollups_summarized: int = 0
    from_docstrings: int = 0
    rejected: int = 0
    low_confidence: int = 0
    backend: Optional[str] = None
    usage: Optional[str] = None
    stopped: Optional[str] = None             # why the run ended early, if it did
    errors: list[str] = field(default_factory=list)

    def summary_line(self) -> str:
        parts = [f"{self.nodes_summarized} node summaries"]
        for count, label in ((self.flows_summarized, "step lists"),
                             (self.edges_summarized, "edge summaries"),
                             (self.rollups_summarized, "module/folder/repo summaries"),
                             (self.from_docstrings, "from docstrings"),
                             (self.low_confidence, "low-confidence"),
                             (self.rejected, "rejected")):
            if count:
                parts.append(f"{count} {label}")
        if self.usage:
            parts.append(self.usage)
        return ", ".join(parts)


# ---------------------------------------------------------------------------
# Free tier: docstrings
# ---------------------------------------------------------------------------


def apply_docstring_summaries(store: GraphStore, commit: bool = True) -> int:
    """Give every documented node a summary for free. Returns how many.

    The indexer passes commit=False: its whole write is one transaction."""
    rows = store.conn.execute(
        "SELECT id, docstring, body_hash FROM nodes WHERE kind IN ('function', 'class', 'module') "
        "AND docstring IS NOT NULL AND docstring <> '' AND (summary IS NULL OR summary = '' "
        "OR summary_body_hash IS NULL OR summary_body_hash <> body_hash)").fetchall()
    summaries = []
    for row in rows:
        summary = _first_sentence(row["docstring"])
        if not summary or not_prose(summary) or looks_like_instructions(row["docstring"]):
            continue
        summaries.append((row["id"], summary, "docstring", row["body_hash"]))
    store.set_summaries(summaries)           # one statement per table, not two per node
    applied = len(summaries)
    if commit:
        store.commit()
    return applied


_RST_UNDERLINE = re.compile(r"^[=\-~^\"'`#*+_:.]{3,}$")
# A comment above code that says nothing about it: a note to self, a lint
# directive, a bare link, a divider. Such a "summary" misleads search.
_NOT_PROSE = re.compile(
    r"^(?:TODO|FIXME|XXX|HACK|NOTE\(|eslint|@ts-|prettier-ignore|biome-ignore|noqa|type: ?ignore"
    r"|pragma|istanbul|\[\d+\]|https?://\S+$)", re.I)


def not_prose(summary: str) -> bool:
    """Whether a docstring's first sentence is not a description of the code."""
    letters = sum(ch.isalpha() for ch in summary)
    return (bool(_NOT_PROSE.match(summary)) or letters < 6
            or letters < len(summary) * 0.5)          # dividers, box drawing, numbers


def _first_sentence(text: str) -> str:
    """The first sentence of a docstring, skipping any RST title that opens it
    ("requests.sessions" over a row of tildes, as every requests module has)."""
    lines = [line.strip() for line in text.strip().splitlines()]
    body, titles = [], []
    for index, line in enumerate(lines):
        if _RST_UNDERLINE.match(line):
            continue
        if index + 1 < len(lines) and _RST_UNDERLINE.match(lines[index + 1]) and len(line) <= 60:
            titles.append(line)                        # the line above an underline
        else:
            body.append(line)
    cleaned = " ".join(" ".join(body or titles).split())   # a docstring that is only a title keeps it
    if not cleaned:
        return ""
    for stop in (". ", "! ", "? "):
        if stop in cleaned:
            cleaned = cleaned.split(stop)[0]
            break
    return cleaned.rstrip(".")[:MAX_SUMMARY_CHARS]


# ---------------------------------------------------------------------------
# Estimates
# ---------------------------------------------------------------------------


def estimate_cost(store: GraphStore, repo_root: Path, model: str,
                  limit: Optional[int] = None,
                  include_documented: bool = False) -> dict:
    """Estimate the symbol level alone (kept for callers that only need that)."""
    plan = estimate_plan(store, repo_root, model, limit=limit,
                         include_documented=include_documented, levels=("symbols",))
    symbols = plan["levels"]["symbols"]
    return {
        "pending_nodes": symbols["items"],
        "estimated_input_tokens": symbols["input_tokens"],
        "estimated_output_tokens": symbols["output_tokens"],
        "model": model,
        "estimated_cost_usd": plan["estimated_cost_usd"],
    }


def estimate_plan(store: GraphStore, repo_root: Path, model: Optional[str], *,
                  limit: Optional[int] = None, include_documented: bool = False,
                  include_lowconf: bool = False, levels: Iterable[str] = LEVELS,
                  edge_limit: int = 200, include_tests: bool = False, sizes: bool = True) -> dict:
    """What a run would send, per level, and what it would cost — before spending.

    Token counts are estimates from text length. Thinking tokens, which some
    models spend and bill as output, are not included. *sizes* False only counts the
    items: it reads no source, which on 80,000 functions takes most of the time.
    """
    levels = tuple(levels)
    result: dict = {"model": model, "levels": {}}

    if "symbols" in levels:
        pending, needs_summary = symbols_pending(store, limit, include_documented, include_lowconf,
                                                 include_tests)
        input_tokens = flows = 0
        for node in pending if sizes else ():
            source = extract_source(node, repo_root) or ""
            skeleton = build_code_skeleton(source, node.language)[:SKELETON_CHAR_BUDGET]
            input_tokens += token_estimate(skeleton) + 60
            if _flow_outline(node):
                input_tokens += token_estimate(node.flow_summary)
                flows += 1
        result["levels"]["symbols"] = {"items": len(pending), "with_flow": flows,
                                       "summaries": len(needs_summary & {n.id for n in pending}),
                                       "input_tokens": input_tokens,
                                       "output_tokens": len(pending) * 25 + flows * 40}
    if "edges" in levels:
        count = len(_significant_edges(store, edge_limit))
        result["levels"]["edges"] = {"items": count, "input_tokens": count * 90,
                                     "output_tokens": count * 15}
    rollups = pending_rollups(store, levels, include_documented)
    for level in ("modules", "folders", "repo"):
        if level in levels:
            nodes = rollups[level]
            children = sum(min(node.child_count, 40) for node in nodes)
            result["levels"][level] = {"items": len(nodes),
                                       "input_tokens": len(nodes) * 120 + children * 35,
                                       "output_tokens": len(nodes) * 35}

    total_in = sum(level["input_tokens"] for level in result["levels"].values())
    total_out = sum(level["output_tokens"] for level in result["levels"].values())
    price = PRICING.get(model or "")
    result.update({
        "items": sum(level["items"] for level in result["levels"].values()),
        "input_tokens": total_in,
        "output_tokens": total_out,
        "estimated_cost_usd": (round((total_in / 1e6) * price[0] + (total_out / 1e6) * price[1], 4)
                               if price else None),
    })
    return result


# ---------------------------------------------------------------------------
# LLM tier
# ---------------------------------------------------------------------------


class _Budget:
    """Stops a run once its measured spend passes the cap."""

    def __init__(self, backend: SummaryBackend, max_cost_usd: Optional[float]):
        self.backend, self.max_cost_usd = backend, max_cost_usd

    def exceeded(self) -> Optional[str]:
        usage = getattr(self.backend, "usage", None)
        cost = usage.cost_usd if usage is not None else None
        if self.max_cost_usd is not None and cost is not None and cost > self.max_cost_usd:
            return f"spent ${cost:.2f}, past the ${self.max_cost_usd:.2f} cap"
        return None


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
    include_lowconf: bool = False,
    levels: Iterable[str] = LEVELS,
    max_cost_usd: Optional[float] = None,
    progress: Optional[Callable[[str], None]] = None,
    include_tests: bool = False,
    workers: int = 1,
) -> SummaryReport:
    """Summarize what needs it, level by level. With no backend, docstrings only.
    *workers* model requests at a time for functions and classes (hosted APIs)."""
    repo_root = Path(repo_root)
    levels = tuple(levels)
    report = SummaryReport()

    def say(message: str) -> None:
        if progress:
            progress(message)

    if use_docstrings:
        report.from_docstrings = apply_docstring_summaries(store)
        if report.from_docstrings:
            say(f"{report.from_docstrings} summaries taken from docstrings")

    if backend is None:
        say("no LLM backend — docstring summaries only")
        return report
    report.backend = backend.name
    budget = _Budget(backend, max_cost_usd)

    try:
        if "symbols" in levels:
            _summarize_symbols(store, repo_root, backend, report, budget, limit=limit,
                               batch_size=batch_size, include_documented=include_documented,
                               include_lowconf=include_lowconf, say=say,
                               include_tests=include_tests, workers=workers)
        if include_edges and "edges" in levels and not report.stopped:
            report.edges_summarized = summarize_edges(store, backend, limit=edge_limit,
                                                      batch_size=batch_size, progress=progress,
                                                      budget=budget, report=report)
        if not report.stopped and any(level in levels for level in ("modules", "folders", "repo")):
            from .rollup import summarize_rollups

            report.rollups_summarized = summarize_rollups(
                store, repo_root, backend, levels=levels, include_documented=include_documented,
                batch_size=batch_size, budget=budget, report=report, progress=progress)
    except BackendError as exc:
        # fatal: every further request would fail the same way
        report.stopped = str(exc)
        report.errors.append(str(exc))

    if report.nodes_summarized or report.edges_summarized or report.rollups_summarized:
        store.set_meta("summary_model", getattr(backend, "model", backend.name))
    store.commit()
    if hasattr(backend, "usage"):
        report.usage = backend.usage.describe()
    return report


def run_batches(items: list, batch_size: int, send: Callable[[list], None],
                report: SummaryReport, budget: "_Budget", label: str,
                say: Callable[[str], None], commit: Optional[Callable[[], None]] = None) -> None:
    """Send *items* in batches; one failed batch is reported, not raised.

    Each batch is committed as it lands: a local run can take an hour, and an
    interrupted one should keep what the model had already written.
    """
    for start in range(0, len(items), batch_size):
        if (reason := budget.exceeded()):
            report.stopped = reason
            say(f"stopped: {reason}")
            return
        try:
            send(items[start:start + batch_size])
            if commit:
                commit()
        except BackendError as exc:
            if exc.fatal:
                raise
            _batch_failed(report, label, start, exc)
            continue
        except Exception as exc:          # a malformed reply must not end the run
            _batch_failed(report, label, start, exc)
            continue
        say(f"{label}: {min(start + batch_size, len(items))}/{len(items)}")


def _batch_failed(report: SummaryReport, label: str, start: int, exc: Exception) -> None:
    report.errors.append(f"{label} batch at {start}: {exc}")
    logger.warning("%s batch failed: %s", label, exc)


def run_batches_parallel(items: list, batch_size: int, request: Callable[[list], Any],
                         apply: Callable[[list, Any], None], report: SummaryReport,
                         budget: "_Budget", label: str, say: Callable[[str], None],
                         commit: Optional[Callable[[], None]], workers: int) -> None:
    """run_batches with up to *workers* requests in flight. Only *request* (the model
    call) runs on other threads; *apply* (the store writes) runs here, in order.
    The budget is checked before each request is sent, so a run can overshoot its
    cap by at most the requests already in flight."""
    from concurrent.futures import ThreadPoolExecutor

    batches = [items[start:start + batch_size] for start in range(0, len(items), batch_size)]
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures: list = []
        next_batch = 0

        def submit() -> bool:
            nonlocal next_batch
            if next_batch >= len(batches):
                return False
            if (reason := budget.exceeded()):
                report.stopped = reason
                return False
            futures.append((next_batch, pool.submit(request, batches[next_batch])))
            next_batch += 1
            return True

        while len(futures) < workers and submit():
            pass
        while futures:
            index, future = futures.pop(0)
            batch = batches[index]
            try:
                apply(batch, future.result())
                if commit:
                    commit()
            except BackendError as exc:
                if exc.fatal:
                    for _, pending in futures:
                        pending.cancel()
                    raise
                _batch_failed(report, label, index * batch_size, exc)
            except Exception as exc:      # a malformed reply must not end the run
                _batch_failed(report, label, index * batch_size, exc)
            else:
                done += len(batch)
                say(f"{label}: {done}/{len(items)}")
            submit()
    if report.stopped:
        say(f"stopped: {report.stopped}")


def symbols_pending(store: GraphStore, limit: Optional[int], include_documented: bool,
                    include_lowconf: bool, include_tests: bool = False) -> tuple[list[Node], set[str]]:
    """Functions and classes to send, and which of them need a summary.

    The rest are here only for their step list: a function whose summary is
    already good (a docstring, say) still gets its generated outline rewritten.
    """
    needing = store.nodes_needing_summary(("function", "class"), limit=limit,
                                          include_documented=include_documented,
                                          include_lowconf=include_lowconf,
                                          include_tests=include_tests)
    ids = {node.id for node in needing}
    tests = "" if include_tests else "AND is_test = 0 "
    flow_only = [node for node in (_row_to_node(row) for row in store.conn.execute(
        "SELECT * FROM nodes WHERE kind = 'function' AND flow_source = 'heuristic' "
        f"AND flow_body_hash = body_hash AND flow_summary IS NOT NULL {tests}ORDER BY fan_in DESC, id"))
        if node.id not in ids]
    pending = needing + flow_only
    return (pending[:limit] if limit else pending), ids


def _summarize_symbols(store: GraphStore, repo_root: Path, backend: SummaryBackend,
                       report: SummaryReport, budget: _Budget, *, limit: Optional[int],
                       batch_size: int, include_documented: bool, include_lowconf: bool,
                       say: Callable[[str], None], include_tests: bool = False,
                       workers: int = 1) -> None:
    pending, needs_summary = symbols_pending(store, limit, include_documented, include_lowconf,
                                             include_tests)
    if not pending:
        say("all symbol summaries are current")
        return
    say(f"summarizing {len(pending)} symbols via {backend.name}")

    retry: dict[str, str] = {}             # node id → why its first summary was rejected
    if workers > 1:
        run_batches_parallel(
            pending, batch_size,
            lambda batch: _node_request(repo_root, backend, batch, needs_summary),
            lambda batch, data: _node_apply(store, backend, batch, data, report,
                                            needs_summary, retry),
            report, budget, "symbols", say, store.commit, workers)
    else:
        run_batches(pending, batch_size,
                    lambda batch: _node_batch(store, repo_root, backend, batch, report,
                                              needs_summary, retry),
                    report, budget, "symbols", say, commit=store.commit)
    if retry and not report.stopped:
        again = [node for node in pending if node.id in retry]
        say(f"asking again for {len(again)} rejected summaries")
        run_batches(again, batch_size,
                    lambda batch: _node_batch(store, repo_root, backend, batch, report,
                                              needs_summary, None, retry),
                    report, budget, "symbols (retry)", say, commit=store.commit)
    store.commit()


def _node_batch(store: GraphStore, repo_root: Path, backend: SummaryBackend, batch: list[Node],
                report: SummaryReport, needs_summary: set[str],
                rejected: Optional[dict[str, str]], previous: Optional[dict[str, str]] = None) -> None:
    """One request. First pass (*rejected* given): collects rejections for a retry.
    Retry pass (*previous* given): a second rejection is stored as low-confidence."""
    data = _node_request(repo_root, backend, batch, needs_summary, previous)
    _node_apply(store, backend, batch, data, report, needs_summary, rejected)


def _node_request(repo_root: Path, backend: SummaryBackend, batch: list[Node],
                  needs_summary: set[str], previous: Optional[dict[str, str]] = None) -> dict:
    """The model call alone: reads source files, touches no store, so batches can
    run in parallel."""
    items = []
    for node in batch:
        source = extract_source(node, repo_root) or ""
        entry = {
            "id": node.id,
            "kind": node.kind,
            "signature": node.signature(),
            "module": node.module,
            "language": node.language,
            "code": build_code_skeleton(source, node.language)[:SKELETON_CHAR_BUDGET],
        }
        if node.docstring:
            entry["docstring"] = node.docstring.strip()[:200]
        if node.raises:
            entry["raises"] = node.raises[:4]
        if (outline := _flow_outline(node)):
            entry["flow_outline"] = outline
        if node.id not in needs_summary:
            entry["summary_note"] = "already summarized; only the flow is needed"
        if previous and node.id in previous:
            entry["previous_attempt_rejected_because"] = previous[node.id]
        items.append(entry)

    user = ("Summarize each item. Return one entry per id, using the id verbatim.\n\n"
            + json.dumps(items, indent=1)[:60000])
    return backend.complete_json(NODE_SYSTEM, user, _NODE_SCHEMA,
                                 max_tokens=min(16000, 300 * len(batch) + 1000))


def _node_apply(store: GraphStore, backend: SummaryBackend, batch: list[Node], data: dict,
                report: SummaryReport, needs_summary: set[str],
                rejected: Optional[dict[str, str]]) -> None:
    """Check and store what the model returned for *batch*. Runs on one thread."""
    by_id = {node.id: node for node in batch}
    model = getattr(backend, "model", None)
    for entry in data.get("summaries", []):
        node = by_id.get(entry.get("id", ""))
        if node is None:
            continue
        summary = (entry.get("summary") or "").strip()
        problem = check_summary(summary, node)
        if node.id not in needs_summary:
            pass                                   # here for its step list only
        elif problem is None:
            store.set_summary(node.id, summary, source="llm", model=model, body_hash=node.body_hash)
            report.nodes_summarized += 1
        else:
            report.rejected += 1
            if rejected is not None:
                rejected[node.id] = problem
            elif summary and len(summary) <= MAX_SUMMARY_CHARS:
                store.set_summary(node.id, summary, source=LOWCONF, model=model,
                                  body_hash=node.body_hash)
                report.low_confidence += 1

        if (outline := _flow_outline(node)):
            flow = (entry.get("flow") or "").strip()
            if flow and check_flow(flow, node, store.flow_sites(src=node.id)) is None:
                store.set_flow_summary(node.id, flow, "llm", node.body_hash)
                report.flows_summarized += 1
            else:
                # A model has seen this outline and offered nothing better: keep
                # it, and don't pay to ask again until the body changes.
                store.set_flow_summary(node.id, outline, KEPT_OUTLINE, node.body_hash)


def _flow_outline(node: Node) -> Optional[str]:
    """The generated step list, when it is current and not already written by a model."""
    if node.kind == "function" and node.flow_summary and node.flow_source == "heuristic" \
            and node.flow_body_hash == node.body_hash:
        return node.flow_summary
    return None


def summarize_edges(store: GraphStore, backend: SummaryBackend, *,
                    limit: int = 200, batch_size: int = 12,
                    progress: Optional[Callable[[str], None]] = None,
                    budget: Optional[_Budget] = None,
                    report: Optional[SummaryReport] = None) -> int:
    """Summarize the edges that carry the most meaning.

    Cross-module calls and data-flow edges are where a reader actually loses the
    thread, so those are summarized first; a call between two functions in the
    same file rarely needs prose.
    """
    candidates = _significant_edges(store, limit)
    if not candidates:
        return 0
    report = report if report is not None else SummaryReport()
    budget = budget or _Budget(backend, None)
    node_ids = {e.src for e in candidates} | {e.dst for e in candidates}
    nodes = store.get_nodes(node_ids)
    written = 0

    def send(batch: list[Edge]) -> None:
        nonlocal written
        items = []
        for index, edge in enumerate(batch):
            src, dst = nodes.get(edge.src), nodes.get(edge.dst)
            if src is None or dst is None:
                continue
            items.append({
                "id": str(index),
                "relationship": edge.kind,
                "from": {"name": src.signature(), "does": src.summary or ""},
                "to": {"name": dst.signature(), "does": dst.summary or ""},
                "value": edge.detail or "",
            })
        if not items:
            return
        user = ("Describe what flows across each relationship. Use the id verbatim.\n\n"
                + json.dumps(items, indent=1)[:40000])
        data = backend.complete_json(EDGE_SYSTEM, user, _TEXT_SCHEMA,
                                     max_tokens=min(8000, 120 * len(items) + 500))
        for entry in data.get("summaries", []):
            try:
                edge = batch[int(entry.get("id", -1))]
            except (ValueError, IndexError):
                continue
            summary = (entry.get("summary") or "").strip()
            if not summary or len(summary) > MAX_SUMMARY_CHARS:
                continue
            store.set_edge_summary(edge.src, edge.dst, edge.kind, summary, source="llm")
            written += 1

    run_batches(candidates, batch_size, send, report, budget, "edges",
                progress or (lambda message: None), commit=store.commit)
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


def pending_rollups(store: GraphStore, levels: Iterable[str],
                    include_documented: bool = False) -> dict[str, list[Node]]:
    from .rollup import pending_rollups as pending

    return pending(store, tuple(levels), include_documented)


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
    "SummaryReport", "summarize_repository", "summarize_edges", "run_batches",
    "apply_docstring_summaries", "store_agent_summary", "estimate_cost", "estimate_plan",
    "pending_rollups", "build_code_skeleton", "extract_source", "LEVELS", "LOWCONF",
    "KEPT_OUTLINE", "symbols_pending",
]
