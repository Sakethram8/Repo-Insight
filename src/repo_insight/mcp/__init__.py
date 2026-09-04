# mcp/__init__.py
"""MCP server: the code map, exposed to coding agents.

Tool descriptions are part of the product here — they are what teaches an agent
when to reach for the map instead of grepping. Each one says what the tool
answers and when it beats reading files.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Callable

from ..store import StoreError
from . import service as impl
from .service import RepoInsightService

logger = logging.getLogger(__name__)

_STR = {"type": "string"}
_INT = {"type": "integer"}
_BOOL = {"type": "boolean"}


def _schema(properties: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": properties, "required": required or []}


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "search_code",
        "description": (
            "Find code by meaning or by name. Hybrid semantic + keyword search over "
            "every function and class, returning one-line summaries of what each "
            "does. Start here when you know what you want but not where it lives — "
            "it beats grep for questions like 'where are sessions validated'."
        ),
        "input_schema": _schema({
            "query": {**_STR, "description": "natural language or an identifier"},
            "limit": {**_INT, "description": "max results (default 10)"},
            "kind": {**_STR, "enum": ["function", "class", "module"],
                     "description": "restrict to one node kind"},
            "include_tests": {**_BOOL, "description": "include test code (default false)"},
        }, ["query"]),
        "handler": impl.search_code,
    },
    {
        "name": "get_node",
        "description": (
            "Everything the map knows about one function or class: signature, "
            "summary, location, and every relationship in and out — who calls it, "
            "what it reads, what it returns, what it raises — each with a short "
            "description of what flows across that relationship. Read this before "
            "opening the file."
        ),
        "input_schema": _schema({
            "fqn": {**_STR, "description": "fully qualified name, or a bare name to resolve"},
            "include_edges": {**_BOOL, "description": "include relationships (default true)"},
        }, ["fqn"]),
        "handler": impl.get_node,
    },
    {
        "name": "get_source",
        "description": "The source text of one function or class, by name — no need to know the file or line numbers.",
        "input_schema": _schema({"fqn": _STR}, ["fqn"]),
        "handler": impl.get_source,
    },
    {
        "name": "who_calls",
        "description": (
            "Everything that transitively reaches this function, with the call chain "
            "for each hit. This is the blast radius: what could break if you change "
            "its behaviour or signature."
        ),
        "input_schema": _schema({
            "fqn": _STR,
            "depth": {**_INT, "description": "how many hops upstream (default 2)"},
            "limit": _INT,
        }, ["fqn"]),
        "handler": impl.who_calls,
    },
    {
        "name": "what_it_calls",
        "description": (
            "Everything this function transitively depends on, with call chains. Use "
            "it to understand what a function actually does before reading it, or to "
            "find where the real work happens beneath a thin entry point."
        ),
        "input_schema": _schema({
            "fqn": _STR,
            "depth": {**_INT, "description": "how many hops downstream (default 2)"},
            "limit": _INT,
        }, ["fqn"]),
        "handler": impl.what_it_calls,
    },
    {
        "name": "data_flow",
        "description": (
            "The value story for one function: which module-level values it reads and "
            "writes, which types flow in through parameters, what it returns, what it "
            "raises, and who consumes its output. Answers 'where does this data come "
            "from and where does it go', which a call graph alone cannot."
        ),
        "input_schema": _schema({"fqn": _STR}, ["fqn"]),
        "handler": impl.data_flow,
    },
    {
        "name": "path_between",
        "description": (
            "The shortest chain of calls and data flow connecting two symbols, step by "
            "step. Use it to answer 'how does the request reach the database' or to "
            "check whether two parts of the system are connected at all."
        ),
        "input_schema": _schema({
            "source": _STR, "target": _STR,
            "max_depth": {**_INT, "description": "max hops (default 8)"},
        }, ["source", "target"]),
        "handler": impl.path_between,
    },
    {
        "name": "module_map",
        "description": (
            "Architecture view. With no argument: every module with its summary plus "
            "the dependency edges between them. With a module name: its classes, "
            "functions and what it imports. Use it to orient in an unfamiliar repo."
        ),
        "input_schema": _schema({
            "module": {**_STR, "description": "module FQN, omit for the whole repo"},
            "limit": _INT,
        }),
        "handler": impl.module_map,
    },
    {
        "name": "explain_change",
        "description": (
            "A pre-edit briefing for one function: what it does, what data it touches, "
            "what breaks if it changes, which tests cover it, and a risk assessment. "
            "Call this before editing anything you did not write."
        ),
        "input_schema": _schema({
            "fqn": _STR,
            "depth": {**_INT, "description": "blast radius depth (default 2)"},
        }, ["fqn"]),
        "handler": impl.explain_change,
    },
    {
        "name": "find_tests",
        "description": "Which tests exercise this function, directly or transitively, with the path from test to target.",
        "input_schema": _schema({"fqn": _STR, "depth": _INT}, ["fqn"]),
        "handler": impl.find_tests,
    },
    {
        "name": "diff_impact",
        "description": (
            "Read the current diff and report what it touches. Precise to changed line "
            "ranges, so only the functions you actually edited are implicated, plus "
            "everything downstream of them and the tests that cover it. With no ref it "
            "uses the working tree; pass a commit or a range for review."
        ),
        "input_schema": _schema({
            "ref": {**_STR, "description": "commit, range like main..HEAD, or omit for working tree"},
            "depth": _INT,
        }),
        "handler": impl.diff_impact_tool,
    },
    {
        "name": "index_status",
        "description": "What is indexed: files, nodes, edges by kind, how many have summaries, and whether semantic search is available.",
        "input_schema": _schema({}),
        "handler": impl.index_status,
    },
    {
        "name": "reindex",
        "description": (
            "Refresh the map after code changes. Incremental by default — unchanged "
            "files are skipped and existing summaries are kept. Call it after making "
            "edits so later queries reflect them."
        ),
        "input_schema": _schema({
            "rebuild": {**_BOOL, "description": "discard and rebuild from scratch"},
        }),
        "handler": impl.reindex,
    },
    {
        "name": "store_summary",
        "description": (
            "Write back what you learnt. After reading a function whose summary is "
            "missing or wrong, record a one-line description of what it does; it is "
            "cached in the map for every future session and shows up in search."
        ),
        "input_schema": _schema({
            "fqn": _STR,
            "summary": {**_STR, "description": "one sentence, concrete, under 18 words"},
        }, ["fqn", "summary"]),
        "handler": impl.store_summary,
    },
]

_HANDLERS: dict[str, Callable[..., dict]] = {
    tool["name"]: tool["handler"] for tool in TOOL_DEFINITIONS
}


def dispatch(name: str, arguments: dict, service: RepoInsightService) -> dict:
    """Run one tool by name. Errors come back as data, never as exceptions."""
    handler = _HANDLERS.get(name)
    if handler is None:
        return {"error": f"unknown tool: {name}",
                "available": sorted(_HANDLERS)}
    try:
        return handler(service, **(arguments or {}))
    except StoreError as exc:
        return {"error": str(exc)}
    except TypeError as exc:
        return {"error": f"bad arguments for {name}: {exc}"}
    except Exception as exc:  # a tool failure must not kill the session
        logger.exception("tool %s failed", name)
        return {"error": f"{type(exc).__name__}: {exc}"}


def public_tool_definitions() -> list[dict]:
    """Tool definitions without the internal handler references."""
    return [{k: v for k, v in tool.items() if k != "handler"} for tool in TOOL_DEFINITIONS]


# ---------------------------------------------------------------------------
# MCP transport
# ---------------------------------------------------------------------------


def create_server(repo_root: str | Path):
    from mcp.server import Server
    from mcp.types import TextContent, Tool

    service = RepoInsightService(repo_root)
    app = Server("repo-insight")

    @app.list_tools()
    async def list_tools() -> list[Tool]:
        return [
            Tool(name=tool["name"], description=tool["description"],
                 inputSchema=tool["input_schema"])
            for tool in TOOL_DEFINITIONS
        ]

    @app.call_tool()
    async def call_tool(name: str, arguments: dict) -> list[TextContent]:
        result = dispatch(name, arguments, service)
        return [TextContent(type="text", text=json.dumps(result, indent=1, default=str))]

    return app


def serve(repo_root: str | Path) -> None:
    """Run the MCP server over stdio."""
    import asyncio

    from mcp.server.stdio import stdio_server

    app = create_server(repo_root)

    async def _run() -> None:
        async with stdio_server() as (read_stream, write_stream):
            await app.run(read_stream, write_stream, app.create_initialization_options())

    asyncio.run(_run())


def main() -> None:
    parser = argparse.ArgumentParser(description="Repo-Insight MCP server")
    parser.add_argument("--repo", default=os.getenv("REPO_INSIGHT_REPO", "."),
                        help="repository to serve (default: current directory)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    serve(args.repo)


__all__ = ["TOOL_DEFINITIONS", "dispatch", "create_server", "serve",
           "RepoInsightService", "public_tool_definitions"]
