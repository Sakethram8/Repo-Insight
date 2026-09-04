# cli.py
"""Command line interface.

    repo-insight index [path]        build or refresh the map
    repo-insight summarize [path]    write summaries with an LLM
    repo-insight search QUERY        hybrid search over the map
    repo-insight show FQN            one node, its summary and relationships
    repo-insight map [module]        architecture overview
    repo-insight flow FQN            what data moves in and out
    repo-insight impact [ref]        what the current diff puts at risk
    repo-insight ui [path]           build and open the interactive map
    repo-insight serve [path]        run the MCP server over stdio
    repo-insight status [path]       what is indexed
    repo-insight install-mcp         print MCP config for your coding agent
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import webbrowser
from pathlib import Path
from typing import Optional

from .git_impact import GitError, diff_impact
from .graph import CodeGraph
from .indexer import index_repository
from .mcp import RepoInsightService, dispatch
from .search import Searcher
from .store import GraphStore, StoreError, store_path
from .summarize import estimate_cost, summarize_repository
from .summarize.llm import DEFAULT_ANTHROPIC_MODEL, get_summary_backend

_COLOR = sys.stdout.isatty() and os.getenv("NO_COLOR") is None


def _c(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _COLOR else text


def bold(t: str) -> str:  return _c(t, "1")
def dim(t: str) -> str:   return _c(t, "2")
def cyan(t: str) -> str:  return _c(t, "36")
def green(t: str) -> str: return _c(t, "32")
def yellow(t: str) -> str: return _c(t, "33")


def _progress(message: str) -> None:
    print(dim(f"  · {message}"), file=sys.stderr)


def _repo(args: argparse.Namespace) -> Path:
    """The repository to act on: -C wins, else a positional path, else cwd."""
    explicit = getattr(args, "repo_option", None)
    if explicit:
        return Path(explicit)
    return Path(getattr(args, "path", None) or ".")


def _open_store(path: str | Path) -> GraphStore:
    try:
        return GraphStore.open_existing(path)
    except StoreError as exc:
        print(f"{yellow('!')} {exc}", file=sys.stderr)
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def cmd_index(args: argparse.Namespace) -> int:
    root = _repo(args).resolve()
    print(bold(f"Indexing {root}"))
    store = GraphStore.open(root)
    report = index_repository(root, store, rebuild=args.rebuild, progress=_progress)
    print(green("✓ ") + report.summary_line())

    if report.edge_kinds:
        parts = [f"{kind} {count}" for kind, count in sorted(report.edge_kinds.items())]
        print(dim("  edges: " + ", ".join(parts)))
    if report.parse_errors:
        print(yellow(f"  {len(report.parse_errors)} files could not be parsed"))

    if not args.no_embed:
        searcher = Searcher(store)
        count = searcher.embed_missing(progress=_progress)
        if count:
            print(green("✓ ") + f"embedded {count} nodes ({searcher.backend.name})")
        else:
            print(dim("  semantic search unavailable — install 'repo-insight[embed]' "
                      "or set REPO_INSIGHT_EMBED_URL; keyword search still works"))

    if args.summarize:
        args.limit = args.limit
        _run_summarize(store, root, args)

    store.close()
    return 0


def _run_summarize(store: GraphStore, root: Path, args: argparse.Namespace) -> None:
    model = args.model or os.getenv("REPO_INSIGHT_SUMMARY_MODEL") or DEFAULT_ANTHROPIC_MODEL
    rewrite = getattr(args, "rewrite_docstrings", False)
    estimate = estimate_cost(store, root, model, limit=args.limit,
                             include_documented=rewrite)
    if estimate["pending_nodes"] == 0:
        print(dim("  all summaries are current"))
        return

    cost = estimate["estimated_cost_usd"]
    price = f", about ${cost:.2f}" if cost else ""
    print(f"  {estimate['pending_nodes']} nodes need summaries "
          f"(~{estimate['estimated_input_tokens']:,} input tokens{price} with {model})")

    if getattr(args, "dry_run", False):
        print(dim("  dry run — nothing sent"))
        return

    backend = get_summary_backend(model=args.model)
    if backend is None:
        print(yellow("  no LLM backend configured."))
        print(dim("    Anthropic:  export ANTHROPIC_API_KEY=...   (model: "
                  f"{DEFAULT_ANTHROPIC_MODEL}; cheaper: --model claude-haiku-4-5)"))
        print(dim("    Local:      export REPO_INSIGHT_SUMMARY_URL=http://localhost:11434/v1 "
                  "REPO_INSIGHT_SUMMARY_MODEL=qwen2.5-coder"))
        return

    report = summarize_repository(store, root, backend, limit=args.limit,
                                  include_edges=not getattr(args, "no_edges", False),
                                  include_documented=rewrite, progress=_progress)
    print(green("✓ ") + report.summary_line())
    for error in report.errors[:3]:
        print(yellow(f"  ! {error}"))


def cmd_summarize(args: argparse.Namespace) -> int:
    root = _repo(args).resolve()
    store = _open_store(root)
    _run_summarize(store, root, args)
    store.close()
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    store = _open_store(_repo(args))
    searcher = Searcher(store)
    hits = searcher.search(args.query, k=args.limit, kind=args.kind,
                           include_tests=args.include_tests)
    if not hits:
        print("no matches")
        return 1
    if searcher.matrix is None:
        print(dim("(keyword search only — no embeddings in this index)\n"))
    for hit in hits:
        node = hit.node
        print(f"{cyan(node.id)}  {dim(node.signature())}")
        if node.summary:
            print(f"   {node.summary}")
        print(dim(f"   {node.file_path}:{node.start_line} · {hit.why()}"
                  + (f" · {node.fan_in} callers" if node.fan_in else "")))
    store.close()
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    service = RepoInsightService(_repo(args))
    if args.source:
        result = dispatch("get_source", {"fqn": args.fqn}, service)
        if "error" in result:
            print(yellow(result["error"]))
            return 1
        print(result["source"])
        return 0

    result = dispatch("get_node", {"fqn": args.fqn}, service)
    if "error" in result:
        print(yellow(result["error"]))
        for candidate in result.get("did_you_mean", []):
            print(dim(f"   did you mean: {candidate}"))
        return 1

    print(bold(result["fqn"]))
    print(f"  {result['signature']}   {dim(result['file'])}")
    if result.get("summary"):
        print(f"  {result['summary']} {dim('(' + (result.get('summary_source') or '') + ')')}")
    print(dim(f"  {result['callers']} callers · {result['callees']} callees"))

    for label, key, arrow in (("calls out", "outgoing", "→"), ("called by", "incoming", "←")):
        entries = [e for e in (result.get(key) or []) if e["kind"] != "CONTAINS"]
        if not entries:
            continue
        print(f"\n  {bold(label)}")
        for entry in entries[:15]:
            other = entry.get("to") or entry.get("from")
            detail = f" [{entry['value']}]" if entry.get("value") else ""
            flows = f"  {dim(entry['what_flows'])}" if entry.get("what_flows") else ""
            external = dim(" (external)") if entry.get("external") else ""
            print(f"    {entry['kind']:8} {arrow} {other}{detail}{external}{flows}")
    return 0


def cmd_flow(args: argparse.Namespace) -> int:
    service = RepoInsightService(_repo(args))
    result = dispatch("data_flow", {"fqn": args.fqn}, service)
    if "error" in result:
        print(yellow(result["error"]))
        return 1
    print(bold(result["fqn"]))
    if result.get("summary"):
        print(f"  {result['summary']}")
    for label in ("accepts", "reads", "mutates", "returns", "raises"):
        entries = result.get(label) or []
        for entry in entries:
            value = f" [{entry['value']}]" if entry.get("value") else ""
            flows = f"  {dim(entry['summary'])}" if entry.get("summary") else ""
            print(f"  {label:8} {entry['target']}{value}{flows}")
    consumers = result.get("consumed_by") or []
    for entry in consumers[:10]:
        print(f"  {'used by':8} {entry['caller']}")
    return 0


def cmd_map(args: argparse.Namespace) -> int:
    service = RepoInsightService(_repo(args))
    result = dispatch("module_map", {"module": args.module} if args.module else {}, service)
    if "error" in result:
        print(yellow(result["error"]))
        return 1

    if args.module:
        print(bold(result["module"]))
        if result.get("summary"):
            print(f"  {result['summary']}")
        for cls in result.get("classes", []):
            print(f"  {cyan('class')} {cls['name']}   {dim(cls.get('summary') or '')}")
        for func in result.get("functions", []):
            print(f"  {green('def')}   {func['signature']}   {dim(func.get('summary') or '')}")
        return 0

    print(bold(f"{result['module_count']} modules"))
    for module in result["modules"][:40]:
        print(f"  {cyan(module['module'])}   {dim(module.get('summary') or '')}")
    print(bold("\ndependencies"))
    for dep in result["dependencies"][:25]:
        print(f"  {dep['source']} → {dep['target']}  {dim('×' + str(dep['weight']))}")
    return 0


def cmd_impact(args: argparse.Namespace) -> int:
    root = _repo(args)
    store = _open_store(root)
    try:
        result = diff_impact(store, root, args.ref, depth=args.depth)
    except GitError as exc:
        print(yellow(str(exc)))
        return 1

    print(bold(f"diff: {result['ref']}"))
    if not result["changed"]:
        print(dim("  " + result.get("note", "nothing changed")))
        return 0
    for entry in result["changed"]:
        print(f"  {cyan(entry['fqn'])}  {dim('lines ' + ', '.join(entry['changed_lines']))}")
        if entry.get("summary"):
            print(f"     {entry['summary']}")
    print(bold(f"\n{result['at_risk_count']} symbols downstream"))
    for entry in result["at_risk"][:20]:
        marker = yellow(" [test]") if entry.get("is_test") else ""
        print(f"  {entry['fqn']}{marker}  {dim(entry['path'])}")
    store.close()
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    store = _open_store(_repo(args))
    stats = store.stats()
    searcher = Searcher(store)
    print(bold(str(stats["repo_root"])))
    print(f"  files      {stats['files']}  {dim(str(stats['languages']))}")
    print(f"  nodes      {stats['nodes']}  {dim(str(stats['node_kinds']))}")
    print(f"  edges      {stats['edges']}")
    for kind, count in sorted(stats["edge_kinds"].items(), key=lambda kv: -kv[1]):
        print(dim(f"      {kind:10} {count}"))
    print(f"  summaries  {stats['summarized']} nodes, {stats['summarized_edges']} edges"
          + (dim(f"  ({stats['summary_model']})") if stats.get("summary_model") else ""))
    print(f"  vectors    {len(searcher.ids)}"
          + (dim(f"  ({stats['embed_model']})") if stats.get("embed_model") else dim("  (none)")))
    print(dim(f"  store      {stats['db_path']}  {stats['db_size_bytes'] / 1e6:.1f} MB"))
    store.close()
    return 0


def cmd_ui(args: argparse.Namespace) -> int:
    from .viewer import build_viewer

    root = _repo(args).resolve()
    store = _open_store(root)
    output = Path(args.out) if args.out else store_path(root).parent / "map.html"
    build_viewer(store, output, max_nodes=args.max_nodes, repo_name=root.name)
    store.close()
    print(green("✓ ") + f"map written to {output}")
    if not args.no_open:
        webbrowser.open(output.resolve().as_uri())
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from .mcp import serve

    root = _repo(args)
    if not store_path(root).exists():
        print(yellow(f"! no index at {root} — run: repo-insight index {root}"), file=sys.stderr)
        return 1
    serve(root)
    return 0


def cmd_install_mcp(args: argparse.Namespace) -> int:
    root = _repo(args).resolve()
    executable = sys.executable
    config = {
        "mcpServers": {
            "repo-insight": {
                "command": executable,
                "args": ["-m", "repo_insight.mcp", "--repo", str(root)],
            }
        }
    }
    print(bold("MCP configuration"))
    print(json.dumps(config, indent=2))
    print(dim("\nClaude Code:  save as .mcp.json in your project root"))
    print(dim("Codex:        add to ~/.codex/config.toml as an MCP server entry"))
    print(dim("Any client:   command above speaks MCP over stdio"))
    return 0


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="repo-insight",
        description="A summarized graph map of a codebase, for humans and coding agents.",
    )
    parser.add_argument("-C", "--path", dest="repo_option", metavar="PATH",
                        help="repository to act on (default: current directory)")
    subparsers = parser.add_subparsers(dest="command")

    def add(name: str, help_text: str, func) -> argparse.ArgumentParser:
        sub = subparsers.add_parser(name, help=help_text)
        sub.add_argument("path", nargs="?", default=".", help="repository path")
        sub.set_defaults(func=func)
        return sub

    index_parser = add("index", "build or refresh the map", cmd_index)
    index_parser.add_argument("--rebuild", action="store_true", help="discard and rebuild")
    index_parser.add_argument("--no-embed", action="store_true", help="skip embeddings")
    index_parser.add_argument("--summarize", action="store_true", help="run the LLM pass too")
    index_parser.add_argument("--model", help="summary model")
    index_parser.add_argument("--limit", type=int, help="max nodes to summarize")

    summarize_parser = add("summarize", "write summaries with an LLM", cmd_summarize)
    summarize_parser.add_argument("--model", help=f"default {DEFAULT_ANTHROPIC_MODEL}")
    summarize_parser.add_argument("--limit", type=int, help="max nodes")
    summarize_parser.add_argument("--dry-run", action="store_true", help="estimate cost only")
    summarize_parser.add_argument("--no-edges", action="store_true", help="skip edge summaries")
    summarize_parser.add_argument("--rewrite-docstrings", action="store_true",
                                  help="also re-summarize nodes whose summary came from a docstring")

    search_parser = subparsers.add_parser("search", help="hybrid search over the map")
    search_parser.add_argument("query")
    search_parser.add_argument("-k", "--limit", type=int, default=10)
    search_parser.add_argument("--kind", choices=["function", "class", "module"])
    search_parser.add_argument("--include-tests", action="store_true")
    search_parser.set_defaults(func=cmd_search)

    show_parser = subparsers.add_parser("show", help="one node in detail")
    show_parser.add_argument("fqn")
    show_parser.add_argument("--source", action="store_true", help="print the code instead")
    show_parser.set_defaults(func=cmd_show)

    flow_parser = subparsers.add_parser("flow", help="what data moves in and out")
    flow_parser.add_argument("fqn")
    flow_parser.set_defaults(func=cmd_flow)

    map_parser = subparsers.add_parser("map", help="architecture overview")
    map_parser.add_argument("module", nargs="?", help="module FQN; omit for the whole repo")
    map_parser.set_defaults(func=cmd_map)

    impact_parser = subparsers.add_parser("impact", help="what the current diff risks")
    impact_parser.add_argument("ref", nargs="?", help="commit or range; default working tree")
    impact_parser.add_argument("--depth", type=int, default=3)
    impact_parser.set_defaults(func=cmd_impact)

    add("status", "what is indexed", cmd_status)

    ui_parser = add("ui", "build and open the interactive map", cmd_ui)
    ui_parser.add_argument("--out", help="output HTML path")
    ui_parser.add_argument("--max-nodes", type=int, default=2500)
    ui_parser.add_argument("--no-open", action="store_true")

    add("serve", "run the MCP server over stdio", cmd_serve)
    add("install-mcp", "print MCP config for your coding agent", cmd_install_mcp)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 0
    try:
        return args.func(args)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
