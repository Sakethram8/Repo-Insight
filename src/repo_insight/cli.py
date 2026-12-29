# cli.py
"""Command line interface.

    repo-insight init [path]         set up: index, register with agents, choose summaries
    repo-insight doctor [path]       what is working, what isn't, and how to fix it
    repo-insight index [path]        build or refresh the map
    repo-insight observe -- CMD      run your tests and record which functions call which
    repo-insight trace -- CMD        profile a failing test with neighbours to rank suspects
    repo-insight summarize [path]    write summaries with a model you choose
    repo-insight config get|set      read or change settings
    repo-insight search QUERY        hybrid search over the map
    repo-insight show FQN            one node, its summary and relationships
    repo-insight start               entry points, shared code, and what nothing reaches
    repo-insight locate ISSUE        an issue in plain words → where to start, with routes
    repo-insight walk FQN            what happens from a function, as a story
    repo-insight browse [path]       walk the map: repo → folders → modules → symbols
    repo-insight map [module]        architecture overview
    repo-insight flow FQN            what data moves in and out, step by step
    repo-insight impact [ref]        what the current diff puts at risk
    repo-insight test --diff         the tests your change can affect, best first
    repo-insight ui [path]           build and open the interactive map
    repo-insight serve [path]        run the MCP server over stdio
    repo-insight status [path]       what is indexed
    repo-insight connect [path]      register the MCP server with your coding agents
    repo-insight install-mcp         print MCP config for any other client
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import webbrowser
from pathlib import Path
from typing import Optional

from .git_impact import GitError, diff_impact
from .graph import CodeGraph
from .indexer import index_repository
from .mcp import RepoInsightService, dispatch
from .search import Searcher
from .store import GraphStore, StoreError, legacy_store_path, store_path
from .summarize import LEVELS, estimate_plan, summarize_repository
from .summarize.llm import DEFAULT_ANTHROPIC_MODEL
from .summarize.modes import MODES, PROVIDERS, build_backend, load_settings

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


def cmd_init(args: argparse.Namespace) -> int:
    from .init import run_init

    return run_init(_repo(args).resolve(), yes=args.yes, agents=args.agents,
                    summaries=args.summaries, model=args.model, rebuild=args.rebuild,
                    embed=args.embed, hooks=True if args.with_hooks else None,
                    briefing=False if args.no_briefing else None,
                    portable=True if args.portable else None,
                    progress=_progress)


def cmd_doctor(args: argparse.Namespace) -> int:
    from .init import diagnose

    root = _repo(args).resolve()
    print(bold(str(root)))
    problems = 0
    for check in diagnose(root):
        mark = green("✓") if check.ok else yellow("!")
        print(f"  {mark} {check.title:16} {check.detail}")
        if check.fix and not check.ok:
            print(dim(f"      fix: {check.fix}"))
        elif check.fix:
            print(dim(f"      {check.fix}"))
        problems += not check.ok
    print(("\n  " + green("all good")) if not problems else
          f"\n  {yellow(str(problems))} to look at")
    return 1 if problems else 0


def cmd_observe(args: argparse.Namespace) -> int:
    from .observe import observe

    raw = list(args.command or [])
    if raw and raw[0] == "--":
        raw = raw[1:]
    command = raw
    if not command:
        print("usage: repo-insight observe [--merge | --replace] -- <command that runs your tests>",
              file=sys.stderr)
        return 2
    root = _repo(args).resolve()
    store = _open_store(root)
    try:
        print(bold(f"Running {' '.join(command)}") + dim("  (every Python process profiled)"))
        report = observe(store, command, merge=getattr(args, "merge", False),
                         replace=getattr(args, "replace", False))
    finally:
        store.close()
    if report.returncode:
        print(yellow(f"! the command exited with {report.returncode}; calls it made are kept"))
    for note in report.notes:
        print(yellow("! " + note))
    if report.calls_stored:
        extra = (f" ({report.total_stored} total in map)"
                 if report.merged and report.total_stored != report.calls_stored else "")
        print(green("✓ ") + f"{report.calls_stored} calls between functions recorded from "
              f"{report.processes} processes{extra}; {report.new_links} are not visible in the code")
    return 0 if report.calls_stored else 1


def cmd_trace(args: argparse.Namespace) -> int:
    from .trace import trace

    command = [part for part in args.command if part != "--"] if args.command else []
    if not command:
        print("usage: repo-insight trace [--issue TEXT | --issue-file FILE] -- <test command>",
              file=sys.stderr)
        return 2
    issue = args.issue
    if args.issue_file:
        issue = Path(args.issue_file).read_text(encoding="utf-8")
    root = _repo(args).resolve()
    store = _open_store(root)
    try:
        print(bold(f"Running {' '.join(command)}") + dim("  (every test profiled on its own)"))
        report = trace(store, command, issue=issue)
    finally:
        store.close()
    for note in report.notes:
        print(yellow("! " + note))
    if not report.suspects:
        return 1
    print(bold(f"\n{report.tests} tests, {len(report.failing)} failing. Where the failure most likely is:"))
    for i, s in enumerate(report.suspects, 1):
        source = (f"issue #{s.text_rank}, " if s.text_rank else "") + \
                 f"ran in {s.failing_ran}/{len(report.failing)} failing, {s.passing_ran} passing"
        print(f"  {i:2}. {cyan(s.id)}  {dim(s.file)}")
        print(f"      {dim(source)}" + (f"  {s.summary[:100]}" if s.summary else ""))
    return 0


def cmd_index(args: argparse.Namespace) -> int:
    root = _repo(args).resolve()
    print(bold(f"Indexing {root}"))
    store = GraphStore.open(root)
    report = index_repository(root, store, rebuild=args.rebuild, progress=_progress)
    print(green("✓ ") + report.summary_line())
    print(dim(f"  map kept outside the repository, at {store.db_path}"))
    old = legacy_store_path(root)
    if old:
        print(yellow(f"! an old map is still inside the repository, at {old}. It is no longer "
                     f"read; delete it with: rm {old}"))

    if report.edge_kinds:
        parts = [f"{kind} {count}" for kind, count in sorted(report.edge_kinds.items())]
        print(dim("  edges: " + ", ".join(parts)))
    if report.parse_errors:
        print(yellow(f"  {len(report.parse_errors)} files could not be parsed"))
    for lang, count in sorted(report.missing_languages.items()):
        noun = "file" if count == 1 else "files"
        print(yellow(f"  ! {count} {lang} {noun} skipped (tree-sitter grammar not installed)"))
    if report.lost_definitions:
        print(yellow(f"  {len(report.lost_definitions)} definitions share an id with another and "
                     f"are missing from the map, e.g. {report.lost_definitions[0]}"))

    from .search import embedding_mode
    mode = embedding_mode(store, root)
    if args.embed or (not args.no_embed and mode == "all"):
        searcher = Searcher(store)
        count = searcher.embed_missing(progress=_progress)
        if count:
            print(green("✓ ") + f"embedded {count} nodes ({searcher.backend.name})")
        elif searcher.backend is not None:
            print(dim(f"  embeddings up to date ({searcher.backend.name})"))
        else:
            print(dim("  search by meaning unavailable — install 'repo-insight-mcp[embed]' "
                      "or set REPO_INSIGHT_EMBED_URL; keyword search still works"))
    elif mode == "auto":
        print(dim("  search by meaning: functions are embedded as questions need them "
                  "(--embed does all of them now)"))
    else:
        print(dim("  search by meaning is off (embeddings.enabled = false); "
                  "search uses names, words and the call graph"))

    if args.summarize:
        _run_summarize(store, root, args)

    store.close()
    return 0


# Model requests in flight at once for a hosted API. A local model runs one.
API_WORKERS = 4


def _run_summarize(store: GraphStore, root: Path, args: argparse.Namespace) -> int:
    levels = tuple(args.levels.split(",")) if getattr(args, "levels", None) else LEVELS
    unknown = set(levels) - set(LEVELS)
    if unknown:
        print(yellow(f"! unknown level(s): {', '.join(sorted(unknown))} (choose {', '.join(LEVELS)})"))
        return 2
    if getattr(args, "no_edges", False):
        levels = tuple(level for level in levels if level != "edges")

    settings = load_settings(root, mode=args.mode, provider=getattr(args, "provider", None),
                             model=args.model, max_cost_usd=getattr(args, "max_cost", None))
    rewrite = getattr(args, "rewrite_docstrings", False)
    lowconf = getattr(args, "retry_lowconf", False)
    model = settings.effective_model
    if settings.mode == "agent":
        levels = tuple(level for level in levels if level != "edges")   # agents write nodes only
    plan = estimate_plan(store, root, model, limit=args.limit, include_documented=rewrite,
                         include_lowconf=lowconf, levels=levels,
                         include_tests=getattr(args, "include_tests", False))

    if plan["items"] == 0:
        print(dim("  all summaries are current"))
        return 0
    _print_plan(plan, "your coding agent" if settings.mode == "agent" else None)

    if getattr(args, "dry_run", False):
        print(dim("  dry run — nothing sent"))
        return 0
    if settings.mode == "agent":
        return _agent_mode_guidance(root)
    if settings.mode == "local":
        return _run_local(store, root, args, settings, levels, plan)

    backend, problem = build_backend(settings)
    if backend is None:
        if settings.mode is None:
            print(yellow("  no summary mode chosen, so nothing was sent."))
            print(dim("    --mode api     a hosted model (default provider anthropic, model "
                      f"{DEFAULT_ANTHROPIC_MODEL}; e.g. --model claude-haiku-5-5)"))
            print(dim("    --mode local   a model server on this machine (summaries.local.url)"))
            print(dim("    --mode off     docstrings and generated outlines only"))
            print(dim("    save a choice: repo-insight config set summaries.mode api"))
            return 0
        print(yellow(f"  {problem}"))
        return 0 if settings.mode == "off" else 1

    cost = plan["estimated_cost_usd"]
    if cost is not None and cost > settings.max_cost_usd:
        print(yellow(f"  estimated ${cost:.2f} is over the ${settings.max_cost_usd:.2f} cap — "
                     "nothing sent."))
        print(dim("    raise it with --max-cost, or set summaries.max_cost_usd; narrow the run "
                  "with --limit or --levels"))
        return 1
    if cost is None:
        print(dim(f"  no price known for {backend.model}; the cost cap can't be checked"))

    report = summarize_repository(store, root, backend, limit=args.limit,
                                  include_edges="edges" in levels, include_documented=rewrite,
                                  include_lowconf=lowconf, levels=levels,
                                  max_cost_usd=settings.max_cost_usd, progress=_progress,
                                  include_tests=getattr(args, "include_tests", False),
                                  workers=API_WORKERS)
    print(green("✓ ") + report.summary_line())
    if report.stopped:
        print(yellow(f"  stopped early: {report.stopped}"))
    for error in report.errors[:3]:
        print(yellow(f"  ! {error}"))
    return 1 if report.stopped else 0


def _run_local(store: GraphStore, root: Path, args: argparse.Namespace, settings, levels,
               plan: dict) -> int:
    """A model on this machine: pick one that fits, load it, measure it, then run.

    A GPU the runtime can see is not always one that can run the model. When the
    first real-sized request crashes it, the run carries on with the CPU, once.
    """
    from .compute import estimate_minutes
    from .summarize.llm import BackendError
    from .summarize.local import is_gpu_crash, local_backend, measure_rate, plan_local

    for attempt in ("first", "after a GPU crash"):
        try:
            local, problem = plan_local(settings, runtime=settings.runtime)
        except BackendError as exc:
            print(yellow(f"  {exc}"))
            return 1
        if local is None:
            print(yellow(f"  {problem}"))
            return 1

        print(f"  {local.detail}")
        size = f"{local.download_gb:.1f} GB to download" + (
            ", unless Ollama already has it" if "will be started" in local.detail else "")
        print(f"  model: {cyan(local.model)}"
              + (dim(f"  ({size})") if local.needs_download and local.download_gb else ""))
        if local.needs_download and not getattr(args, "yes", False) and not _confirm(
                f"  download {local.model}?"):
            print(dim("  nothing downloaded"))
            return 1

        try:
            with local_backend(local, settings, progress=_progress,
                               log_dir=store.db_path.parent / "logs") as backend:
                rate = measure_rate(backend)
                minutes = estimate_minutes(plan["input_tokens"], plan["output_tokens"], rate)
                print(f"  measured speed puts this run at about {bold(f'{minutes:.0f} minutes')}")
                if minutes > settings.max_minutes and not getattr(args, "yes", False):
                    print(yellow(f"  that is over the {settings.max_minutes:.0f}-minute limit — "
                                 "nothing written."))
                    print(dim("    run it anyway with --yes, narrow it with --levels or --limit, "
                              "or raise summaries.local.max_minutes"))
                    return 1
                report = summarize_repository(store, root, backend, limit=args.limit,
                                              include_edges="edges" in levels,
                                              include_documented=getattr(args, "rewrite_docstrings", False),
                                              include_lowconf=getattr(args, "retry_lowconf", False),
                                              levels=levels, progress=_progress,
                                              include_tests=getattr(args, "include_tests", False))
        except BackendError as exc:
            # Whether it was the probe or the fortieth batch: what was written so far
            # is kept, and the second pass picks up only what is still missing.
            if attempt == "first" and not local.cpu_only and is_gpu_crash(exc):
                _remember_gpu_off(settings, exc)
                continue
            print(yellow(f"  {exc}"))
            return 1
        print(green("✓ ") + report.summary_line())
        if attempt == "first" and not local.cpu_only and is_gpu_crash(report.stopped or ""):
            _remember_gpu_off(settings, report.stopped)   # part-way through: the rest goes to the CPU
            continue
        for error in report.errors[:3]:
            print(yellow(f"  ! {error}"))
        return 1 if report.stopped else 0
    return 1


def _remember_gpu_off(settings, error: Exception | str) -> None:
    """Carry on without the GPU, and write that down: crashing the driver again on
    every later run would help nobody."""
    from .config import ConfigError, set_value, user_config_path

    found = re.search(r'"message":\s*"([^"]+)"', str(error))
    reason = (found.group(1) if found else str(error)).strip()
    reason = re.sub(r",? ?check ollama server logs for details", "", reason)
    print(yellow(f"  the GPU could not run the model ({reason[:200]})"))
    settings.gpu = "off"
    path = user_config_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        set_value(path, "summaries.local.gpu", "off")
        print(f"  carrying on with the CPU, and remembering it: summaries.local.gpu = off in {path}")
        print(dim("    to try the GPU again: repo-insight config set --user summaries.local.gpu auto"))
    except (OSError, ConfigError) as exc:
        print(f"  carrying on with the CPU {dim(f'(could not save that: {exc})')}")


def _confirm(question: str) -> bool:
    if not sys.stdin.isatty():
        print(dim(f"{question} needs --yes when not run interactively"))
        return False
    try:
        return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")
    except (EOFError, KeyboardInterrupt):
        return False


def _agent_mode_guidance(root: Path) -> int:
    """In agent mode the agent does the writing, so say how to start it there."""
    from .agents import connectors
    from .config import load_config

    print(dim("  it spends its own tokens: roughly the estimate above."))
    saved = load_config(root).get("summaries.mode") == "agent"
    if not saved:
        print(yellow("  the MCP server only offers the summary tools when agent mode is saved:"))
        print(f"    repo-insight config set summaries.mode agent")
        print(dim("  then restart your agent's MCP server (in Claude Code: /mcp)."))

    registered = [c for c in connectors()
                  if any(c.registered(scope, root) for scope in c.scopes)]
    print(bold("\n  to start"))
    ask = ('ask your agent: "Use the repo-insight summary_work and submit_summaries tools to '
           'write the code map\'s summaries."')
    for connector in registered:
        if connector.id == "claude":
            print(f"    {connector.display_name:12} /mcp__repo-insight__summarize_repo")
        else:
            print(f"    {connector.display_name:12} {ask}")
    if not registered:
        print(f"    {ask}")
        print(dim("    (no agent has repo-insight registered yet: repo-insight connect)"))
    return 0 if saved else 1


def _print_plan(plan: dict, writer: Optional[str] = None) -> None:
    labels = {"symbols": "functions and classes", "edges": "relationships",
              "modules": "modules", "folders": "folders", "repo": "repository"}
    writer = writer or plan["model"] or "the chosen model"
    print(f"  to summarize with {writer}:")
    for level, info in plan["levels"].items():
        if not info["items"]:
            continue
        if level == "symbols":
            if info["summaries"]:
                print(f"    {info['summaries']:>6} {labels[level]}")
            if info["with_flow"]:
                print(f"    {info['with_flow']:>6} step lists")
            continue
        print(f"    {info['items']:>6} {labels[level]}")
    cost = plan["estimated_cost_usd"]
    money = f", about ${cost:.2f}" if cost is not None else ""
    print(dim(f"    ~{plan['input_tokens']:,} input / ~{plan['output_tokens']:,} output tokens{money}"
              " (thinking tokens not included)"))


def cmd_summarize(args: argparse.Namespace) -> int:
    root = _repo(args).resolve()
    store = _open_store(root)
    try:
        return _run_summarize(store, root, args)
    finally:
        store.close()


def cmd_config(args: argparse.Namespace) -> int:
    from .config import (ConfigError, load_config, project_config_path, set_value,
                         shared_config_path, shared_key_allowed, user_config_path)

    root = _repo(args).resolve()
    if args.action == "get":
        config = load_config(root)
        value = config.get(args.key) if args.key else config.data
        print(json.dumps(value, indent=2) if isinstance(value, dict) else
              ("" if value is None else value))
        return 0 if value is not None else 1
    if args.value is None:
        print(yellow("! set needs a value"), file=sys.stderr)
        return 2
    value: object = args.value
    if args.key in ("index.exclude", "server.allowed_roots"):
        value = [part.strip() for part in args.value.split(",") if part.strip()]
    else:
        for convert in (int, float):
            try:
                value = convert(args.value)
                break
            except ValueError:
                continue
        if args.value.lower() in ("true", "false"):
            value = args.value.lower() == "true"
    if getattr(args, "shared", False):
        if not shared_key_allowed(args.key, value):
            print(yellow(f"! the repository's shared file may not set {args.key} = {value!r}: "
                         "anyone cloning it would get that setting unasked. Set it for yourself instead "
                         "(drop --shared)."), file=sys.stderr)
            return 2
        target = shared_config_path(root)
    else:
        target = user_config_path() if args.user else project_config_path(root)
    try:
        set_value(target, args.key, value)
    except ConfigError as exc:
        print(yellow(f"! {exc}"), file=sys.stderr)
        return 2
    print(green("✓ ") + f"{args.key} = {value!r}  {dim(str(target))}")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    store = _open_store(_repo(args))
    searcher = Searcher(store)
    hits = searcher.search(args.query, k=args.limit, kind=args.kind,
                           include_tests=args.include_tests)
    if not hits:
        print("no matches")
        return 1
    if not searcher.by_meaning:
        print(dim("(keyword search only — no embedding model available, or embeddings.enabled = false)\n"))
    for hit in hits:
        node = hit.node
        print(f"{cyan(node.id)}  {dim(node.signature())}")
        if node.summary:
            print(f"   {node.summary}")
        print(dim(f"   {node.file_path}:{node.start_line} · {hit.why()}"
                  + (f" · {node.fan_in} callers" if node.fan_in else "")))
    store.close()
    return 0


def _meant(service: RepoInsightService, name: str) -> str:
    """A symbol written any way the MCP tools take it (`file.c::name`, `name()`, `file.py:12`), as its id."""
    from .mcp.workflow import _resolve_target
    return _resolve_target(service, name)[0] or name


def cmd_show(args: argparse.Namespace) -> int:
    service = RepoInsightService(_repo(args))
    args.fqn = _meant(service, args.fqn)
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


def _tool_error(result: dict) -> bool:
    if "error" not in result:
        return False
    print(yellow(result["error"]))
    for candidate in result.get("did_you_mean", []):
        print(dim(f"   did you mean: {candidate}"))
    if result.get("hint"):
        print(dim(f"   {result['hint']}"))
    return True


def cmd_start(args: argparse.Namespace) -> int:
    result = dispatch("start_here", {"per_kind": args.per_kind}, RepoInsightService(_repo(args)))
    if _tool_error(result):
        return 1
    print(bold("Where to start reading"))
    for kind, group in result["entry_points"].items():
        print(f"\n{cyan(kind)} " + dim(f"({group['count']})"))
        for item in group["top"]:
            print(f"  {item['fqn']}   " + dim(f"leads to {item['leads_to']}"))
            if item.get("why"):
                print(dim(f"      {item['why']}"))
            if item.get("summary"):
                print(f"      {item['summary']}")
    if result["shared"]:
        print(f"\n{cyan('shared')} {dim('(reached from several entry points)')}")
        for item in result["shared"]:
            print(f"  {item['fqn']}   " + dim(f"holds {item['holds']}"))
    unreached = result["unreached"]
    print(f"\n{cyan('unreached')} "
          + dim(f"{unreached['functions']} of {unreached['of']} functions and classes"))
    for item in unreached["largest"]:
        print(f"  {item['fqn']}   {dim(item['why'] or '')}")
    if result["exits"]:
        print(f"\n{cyan('exits')}  " + ", ".join(f"{k} {v}" for k, v in sorted(result["exits"].items())))
    return 0


def cmd_locate(args: argparse.Namespace) -> int:
    issue = " ".join(args.issue) if args.issue else sys.stdin.read()
    result = dispatch("locate", {"issue": issue, "limit": args.limit}, RepoInsightService(_repo(args)))
    if _tool_error(result):
        return 1
    for place in result["start_at"]:
        print(bold(place["fqn"]) + dim(f"   {place['file']}"))
        if place.get("you_are_here"):
            print(f"  {place['you_are_here']}")
        if place.get("summary"):
            print(dim(f"  {place['summary']}"))
    if result.get("also"):
        print(dim("also: " + ", ".join(result["also"])))
    return 0


def cmd_walk(args: argparse.Namespace) -> int:
    service = RepoInsightService(_repo(args))
    result = dispatch("walk", {"fqn": _meant(service, args.fqn), "depth": args.depth, "limit": args.limit}, service)
    if _tool_error(result):
        return 1
    if result.get("you_are_here"):
        print(dim(result["you_are_here"]))
    print(result["story"])
    if result.get("truncated"):
        print(dim("… more (--limit, --depth)"))
    return 0


def cmd_browse(args: argparse.Namespace) -> int:
    service = RepoInsightService(_repo(args))
    arguments = {"limit": args.limit}
    if args.target:
        arguments["path"] = args.target
    result = dispatch("browse", arguments, service)
    if "error" in result:
        print(yellow(result["error"]))
        for candidate in result.get("did_you_mean", []):
            print(dim(f"   did you mean: {candidate}"))
        return 1

    print(bold(result["breadcrumb"]) + (dim(f"   {result['file']}") if result.get("file") else ""))
    if result.get("summary"):
        print(f"  {result['summary']}")
    for kid in result["children"]:
        label = {"directory": cyan(kid["name"] + "/"), "module": cyan(kid["name"]),
                 "class": green("class ") + kid["name"]}.get(kid["kind"], kid.get("signature", kid["name"]))
        extras = []
        if kid.get("children"):
            extras.append(f"{kid['children']} items")
        if kid.get("callers"):
            extras.append(f"{kid['callers']} callers")
        print(f"  {label}   {dim(' · '.join(extras))}")
        if kid.get("summary"):
            print(dim(f"      {kid['summary']}"))
    if result.get("more_children"):
        print(dim(f"  … {result['more_children']} more (--limit)"))
    for label, key in (("depends on", "depends_on"), ("used by", "used_by")):
        links = result.get(key)
        if links:
            print(dim(f"  {label}: ") + ", ".join(
                link["name"] + (dim(f" ×{link['weight']}") if link.get("weight") else "")
                for link in links))
    return 0


def cmd_flow(args: argparse.Namespace) -> int:
    service = RepoInsightService(_repo(args))
    result = dispatch("data_flow", {"fqn": _meant(service, args.fqn)}, service)
    if "error" in result:
        print(yellow(result["error"]))
        return 1
    print(bold(result["fqn"]))
    if result.get("summary"):
        print(f"  {result['summary']}")

    logic = dispatch("logic_flow", {"fqn": result["fqn"]}, service)
    if "steps" in logic and logic["steps"]:
        if logic.get("flow"):
            print(f"  {dim(logic['flow'])}")
        print(bold("\n  steps") + dim("  (source order)"))
        for step in logic["steps"]:
            what = step.get("target") or ("return " + (step.get("returns") or "")).strip()
            when = []
            if step.get("guard"):
                when.append("if " + step["guard"])
            if step.get("handler"):
                when.append("on " + step["handler"])
            when.extend(c for c in step.get("context", []) if c not in ("handler",))
            if step.get("deferred"):
                when.append("deferred")
            marker = "await " if step.get("await") else ""
            print(f"  {step['seq']:>3} {step['kind']:13} {marker}{what}"
                  + (f"  {yellow('[' + '; '.join(when) + ']')}" if when else ""))
        print(bold("\n  data"))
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
    if not result["changed"] and not result["deleted"]:
        print(dim("  " + result.get("note", "nothing changed")))
        return 0
    for entry in result["changed"]:
        print(f"  {cyan(entry['fqn'])}  {dim('lines ' + ', '.join(entry['changed_lines']))}")
        if entry.get("summary"):
            print(f"     {entry['summary']}")
    for entry in result["deleted"]:
        users = entry["still_used_by"]
        print(f"  {cyan(entry['fqn'])}  {yellow('deleted')}  " + (
            yellow("still used by " + ", ".join(users[:5]) + (f" +{len(users) - 5} more" if len(users) > 5 else ""))
            if users else dim("nothing in the map uses it")))
    print(bold(f"\n{result['at_risk_count']} symbols downstream"))
    for entry in result["at_risk"][:20]:
        marker = yellow(" [test]") if entry.get("is_test") else ""
        print(f"  {entry['fqn']}{marker}  {dim(entry['path'])}")
    store.close()
    return 0


def cmd_test(args: argparse.Namespace) -> int:
    """The tests a change can affect: ids on stdout (one per line), the rest on stderr."""
    import shlex

    from .affected import GitError, run_command, run_tests, select_tests

    if not args.diff:
        print("usage: repo-insight test --diff [--base REF] [--depth N] [--run] [--json]", file=sys.stderr)
        return 2
    root = _repo(args).resolve()
    if not store_path(root).exists():
        print(yellow("! no map for this repository: run `repo-insight init` (or `repo-insight index`) "
                     "first"), file=sys.stderr)
        return 2
    store = GraphStore.open(root)
    try:
        if not args.no_refresh:                  # the map follows the working tree
            index_repository(root, store)
        service = RepoInsightService(root, store=store)
        try:
            selection = select_tests(service, base=args.base, depth=args.depth)
        except GitError as exc:
            print(yellow(f"! {exc}"), file=sys.stderr)
            return 2
    finally:
        store.close()
    command = run_command(root, selection.tests)
    if args.json:
        print(json.dumps({**selection.to_dict(), "command": command}, indent=1))
    else:
        for test in selection.tests:
            print(test.runnable)
        gone = f" and {len(selection.deleted)} deleted" if selection.deleted else ""
        print(dim(f"{len(selection.tests)} tests for {len(selection.changed)} changed{gone} definitions "
                  f"({selection.affected} callers within {args.depth} hops) since {args.base}"),
              file=sys.stderr)
        for note in selection.notes:
            print(dim("  " + note), file=sys.stderr)
    if not args.run or not selection.tests:
        return 0
    if command is None:
        print(yellow("! --run runs Python and Go tests; run these with your test runner"),
              file=sys.stderr)
        return 2
    print(dim("$ " + shlex.join(command)), file=sys.stderr)
    return run_tests(root, command)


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
    build_viewer(store, output, max_nodes=args.max_nodes, max_modules=args.max_modules,
                 repo_name=root.name)
    store.close()
    print(green("✓ ") + f"map written to {output}")
    if args.no_open:
        return 0
    # The map's folder is private and hidden, which a sandboxed browser (Ubuntu's
    # snap Firefox) cannot read from a file:// link, so it is served instead: this
    # machine only, at an address with a random part, while the command runs.
    server, url = serve_page(output)
    print(f"  showing it at {cyan(url)}")
    print(dim("  only this machine can reach it; press Ctrl-C to stop"))
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
    return 0


def serve_page(page: Path):
    """An HTTP server on 127.0.0.1 that answers one secret path with *page* and
    nothing else. Returns (server, url); the caller runs serve_forever()."""
    import secrets
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    route = f"/{secrets.token_urlsafe(16)}/"

    class Page(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != route:
                self.send_error(404)
                return
            body = page.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Page)
    return server, f"http://127.0.0.1:{server.server_address[1]}{route}"


def cmd_serve(args: argparse.Namespace) -> int:
    from .mcp import serve

    # The server builds the index itself on first use. Without an explicit repo, leave
    # default_repo unset (None) so user-scope entries discover projects dynamically.
    repo = (getattr(args, "serve_repo", None)
            or getattr(args, "repo_option", None)
            or getattr(args, "path", None)
            or os.getenv("REPO_INSIGHT_REPO"))
    serve(repo, legacy_tools=args.legacy_tools)
    return 0


def cmd_connect(args: argparse.Namespace) -> int:
    from .agents import ServerSpec, connectors, get_connector
    from .config import ConfigError, load_config

    root = _repo(args).resolve()
    try:
        chosen = [get_connector(name) for name in args.agent] if args.agent else None
        preferred = args.scope or load_config(root).get("agents.scope")
    except (KeyError, ConfigError) as exc:
        print(yellow(f"! {exc.args[0]}"), file=sys.stderr)
        return 2
    if preferred not in (None, "project", "user"):
        print(yellow(f"! agents.scope must be 'project' or 'user', not '{preferred}'"),
              file=sys.stderr)
        return 2

    if args.list:
        _list_agents(chosen or connectors(), root)
        return 0

    from .init import _briefing_setting, _hooks_setting, _portable_setting
    import shutil
    hooks = True if args.with_hooks else _hooks_setting(root)
    briefing = False if args.no_briefing else _briefing_setting(root)
    portable = True if args.portable else _portable_setting(root)
    if chosen is None:
        chosen = [connector for connector in connectors() if connector.detect().installed]
        if not chosen:
            print(yellow("! no supported coding agent found") + dim(
                "  (claude, codex, cursor, vscode, gemini, windsurf, opencode)"))
            print(dim("  Name one with --agent, or give any other MCP client this config:\n"))
            _print_generic(root, portable=portable)
            return 1

    spec = ServerSpec.portable() if portable else ServerSpec.local()
    if portable and not args.remove and shutil.which("repo-insight") is None:
        print(yellow("! 'repo-insight' is not currently on PATH; make sure your agent can find it"))
    failures = 0
    for connector in chosen:
        scope = preferred if preferred in connector.scopes else connector.default_scope
        try:
            if args.remove:
                outcome = connector.remove(scope, root, dry_run=args.dry_run)
            else:
                outcome = connector.install(spec, scope, root, dry_run=args.dry_run, hooks=hooks,
                                            briefing=briefing)
        except OSError as exc:
            print(yellow(f"✗ {connector.display_name}: {exc}"))
            failures += 1
            continue
        if preferred and scope != preferred:
            outcome.notes.insert(0, f"{connector.display_name} has no {preferred} scope; "
                                    f"used {scope}")
        _report(connector.display_name, outcome, root)
        failures += not outcome.ok

    if not args.remove and not args.dry_run and not store_path(root).exists():
        print(dim(f"\n  The index is built on first use. To have it ready now: "
                  f"repo-insight index {root}"))
    return 1 if failures else 0


_ACTION_MARKS = {
    "created": ("✓", green), "updated": ("✓", green), "removed": ("✓", green),
    "unchanged": ("=", dim), "absent": ("=", dim),
    "manual": ("!", yellow), "failed": ("✗", yellow),
}
_WOULD = {"created": "would create", "updated": "would update", "removed": "would remove"}


def _report(name: str, outcome, root: Path) -> None:
    mark, color = _ACTION_MARKS.get(outcome.action, ("?", dim))
    action = _WOULD.get(outcome.action, outcome.action) if outcome.dry_run else outcome.action
    print(f"{color(mark)} {name:12} {color(f'{action:13}')} "
          f"{_short_path(outcome.target, root)}  {dim('(' + outcome.scope + ')')}")
    for note in outcome.notes:
        print(dim(f"    {note}"))
    if outcome.snippet:
        print(dim("    add this yourself:"))
        print("\n".join("      " + line for line in outcome.snippet.splitlines()))
    if outcome.dry_run and outcome.diff:
        print("\n".join("    " + line for line in outcome.diff.rstrip().splitlines()))


def _short_path(target: str, root: Path) -> str:
    """A config path relative to the repo or home; commands are shown as they are."""
    path = Path(target)
    if not path.is_absolute():
        return target
    for base, prefix in ((root, ""), (Path.home(), "~/")):
        try:
            return prefix + path.relative_to(base).as_posix()
        except ValueError:
            continue
    return target


def _list_agents(chosen, root: Path) -> None:
    print(bold(f"{'agent':12}  {'installed':9}  {'project':10}  user"))
    for connector in chosen:
        cells = []
        for scope in ("project", "user"):
            if scope not in connector.scopes:
                cells.append("n/a")
            else:
                cells.append("registered" if connector.registered(scope, root) else "·")
        installed = "yes" if connector.detect().installed else "no"
        print(f"{connector.display_name:12}  {installed:9}  {cells[0]:10}  {cells[1]}")


def _print_generic(root: Path, *, portable: bool = False) -> None:
    from .agents import ServerSpec, generic_snippets

    spec = ServerSpec.portable(root) if portable else ServerSpec.local(root)
    snippets = generic_snippets(spec)
    print(snippets["json"])
    print(dim("\nor, for clients configured in TOML (Codex):\n"))
    print(snippets["toml"])


def cmd_install_mcp(args: argparse.Namespace) -> int:
    from .init import _portable_setting

    root = _repo(args).resolve()
    portable = True if getattr(args, "portable", False) else _portable_setting(root)
    print(bold("MCP configuration"))
    _print_generic(root, portable=portable)
    print(dim("\nTo write it into your agents' config: repo-insight connect"))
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
    from .mcp import _package_version
    parser.add_argument("-V", "--version", action="version",
                        version=f"%(prog)s {_package_version()}")
    subparsers = parser.add_subparsers(dest="command")

    def add(name: str, help_text: str, func) -> argparse.ArgumentParser:
        sub = subparsers.add_parser(name, help=help_text)
        sub.add_argument("path", nargs="?", default=".", help="repository path")
        sub.set_defaults(func=func)
        return sub

    init_parser = add("init", "set up this repository for your coding agents", cmd_init)
    init_parser.add_argument("--yes", "-y", action="store_true",
                             help="take the defaults; ask nothing")
    init_parser.add_argument("--agents", metavar="LIST",
                             help="comma-separated agents to register, or '' for none "
                                  "(default: every one found)")
    init_parser.add_argument("--summaries", choices=MODES, help="who writes summaries")
    init_parser.add_argument("--model", help="summary model, for --summaries api")
    init_parser.add_argument("--rebuild", action="store_true", help="discard any existing index")
    init_parser.add_argument("--embed", action="store_true",
                             help="embed every function now, not as questions need them "
                                  "(minutes on a large repo)")
    init_parser.add_argument("--with-hooks", action="store_true",
                             help="add the agents' read and edit hooks (off by default)")
    init_parser.add_argument("--no-briefing", action="store_true",
                             help="do not add the places a new task names to its message")
    init_parser.add_argument("--portable", action="store_true",
                             help="write 'repo-insight serve' instead of this Python interpreter's path")

    add("doctor", "what is working, what isn't, and how to fix it", cmd_doctor)

    index_parser = add("index", "build or refresh the map", cmd_index)
    index_parser.add_argument("--rebuild", action="store_true", help="discard and rebuild")
    index_parser.add_argument("--embed", action="store_true",
                              help="embed every function now, not as questions need them "
                                   "(slow on large repos; kept current from then on)")
    index_parser.add_argument("--no-embed", action="store_true",
                              help="skip embeddings even if this map has them")
    index_parser.add_argument("--summarize", action="store_true",
                              help="then summarize, as `summarize` would")

    summarize_parser = add("summarize", "write summaries with a model you choose", cmd_summarize)
    for sub in (index_parser, summarize_parser):
        sub.add_argument("--mode", choices=MODES,
                         help="who writes summaries (default: summaries.mode; unset sends nothing)")
        sub.add_argument("--provider", choices=PROVIDERS, help="for --mode api (default anthropic)")
        sub.add_argument("--model", help=f"model id (api/anthropic default {DEFAULT_ANTHROPIC_MODEL})")
        sub.add_argument("--max-cost", type=float, metavar="USD",
                         help="refuse runs estimated above this (default summaries.max_cost_usd, 5)")
        sub.add_argument("--limit", type=int, help="max functions and classes")
        sub.add_argument("--include-tests", action="store_true",
                         help="summarize test code too (skipped by default: search leaves it out)")
        sub.add_argument("--levels", metavar="LIST",
                         help="comma-separated: " + ",".join(LEVELS) + " (default: all)")
    summarize_parser.add_argument("--dry-run", action="store_true", help="estimate cost only")
    summarize_parser.add_argument("--no-edges", action="store_true", help="skip edge summaries")
    summarize_parser.add_argument("--rewrite-docstrings", action="store_true",
                                  help="also re-summarize what currently comes from a docstring")
    summarize_parser.add_argument("--retry-lowconf", action="store_true",
                                  help="also redo summaries stored as low-confidence")
    for sub in (index_parser, summarize_parser):
        sub.add_argument("--yes", "-y", action="store_true",
                         help="don't ask before downloading a model or exceeding the time limit")

    observe_parser = subparsers.add_parser(
        "observe", help="run your tests and record which functions call which",
        description="Runs COMMAND with every Python process it starts profiled, then stores "
                    "each caller -> callee it saw in the map, labelled 'observed'. Use --merge "
                    "to accumulate calls across several test runs (Go subpackage runs preserve "
                    "other packages automatically unless --replace is set). Example: "
                    "repo-insight observe -- python -m pytest -x")
    observe_group = observe_parser.add_mutually_exclusive_group()
    observe_group.add_argument("--merge", action="store_true",
                               help="merge into previously recorded calls instead of replacing them")
    observe_group.add_argument("--replace", action="store_true",
                               help="replace all previously recorded calls (even on a Go subpackage)")
    observe_parser.add_argument("command", nargs=argparse.REMAINDER,
                                help="the command to run, after --")
    observe_parser.set_defaults(func=cmd_observe)

    trace_parser = subparsers.add_parser(
        "trace", help="run a failing test with its neighbours and rank where the bug most likely is")
    trace_parser.add_argument("--issue", help="the issue text, to fuse with what ran")
    trace_parser.add_argument("--issue-file", help="a file holding the issue text")
    trace_parser.add_argument("command", nargs=argparse.REMAINDER,
                              help="-- then the command that runs the failing test and tests near it")
    trace_parser.set_defaults(func=cmd_trace)

    config_parser = subparsers.add_parser("config", help="read or change settings")
    config_parser.add_argument("action", choices=["get", "set"])
    config_parser.add_argument("key", nargs="?", help="dotted key, e.g. summaries.mode")
    config_parser.add_argument("value", nargs="?")
    config_parser.add_argument("--user", action="store_true",
                               help="write the user config instead of this repo's")
    config_parser.add_argument("--shared", action="store_true",
                               help="write the repository's own file (.repo-insight/config.toml), "
                                    "for settings a team shares; only harmless keys are allowed")
    config_parser.set_defaults(func=cmd_config)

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

    browse_parser = subparsers.add_parser(
        "browse", help="walk the map: repo → folders → modules → symbols")
    browse_parser.add_argument("target", nargs="?",
                               help="folder or file path, or a module/class name (default: root)")
    browse_parser.add_argument("--limit", type=int, default=60)
    browse_parser.set_defaults(func=cmd_browse)

    start_parser = subparsers.add_parser(
        "start", help="where to start reading: entry points, shared code, what nothing reaches")
    start_parser.add_argument("--per-kind", type=int, default=6)
    start_parser.set_defaults(func=cmd_start)

    locate_parser = subparsers.add_parser(
        "locate", help="an issue in plain words → where to start, with routes")
    locate_parser.add_argument("issue", nargs="*", help="the issue text (default: stdin)")
    locate_parser.add_argument("--limit", type=int, default=3)
    locate_parser.set_defaults(func=cmd_locate)

    walk_parser = subparsers.add_parser("walk", help="what happens from a function, as a story")
    walk_parser.add_argument("fqn")
    walk_parser.add_argument("--depth", type=int, default=4)
    walk_parser.add_argument("--limit", type=int, default=40)
    walk_parser.set_defaults(func=cmd_walk)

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

    test_parser = add("test", "the tests your change can affect, best first", cmd_test)
    test_parser.add_argument("--diff", action="store_true",
                             help="select from the working tree's diff against --base")
    test_parser.add_argument("--base", default="HEAD", help="compare against this revision (default HEAD)")
    test_parser.add_argument("--depth", type=int, default=2,
                             help="caller hops from a changed function (default 2)")
    test_parser.add_argument("--run", action="store_true", help="run the selected tests")
    test_parser.add_argument("--json", action="store_true", help="print the selection as JSON")
    test_parser.add_argument("--no-refresh", action="store_true",
                             help="use the map as it is instead of updating it first")

    add("status", "what is indexed", cmd_status)

    ui_parser = add("ui", "build and open the interactive map", cmd_ui)
    ui_parser.add_argument("--out", help="output HTML path")
    ui_parser.add_argument("--max-nodes", type=int, default=2500)
    ui_parser.add_argument("--max-modules", type=int, default=None,
                           help="cap modules drawn on huge monorepos (default: scales with --max-nodes)")
    ui_parser.add_argument("--no-open", action="store_true")

    serve_parser = subparsers.add_parser("serve", help="run the MCP server over stdio")
    serve_parser.add_argument("path", nargs="?", default=None, help="repository path")
    serve_parser.add_argument("--repo", dest="serve_repo", metavar="PATH",
                              help="repository to serve (default: project started in, or per-call repo)")
    serve_parser.add_argument("--legacy-tools", action="store_true",
                              help="offer the five tools of 0.5 instead of codebase_search, "
                                   "read_symbol, blast_radius, trace_bug and check_changes")
    serve_parser.set_defaults(func=cmd_serve)
    connect_parser = add("connect", "register the MCP server with your coding agents",
                         cmd_connect)
    connect_parser.add_argument("--agent", action="append", metavar="NAME",
                                help="claude, codex, cursor, vscode, gemini or windsurf; "
                                     "repeatable (default: every agent found)")
    connect_parser.add_argument("--scope", choices=["project", "user"],
                                help="project config in this repo, or user config for every "
                                     "repo (default: agents.scope, else each agent's own)")
    connect_parser.add_argument("--remove", action="store_true", help="unregister instead")
    connect_parser.add_argument("--with-hooks", action="store_true",
                                help="also add the read and edit hooks (Claude Code, OpenCode); "
                                     "off by default, or set agents.hooks = true")
    connect_parser.add_argument("--no-briefing", action="store_true",
                                help="do not add the places a new task names to its message "
                                     "(Claude Code, OpenCode; or set agents.briefing = false)")
    connect_parser.add_argument("--portable", action="store_true",
                                help="write 'repo-insight serve' instead of this Python interpreter's path")
    connect_parser.add_argument("--dry-run", action="store_true",
                                help="show the changes without writing them")
    connect_parser.add_argument("--list", action="store_true",
                                help="show which agents are installed and registered")

    install_mcp_parser = add("install-mcp", "print MCP config for any other client", cmd_install_mcp)
    install_mcp_parser.add_argument("--portable", action="store_true",
                                    help="print 'repo-insight serve' instead of this Python interpreter's path")

    return parser


def _streams_that_cannot_fail() -> None:
    """Windows pipes and consoles are often cp1252: a `✓` or `→` there would crash the
    command after its work was done. Characters the stream cannot show become `?`."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        try:
            "✓→…".encode(stream.encoding or "ascii")
        except (UnicodeEncodeError, LookupError):
            if reconfigure is not None:
                reconfigure(errors="replace")
        except AttributeError:
            pass


def main(argv: Optional[list[str]] = None) -> int:
    _streams_that_cannot_fail()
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
