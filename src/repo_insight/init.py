# init.py
"""Getting set up, and checking what is set up.

    repo-insight init      index the repo, register it with the coding agents on
                           this machine, and choose who writes summaries
    repo-insight doctor    what is working, what isn't, and the command that fixes it

`init` asks; every question also has a flag, so the whole thing runs
unattended (`--yes --agents claude --summaries off`). Nothing that spends money
or tokens is ever the default answer.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from .agents import Connector, ServerSpec, connectors
from .config import project_config_path, set_value
from .indexer import index_repository
from .parse import iter_source_files
from .search import Searcher, embeddings_wanted, truthy
from .store import GraphStore, StoreError, store_path
from .summarize import LEVELS, estimate_plan
from .summarize.llm import DEFAULT_ANTHROPIC_MODEL
from .summarize.modes import MODES, build_backend, load_settings


def _hooks_setting(root: Path) -> bool:
    """agents.hooks: whether connectors add the read and edit hooks (default off)."""
    from .config import ConfigError, load_config
    try:
        return truthy(load_config(root).get("agents.hooks", False))
    except ConfigError:
        return False


@dataclass
class Check:
    ok: bool
    title: str
    detail: str = ""
    fix: str = ""


def run_init(root: Path, *, yes: bool = False, agents: Optional[str] = None,
             summaries: Optional[str] = None, model: Optional[str] = None,
             rebuild: bool = False, embed: bool = False, hooks: Optional[bool] = None,
             ask: Optional[Callable[[str, str], str]] = None,
             say: Optional[Callable[[str], None]] = None,
             progress: Optional[Callable[[str], None]] = None) -> int:
    """Index, register with agents, and choose a summary mode.

    Embeddings (search by meaning) only with *embed*: on a large repository they take
    minutes and the map answers without them. The agents' read and edit hooks only with
    *hooks* (or agents.hooks = true)."""
    out = say or (lambda message: print(message, flush=True))   # interleaves with progress
    ask = ask or _ask
    interactive = sys.stdin.isatty() and not yes

    out(f"Repo-Insight · {root.name}")

    # -- 1. the map ----------------------------------------------------------
    store = GraphStore.open(root)
    try:
        report = index_repository(root, store, rebuild=rebuild, progress=progress)
        out(f"  ✓ indexed {report.files_parsed + report.files_unchanged} files · "
            f"{report.nodes} symbols · {report.edges} relationships ({report.elapsed_seconds:.1f}s)")
        if embed:
            set_value(project_config_path(root), "embeddings.enabled", True)
        if embeddings_wanted(store, root):
            searcher = Searcher(store)
            embedded = searcher.embed_missing(progress=progress)
            if searcher.backend is not None:
                out(f"  ✓ semantic search on ({searcher.backend.name}, {embedded} embedded)")
            else:
                out("  · keyword search only — pip install 'repo-insight-mcp[embed]' adds semantic search")
        else:
            out("  · no embeddings: search uses names, words and the call graph "
                "(repo-insight init --embed adds search by meaning)")

        # -- 2. the agents ---------------------------------------------------
        if hooks is None:
            hooks = _hooks_setting(root)
        elif hooks:
            set_value(project_config_path(root), "agents.hooks", True)

        chosen = _choose_agents(root, agents, interactive, ask, out)
        for connector in chosen:
            scope = connector.default_scope
            outcome = connector.install(ServerSpec.local(), scope, root, hooks=hooks)
            mark = "✓" if outcome.ok else "!"
            out(f"  {mark} {connector.display_name}: {outcome.action} {outcome.target} ({scope})")
            for note in outcome.notes:
                out(f"      {note}")
            if outcome.snippet:
                out("      add this yourself:\n" + "\n".join(
                    "        " + line for line in outcome.snippet.splitlines()))

        # -- 3. the summaries ------------------------------------------------
        _choose_summaries(root, store, summaries, model, interactive, ask, out, chosen)
    finally:
        store.close()

    out("\n  Ready. Your agent can query the map now; `repo-insight ui .` opens it in a browser.")
    out("  `repo-insight doctor` checks everything is working.")
    return 0


def _choose_agents(root: Path, wanted: Optional[str], interactive: bool,
                   ask: Callable, out: Callable) -> list[Connector]:
    found = [connector for connector in connectors() if connector.detect().installed]
    if wanted is not None:
        names = {name.strip().lower() for name in wanted.split(",") if name.strip()}
        return [] if not names else [c for c in connectors()
                                     if c.id in names or set(c.aliases) & names]
    if not found:
        out("  · no coding agent found — `repo-insight install-mcp` prints config for any "
            "MCP client")
        return []
    out(f"  found: {', '.join(connector.display_name for connector in found)}")
    if interactive and ask("  register Repo-Insight with them?", "Y/n").lower().startswith("n"):
        return []
    return found


def _choose_summaries(root: Path, store: GraphStore, wanted: Optional[str],
                      model: Optional[str], interactive: bool, ask: Callable,
                      out: Callable, registered: list[Connector]) -> None:
    settings = load_settings(root)
    if wanted is None and settings.mode is not None and not interactive:
        return
    plan = estimate_plan(store, root, model or DEFAULT_ANTHROPIC_MODEL, levels=LEVELS)
    pending = plan["items"]
    if not pending:
        return

    if wanted is None and not interactive:
        out(f"  · {pending} summaries could be written — choose who writes them: "
            "repo-insight config set summaries.mode api|local|agent|off")
        return

    mode = wanted
    if mode is None:
        cost = plan["estimated_cost_usd"]
        out(f"\n  Summaries (optional). {pending} things have no written summary; the map "
            "already has docstrings and generated outlines.")
        out(f"    off     keep those, write nothing                       free")
        out(f"    api     a hosted model ({model or DEFAULT_ANTHROPIC_MODEL})".ljust(60)
            + f"about ${cost:.2f}")
        out(f"    local   a model on this machine                         free, slower")
        out(f"    agent   your coding agent writes them"
            + ("                  its tokens" if registered else " (register one first)"))
        mode = ask("  choose", "off/api/local/agent [off]").strip().lower() or "off"
    if mode not in MODES:
        out(f"  ! '{mode}' is not a mode ({', '.join(MODES)}); leaving summaries unset")
        return

    set_value(project_config_path(root), "summaries.mode", mode)
    if model:
        set_value(project_config_path(root), "summaries.api.model", model)
    out(f"  ✓ summaries: {mode}  {project_config_path(root)}")
    if mode == "api":
        _, problem = build_backend(load_settings(root, mode="api", model=model))
        out(f"    ! {problem}" if problem else "    run it with: repo-insight summarize .")
    elif mode == "local":
        out("    run it with: repo-insight summarize .")
    elif mode == "agent":
        out("    restart your agent's MCP server (Claude Code: /mcp), then run "
            "/mcp__repo-insight__summarize_repo")


def _ask(question: str, options: str) -> str:
    try:
        return input(f"{question} [{options}] ")
    except (EOFError, KeyboardInterrupt):
        return ""


# ---------------------------------------------------------------------------
# doctor
# ---------------------------------------------------------------------------


def diagnose(root: Path) -> list[Check]:
    """Everything worth checking about one repository's setup."""
    checks: list[Check] = []
    checks.append(_check_index(root))
    checks.extend(_check_agents(root))
    checks.append(_check_search(root))
    checks.append(_check_summaries(root))
    return checks


def _check_index(root: Path) -> Check:
    if not store_path(root).exists():
        return Check(False, "index", "none yet",
                     f"repo-insight index {root}  (or just query it: the server builds one)")
    try:
        with GraphStore.open_existing(root) as store:
            stats = store.stats()
            indexed = store.file_index_times()
            current = {str(path.relative_to(root)).replace("\\", "/"): path
                       for path in iter_source_files(root)}
            changed = len(indexed.keys() ^ current.keys())
            for name in indexed.keys() & current.keys():
                try:
                    changed += current[name].stat().st_mtime > indexed[name]
                except OSError:
                    changed += 1
    except StoreError as exc:
        return Check(False, "index", str(exc).splitlines()[0],
                     f"repo-insight index {root} --rebuild")
    detail = (f"{stats['files']} files · {stats['nodes']} symbols · {stats['edges']} relationships"
              f" · {stats['summarized']} summaries")
    if changed:
        return Check(True, "index", detail + f" · {changed} files changed since",
                     f"repo-insight index {root}  (the MCP server also refreshes itself)")
    return Check(True, "index", detail)


def _check_agents(root: Path) -> list[Check]:
    checks = []
    registered = False
    for connector in connectors():
        where = [scope for scope in connector.scopes if connector.registered(scope, root)]
        if not where and not connector.detect().installed:
            continue                       # neither here nor registered: nothing to say
        if where:
            registered = True
            entry = connector.registered(where[0], root) or {}
            command = entry.get("command", "")
            if command and ("/" in command or "\\" in command) and not Path(command).exists():
                checks.append(Check(False, connector.display_name,
                                    f"registered ({', '.join(where)}) but {command} is missing",
                                    f"repo-insight connect --agent {connector.id}"))
            else:
                checks.append(Check(True, connector.display_name, f"registered ({', '.join(where)})"))
        else:
            checks.append(Check(False, connector.display_name, "installed, not registered",
                                f"repo-insight connect --agent {connector.id}"))
    if not checks:
        checks.append(Check(True, "coding agents", "none found on this machine",
                            "repo-insight install-mcp  (config for any MCP client)"))
    elif not registered:
        checks.append(Check(False, "coding agents", "none registered", "repo-insight connect"))
    return checks


def _check_search(root: Path) -> Check:
    if not store_path(root).exists():
        return Check(True, "search", "keyword search is always available")
    with GraphStore.open_existing(root) as store:
        searcher = Searcher(store)
        if searcher.backend is None and not searcher.ids:
            return Check(True, "search", "keyword only",
                         "pip install 'repo-insight-mcp[embed]' for semantic search")
        return Check(True, "search", f"semantic search on · {len(searcher.ids)} vectors")


def _check_summaries(root: Path) -> Check:
    settings = load_settings(root)
    if settings.mode is None:
        return Check(True, "summaries", "docstrings and generated outlines only",
                     "repo-insight config set summaries.mode api|local|agent")
    if settings.mode == "off":
        return Check(True, "summaries", "off by choice")
    if settings.mode == "agent":
        return Check(True, "summaries", "written by your coding agent",
                     "in Claude Code: /mcp__repo-insight__summarize_repo")
    if settings.mode == "local":
        from .summarize.local import plan_local

        try:
            plan, problem = plan_local(settings, runtime=settings.runtime)
        except Exception as exc:                      # a probe must never fail doctor
            plan, problem = None, str(exc)
        return (Check(True, "summaries", f"local · {plan.model} via {plan.runtime}")
                if plan else Check(False, "summaries", f"local · {problem}",
                                   "repo-insight config set summaries.mode api"))
    backend, problem = build_backend(settings)
    model = settings.effective_model
    return (Check(True, "summaries", f"api · {model}")
            if backend else Check(False, "summaries", f"api · {problem}", ""))


__all__ = ["run_init", "diagnose", "Check"]
