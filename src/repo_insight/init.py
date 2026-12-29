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

import importlib.util
import json
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from .agents import Connector, ServerSpec, connectors
from .config import project_config_path, set_value
from .indexer import index_repository
from .parse import iter_source_files
from .search import Searcher, embedding_mode, shared_backend, truthy
from .search.embeddings import model_downloaded
from .languages import registry
from .store import GraphStore, StoreError, store_path
from .summarize import LEVELS, estimate_plan
from .summarize.llm import DEFAULT_ANTHROPIC_MODEL
from .summarize.modes import MODES, build_backend, load_settings


MODEL_DOWNLOAD_WAIT = 180.0      # seconds; 65 MB took 23 s on a 100 Mbit/s line


def _search_model(out: Callable[[str], None]):
    """The search model, loaded here so that its one download does not happen inside an
    agent's first question. Says so first, and gives up waiting on a connection that
    stalls: search works on words until the server has the model."""
    if os.environ.get("REPO_INSIGHT_EMBED_BACKEND", "").lower() == "none":
        out("  · keyword search only (REPO_INSIGHT_EMBED_BACKEND is none)")
        return None
    if importlib.util.find_spec("fastembed") is None and not os.environ.get("REPO_INSIGHT_EMBED_URL"):
        out("  · keyword search only — pip install 'repo-insight-mcp[embed]' adds search by meaning")
        return None
    if not model_downloaded():
        out("  downloading the search model (65 MB, once) …")
    backend = shared_backend(MODEL_DOWNLOAD_WAIT)
    if backend is None:
        out("  ! the search model could not be loaded: search uses words for now, and tries again "
            "when an agent asks (offline? `repo-insight config set embeddings.enabled false` turns it off)")
    return backend


def _hooks_setting(root: Path) -> bool:
    """agents.hooks: whether connectors add the read and edit hooks (default off)."""
    from .config import ConfigError, load_config
    try:
        return truthy(load_config(root).get("agents.hooks", False))
    except ConfigError:
        return False


def _briefing_setting(root: Path) -> bool:
    """agents.briefing: whether the places a new task names are added to its message (default on)."""
    from .config import ConfigError, load_config
    try:
        return truthy(load_config(root).get("agents.briefing", True))
    except ConfigError:
        return True


def _portable_setting(root: Path) -> bool:
    """agents.portable: whether connectors write `repo-insight serve` instead of sys.executable."""
    from .config import ConfigError, load_config
    try:
        return truthy(load_config(root).get("agents.portable", False))
    except ConfigError:
        return False


def detect_observe_command(root: Path, store: GraphStore) -> Optional[str]:
    """Suggest a test command for `repo-insight observe` when tests exist and haven't run yet."""
    if store.get_meta("observed_at"):
        return None
    langs = {r[0] for r in store.conn.execute(
        "SELECT DISTINCT language FROM nodes WHERE is_test = 1 AND language IS NOT NULL")}
    if not langs:
        return None
    if "python" in langs:
        for runner in ("tests/runtests.py", "runtests.py"):
            if (root / runner).is_file():
                return f"python {runner}"
        return "python -m pytest"
    if "go" in langs:
        return "go test ./..."
    if "typescript" in langs or "javascript" in langs:
        pkg = root / "package.json"
        if pkg.is_file():
            try:
                scripts = json.loads(pkg.read_text(encoding="utf-8")).get("scripts") or {}
                if "test" in scripts:
                    return "npm test"
            except (OSError, ValueError, AttributeError):
                pass
        return "npx vitest run"
    return None


@dataclass
class Check:
    ok: bool
    title: str
    detail: str = ""
    fix: str = ""


def run_init(root: Path, *, yes: bool = False, agents: Optional[str] = None,
             summaries: Optional[str] = None, model: Optional[str] = None,
             rebuild: bool = False, embed: bool = False, hooks: Optional[bool] = None,
             briefing: Optional[bool] = None,
             portable: Optional[bool] = None,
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
        for lang, count in sorted(report.missing_languages.items()):
            noun = "file" if count == 1 else "files"
            out(f"  ! {count} {lang} {noun} skipped (tree-sitter grammar not installed)")
        if embed:
            set_value(project_config_path(root), "embeddings.enabled", True)
        mode = embedding_mode(store, root)
        if mode == "all":
            searcher = Searcher(store)
            embedded = searcher.embed_missing(progress=progress)
            if searcher.backend is not None:
                out(f"  ✓ semantic search on ({searcher.backend.name}, {embedded} embedded)")
            else:
                out("  · keyword search only — pip install 'repo-insight-mcp[embed]' adds semantic search")
        elif mode == "auto":
            # Loaded now, so the 67 MB download happens here and not in an agent's question.
            backend = _search_model(out)
            if backend is not None:
                out(f"  ✓ search by meaning ready ({backend.name}); functions are embedded as questions "
                    "need them (--embed does all of them now)")
        else:
            out("  · search by meaning is off (embeddings.enabled = false)")

        # -- 2. the agents ---------------------------------------------------
        if hooks is None:
            hooks = _hooks_setting(root)
        elif hooks:
            set_value(project_config_path(root), "agents.hooks", True)
        if briefing is None:
            briefing = _briefing_setting(root)
        else:
            set_value(project_config_path(root), "agents.briefing", briefing)
        if portable is None:
            portable = _portable_setting(root)
        elif portable:
            set_value(project_config_path(root), "agents.portable", True)

        chosen = _choose_agents(root, agents, interactive, ask, out)
        spec = ServerSpec.portable() if portable else ServerSpec.local()
        if portable and chosen and shutil.which("repo-insight") is None:
            out("  ! 'repo-insight' is not currently on PATH; make sure your agent can find it")
        for connector in chosen:
            scope = connector.default_scope
            outcome = connector.install(spec, scope, root, hooks=hooks, briefing=briefing)
            mark = "✓" if outcome.ok else "!"
            out(f"  {mark} {connector.display_name}: {outcome.action} {outcome.target} ({scope})")
            for note in outcome.notes:
                out(f"      {note}")
            if outcome.snippet:
                out("      add this yourself:\n" + "\n".join(
                    "        " + line for line in outcome.snippet.splitlines()))

        # -- 3. the summaries ------------------------------------------------
        _choose_summaries(root, store, summaries, model, interactive, ask, out, chosen)
        observe_hint = detect_observe_command(root, store)
    finally:
        store.close()

    out("\n  Ready. Your agent can query the map now; `repo-insight ui .` opens it in a browser.")
    out("  `repo-insight doctor` checks everything is working.")
    if observe_hint:
        out(f"  Tip: run `repo-insight observe -- {observe_hint}` once to record dynamic calls from your tests.")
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
    # The cost is only shown when someone is there to be asked.
    plan = estimate_plan(store, root, model or DEFAULT_ANTHROPIC_MODEL, levels=LEVELS,
                         sizes=wanted is None and interactive)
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
    missing = registry.missing_extensions()
    if missing:
        checks.append(Check(False, "languages", "grammar not installed: " + ", ".join(sorted(set(missing.values()))),
                            "reinstall repo-insight-mcp (uv tool install --reinstall repo-insight-mcp); files in these are skipped"))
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


def _command_missing(connector: Connector, raw_command: object) -> tuple[bool, str]:
    cmd = raw_command[0] if isinstance(raw_command, list) and raw_command else (
        raw_command if isinstance(raw_command, str) else "")
    if not cmd:
        return False, ""
    if "/" in cmd or "\\" in cmd:
        return not Path(cmd).exists(), cmd
    return connector.host.which(cmd) is None, cmd


def _check_agents(root: Path) -> list[Check]:
    found: list[tuple[Connector, list[str], bool, str]] = []
    for connector in connectors():
        where = [scope for scope in connector.scopes if connector.registered(scope, root)]
        if not where and not connector.detect().installed:
            continue                       # neither here nor registered: nothing to say
        missing, cmd = False, ""
        if where:
            entry = connector.registered(where[0], root) or {}
            missing, cmd = _command_missing(connector, entry.get("command", ""))
        found.append((connector, where, missing, cmd))

    if not found:
        return [Check(True, "coding agents", "none found on this machine",
                      "repo-insight install-mcp  (config for any MCP client)")]

    any_registered = any(where for _, where, _, _ in found)
    any_healthy = any(where and not missing for _, where, missing, _ in found)
    checks: list[Check] = []
    for connector, where, missing, cmd in found:
        if where and missing:
            checks.append(Check(False, connector.display_name,
                                f"registered ({', '.join(where)}) but {cmd} is missing",
                                f"repo-insight connect --agent {connector.id}"))
        elif where:
            checks.append(Check(True, connector.display_name, f"registered ({', '.join(where)})"))
        else:
            checks.append(Check(any_healthy, connector.display_name, "installed, not registered",
                                f"repo-insight connect --agent {connector.id}"))
    if not any_registered:
        checks.append(Check(False, "coding agents", "none registered", "repo-insight connect"))
    return checks


def _check_search(root: Path) -> Check:
    if not store_path(root).exists():
        return Check(True, "search", "keyword search is always available")
    with GraphStore.open_existing(root) as store:
        mode = embedding_mode(store, root)
        if mode == "off" or os.environ.get("REPO_INSIGHT_EMBED_BACKEND", "").lower() == "none":
            return Check(True, "search", "keyword only (search by meaning is turned off)")
        if importlib.util.find_spec("fastembed") is None and not os.environ.get("REPO_INSIGHT_EMBED_URL"):
            return Check(True, "search", "keyword only",
                         "pip install 'repo-insight-mcp[embed]' for search by meaning")
        if not model_downloaded():
            return Check(True, "search", "by words until the search model (65 MB) is downloaded",
                         "run `repo-insight init` once with a connection")
        return Check(True, "search", "by meaning and words · " + (
            f"{len(Searcher(store).ids)} functions embedded" if mode == "all" else "functions are embedded as questions need them"))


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
