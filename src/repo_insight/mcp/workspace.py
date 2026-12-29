# mcp/workspace.py
"""Which repository a tool call is about, and keeping its index ready.

The repository, in order:

  1. the call's `repo` argument
  2. the server's --repo / REPO_INSIGHT_REPO
  3. the directory the server was started in, walking up to the nearest
     indexed project or git checkout

An agent's `repo` argument is not trusted to open anything it likes: the server
runs with the user's permissions, which may be more than the agent has. A `repo`
is served only when it is the server's own repository, one the user has already
indexed (`repo-insight init` there is the consent), or under a folder listed in
`server.allowed_roots`. Anything else is refused, and no index is created there.

MCP Roots would have been the obvious source for this, but protocol revision
2026-07-28 deprecates Roots and recommends tool parameters or server
configuration instead — which is what 1 and 2 are.

The index:

  missing  built on a background thread. The call waits a little, so a small
           repository answers on its first call; a large one reports progress
           and the agent retries.
  stale    files changed since the last index trigger a background incremental
           refresh, checked at most every few seconds. The call waits briefly
           for it, then answers from the existing index with a note.

SQLite connections stay on the thread that opened them: tool calls use the
service's connection on the event-loop thread, and each index run opens its own.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import anyio

from ..indexer import IndexReport, index_repository
from ..parse import iter_source_files
from ..search import Searcher, embeddings_wanted, shared_backend
from ..store import GraphStore, store_path
from .service import RepoInsightService

logger = logging.getLogger(__name__)

FIRST_INDEX_WAIT = 20.0     # seconds the call that starts a first index waits for it
FOLLOW_UP_WAIT = 2.0        # seconds later calls wait while that index is still running
REFRESH_WAIT = 3.0          # seconds a call waits for a refresh before answering from the old index
STALE_CHECK_INTERVAL = 5.0  # minimum seconds between checks for changed files


class RepoNotFound(Exception):
    pass


class RepoNotAllowed(Exception):
    pass


def find_repo_root(start: Path) -> Optional[Path]:
    """The nearest enclosing indexed project, else the nearest git checkout."""
    start = start.resolve()
    chain = (start, *start.parents)
    for directory in chain:
        if store_path(directory).exists():
            return directory
    for directory in chain:
        if (directory / ".git").exists():
            return directory
    return None


def unsafe_to_index(root: Path) -> bool:
    """A home directory or filesystem root is never a project to index whole."""
    root = root.resolve()
    return root == Path.home().resolve() or root.parent == root


# ---------------------------------------------------------------------------
# One repository
# ---------------------------------------------------------------------------


@dataclass
class IndexJob:
    kind: str                                   # initial | refresh | rebuild
    started_at: float = field(default_factory=time.time)
    stage: str = "starting"
    report: Optional[IndexReport] = None
    error: Optional[str] = None
    # Set once the map is written: tools can answer while embeddings are still
    # being made (Django: 13 s for the map, minutes for the embeddings).
    mapped: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)

    @property
    def usable(self) -> bool:
        return self.mapped.is_set() or self.done.is_set()

    def say(self, message: str) -> None:
        self.stage = message

    def status(self, root: Path) -> dict[str, Any]:
        return {
            "status": "indexing",
            "repo": str(root),
            "kind": self.kind,
            "stage": self.stage,
            "elapsed_seconds": round(time.time() - self.started_at, 1),
            "retry_after_seconds": 5,
            "message": ("Repo-Insight is building its map of this repository. Retry "
                        "this call in a few seconds; your usual file tools work meanwhile."
                        if self.kind != "refresh" else
                        "Repo-Insight is refreshing its map after file changes."),
        }


class RepoState:
    def __init__(self, root: Path, embed: Optional[bool] = None):
        self.root = root
        self.embed = embed
        self.service = RepoInsightService(root)
        self.job: Optional[IndexJob] = None
        # (mtime, size) of every source file as the last successful run began.
        # None until this process has run an index itself.
        self.snapshot: Optional[dict[str, tuple[int, int]]] = None
        self.last_check = 0.0
        self._lock = threading.Lock()
        self._generation = 0              # bumped by every finished run
        self._seen_generation = 0

    @property
    def has_index(self) -> bool:
        return store_path(self.root).exists()

    @property
    def busy(self) -> bool:
        return self.job is not None and not self.job.done.is_set()

    def start(self, kind: str) -> IndexJob:
        """Start an index run, or return the one already running."""
        with self._lock:
            if self.busy:
                return self.job
            job = IndexJob(kind)
            self.job = job
            threading.Thread(target=self._run, args=(job,), daemon=True,
                             name=f"repo-insight-index:{self.root.name}").start()
            return job

    def _run(self, job: IndexJob) -> None:
        try:
            # Taken before indexing reads anything, so an edit made during the run
            # still shows up as a change afterwards.
            snapshot = _stat_all(self._source_files())
            store = GraphStore.open(self.root)
            try:
                job.report = index_repository(self.root, store, rebuild=job.kind == "rebuild",
                                              progress=job.say)
                self._generation += 1                 # the new map is readable now
                job.mapped.set()
                if self.embed or (self.embed is None and embeddings_wanted(store, self.root)):
                    job.say("embedding")
                    Searcher(store, load_vectors=False).embed_missing(progress=job.say)
            finally:
                store.close()
            self.snapshot = snapshot
        except Exception as exc:  # reported to the caller, never raised into the server
            logger.exception("indexing %s failed", self.root)
            job.error = f"{type(exc).__name__}: {exc}"
        finally:
            self._generation += 1
            job.done.set()

    def ready_service(self) -> RepoInsightService:
        """The service, with caches dropped if an index run finished since last use."""
        if self._seen_generation != self._generation:
            self._seen_generation = self._generation
            self.service.invalidate()
        return self.service

    def changed_files(self, indexed: dict[str, float]) -> int:
        """How many source files were added, removed or modified since the last index.

        After this process has indexed once, files are compared with the stats
        taken as that run began. Comparing stats rather than "newer than the last
        run" means a future timestamp, a touch without an edit, or a file the
        indexer cannot parse settles after one run instead of refreshing forever.

        Before that, the store's per-file index times are all there is; *indexed*
        is its file_index_times(), read by the caller on the thread that owns the
        connection. This method only touches the filesystem.
        """
        current = self._source_files()
        if self.snapshot is not None:
            now = _stat_all(current)
            return sum(1 for rel in now.keys() | self.snapshot.keys()
                       if now.get(rel) != self.snapshot.get(rel))

        changed = len(indexed.keys() ^ current.keys())
        for rel in indexed.keys() & current.keys():
            try:
                if current[rel].stat().st_mtime > indexed[rel]:
                    changed += 1
            except OSError:
                changed += 1
        return changed

    def _source_files(self) -> dict[str, Path]:
        return {str(path.relative_to(self.root)).replace("\\", "/"): path
                for path in iter_source_files(self.root)}


def _stat_all(files: dict[str, Path]) -> dict[str, tuple[int, int]]:
    stats = {}
    for rel, path in files.items():
        try:
            info = path.stat()
        except OSError:
            continue
        stats[rel] = (info.st_mtime_ns, info.st_size)
    return stats


# ---------------------------------------------------------------------------
# Every repository this server has been asked about
# ---------------------------------------------------------------------------


class Workspace:
    def __init__(self, default_repo: Optional[str | Path] = None, *,
                 cwd: Optional[Path] = None, embed: Optional[bool] = None,
                 legacy_tools: Optional[bool] = None,
                 first_index_wait: float = FIRST_INDEX_WAIT,
                 follow_up_wait: float = FOLLOW_UP_WAIT,
                 refresh_wait: float = REFRESH_WAIT,
                 stale_check_interval: float = STALE_CHECK_INTERVAL):
        self.cwd = (cwd or Path.cwd()).resolve()
        self.default_repo = self._absolute(default_repo) if default_repo else None
        self.embed = embed                 # None: as the repository's settings say
        self._legacy_tools = legacy_tools  # None: as the repository's settings say
        self.first_index_wait = first_index_wait
        self.follow_up_wait = follow_up_wait
        self.refresh_wait = refresh_wait
        self.stale_check_interval = stale_check_interval
        self._states: dict[Path, RepoState] = {}

    def resolve(self, repo: Optional[str] = None) -> Path:
        if repo:
            path = self._absolute(repo)
            if not path.is_dir():
                raise RepoNotFound(f"repo '{repo}' is not a directory")
            root = find_repo_root(path) or path
            if not self._allowed(root):
                raise RepoNotAllowed(
                    f"{root} has not been set up for Repo-Insight, so it is not served")
            return root
        if self.default_repo is not None:
            return self.default_repo
        found = find_repo_root(self.cwd)
        if found is None:
            raise RepoNotFound(
                f"the server was started in {self.cwd}, which is not inside a git "
                "repository or an indexed project"
            )
        return found

    def _allowed(self, root: Path) -> bool:
        """Whether an agent may name *root*: ours, already indexed, or under a listed folder."""
        try:
            if root == self.resolve():
                return True
        except RepoNotFound:
            pass
        if store_path(root).exists():
            return True
        from ..config import load_config

        for allowed in load_config(None).get("server.allowed_roots") or []:
            allowed = Path(str(allowed)).expanduser().resolve()
            if root == allowed or allowed in root.parents:
                return True
        return False

    def state(self, root: Path) -> RepoState:
        if root not in self._states:
            self._states[root] = RepoState(root, embed=self.embed)
            shared_backend()          # starts loading the search model; the first question needs it
        return self._states[root]

    def agent_mode(self) -> bool:
        """Whether the server's own repository chose agent-written summaries."""
        from ..summarize.modes import load_settings

        try:
            root = self.resolve()
        except RepoNotFound:
            root = None
        return load_settings(root).mode == "agent"

    def legacy_tools(self) -> bool:
        """Whether to offer the five tools of 0.5 (`--legacy-tools`, mcp.tools = "legacy")."""
        if self._legacy_tools is not None:
            return self._legacy_tools
        from ..config import ConfigError, load_config
        try:
            root = self.resolve()
        except (RepoNotFound, RepoNotAllowed):
            root = None
        try:
            return str(load_config(root).get("mcp.tools", "")).lower() == "legacy"
        except ConfigError:
            return False

    async def call(self, name: str, arguments: Optional[dict[str, Any]] = None,
                   client: Optional[str] = None) -> Any:
        """Run one tool call against the right repository, indexing it if needed."""
        from . import SLOW_TOOLS, agent_tool_names, dispatch
        from .workflow import OLD_NAMES

        allowed = agent_tool_names(self.agent_mode(), self.legacy_tools())
        if name not in allowed and name not in OLD_NAMES:
            return {"error": f"unknown tool: {name}", "available": sorted(allowed)}
        arguments = dict(arguments or {})
        try:
            root = self.resolve(arguments.pop("repo", None))
        except RepoNotFound as exc:
            return {"error": str(exc),
                    "hint": "pass the repository's absolute path as the `repo` argument"}
        except RepoNotAllowed as exc:
            return {"error": str(exc),
                    "hint": "the user can run `repo-insight init` in that repository, or list "
                            "its parent folder under server.allowed_roots in "
                            "~/.config/repo-insight/config.toml"}
        state = self.state(root)
        if client:
            state.service.client_name = client

        note = None
        if not state.has_index or (state.busy and state.job.kind != "refresh" and not state.job.usable):
            if unsafe_to_index(root):
                return {"error": f"refusing to index {root} as one project",
                        "hint": "pass a project directory as the `repo` argument"}
            # The call that starts the index waits for it (a small repository is done
            # in that time). Calls made while it runs answer with progress almost at
            # once: on Sentry every call took 20 s.
            already_running = state.busy
            job = state.start("initial")
            wait = self.follow_up_wait if already_running else self.first_index_wait
            await self._wait(job, wait, until=job.mapped)
            if job.error:
                return {"error": f"indexing {root} failed: {job.error}"}
            if not job.usable:
                return job.status(root)
        else:
            note = await self._refresh_if_stale(state)

        if name in SLOW_TOOLS:
            ready = state.ready_service()

            def run() -> Any:
                # Its own connection: SQLite connections stay in their thread.
                service = RepoInsightService(root)
                service.client_name = ready.client_name
                try:
                    return dispatch(name, arguments, service)
                finally:
                    if service._store is not None:
                        service._store.close()

            result = await anyio.to_thread.run_sync(run)
        else:
            result = dispatch(name, arguments, state.ready_service())
        if note and isinstance(result, dict):
            result["index_note"] = note
        elif note and isinstance(result, str):
            result += f"\nnote: {note}"
        return result

    async def _refresh_if_stale(self, state: RepoState) -> Optional[str]:
        if state.busy and state.job.kind != "refresh" and state.job.usable:
            return ("the map is ready; search by meaning is still being built, so search "
                    "uses names, words and string literals until it is")
        if not state.busy:
            now = time.monotonic()
            if now - state.last_check < self.stale_check_interval:
                return None
            state.last_check = now
            indexed = state.ready_service().store.file_index_times()
            changed = await anyio.to_thread.run_sync(state.changed_files, indexed)
            if not changed:
                return None
            state.start("refresh")
        job = state.job
        await self._wait(job, self.refresh_wait)
        if job.done.is_set():
            return f"refreshing the index failed ({job.error}); results may be out of date" \
                if job.error else None
        return ("files changed since the last index; refreshing in the background, "
                "so these results may be slightly out of date")

    @staticmethod
    async def _wait(job: IndexJob, timeout: float, until: Optional[threading.Event] = None) -> None:
        deadline = time.monotonic() + timeout
        while not job.done.is_set() and not (until is not None and until.is_set()) \
                and time.monotonic() < deadline:
            await anyio.sleep(0.05)

    def _absolute(self, path: str | Path) -> Path:
        path = Path(path).expanduser()
        return (path if path.is_absolute() else self.cwd / path).resolve()


__all__ = ["Workspace", "RepoState", "IndexJob", "RepoNotFound", "find_repo_root",
           "unsafe_to_index"]
