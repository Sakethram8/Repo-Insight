# benchmarks/agent/runner.py
"""Run one agent on one task and turn its transcript into numbers.

The two arms of a rung get the same prompt, the same model, the same caps and
the same built-in tools. The only difference is the MCP configuration: one
server, or none. The Repo-Insight server introduces itself through its own
`instructions`, as it would for any user.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Optional

from .ladder import Arm
from .tasks import Task

SERVER_NAME = "repo-insight"
MAP_TOOL_PREFIX = f"mcp__{SERVER_NAME}__"
READ_ONLY_TOOLS = ["Read", "Grep", "Glob"]      # no shell, no edits, no web: the fix is on GitHub
EDIT_TOOLS = [*READ_ONLY_TOOLS, "Edit", "Write"]
MAX_FILES = 5
STAGES = ("localisation", "end-to-end")

LOCALISE_PROMPT = """\
You are in a checkout of the {repo} repository, as it was just before the issue below was fixed.

Find where the fix belongs. Do not edit anything. Name the existing source files, and the \
functions or classes inside them, that have to change to resolve the issue. Leave tests out.

You have at most {max_turns} turns, so answer before they run out. End your reply with exactly \
one JSON object in a ```json block, most likely file first, at most {max_files} files:

{{"files": ["path/from/repo/root.py"], "functions": ["path/from/repo/root.py::ClassName.method"]}}

<issue>
{issue}
</issue>
"""

FIX_PROMPT = """\
You are in a checkout of the {repo} repository, as it was just before the issue below was fixed.

Resolve the issue by editing the repository's source files. Make the smallest change that fixes \
it, in keeping with the surrounding code. Do not add or change tests; hidden tests will check \
your fix. You cannot run code here, so read carefully before you edit.

You have at most {max_turns} turns. Your edits are what counts: make them before the turns run out.

<issue>
{issue}
</issue>
"""

_JSON_BLOCK = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)
_INFRA = re.compile(r"rate.?limit|usage limit|overloaded|invalid api key|not logged in|"
                    r"authentication|credit balance|quota|connection error|ECONN|timed? ?out", re.I)


@dataclass
class RunRecord:
    task: str
    arm: str
    rung: int
    with_map: bool
    repeat: int
    agent: str = ""
    status: str = "infra_error"    # ok | max_turns | max_budget | agent_error | infra_error | timeout
    detail: str = ""
    answered: bool = False
    answer_files: list[str] = field(default_factory=list)
    answer_functions: list[str] = field(default_factory=list)
    turns: int = 0
    cost_usd: float = 0.0
    self_hosted: bool = False      # our own model server: paid by the hour, so cost_usd stays 0
    input_tokens: int = 0          # everything the model read: fresh, cache writes and cache reads
    output_tokens: int = 0
    wall_seconds: float = 0.0
    tool_calls: dict[str, int] = field(default_factory=dict)
    map_calls: int = 0
    map_offered: bool = False      # the agent was shown Repo-Insight's tools at start-up
    denied: int = 0                # tool calls the permission system refused
    files_opened: list[str] = field(default_factory=list)
    first_gold_seen: Optional[int] = None     # tool call after which a gold file had been shown
    first_gold_opened: Optional[int] = None   # tool call in which the agent itself named one
    model: str = ""
    transcript: str = ""
    patch_file: str = ""           # end to end: the agent's edits, as a diff against the base commit

    @property
    def key(self) -> tuple:
        return (self.task, self.arm, self.repeat)

    def to_dict(self) -> dict:
        return asdict(self)


# -- the prompt and the answer ----------------------------------------------

def localise_prompt(task: Task, arm: Arm, stage: str = "localisation") -> str:
    template = FIX_PROMPT if stage == "end-to-end" else LOCALISE_PROMPT
    return template.format(repo=task.repo, max_turns=arm.max_turns, max_files=MAX_FILES,
                           issue=task.problem_statement.strip())


def parse_answer(text: str, worktree: Optional[Path] = None) -> tuple[list[str], list[str], bool]:
    """(files, functions, answered) from the agent's last message."""
    blocks = _JSON_BLOCK.findall(text or "")
    candidates = list(reversed(blocks))
    if not candidates and text:
        start = text.rfind('{"files"')
        if start >= 0:
            candidates = [text[start:text.find("}", start) + 1]]
    for raw in candidates:
        try:
            data = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(data, dict) or not isinstance(data.get("files"), list):
            continue
        files = _unique(_clean_path(f, worktree) for f in data["files"] if isinstance(f, str))
        functions = [f for f in data.get("functions") or [] if isinstance(f, str)]
        functions = _unique(f"{_clean_path(f.split('::', 1)[0], worktree)}::{f.split('::', 1)[1]}"
                            if "::" in f else f for f in functions)
        return files[:MAX_FILES], functions, True
    return [], [], False


def _clean_path(path: str, worktree: Optional[Path]) -> str:
    path = path.strip().replace("\\", "/")
    if worktree is not None:
        for prefix in (worktree.as_posix(), worktree.resolve().as_posix()):
            same = path.lower().startswith(prefix.lower()) if os.name == "nt" else path.startswith(prefix)
            if same:                           # Windows paths ignore case
                path = path[len(prefix):]
    while path.startswith(("./", "/")):
        path = path[2:] if path.startswith("./") else path[1:]
    return path


def _unique(items: Iterable[str]) -> list[str]:
    seen: dict[str, None] = {}
    for item in items:
        if item:
            seen.setdefault(item)
    return list(seen)


# -- the agent ---------------------------------------------------------------

class ClaudeCode:
    """Claude Code, headless. The prompt goes in on stdin: several of its options
    take a list, and would swallow a prompt given as an argument."""

    name = "claude-code"
    # Drops the tools that run code, ignores the user's own settings files, and
    # keeps the file tools inside the checkout. The same for both arms.
    isolation = ["--restricted", "--strict-mcp-config", "--no-session-persistence"]

    def __init__(self, binary: Optional[list[str]] = None, embed: bool = False, name: str = "claude-code",
                 base_url: Optional[str] = None, stage: str = "localisation"):
        self.binary = binary or ["claude"]
        self.embed = embed
        self.name = name
        self.base_url = base_url
        self.stage = stage
        self.tools = EDIT_TOOLS if stage == "end-to-end" else READ_ONLY_TOOLS

    def environment(self, arm: Arm, environ: Optional[dict] = None) -> dict:
        """The agent's environment. With a base URL, every request goes to that
        server and none to Anthropic: the sign-in is dropped, and the background
        model Claude Code uses for small jobs is the arm's model too."""
        env = agent_environment(environ)
        if not self.base_url:
            return env
        for key in ("ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CODE_USE_BEDROCK",
                    "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY"):
            env.pop(key, None)
        env.update({"ANTHROPIC_BASE_URL": self.base_url,
                    "ANTHROPIC_AUTH_TOKEN": env.get("ANTHROPIC_AUTH_TOKEN") or "local",
                    "ANTHROPIC_SMALL_FAST_MODEL": arm.model,
                    "ANTHROPIC_DEFAULT_HAIKU_MODEL": arm.model,
                    "ANTHROPIC_DEFAULT_SONNET_MODEL": arm.model,
                    "ANTHROPIC_DEFAULT_OPUS_MODEL": arm.model,
                    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"})
        return env

    def version(self) -> str:
        try:
            return subprocess.run([*self.binary, "--version"], capture_output=True, text=True,
                                  timeout=30, encoding="utf-8", errors="replace").stdout.strip()[:80]
        except (OSError, subprocess.TimeoutExpired):
            return ""

    def mcp_config(self, worktree: Path, with_map: bool) -> dict:
        if not with_map:
            return {"mcpServers": {}}
        return {"mcpServers": {SERVER_NAME: {
            "command": sys.executable,
            "args": ["-m", "repo_insight.mcp", "--repo", str(worktree)],
            # The operator's own Repo-Insight settings must not leak into a run.
            "env": {"XDG_CONFIG_HOME": str(worktree / ".repo-insight" / "no-user-config"),
                    "REPO_INSIGHT_EMBED_BACKEND": "auto" if self.embed else "none"},
        }}}

    def settings(self, arm: Arm) -> Optional[dict]:
        """Claude Code hooks for the arms that deliver the map without a tool call."""
        hooks: dict = {}
        command = f"{sys.executable} -m repo_insight.hooks"
        if arm.brief:
            hooks["UserPromptSubmit"] = [{"hooks": [{"type": "command", "command": f"{command} brief"}]}]
        if arm.annotate:
            hooks["PostToolUse"] = [{"matcher": "Read|Grep",
                                     "hooks": [{"type": "command", "command": f"{command} annotate"}]}]
        return {"hooks": hooks} if hooks else None

    def command(self, arm: Arm, config_path: Path, settings_path: Optional[Path] = None) -> list[str]:
        # A model we serve ourselves has no budget the agent CLI can judge: it prices
        # unknown models at Claude's rates, and its $2 cap stopped 8 gpt-oss runs (all
        # with the map) before they answered. The turn limit still bounds every run.
        budget = [] if self.base_url else ["--max-budget-usd", f"{arm.max_budget_usd:g}"]
        argv = [*self.binary, "-p", "--output-format", "stream-json", "--verbose",
                "--model", arm.model, "--max-turns", str(arm.max_turns), *budget,
                "--mcp-config", str(config_path), *self.isolation,
                "--tools", ",".join(self.tools),
                "--allowedTools", ",".join([*self.tools, f"mcp__{SERVER_NAME}"])]
        if arm.effort:
            argv += ["--effort", arm.effort]
        if settings_path is not None:
            # Hook events in the transcript: a record of what each hook gave the agent.
            argv += ["--settings", str(settings_path), "--include-hook-events"]
        return argv


# How the agent signs in or reaches its provider. Everything else named CLAUDE* is
# one session's state, and a benchmark started from inside an agent session (as
# this one was first run) would hand it on: its effort level, its session id, its
# messaging socket.
_KEPT = ("CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX",
         "CLAUDE_CODE_USE_FOUNDRY", "CLAUDE_CONFIG_DIR")


def agent_environment(environ: Optional[dict] = None) -> dict:
    environ = dict(os.environ if environ is None else environ)
    return {key: value for key, value in environ.items()
            if not key.startswith("CLAUDE") or key in _KEPT}


def run_once(agent: ClaudeCode, task: Task, arm: Arm, repeat: int, worktree: Path,
             out_dir: Path, timeout: int = 1200) -> RunRecord:
    """One headless run. Never raises for something the agent did; the record says what happened."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{arm.name}-{repeat}"
    config_path = out_dir / f"{stem}.mcp.json"
    config_path.write_text(json.dumps(agent.mcp_config(worktree, arm.with_map), indent=2), encoding="utf-8")
    settings = agent.settings(arm) if arm.with_map else None
    settings_path = None
    if settings:
        settings_path = out_dir / f"{stem}.settings.json"
        settings_path.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    transcript = out_dir / f"{stem}.jsonl"
    record = RunRecord(task=task.instance_id, arm=arm.name, rung=arm.rung, with_map=arm.with_map,
                       repeat=repeat, agent=agent.name, transcript=str(transcript))
    started = time.perf_counter()
    try:
        with transcript.open("w", encoding="utf-8") as log, (out_dir / f"{stem}.stderr").open("w", encoding="utf-8") as errors:
            subprocess.run(agent.command(arm, config_path, settings_path),
                           input=localise_prompt(task, arm, agent.stage),
                           stdout=log, stderr=errors, text=True, cwd=worktree, timeout=timeout,
                           env=agent.environment(arm), encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        record.status, record.detail = "timeout", f"killed after {timeout}s"
    except OSError as exc:
        record.detail = f"could not start the agent: {exc}"
        return record
    record.wall_seconds = round(time.perf_counter() - started, 1)
    timed_out = record.status == "timeout"
    read_transcript(transcript, record, task.gold_files, worktree)
    if timed_out:
        record.status = "timeout"
    if agent.stage == "end-to-end":
        keep_patch(record, worktree, out_dir / f"{stem}.diff")
    if agent.base_url:
        # Claude Code prices a model it does not know at its own rates, but our own
        # server bills by the hour, not the token: that figure is not money spent.
        record.self_hosted, record.cost_usd = True, 0.0
    return record


def keep_patch(record: RunRecord, worktree: Path, target: Path) -> None:
    """Save the agent's edits as a diff, score the files and functions it changed
    as its answer, and put the checkout back for the next run."""
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(worktree), *args], capture_output=True, text=True,
                              check=True, encoding="utf-8", errors="replace").stdout
    # The map's folder keeps its own .gitignore visible on purpose, so it is left
    # out by name: it is not part of the fix, and it must survive the clean-up.
    outside_map = ["--", ".", ":(exclude).repo-insight"]
    git("add", "--all", "--intent-to-add", *outside_map)     # new files show up in the diff too
    patch = git("diff", "--no-color", "--no-ext-diff", *outside_map)
    git("reset", "--quiet", "--hard")
    git("clean", "-fdq", "--exclude", ".repo-insight")
    target.write_text(patch, encoding="utf-8")
    record.patch_file = str(target)
    from .tasks import _is_test_path, changed_lines, gold_functions
    record.answered = bool(patch.strip())
    record.answer_files = [path for path in changed_lines(patch) if not _is_test_path(path)]
    record.answer_functions = gold_functions(worktree, patch)


# -- reading a transcript ------------------------------------------------------

def read_transcript(path: Path, record: RunRecord, gold_files: list[str],
                    worktree: Optional[Path] = None) -> RunRecord:
    """Fill *record* from a Claude Code stream-json transcript."""
    final: Optional[dict] = None
    last_text = ""
    calls = 0
    for event in _events(path):
        kind = event.get("type")
        if kind == "system" and event.get("subtype") == "init":
            record.model = event.get("model", "")
            record.map_offered = any(str(tool).startswith(MAP_TOOL_PREFIX) for tool in event.get("tools", []))
        elif kind == "assistant":
            for block in (event.get("message") or {}).get("content") or []:
                if block.get("type") == "text" and block.get("text", "").strip():
                    last_text = block["text"]
                elif block.get("type") == "tool_use":
                    calls += 1
                    name = block.get("name", "?")
                    record.tool_calls[name] = record.tool_calls.get(name, 0) + 1
                    record.map_calls += name.startswith(MAP_TOOL_PREFIX)
                    given = json.dumps(block.get("input") or {}).replace("\\\\", "/")   # C:\\x\\y → C:/x/y
                    opened = (block.get("input") or {}).get("file_path")
                    if name == "Read" and isinstance(opened, str):
                        record.files_opened.append(_clean_path(opened, worktree))
                    if record.first_gold_opened is None and any(g in given for g in gold_files):
                        record.first_gold_opened = calls
        elif kind == "user":
            content = (event.get("message") or {}).get("content")
            shown = json.dumps(content) if not isinstance(content, str) else content
            if record.first_gold_seen is None and calls and any(g in shown for g in gold_files):
                record.first_gold_seen = calls
        elif kind == "result":
            final = event
    record.files_opened = _unique(record.files_opened)

    if final is None:
        record.status = "infra_error"
        record.detail = record.detail or "the agent exited without a result"
        return record
    usage = final.get("usage") or {}
    record.turns = int(final.get("num_turns") or 0)
    record.cost_usd = float(final.get("total_cost_usd") or 0.0)
    record.input_tokens = sum(int(usage.get(k) or 0) for k in
                              ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    record.output_tokens = int(usage.get("output_tokens") or 0)
    record.denied = len(final.get("permission_denials") or [])
    text = final.get("result") if isinstance(final.get("result"), str) else ""
    record.answer_files, record.answer_functions, record.answered = parse_answer(text or last_text, worktree)
    if not record.answered and last_text:
        record.answer_files, record.answer_functions, record.answered = parse_answer(last_text, worktree)

    subtype = final.get("subtype", "")
    if subtype == "success" and not final.get("is_error"):
        record.status = "ok"
    elif subtype == "error_max_turns":
        record.status = "max_turns"
    elif subtype == "error_max_budget_usd":
        record.status = "max_budget"
    else:
        problem = " ".join([text or "", *map(str, final.get("errors") or [])]).strip()
        record.status = "infra_error" if _INFRA.search(problem) or not record.turns else "agent_error"
        record.detail = problem[:300] or subtype
    return record


def _events(path: Path) -> Iterable[dict]:
    try:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line.startswith("{"):
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(event, dict):
                        yield event
    except OSError:
        return
