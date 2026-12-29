# agents/claude_code.py
"""Claude Code.

Project scope is `.mcp.json` in the repository, edited directly. User scope
lives in `~/.claude.json`, a state file Claude Code rewrites while it runs, so
that one goes through `claude mcp add` / `claude mcp remove` instead.
"""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Optional

from .base import (PROJECT, SERVER_NAME, USER, FileConnector, JsonServers, Outcome, ServerSpec, Unwritable,
                   _write, same_entry)

HOOK_MODULE = "repo_insight.hooks"
EDIT_TOOLS = "Edit|Write|MultiEdit"


class ClaudeCode(FileConnector):
    id = "claude"
    display_name = "Claude Code"
    aliases = ("claude-code",)
    scopes = (PROJECT, USER)
    binaries = ("claude",)
    home_markers = (".claude",)
    format = JsonServers("mcpServers")

    def config_path(self, scope: str, repo_root: Path) -> Path:
        if scope == PROJECT:
            return repo_root / ".mcp.json"
        return self.host.home / ".claude.json"

    def spec_for(self, spec: ServerSpec, scope: str, repo_root: Path) -> tuple[ServerSpec, list[str]]:
        # Claude Code starts project servers in the project root, so the
        # project entry can say "." and stay valid if the repository moves.
        if scope == PROJECT:
            return spec.pinned("."), []
        return super().spec_for(spec, scope, repo_root)

    # -- hooks: a briefing on a new task, and callers and tests after an edit ---

    def settings_path(self, scope: str, repo_root: Path) -> Path:
        # Project scope: the local settings file, which Claude Code keeps out of git,
        # because the hook names this machine's interpreter.
        if scope == PROJECT:
            return repo_root / ".claude" / "settings.local.json"
        return self.host.home / ".claude" / "settings.json"

    def _set_hooks(self, spec: ServerSpec, scope: str, repo_root: Path, dry_run: bool,
                   briefing: bool, checked: bool) -> list[str]:
        """Write the hooks wanted and take out the ones not; what changed, in words."""
        path = self.settings_path(scope, repo_root)
        original = path.read_text(encoding="utf-8") if path.exists() else ""
        try:
            doc = JsonServers().parse(original) if original.strip() else {}
        except Unwritable:
            return [f"{path} has comments; the hooks were not added"] if briefing or checked else []
        hooks = doc.setdefault("hooks", {}) if isinstance(doc.get("hooks", {}), dict) else None
        if hooks is None:
            return []
        notes = []
        for event, matcher, name, wanted, says in (
                ("UserPromptSubmit", None, "brief", briefing, "the places a task names"),
                ("PostToolUse", EDIT_TOOLS, "checked", checked, "after each edit, callers and tests of what changed")):
            groups = [g for g in hooks.get(event, []) if isinstance(g, dict)]
            kept = [g for g in groups if not any(f"{HOOK_MODULE} {name}" in str(h.get("command", ""))
                                                 for h in g.get("hooks", []) if isinstance(h, dict))]
            if wanted:
                command = (f"{json.dumps(spec.hook_python)} -m {HOOK_MODULE} {name}"
                           + (f" --tools=mcp__{spec.name}__" if name == "brief" else ""))
                group = {"hooks": [{"type": "command", "command": command, "timeout": 30}]}
                kept.append({"matcher": matcher, **group} if matcher else group)
            if kept == groups:
                continue
            if kept:
                hooks[event] = kept
            else:
                hooks.pop(event, None)
            notes.append(f"{says}: {path}" if wanted else f"{name} hook removed from {path}")
        if not hooks:
            doc.pop("hooks", None)
        if notes and not dry_run:
            if doc:
                _write(path, original, json.dumps(doc, indent=2) + "\n")
            elif path.exists():
                path.unlink()
        return notes

    def install(self, spec: ServerSpec, scope: str, repo_root: Path,
                dry_run: bool = False, hooks: bool = False, briefing: bool = True) -> Outcome:
        """The server, the briefing on a new task, and with *hooks* the after-edit hook.
        One not wanted that an earlier run wrote is taken out."""
        outcome = self._install_server(spec, scope, repo_root, dry_run)
        if outcome.ok and outcome.action != "manual":
            notes = self._set_hooks(self.spec_for(spec, scope, repo_root)[0] if scope == USER else spec,
                                    scope, repo_root, dry_run, briefing=briefing, checked=hooks)
            outcome.notes += notes
            if notes and outcome.action == "unchanged":
                outcome.action = "updated"
        return outcome

    def remove(self, scope: str, repo_root: Path, dry_run: bool = False,
               name: str = SERVER_NAME) -> Outcome:
        outcome = self._remove_server(scope, repo_root, dry_run, name)
        notes = self._set_hooks(ServerSpec.local(), scope, repo_root, dry_run, briefing=False, checked=False)
        outcome.notes += notes
        if notes and outcome.action == "absent":
            outcome.action = "removed"
        return outcome

    def _install_server(self, spec: ServerSpec, scope: str, repo_root: Path,
                        dry_run: bool = False) -> Outcome:
        if scope == PROJECT:
            return super().install(spec, scope, repo_root, dry_run)
        self._check_scope(scope)
        spec, notes = self.spec_for(spec, scope, repo_root)
        entry = self.render(spec, scope)
        existing = self.registered(scope, repo_root, spec.name)

        env_flags = [flag for key, value in spec.env.items() for flag in ("-e", f"{key}={value}")]
        add = [self._claude(), "mcp", "add", "-s", USER, *env_flags, spec.name,
               "--", spec.command, *spec.args]
        outcome = Outcome(agent=self.id, scope=scope, target=shlex.join(add), action="",
                          notes=notes, dry_run=dry_run)

        if same_entry(existing, entry):
            outcome.action = "unchanged"
            return outcome
        outcome.action = "updated" if existing else "created"
        if not self.host.which("claude"):
            outcome.action = "manual"
            outcome.snippet = shlex.join(add)
            outcome.notes.append("claude is not on PATH; run this command yourself")
            return outcome
        if dry_run:
            return outcome

        if existing:
            self.host.run([self._claude(), "mcp", "remove", "-s", USER, spec.name])
        result = self.host.run(add)
        if result.returncode != 0:
            outcome.action = "failed"
            outcome.notes.append((result.stderr or result.stdout).strip())
        return outcome

    def _remove_server(self, scope: str, repo_root: Path, dry_run: bool = False,
                       name: str = SERVER_NAME) -> Outcome:
        if scope == PROJECT:
            return super().remove(scope, repo_root, dry_run, name)
        self._check_scope(scope)
        command = [self._claude(), "mcp", "remove", "-s", USER, name]
        outcome = Outcome(agent=self.id, scope=scope, target=shlex.join(command), action="",
                          dry_run=dry_run)
        if self.registered(scope, repo_root, name) is None:
            outcome.action = "absent"
        elif not self.host.which("claude"):
            outcome.action = "manual"
            outcome.snippet = shlex.join(command)
        elif dry_run:
            outcome.action = "removed"
        else:
            result = self.host.run(command)
            outcome.action = "removed" if result.returncode == 0 else "failed"
            if result.returncode != 0:
                outcome.notes.append((result.stderr or result.stdout).strip())
        return outcome

    def registered(self, scope: str, repo_root: Path, name: str = SERVER_NAME) -> Optional[dict]:
        if scope == PROJECT:
            return super().registered(scope, repo_root, name)
        path = self.config_path(scope, repo_root)
        try:
            found = (json.loads(path.read_text(encoding="utf-8")).get("mcpServers") or {}).get(name)
        except (OSError, ValueError, AttributeError):
            return None
        return found if isinstance(found, dict) else None

    def _claude(self) -> str:
        return self.host.which("claude") or "claude"
