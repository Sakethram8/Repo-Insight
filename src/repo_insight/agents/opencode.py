# agents/opencode.py
"""OpenCode: servers under `mcp` in `opencode.json`, plus a guide in `instructions`.

OpenCode never shows the model an MCP server's own instructions, and its system
prompt tells the model to prefer its Glob and Grep tools. On 5 Nov 2026 a run with
the server connected made no Repo-Insight call at all. A file listed under
`instructions` is put into the system prompt, so the connector writes the guide
next to OpenCode's config and lists it there.

User scope only: the guide's path is this machine's, and must not end up in a
repository's committed config. OpenCode starts servers in the folder it was
opened in, and the server finds the repository from there.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import USER, FileConnector, JsonServers, Outcome, ServerSpec, _write

GUIDE_NAME = "repo-insight.md"
PLUGIN_NAME = "repo-insight.js"

# After an edit, the map's callers and tests of what changed, appended to the edit
# tool's own result. OpenCode passes that result object to `tool.execute.after` and
# then hands the same object to the model.
_PLUGIN = """\
// Written by `repo-insight connect`; `repo-insight connect --agent opencode --remove` deletes it.
// After a read or grep: where the functions shown sit, their callers and top test.
// After an edit: what calls the changed definitions, and the tests most about them.
import { spawnSync } from "node:child_process";

const PYTHON = %(python)s;
const ENV = %(env)s;
const EDITS = new Set(["edit", "write", "apply_patch", "multiedit", "patch"]);
const LOOKS = new Set(["read", "grep"]);

export const RepoInsight = async ({ directory }) => ({
  "tool.execute.after": async (input, output) => {
    const hook = EDITS.has(input.tool) ? "checked" : LOOKS.has(input.tool) ? "annotate" : null;
    if (!hook || !output || typeof output.output !== "string") return;
    try {
      const done = spawnSync(PYTHON, ["-m", "repo_insight.hooks", hook, "--plain"], {
        input: JSON.stringify({ cwd: directory, tool_name: input.tool, tool_input: input.args || {},
                                output: hook === "annotate" ? output.output : undefined }),
        env: { ...process.env, ...ENV }, encoding: "utf8", timeout: 30000,
      });
      const text = (done.stdout || "").trim();
      if (done.status === 0 && text) output.output += "\\n\\n" + text;
    } catch (error) {
      // A hook never stops the agent.
    }
  },
});
"""


def _guide_text() -> str:
    from ..mcp import AGENT_GUIDE
    return AGENT_GUIDE


class OpenCode(FileConnector):
    id = "opencode"
    display_name = "OpenCode"
    scopes = (USER,)
    binaries = ("opencode",)
    home_markers = (".opencode/bin/opencode", ".config/opencode")
    format = JsonServers("mcp")

    @property
    def config_dir(self) -> Path:
        config = self.host.environ.get("XDG_CONFIG_HOME")
        return (Path(config) if config else self.host.home / ".config") / "opencode"

    @property
    def guide_path(self) -> Path:
        return self.config_dir / GUIDE_NAME

    @property
    def plugin_path(self) -> Path:
        return self.config_dir / "plugin" / PLUGIN_NAME

    @staticmethod
    def plugin_text(spec: ServerSpec) -> str:
        import json
        return _PLUGIN % {"python": json.dumps(spec.command), "env": json.dumps(dict(spec.env))}

    def config_path(self, scope: str, repo_root: Path) -> Path:
        jsonc = self.config_dir / "opencode.jsonc"
        return jsonc if jsonc.exists() else self.config_dir / "opencode.json"

    def render(self, spec: ServerSpec, scope: str) -> dict:
        entry: dict[str, Any] = {"type": "local", "command": [spec.command, *spec.args],
                                 "enabled": True}
        if spec.env:
            entry["environment"] = dict(spec.env)
        return entry

    def install(self, spec: ServerSpec, scope: str, repo_root: Path,
                dry_run: bool = False, hooks: bool = False) -> Outcome:
        self._check_scope(scope)
        spec, notes = self.spec_for(spec, scope, repo_root)
        entry = self.render(spec, scope)
        guide = str(self.guide_path)
        guide_stale = (not self.guide_path.exists()
                       or self.guide_path.read_text(encoding="utf-8") != _guide_text())

        def change(doc: dict) -> str:
            action = self._put(doc, spec.name, entry)
            listed = doc.get("instructions")
            if not isinstance(listed, list):
                listed = doc["instructions"] = [] if listed is None else [listed]
            if guide not in listed:
                listed.append(guide)
                action = "updated" if action == "unchanged" else action
            return action

        outcome = self._edit(self.config_path(scope, repo_root), scope, dry_run, change)
        if outcome.action == "manual":
            outcome.snippet = (self.format.snippet(spec.name, entry)
                               + f'\nand list the guide under "instructions": ["{guide}"]')
        if outcome.ok and guide_stale:
            if not dry_run:
                original = self.guide_path.read_text(encoding="utf-8") if self.guide_path.exists() else ""
                _write(self.guide_path, original, _guide_text())
            if outcome.action == "unchanged":
                outcome.action = "updated"
            outcome.notes.append(f"guide for the model: {guide}")
        plugin = self.plugin_text(spec)
        if outcome.ok and not hooks:
            # Hooks are opt-in: a plugin this wrote before goes.
            if self.plugin_path.exists() and self.plugin_path.read_text(encoding="utf-8").startswith(_PLUGIN[:40]):
                if not dry_run:
                    self.plugin_path.unlink()
                if outcome.action == "unchanged":
                    outcome.action = "updated"
                outcome.notes.append(f"read and edit hooks removed: {self.plugin_path}")
        elif outcome.ok and (not self.plugin_path.exists() or self.plugin_path.read_text(encoding="utf-8") != plugin):
            if not dry_run:
                original = self.plugin_path.read_text(encoding="utf-8") if self.plugin_path.exists() else ""
                _write(self.plugin_path, original, plugin)
            if outcome.action == "unchanged":
                outcome.action = "updated"
            outcome.notes.append(f"after each edit, callers and tests of what changed: {self.plugin_path}")
        outcome.notes = notes + outcome.notes
        return outcome

    def remove(self, scope: str, repo_root: Path, dry_run: bool = False,
               name: str = "repo-insight") -> Outcome:
        self._check_scope(scope)
        guide = str(self.guide_path)

        def change(doc: dict) -> str:
            action = self._delete(doc, name)
            listed = doc.get("instructions")
            if isinstance(listed, list) and guide in listed:
                listed.remove(guide)
                if not listed:
                    del doc["instructions"]
                action = "removed"
            return action

        outcome = self._edit(self.config_path(scope, repo_root), scope, dry_run, change)
        for written in (self.guide_path, self.plugin_path):
            if outcome.ok and written.exists():
                if not dry_run:
                    written.unlink()
                outcome.action = "removed"
        return outcome

    def _put(self, doc: Any, name: str, entry: dict) -> str:
        existing = self.format.get(doc, name)
        if existing == entry:
            return "unchanged"
        self.format.put(doc, name, entry)
        return "updated" if existing is not None else "created"
