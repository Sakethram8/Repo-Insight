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

# The plugin adds the places a session's first task names, from the map, before the
# model has chosen any tool: it is the one delivery that does not depend on that choice.
# With LOOKING on (`--with-hooks`) it also adds callers and tests to the results of reads,
# greps and edits. OpenCode passes the message's parts, and a tool's result, to the hook
# and then hands the same objects to the model.
_PLUGIN = """\
// Written by `repo-insight connect`; `repo-insight connect --agent opencode --remove` deletes it.
// On a session's first message that names code: those places, from the code map.
// A read of a whole long file is answered with its outline; one with a range is left alone.
// After an edit that changed a function's parameters: the calls to it not edited yet.
// When the conversation is summarised, the user's task is kept word for word.
// With LOOKING, after a read or grep: where the functions shown sit, their callers and top
// test; after an edit: what calls the changed definitions, and the tests most about them.
import { spawnSync } from "node:child_process";

const PYTHON = %(python)s;
const ENV = %(env)s;
const TOOLS = %(tools)s;
const BRIEFING = %(briefing)s;
const LOOKING = %(looking)s;
const MARK = %(mark)s;
const briefed = new Set();
const kept = new Map();                 // session -> its task, between the call for a summary and the summary
const EDITS = new Set(["edit", "write", "apply_patch", "multiedit", "patch"]);
const LOOKS = new Set(["read", "grep"]);

export const RepoInsight = async ({ directory, client }) => ({
  "chat.message": async (input, output) => {
    if (!BRIEFING || briefed.has(input.sessionID)) return;
    const part = (output.parts || []).filter((p) => p.type === "text" && !p.synthetic).at(-1);
    if (!part) return;
    try {
      // A continued session runs in a new process: what was said is in its messages.
      const past = await client.session.messages({ path: { id: input.sessionID } });
      if (JSON.stringify((past && past.data) || []).includes(MARK)) {
        briefed.add(input.sessionID);
        return;
      }
    } catch (error) {
      // Not known: at worst it is told twice.
    }
    try {
      const done = spawnSync(PYTHON, ["-m", "repo_insight.hooks", "brief", "--plain", "--tools=" + TOOLS], {
        input: JSON.stringify({ cwd: directory, prompt: part.text }),
        env: { ...process.env, ...ENV }, encoding: "utf8", timeout: 20000,
      });
      const text = (done.stdout || "").trim();
      if (done.status === 0 && text) {
        part.text += "\\n\\n" + text;
        briefed.add(input.sessionID);
      }
    } catch (error) {
      // A hook never stops the agent.
    }
  },
  "experimental.session.compacting": async (input, output) => {
    // The conversation is about to be replaced by a summary: the task goes in word for word.
    if (!BRIEFING) return;
    try {
      const past = await client.session.messages({ path: { id: input.sessionID } });
      const asked = ((past && past.data) || []).filter((m) => m.info && m.info.role === "user")
        .map((m) => (m.parts || []).filter((p) => p.type === "text" && !p.synthetic).map((p) => p.text).join("\\n").split(MARK)[0].trim())
        .filter((text) => text);
      if (!asked.length) return;
      // Asked to copy it, a small model left the wanted form of answer out of 8 summaries in 9:
      // so it is added to the finished summary instead.
      kept.set(input.sessionID, asked.filter((text, i) => i === 0 || i === asked.length - 1)
        .map((text) => text.length > 8000 ? text.slice(0, 5000) + "\\n…\\n" + text.slice(-3000) : text).join("\\n\\n---\\n\\n"));
    } catch (error) {
      // A hook never stops the agent.
    }
  },
  "experimental.text.complete": async (input, output) => {
    const task = kept.get(input.sessionID);
    if (!task || !output || typeof output.text !== "string") return;
    kept.delete(input.sessionID);
    output.text += "\\n\\n## The user's request, word for word\\n" + task;
  },
  "tool.execute.after": async (input, output) => {
    const args = input.args || {};
    if (BRIEFING && input.tool === "read" && !args.offset && !args.limit && output
        && typeof output.output === "string" && output.output.length > 12000) {
      try {
        const done = spawnSync(PYTHON, ["-m", "repo_insight.hooks", "outline", "--plain", "--tools=" + TOOLS], {
          input: JSON.stringify({ cwd: directory, tool_name: input.tool, tool_input: args }),
          env: { ...process.env, ...ENV }, encoding: "utf8", timeout: 20000,
        });
        const text = (done.stdout || "").trim();
        if (done.status === 0 && text && text.length < output.output.length / 2) {
          output.output = text;
          return;
        }
      } catch (error) {
        // A hook never stops the agent.
      }
    }
    if (BRIEFING && EDITS.has(input.tool) && output && typeof output.output === "string") {
      // A function's parameters changed: the calls no edit has reached yet.
      try {
        const done = spawnSync(PYTHON, ["-m", "repo_insight.hooks", "left", "--plain"], {
          input: JSON.stringify({ cwd: directory, tool_name: input.tool, tool_input: args }),
          env: { ...process.env, ...ENV }, encoding: "utf8", timeout: 20000,
        });
        const text = (done.stdout || "").trim();
        if (done.status === 0 && text) output.output += "\\n\\n" + text;
      } catch (error) {
        // A hook never stops the agent.
      }
    }
    if (!LOOKING) return;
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


def _guide_text(server: str = "repo-insight") -> str:
    """The guide, with the names OpenCode gives a server's tools: `repo-insight_read_symbol`."""
    from ..mcp import agent_guide
    return agent_guide(f"{server}_")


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
    def plugin_text(spec: ServerSpec, looking: bool = False, briefing: bool = True) -> str:
        import json

        from ..hooks import BRIEF_MARK
        return _PLUGIN % {"mark": json.dumps(BRIEF_MARK), "python": json.dumps(spec.hook_python), "env": json.dumps(dict(spec.env)),
                          "looking": json.dumps(looking), "briefing": json.dumps(briefing),
                          "tools": json.dumps(f"{spec.name}_")}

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
                dry_run: bool = False, hooks: bool = False, briefing: bool = True) -> Outcome:
        self._check_scope(scope)
        spec, notes = self.spec_for(spec, scope, repo_root)
        entry = self.render(spec, scope)
        guide = str(self.guide_path)
        guide_stale = (not self.guide_path.exists()
                       or self.guide_path.read_text(encoding="utf-8") != _guide_text(spec.name))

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
                _write(self.guide_path, original, _guide_text(spec.name))
            if outcome.action == "unchanged":
                outcome.action = "updated"
            outcome.notes.append(f"guide for the model: {guide}")
        plugin = self.plugin_text(spec, looking=hooks, briefing=briefing)
        if outcome.ok and not (hooks or briefing):
            # Nothing for it to do: a plugin this wrote before goes.
            if self.plugin_path.exists() and self.plugin_path.read_text(encoding="utf-8").startswith(_PLUGIN[:40]):
                if not dry_run:
                    self.plugin_path.unlink()
                if outcome.action == "unchanged":
                    outcome.action = "updated"
                outcome.notes.append(f"plugin removed: {self.plugin_path}")
        elif outcome.ok and (not self.plugin_path.exists() or self.plugin_path.read_text(encoding="utf-8") != plugin):
            if not dry_run:
                original = self.plugin_path.read_text(encoding="utf-8") if self.plugin_path.exists() else ""
                _write(self.plugin_path, original, plugin)
            if outcome.action == "unchanged":
                outcome.action = "updated"
            outcome.notes.append(" and ".join(
                ["the places a task names, and outlines for reads of whole long files"] * briefing
                + ["callers and tests after reads and edits"] * hooks) + f": {self.plugin_path}")
            if not (self.plugin_path.parent.parent / "node_modules").is_dir():
                # OpenCode fetches its plugin package once and waits for it whenever a
                # plugin exists: 72 s per start measured offline, nothing once it is there.
                outcome.notes.append("OpenCode downloads its own plugin package the next time it starts; "
                                     "offline, each start waits about a minute until it has "
                                     "(`--no-briefing` avoids that)")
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
