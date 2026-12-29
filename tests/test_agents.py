"""Registering the server with coding agents — without breaking their configs."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest
import tomlkit

from repo_insight.agents import (
    BACKUP_SUFFIX, PROJECT, USER, ClaudeCode, Codex, Cursor, Gemini, Host, ServerSpec, VSCode,
    Windsurf, connectors, generic_snippets, get_connector,
)
from repo_insight.agents.base import _strip_jsonc

PYTHON = "/opt/py/bin/python"


class FakeHost(Host):
    """A home directory in tmp, a PATH we choose, and a recorded `run`."""

    def __init__(self, home: Path, binaries: dict[str, str] | None = None,
                 environ: dict[str, str] | None = None, platform: str = "linux",
                 returncode: int = 0):
        super().__init__(home=home, environ=environ or {}, platform=platform)
        self.binaries = binaries or {}
        self.commands: list[list[str]] = []
        self.returncode = returncode
        self.which = self.binaries.get
        self.run = self._run

    def _run(self, argv: list[str]) -> subprocess.CompletedProcess:
        self.commands.append(argv)
        return subprocess.CompletedProcess(argv, self.returncode, stdout="", stderr="boom")


@pytest.fixture
def home(tmp_path: Path) -> Path:
    path = tmp_path / "home"
    path.mkdir()
    return path


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    path = tmp_path / "project"
    path.mkdir()
    return path


@pytest.fixture
def spec() -> ServerSpec:
    return ServerSpec(command=PYTHON)


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# JSON-file agents
# ---------------------------------------------------------------------------


JSON_AGENTS = [
    # connector, scope, path relative to (repo | home), servers key
    (ClaudeCode, PROJECT, "repo:.mcp.json", "mcpServers"),
    (Cursor, PROJECT, "repo:.cursor/mcp.json", "mcpServers"),
    (Cursor, USER, "home:.cursor/mcp.json", "mcpServers"),
    (VSCode, PROJECT, "repo:.vscode/mcp.json", "servers"),
    (VSCode, USER, "home:.config/Code/User/mcp.json", "servers"),
    (Gemini, PROJECT, "repo:.gemini/settings.json", "mcpServers"),
    (Gemini, USER, "home:.gemini/settings.json", "mcpServers"),
    (Windsurf, USER, "home:.codeium/windsurf/mcp_config.json", "mcpServers"),
]


def _where(spec_path: str, repo: Path, home: Path) -> Path:
    base, rel = spec_path.split(":", 1)
    return (repo if base == "repo" else home) / rel


@pytest.mark.parametrize("cls,scope,rel,key", JSON_AGENTS)
class TestJsonConnectors:
    def test_creates_the_file(self, cls, scope, rel, key, home, repo, spec):
        connector = cls(FakeHost(home))
        outcome = connector.install(spec, scope, repo)
        path = _where(rel, repo, home)
        assert outcome.action == "created" and outcome.target == str(path)
        entry = json.loads(path.read_text(encoding="utf-8"))[key]["repo-insight"]
        assert entry["command"] == PYTHON
        assert entry["args"][:2] == ["-m", "repo_insight.mcp"]
        assert connector.registered(scope, repo) is not None

    def test_keeps_other_servers_and_settings(self, cls, scope, rel, key, home, repo, spec):
        path = write(_where(rel, repo, home), json.dumps({
            "theme": "dark",
            key: {"other": {"command": "npx", "args": ["other-server"]}},
        }, indent=4))
        cls(FakeHost(home)).install(spec, scope, repo)
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["theme"] == "dark"
        assert data[key]["other"] == {"command": "npx", "args": ["other-server"]}
        assert "repo-insight" in data[key]
        assert '\n    "theme"' in path.read_text(encoding="utf-8")          # the file's own 4-space indent

    def test_installing_twice_changes_nothing(self, cls, scope, rel, key, home, repo, spec):
        connector = cls(FakeHost(home))
        connector.install(spec, scope, repo)
        before = _where(rel, repo, home).read_text(encoding="utf-8")
        assert connector.install(spec, scope, repo).action == "unchanged"
        assert _where(rel, repo, home).read_text(encoding="utf-8") == before

    def test_a_changed_interpreter_updates_the_entry(self, cls, scope, rel, key, home, repo, spec):
        connector = cls(FakeHost(home))
        connector.install(spec, scope, repo)
        outcome = connector.install(ServerSpec(command="/new/python"), scope, repo)
        assert outcome.action == "updated"
        assert connector.registered(scope, repo)["command"] == "/new/python"

    def test_backs_up_the_original_once(self, cls, scope, rel, key, home, repo, spec):
        path = write(_where(rel, repo, home), '{"theme": "dark"}\n')
        connector = cls(FakeHost(home))
        connector.install(spec, scope, repo)
        connector.install(ServerSpec(command="/new/python"), scope, repo)
        backup = path.with_name(path.name + BACKUP_SUFFIX)
        assert backup.read_text(encoding="utf-8") == '{"theme": "dark"}\n'

    def test_dry_run_writes_nothing_but_shows_the_diff(self, cls, scope, rel, key, home, repo, spec):
        outcome = cls(FakeHost(home)).install(spec, scope, repo, dry_run=True)
        assert outcome.action == "created" and outcome.dry_run
        assert '+      "command": "/opt/py/bin/python"' in outcome.diff
        assert not _where(rel, repo, home).exists()

    def test_remove_takes_out_only_our_entry(self, cls, scope, rel, key, home, repo, spec):
        path = write(_where(rel, repo, home),
                     json.dumps({key: {"other": {"command": "npx"}}}))
        connector = cls(FakeHost(home))
        connector.install(spec, scope, repo)
        assert connector.remove(scope, repo).action == "removed"
        assert json.loads(path.read_text(encoding="utf-8"))[key] == {"other": {"command": "npx"}}
        assert connector.remove(scope, repo).action == "absent"

    def test_a_file_with_comments_is_left_alone(self, cls, scope, rel, key, home, repo, spec):
        original = '{\n  // my servers\n  "%s": {},\n}\n' % key
        path = write(_where(rel, repo, home), original)
        outcome = cls(FakeHost(home)).install(spec, scope, repo)
        assert outcome.action == "manual" and not outcome.ok
        assert "comments" in outcome.notes[-1]
        assert "repo-insight" in json.loads(outcome.snippet)[key]
        assert path.read_text(encoding="utf-8") == original

    def test_invalid_json_is_left_alone(self, cls, scope, rel, key, home, repo, spec):
        path = write(_where(rel, repo, home), "{ not json")
        outcome = cls(FakeHost(home)).install(spec, scope, repo)
        assert outcome.action == "manual" and path.read_text(encoding="utf-8") == "{ not json"


class TestRepoPinning:
    def test_claude_project_entry_uses_the_project_dir(self, home, repo, spec):
        ClaudeCode(FakeHost(home)).install(spec, PROJECT, repo)
        args = json.loads((repo / ".mcp.json").read_text(encoding="utf-8"))["mcpServers"]["repo-insight"]["args"]
        assert args[-2:] == ["--repo", "."]

    def test_vscode_project_entry_follows_the_workspace(self, home, repo, spec):
        VSCode(FakeHost(home)).install(spec, PROJECT, repo)
        entry = json.loads((repo / ".vscode/mcp.json").read_text(encoding="utf-8"))["servers"]["repo-insight"]
        assert entry["type"] == "stdio"
        assert entry["args"][-2:] == ["--repo", "${workspaceFolder}"]

    def test_other_project_entries_name_the_repo(self, home, repo, spec):
        Gemini(FakeHost(home)).install(spec, PROJECT, repo)
        entry = json.loads((repo / ".gemini/settings.json").read_text(encoding="utf-8"))["mcpServers"]["repo-insight"]
        assert entry["args"][-2:] == ["--repo", str(repo)]

    def test_user_entry_is_repo_independent_when_the_agent_starts_in_the_project(
            self, home, repo, spec):
        outcome = Gemini(FakeHost(home)).install(spec, USER, repo)
        entry = json.loads((home / ".gemini/settings.json").read_text(encoding="utf-8"))["mcpServers"]["repo-insight"]
        assert "--repo" not in entry["args"] and not outcome.notes

    def test_user_entry_is_never_pinned_even_when_the_agent_starts_elsewhere(
            self, home, repo, spec):
        outcome = Windsurf(FakeHost(home)).install(spec, USER, repo)
        path = home / ".codeium/windsurf/mcp_config.json"
        assert "--repo" not in json.loads(path.read_text(encoding="utf-8"))["mcpServers"]["repo-insight"]["args"]
        assert "pass the repository path" in outcome.notes[0]

    def test_portable_spec_writes_repo_insight_serve_while_hooks_keep_python(self, home, repo):
        portable = ServerSpec(command="repo-insight", base_args=("serve",), python=PYTHON)
        ClaudeCode(FakeHost(home)).install(portable, PROJECT, repo, hooks=True)
        entry = json.loads((repo / ".mcp.json").read_text(encoding="utf-8"))["mcpServers"]["repo-insight"]
        assert entry == {"command": "repo-insight", "args": ["serve", "--repo", "."]}
        hook_cmd = json.loads((repo / ".claude/settings.local.json").read_text(encoding="utf-8"))[
            "hooks"]["PostToolUse"][0]["hooks"][0]["command"]
        assert PYTHON in hook_cmd and "repo_insight.hooks checked" in hook_cmd


# ---------------------------------------------------------------------------
# Codex (TOML)
# ---------------------------------------------------------------------------


class TestCodex:
    EXISTING = '''# my codex settings
model = "gpt-5"

[mcp_servers.docs]
command = "npx"
args = ["-y", "docs-mcp"]  # keep this comment
'''

    def test_adds_a_table_and_keeps_comments(self, home, repo, spec):
        path = write(home / ".codex/config.toml", self.EXISTING)
        outcome = Codex(FakeHost(home)).install(spec, USER, repo)
        text = path.read_text(encoding="utf-8")
        assert outcome.action == "created"
        assert text.startswith(self.EXISTING)
        assert "# keep this comment" in text
        assert "[mcp_servers.repo-insight]" in text
        doc = tomlkit.parse(text).unwrap()
        assert doc["mcp_servers"]["repo-insight"] == {
            "command": PYTHON, "args": ["-m", "repo_insight.mcp"]}
        assert doc["mcp_servers"]["docs"]["command"] == "npx"

    def test_env_is_written_as_a_subtable(self, home, repo):
        spec = ServerSpec(command=PYTHON, env={"REPO_INSIGHT_EMBED_BACKEND": "none"})
        Codex(FakeHost(home)).install(spec, USER, repo)
        doc = tomlkit.parse((home / ".codex/config.toml").read_text(encoding="utf-8")).unwrap()
        assert doc["mcp_servers"]["repo-insight"]["env"] == {"REPO_INSIGHT_EMBED_BACKEND": "none"}

    def test_codex_home_is_honoured(self, home, repo, spec, tmp_path):
        codex_home = tmp_path / "codex-home"
        host = FakeHost(home, environ={"CODEX_HOME": str(codex_home)})
        Codex(host).install(spec, USER, repo)
        assert (codex_home / "config.toml").exists()

    def test_project_scope_notes_the_trust_requirement(self, home, repo, spec):
        outcome = Codex(FakeHost(home)).install(spec, PROJECT, repo)
        assert (repo / ".codex/config.toml").exists()
        assert any("trusted" in note for note in outcome.notes)

    def test_idempotent_and_removable(self, home, repo, spec):
        path = write(home / ".codex/config.toml", self.EXISTING)
        codex = Codex(FakeHost(home))
        codex.install(spec, USER, repo)
        assert codex.install(spec, USER, repo).action == "unchanged"
        assert codex.remove(USER, repo).action == "removed"
        assert path.read_text(encoding="utf-8") == self.EXISTING

    def test_removing_the_last_server_drops_the_table(self, home, repo, spec):
        codex = Codex(FakeHost(home))
        codex.install(spec, USER, repo)
        codex.remove(USER, repo)
        assert "mcp_servers" not in (home / ".codex/config.toml").read_text(encoding="utf-8")

    def test_invalid_toml_is_left_alone(self, home, repo, spec):
        path = write(home / ".codex/config.toml", "model = \n")
        outcome = Codex(FakeHost(home)).install(spec, USER, repo)
        assert outcome.action == "manual"
        assert "[mcp_servers.repo-insight]" in outcome.snippet
        assert path.read_text(encoding="utf-8") == "model = \n"


# ---------------------------------------------------------------------------
# Claude Code user scope (through the CLI)
# ---------------------------------------------------------------------------


class TestClaudeUserScope:
    def test_adds_through_the_cli(self, home, repo, spec):
        host = FakeHost(home, binaries={"claude": "/bin/claude"})
        outcome = ClaudeCode(host).install(spec, USER, repo)
        assert outcome.action == "created"
        assert host.commands == [["/bin/claude", "mcp", "add", "-s", "user", "repo-insight",
                                  "--", PYTHON, "-m", "repo_insight.mcp"]]

    def test_an_existing_different_entry_is_replaced(self, home, repo, spec):
        write(home / ".claude.json", json.dumps(
            {"mcpServers": {"repo-insight": {"command": "/old/python", "args": []}}}))
        host = FakeHost(home, binaries={"claude": "/bin/claude"})
        outcome = ClaudeCode(host).install(spec, USER, repo)
        assert outcome.action == "updated"
        assert [cmd[2] for cmd in host.commands] == ["remove", "add"]

    def test_a_matching_entry_runs_nothing(self, home, repo, spec):
        write(home / ".claude.json", json.dumps({"mcpServers": {"repo-insight": {
            "type": "stdio", "command": PYTHON, "args": ["-m", "repo_insight.mcp"], "env": {}}}}))
        host = FakeHost(home, binaries={"claude": "/bin/claude"})
        ClaudeCode(host).install(spec, USER, repo)            # writes the briefing hook, once
        assert ClaudeCode(host).install(spec, USER, repo).action == "unchanged"
        assert host.commands == []

    def test_the_after_edit_hook_is_added_once_and_removed(self, home, repo, spec):
        host = FakeHost(home, binaries={"claude": "/bin/claude"})
        write(home / ".claude/settings.json", json.dumps({"model": "opus", "hooks": {"PostToolUse": [
            {"matcher": "Bash", "hooks": [{"type": "command", "command": "mine"}]}]}}))
        ClaudeCode(host).install(spec, USER, repo, hooks=True)
        ClaudeCode(host).install(spec, USER, repo, hooks=True)
        settings = json.loads((home / ".claude/settings.json").read_text(encoding="utf-8"))
        groups = settings["hooks"]["PostToolUse"]
        assert settings["model"] == "opus" and groups[0]["hooks"][0]["command"] == "mine"
        ours = [g for g in groups if "repo_insight.hooks checked" in g["hooks"][0]["command"]]
        assert len(ours) == 1 and ours[0]["matcher"] == "Edit|Write|MultiEdit"
        ClaudeCode(host).remove(USER, repo)
        settings = json.loads((home / ".claude/settings.json").read_text(encoding="utf-8"))
        assert settings["hooks"]["PostToolUse"] == groups[:1]

    def test_the_briefing_is_on_and_the_after_edit_hook_opt_in(self, home, repo, spec):
        host = FakeHost(home, binaries={"claude": "/bin/claude"})
        path = repo / ".claude/settings.local.json"

        def hooks() -> dict:
            return json.loads(path.read_text(encoding="utf-8"))["hooks"]

        ClaudeCode(host).install(spec, PROJECT, repo)
        assert list(hooks()) == ["UserPromptSubmit"]
        command = hooks()["UserPromptSubmit"][0]["hooks"][0]["command"]
        assert command.endswith("repo_insight.hooks brief --tools=mcp__repo-insight__")
        ClaudeCode(host).install(spec, PROJECT, repo, hooks=True)
        assert set(hooks()) == {"UserPromptSubmit", "PostToolUse"}
        outcome = ClaudeCode(host).install(spec, PROJECT, repo)     # connecting again without
        assert list(hooks()) == ["UserPromptSubmit"]
        assert any("hook removed" in note for note in outcome.notes)
        ClaudeCode(host).install(spec, PROJECT, repo, briefing=False)
        assert not path.exists()

    def test_project_scope_puts_the_hook_in_local_settings(self, home, repo, spec):
        host = FakeHost(home, binaries={"claude": "/bin/claude"})
        ClaudeCode(host).install(spec, PROJECT, repo, hooks=True)
        local = json.loads((repo / ".claude/settings.local.json").read_text(encoding="utf-8"))
        assert "repo_insight.hooks checked" in local["hooks"]["PostToolUse"][0]["hooks"][0]["command"]
        assert not (repo / ".claude/settings.json").exists()
        ClaudeCode(host).remove(PROJECT, repo)
        assert not (repo / ".claude/settings.local.json").exists()

    def test_dry_run_runs_nothing(self, home, repo, spec):
        host = FakeHost(home, binaries={"claude": "/bin/claude"})
        outcome = ClaudeCode(host).install(spec, USER, repo, dry_run=True)
        assert outcome.action == "created" and "mcp add" in outcome.target
        assert host.commands == []

    def test_without_the_cli_prints_the_command(self, home, repo, spec):
        outcome = ClaudeCode(FakeHost(home)).install(spec, USER, repo)
        assert outcome.action == "manual"
        assert outcome.snippet.startswith("claude mcp add -s user repo-insight --")

    def test_a_failing_cli_is_reported(self, home, repo, spec):
        host = FakeHost(home, binaries={"claude": "/bin/claude"}, returncode=1)
        outcome = ClaudeCode(host).install(spec, USER, repo)
        assert outcome.action == "failed" and "boom" in outcome.notes

    def test_remove_through_the_cli(self, home, repo, spec):
        write(home / ".claude.json", json.dumps(
            {"mcpServers": {"repo-insight": {"command": PYTHON}}}))
        host = FakeHost(home, binaries={"claude": "/bin/claude"})
        assert ClaudeCode(host).remove(USER, repo).action == "removed"
        assert host.commands == [["/bin/claude", "mcp", "remove", "-s", "user", "repo-insight"]]


# ---------------------------------------------------------------------------
# Detection, registry, scopes
# ---------------------------------------------------------------------------


class TestDetection:
    def test_a_binary_on_path_counts(self, home):
        found = Codex(FakeHost(home, binaries={"codex": "/usr/bin/codex"})).detect()
        assert found.installed and found.evidence == "/usr/bin/codex"

    def test_a_config_dir_counts(self, home):
        (home / ".cursor").mkdir()
        assert Cursor(FakeHost(home)).detect().installed

    def test_nothing_means_not_installed(self, home):
        assert not any(c.detect().installed for c in connectors(FakeHost(home)))

    def test_vscode_user_dir_by_platform(self, home):
        (home / "Library/Application Support/Code/User").mkdir(parents=True)
        assert VSCode(FakeHost(home, platform="darwin")).detect().installed
        appdata = home / "AppData" / "Roaming"
        windows = VSCode(FakeHost(home, platform="win32", environ={"APPDATA": str(appdata)}))
        assert windows.config_path(USER, home) == appdata / "Code/User/mcp.json"


class TestRegistry:
    def test_every_connector_is_reachable_by_id(self, home):
        for connector in connectors(FakeHost(home)):
            assert type(get_connector(connector.id, FakeHost(home))) is type(connector)

    def test_aliases(self, home):
        assert isinstance(get_connector("claude-code", FakeHost(home)), ClaudeCode)
        assert isinstance(get_connector("Code", FakeHost(home)), VSCode)

    def test_unknown_agent_lists_known_ones(self):
        with pytest.raises(KeyError, match="codex"):
            get_connector("notepad")

    def test_unsupported_scope_is_refused(self, home, repo, spec):
        with pytest.raises(ValueError, match="no project scope"):
            Windsurf(FakeHost(home)).install(spec, PROJECT, repo)

    def test_generic_snippets_parse(self):
        snippets = generic_snippets(ServerSpec(command=PYTHON, repo="/r"))
        assert json.loads(snippets["json"])["mcpServers"]["repo-insight"]["args"][-1] == "/r"
        assert tomlkit.parse(snippets["toml"]).unwrap()["mcp_servers"]["repo-insight"]


def test_strip_jsonc_ignores_slashes_inside_strings():
    text = '{"url": "http://x//y", /* c */ "a": [1,], // tail\n}'
    assert json.loads(_strip_jsonc(text)) == {"url": "http://x//y", "a": [1]}


class TestOpenCode:
    """OpenCode drops a server's own instructions, so the guide goes in `instructions`."""

    def connector(self, home: Path):
        from repo_insight.agents import OpenCode
        return OpenCode(FakeHost(home))

    def test_registers_the_server_and_lists_the_guide(self, home, repo, spec):
        from repo_insight.mcp import agent_guide
        oc = self.connector(home)
        outcome = oc.install(spec, USER, repo)
        assert outcome.action == "created"
        config = json.loads((home / ".config/opencode/opencode.json").read_text(encoding="utf-8"))
        assert config["mcp"]["repo-insight"] == {
            "type": "local", "command": [PYTHON, "-m", "repo_insight.mcp"], "enabled": True}
        guide = home / ".config/opencode/repo-insight.md"
        assert config["instructions"] == [str(guide)]
        assert guide.read_text(encoding="utf-8") == agent_guide("repo-insight_")
        assert not any(repo.iterdir())                       # nothing written into the repo

    def test_keeps_what_the_user_had_and_is_idempotent(self, home, repo, spec):
        path = write(home / ".config/opencode/opencode.json", json.dumps({
            "model": "x/y", "instructions": ["~/my-rules.md"],
            "mcp": {"other": {"type": "remote", "url": "https://example.com"}}}))
        oc = self.connector(home)
        oc.install(spec, USER, repo)
        config = json.loads(path.read_text(encoding="utf-8"))
        assert config["model"] == "x/y" and "other" in config["mcp"]
        assert config["instructions"][0] == "~/my-rules.md" and len(config["instructions"]) == 2
        assert oc.install(spec, USER, repo).action == "unchanged"

    def test_an_old_guide_is_rewritten(self, home, repo, spec):
        oc = self.connector(home)
        oc.install(spec, USER, repo)
        oc.guide_path.write_text("old words", encoding="utf-8")
        assert oc.install(spec, USER, repo).action == "updated"
        assert oc.guide_path.read_text(encoding="utf-8") != "old words"

    def test_remove_takes_out_entry_guide_and_listing(self, home, repo, spec):
        path = write(home / ".config/opencode/opencode.json", json.dumps({"instructions": ["a.md"]}))
        oc = self.connector(home)
        oc.install(spec, USER, repo)
        assert oc.remove(USER, repo).action == "removed"
        config = json.loads(path.read_text(encoding="utf-8"))
        assert config == {"instructions": ["a.md"], "mcp": {}}
        assert not oc.guide_path.exists() and not oc.plugin_path.exists()

    def test_the_plugin_briefs_and_reads_and_edits_are_opt_in(self, home, repo, spec):
        oc = self.connector(home)
        oc.install(spec, USER, repo)
        plugin = oc.plugin_path.read_text(encoding="utf-8")
        assert '"chat.message"' in plugin and "BRIEFING = true" in plugin and "LOOKING = false" in plugin
        oc.install(spec, USER, repo, hooks=True)
        assert "LOOKING = true" in oc.plugin_path.read_text(encoding="utf-8")
        oc.install(spec, USER, repo, briefing=False)
        assert not oc.plugin_path.exists() and oc.guide_path.exists()

    def test_an_offline_first_start_is_warned_about_once(self, home, repo, spec):
        """OpenCode waits for its own package whenever a plugin exists: 72 s a start offline."""
        said = self.connector(home).install(spec, USER, repo).notes
        assert any("offline, each start waits" in note and "--no-briefing" in note for note in said)
        (home / ".config/opencode/plugin/repo-insight.js").unlink()
        (home / ".config/opencode/node_modules").mkdir()
        said = self.connector(home).install(spec, USER, repo).notes
        assert said and not any("each start waits" in note for note in said)

    def test_the_guide_names_the_tools_as_opencode_does(self, home, repo, spec):
        """A guide saying `read_symbol` made a model call exactly that: OpenCode has only
        `repo-insight_read_symbol`."""
        from repo_insight.mcp import client_tool_definitions
        oc = self.connector(home)
        oc.install(spec, USER, repo)
        guide = oc.guide_path.read_text(encoding="utf-8")
        for name in (tool["name"] for tool in client_tool_definitions()):
            assert f"repo-insight_{name}" in guide
            assert not re.search(rf"(?<!repo-insight_)\b{name}\b", guide)
        assert '"repo-insight_"' in oc.plugin_path.read_text(encoding="utf-8")

    def test_writes_the_after_edit_plugin(self, home, repo, spec):
        oc = self.connector(home)
        oc.install(spec, USER, repo, hooks=True)
        plugin = (home / ".config/opencode/plugin/repo-insight.js").read_text(encoding="utf-8")
        assert '"tool.execute.after"' in plugin and json.dumps(PYTHON) in plugin
        assert "repo_insight.hooks" in plugin and "checked" in plugin

    def test_a_commented_jsonc_gets_a_snippet_not_a_rewrite(self, home, repo, spec):
        path = write(home / ".config/opencode/opencode.jsonc", '{\n  // mine\n  "model": "a/b"\n}\n')
        outcome = self.connector(home).install(spec, USER, repo)
        assert outcome.action == "manual" and "instructions" in outcome.snippet
        assert "// mine" in path.read_text(encoding="utf-8")
        assert not (home / ".config/opencode/opencode.json").exists()

    def test_dry_run_writes_nothing(self, home, repo, spec):
        oc = self.connector(home)
        assert oc.install(spec, USER, repo, dry_run=True).action == "created"
        assert not oc.config_dir.exists() and not oc.plugin_path.exists()

    def test_no_project_scope(self, home, repo, spec):
        with pytest.raises(ValueError):
            self.connector(home).install(spec, PROJECT, repo)
