"""The command line — the other half of the interface."""

from __future__ import annotations

import json

import pytest

from repo_insight.cli import main


@pytest.fixture
def repo(sample_repo):
    assert main(["index", str(sample_repo), "--no-embed"]) == 0
    return sample_repo


@pytest.mark.parametrize("flag", ["--version", "-V"])
def test_version_prints_the_installed_package_version(flag, capsys):
    from repo_insight.mcp import _package_version
    with pytest.raises(SystemExit) as stop:
        main([flag])
    assert stop.value.code == 0
    assert capsys.readouterr().out.strip() == f"repo-insight {_package_version()}"
    assert _package_version() != "0.0.0"


class TestIndex:
    def test_index_reports_what_it_built(self, sample_repo, capsys):
        assert main(["index", str(sample_repo), "--no-embed"]) == 0
        out = capsys.readouterr().out
        assert "nodes" in out and "edges" in out

    def test_status_describes_the_index(self, repo, capsys):
        assert main(["status", str(repo)]) == 0
        out = capsys.readouterr().out
        assert "files" in out and "summaries" in out

    def test_commands_fail_cleanly_without_an_index(self, sample_repo, capsys):
        with pytest.raises(SystemExit):
            main(["status", str(sample_repo / "nowhere")])


class TestQueries:
    def test_search_finds_a_function(self, repo, capsys):
        assert main(["-C", str(repo), "search", "authenticate"]) == 0
        assert "app.auth.login" in capsys.readouterr().out

    def test_search_reports_no_matches(self, repo, capsys):
        assert main(["-C", str(repo), "search", "quantum entanglement reactor"]) == 1

    def test_show_prints_summary_and_relationships(self, repo, capsys):
        assert main(["-C", str(repo), "show", "app.auth.login"]) == 0
        out = capsys.readouterr().out
        assert "Authenticate a user" in out and "calls out" in out

    def test_show_source_prints_code(self, repo, capsys):
        assert main(["-C", str(repo), "show", "app.db.connect", "--source"]) == 0
        assert "def connect():" in capsys.readouterr().out

    def test_show_suggests_alternatives_for_a_typo(self, repo, capsys):
        assert main(["-C", str(repo), "show", "app.auth.loginn"]) == 1
        assert "not in the index" in capsys.readouterr().out

    def test_flow_prints_the_value_story(self, repo, capsys):
        assert main(["-C", str(repo), "flow", "app.auth.login"]) == 0
        out = capsys.readouterr().out
        assert "mutates" in out and "returns" in out

    def test_map_drills_into_a_module(self, repo, capsys):
        assert main(["-C", str(repo), "map", "app.models"]) == 0
        assert "AdminUser" in capsys.readouterr().out

    def test_map_lists_modules(self, repo, capsys):
        assert main(["-C", str(repo), "map"]) == 0
        assert "modules" in capsys.readouterr().out


class TestOutputs:
    def test_ui_writes_a_html_file(self, repo, tmp_path, capsys):
        out = tmp_path / "map.html"
        assert main(["ui", str(repo), "--out", str(out), "--no-open"]) == 0
        assert out.exists() and out.stat().st_size > 5000

    def test_install_mcp_prints_valid_config(self, repo, capsys):
        assert main(["install-mcp", str(repo)]) == 0
        printed = capsys.readouterr().out
        config = json.loads(printed[printed.index("{"):printed.rindex("}") + 1])
        assert "repo-insight" in config["mcpServers"]

    def test_install_mcp_portable_uses_the_binary(self, repo, capsys):
        assert main(["install-mcp", str(repo), "--portable"]) == 0
        printed = capsys.readouterr().out
        entry = json.loads(printed[printed.index("{"):printed.rindex("}") + 1])["mcpServers"]["repo-insight"]
        assert entry["command"] == "repo-insight" and entry["args"][0] == "serve"

    def test_serve_leaves_repo_unset_until_given_one(self, monkeypatch):
        called = []
        monkeypatch.delenv("REPO_INSIGHT_REPO", raising=False)
        monkeypatch.setattr("repo_insight.mcp.serve", lambda repo, legacy_tools=False: called.append((repo, legacy_tools)))
        assert main(["serve"]) == 0
        assert main(["serve", "--repo", ".", "--legacy-tools"]) == 0
        assert called == [(None, False), (".", True)]

    def test_summarize_dry_run_spends_nothing(self, repo, capsys):
        assert main(["summarize", str(repo), "--dry-run"]) == 0
        assert "dry run" in capsys.readouterr().out

    def test_no_command_prints_help(self, capsys):
        assert main([]) == 0
        assert "usage: repo-insight" in capsys.readouterr().out


class TestConnect:
    @pytest.fixture
    def home(self, tmp_path, monkeypatch):
        """An empty home and PATH, so no real agent config is ever touched."""
        home = tmp_path / "home"
        (home / "bin").mkdir(parents=True)
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setenv("USERPROFILE", str(home))  # Windows reads the home folder from here
        monkeypatch.setenv("APPDATA", f"{home}/AppData/Roaming")
        monkeypatch.setenv("PATH", str(home / "bin"))
        for variable in ("XDG_CONFIG_HOME", "CODEX_HOME", "REPO_INSIGHT_AGENT_SCOPE"):
            monkeypatch.delenv(variable, raising=False)
        return home

    def test_registers_with_detected_agents(self, repo, home, capsys):
        (home / ".gemini").mkdir()
        assert main(["connect", str(repo)]) == 0
        settings = json.loads((repo / ".gemini/settings.json").read_text(encoding="utf-8"))
        assert "repo-insight" in settings["mcpServers"]
        assert "Gemini CLI" in capsys.readouterr().out

    def test_named_agent_and_scope(self, repo, home):
        assert main(["connect", str(repo), "--agent", "codex", "--scope", "user"]) == 0
        assert "[mcp_servers.repo-insight]" in (home / ".codex/config.toml").read_text(encoding="utf-8")

    def test_portable_connect_writes_shareable_command_and_warns_when_not_on_path(self, repo, home, capsys):
        assert main(["connect", str(repo), "--agent", "claude", "--portable"]) == 0
        out = capsys.readouterr().out
        entry = json.loads((repo / ".mcp.json").read_text(encoding="utf-8"))["mcpServers"]["repo-insight"]
        assert entry == {"command": "repo-insight", "args": ["serve", "--repo", "."]}
        assert "not currently on PATH" in out

    def test_dry_run_writes_nothing(self, repo, home, capsys):
        assert main(["connect", str(repo), "--agent", "cursor", "--dry-run"]) == 0
        assert not (repo / ".cursor").exists()
        out = capsys.readouterr().out
        assert "would create" in out and '+      "type": "stdio"' in out

    def test_remove(self, repo, home):
        main(["connect", str(repo), "--agent", "cursor"])
        assert main(["connect", str(repo), "--agent", "cursor", "--remove"]) == 0
        assert json.loads((repo / ".cursor/mcp.json").read_text(encoding="utf-8"))["mcpServers"] == {}

    def test_an_agent_without_the_scope_falls_back_and_says_so(self, repo, home, capsys):
        assert main(["connect", str(repo), "--agent", "windsurf", "--scope", "project"]) == 0
        assert (home / ".codeium/windsurf/mcp_config.json").exists()
        assert "has no project scope" in capsys.readouterr().out

    def test_scope_comes_from_config(self, repo, home):
        from repo_insight.config import project_config_path, set_value

        set_value(project_config_path(repo), "agents.scope", "user")
        assert main(["connect", str(repo), "--agent", "gemini"]) == 0
        assert (home / ".gemini/settings.json").exists()
        assert not (repo / ".gemini").exists()

    def test_no_agents_found_prints_generic_config(self, repo, home, capsys):
        assert main(["connect", str(repo)]) == 1
        out = capsys.readouterr().out
        assert "no supported coding agent" in out and '"mcpServers"' in out

    def test_unknown_agent(self, repo, home, capsys):
        assert main(["connect", str(repo), "--agent", "notepad"]) == 2
        assert "unknown agent" in capsys.readouterr().err

    def test_list_shows_registrations(self, repo, home, capsys):
        main(["connect", str(repo), "--agent", "gemini"])
        capsys.readouterr()
        assert main(["connect", str(repo), "--list"]) == 0
        gemini = next(line for line in capsys.readouterr().out.splitlines()
                      if line.startswith("Gemini CLI"))
        assert "registered" in gemini

    def test_mentions_indexing_when_there_is_no_index(self, sample_repo, home, capsys):
        main(["connect", str(sample_repo), "--agent", "gemini"])
        assert "built on first use" in capsys.readouterr().out


class TestBrowse:
    def test_walks_down_from_the_root(self, repo, capsys):
        assert main(["-C", str(repo), "browse"]) == 0
        out = capsys.readouterr().out
        assert "app/" in out and "tests/" in out

    def test_a_folder_shows_its_modules_and_dependencies(self, repo, capsys):
        assert main(["-C", str(repo), "browse", "tests/"]) == 0
        out = capsys.readouterr().out
        assert "test_login" in out and "depends on" in out

    def test_unknown_path_fails_cleanly(self, repo, capsys):
        assert main(["-C", str(repo), "browse", "no/such/place"]) == 1
