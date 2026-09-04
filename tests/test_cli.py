"""The command line — the other half of the interface."""

from __future__ import annotations

import json

import pytest

from repo_insight.cli import main


@pytest.fixture
def repo(sample_repo):
    assert main(["index", str(sample_repo), "--no-embed"]) == 0
    return sample_repo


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

    def test_summarize_dry_run_spends_nothing(self, repo, capsys):
        assert main(["summarize", str(repo), "--dry-run"]) == 0
        assert "dry run" in capsys.readouterr().out

    def test_no_command_prints_help(self, capsys):
        assert main([]) == 0
        assert "usage: repo-insight" in capsys.readouterr().out
