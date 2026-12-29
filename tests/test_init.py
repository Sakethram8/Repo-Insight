"""Setting a repository up, and reporting on what is set up."""

from __future__ import annotations

import json

import pytest

from repo_insight.cli import main
from repo_insight.config import load_config, project_config_path, set_value
from repo_insight.init import diagnose, run_init
from repo_insight.store import GraphStore, store_path


@pytest.fixture
def home(tmp_path, monkeypatch):
    """An empty home and PATH: no real agent config is ever read or written."""
    home = tmp_path / "home"
    (home / "bin").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))  # Windows reads the home folder from here
    monkeypatch.setenv("APPDATA", f"{home}/AppData/Roaming")
    monkeypatch.setenv("PATH", str(home / "bin"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    for variable in ("REPO_INSIGHT_SUMMARY_BACKEND", "REPO_INSIGHT_SUMMARY_URL",
                     "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(variable, raising=False)
    return home


def lines(said: list[str]) -> str:
    return "\n".join(said)


class TestInit:
    def test_one_command_indexes_and_reports(self, sample_repo, home):
        said: list[str] = []
        assert run_init(sample_repo, yes=True, say=said.append) == 0
        assert store_path(sample_repo).exists()
        with GraphStore.open_existing(sample_repo) as store:
            assert store.get_node("<repo>") is not None       # the whole map, not just symbols
        assert "indexed" in lines(said) and "Ready" in lines(said)
        assert "repo-insight observe -- python -m pytest" in lines(said)

        # Once observed, init omits the observe tip.
        with GraphStore.open_existing(sample_repo) as store:
            store.set_meta("observed_at", "123")
            store.commit()
        again: list[str] = []
        assert run_init(sample_repo, yes=True, say=again.append) == 0
        assert "repo-insight observe" not in lines(again)

    def test_it_registers_the_agents_it_is_told_to(self, sample_repo, home):
        said: list[str] = []
        run_init(sample_repo, yes=True, agents="claude", say=said.append)
        entry = json.loads((sample_repo / ".mcp.json").read_text(encoding="utf-8"))["mcpServers"]["repo-insight"]
        assert entry["args"][:2] == ["-m", "repo_insight.mcp"]
        assert "Claude Code" in lines(said)

    def test_no_agents_registers_nothing(self, sample_repo, home):
        run_init(sample_repo, yes=True, agents="", say=lambda message: None)
        assert not (sample_repo / ".mcp.json").exists()

    def test_a_summary_mode_is_saved(self, sample_repo, home):
        run_init(sample_repo, yes=True, summaries="api", model="claude-haiku-4-5",
                 say=lambda message: None)
        config = load_config(sample_repo)
        assert config.get("summaries.mode") == "api"
        assert config.get("summaries.api.model") == "claude-haiku-4-5"

    def test_unattended_it_never_chooses_to_spend(self, sample_repo, home):
        said: list[str] = []
        run_init(sample_repo, yes=True, say=said.append)
        assert load_config(sample_repo).get("summaries.mode") is None
        assert "choose who writes them" in lines(said)

    def test_the_questions_have_defaults_that_cost_nothing(self, sample_repo, home, monkeypatch):
        monkeypatch.setattr("sys.stdin.isatty", lambda: True)
        asked, said = [], []

        def ask(question, options):
            asked.append(question.strip())
            return ""                                   # the user just presses enter

        run_init(sample_repo, ask=ask, say=said.append)
        assert any("summaries" in line.lower() for line in said)
        assert load_config(sample_repo).get("summaries.mode") == "off"
        assert asked == ["choose"]                      # no agents here, so only one question

    def test_an_answered_interview_registers_and_chooses(self, sample_repo, home, monkeypatch):
        monkeypatch.setattr("sys.stdin.isatty", lambda: True)
        (home / ".claude").mkdir()                       # Claude Code looks installed
        answers = iter(["y", "agent"])
        run_init(sample_repo, ask=lambda question, options: next(answers),
                 say=lambda message: None)
        assert (sample_repo / ".mcp.json").exists()
        assert load_config(sample_repo).get("summaries.mode") == "agent"

    def test_declining_registration_leaves_the_agent_alone(self, sample_repo, home, monkeypatch):
        monkeypatch.setattr("sys.stdin.isatty", lambda: True)
        (home / ".claude").mkdir()
        answers = iter(["n", "off"])
        run_init(sample_repo, ask=lambda question, options: next(answers),
                 say=lambda message: None)
        assert not (sample_repo / ".mcp.json").exists()

    def test_an_unknown_mode_changes_nothing(self, sample_repo, home):
        said: list[str] = []
        run_init(sample_repo, yes=True, summaries="magic", say=said.append)
        assert load_config(sample_repo).get("summaries.mode") is None
        assert "is not a mode" in lines(said)

    def test_running_it_twice_is_safe(self, sample_repo, home):
        run_init(sample_repo, yes=True, agents="claude", summaries="off",
                 say=lambda message: None)
        before = (sample_repo / ".mcp.json").read_text(encoding="utf-8")
        said: list[str] = []
        run_init(sample_repo, yes=True, agents="claude", say=said.append)
        assert (sample_repo / ".mcp.json").read_text(encoding="utf-8") == before
        assert load_config(sample_repo).get("summaries.mode") == "off"     # kept


class TestDoctor:
    def titles(self, root):
        return {check.title: check for check in diagnose(root)}

    def test_an_unindexed_repository_says_so_with_the_command(self, sample_repo, home):
        check = self.titles(sample_repo)["index"]
        assert not check.ok and "repo-insight index" in check.fix

    def test_a_healthy_repository_is_all_ticks(self, sample_repo, home):
        run_init(sample_repo, yes=True, agents="claude", summaries="off",
                 say=lambda message: None)
        checks = diagnose(sample_repo)
        assert all(check.ok for check in checks), [c for c in checks if not c.ok]
        assert self.titles(sample_repo)["index"].detail.startswith("8 files")

    def test_changed_files_are_noticed(self, sample_repo, home):
        run_init(sample_repo, yes=True, agents="", summaries="off", say=lambda message: None)
        (sample_repo / "app" / "extra.py").write_text("def added():\n    pass\n", encoding="utf-8")
        assert "1 files changed since" in self.titles(sample_repo)["index"].detail

    def test_an_agent_that_is_installed_but_not_registered(self, sample_repo, home):
        run_init(sample_repo, yes=True, agents="", summaries="off", say=lambda message: None)
        (home / ".claude").mkdir()
        check = self.titles(sample_repo)["Claude Code"]
        assert not check.ok and check.fix == "repo-insight connect --agent claude"

    def test_unregistered_secondary_agents_do_not_fail_doctor_once_one_is_registered(
            self, sample_repo, home, capsys):
        run_init(sample_repo, yes=True, agents="claude", summaries="off", say=lambda message: None)
        (home / ".gemini").mkdir()
        checks = self.titles(sample_repo)
        assert checks["Claude Code"].ok
        assert checks["Gemini CLI"].ok and checks["Gemini CLI"].detail == "installed, not registered"
        assert main(["doctor", str(sample_repo)]) == 0
        assert "all good" in capsys.readouterr().out

    def test_a_portable_registration_missing_from_path_is_flagged(self, sample_repo, home):
        run_init(sample_repo, yes=True, agents="claude", summaries="off", say=lambda message: None)
        config = sample_repo / ".mcp.json"
        data = json.loads(config.read_text(encoding="utf-8"))
        data["mcpServers"]["repo-insight"] = {"command": "repo-insight", "args": ["serve", "--repo", "."]}
        config.write_text(json.dumps(data), encoding="utf-8")
        check = self.titles(sample_repo)["Claude Code"]
        assert not check.ok and "repo-insight is missing" in check.detail

    def test_a_registration_pointing_at_a_missing_interpreter(self, sample_repo, home):
        run_init(sample_repo, yes=True, agents="claude", summaries="off", say=lambda message: None)
        (home / ".claude").mkdir()
        config = sample_repo / ".mcp.json"
        data = json.loads(config.read_text(encoding="utf-8"))
        data["mcpServers"]["repo-insight"]["command"] = "/gone/python"
        config.write_text(json.dumps(data), encoding="utf-8")
        check = self.titles(sample_repo)["Claude Code"]
        assert not check.ok and "/gone/python is missing" in check.detail

    def test_api_mode_without_credentials_is_flagged(self, sample_repo, home):
        pytest.importorskip("anthropic", reason="the credentials check runs once the SDK is installed")
        run_init(sample_repo, yes=True, agents="", summaries="api", say=lambda message: None)
        check = self.titles(sample_repo)["summaries"]
        assert not check.ok and "credentials" in check.detail

    def test_agent_mode_says_how_to_run_it(self, sample_repo, home):
        run_init(sample_repo, yes=True, agents="", summaries="agent", say=lambda message: None)
        check = self.titles(sample_repo)["summaries"]
        assert check.ok and "summarize_repo" in check.fix

    def test_local_mode_without_a_runtime_is_flagged(self, sample_repo, home, monkeypatch):
        run_init(sample_repo, yes=True, agents="", summaries="local", say=lambda message: None)
        # Whatever this machine has installed must not decide the answer.
        monkeypatch.setattr("repo_insight.summarize.local._llama_cpp_available", lambda: False)
        monkeypatch.setattr("repo_insight.summarize.local.Ollama.installed", lambda self: False)
        monkeypatch.setattr("repo_insight.summarize.local.Ollama.version", lambda self: None)
        check = self.titles(sample_repo)["summaries"]
        assert not check.ok and "no local runtime" in check.detail


class TestCli:
    def test_init_and_doctor_through_the_cli(self, sample_repo, home, capsys):
        assert main(["init", str(sample_repo), "--yes", "--agents", "claude",
                     "--summaries", "off"]) == 0
        assert "Ready" in capsys.readouterr().out
        assert main(["doctor", str(sample_repo)]) == 0
        out = capsys.readouterr().out
        assert "all good" in out and "Claude Code" in out

    def test_doctor_exits_nonzero_when_something_needs_doing(self, sample_repo, home, capsys):
        assert main(["doctor", str(sample_repo)]) == 1
        out = capsys.readouterr().out
        assert "to look at" in out and "fix:" in out
