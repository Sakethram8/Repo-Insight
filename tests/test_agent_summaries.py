"""Agent-written summaries: work handed out, leased, checked and stored through MCP."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time

import pytest

from repo_insight.cli import main
from repo_insight.config import project_config_path, set_value
from repo_insight.indexer import index_repository
from repo_insight.mcp import TOOL_DEFINITIONS, dispatch
from repo_insight.mcp.service import RepoInsightService
from repo_insight.summarize.agent import LEASE_SECONDS, submit_summaries, summary_work


def write_summary(item: dict) -> dict:
    """What a well-behaved agent sends back for one item."""
    answer = {"id": item["id"], "lease": item["lease"]}
    if item.get("summary_needed", True):
        answer["summary"] = f"Handles the {item.get('name') or item['id'].rsplit('.', 1)[-1]} responsibilities"
    if item.get("flow_outline"):
        answer["flow"] = item["flow_outline"]
    return answer


@pytest.fixture
def agent_repo(indexed, sample_repo, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "cfg"))          # Windows
    set_value(project_config_path(sample_repo), "summaries.mode", "agent")
    return sample_repo


@pytest.fixture
def service(agent_repo, indexed):
    service = RepoInsightService(agent_repo, store=indexed)
    service.client_name = "claude-code"
    return service


class TestRoundTrip:
    def test_an_agent_writes_the_whole_map_bottom_up(self, service, indexed):
        levels, submitted = [], 0
        for _ in range(50):
            work = dispatch("summary_work", {"limit": 5}, service)
            if work.get("done"):
                break
            levels.append(work["level"])
            assert work["rules"] and work["items"]
            result = dispatch("submit_summaries",
                              {"items": [write_summary(item) for item in work["items"]]}, service)
            assert result["rejected"] == [], result
            submitted += result["accepted"]
        else:
            pytest.fail("never finished")

        # Each level is finished before the next begins.
        order = ["symbols", "modules", "folders", "repo"]
        assert [order.index(level) for level in levels] == sorted(order.index(level) for level in levels)
        assert levels[-1] == "repo"

        admin = indexed.get_node("app.models.AdminUser.display")
        assert (admin.summary_source, admin.summary_model) == ("agent", "claude-code")
        repo = indexed.get_node("<repo>")
        assert repo.summary_source == "agent" and json.loads(repo.summary_basis)
        login = indexed.get_node("app.auth.login")
        assert login.summary_source == "docstring" and login.flow_source == "agent"
        assert service.agent_written == submitted
        assert dispatch("summary_work", {}, service) == {"done": True, "message": "every summary is current"}

    def test_folders_are_handed_out_with_their_modules_new_summaries(self, service):
        while (work := dispatch("summary_work", {"limit": 25}, service)).get("level") in ("symbols", "modules"):
            dispatch("submit_summaries", {"items": [write_summary(i) for i in work["items"]]}, service)
        assert work["level"] == "folders"
        app = next(item for item in work["items"] if item["id"] == "dir:app")
        auth = next(entry for entry in app["contains"] if entry["name"] == "auth")
        assert auth["summary"] == "Handles the auth responsibilities"

    def test_symbols_come_with_what_is_needed_to_write_them(self, service):
        work = dispatch("summary_work", {"limit": 25}, service)
        items = {item["id"]: item for item in work["items"]}
        admin = items["app.models.AdminUser.display"]
        assert admin["code"] and admin["signature"] == "display(self) -> str" and admin["lease"]
        login = items["app.auth.login"]
        assert login["summary_needed"] is False and login["flow_outline"]


class TestChecks:
    def test_a_rejected_summary_keeps_its_lease_for_a_fix(self, service, indexed):
        work = dispatch("summary_work", {"level": "symbols", "limit": 1}, service)
        item = work["items"][0]
        bad = {"id": item["id"], "lease": item["lease"], "summary": "This function does stuff"}
        result = dispatch("submit_summaries", {"items": [bad]}, service)
        assert result["accepted"] == 0 and "filler" in result["rejected"][0]["reason"]
        fixed = dispatch("submit_summaries", {"items": [write_summary(item)]}, service)
        assert fixed["accepted"] == 1

    def test_an_invented_step_is_rejected(self, service):
        work = dispatch("summary_work", {"limit": 25}, service)
        login = next(item for item in work["items"] if item["id"] == "app.auth.login")
        result = dispatch("submit_summaries", {"items": [
            {"id": login["id"], "lease": login["lease"], "flow": "hash_password → query"}]}, service)
        assert "hash_password" in result["rejected"][0]["reason"]

    def test_declining_a_step_list_keeps_the_outline_and_stops_offering_it(self, service, indexed):
        work = dispatch("summary_work", {"limit": 25}, service)
        login = next(item for item in work["items"] if item["id"] == "app.auth.login")
        result = dispatch("submit_summaries", {"items": [{"id": login["id"], "lease": login["lease"]}]},
                          service)
        assert result["accepted"] == 1
        assert indexed.get_node("app.auth.login").flow_source == "heuristic-kept"

    def test_without_a_lease_nothing_is_stored(self, service, indexed):
        result = dispatch("submit_summaries", {"items": [
            {"id": "app.models.AdminUser.display", "lease": "made-up", "summary": "Prefixes admin"}]},
            service)
        assert "no current lease" in result["rejected"][0]["reason"]
        assert indexed.get_node("app.models.AdminUser.display").summary is None

    def test_a_summary_of_code_that_changed_since_is_refused(self, service, indexed, agent_repo):
        work = dispatch("summary_work", {"level": "symbols", "limit": 25}, service)
        item = next(i for i in work["items"] if i["id"] == "app.models.AdminUser.display")
        models = agent_repo / "app" / "models.py"
        models.write_text(models.read_text(encoding="utf-8").replace('f"admin:{self.name}"', 'f"ADMIN:{self.name}"'), encoding="utf-8")
        index_repository(agent_repo, indexed)
        result = dispatch("submit_summaries", {"items": [write_summary(item)]}, service)
        assert "changed after this was handed out" in result["rejected"][0]["reason"]

    def test_unknown_ids_are_reported(self, service):
        result = dispatch("submit_summaries", {"items": [{"id": "no.such", "lease": "x"}]}, service)
        assert result["rejected"][0]["reason"] == "not a node in this index"


class TestLeases:
    def test_two_sessions_never_get_the_same_node(self, indexed, agent_repo):
        first = summary_work(indexed, agent_repo, limit=2)
        second = summary_work(indexed, agent_repo, limit=2)
        assert not {i["id"] for i in first["items"]} & {i["id"] for i in second["items"]}

    def test_when_everything_left_is_leased_the_other_session_waits(self, indexed, agent_repo):
        summary_work(indexed, agent_repo, limit=25)
        waiting = summary_work(indexed, agent_repo, limit=25)
        assert waiting["status"] == "waiting" and waiting["retry_after_seconds"] > 0

    def test_an_expired_lease_is_handed_out_again_and_the_old_one_refused(self, indexed, agent_repo):
        now = time.time()
        first = summary_work(indexed, agent_repo, limit=1, level="symbols", now=now)
        later = now + LEASE_SECONDS + 1
        again = summary_work(indexed, agent_repo, limit=1, level="symbols", now=later)
        assert again["items"][0]["id"] == first["items"][0]["id"]
        stale = submit_summaries(indexed, [write_summary(first["items"][0])], now=later)
        assert "no current lease" in stale["rejected"][0]["reason"]


class TestLimits:
    def test_a_session_stops_at_its_limit(self, service, agent_repo):
        set_value(project_config_path(agent_repo), "summaries.max_agent_nodes_per_session", 2)
        work = dispatch("summary_work", {"limit": 10}, service)
        assert len(work["items"]) == 2 and work["session_budget_left"] == 2
        dispatch("submit_summaries", {"items": [write_summary(i) for i in work["items"]]}, service)
        assert "limit" in dispatch("summary_work", {}, service)["reason"]

    def test_a_rejected_item_does_not_spend_the_budget_twice(self, service, indexed):
        work = dispatch("summary_work", {"level": "symbols", "limit": 1}, service)
        item = work["items"][0]
        dispatch("submit_summaries", {"items": [
            {"id": item["id"], "lease": item["lease"], "summary": "This function does stuff"}]},
            service)
        assert service.agent_written == 0
        dispatch("submit_summaries", {"items": [write_summary(item)]}, service)
        assert service.agent_written == 1

    def test_nothing_is_offered_unless_agent_mode_was_chosen(self, indexed, sample_repo, tmp_path,
                                                             monkeypatch):
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
        monkeypatch.setenv("APPDATA", str(tmp_path / "cfg"))          # Windows
        service = RepoInsightService(sample_repo, store=indexed)
        for tool, args in (("summary_work", {}), ("submit_summaries", {"items": []})):
            result = dispatch(tool, args, service)
            assert "not enabled" in result["error"] and "summaries.mode agent" in result["hint"]


class TestServer:
    """The real MCP server over stdio: tools and prompts appear only in agent mode."""

    @staticmethod
    def exchange(repo, env):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        params = StdioServerParameters(command=sys.executable, args=["-m", "repo_insight.mcp"],
                                       cwd=str(repo), env={**os.environ, **env,
                                                           "REPO_INSIGHT_EMBED_BACKEND": "none"})

        async def run():
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    tools = {t.name for t in (await session.list_tools()).tools}
                    prompts = {p.name: p for p in (await session.list_prompts()).prompts}
                    work = None
                    if "summary_work" in tools:
                        call = await session.call_tool("summary_work", {"limit": 2})
                        work = json.loads(call.content[0].text)
                        items = [write_summary(item) for item in work["items"]]
                        submitted = await session.call_tool("submit_summaries", {"items": items})
                        work["submitted"] = json.loads(submitted.content[0].text)
                    text = None
                    if "summarize_repo" in prompts:
                        got = await session.get_prompt("summarize_repo", {"limit": "40"})
                        text = got.messages[0].content.text
                    return tools, prompts, work, text

        return asyncio.run(asyncio.wait_for(run(), timeout=60))

    def test_default_mode_offers_neither(self, git_repo, tmp_path):
        tools, prompts, _, _ = self.exchange(git_repo, {"XDG_CONFIG_HOME": str(tmp_path / "cfg")})
        assert "summary_work" not in tools and "summarize_repo" not in prompts
        assert prompts == {}                 # no prompt names a tool the agent cannot call
        assert tools == {"codebase_search", "read_symbol", "blast_radius", "trace_bug", "check_changes"}

    def test_agent_mode_offers_both_and_records_the_client(self, git_repo, tmp_path):
        set_value(project_config_path(git_repo), "summaries.mode", "agent")
        tools, prompts, work, text = self.exchange(git_repo, {"XDG_CONFIG_HOME": str(tmp_path / "cfg")})
        assert {"summary_work", "submit_summaries"} <= tools
        assert work["submitted"]["accepted"] == 2
        assert "summary_work" in text and "about 40" in text

        from repo_insight.store import GraphStore
        with GraphStore.open_existing(git_repo) as store:
            models = {row["summary_model"] for row in store.conn.execute(
                "SELECT summary_model FROM nodes WHERE summary_source = 'agent'")}
        assert models == {"mcp"}              # the Python SDK client's self-reported name


class TestCli:
    @pytest.fixture
    def repo(self, sample_repo, tmp_path, monkeypatch):
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
        monkeypatch.setenv("APPDATA", str(tmp_path / "cfg"))          # Windows
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))  # Windows reads the home folder from here
        monkeypatch.setenv("APPDATA", f"{tmp_path}/home/AppData/Roaming")
        assert main(["index", str(sample_repo), "--no-embed"]) == 0
        return sample_repo

    def test_agent_mode_says_how_to_start_and_that_it_must_be_saved(self, repo, capsys):
        assert main(["summarize", str(repo), "--mode", "agent"]) == 1
        out = capsys.readouterr().out
        assert "config set summaries.mode agent" in out
        assert "relationships" not in out                    # agents write nodes, not edges
        assert "summary_work" in out

    def test_with_agent_mode_saved_and_claude_registered(self, repo, capsys):
        main(["-C", str(repo), "config", "set", "summaries.mode", "agent"])
        main(["connect", str(repo), "--agent", "claude", "--scope", "project"])
        capsys.readouterr()
        assert main(["summarize", str(repo)]) == 0
        assert "/mcp__repo-insight__summarize_repo" in capsys.readouterr().out
