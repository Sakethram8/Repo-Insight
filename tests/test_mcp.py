"""The MCP tool surface — the contract coding agents actually see."""

from __future__ import annotations

import json
import os

import pytest

from repo_insight.mcp import TOOL_DEFINITIONS, dispatch, public_tool_definitions
from repo_insight.mcp.service import RepoInsightService


@pytest.fixture
def service(indexed, sample_repo):
    return RepoInsightService(sample_repo, store=indexed)


class TestToolDefinitions:
    def test_every_tool_has_a_handler_and_a_schema(self):
        for tool in TOOL_DEFINITIONS:
            assert tool["description"].strip()
            assert tool["input_schema"]["type"] == "object"
            assert callable(tool["handler"])

    def test_published_definitions_hide_internals(self):
        assert all("handler" not in tool for tool in public_tool_definitions())

    def test_definitions_are_json_serializable(self):
        json.dumps(public_tool_definitions())

    def test_tool_names_are_unique(self):
        names = [tool["name"] for tool in TOOL_DEFINITIONS]
        assert len(names) == len(set(names))


class TestDispatch:
    def test_unknown_tool_reports_what_exists(self, service):
        result = dispatch("nope", {}, service)
        assert "error" in result and "search_code" in result["available"]

    def test_bad_arguments_are_reported_not_raised(self, service):
        assert "error" in dispatch("get_node", {"wrong": 1}, service)

    def test_every_result_is_json_serializable(self, service):
        for name, args in [
            ("index_status", {}), ("module_map", {}), ("search_code", {"query": "login"}),
            ("get_node", {"fqn": "app.auth.login"}), ("who_calls", {"fqn": "app.db.query"}),
            ("what_it_calls", {"fqn": "app.api.handler"}), ("data_flow", {"fqn": "app.auth.login"}),
            ("find_tests", {"fqn": "app.auth.login"}), ("explain_change", {"fqn": "app.auth.login"}),
        ]:
            json.dumps(dispatch(name, args, service), default=str)


class TestNodeTools:
    def test_get_node_includes_summary_and_relationships(self, service):
        result = dispatch("get_node", {"fqn": "app.auth.login"}, service)
        assert result["signature"] == "login(name, password) -> User"
        assert result["summary"] == "Authenticate a user and return them"
        kinds = {edge["kind"] for edge in result["outgoing"]}
        assert {"CALLS", "MUTATES", "RETURNS", "RAISES"} <= kinds
        # login writes config.DEBUG; connect is the one that reads a value
        reads = dispatch("get_node", {"fqn": "app.db.connect"}, service)["outgoing"]
        assert any(edge["kind"] == "READS" and edge["value"] == "DATABASE_URL"
                   for edge in reads)

    def test_a_bare_name_resolves(self, service):
        assert dispatch("get_node", {"fqn": "login"}, service)["fqn"] == "app.auth.login"

    def test_an_unknown_name_suggests_alternatives(self, service):
        result = dispatch("get_node", {"fqn": "app.auth.loginn"}, service)
        assert "error" in result
        assert "hint" in result or "did_you_mean" in result

    def test_get_source_returns_the_code(self, service):
        result = dispatch("get_source", {"fqn": "app.db.connect"}, service)
        assert "def connect():" in result["source"]


class TestGraphTools:
    def test_who_calls_reports_paths(self, service):
        result = dispatch("who_calls", {"fqn": "app.db.query", "depth": 3}, service)
        paths = {hit["path"] for hit in result["callers"]}
        assert "handler → login → query" in paths

    def test_path_between_walks_the_chain(self, service):
        result = dispatch("path_between", {"source": "handler", "target": "connect"}, service)
        assert result["connected"] and result["hops"] == 3

    def test_path_between_reports_disconnection(self, service):
        result = dispatch("path_between",
                          {"source": "app.models.User.display", "target": "app.api.handler"},
                          service)
        assert result["connected"] is False

    def test_data_flow_separates_reads_from_writes(self, service):
        result = dispatch("data_flow", {"fqn": "app.auth.login"}, service)
        assert result["mutates"][0]["value"] == "DEBUG"
        assert result["returns"][0]["target"] == "app.models.User"

    def test_module_map_lists_modules_and_dependencies(self, service):
        result = dispatch("module_map", {}, service)
        assert result["module_count"] >= 7
        assert any(dep["source"] == "app.auth" for dep in result["dependencies"])

    def test_module_map_drills_into_one_module(self, service):
        result = dispatch("module_map", {"module": "app.models"}, service)
        assert {c["name"] for c in result["classes"]} == {"User", "AdminUser"}


class TestAgentWorkflow:
    def test_explain_change_briefs_before_an_edit(self, service):
        result = dispatch("explain_change", {"fqn": "app.db.query"}, service)
        assert result["does"]
        assert any(hit["fqn"] == "app.auth.login" for hit in result["breaks_if_changed"])
        assert result["covering_tests"]
        assert "callers" in result["risk"]

    def test_find_tests_reaches_through_the_call_chain(self, service):
        result = dispatch("find_tests", {"fqn": "app.db.query", "depth": 4}, service)
        assert result["tests"][0]["fqn"] == "tests.test_login.test_login_returns_user"

    def test_store_summary_writes_back(self, service, indexed):
        dispatch("store_summary",
                 {"fqn": "app.models.AdminUser.display", "summary": "Prefixes admin:"}, service)
        assert indexed.get_node("app.models.AdminUser.display").summary == "Prefixes admin:"

    def test_search_returns_summaries(self, service):
        results = dispatch("search_code", {"query": "authenticate"}, service)["results"]
        assert results and "summary" in results[0]

    def test_reindex_reports_what_changed(self, service):
        result = dispatch("reindex", {}, service)
        assert result["files_unchanged"] > 0


class TestStdioServer:
    """Start the real server over stdio, as an agent would.

    Everything above calls dispatch() directly, which cannot notice a change in
    the MCP SDK's server API. This test can.
    """

    def test_server_answers_a_real_client(self, indexed, sample_repo):
        import asyncio
        import sys

        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "repo_insight.mcp", "--repo", str(sample_repo)],
            env=dict(os.environ),            # the SDK passes on only a few variables by default
        )

        async def exchange() -> tuple[set[str], str, dict]:
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    tools = await session.list_tools()
                    call = await session.call_tool("inspect_symbol", {"symbol_id": "app.auth.login"})
                    hidden = await session.call_tool("get_source", {"fqn": "app.auth.login"})
                    return ({t.name for t in tools.tools}, call.content[0].text,
                            json.loads(hidden.content[0].text))

        names, source, hidden = asyncio.run(asyncio.wait_for(exchange(), timeout=30))
        assert names == {"debug_context", "trace_failing_test", "inspect_symbol"}
        assert source.startswith("app.auth.login | function | app/auth.py:")   # plain text
        assert "def login" in source
        assert "unknown tool" in hidden["error"]       # 0.5's tools are not reachable by default

    def test_legacy_tools_on_request(self, indexed, sample_repo):
        import asyncio
        import sys

        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "repo_insight.mcp", "--repo", str(sample_repo), "--legacy-tools"],
            env=dict(os.environ))

        async def exchange():
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    tools = await session.list_tools()
                    call = await session.call_tool("get_source", {"fqn": "app.auth.login"})
                    return {t.name for t in tools.tools}, json.loads(call.content[0].text)

        names, source = asyncio.run(asyncio.wait_for(exchange(), timeout=30))
        assert names == {"search_code", "get_source", "walk", "who_calls", "start_here"}
        assert source["fqn"] == "app.auth.login"

    def test_a_fresh_repository_works_with_no_repo_setting_and_no_index(self, git_repo):
        """What a user-scope registration looks like: the agent starts the server in
        the project, with no --repo, and nobody has run `repo-insight index`."""
        import asyncio
        import sys

        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        from repo_insight.store import store_path

        assert not store_path(git_repo).exists()
        params = StdioServerParameters(
            command=sys.executable, args=["-m", "repo_insight.mcp"], cwd=str(git_repo),
            env={**os.environ, "REPO_INSIGHT_EMBED_BACKEND": "none"},
        )

        async def exchange():
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    init = await session.initialize()
                    tools = await session.list_tools()
                    call = await session.call_tool("debug_context", {"issue_text": "authenticate login"})
                    missing = await session.call_tool("inspect_symbol", {"symbol_id": "no_such_thing"})
                    return init, tools, call, missing

        init, tools, call, missing = asyncio.run(asyncio.wait_for(exchange(), timeout=60))
        assert missing.content[0].text.startswith("error: 'no_such_thing' is not in the map")
        assert missing.is_error
        assert "debug_context" in init.instructions
        assert all("repo" in tool.input_schema["properties"] for tool in tools.tools)
        hints = {tool.name: tool.annotations for tool in tools.tools}
        assert hints["trace_failing_test"].destructive_hint and not hints["trace_failing_test"].read_only_hint
        assert hints["debug_context"].read_only_hint and not hints["debug_context"].destructive_hint
        assert all(h is not None and h.open_world_hint is False for h in hints.values())
        assert not call.is_error
        assert "app.auth.login" in call.content[0].text
        assert store_path(git_repo).exists()
