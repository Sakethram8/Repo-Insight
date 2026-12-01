"""The reading tree through MCP: start_here, locate, walk, and routes on results."""

from __future__ import annotations

import textwrap

import pytest

from repo_insight.indexer import index_repository
from repo_insight.mcp import client_tool_definitions, dispatch
from repo_insight.mcp.service import RepoInsightService
from repo_insight.store import GraphStore
from tests.test_hierarchy import write
from tests.test_reading_tree import FILES


@pytest.fixture
def service(tmp_path, monkeypatch):
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
    repo = write(tmp_path / "shop-repo", {rel: textwrap.dedent(text) for rel, text in FILES.items()})
    store = GraphStore.open(repo)
    index_repository(repo, store)
    yield RepoInsightService(repo, store=store)
    store.close()


def test_the_tools_are_offered():
    names = {tool["name"] for tool in client_tool_definitions()}
    assert names == {"debug_context", "trace_failing_test", "inspect_symbol"}
    legacy = {tool["name"] for tool in client_tool_definitions(legacy=True)}
    assert legacy == {"start_here", "search_code", "get_source", "walk", "who_calls"}


class TestStartHere:
    def test_entry_points_by_kind_ranked_by_what_they_lead_to(self, service):
        result = dispatch("start_here", {}, service)
        kinds = list(result["entry_points"])
        assert kinds[:3] == ["console", "script", "route"]          # how a program starts first
        console = result["entry_points"]["console"]["top"][0]
        assert console["fqn"] == "shop.cli.main"
        assert "shop = shop.cli:main" in console["why"]
        assert console["leads_to"] >= 3                             # main, load, read_file…

    def test_says_what_is_shared_and_what_nothing_reaches(self, service):
        result = dispatch("start_here", {}, service)
        assert "shop.pricing.checkout" in {item["fqn"] for item in result["shared"]}
        largest = {item["fqn"]: item["why"] for item in result["unreached"]["largest"]}
        assert largest.get("shop.legacy.old_report") == "nothing in the code calls it"
        assert result["exits"]["filesystem"] >= 1                    # read_file opens a file


class TestYouAreHere:
    def test_search_results_carry_their_route(self, service):
        result = dispatch("search_code", {"query": "_round"}, service)
        hit = next(r for r in result["results"] if r["fqn"] == "shop.pricing._round")
        assert hit["you_are_here"] == "[console] cli.main → checkout → basket_total → _round"

    def test_get_node_carries_the_route_and_the_exits(self, service):
        result = dispatch("get_node", {"fqn": "shop.cli.read_file"}, service)
        assert result["you_are_here"] == "[console] cli.main → load → read_file"
        assert "filesystem: open" in result["exits"]

    def test_unreached_code_says_why(self, service):
        result = dispatch("get_node", {"fqn": "shop.legacy.old_helper"}, service)
        assert result["you_are_here"] == (
            "[unreached: nothing in the code calls it] legacy.old_report → old_helper")

    def test_a_guessed_step_is_marked(self, service):
        result = dispatch("get_node", {"fqn": "shop.sessions.SessionStore.save_session"}, service)
        assert result["you_are_here"].endswith("save_session?")


class TestLocate:
    def test_an_issue_in_plain_words_gives_places_to_start(self, service):
        result = dispatch("locate", {"issue": "basket total rounding is wrong"}, service)
        places = {place["fqn"]: place for place in result["start_at"]}
        assert "shop.pricing.basket_total" in places
        assert places["shop.pricing.basket_total"]["you_are_here"].startswith("[console] cli.main →")
        assert places["shop.pricing.basket_total"]["file"].startswith("shop/pricing.py:")

    def test_a_code_word_in_the_issue_points_at_its_callers(self, service):
        # Nothing here is named like the issue's words, but `_round(` is quoted:
        # the functions calling it are where to look.
        result = dispatch("locate", {"issue": "totals come out wrong: _round(value) truncates "
                                               "instead of rounding, see shop/pricing.py"}, service)
        assert "_round" in result["code_words"] and "truncates" not in result["code_words"]
        places = [place["fqn"] for place in result["start_at"]]
        assert "shop.pricing._round" in places
        assert all(place["file"].startswith("shop/pricing.py") for place in result["start_at"])

class TestWalk:
    def test_a_story_in_source_order_ending_at_exits(self, service):
        result = dispatch("walk", {"fqn": "main"}, service)
        lines = result["story"].splitlines()
        assert lines[:3] == ["cli.main", "  cli.load", "    cli.read_file"]
        assert "      ⇥ filesystem: open" in lines
        assert any(line.strip() == "pricing._round [seen above]" for line in lines)

    def test_an_unknown_name_gets_suggestions(self, service):
        result = dispatch("walk", {"fqn": "no_such_function"}, service)
        assert "error" in result


def test_a_map_from_before_routes_had_an_origin_opens_and_upgrades(tmp_path):
    # v11 stored the reading tree without `origin`; the v12 script indexes that column.
    import sqlite3
    from repo_insight.store import SCHEMA_VERSION, store_path
    repo = write(tmp_path / "old", {"pkg/__init__.py": "", "pkg/a.py": "def f():\n    return 1\n"})
    with GraphStore.open(repo) as store:
        index_repository(repo, store)
    conn = sqlite3.connect(store_path(repo))
    conn.execute("DROP TABLE reading_tree")
    conn.execute("CREATE TABLE reading_tree (node_id TEXT PRIMARY KEY, parent TEXT, read_order "
                 "INTEGER, hops INTEGER, via TEXT, via_link TEXT, subtree INTEGER, role TEXT, reason TEXT)")
    conn.execute("UPDATE meta SET value = '11' WHERE key = 'schema_version'")
    conn.commit()
    conn.close()
    with GraphStore.open(repo) as store:
        assert store.get_meta("schema_version") == SCHEMA_VERSION
        index_repository(repo, store)
        assert store.conn.execute("SELECT origin FROM reading_tree LIMIT 1").fetchone() is not None


class TestLeanTools:
    def test_search_code_with_an_issues_text_leads_with_places_to_start(self, service):
        issue = "Totals come out wrong: basket rounding gives float noise like 0.30000000000000004"
        result = dispatch("search_code", {"query": issue, "limit": 5}, service)
        leading = [r for r in result["results"] if r["kind"] == "start here"]
        assert leading and result["results"][0]["kind"] == "start here"
        assert all(r["you_are_here"] for r in leading)
        assert len({r["fqn"] for r in result["results"]}) == len(result["results"])   # no repeats

    def test_a_name_query_is_plain_search(self, service):
        result = dispatch("search_code", {"query": "basket_total"}, service)
        assert all(r["kind"] != "start here" for r in result["results"])

    def test_get_source_says_where_the_code_sits(self, service):
        result = dispatch("get_source", {"fqn": "shop.cli.read_file"}, service)
        assert result["you_are_here"] == "[console] cli.main → load → read_file"
        assert result["callers"] == 1 and "filesystem: open" in result["exits"]
        assert "def read_file" in result["source"]

    def test_who_calls_names_the_tests_that_cover_it(self, service):
        result = dispatch("who_calls", {"fqn": "shop.legacy.only_tested"}, service)
        assert any("test_only_tested" in test for test in result["tests"])
        assert all("test_" not in caller["fqn"] for caller in result["callers"])
