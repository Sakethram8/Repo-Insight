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
    assert {"start_here", "locate", "walk"} <= names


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
