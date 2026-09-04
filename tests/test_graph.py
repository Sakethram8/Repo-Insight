"""Traversal: blast radius, impact radius, paths and aggregate views."""

from __future__ import annotations

import pytest

from repo_insight.graph import CodeGraph


@pytest.fixture
def graph(indexed):
    return CodeGraph(indexed)


class TestBlastRadius:
    def test_finds_transitive_callers(self, graph):
        reached = {hit.id for hit in graph.blast_radius("app.db.query", max_depth=4)}
        assert {"app.auth.login", "app.api.handler"} <= reached

    def test_reports_the_call_chain_not_just_the_distance(self, graph):
        hit = next(h for h in graph.blast_radius("app.db.query", 4) if h.id == "app.api.handler")
        assert hit.path_str() == "handler → login → query"

    def test_depth_limits_the_walk(self, graph):
        shallow = {h.id for h in graph.blast_radius("app.db.query", max_depth=1)}
        assert "app.auth.login" in shallow and "app.api.handler" not in shallow

    def test_a_leaf_has_an_empty_radius(self, graph):
        assert graph.blast_radius("app.api.handler", 3) == []


class TestImpactRadius:
    def test_finds_transitive_callees(self, graph):
        reached = {hit.id for hit in graph.impact_radius("app.api.handler", max_depth=4)}
        assert {"app.auth.login", "app.db.query", "app.db.connect"} <= reached

    def test_external_calls_are_not_traversed(self, graph):
        reached = {hit.id for hit in graph.impact_radius("app.db.connect", max_depth=3)}
        assert not any("json" in node_id for node_id in reached)


class TestPaths:
    def test_finds_the_shortest_chain(self, graph):
        path = graph.shortest_path("app.api.handler", "app.db.query")
        assert [e.src for e in path] + [path[-1].dst] == [
            "app.api.handler", "app.auth.login", "app.db.query"]

    def test_returns_none_when_disconnected(self, graph):
        assert graph.shortest_path("app.models.User.display", "app.api.handler") is None

    def test_data_flow_edges_can_carry_a_path(self, graph):
        # login → config is a MUTATES/READS relationship, not a call.
        path = graph.shortest_path("app.auth.login", "app.config")
        assert path and path[0].kind in ("READS", "MUTATES")


class TestViews:
    def test_data_flow_groups_values_by_direction(self, graph):
        flow = graph.data_flow("app.auth.login")
        assert flow["mutates"][0]["value"] == "DEBUG"
        assert flow["returns"][0]["target"] == "app.models.User"
        assert any(c["caller"] == "app.api.handler" for c in flow["consumed_by"])

    def test_module_graph_aggregates_cross_module_edges(self, graph):
        pairs = {(m["source"], m["target"]) for m in graph.module_graph()["modules"]}
        assert ("app.auth", "app.db") in pairs

    def test_resolve_accepts_a_bare_name(self, graph):
        assert graph.resolve("login") == "app.auth.login"

    def test_resolve_returns_none_for_nonsense(self, graph):
        assert graph.resolve("no_such_symbol_anywhere") is None
