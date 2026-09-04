"""The browser map: payload shape, layout, and self-containment."""

from __future__ import annotations

import json
import re

from repo_insight.viewer import build_payload, build_viewer


class TestPayload:
    def test_contains_nodes_edges_and_stats(self, indexed):
        payload = build_payload(indexed, repo_name="sample")
        assert payload["repo"] == "sample"
        assert payload["nodes"] and payload["edges"]
        assert payload["stats"]["nodes_shown"] == len(payload["nodes"])

    def test_every_node_has_a_position(self, indexed):
        payload = build_payload(indexed)
        assert all(isinstance(n["x"], float) and isinstance(n["y"], float)
                   for n in payload["nodes"])

    def test_layout_is_deterministic(self, indexed):
        first = build_payload(indexed)["nodes"]
        second = build_payload(indexed)["nodes"]
        assert [(n["x"], n["y"]) for n in first] == [(n["x"], n["y"]) for n in second]

    def test_module_members_cluster_near_their_module(self, indexed):
        payload = build_payload(indexed)
        positions = {n["id"]: (n["x"], n["y"]) for n in payload["nodes"]}
        module = positions["app.auth"]
        member = positions["app.auth.login"]
        distance = ((module[0] - member[0]) ** 2 + (module[1] - member[1]) ** 2) ** 0.5
        assert distance < 60

    def test_summaries_ride_along_with_nodes(self, indexed):
        payload = build_payload(indexed)
        login = next(n for n in payload["nodes"] if n["id"] == "app.auth.login")
        assert login["s"] == "Authenticate a user and return them"

    def test_edges_carry_kind_and_detail(self, indexed):
        payload = build_payload(indexed)
        mutates = [e for e in payload["edges"] if e["k"] == "MUTATES"]
        assert mutates and mutates[0]["d"] == "DEBUG"

    def test_external_edges_are_left_out(self, indexed):
        payload = build_payload(indexed)
        ids = {n["id"] for n in payload["nodes"]}
        assert all(e["s"] in ids and e["t"] in ids for e in payload["edges"])

    def test_large_graphs_are_capped_by_importance(self, indexed):
        payload = build_payload(indexed, max_nodes=12)
        assert len(payload["nodes"]) <= 12 + payload["stats"].get("modules_forced", 0) + 20
        assert payload["stats"]["nodes_total"] > payload["stats"]["nodes_shown"]


class TestHTML:
    def test_writes_one_self_contained_file(self, indexed, tmp_path):
        out = build_viewer(indexed, tmp_path / "map.html", repo_name="sample")
        html = out.read_text()
        assert html.startswith("<!doctype html>")
        assert "/*__GRAPH_DATA__*/" not in html
        assert "<canvas" in html

    def test_pulls_nothing_from_the_network(self, indexed, tmp_path):
        html = build_viewer(indexed, tmp_path / "map.html").read_text()
        assert not re.search(r'(src|href)\s*=\s*["\']https?://', html)

    def test_the_embedded_data_is_valid_json(self, indexed, tmp_path):
        html = build_viewer(indexed, tmp_path / "map.html").read_text()
        raw = html.split("const DATA = ", 1)[1].split(";\n", 1)[0]
        assert json.loads(raw)["nodes"]
