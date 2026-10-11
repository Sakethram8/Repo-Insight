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


class TestFolders:
    def test_folders_are_drawn_as_discs_around_their_modules(self, indexed):
        payload = build_payload(indexed)
        nodes = {n["id"]: n for n in payload["nodes"]}
        app = nodes["dir:app"]
        assert app["k"] == "directory" and app["r"] > 0 and app["c"] == 7
        for module in ("app.auth", "app.db", "app.models"):
            m = nodes[module]
            assert ((m["x"] - app["x"]) ** 2 + (m["y"] - app["y"]) ** 2) ** 0.5 < app["r"]
            assert m["p"] == "dir:app"
        assert payload["stats"]["directories"] == 2

    def test_a_folder_of_tests_counts_as_tests(self, indexed):
        nodes = {n["id"]: n for n in build_payload(indexed)["nodes"]}
        assert nodes["dir:tests"]["t"] == 1 and nodes["dir:app"]["t"] == 0

    def test_folder_dependencies_carry_their_weight(self, indexed):
        depends = [e for e in build_payload(indexed)["edges"] if e["k"] == "DEPENDS_ON"]
        assert depends and depends[0]["s"] == "dir:tests" and depends[0]["n"] > 0

    def test_folders_and_modules_survive_the_node_cap(self, indexed):
        ids = {n["id"] for n in build_payload(indexed, max_nodes=1)["nodes"]}
        assert {"dir:app", "dir:tests", "app.auth"} <= ids

    def test_the_repo_root_is_not_drawn(self, indexed):
        assert "<repo>" not in {n["id"] for n in build_payload(indexed)["nodes"]}


class TestPacking:
    """Folder layout: discs packed without overlap, compact even when flat and large."""

    @staticmethod
    def discs(count, links, seed=3):
        import random

        rng = random.Random(seed)
        ids = [f"m{i}" for i in range(count)]
        radii = {i: rng.uniform(20, 60) for i in ids}
        weights = {tuple(sorted(rng.sample(ids, 2))): 1.0 for _ in range(links)}
        return ids, radii, weights

    def test_no_two_discs_overlap(self):
        from repo_insight.viewer import GAP, _pack_discs

        ids, radii, weights = self.discs(250, 600)
        placed = _pack_discs(ids, radii, weights)
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                gap = ((placed[a][0] - placed[b][0]) ** 2 + (placed[a][1] - placed[b][1]) ** 2) ** 0.5
                assert gap >= radii[a] + radii[b] + GAP - 1e-6

    def test_a_large_flat_folder_stays_compact_and_fast(self):
        import math
        import time

        from repo_insight.viewer import _pack_discs

        ids, radii, weights = self.discs(600, 1500)
        started = time.perf_counter()
        placed = _pack_discs(ids, radii, weights)
        assert time.perf_counter() - started < 5
        extent = max(math.hypot(*placed[i]) + radii[i] for i in ids)
        ideal = math.sqrt(sum(r * r for r in radii.values()) / 0.75)
        assert extent < 1.6 * ideal

    def test_connected_discs_end_up_closer_than_unconnected_ones(self):
        import math

        from repo_insight.viewer import _pack_discs

        ids, radii, _ = self.discs(40, 0)
        pairs = [("m0", "m1"), ("m2", "m3"), ("m4", "m5")]
        placed = _pack_discs(ids, radii, {pair: 10.0 for pair in pairs})
        dist = lambda a, b: math.hypot(placed[a][0] - placed[b][0], placed[a][1] - placed[b][1])
        linked = sum(dist(a, b) for a, b in pairs) / len(pairs)
        others = [dist(a, b) for a in ids for b in ids if a < b and (a, b) not in pairs]
        assert linked < sum(others) / len(others)

    def test_packing_is_deterministic(self):
        from repo_insight.viewer import _pack_discs

        ids, radii, weights = self.discs(80, 150)
        assert _pack_discs(ids, radii, weights) == _pack_discs(list(reversed(ids)), radii, weights)
