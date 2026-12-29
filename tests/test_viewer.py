"""The browser map: payload shape, layout, and self-containment."""

from __future__ import annotations

import json
import re

import pytest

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
        html = out.read_text(encoding="utf-8")
        assert html.startswith("<!doctype html>")
        assert "/*__GRAPH_DATA__*/" not in html
        assert "<canvas" in html

    def test_pulls_nothing_from_the_network(self, indexed, tmp_path):
        html = build_viewer(indexed, tmp_path / "map.html").read_text(encoding="utf-8")
        assert not re.search(r'(src|href)\s*=\s*["\']https?://', html)

    def test_the_embedded_data_is_valid_json(self, indexed, tmp_path):
        html = build_viewer(indexed, tmp_path / "map.html").read_text(encoding="utf-8")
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

    def test_monorepo_module_cap_trims_leaf_modules_and_empty_folders_while_keeping_stories(
            self, tmp_path, monkeypatch):
        from repo_insight.indexer import index_repository
        from repo_insight.store import GraphStore

        monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
        monkeypatch.setenv("REPO_INSIGHT_DATA_DIR", str(tmp_path / "maps"))
        root = tmp_path / "mono"
        (root / "core").mkdir(parents=True)
        (root / "core" / "__init__.py").write_text("", encoding="utf-8")
        (root / "core" / "hub.py").write_text("def shared():\n    return 1\n", encoding="utf-8")
        (root / "cli.py").write_text(
            "from core.hub import shared\ndef main():\n    return shared()\nif __name__ == '__main__':\n    main()\n",
            encoding="utf-8",
        )
        for i in range(60):
            leaf = root / "plugins" / f"p{i:03d}"
            leaf.mkdir(parents=True)
            code = "from core.hub import shared\ndef run():\n    return shared()\n" if i < 5 else "def idle():\n    return 0\n"
            (leaf / "mod.py").write_text(code, encoding="utf-8")

        with GraphStore.open(root) as store:
            index_repository(root, store)
            payload = build_payload(store, max_nodes=30, max_modules=12)

        assert payload["stats"]["modules_total"] == 63
        assert payload["stats"]["modules_shown"] == 12
        ids = {n["id"] for n in payload["nodes"]}
        # Entry point and its story module survive; idle plugin folders with 0 kept modules are pruned
        assert {"cli", "cli.main", "core.hub", "core.hub.shared"} <= ids
        kept_modules = {n["id"] for n in payload["nodes"] if n["k"] == "module"}
        for n in payload["nodes"]:
            if n["k"] in ("function", "class") and n["m"]:
                assert n["m"] in kept_modules
        assert payload["stats"]["directories"] < 20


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


def test_no_field_of_a_node_overwrites_its_position(tmp_path):
    # Exits once shared the key "x" with the position: every node with an exit
    # lost its place and the whole map drew nothing.
    import textwrap
    from repo_insight.indexer import index_repository
    from repo_insight.store import GraphStore
    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (root / "pkg" / "io.py").write_text(textwrap.dedent('''
        import subprocess

        def save(path):
            with open(path, "w") as handle:
                handle.write("x")
            subprocess.run(["sync"])
    '''), encoding="utf-8")
    with GraphStore.open(root) as store:
        index_repository(root, store)
        nodes = {n["id"]: n for n in build_payload(store)["nodes"]}
    save = nodes["pkg.io.save"]
    assert isinstance(save["x"], (int, float)) and isinstance(save["y"], (int, float))
    assert "filesystem: open" in save["ex"]
    assert all(isinstance(n["x"], (int, float)) for n in nodes.values())


class TestReadingOnTheMap:
    """The reading tree in the page: Start here, stories, and "you are here"."""

    @pytest.fixture
    def shop(self, tmp_path):
        import textwrap
        from repo_insight.indexer import index_repository
        from repo_insight.store import GraphStore
        from tests.test_hierarchy import write
        from tests.test_reading_tree import FILES
        repo = write(tmp_path / "shop", {rel: textwrap.dedent(text) for rel, text in FILES.items()})
        store = GraphStore.open(repo)
        index_repository(repo, store)
        yield store
        store.close()

    def _story(self, payload, node_id):
        index = {n["id"]: i for i, n in enumerate(payload["nodes"])}
        steps = payload["walks"][index[node_id]]
        return [(payload["nodes"][i]["id"], depth, flags, hidden) for i, depth, flags, hidden in steps]

    def test_start_here_lists_entry_points_by_kind(self, shop):
        payload = build_payload(shop)
        kinds = {group["kind"]: [payload["nodes"][e["i"]]["id"] for e in group["top"]]
                 for group in payload["start"]["entries"]}
        assert kinds["console"] == ["shop.cli.main"]
        assert "shop.web.total" in kinds["route"]

    def test_an_entry_points_story_matches_the_agents_walk(self, shop):
        from repo_insight.reading_tree import walk
        payload = build_payload(shop)
        story = self._story(payload, "shop.cli.main")
        expected = walk(shop, "shop.cli.main", max_nodes=60, max_depth=6)
        assert [(node, depth) for node, depth, _, _ in story] == [(s.node_id, s.depth) for s in expected]
        seen = [flags for node, _, flags, _ in story if node == "shop.pricing._round"]
        assert seen[0] & 2 == 0 and seen[1] & 2        # told once, then "seen above"

    def test_every_function_knows_where_it_is(self, shop):
        payload = build_payload(shop)
        nodes = payload["nodes"]
        node = next(n for n in nodes if n["id"] == "shop.pricing._round")
        assert [nodes[i]["id"] if isinstance(i, int) else i for i in node["rt"]] == [
            "shop.cli.main", "shop.pricing.checkout", "shop.pricing.basket_total", "shop.pricing._round"]
        assert node["rk"] == "console"
        dead = next(n for n in nodes if n["id"] == "shop.legacy.old_helper")
        assert dead["rk"] == "unreached: nothing in the code calls it"
        main = next(n for n in nodes if n["id"] == "shop.cli.main")
        assert main["role"] == "console"

    def test_entry_stories_stay_whole_on_a_small_map(self, shop):
        payload = build_payload(shop, max_nodes=3)
        ids = {n["id"] for n in payload["nodes"]}
        assert {"shop.cli.main", "shop.cli.load", "shop.cli.read_file",
                "shop.pricing.checkout", "shop.pricing._round"} <= ids
        assert all(hidden == 0 for _, _, _, hidden in self._story(payload, "shop.cli.main"))

    def test_a_story_counts_the_calls_it_cannot_show(self, shop):
        from repo_insight.viewer import _reading
        kept = [n for n in shop.iter_nodes() if n.id != "shop.cli.read_file"]
        index = {n.id: i for i, n in enumerate(kept)}
        walks = _reading(shop, kept, index, [])["walks"]
        load = [step for step in walks[index["shop.cli.main"]] if kept[step[0]].id == "shop.cli.load"][0]
        assert load[3] == 1                            # read_file is off the map, and said so


def test_ui_serves_the_page_to_this_machine_at_a_secret_path(tmp_path):
    """The map sits in a private hidden folder a snap browser cannot open by file://."""
    import threading
    import urllib.error
    import urllib.request

    from repo_insight.cli import serve_page

    page = tmp_path / "map.html"
    page.write_text("<html>the map</html>", encoding="utf-8")
    server, url = serve_page(page)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        assert url.startswith("http://127.0.0.1:")
        assert server.server_address[0] == "127.0.0.1"
        assert urllib.request.urlopen(url).read() == b"<html>the map</html>"
        base = url.rsplit("/", 2)[0]
        for wrong in (base + "/", base + "/map.html", url + "../graph.db"):
            with pytest.raises(urllib.error.HTTPError) as err:
                urllib.request.urlopen(wrong)
            assert err.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
