"""Every file, class and function is one node with its own id, named by where it sits.

Found checking Django's map against Python's own parser (8 Nov 2026): a second
definition with the same name (a property's setter, `lock` for Windows and for POSIX)
overwrote the first, 118 of them; and `def templatize(): from .template import
templatize` vanished, its local import taken as a module-level re-export.
"""
from __future__ import annotations

import textwrap

from repo_insight.indexer import index_repository
from repo_insight.store import GraphStore
from tests.test_hierarchy import write


def _index(tmp_path, monkeypatch, files):
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
    repo = write(tmp_path / "ids", {k: textwrap.dedent(v) for k, v in files.items()})
    store = GraphStore.open(repo)
    report = index_repository(repo, store)
    return repo, store, report


def _calls(store, src):
    return {row["dst"] for row in store.conn.execute(
        "SELECT dst FROM edges WHERE src = ? AND kind = 'CALLS'", (src,))}


def _parent(store, node_id):
    return store.get_node(node_id).parent


def test_files_classes_and_functions_are_named_by_where_they_sit(tmp_path, monkeypatch):
    _, store, report = _index(tmp_path, monkeypatch, {"get_map.py": """
        def build_map():
            return fetch_map()

        def fetch_map():
            return 1

        class MapBuilder:
            def fetch(self):
                return fetch_map()
    """})
    with store:
        assert {"get_map.build_map", "get_map.fetch_map", "get_map.MapBuilder",
                "get_map.MapBuilder.fetch"} <= {n.id for n in store.iter_nodes()}
        assert _parent(store, "get_map.MapBuilder.fetch") == "get_map.MapBuilder"
        assert _parent(store, "get_map.MapBuilder") == "get_map"
        assert _calls(store, "get_map.build_map") == {"get_map.fetch_map"}
        assert not report.lost_definitions


def test_a_property_setter_is_its_own_node(tmp_path, monkeypatch):
    _, store, report = _index(tmp_path, monkeypatch, {"qs.py": """
        def load(): return 1
        def save(v): return v

        class QuerySet:
            @property
            def query(self):
                return load()

            @query.setter
            def query(self, value):
                save(value)
    """})
    with store:
        assert store.get_node("qs.QuerySet.query") is not None
        assert store.get_node("qs.QuerySet.query~2") is not None
        assert _calls(store, "qs.QuerySet.query") == {"qs.load"}
        assert _calls(store, "qs.QuerySet.query~2") == {"qs.save"}
        assert not report.lost_definitions


def test_platform_variants_each_keep_their_own_calls(tmp_path, monkeypatch):
    _, store, _ = _index(tmp_path, monkeypatch, {"locks.py": """
        import os

        def win_lock(f): return f
        def posix_lock(f): return f

        if os.name == "nt":
            def lock(f):
                return win_lock(f)
        else:
            def lock(f):
                return posix_lock(f)
    """})
    with store:
        assert _calls(store, "locks.lock") == {"locks.win_lock"}
        assert _calls(store, "locks.lock~2") == {"locks.posix_lock"}


def test_a_function_nested_in_a_repeated_function_belongs_to_that_one(tmp_path, monkeypatch):
    _, store, report = _index(tmp_path, monkeypatch, {"deletion.py": """
        def SET(value):
            if callable(value):
                def set_on_delete(collector):
                    return value()
            else:
                def set_on_delete(collector):
                    return value
            return set_on_delete
    """})
    with store:
        ids = {n.id for n in store.iter_nodes() if n.name == "set_on_delete"}
        assert ids == {"deletion.SET.<locals>.set_on_delete", "deletion.SET.<locals>.set_on_delete~2"}
        assert all(_parent(store, i) == "deletion.SET" for i in ids)
        assert not report.lost_definitions


def test_an_import_inside_a_function_binds_only_there(tmp_path, monkeypatch):
    _, store, report = _index(tmp_path, monkeypatch, {
        "pkg/__init__.py": """
            def templatize(src):
                from .template import templatize
                return templatize(src)
        """,
        "pkg/template.py": """
            def templatize(src):
                return src
        """,
        "app.py": """
            from pkg import templatize

            def render(s):
                return templatize(s)
        """,
    })
    with store:
        assert store.get_node("pkg.templatize").file_path == "pkg/__init__.py"
        assert store.get_node("pkg.template.templatize").file_path == "pkg/template.py"
        assert _calls(store, "pkg.templatize") == {"pkg.template.templatize"}
        assert _calls(store, "app.render") == {"pkg.templatize"}
        assert not report.lost_definitions


def test_reindexing_keeps_the_ids(tmp_path, monkeypatch):
    repo, store, _ = _index(tmp_path, monkeypatch, {"qs.py": """
        class QuerySet:
            @property
            def query(self):
                return 1

            @query.setter
            def query(self, value):
                pass
    """})
    with store:
        (repo / "qs.py").write_text((repo / "qs.py").read_text(encoding="utf-8") + "\n\ndef extra():\n    return 2\n", encoding="utf-8")
        report = index_repository(repo, store)
        assert {"qs.QuerySet.query", "qs.QuerySet.query~2", "qs.extra"} <= {n.id for n in store.iter_nodes()}
        assert not report.lost_definitions


def test_callers_in_unchanged_files_follow_a_definition_that_moved(tmp_path, monkeypatch):
    """Django's storage.py became a storage/ package; callers that did not change kept
    an edge to django.core.files.storage.FileSystemStorage, which no longer existed."""
    repo, store, _ = _index(tmp_path, monkeypatch, {
        "pkg/__init__.py": "",
        "pkg/storage.py": "class FileSystemStorage:\n    pass\n",
        "app.py": "from pkg.storage import FileSystemStorage\n\n\ndef make():\n    return FileSystemStorage()\n",
    })
    with store:
        assert _calls(store, "app.make") == {"pkg.storage.FileSystemStorage"}
        (repo / "pkg/storage.py").unlink()
        write(repo, {"pkg/storage/__init__.py": "from .filesystem import FileSystemStorage\n",
                     "pkg/storage/filesystem.py": "class FileSystemStorage:\n    pass\n"})
        index_repository(repo, store)
        assert _calls(store, "app.make") == {"pkg.storage.filesystem.FileSystemStorage"}
        dangling = store.conn.execute(
            "SELECT e.dst FROM edges e LEFT JOIN nodes n ON n.id = e.dst "
            "WHERE n.id IS NULL AND e.external = 0").fetchall()
        assert not dangling


def test_a_deleted_function_leaves_no_edge_to_nothing(tmp_path, monkeypatch):
    repo, store, _ = _index(tmp_path, monkeypatch, {
        "lib.py": "def old():\n    return 1\n\n\ndef keep():\n    return 2\n",
        "app.py": "import lib\n\n\ndef run():\n    return lib.old() + lib.keep()\n",
    })
    with store:
        assert _calls(store, "app.run") == {"lib.old", "lib.keep"}
        (repo / "lib.py").write_text("def keep():\n    return 2\n", encoding="utf-8")
        index_repository(repo, store)
        internal = {row["dst"] for row in store.conn.execute(
            "SELECT dst FROM edges WHERE src = 'app.run' AND kind = 'CALLS' AND external = 0")}
        assert internal == {"lib.keep"}
