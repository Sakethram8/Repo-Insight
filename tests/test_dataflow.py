"""Data-flow edges — the part that makes the map explain values, not just calls."""

from __future__ import annotations

from repo_insight.dataflow import extract_type_names


class TestTypeExtraction:
    def test_unwraps_generic_containers(self):
        assert extract_type_names("Optional[User]") == ["User"]
        assert extract_type_names("list[Session]") == ["Session"]
        assert extract_type_names("Promise<User>") == ["User"]

    def test_keeps_dotted_references(self):
        assert extract_type_names("dict[str, models.Account]") == ["models.Account"]

    def test_drops_primitives_and_typing_noise(self):
        assert extract_type_names("int") == []
        assert extract_type_names("Optional[str]") == []
        assert extract_type_names(None) == []


class TestValueFlow:
    def test_reading_another_modules_value_becomes_a_reads_edge(self, indexed):
        reads = [e for e in indexed.edges_from("app.db.connect") if e.kind == "READS"]
        assert [(e.dst, e.detail) for e in reads] == [("app.config", "DATABASE_URL")]

    def test_writing_another_modules_value_becomes_a_mutates_edge(self, indexed):
        mutates = [e for e in indexed.edges_from("app.auth.login") if e.kind == "MUTATES"]
        assert [(e.dst, e.detail) for e in mutates] == [("app.config", "DEBUG")]

    def test_a_write_is_not_also_counted_as_a_read(self, indexed):
        reads = [e for e in indexed.edges_from("app.auth.login") if e.kind == "READS"]
        assert "DEBUG" not in (reads[0].detail if reads else "")

    def test_local_variables_do_not_create_edges(self, indexed):
        # `rows` and `conn` are locals; only cross-module values should appear.
        details = {e.detail for e in indexed.all_edges(["READS", "MUTATES"])}
        assert "rows" not in details and "conn" not in details


class TestTypeFlow:
    def test_return_annotations_become_returns_edges(self, indexed):
        returns = [e for e in indexed.edges_from("app.auth.login") if e.kind == "RETURNS"]
        assert [e.dst for e in returns] == ["app.models.User"]

    def test_parameter_annotations_become_accepts_edges(self, indexed):
        accepts = [e for e in indexed.edges_from("app.auth.logout") if e.kind == "ACCEPTS"]
        assert [(e.dst, e.detail) for e in accepts] == [("app.models.User", "user")]

    def test_raised_repo_exceptions_become_raises_edges(self, indexed):
        raises = [e for e in indexed.edges_from("app.auth.login") if e.kind == "RAISES"]
        assert [e.dst for e in raises] == ["app.errors.AuthError"]

    def test_primitive_annotations_do_not_create_edges(self, indexed):
        # `name: str` must not produce an ACCEPTS edge to anything.
        accepts = [e for e in indexed.edges_from("app.db.query") if e.kind == "ACCEPTS"]
        assert accepts == []


class TestCallsThroughParameters:
    """Calls made on an annotated parameter must resolve to the real method."""

    def _index(self, root, files):
        from repo_insight.indexer import index_repository
        from repo_insight.store import GraphStore

        for rel, content in files.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        store = GraphStore.open(root)
        index_repository(root, store)
        return store

    def test_a_method_call_on_a_typed_parameter_resolves(self, tmp_path):
        store = self._index(tmp_path, {
            "pkg/__init__.py": "",
            "pkg/store.py": "class Store:\n    def save(self, row):\n        return row\n",
            "pkg/service.py": (
                "from pkg.store import Store\n\n\n"
                "def persist(store: Store, row):\n    return store.save(row)\n"
            ),
        })
        calls = [(e.dst, e.external) for e in store.edges_from("pkg.service.persist")
                 if e.kind == "CALLS"]
        assert ("pkg.store.Store.save", False) in calls
        store.close()

    def test_it_works_through_optional_annotations(self, tmp_path):
        store = self._index(tmp_path, {
            "pkg/__init__.py": "",
            "pkg/store.py": "class Store:\n    def save(self, row):\n        return row\n",
            "pkg/service.py": (
                "from typing import Optional\n\nfrom pkg.store import Store\n\n\n"
                "def persist(store: Optional[Store], row):\n    return store.save(row)\n"
            ),
        })
        assert "pkg.store.Store.save" in {
            e.dst for e in store.edges_from("pkg.service.persist") if e.kind == "CALLS"}
        store.close()

    def test_unannotated_parameters_stay_external(self, tmp_path):
        store = self._index(tmp_path, {
            "pkg/__init__.py": "",
            "pkg/store.py": "class Store:\n    def save(self, row):\n        return row\n",
            "pkg/service.py": "def persist(store, row):\n    return store.save(row)\n",
        })
        calls = [(e.dst, e.external) for e in store.edges_from("pkg.service.persist")
                 if e.kind == "CALLS"]
        assert calls == [("store.save", True)]
        store.close()

    def test_a_method_the_type_does_not_have_is_not_invented(self, tmp_path):
        store = self._index(tmp_path, {
            "pkg/__init__.py": "",
            "pkg/store.py": "class Store:\n    def save(self, row):\n        return row\n",
            "pkg/service.py": (
                "from pkg.store import Store\n\n\n"
                "def persist(store: Store, row):\n    return store.nonexistent(row)\n"
            ),
        })
        calls = [(e.dst, e.external) for e in store.edges_from("pkg.service.persist")
                 if e.kind == "CALLS"]
        assert calls == [("store.nonexistent", True)]
        store.close()
