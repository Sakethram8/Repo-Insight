"""Calls through an attribute are linked by what the attribute holds.

Found reading Django's map: `QuerySet.order_by` calls `obj.query.add_ordering()`,
and the map kept that as text, so nothing linked QuerySet to Query and 69% of
Django's calls led nowhere. What a class assigns to an attribute
(`self._query = sql.Query(model)`), and properties that return one, give the type.
"""
from __future__ import annotations

import textwrap

from repo_insight.indexer import index_repository
from repo_insight.store import GraphStore
from tests.test_hierarchy import write

QUERY = textwrap.dedent("""
    class Query:
        def add_ordering(self, *names):
            return names

        def chain(self):
            return self
""")

QUERYSET = textwrap.dedent("""
    from pkg import sql

    class QuerySet:
        def __init__(self, model=None, query=None):
            self.model = model
            self._query = query or sql.Query()

        @property
        def query(self):
            return self._query

        def _chain(self):
            return self

        def order_by(self, *names):
            obj = self._chain()
            obj.query.add_ordering(*names)
            return obj

        def again(self):
            return self.query.chain()

        def note(self, form):
            form.errors.clear_all()
""")


def _calls(store, src):
    return {row["dst"] for row in store.conn.execute(
        "SELECT dst FROM edges WHERE src = ? AND kind = 'CALLS'", (src,))}


def _repo(tmp_path, monkeypatch, extra=None):
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
    files = {"pkg/__init__.py": "", "pkg/sql.py": QUERY, "pkg/query.py": QUERYSET}
    return write(tmp_path / "attrs", {**files, **(extra or {})})


def test_a_call_through_an_attribute_reaches_the_method(tmp_path, monkeypatch):
    repo = _repo(tmp_path, monkeypatch)
    with GraphStore.open(repo) as store:
        index_repository(repo, store)
        assert "pkg.sql.Query.add_ordering" in _calls(store, "pkg.query.QuerySet.order_by")
        assert "pkg.sql.Query.chain" in _calls(store, "pkg.query.QuerySet.again")


def test_a_method_the_held_type_lacks_stays_unlinked(tmp_path, monkeypatch):
    repo = _repo(tmp_path, monkeypatch, {"pkg/errs.py": textwrap.dedent("""
        class ErrorList:
            def append(self, item):
                return item

        class Form:
            def __init__(self):
                self.errors = ErrorList()
    """)})
    with GraphStore.open(repo) as store:
        index_repository(repo, store)
        # Form.errors holds an ErrorList, which has no clear_all: left as written.
        assert _calls(store, "pkg.query.QuerySet.note") == {"form.errors.clear_all"}


def test_two_types_with_the_method_link_neither(tmp_path, monkeypatch):
    repo = _repo(tmp_path, monkeypatch, {"pkg/raw.py": textwrap.dedent("""
        class RawQuery:
            def chain(self):
                return self

        class RawQuerySet:
            def __init__(self):
                self.query = RawQuery()

        def use(thing):
            return thing.query.chain()
    """)})
    with GraphStore.open(repo) as store:
        index_repository(repo, store)
        called = _calls(store, "pkg.raw.use")
        assert "pkg.sql.Query.chain" not in called and "pkg.raw.RawQuery.chain" not in called
        # A class's own attribute still decides for calls on self.
        assert "pkg.sql.Query.chain" in _calls(store, "pkg.query.QuerySet.again")


def test_the_link_survives_reindexing_only_the_caller(tmp_path, monkeypatch):
    repo = _repo(tmp_path, monkeypatch)
    with GraphStore.open(repo) as store:
        index_repository(repo, store)
    (repo / "pkg/query.py").write_text(QUERYSET + "\n# touched\n", encoding="utf-8")
    with GraphStore.open(repo) as store:
        report = index_repository(repo, store)
        assert report.files_seen - report.files_unchanged == 1
        assert "pkg.sql.Query.add_ordering" in _calls(store, "pkg.query.QuerySet.order_by")


def test_the_link_survives_reindexing_only_the_held_class(tmp_path, monkeypatch):
    repo = _repo(tmp_path, monkeypatch)
    with GraphStore.open(repo) as store:
        index_repository(repo, store)
    (repo / "pkg/sql.py").write_text(QUERY + "\n# touched\n", encoding="utf-8")
    with GraphStore.open(repo) as store:
        index_repository(repo, store)
        assert "pkg.sql.Query.add_ordering" in _calls(store, "pkg.query.QuerySet.order_by")
