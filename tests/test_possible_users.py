"""Calls to a method of the same name on values the map knows are another package's."""
from __future__ import annotations

import pytest

from repo_insight.mcp.service import RepoInsightService
from repo_insight.mcp.workflow import blast_radius
from tests.test_value_types import build


def test_calls_on_values_of_another_package_are_not_possible_users(tmp_path):
    # minio-go: 37 "possible" callers of StringSet.Add were http.Header's and time.Time's.
    pytest.importorskip("tree_sitter_go")
    build(tmp_path, {"go.mod": "module example.com/m\n", "set.go": """
        package m

        import (
            "net/http"
            "net/url"
            "time"
        )

        type Set struct{}

        func (s Set) Add(k string) {}

        type Bag struct{}

        func (b Bag) Add(k string) {}

        func own() { s := Set{}; s.Add("x") }
        func header() { h := make(http.Header); h.Add("a", "b") }
        func values() { v := url.Values{}; v.Add("a", "b") }
        func request(req *http.Request) { req.Header.Add("a", "b") }
        func later() { time.Now().Add(3) }
        func unknown() { thing := mystery(); thing.Add("x") }
        """})
    said = blast_radius(RepoInsightService(tmp_path), "set.Set.Add")
    assert "1 direct user(s)" in said
    assert "1 more call(s) to .Add()" in said and "set.go:22" in said, said


def test_a_user_outside_any_function_is_said_to_be_a_file(tmp_path):
    build(tmp_path, {"a.py": """
        def make(x): return x
        """, "counter.py": """
        from a import make
        made = make(1)
        """})
    assert "- counter (counter.py, outside any function: line 2)" in blast_radius(RepoInsightService(tmp_path), "a.make")
