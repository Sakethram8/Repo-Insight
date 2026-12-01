"""Diff impact: precise to changed line ranges, not whole files."""

from __future__ import annotations

import subprocess

import pytest

from repo_insight.git_impact import GitError, changed_line_ranges, diff_impact
from repo_insight.indexer import index_repository
from repo_insight.store import GraphStore


@pytest.fixture
def indexed_git_repo(git_repo):
    store = GraphStore.open(git_repo)
    index_repository(git_repo, store)
    yield git_repo, store
    store.close()


def edit(path, old, new):
    path.write_text(path.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")


class TestHunks:
    def test_reads_changed_line_ranges(self, indexed_git_repo):
        repo, _ = indexed_git_repo
        edit(repo / "app" / "db.py", "return [conn, sql]", "return [conn, sql, 1]")
        ranges = changed_line_ranges(repo)
        assert "app/db.py" in ranges

    def test_a_clean_tree_has_no_ranges(self, indexed_git_repo):
        repo, _ = indexed_git_repo
        assert changed_line_ranges(repo) == {}

    def test_a_missing_git_repo_is_reported(self, sample_repo):
        with pytest.raises(GitError):
            changed_line_ranges(sample_repo)


class TestImpact:
    def test_only_the_edited_function_is_implicated(self, indexed_git_repo):
        repo, store = indexed_git_repo
        edit(repo / "app" / "db.py", "return [conn, sql]", "return [conn, sql, 1]")
        result = diff_impact(store, repo)
        assert [c["fqn"] for c in result["changed"]] == ["app.db.query"]

    def test_downstream_callers_are_ranked_by_distance(self, indexed_git_repo):
        repo, store = indexed_git_repo
        edit(repo / "app" / "db.py", "return [conn, sql]", "return [conn, sql, 1]")
        result = diff_impact(store, repo)
        at_risk = [(item["fqn"], item["distance"]) for item in result["at_risk"]]
        assert ("app.auth.login", 1) in at_risk
        assert ("app.api.handler", 2) in at_risk

    def test_affected_tests_are_called_out(self, indexed_git_repo):
        repo, store = indexed_git_repo
        edit(repo / "app" / "db.py", "return [conn, sql]", "return [conn, sql, 1]")
        result = diff_impact(store, repo)
        assert "tests.test_login.test_login_returns_user" in result["tests_affected"]

    def test_an_unrelated_edit_implicates_nothing_downstream(self, indexed_git_repo):
        repo, store = indexed_git_repo
        edit(repo / "app" / "api.py", '"""HTTP entry point for sign-in."""',
             '"""HTTP entry point for signing in."""')
        result = diff_impact(store, repo)
        assert [c["fqn"] for c in result["changed"]] == ["app.api.handler"]
        assert result["at_risk"] == []

    def test_a_clean_tree_reports_nothing_changed(self, indexed_git_repo):
        repo, store = indexed_git_repo
        assert diff_impact(store, repo)["changed"] == []

    def test_a_commit_range_can_be_reviewed(self, indexed_git_repo):
        repo, store = indexed_git_repo
        edit(repo / "app" / "db.py", "return [conn, sql]", "return [conn, sql, 1]")
        subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(repo), "-c", "user.email=t@e", "-c", "user.name=T",
                        "commit", "-qm", "tweak"], check=True, capture_output=True)
        result = diff_impact(store, repo, "HEAD")
        assert [c["fqn"] for c in result["changed"]] == ["app.db.query"]
