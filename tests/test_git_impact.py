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


class TestDeletions:
    """What the diff removed has no node in a refreshed map; whoever still uses it does."""

    @staticmethod
    def _deleted(repo, store, refresh=True, ref=None):
        if refresh:
            index_repository(repo, store)
        return {d["fqn"]: d["still_used_by"] for d in diff_impact(store, repo, ref)["deleted"]}

    @pytest.fixture
    def shop(self, tmp_path):
        repo = tmp_path / "shop"
        for rel, text in {
            "shop/__init__.py": "from shop.pricing import clean\n",
            "shop/pricing.py": "class Base:\n    def go(self):\n        return 1\n\n\n"
                               "class Kid(Base):\n    def go(self):\n        return 2\n\n\n"
                               "def clean(x):\n    return x\n\n\ndef total(xs):\n    return sum(xs)\n",
            "shop/api.py": "from shop.pricing import Kid, clean, total\n\n\n"
                           "def handler(xs):\n    return total(xs) + clean(1) + Kid().go()\n",
        }.items():
            (repo / rel).parent.mkdir(parents=True, exist_ok=True)
            (repo / rel).write_text(text, encoding="utf-8")
        for args in (["init", "-q"], ["add", "-A"], ["-c", "user.email=t@e", "-c", "user.name=T", "commit", "-qm", "a"]):
            subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)
        with GraphStore.open(repo) as store:
            index_repository(repo, store)
            yield repo, store

    @pytest.mark.parametrize("refresh", [True, False])
    def test_a_deleted_function_names_its_callers_and_importers(self, shop, refresh):
        repo, store = shop
        edit(repo / "shop/pricing.py", "def clean(x):\n    return x\n\n\n", "")
        assert self._deleted(repo, store, refresh) == {"shop.pricing.clean": ["shop.api.handler", "shop"]}
        result = diff_impact(store, repo)
        assert result["changed"] == []                 # its neighbours did not change
        assert {r["fqn"] for r in result["at_risk"]} >= {"shop.api.handler"}

    @pytest.mark.parametrize("refresh", [True, False])
    def test_a_deleted_file(self, shop, refresh):
        repo, store = shop
        (repo / "shop/pricing.py").unlink()
        found = self._deleted(repo, store, refresh)
        assert found["shop.pricing.clean"] == ["shop.api.handler", "shop"]
        assert found["shop.pricing.total"] == ["shop.api.handler"]

    def test_a_commit_range(self, shop):
        repo, store = shop
        edit(repo / "shop/pricing.py", "def clean(x):\n    return x\n\n\n", "")
        subprocess.run(["git", "-C", str(repo), "-c", "user.email=t@e", "-c", "user.name=T", "commit", "-qam", "b"],
                       check=True, capture_output=True)
        assert self._deleted(repo, store, ref="HEAD~1..HEAD") == {"shop.pricing.clean": ["shop.api.handler", "shop"]}

    def test_a_name_that_is_still_there_is_not_deleted(self, shop):
        repo, store = shop
        edit(repo / "shop/pricing.py", "def clean(x):\n    return x\n", "from shop.util import clean\n")
        (repo / "shop/util.py").write_text("def clean(x):\n    return x\n", encoding="utf-8")
        assert self._deleted(repo, store) == {}        # moved, and still importable from here
        edit(repo / "shop/pricing.py", "from shop.util import clean\n", "clean = str\n")
        assert self._deleted(repo, store) == {}
        text = (repo / "shop/pricing.py").read_text(encoding="utf-8")
        (repo / "shop/pricing.py").unlink()
        (repo / "shop/pricing").mkdir()
        (repo / "shop/pricing/__init__.py").write_text(text, encoding="utf-8")
        assert self._deleted(repo, store) == {}        # the module became a package

    def test_an_override_the_base_still_has_leaves_no_users(self, shop):
        repo, store = shop
        edit(repo / "shop/pricing.py", "class Kid(Base):\n    def go(self):\n        return 2\n",
             "class Kid(Base):\n    pass\n")
        assert self._deleted(repo, store) == {"shop.pricing.Kid.go": []}
