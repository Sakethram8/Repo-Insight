"""`repo-insight trace`: per-test spectra fused with the issue text."""
from __future__ import annotations

import json
import sys
import textwrap

import pytest

from repo_insight.indexer import index_repository
from repo_insight.store import GraphStore
from repo_insight.trace import trace
from tests.test_hierarchy import write

APP = {
    "shop/__init__.py": "",
    "shop/pricing.py": """
        def _clean(prices):
            return [p for p in prices if p is not None]

        def total(prices):
            return sum(_clean(prices))

        def discount(prices, rate):
            # The bug: the rate is applied twice.
            return round(total(prices) * (1 - rate) * (1 - rate), 2)

        def tax(prices):
            return round(total(prices) * 1.2, 2)
    """,
}

UNITTEST = {
    "tests/__init__.py": "",
    "tests/test_pricing.py": """
        import unittest
        from shop.pricing import discount, tax, total

        class PricingTests(unittest.TestCase):
            def test_total(self):
                self.assertEqual(total([1, 2, None]), 3)

            def test_tax(self):
                self.assertEqual(tax([10]), 12.0)

            def test_discount(self):
                self.assertEqual(discount([100], 0.1), 90.0)
    """,
}

PYTEST = {
    "tests/__init__.py": "",
    "tests/test_pricing.py": """
        from shop.pricing import discount, tax, total

        def test_total():
            assert total([1, 2, None]) == 3

        def test_tax():
            assert tax([10]) == 12.0

        def test_discount():
            assert discount([100], 0.1) == 90.0
    """,
}

ISSUE = "A 10% discount on a basket of 100 gives 81 instead of 90: the discount looks applied twice."


def _repo(tmp_path, monkeypatch, tests):
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
    monkeypatch.setenv("REPO_INSIGHT_DATA_DIR", str(tmp_path / "maps"))
    root = write(tmp_path / "proj", {k: textwrap.dedent(v) for k, v in {**APP, **tests}.items()})
    store = GraphStore.open(root)
    index_repository(root, store)
    return root, store


def _check(report, store):
    assert report.tests == 3 and len(report.failing) == 1
    top = report.suspects[0]
    assert top.id == "shop.pricing.discount", [s.id for s in report.suspects]
    assert top.failing_ran == 1 and top.passing_ran == 0
    shared = next(s for s in report.suspects if s.id == "shop.pricing.total")
    assert shared.passing_ran == 2 and shared.ochiai < top.ochiai
    assert json.loads(store.get_meta("trace_failing")) == report.failing


def test_unittest_tests_are_profiled_one_by_one(tmp_path, monkeypatch):
    root, store = _repo(tmp_path, monkeypatch, UNITTEST)
    with store:
        report = trace(store, [sys.executable, "-m", "unittest", "tests.test_pricing"], issue=ISSUE, cwd=root)
        _check(report, store)
        assert report.failing == ["tests.test_pricing.PricingTests.test_discount"]


def test_pytest_tests_are_profiled_one_by_one(tmp_path, monkeypatch):
    pytest.importorskip("pytest")
    root, store = _repo(tmp_path, monkeypatch, PYTEST)
    with store:
        report = trace(store, [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
                       issue=ISSUE, cwd=root)
        _check(report, store)
        assert report.failing == ["tests/test_pricing.py::test_discount"]


def test_without_tests_it_says_so(tmp_path, monkeypatch):
    root, store = _repo(tmp_path, monkeypatch, UNITTEST)
    with store:
        report = trace(store, [sys.executable, "-c", "print('hi')"], cwd=root)
        assert report.tests == 0 and not report.suspects and report.notes


def test_without_tests_the_issue_still_ranks(tmp_path, monkeypatch):
    # A reproduction that imports what the fix adds fails before any test runs: the
    # issue text alone still says where to look.
    root, store = _repo(tmp_path, monkeypatch, UNITTEST)
    with store:
        report = trace(store, [sys.executable, "-c", "raise ImportError('not yet')"], issue=ISSUE, cwd=root)
        assert report.tests == 0 and report.notes
        assert report.suspects and all(s.text_rank for s in report.suspects)


def test_the_after_edit_report_names_the_traced_reproduction(tmp_path, monkeypatch):
    import subprocess
    from repo_insight.hooks import checked
    root, store = _repo(tmp_path, monkeypatch, UNITTEST)
    with store:
        trace(store, [sys.executable, "-m", "unittest", "tests.test_pricing"], issue=ISSUE, cwd=root)
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t", "PATH": "/usr/bin:/bin"}
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "base"]):
        subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, env=env)
    pricing = root / "shop" / "pricing.py"
    pricing.write_text(pricing.read_text(encoding="utf-8").replace("* (1 - rate) * (1 - rate)", "* (1 - rate)"), encoding="utf-8")
    text = checked({"cwd": str(root), "tool_name": "Edit", "tool_input": {"file_path": str(pricing)}})
    assert "the reproduction traced earlier (1 failing):" in text and "unittest tests.test_pricing" in text
