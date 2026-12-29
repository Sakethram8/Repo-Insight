"""`repo-insight test --diff`: the tests a change can affect."""
from __future__ import annotations

import json
import subprocess
import sys
import textwrap

import pytest

from repo_insight.cli import main
from repo_insight.indexer import index_repository
from repo_insight.store import GraphStore
from tests.test_hierarchy import write

FILES = {
    "README.md": "# shop\n",
    "shop/__init__.py": "",
    "shop/pricing.py": """
        RATE = 0.2

        def _clean(prices):
            return [p for p in prices if p is not None]

        def total(prices):
            return sum(_clean(prices))

        def discount(prices, rate):
            return round(total(prices) * (1 - rate), 2)
    """,
    "shop/shipping.py": """
        def fee(weight):
            return 5 if weight < 10 else 9
    """,
    "tests/__init__.py": "",
    "tests/test_pricing.py": """
        from shop.pricing import discount, total

        def basket():
            return [1, 2, None]

        def test_total():
            assert total(basket()) == 3

        def test_discount():
            assert discount([100], 0.1) == 90.0
    """,
    "tests/test_shipping.py": """
        from shop.shipping import fee

        class TestFee:
            def test_light(self):
                assert fee(1) == 5

            def test_heavy(self):
                assert fee(20) == 9
    """,
}


def git(root, *args):
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


@pytest.fixture
def shop(tmp_path, monkeypatch):
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
    monkeypatch.setenv("REPO_INSIGHT_DATA_DIR", str(tmp_path / "maps"))
    root = write(tmp_path / "shop", {k: textwrap.dedent(v) for k, v in FILES.items()})
    git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "-c", "user.email=t@example.com", "-c", "user.name=T", "commit", "-qm", "base")
    with GraphStore.open(root) as store:
        index_repository(root, store)
    return root


def edit(root, rel, old, new):
    path = root / rel
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new), encoding="utf-8")


def selected(root, capsys, *extra) -> list[str]:
    capsys.readouterr()
    assert main(["-C", str(root), "test", "--diff", *extra]) == 0
    return capsys.readouterr().out.split()


def test_a_function_edit_selects_its_own_test(shop, capsys):
    edit(shop, "shop/shipping.py", "return 5 if", "return 6 if")
    assert selected(shop, capsys) == ["tests/test_shipping.py::TestFee::test_light",
                                      "tests/test_shipping.py::TestFee::test_heavy"]


def test_a_helper_edit_selects_its_callers_tests_through_the_graph(shop, capsys):
    edit(shop, "shop/pricing.py", "if p is not None]", "if p]")
    tests = selected(shop, capsys)
    assert tests == ["tests/test_pricing.py::test_total"]            # _clean ← total ← test_total
    deeper = selected(shop, capsys, "--depth", "3")                  # ← discount ← test_discount
    assert deeper[0] == "tests/test_pricing.py::test_total" and "tests/test_pricing.py::test_discount" in deeper


def test_a_file_that_is_not_code_selects_nothing(shop, capsys):
    (shop / "README.md").write_text("# shop\n\nNow with docs.\n", encoding="utf-8")
    assert selected(shop, capsys) == []


def test_no_code_changed_says_so(shop, capsys):
    (shop / "README.md").write_text("# shop, again\n", encoding="utf-8")
    capsys.readouterr()
    assert main(["-C", str(shop), "test", "--diff"]) == 0
    captured = capsys.readouterr()
    assert captured.out == "" and "no code changed" in captured.err


def test_a_change_outside_functions_selects_the_tests_importing_the_module(shop, capsys):
    edit(shop, "shop/pricing.py", "RATE = 0.2", "RATE = 0.25")
    assert set(selected(shop, capsys)) == {"tests/test_pricing.py::test_total",
                                           "tests/test_pricing.py::test_discount"}


def test_an_edited_or_new_test_is_selected_itself(shop, capsys):
    edit(shop, "tests/test_pricing.py", "== 90.0", "== 90")
    write(shop, {"tests/test_new.py": "def test_new():\n    assert True\n"})
    tests = selected(shop, capsys)
    assert "tests/test_pricing.py::test_discount" in tests and "tests/test_new.py::test_new" in tests


def test_helpers_in_test_files_are_not_tests(shop, capsys):
    edit(shop, "tests/test_pricing.py", "return [1, 2, None]", "return [1, None, 2]")
    assert selected(shop, capsys) == ["tests/test_pricing.py::test_total"]   # basket() is a helper


def test_a_base_revision_and_json(shop, capsys):
    edit(shop, "shop/shipping.py", "return 5 if", "return 6 if")
    git(shop, "-c", "user.email=t@example.com", "-c", "user.name=T", "commit", "-qam", "fee")
    assert selected(shop, capsys) == []                              # nothing since HEAD
    capsys.readouterr()
    assert main(["-C", str(shop), "test", "--diff", "--base", "HEAD~1", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["changed"] == ["shop.shipping.fee"]
    assert data["command"][1:3] == ["-m", "pytest"] and len(data["tests"]) == 2


def test_deleting_a_function_selects_the_tests_of_what_still_uses_it(shop, capsys):
    edit(shop, "shop/pricing.py", "def _clean(prices):\n    return [p for p in prices if p is not None]\n\n", "")
    capsys.readouterr()
    assert main(["-C", str(shop), "test", "--diff", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["deleted"] == [{"fqn": "shop.pricing._clean", "kind": "function", "file": "shop/pricing.py",
                                "still_used_by": ["shop.pricing.total"]}]
    assert data["changed"] == []                       # not the function next to the deletion
    assert {t["run"] for t in data["tests"]} == {"tests/test_pricing.py::test_total",
                                                 "tests/test_pricing.py::test_discount"}


def test_deleting_a_file_selects_the_tests_that_used_it(shop, capsys):
    (shop / "shop/shipping.py").unlink()
    assert selected(shop, capsys) == ["tests/test_shipping.py::TestFee::test_heavy",
                                      "tests/test_shipping.py::TestFee::test_light"]


def test_run_executes_only_the_selected_tests(shop, capsys, monkeypatch):
    edit(shop, "shop/shipping.py", "return 5 if", "return 6 if")       # breaks test_light only
    import repo_insight.affected as module
    ran = []
    monkeypatch.setattr(module, "run_command", lambda root, tests: (
        ran.append([t.runnable for t in tests]) or
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *[t.runnable for t in tests]]))
    code = main(["-C", str(shop), "test", "--diff", "--run"])
    assert ran == [["tests/test_shipping.py::TestFee::test_light", "tests/test_shipping.py::TestFee::test_heavy"]]
    assert code == 1                                                 # pytest's own exit code


def test_without_a_map_it_says_what_to_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("REPO_INSIGHT_DATA_DIR", str(tmp_path / "maps"))
    root = write(tmp_path / "bare", {"a.py": "x = 1\n"})
    git(root, "init", "-q")
    assert main(["-C", str(root), "test", "--diff"]) == 2
    assert "repo-insight init" in capsys.readouterr().err
