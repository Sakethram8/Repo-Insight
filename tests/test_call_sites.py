"""The calls to a function, listed for a task that changes them, and the ones left after an edit."""
import json
import subprocess
import sys
import textwrap

import pytest

from tests.test_hierarchy import write
from repo_insight.hooks import brief, left
from repo_insight.indexer import index_repository
from repo_insight.mcp.service import RepoInsightService
from repo_insight.mcp.workflow import check_changes
from repo_insight.store import GraphStore

FILES = {
    "shop/__init__.py": "",
    "shop/basket.py": '''
        class Basket:
            def add(self, item, count=1):
                if count > 1:
                    self.add(item, count - 1)
                return item

        class Log:
            def add(self, line):
                return line
        ''',
    "shop/main.py": '''
        from shop.basket import Basket, Log

        def buy():
            basket = Basket()
            basket.add(
                "tea",
                count=2,
            )
            log = Log()
            log.add("bought")

        def refill():
            basket = Basket()
            basket.add("milk")
        ''',
}
TASK = "Give Basket.add in shop/basket.py a new required parameter named tag and update every call to it"


def git(root, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=root, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
    root = write(tmp_path / "r", {rel: textwrap.dedent(text).lstrip("\n") for rel, text in FILES.items()})
    git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "one")
    with GraphStore.open(root) as store:
        index_repository(root, store)
    return root


def edit(root, rel, old, new):
    path = root / rel
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    return {"cwd": str(root), "tool_input": {"filePath": str(path)}}


def test_a_task_about_calls_gets_each_call_with_its_source(repo):
    text = brief({"cwd": str(repo), "prompt": TASK})
    assert "Every call to Basket.add the map knows (3 in 2 file(s)" in text
    assert '  5:     basket.add(\n  6:         "tea",\n  7:         count=2,\n  8:     )\n' in text       # whole, as indented
    assert '  14:     basket.add("milk")' in text
    assert "  4:             self.add(item, count - 1)" in text                 # its call to itself
    assert "log.add" not in text and "1 other function(s) are named add too" in text


def test_a_file_changed_since_it_was_mapped_is_marked(repo):
    edit(repo, "shop/main.py", "def buy():", "# new line\ndef buy():")
    text = brief({"cwd": str(repo), "prompt": TASK})
    assert "shop/main.py (changed since it was mapped" in text and "shop/basket.py (changed" not in text


def test_a_task_about_something_else_gets_no_list(repo):
    text = brief({"cwd": str(repo), "prompt": "Basket.add in shop/basket.py returns the wrong item for tea"})
    assert text and "Every call" not in text


def test_after_the_signature_changes_the_calls_left_are_named(repo):
    done = edit(repo, "shop/basket.py", "def add(self, item, count=1):", "def add(self, tag, item, count=1):")
    text = left(done)
    assert "The parameters of Basket.add changed: 3 of its 3 calls have not been edited" in text
    # An edit inside a call that runs over several lines reaches it; lines above move the rest.
    done = edit(repo, "shop/main.py", '        "tea",\n', '        "x",\n        "tea",\n')
    text = left(done)
    assert "2 of its 3 calls" in text and '  15:     basket.add("milk")' in text
    edit(repo, "shop/main.py", 'basket.add("milk")', 'basket.add("x", "milk")')
    done = edit(repo, "shop/basket.py", "self.add(item,", "self.add(tag, item,")
    assert "Every call the map knows (3) has been edited" in left(done)


def test_the_map_may_have_read_the_files_after_the_edit(repo):
    edit(repo, "shop/basket.py", "def add(self, item, count=1):", "def add(self, tag, item, count=1):")
    done = edit(repo, "shop/main.py", '        "tea",\n', '        "x",\n        "tea",\n')
    with GraphStore.open(repo) as store:
        index_repository(repo, store)
    text = left(done)
    assert "2 of its 3 calls" in text and '  15:     basket.add("milk")' in text


def test_nothing_is_said_when_no_parameters_changed(repo):
    assert left(edit(repo, "shop/basket.py", "return item", "return item or None")) is None


def test_check_changes_names_the_calls_left(repo):
    edit(repo, "shop/basket.py", "def add(self, item, count=1):", "def add(self, tag, item, count=1):")
    with GraphStore.open(repo) as store:
        index_repository(repo, store)
    text = check_changes(RepoInsightService(repo))
    assert "# The parameters of Basket.add changed: 3 of its 3 calls" in text


def test_a_constructor_is_called_where_its_class_is_created(tmp_path, monkeypatch):
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
    root = write(tmp_path / "c", {"a.py": "class Box:\n    def __init__(self, size):\n        self.size = size\n",
                                  "b.py": "from a import Box\n\n\ndef make():\n    return Box(3)\n"})
    git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "one")
    with GraphStore.open(root) as store:
        index_repository(root, store)
    text = left(edit(root, "a.py", "(self, size)", "(self, tag, size)"))
    assert "1 of its 1 calls" in text and "  5:     return Box(3)" in text


def test_the_command_line_form_never_fails(repo):
    done = subprocess.run([sys.executable, "-m", "repo_insight.hooks", "left", "--plain"], text=True, capture_output=True,
                          input=json.dumps({"cwd": str(repo), "tool_input": {}}), timeout=60)
    assert done.returncode == 0 and done.stdout == ""


def test_an_edit_that_breaks_the_file_is_reported(repo):
    done = edit(repo, "shop/main.py", "        count=2,\n    )\n", "        count=2,\n")
    assert "shop/main.py has a syntax error since your edits" in left(done)
    with GraphStore.open(repo) as store:
        index_repository(repo, store)
    assert "# shop/main.py has a syntax error" in check_changes(RepoInsightService(repo))


def test_a_file_that_was_already_unreadable_is_not_blamed_on_the_edit(repo):
    edit(repo, "shop/main.py", "def refill():", "def refill(:")
    git(repo, "commit", "-qam", "broken before")
    assert left(edit(repo, "shop/main.py", '"milk"', '"oat"')) is None


def test_the_call_ends_at_its_own_bracket():
    from repo_insight.call_sites import _call_end
    go = ["if err := m.setAlive(); err != nil {", "\tpanic(err)", "}"]
    assert _call_end(go, 1, ("setAlive",)) == 1
    ts = ["expect(make<Kind>(", "  ')',", "  { a: 1 }", ").b).toBe(", "  2)"]
    assert _call_end(ts, 1, ("make",)) == 4


def test_lines_that_read_the_same_are_pointed_out(repo):
    from repo_insight.call_sites import listed
    (repo / "shop/twice.py").write_text("a.add(1)\nb = 2\na.add(1)\n")
    service = RepoInsightService(repo)
    assert "lines 1, 3 read the same, and nothing else" in "\n".join(listed(service, {"shop/twice.py": [1, 3]}, names=("add",)))
    assert "line 1: the same text is at 3 too" in "\n".join(listed(service, {"shop/twice.py": [1]}, names=("add",)))


def test_an_edited_call_of_another_function_is_pointed_out(repo):
    edit(repo, "shop/basket.py", "def add(self, item, count=1):", "def add(self, tag, item, count=1):")
    done = edit(repo, "shop/main.py", 'log.add("bought")', 'log.add("x", "bought")')
    text = left(done)
    assert "also changed 1 call(s) that the map does not link to Basket.add: shop/main.py:10" in text
    done = edit(repo, "shop/main.py", 'log.add("x", "bought")', 'log.add("bought")')
    done = edit(repo, "shop/main.py", 'basket.add("milk")', 'basket.add("x", "milk")')
    assert "also changed" not in left(done)


def test_a_call_through_its_module_is_said_to_be_the_same_function(tmp_path, monkeypatch):
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
    root = write(tmp_path / "m", {"agent.py": "def create(size):\n    return size\n",
                                  "run.py": "import agent\n\n\ndef go():\n    agent = agent_of()\n    return agent\n\n\ndef make():\n    return agent.create(3)\n"})
    with GraphStore.open(root) as store:
        index_repository(root, store)
    text = brief({"cwd": str(root), "prompt": "Give create in agent.py a new parameter and update every call to it"})
    assert "`agent.create` (run.py:10) is this same function" in text


def test_what_the_calls_are_made_on_is_said(repo):
    text = brief({"cwd": str(repo), "prompt": TASK})
    assert "In these calls `basket` is a Basket (or a subclass)" in text
    assert "In these calls `basket` is a Basket" in left(edit(repo, "shop/basket.py", "def add(self, item, count=1):", "def add(self, tag, item, count=1):"))


def test_files_with_windows_line_ends_are_checked_too(repo):
    """git keeps LF and checks out CRLF there: the file the map read is not the bytes git shows."""
    git(repo, "config", "core.autocrlf", "true")
    for rel in ("shop/basket.py", "shop/main.py"):
        (repo / rel).write_bytes((repo / rel).read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    with GraphStore.open(repo) as store:
        index_repository(repo, store)

    def change(rel, old, new):
        raw = (repo / rel).read_bytes()
        assert old in raw
        (repo / rel).write_bytes(raw.replace(old, new, 1))
        return left({"cwd": str(repo), "tool_input": {"filePath": str(repo / rel)}})

    text = change("shop/basket.py", b"def add(self, item, count=1):", b"def add(self, tag, item, count=1):")
    assert "3 of its 3 calls have not been edited" in text
    text = change("shop/main.py", b'log.add("bought")', b'log.add("x", "bought")')
    assert "also changed 1 call(s) that the map does not link to Basket.add: shop/main.py:10" in text
