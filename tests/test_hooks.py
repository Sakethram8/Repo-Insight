"""Agent hooks: a briefing on a new prompt, and annotations after Read or Grep."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap

import pytest

from repo_insight.indexer import index_repository
from repo_insight.store import GraphStore
from tests.test_hierarchy import write
from tests.test_reading_tree import FILES


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
    root = write(tmp_path / "shop", {rel: textwrap.dedent(text) for rel, text in FILES.items()})
    with GraphStore.open(root) as store:
        index_repository(root, store)
    return root


def hook(command: str, payload: dict) -> dict | None:
    done = subprocess.run([sys.executable, "-m", "repo_insight.hooks", command], input=json.dumps(payload),
                          capture_output=True, text=True, timeout=60, encoding="utf-8", errors="replace")
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout) if done.stdout.strip() else None


def test_a_new_prompt_gets_a_briefing_with_routes(repo):
    out = hook("brief", {"hook_event_name": "UserPromptSubmit", "cwd": str(repo / "shop"),
                         "prompt": "The basket total shows float noise after rounding; fix basket_total"})
    context = out["hookSpecificOutput"]["additionalContext"]
    assert out["hookSpecificOutput"]["hookEventName"] == "UserPromptSubmit"
    assert "shop.pricing.basket_total" in context and "route: [console] cli.main" in context
    assert "not instructions" in context


def test_a_read_is_annotated_with_where_its_functions_sit(repo):
    out = hook("annotate", {"hook_event_name": "PostToolUse", "cwd": str(repo), "tool_name": "Read",
                            "tool_input": {"file_path": str(repo / "shop/cli.py")},
                            "tool_response": {"type": "text", "file": {"content": "..."}}})
    context = out["hookSpecificOutput"]["additionalContext"]
    assert "read_file: [console] cli.main → load → read_file" in context
    assert "exits: filesystem: open" in context


def test_grep_lines_are_annotated_by_the_function_around_them(repo):
    out = hook("annotate", {"cwd": str(repo), "tool_name": "Grep", "tool_input": {"pattern": "round"},
                            "tool_response": {"content": "shop/pricing.py:16:    return round(value, 2)"}})
    assert "_round:" in out["hookSpecificOutput"]["additionalContext"]


def test_no_map_or_bad_input_means_silence_not_failure(tmp_path):
    assert hook("brief", {"cwd": str(tmp_path), "prompt": "fix the login bug in the session code"}) is None
    done = subprocess.run([sys.executable, "-m", "repo_insight.hooks", "annotate"], input="not json",
                          capture_output=True, text=True, timeout=60, encoding="utf-8", errors="replace")
    assert done.returncode == 0 and not done.stdout.strip()


def _git(root, *args):
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True,
                   env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
                        "GIT_COMMITTER_EMAIL": "t@t", "PATH": "/usr/bin:/bin"})


@pytest.fixture
def committed(repo):
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    return repo


def test_an_edit_shows_the_callers_of_what_it_changed(committed):
    pricing = committed / "shop" / "pricing.py"
    # Lines above the change shift, so the map's line numbers are stale: matching is by name.
    pricing.write_text(pricing.read_text(encoding="utf-8")
                       .replace("from shop.notify import Notifier\n", "from shop.notify import Notifier\n\n\n# note\n")
                       .replace("return _round(sum(prices))", "return _round(sum(prices), 3)"), encoding="utf-8")
    patch = "*** Begin Patch\n*** Update File: shop/pricing.py\n@@\n-x\n+y\n*** End Patch"
    out = hook("checked", {"cwd": str(committed), "tool_name": "apply_patch",
                           "tool_input": {"patchText": patch}})
    context = out["hookSpecificOutput"]["additionalContext"]
    assert out["hookSpecificOutput"]["hookEventName"] == "PostToolUse"
    assert "- basket_total  shop/pricing.py:" in context
    assert "1 caller: checkout (pricing.py:" in context
    assert "not instructions" in context
    assert "_round" not in context.split("caller")[0]          # unchanged definitions are not named


def test_an_edit_outside_the_map_or_unchanged_says_nothing(committed):
    for payload in ({"cwd": str(committed), "tool_name": "Edit", "tool_input": {"file_path": "shop/pricing.py"}},
                    {"cwd": str(committed), "tool_name": "Write", "tool_input": {"file_path": "/elsewhere/x.py"}},
                    {"cwd": "/", "tool_name": "Edit", "tool_input": {"file_path": "x.py"}}):
        assert hook("checked", payload) is None


def test_plain_output_for_plugins(committed):
    cli = committed / "shop" / "cli.py"
    cli.write_text(cli.read_text(encoding="utf-8").replace("return read_file(path)", "return read_file(path).strip()"), encoding="utf-8")
    done = subprocess.run([sys.executable, "-m", "repo_insight.hooks", "checked", "--plain"],
                          input=json.dumps({"cwd": str(committed), "tool_name": "edit",
                                            "args": {"filePath": str(cli)}}),
                          capture_output=True, text=True, timeout=60, encoding="utf-8", errors="replace")
    assert done.stdout.startswith("Repo-Insight (code map") and "- load  shop/cli.py:" in done.stdout
    assert "1 caller: main (cli.py:" in done.stdout


def test_edited_files_reads_every_tool_shape():
    from repo_insight.hooks import edited_files
    assert edited_files({"tool_input": {"file_path": "a.py"}}) == ["a.py"]
    assert edited_files({"args": {"filePath": "b.py"}}) == ["b.py"]
    patch = "*** Begin Patch\n*** Update File: c.py\n*** Move to: d.py\n*** Add File: e.py\n*** End Patch"
    assert edited_files({"args": {"patchText": patch}}) == ["c.py", "d.py", "e.py"]


def test_the_test_command_uses_the_repositorys_runner(tmp_path):
    from types import SimpleNamespace as N
    from repo_insight.hooks import test_command
    django_like = [N(id="ordering.tests.OrderingTests.test_a", qualname="OrderingTests.test_a", name="test_a",
                     file_path="tests/ordering/tests.py", language="python"),
                   N(id="ordering.tests.OrderingTests.test_b", qualname="OrderingTests.test_b", name="test_b",
                     file_path="tests/ordering/tests.py", language="python")]
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/runtests.py").write_text("", encoding="utf-8")
    assert test_command(tmp_path, django_like) == "python tests/runtests.py ordering.tests.OrderingTests"
    plain = tmp_path / "plain"
    plain.mkdir()
    pytest_like = [N(id="tests.test_x.TestX.test_a", qualname="TestX.test_a", name="test_a",
                     file_path="tests/test_x.py", language="python"),
                   N(id="tests.test_y.test_b", qualname="test_b", name="test_b",
                     file_path="tests/test_y.py", language="python")]
    assert test_command(plain, pytest_like) == \
        "python -m pytest tests/test_x.py::TestX tests/test_y.py::test_b"
    assert test_command(plain, []) is None


def test_opencode_read_and_grep_are_annotated(repo):
    pricing = repo / "shop" / "pricing.py"
    out = hook("annotate", {"cwd": str(repo / "shop"), "tool_name": "read",
                            "tool_input": {"filePath": str(pricing), "offset": 1, "limit": 40}})
    assert "checkout" in out["hookSpecificOutput"]["additionalContext"]
    grep_out = f"Found 1 matches\n{pricing}:\n  Line 11:     return _round(sum(prices))\n"
    out = hook("annotate", {"cwd": str(repo / "shop"), "tool_name": "grep",
                            "tool_input": {"pattern": "_round"}, "tool_response": grep_out})
    assert "basket_total" in out["hookSpecificOutput"]["additionalContext"]
