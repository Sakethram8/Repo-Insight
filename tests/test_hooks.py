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
                          capture_output=True, text=True, timeout=60)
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
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0 and not done.stdout.strip()
