"""Summaries: the free docstring tier, the LLM tier, caching, and write-back."""

from __future__ import annotations

import json

import pytest

from repo_insight.store import GraphStore
from repo_insight.summarize import (
    apply_docstring_summaries,
    estimate_cost,
    store_agent_summary,
    summarize_repository,
)
from repo_insight.summarize.skeleton import build_code_skeleton, build_fingerprint
from repo_insight.summarize.llm import _loads


class RecordingBackend:
    """Returns a summary per requested id and records what it was asked."""

    name, model = "test:recording", "claude-opus-5"

    def __init__(self):
        self.batches = []

    def complete_json(self, system, user, schema, max_tokens=4000):
        items = json.loads(user.split("\n\n", 1)[1])
        self.batches.append(items)
        return {"summaries": [{"id": item["id"], "summary": f"does {item['id']}"}
                              for item in items]}


class TestDocstringTier:
    def test_first_sentence_becomes_the_summary(self, indexed):
        node = indexed.get_node("app.models.User.display")
        assert node.summary == "Return the name shown in the UI"
        assert node.summary_source == "docstring"

    def test_undocumented_nodes_stay_empty(self, indexed):
        assert indexed.get_node("app.models.AdminUser.display").summary is None

    def test_rerunning_changes_nothing(self, indexed):
        assert apply_docstring_summaries(indexed) == 0

    @pytest.mark.parametrize("docstring, expected", [
        # Found on requests: every module docstring opens with an RST title and its underline.
        ("requests.sessions\n~~~~~~~~~~~~~~~~~\n\nThis module provides a Session object. More.",
         "This module provides a Session object"),
        ("Title\n=====\n\nSubtitle\n--------\n\nThe first real sentence. Then more.", "The first real sentence"),
        ("Just a title\n------------", "Just a title"),
        ("Plain first line.\nSecond line.", "Plain first line"),
    ])
    def test_rst_titles_are_not_the_summary(self, docstring, expected):
        from repo_insight.summarize import _first_sentence

        assert _first_sentence(docstring) == expected


class TestAnInterruptedRunKeepsWhatWasWritten:
    """A local run takes up to an hour. Before this, nothing was committed until a
    whole level finished, so Ctrl-C at minute 45 threw away every summary."""

    def test_summaries_from_earlier_batches_survive_a_kill(self, indexed, sample_repo):
        from repo_insight.store import GraphStore
        from repo_insight.summarize import summarize_repository

        class DiesOnTheSecondBatch(RecordingBackend):
            def complete_json(self, system, user, schema, max_tokens=4000):
                if self.batches:
                    raise KeyboardInterrupt
                return super().complete_json(system, user, schema, max_tokens)

        backend = DiesOnTheSecondBatch()
        with pytest.raises(KeyboardInterrupt):
            summarize_repository(indexed, sample_repo, backend, batch_size=2, include_edges=False,
                                 levels=("symbols",))
        first = {item["id"] for item in backend.batches[0]}
        with GraphStore.open_existing(sample_repo) as fresh:          # another connection
            written = {row[0] for row in fresh.conn.execute(
                "SELECT id FROM nodes WHERE summary_source LIKE 'llm%'")}
        assert first <= written


class TestLLMTier:
    def test_summarizes_only_what_lacks_a_summary(self, indexed, sample_repo):
        backend = RecordingBackend()
        report = summarize_repository(indexed, sample_repo, backend, include_edges=False,
                                      levels=("symbols",))
        summarized = {item["id"] for batch in backend.batches for item in batch
                      if "summary_note" not in item}
        assert "app.models.AdminUser.display" in summarized
        assert "app.db.query" not in summarized        # already has a docstring summary
        assert report.nodes_summarized == len(summarized)
        flow_only = {item["id"] for batch in backend.batches for item in batch
                     if "summary_note" in item}
        assert flow_only == {"app.auth.login"}          # documented, but has a step outline
        assert indexed.get_node("app.auth.login").summary_source == "docstring"

    def test_sends_a_skeleton_not_the_whole_file(self, indexed, sample_repo):
        backend = RecordingBackend()
        summarize_repository(indexed, sample_repo, backend, include_edges=False)
        code = backend.batches[0][0]["code"]
        assert len(code) < 600

    def test_a_second_run_costs_nothing(self, indexed, sample_repo):
        backend = RecordingBackend()
        summarize_repository(indexed, sample_repo, backend, include_edges=False)
        backend.batches.clear()
        summarize_repository(indexed, sample_repo, backend, include_edges=False)
        assert backend.batches == []

    def test_editing_a_body_requeues_just_that_node(self, indexed, sample_repo):
        from repo_insight.indexer import index_repository

        backend = RecordingBackend()
        summarize_repository(indexed, sample_repo, backend, include_edges=False)
        path = sample_repo / "app" / "models.py"
        path.write_text(path.read_text(encoding="utf-8").replace(
            'return f"admin:{self.name}"', 'return f"ADMIN:{self.name}"'), encoding="utf-8")
        index_repository(sample_repo, indexed)

        backend.batches.clear()
        summarize_repository(indexed, sample_repo, backend, include_edges=False)
        requeued = {item["id"] for batch in backend.batches for item in batch}
        assert requeued == {"app.models.AdminUser.display"}

    def test_edge_summaries_describe_relationships(self, indexed, sample_repo):
        backend = RecordingBackend()
        summarize_repository(indexed, sample_repo, backend, include_edges=True)
        summarized = [e for e in indexed.all_edges() if e.summary]
        assert summarized and all(e.summary_source == "llm" for e in summarized)

    def test_a_failing_batch_is_reported_not_raised(self, indexed, sample_repo):
        class Broken:
            name, model = "broken", "m"
            def complete_json(self, *args, **kwargs):
                raise RuntimeError("upstream is down")

        report = summarize_repository(indexed, sample_repo, Broken(), include_edges=False)
        assert report.errors and report.nodes_summarized == 0

    def test_documented_nodes_can_be_rewritten_on_request(self, indexed, sample_repo):
        backend = RecordingBackend()
        summarize_repository(indexed, sample_repo, backend, include_edges=False,
                             include_documented=True)
        rewritten = {item["id"] for batch in backend.batches for item in batch}
        assert "app.db.query" in rewritten          # had only a docstring summary

    def test_no_backend_means_docstrings_only(self, indexed, sample_repo):
        report = summarize_repository(indexed, sample_repo, backend=None, include_edges=False)
        assert report.nodes_summarized == 0


class TestCostEstimate:
    def test_estimates_before_spending(self, indexed, sample_repo):
        estimate = estimate_cost(indexed, sample_repo, "claude-opus-5")
        assert estimate["pending_nodes"] > 0
        assert estimate["estimated_cost_usd"] > 0

    def test_unknown_model_reports_no_price(self, indexed, sample_repo):
        assert estimate_cost(indexed, sample_repo, "some-local-model")["estimated_cost_usd"] is None


class TestAgentWriteBack:
    def test_an_agent_can_record_what_it_learnt(self, indexed):
        assert store_agent_summary(indexed, "app.models.AdminUser.display", "Prefixes the name with admin:")
        node = indexed.get_node("app.models.AdminUser.display")
        assert node.summary == "Prefixes the name with admin:"
        assert node.summary_source == "agent"

    def test_unknown_nodes_are_rejected(self, indexed):
        assert store_agent_summary(indexed, "nope.nothing", "x") is False


class TestSkeletons:
    def test_strips_bodies_but_keeps_control_flow(self):
        skeleton = build_code_skeleton(
            'def f(x):\n    """Doc."""\n    log.info("a very long message" * 5)\n'
            "    if x > 3:\n        return compute(x, 2, 3)\n    raise ValueError('bad')\n")
        assert "if x > 3" in skeleton and "raise ValueError" in skeleton
        assert "a very long message" not in skeleton

    def test_unparseable_code_falls_back_to_the_original(self):
        broken = "def f(\n"
        assert build_code_skeleton(broken) == broken

    def test_javascript_skeletons_drop_comments(self):
        skeleton = build_code_skeleton("// note\nfunction f() { return 1; }", "javascript")
        assert "note" not in skeleton and "function f()" in skeleton


class TestJSONParsing:
    def test_reads_fenced_json(self):
        assert _loads('```json\n{"a": 1}\n```') == {"a": 1}

    def test_reads_json_with_surrounding_prose(self):
        assert _loads('Sure!\n{"a": 1}\nHope that helps') == {"a": 1}

    def test_unparseable_output_yields_an_empty_result(self):
        assert _loads("no json here") == {}


def test_a_js_skeleton_is_quick_on_minified_code():
    """One unclosed quote before a run of escapes kept `init` busy for minutes on a real
    repository with a bundled file: the string pattern could match a backslash two ways."""
    import time

    from repo_insight.summarize.skeleton import build_code_skeleton
    started = time.monotonic()
    build_code_skeleton("var a='" + "\\x" * 400 + "\n" + "it's " * 4000, "javascript")
    build_code_skeleton("x" * 3_000_000, "javascript")
    assert time.monotonic() - started < 5
    kept = build_code_skeleton("f('" + "a" * 50 + "\\'b', \"short\") // why", "javascript")
    assert kept == "f('...', \"short\")"


def test_counting_what_is_unwritten_reads_no_source(indexed, monkeypatch):
    import repo_insight.summarize as summarize
    full = summarize.estimate_plan(indexed, indexed.repo_root, None)
    monkeypatch.setattr(summarize, "extract_source", lambda *a, **k: pytest.fail("read a file"))
    counted = summarize.estimate_plan(indexed, indexed.repo_root, None, sizes=False)
    assert counted["items"] == full["items"] > 0
