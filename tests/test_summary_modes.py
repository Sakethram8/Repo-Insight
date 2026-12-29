"""Summary modes: who writes summaries, what it costs, and what gets stored."""

from __future__ import annotations

import io
import json
import os
import shutil
import sqlite3
import urllib.error
from types import SimpleNamespace

import pytest

from repo_insight.cli import main
from repo_insight.config import project_config_path, set_value
from repo_insight.indexer import index_repository
from repo_insight.store import GraphStore
from repo_insight.summarize import LOWCONF, estimate_plan, summarize_repository
from repo_insight.summarize.llm import AnthropicBackend, BackendError, OpenAICompatibleBackend, Usage

try:
    import anthropic  # noqa: F401  (the optional `llm` extra)
    HAS_ANTHROPIC = True
except ImportError:
    HAS_ANTHROPIC = False
needs_anthropic = pytest.mark.skipif(not HAS_ANTHROPIC, reason="needs the anthropic SDK: pip install '.[llm]'")
from repo_insight.summarize.modes import build_backend, load_settings
from repo_insight.summarize.quality import check_flow, check_summary


# ---------------------------------------------------------------------------
# Choosing a mode
# ---------------------------------------------------------------------------


class TestModes:
    def test_nothing_runs_until_a_mode_is_chosen_even_with_a_key(self, tmp_path):
        settings = load_settings(tmp_path, environ={"ANTHROPIC_API_KEY": "sk-ant-x",
                                                    "XDG_CONFIG_HOME": str(tmp_path / "cfg")})
        backend, reason = build_backend(settings)
        assert settings.mode is None and backend is None and reason == "no summary mode chosen"

    @needs_anthropic
    def test_config_chooses_api_with_the_default_anthropic_model(self, tmp_path, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        set_value(project_config_path(tmp_path), "summaries.mode", "api")
        settings = load_settings(tmp_path, environ={"XDG_CONFIG_HOME": str(tmp_path / "cfg")})
        backend, _ = build_backend(settings)
        assert isinstance(backend, AnthropicBackend) and backend.model == "claude-sonnet-5-5"
        assert backend.effort == "low" and backend.fallbacks

    def test_flags_beat_config(self, tmp_path):
        set_value(project_config_path(tmp_path), "summaries.mode", "api")
        set_value(project_config_path(tmp_path), "summaries.max_cost_usd", 9)
        settings = load_settings(tmp_path, mode="off", max_cost_usd=1.5,
                                 environ={"XDG_CONFIG_HOME": str(tmp_path / "cfg")})
        assert (settings.mode, settings.max_cost_usd) == ("off", 1.5)
        assert build_backend(settings) == (None, "summaries are off")

    @pytest.mark.parametrize("environ,mode", [
        ({"REPO_INSIGHT_SUMMARY_BACKEND": "none"}, "off"),
        ({"REPO_INSIGHT_SUMMARY_BACKEND": "anthropic"}, "api"),
        ({"REPO_INSIGHT_SUMMARY_URL": "http://localhost:11434/v1"}, "local"),
    ])
    def test_older_environment_variables_still_work(self, tmp_path, environ, mode):
        environ = {**environ, "XDG_CONFIG_HOME": str(tmp_path / "cfg")}
        assert load_settings(tmp_path, environ=environ).mode == mode

    def test_local_mode_uses_the_configured_server(self, tmp_path):
        environ = {"REPO_INSIGHT_SUMMARY_URL": "http://localhost:11434/v1",
                   "REPO_INSIGHT_SUMMARY_MODEL": "qwen2.5-coder",
                   "XDG_CONFIG_HOME": str(tmp_path / "cfg")}
        backend, _ = build_backend(load_settings(tmp_path, environ=environ))
        assert isinstance(backend, OpenAICompatibleBackend) and not backend.structured

    @pytest.mark.parametrize("mode,provider,model,needs", [
        ("api", "openai", None, "needs a model"),
        ("api", "openai", "some-model", "OPENAI_API_KEY"),
        ("api", "openai-compatible", "m", "summaries.api.url"),
        ("agent", None, None, "coding agent"),
    ])
    def test_what_is_missing_is_said_plainly(self, tmp_path, monkeypatch, mode, provider, model, needs):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        settings = load_settings(tmp_path, mode=mode, provider=provider, model=model,
                                 environ={"XDG_CONFIG_HOME": str(tmp_path / "cfg")})
        backend, reason = build_backend(settings)
        assert backend is None and needs in reason

    @needs_anthropic
    def test_missing_anthropic_credentials_are_caught_before_any_request(self, tmp_path, monkeypatch):
        for variable in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
            monkeypatch.delenv(variable, raising=False)
        monkeypatch.setenv("HOME", str(tmp_path))            # no `ant auth login` profile
        monkeypatch.setenv("USERPROFILE", str(tmp_path))  # Windows reads the home folder from here
        monkeypatch.setenv("APPDATA", str(tmp_path / "cfg"))
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
        backend, reason = build_backend(load_settings(tmp_path, mode="api"))
        assert backend is None and "ant auth login" in reason

    def test_a_local_server_of_your_own_still_needs_a_model(self, tmp_path):
        settings = load_settings(tmp_path, mode="local",
                                 environ={"REPO_INSIGHT_SUMMARY_URL": "http://box:11434/v1",
                                          "XDG_CONFIG_HOME": str(tmp_path / "cfg")})
        backend, reason = build_backend(settings)
        assert backend is None and "needs a model" in reason
        # Without a URL, local mode is the managed runtime (summarize/local.py).

    def test_openai_uses_strict_structured_output(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        backend, _ = build_backend(load_settings(
            tmp_path, mode="api", provider="openai", model="some-model",
            environ={"XDG_CONFIG_HOME": str(tmp_path / "cfg")}))
        assert backend.structured and backend.base_url == "https://api.openai.com/v1"


# ---------------------------------------------------------------------------
# What each backend sends
# ---------------------------------------------------------------------------


SCHEMA = {"type": "object", "properties": {"summaries": {"type": "array", "items": {
    "type": "object", "properties": {"id": {"type": "string"}, "summary": {"type": "string"}},
    "required": ["id", "summary"], "additionalProperties": False}}},
    "required": ["summaries"], "additionalProperties": False}


class FakeMessages:
    def __init__(self, stop_reason="end_turn", error=None):
        self.calls, self.stop_reason, self.error = [], stop_reason, error

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(
            stop_reason=self.stop_reason,
            usage=SimpleNamespace(input_tokens=100, output_tokens=20),
            content=[SimpleNamespace(type="text", text='{"summaries": []}')],
        )


def anthropic_backend(model, monkeypatch, **fake):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    backend = AnthropicBackend(model)
    messages = FakeMessages(**fake)
    backend.client = SimpleNamespace(messages=messages, beta=SimpleNamespace(messages=messages))
    return backend, messages


def api_error(cls, status):
    import httpx2

    response = httpx2.Response(status, request=httpx2.Request("POST", "https://api.anthropic.com"))
    return cls("nope", response=response, body=None)


@needs_anthropic
class TestAnthropicBackend:
    def test_opus_5_gets_low_effort_structured_output_and_fallbacks(self, monkeypatch):
        backend, messages = anthropic_backend("claude-opus-5", monkeypatch)
        backend.complete_json("system", "user", SCHEMA, max_tokens=500)
        call = messages.calls[0]
        assert call["output_config"] == {"format": {"type": "json_schema", "schema": SCHEMA},
                                         "effort": "low"}
        assert call["fallbacks"] == "default" and call["betas"] == ["server-side-fallback-2026-07-01"]
        assert call["max_tokens"] >= 16000              # thinking counts against the cap
        assert "thinking" not in call and "temperature" not in call

    def test_haiku_gets_no_effort_and_no_fallbacks(self, monkeypatch):
        backend, messages = anthropic_backend("claude-haiku-4-5", monkeypatch)
        backend.complete_json("system", "user", SCHEMA)
        call = messages.calls[0]
        assert "effort" not in call["output_config"]
        assert "fallbacks" not in call and "betas" not in call

    @pytest.mark.parametrize("stop_reason,message", [
        ("refusal", "declined"), ("max_tokens", "cut off")])
    def test_refusals_and_truncation_fail_the_batch(self, monkeypatch, stop_reason, message):
        backend, _ = anthropic_backend("claude-opus-5", monkeypatch, stop_reason=stop_reason)
        with pytest.raises(BackendError, match=message) as caught:
            backend.complete_json("s", "u", SCHEMA)
        assert not caught.value.fatal

    def test_bad_credentials_and_models_stop_the_run(self, monkeypatch):
        import anthropic

        for cls, status, fatal in ((anthropic.AuthenticationError, 401, True),
                                   (anthropic.NotFoundError, 404, True),
                                   (anthropic.RateLimitError, 429, False),
                                   (anthropic.InternalServerError, 500, False)):
            backend, _ = anthropic_backend("claude-opus-5", monkeypatch, error=api_error(cls, status))
            with pytest.raises(BackendError) as caught:
                backend.complete_json("s", "u", SCHEMA)
            assert caught.value.fatal is fatal, cls.__name__

    def test_usage_is_tallied_against_the_price(self, monkeypatch):
        backend, _ = anthropic_backend("claude-opus-5", monkeypatch)
        backend.complete_json("s", "u", SCHEMA)
        assert backend.usage.cost_usd == pytest.approx(100 / 1e6 * 5 + 20 / 1e6 * 25)


class TestOpenAICompatibleBackend:
    @pytest.fixture
    def sent(self, monkeypatch):
        captured = {}

        def fake_urlopen(request, timeout):
            captured["body"] = json.loads(request.data)
            captured["headers"] = dict(request.headers)
            reply = captured.get("reply", {"choices": [{"message": {"content": '{"summaries": []}'},
                                                        "finish_reason": "stop"}],
                                           "usage": {"prompt_tokens": 5, "completion_tokens": 2}})
            if isinstance(reply, Exception):
                raise reply
            return io.BytesIO(json.dumps(reply).encode())

        monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
        return captured

    def test_hosted_openai_sends_a_strict_schema(self, sent):
        OpenAICompatibleBackend("https://api.openai.com/v1", "m", "sk", structured=True) \
            .complete_json("s", "u", SCHEMA)
        body = sent["body"]
        assert body["response_format"] == {"type": "json_schema", "json_schema": {
            "name": "summaries", "schema": SCHEMA, "strict": True}}
        assert "max_completion_tokens" in body and "temperature" not in body
        assert sent["headers"]["Authorization"] == "Bearer sk"

    def test_local_servers_get_the_shape_in_the_prompt(self, sent):
        OpenAICompatibleBackend("http://localhost:11434/v1", "qwen").complete_json("s", "u", SCHEMA)
        body = sent["body"]
        assert body["response_format"] == {"type": "json_object"}
        assert '"summaries": [{"id": "...", "summary": "..."}]' in body["messages"][0]["content"]

    def test_a_rejected_request_is_fatal_and_a_cut_off_reply_is_not(self, sent):
        backend = OpenAICompatibleBackend("https://api.openai.com/v1", "m", "sk", structured=True)
        sent["reply"] = urllib.error.HTTPError("u", 401, "no", {}, io.BytesIO(b"bad key"))
        with pytest.raises(BackendError) as caught:
            backend.complete_json("s", "u", SCHEMA)
        assert caught.value.fatal
        sent["reply"] = {"choices": [{"message": {"content": "{"}, "finish_reason": "length"}]}
        with pytest.raises(BackendError, match="cut off") as caught:
            backend.complete_json("s", "u", SCHEMA)
        assert not caught.value.fatal


# ---------------------------------------------------------------------------
# Quality checks
# ---------------------------------------------------------------------------


class TestQuality:
    @pytest.fixture
    def login(self, indexed):
        return indexed.get_node("app.auth.login")

    @pytest.mark.parametrize("text,problem", [
        ("Checks the password, loads the user row and returns a User", None),
        ("", "empty"),
        ("This function logs the user in", "filler"),
        ("Used to log in", "filler"),
        ("Login", "restates the name"),
        ("x" * 201, "longer than"),
    ])
    def test_summaries(self, login, text, problem):
        result = check_summary(text, login)
        assert result is None if problem is None else problem in result

    def test_a_flow_naming_what_the_function_touches_passes(self, indexed, login):
        sites = indexed.flow_sites(src=login.id)
        assert check_flow("if no password: raises AuthError → sets config.DEBUG → query → User",
                          login, sites) is None

    def test_a_flow_inventing_a_call_is_rejected(self, indexed, login):
        sites = indexed.flow_sites(src=login.id)
        assert "hash_password" in check_flow("hash_password → query → User", login, sites)

    def test_a_flow_with_too_many_steps_is_rejected(self, indexed, login):
        sites = indexed.flow_sites(src=login.id)
        assert "steps" in check_flow(" → ".join(["query"] * 8), login, sites)


# ---------------------------------------------------------------------------
# The pipeline, with scripted backends
# ---------------------------------------------------------------------------


class ScriptedBackend:
    """Answers each request with `reply(item) -> dict`, recording what it was sent."""

    name, model = "test:scripted", "claude-opus-5"

    def __init__(self, reply=None, cost_per_call=0.0):
        self.requests: list[tuple[str, list]] = []
        self.reply = reply or (lambda item: {"summary": f"Handles {item['id'].split('.')[-1]} work"})
        self.usage = Usage(self.model)
        self.cost_per_call = cost_per_call

    def complete_json(self, system, user, schema, max_tokens=4000):
        items = json.loads(user.split("\n\n", 1)[1])
        self.requests.append((system, items))
        # 1 input token costs $5e-6 for claude-opus-5
        self.usage.add(int(self.cost_per_call / 5e-6), 0)
        fields = schema["properties"]["summaries"]["items"]["required"]
        return {"summaries": [{"id": item["id"], **{"flow": "", **self.reply(item)}}
                              if "flow" in fields else {"id": item["id"], **self.reply(item)}
                              for item in items]}

    def items(self, kind=None):
        return [item for _, items in self.requests for item in items
                if kind is None or item.get("kind") == kind]


class TestSymbolsAndFlows:
    def test_a_rejected_summary_is_asked_for_again_then_kept_as_low_confidence(self, indexed, sample_repo):
        backend = ScriptedBackend(lambda item: {"summary": "This function does things"})
        report = summarize_repository(indexed, sample_repo, backend, levels=("symbols",))
        display = indexed.get_node("app.models.AdminUser.display")
        assert display.summary_source == LOWCONF and report.low_confidence >= 1
        retried = [item for item in backend.items() if item["id"] == display.id]
        assert len(retried) == 2 and "filler" in retried[1]["previous_attempt_rejected_because"]

        backend.requests.clear()
        summarize_repository(indexed, sample_repo, backend, levels=("symbols",))
        assert backend.requests == []                  # not paid for again by default
        summarize_repository(indexed, sample_repo, backend, levels=("symbols",), include_lowconf=True)
        assert any(item["id"] == display.id for item in backend.items())

    def test_step_lists_ride_along_and_are_checked(self, sample_repo):
        (sample_repo / "app" / "sync.py").write_text('''
from app.db import query, connect


def sync(names):
    if not names:
        return None
    for name in names:
        query(name)
    connect()
''', encoding="utf-8")
        with GraphStore.open(sample_repo) as store:
            index_repository(sample_repo, store)
            outline = store.get_node("app.sync.sync").flow_summary

            def reply(item):
                flow = "if names empty: returns → each name: query → connect" \
                    if item["id"] == "app.sync.sync" else "invented_step → query"
                return {"summary": "Queries each name then opens a connection", "flow": flow}

            backend = ScriptedBackend(reply)
            report = summarize_repository(store, sample_repo, backend, levels=("symbols",))
            asked = {item["id"]: item for item in backend.items()}
            assert asked["app.sync.sync"]["flow_outline"] == outline
            assert "flow_outline" not in asked["app.models.AdminUser.display"]
            sync = store.get_node("app.sync.sync")
            assert (sync.flow_summary, sync.flow_source) == (
                "if names empty: returns → each name: query → connect", "llm")
            assert report.flows_summarized == 1

    def test_a_documented_function_is_sent_for_its_step_list_once(self, indexed, sample_repo):
        backend = ScriptedBackend(lambda item: {"summary": "Checks credentials and loads the user"})
        summarize_repository(indexed, sample_repo, backend, levels=("symbols",))
        login = indexed.get_node("app.auth.login")
        assert login.summary_source == "docstring"                  # untouched
        assert login.flow_source == "heuristic-kept"                 # seen, nothing better offered
        backend.requests.clear()
        summarize_repository(indexed, sample_repo, backend, levels=("symbols",))
        assert backend.requests == []

    def test_an_invented_step_leaves_the_generated_outline(self, sample_repo):
        (sample_repo / "app" / "sync.py").write_text(
            "from app.db import query, connect\n\ndef sync(names):\n"
            "    if not names:\n        return None\n    query(names)\n    connect()\n", encoding="utf-8")
        with GraphStore.open(sample_repo) as store:
            index_repository(sample_repo, store)
            backend = ScriptedBackend(lambda item: {"summary": "Queries names and connects",
                                                    "flow": "validate_names → query → connect"})
            summarize_repository(store, sample_repo, backend, levels=("symbols",))
            sync = store.get_node("app.sync.sync")
            assert sync.flow_source == "heuristic-kept" and sync.flow_summary.startswith("if not names")


class TestRollups:
    def test_modules_then_folders_then_repo_each_seeing_the_level_below(self, indexed, sample_repo):
        backend = ScriptedBackend(lambda item: {"summary": f"Runs the {item['name']} part of sign-in"})
        report = summarize_repository(indexed, sample_repo, backend, include_edges=False)
        systems = [system for system, _ in backend.requests]
        kinds = [items[0].get("kind") for _, items in backend.requests]
        first_module = kinds.index("module")
        assert kinds.index("folder") > first_module and kinds[-1] == "repo"
        assert "whole" in systems[-1]
        folder = next(item for item in backend.items("folder") if item["id"] == "dir:app")
        auth = next(entry for entry in folder["contains"] if entry["name"] == "auth")
        assert auth["summary"] == "Runs the auth part of sign-in"       # the fresh module summary
        app = indexed.get_node("dir:app")
        assert app.summary_source == "llm" and json.loads(app.summary_basis)
        assert report.rollups_summarized >= 4

    def test_a_written_folder_summary_survives_reindexing(self, indexed, sample_repo):
        summarize_repository(indexed, sample_repo, ScriptedBackend(), include_edges=False)
        written = indexed.get_node("dir:app").summary
        (sample_repo / "tests" / "test_login.py").write_text(
            (sample_repo / "tests" / "test_login.py").read_text(encoding="utf-8") + "\n# touched\n", encoding="utf-8")
        index_repository(sample_repo, indexed)
        app = indexed.get_node("dir:app")
        assert (app.summary, app.summary_stale) == (written, False)

    def test_a_small_change_marks_it_stale_a_new_child_replaces_it(self, indexed, sample_repo):
        summarize_repository(indexed, sample_repo, ScriptedBackend(), include_edges=False)
        written = indexed.get_node("dir:app").summary
        # One of seven module summaries changes: under the threshold.
        indexed.set_summary("app.api", "Serves sign-in over HTTP", source="agent")
        indexed.commit()
        from repo_insight.hierarchy import build_hierarchy
        build_hierarchy(indexed, sample_repo)
        app = indexed.get_node("dir:app")
        assert (app.summary, app.summary_stale) == (written, True)

        (sample_repo / "app" / "jobs.py").write_text("def purge():\n    pass\n", encoding="utf-8")
        index_repository(sample_repo, indexed)
        app = indexed.get_node("dir:app")
        assert app.summary_source == "heuristic" and not app.summary_stale

    def test_a_filler_opening_is_sent_back_once_with_the_reason(self, indexed, sample_repo):
        """Found with qwen2.5-coder:3b on requests: every folder came back as
        "Contains …", the check refused all five, and nothing said so."""
        def reply(item):
            if "previous_attempt_rejected_because" in item:
                assert "filler" in item["previous_attempt_rejected_because"]
                return {"summary": f"Serves the {item['name']} side of sign-in"}
            return {"summary": f"Contains the {item['name']} code"}

        backend = ScriptedBackend(reply)
        report = summarize_repository(indexed, sample_repo, backend, include_edges=False,
                                      levels=("folders", "repo"))
        app = indexed.get_node("dir:app")
        assert app.summary_source == "llm" and app.summary.startswith("Serves the app")
        assert report.rejected == 0
        retries = [items for _, items in backend.requests if "previous_attempt_rejected_because" in items[0]]
        assert retries and all(len(items) <= 2 for items in retries)     # only the refused ones go back

    def test_a_second_refusal_keeps_the_heuristic_and_is_counted(self, indexed, sample_repo):
        backend = ScriptedBackend(lambda item: {"summary": f"Contains the {item['name']} code"})
        report = summarize_repository(indexed, sample_repo, backend, include_edges=False,
                                      levels=("folders",))
        assert indexed.get_node("dir:app").summary_source == "heuristic"
        assert report.rejected >= 1 and "rejected" in report.summary_line()

    def test_the_repository_reply_counts_even_when_its_id_was_rewritten(self, indexed, sample_repo):
        """Found with a 3B model: it never reproduced the id "<repo>" verbatim."""
        backend = ScriptedBackend(lambda item: {"summary": "Signs users in over HTTP with a small database"})
        original = backend.complete_json

        def rewrite_ids(system, user, schema, max_tokens=4000):
            data = original(system, user, schema, max_tokens)
            for entry in data["summaries"]:
                if entry["id"] == "<repo>":
                    entry["id"] = "repo"
            return data

        backend.complete_json = rewrite_ids
        summarize_repository(indexed, sample_repo, backend, include_edges=False, levels=("repo",))
        assert indexed.get_node("<repo>").summary_source == "llm"

    def test_a_second_run_sends_nothing(self, indexed, sample_repo):
        backend = ScriptedBackend()
        summarize_repository(indexed, sample_repo, backend, include_edges=False)
        backend.requests.clear()
        summarize_repository(indexed, sample_repo, backend, include_edges=False)
        assert backend.requests == []


class TestModelRecord:
    def test_a_run_that_wrote_nothing_does_not_claim_a_model(self, indexed, sample_repo):
        class Rejected(ScriptedBackend):
            def complete_json(self, *args, **kwargs):
                raise BackendError("no credentials", fatal=True)

        summarize_repository(indexed, sample_repo, Rejected())
        assert indexed.get_meta("summary_model") is None
        summarize_repository(indexed, sample_repo, ScriptedBackend(), levels=("symbols",))
        assert indexed.get_meta("summary_model") == "claude-opus-5"


class TestStopping:
    def test_a_fatal_error_stops_after_one_request(self, indexed, sample_repo):
        class Rejected(ScriptedBackend):
            def complete_json(self, *args, **kwargs):
                self.requests.append(("", []))
                raise BackendError("unknown model 'nope'", fatal=True)

        backend = Rejected()
        report = summarize_repository(indexed, sample_repo, backend)
        assert len(backend.requests) == 1 and "unknown model" in report.stopped

    def test_spending_past_the_cap_stops_before_the_next_batch(self, indexed, sample_repo):
        backend = ScriptedBackend(cost_per_call=1.0)
        report = summarize_repository(indexed, sample_repo, backend, batch_size=1,
                                      max_cost_usd=1.5)
        assert len(backend.requests) == 2 and "cap" in report.stopped


class TestEstimates:
    def test_every_level_is_estimated(self, indexed, sample_repo):
        plan = estimate_plan(indexed, sample_repo, "claude-opus-5")
        assert set(plan["levels"]) == {"symbols", "edges", "modules", "folders", "repo"}
        assert plan["levels"]["repo"]["items"] == 1 and plan["levels"]["folders"]["items"] == 2
        assert plan["levels"]["symbols"]["with_flow"] >= 1          # login has a step outline
        assert plan["estimated_cost_usd"] > 0

    def test_unknown_models_have_no_price(self, indexed, sample_repo):
        assert estimate_plan(indexed, sample_repo, "qwen2.5-coder")["estimated_cost_usd"] is None


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


class TestCli:
    @pytest.fixture
    def repo(self, sample_repo, tmp_path, monkeypatch):
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
        monkeypatch.setenv("APPDATA", str(tmp_path / "cfg"))          # Windows
        for variable in ("REPO_INSIGHT_SUMMARY_BACKEND", "REPO_INSIGHT_SUMMARY_URL",
                         "REPO_INSIGHT_SUMMARY_MODEL"):
            monkeypatch.delenv(variable, raising=False)
        assert main(["index", str(sample_repo), "--no-embed"]) == 0
        return sample_repo

    @pytest.fixture
    def scripted(self, monkeypatch):
        backend = ScriptedBackend()
        monkeypatch.setattr("repo_insight.cli.build_backend", lambda settings: (backend, None))
        return backend

    def test_no_mode_really_sends_nothing(self, repo, capsys, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        assert main(["summarize", str(repo)]) == 0
        assert "no summary mode chosen" in capsys.readouterr().out

    def test_dry_run_lists_each_level_with_a_price(self, repo, capsys):
        assert main(["summarize", str(repo), "--mode", "api", "--dry-run"]) == 0
        out = capsys.readouterr().out
        assert "claude-sonnet-5-5" in out and "about $" in out and "dry run" in out

    def test_an_estimate_over_the_cap_is_refused(self, repo, capsys, scripted):
        assert main(["summarize", str(repo), "--mode", "api", "--max-cost", "0.000001"]) == 1
        assert "over the $0.00 cap" in capsys.readouterr().out and scripted.requests == []

    def test_a_chosen_mode_runs(self, repo, capsys, scripted):
        assert main(["summarize", str(repo), "--mode", "api", "--levels", "symbols"]) == 0
        assert scripted.requests and "node summaries" in capsys.readouterr().out

    def test_unknown_levels_are_refused(self, repo, capsys):
        assert main(["summarize", str(repo), "--levels", "symbols,galaxies"]) == 2

    def test_config_set_and_get(self, repo, capsys):
        assert main(["-C", str(repo), "config", "set", "summaries.mode", "api"]) == 0
        assert main(["-C", str(repo), "config", "set", "summaries.max_cost_usd", "2.5"]) == 0
        capsys.readouterr()
        assert main(["-C", str(repo), "config", "get", "summaries.max_cost_usd"]) == 0
        assert capsys.readouterr().out.strip() == "2.5"
        assert load_settings(repo).mode == "api"
        assert main(["-C", str(repo), "config", "set", "summaries.api.key", "sk"]) == 2


def test_a_v5_index_gains_the_stale_columns(sample_repo):
    with GraphStore.open(sample_repo) as store:
        index_repository(sample_repo, store)
        path = store.db_path
    conn = sqlite3.connect(path)
    conn.execute("ALTER TABLE nodes DROP COLUMN summary_stale")
    conn.execute("ALTER TABLE nodes DROP COLUMN summary_basis")
    conn.execute("UPDATE meta SET value = '5' WHERE key = 'schema_version'")
    conn.commit()
    conn.close()
    with GraphStore.open_existing(sample_repo) as store:
        assert store.get_node("dir:app").summary_stale is False


# ---------------------------------------------------------------------------
# Against the real API — costs a few cents; run with credentials and -m llm
# ---------------------------------------------------------------------------


def _anthropic_credentials() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN")
                or shutil.which("ant"))


@pytest.mark.llm
@pytest.mark.skipif(not _anthropic_credentials(), reason="no Anthropic credentials")
def test_a_real_run_on_the_sample_repo(indexed, sample_repo):
    settings = load_settings(sample_repo, mode="api", max_cost_usd=0.5)
    backend, reason = build_backend(settings)
    assert backend is not None, reason
    report = summarize_repository(indexed, sample_repo, backend, include_edges=False,
                                  max_cost_usd=0.5)
    assert report.stopped is None, report.errors
    assert report.nodes_summarized >= 1 and report.rollups_summarized >= 1
    assert indexed.get_node("<repo>").summary_source == "llm"
