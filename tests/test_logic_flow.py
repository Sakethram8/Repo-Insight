"""Logic flow: conditions, blocks and order inside functions, and where they surface."""

from __future__ import annotations

import json
import sqlite3
import subprocess
from pathlib import Path

import pytest

from repo_insight.git_impact import compare_steps, diff_impact
from repo_insight.indexer import index_repository
from repo_insight.logic_flow import outline
from repo_insight.mcp import dispatch
from repo_insight.mcp.service import RepoInsightService
from repo_insight.model import FlowSite
from repo_insight.parse import parse_source
from repo_insight.parse.flow import GUARD_CHARS, negate
from repo_insight.store import GraphStore


def calls(source: str, path: str = "case.py") -> dict[str, object]:
    """{callee expression: its FlowContext} for one parsed snippet."""
    parsed = parse_source(source.encode(), path)
    return {call.callee_expr: call.flow for call in parsed.calls}


def exits(source: str, path: str = "case.py"):
    return parse_source(source.encode(), path).exits


# ---------------------------------------------------------------------------
# Python constructs
# ---------------------------------------------------------------------------


class TestPythonConditions:
    def test_if_elif_else_negate_every_earlier_condition(self):
        flow = calls('''
def f():
    if a:
        one()
    elif b:
        two()
    elif c:
        three()
    else:
        four()
''')
        assert flow["one"].guard == "a"
        assert flow["two"].guard == "not a and b"
        assert flow["three"].guard == "not a and not b and c"
        assert flow["four"].guard == "not a and not b and not c"

    def test_nested_conditions_join_outermost_first(self):
        flow = calls('''
def f():
    if user:
        if not user.active:
            wake(user)
''')
        assert flow["wake"].guard == "user and not user.active"

    def test_negating_a_negation_removes_it(self):
        flow = calls('''
def f():
    if not cached:
        load()
    else:
        use()
''')
        assert (flow["load"].guard, flow["use"].guard) == ("not cached", "cached")

    def test_ternary_and_short_circuit(self):
        flow = calls('''
def f():
    value = fast() if ready else slow()
    ok = valid and check()
    fallback = cached or fetch()
''')
        assert flow["fast"].guard == "ready"
        assert flow["slow"].guard == "not ready"
        assert flow["check"].guard == "valid"
        assert flow["fetch"].guard == "not cached"

    def test_match_case_with_guard_and_wildcard(self):
        flow = calls('''
def f(command):
    match command:
        case "stop" if forced:
            halt()
        case _:
            ignore()
''')
        assert flow["halt"].guard == 'command matches "stop" and forced'
        assert flow["ignore"].guard == "command matches no earlier case"

    def test_the_condition_itself_is_unconditional(self):
        flow = calls('''
def f():
    if check():
        act()
''')
        assert flow["check"].guard is None and flow["act"].guard == "check()"

    def test_long_guards_are_truncated(self):
        condition = " and ".join(f"flag_{i}" for i in range(40))
        flow = calls(f"def f():\n    if {condition}:\n        act()\n")
        assert len(flow["act"].guard) == GUARD_CHARS and flow["act"].guard.endswith("…")


class TestPythonBlocks:
    def test_loops_including_comprehensions(self):
        flow = calls('''
def f(items):
    for item in fetch_all():
        send(item)
    while pending():
        drain()
    names = [label(i) for i in items]
''')
        assert flow["fetch_all"].blocks == [] and flow["send"].blocks == ["loop"]
        assert flow["pending"].blocks == [] and flow["drain"].blocks == ["loop"]
        assert flow["label"].blocks == ["loop"]

    def test_try_handler_finally_and_with(self):
        flow = calls('''
def f():
    with lock():
        try:
            connect()
        except (TimeoutError, OSError) as exc:
            retry(exc)
        except ValueError:
            give_up()
        except:
            panic()
        finally:
            close()
''')
        assert flow["connect"].blocks == ["with", "try"]
        assert (flow["retry"].blocks, flow["retry"].handler) == (["with", "handler"], "(TimeoutError, OSError)")
        assert flow["give_up"].handler == "ValueError"
        assert flow["panic"].handler == "*"
        assert flow["close"].blocks == ["with", "finally"]
        assert not flow["close"].conditional and flow["retry"].conditional

    def test_await_and_lambda(self):
        flow = calls('''
async def f():
    data = await load()
    on_done(lambda: notify())
''')
        assert flow["load"].is_await and not flow["load"].deferred
        assert flow["notify"].deferred and not flow["on_done"].deferred

    def test_a_nested_function_does_not_inherit_the_outer_guard(self):
        flow = calls('''
def outer():
    if flag:
        def inner():
            work()
''')
        assert flow["work"].guard is None


class TestPythonExits:
    def test_raises_are_recorded_with_their_guard(self):
        found = exits('''
def f(password):
    if not password:
        raise AuthError("required")
    raise
''')
        assert [(e.kind, e.target, e.flow.guard) for e in found] == [
            ("RAISES", "AuthError", "not password"), ("RAISES", "", None)]

    def test_only_conditional_returns_are_steps(self):
        found = exits('''
def f(x):
    if x is None:
        return None
    for item in x:
        return item
    return x
''')
        assert [(e.target, e.flow.guard, e.flow.blocks) for e in found] == [
            ("None", "x is None", []), ("item", None, ["loop"])]


# ---------------------------------------------------------------------------
# JavaScript / TypeScript constructs
# ---------------------------------------------------------------------------


TS = '''
export async function run(user: User, items: Item[]): Promise<void> {
  if (!user) {
    reject();
  } else if (user.banned) {
    ban();
  } else {
    greet();
  }
  const x = ready ? fast() : slow();
  const ok = valid && check();
  const fb = cached || fetchIt();
  const port = config.port ?? defaultPort();
  session?.renew();
  for (const item of items) { send(item); }
  while (pending()) { drain(); }
  do { tick(); } while (again);
  items.forEach((item) => audit(item));
  setTimeout(() => later(), 5);
  const helper = () => helped();
  switch (mode) {
    case "fast": sprint(); break;
    default: walk();
  }
  try {
    await connect();
  } catch (err) {
    recover(err);
  } finally {
    cleanup();
  }
  if (done) return;
  throw new AppError("never");
}
'''


@pytest.fixture(scope="module")
def ts_flow():
    return calls(TS, "service.ts")


class TestTypeScript:
    @pytest.fixture
    def flow(self, ts_flow):
        return ts_flow

    def test_if_else_if_else(self, flow):
        assert flow["reject"].guard == "!user"
        assert flow["ban"].guard == "user and user.banned"
        assert flow["greet"].guard == "user and not user.banned"

    def test_ternary_short_circuit_nullish_and_optional_chaining(self, flow):
        assert (flow["fast"].guard, flow["slow"].guard) == ("ready", "not ready")
        assert flow["check"].guard == "valid"
        assert flow["fetchIt"].guard == "not cached"
        assert flow["defaultPort"].guard == "config.port is null"
        assert flow["session.renew"].guard == "session is not null"

    def test_loops_and_iterating_callbacks(self, flow):
        assert flow["send"].blocks == ["loop"] and flow["drain"].blocks == ["loop"]
        assert flow["tick"].blocks == ["loop"]
        assert flow["audit"].blocks == ["loop"] and flow["audit"].deferred

    def test_callbacks_are_deferred_but_named_functions_are_boundaries(self, flow):
        assert flow["later"].deferred and flow["later"].blocks == []
        assert not flow["helped"].deferred            # `const helper = () => …` is its own function

    def test_switch(self, flow):
        assert flow["sprint"].guard == 'mode == "fast"'
        assert flow["walk"].guard == "mode matches no case"

    def test_try_catch_finally_and_await(self, flow):
        assert flow["connect"].blocks == ["try"] and flow["connect"].is_await
        assert (flow["recover"].blocks, flow["recover"].handler) == (["handler"], "err")
        assert flow["cleanup"].blocks == ["finally"]

    def test_throw_and_conditional_return(self):
        found = exits(TS, "service.ts")
        assert [(e.kind, e.target, e.flow.guard) for e in found] == [
            ("RETURNS_EARLY", "", "done"), ("RAISES", "AppError", None)]


class TestGuardText:
    @pytest.mark.parametrize("condition,negated", [
        ("cached", "not cached"),
        ("not cached", "cached"),
        ("!ok", "ok"),
        ("user is None", "not (user is None)"),
        ("not (a or b)", "a or b"),
        ("x.ready()", "not x.ready()"),
    ])
    def test_negate(self, condition, negated):
        assert negate(condition) == negated


# ---------------------------------------------------------------------------
# Indexing: sites, edges, outlines
# ---------------------------------------------------------------------------


FLOW_MODULE = '''
from app import config
from app.db import query, connect
from app.errors import AuthError


def sync(names):
    """Push every name, retrying on failure."""
    if not names:
        return None
    for name in names:
        try:
            query(name)
        except AuthError:
            connect()
    query("done")
    config.DEBUG = False
    return names
'''


@pytest.fixture
def flow_repo(sample_repo):
    (sample_repo / "app" / "sync.py").write_text(FLOW_MODULE, encoding="utf-8")
    store = GraphStore.open(sample_repo)
    index_repository(sample_repo, store)
    yield sample_repo, store
    store.close()


class TestIndexedFlow:
    def test_sites_are_stored_in_source_order(self, flow_repo):
        _, store = flow_repo
        sites = store.flow_sites(src="app.sync.sync")
        assert [s.seq for s in sites] == list(range(len(sites)))
        assert [(s.kind, s.dst) for s in sites] == [
            ("RETURNS_EARLY", "None"),
            ("CALLS", "app.db.query"),
            ("CALLS", "app.db.connect"),
            ("CALLS", "app.db.query"),
            ("MUTATES", "app.config"),
        ]
        handler_call = sites[2]
        assert handler_call.blocks == ["loop", "handler"] and handler_call.handler == "AuthError"

    def test_edges_aggregate_their_sites(self, flow_repo):
        _, store = flow_repo
        edges = {e.dst: e for e in store.edges_from("app.sync.sync", ["CALLS"])}
        query, connect = edges["app.db.query"], edges["app.db.connect"]
        # query runs once in a loop and once unconditionally, so it is not conditional
        assert (query.first_seq, query.conditional, query.in_loop) == (1, False, True)
        assert (connect.conditional, connect.in_loop, connect.in_handler) == (True, True, True)
        mutates = store.edges_from("app.sync.sync", ["MUTATES"])[0]
        assert mutates.first_seq == 4 and not mutates.conditional

    def test_raises_resolve_to_the_exception_class(self, indexed):
        raises = indexed.flow_sites(src="app.auth.login", kinds=["RAISES"])
        assert [(s.dst, s.resolved, s.guard) for s in raises] == [
            ("app.errors.AuthError", True, "not password")]

    def test_outline_reads_like_the_function(self, indexed, flow_repo):
        assert indexed.get_node("app.auth.login").flow_summary == \
            "if not password: raises AuthError → sets config.DEBUG, query, User"
        _, store = flow_repo
        assert store.get_node("app.sync.sync").flow_summary == \
            "if not names: returns None → each: query → each on AuthError: connect → query, sets config.DEBUG"

    def test_every_qualifying_function_gets_an_outline_after_a_plain_index(self, flow_repo):
        _, store = flow_repo
        from repo_insight.logic_flow import is_step, qualifies

        for node in store.iter_nodes(kind="function"):
            steps = [s for s in store.flow_sites(src=node.id) if is_step(s)]
            assert bool(node.flow_summary) == qualifies(steps), node.id

    def test_trivial_functions_get_no_outline(self, indexed):
        assert indexed.get_node("app.auth.logout").flow_summary is None
        assert indexed.get_node("app.db.query").flow_summary is None

    def test_reindexing_replaces_sites_rather_than_adding(self, flow_repo):
        repo, store = flow_repo
        before = len(store.flow_sites(src="app.sync.sync"))
        (repo / "app" / "sync.py").write_text(FLOW_MODULE + "\n# touched\n", encoding="utf-8")
        index_repository(repo, store)
        assert len(store.flow_sites(src="app.sync.sync")) == before

    def test_a_written_flow_summary_stands_until_the_body_changes(self, flow_repo):
        repo, store = flow_repo
        node = store.get_node("app.sync.sync")
        store.set_flow_summary(node.id, "retries each name, then marks done", "agent", node.body_hash)
        store.commit()
        (repo / "app" / "sync.py").write_text(FLOW_MODULE + "\n\ndef other():\n    pass\n", encoding="utf-8")
        index_repository(repo, store)
        assert store.get_node("app.sync.sync").flow_summary == "retries each name, then marks done"

        (repo / "app" / "sync.py").write_text(FLOW_MODULE.replace('query("done")', 'query("finished")'), encoding="utf-8")
        index_repository(repo, store)
        assert store.get_node("app.sync.sync").flow_source == "heuristic"

    def test_outline_groups_and_skips_noise(self):
        def site(seq, dst, kind="CALLS", guard=None, blocks=(), resolved=True):
            return FlowSite(src="f", dst=dst, kind=kind, file_path="f.py", line=seq + 1, seq=seq,
                            guard=guard, blocks=list(blocks), resolved=resolved)

        text = outline([
            site(0, "path.strip", resolved=False),        # built-in method: noise
            site(1, "logger.info", resolved=False),       # logging: noise
            site(2, "app.cache.get"),
            site(3, "app.db.load", guard="not hit"),
            site(4, "app.db.save", guard="not hit"),
            site(5, "app.models.User.touch"),
        ])
        assert text == "get → if not hit: load, save → User.touch"


class TestMigration:
    def test_a_v4_index_is_reparsed_for_logic_flow_and_keeps_summaries(self, sample_repo):
        with GraphStore.open(sample_repo) as store:
            index_repository(sample_repo, store)
            store.set_summary("app.db.query", "Runs SQL", source="llm", model="m")
            store.commit()
            db_path = store.db_path

        conn = sqlite3.connect(db_path)
        conn.execute("DELETE FROM flow_sites")
        conn.execute("UPDATE nodes SET flow_summary = NULL, flow_source = NULL")
        for column in ("flow_summary", "flow_source", "flow_body_hash"):
            conn.execute(f"ALTER TABLE nodes DROP COLUMN {column}")
        for column in ("first_seq", "conditional", "in_loop", "in_handler"):
            conn.execute(f"ALTER TABLE edges DROP COLUMN {column}")
        conn.execute("UPDATE meta SET value = '4' WHERE key = 'schema_version'")
        conn.commit()
        conn.close()

        with GraphStore.open_existing(sample_repo) as store:
            from repo_insight.store import SCHEMA_VERSION
            assert store.get_meta("schema_version") == SCHEMA_VERSION
            pending = store.conn.execute(
                "SELECT COUNT(*) FROM files WHERE content_hash <> ''").fetchone()[0]
            assert pending == 0                           # every file queued for reparsing
            report = index_repository(sample_repo, store)
            assert report.files_parsed == report.files_seen
            assert store.flow_sites(src="app.auth.login")
            query = store.get_node("app.db.query")
            assert (query.summary, query.summary_source) == ("Runs SQL", "llm")


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@pytest.fixture
def service(flow_repo):
    repo, store = flow_repo
    return RepoInsightService(repo, store=store)


class TestTools:
    def test_logic_flow_lists_steps_with_their_conditions(self, service):
        result = dispatch("logic_flow", {"fqn": "app.sync.sync"}, service)
        assert result["fqn"] == "app.sync.sync" and result["flow"]
        assert "source order" in result["note"]
        steps = result["steps"]
        assert steps[0] == {"seq": 0, "kind": "RETURNS_EARLY", "line": 10, "returns": "None",
                            "guard": "not names"}
        handler = next(s for s in steps if s.get("handler"))
        assert handler["target"] == "app.db.connect" and handler["context"] == ["loop", "handler"]
        assert handler["target_summary"] == "Open a connection using the configured URL"
        json.dumps(result)

    def test_logic_flow_hides_noise_unless_asked(self, service):
        (service.repo_root / "app" / "noisy.py").write_text(
            "def tidy(name):\n    name.strip()\n    print(name)\n    return name\n", encoding="utf-8")
        index_repository(service.repo_root, service.store)
        service.invalidate()
        assert dispatch("logic_flow", {"fqn": "tidy"}, service)["steps"] == []
        noisy = dispatch("logic_flow", {"fqn": "tidy", "include_noise": True}, service)["steps"]
        assert {s["target"] for s in noisy} == {"name.strip", "print"}

    def test_logic_flow_is_for_functions(self, service):
        assert "recorded for functions" in dispatch("logic_flow", {"fqn": "app.models.User"},
                                                    service)["error"]

    def test_get_node_orders_calls_and_marks_conditional_ones(self, service):
        result = dispatch("get_node", {"fqn": "app.sync.sync"}, service)
        assert result["flow"]
        calls = [e for e in result["outgoing"] if e["kind"] == "CALLS" and not e.get("external")]
        assert [e["to"] for e in calls] == ["app.db.query", "app.db.connect"]
        assert calls[1]["conditional"] and calls[1]["in_handler"] and "conditional" not in calls[0]

    def test_what_it_calls_and_path_between_show_guards(self, service):
        hits = {h["fqn"]: h for h in dispatch("what_it_calls", {"fqn": "app.auth.login"},
                                               service)["calls"]}
        assert hits["app.errors.AuthError"]["guard"] == "not password"
        assert "conditional" not in hits["app.db.query"]
        path = dispatch("path_between", {"source": "app.sync.sync", "target": "app.db.connect"}, service)
        assert path["steps"][0]["conditional"] is True

    def test_explain_change_says_when_callers_reach_it(self, service):
        result = dispatch("explain_change", {"fqn": "app.db.connect"}, service)
        reached = {(r["caller"], tuple(r.get("context", []))) for r in result["reached_when"]}
        assert ("app.sync.sync", ("loop", "handler")) in reached
        assert ("app.db.query", ()) in reached


# ---------------------------------------------------------------------------
# Behaviour changes in a diff
# ---------------------------------------------------------------------------


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.fixture
def committed_flow_repo(git_repo):
    (git_repo / "app" / "sync.py").write_text(FLOW_MODULE, encoding="utf-8")
    git(git_repo, "add", "-A")
    git(git_repo, "-c", "user.email=t@example.com", "-c", "user.name=Test", "commit", "-qm", "sync")
    store = GraphStore.open(git_repo)
    index_repository(git_repo, store)
    yield git_repo, store
    store.close()


class TestBehaviourChanges:
    def test_a_changed_guard_is_flagged(self, committed_flow_repo):
        repo, store = committed_flow_repo
        auth = repo / "app" / "auth.py"
        auth.write_text(auth.read_text(encoding="utf-8").replace("if not password:", "if not password or not name:"), encoding="utf-8")
        index_repository(repo, store)
        changes = diff_impact(store, repo)["behaviour_changes"]
        login = next(c for c in changes if c["fqn"] == "app.auth.login")
        change = login["condition_changes"][0]
        assert change["step"] == "AuthError"
        assert (change["was"]["guard"], change["now"]["guard"]) == (
            "not password", "not password or not name")

    def test_a_moved_call_is_flagged_as_a_reorder(self, committed_flow_repo):
        repo, store = committed_flow_repo
        auth = repo / "app" / "auth.py"
        text = auth.read_text(encoding="utf-8")
        auth.write_text(text.replace("    config.DEBUG = True\n    rows = query(name)\n",
                                     "    rows = query(name)\n    config.DEBUG = True\n"), encoding="utf-8")
        index_repository(repo, store)
        login = next(c for c in diff_impact(store, repo)["behaviour_changes"]
                     if c["fqn"] == "app.auth.login")
        assert login == {"fqn": "app.auth.login", "reordered": True}

    def test_a_cosmetic_edit_is_not_a_behaviour_change(self, committed_flow_repo):
        repo, store = committed_flow_repo
        auth = repo / "app" / "auth.py"
        auth.write_text(auth.read_text(encoding="utf-8").replace('"password required"', '"a password is required"'), encoding="utf-8")
        index_repository(repo, store)
        result = diff_impact(store, repo)
        assert [c["fqn"] for c in result["changed"]] == ["app.auth.login"]
        assert result["behaviour_changes"] == []

    def test_added_calls_in_a_committed_range(self, committed_flow_repo):
        repo, store = committed_flow_repo
        sync = repo / "app" / "sync.py"
        sync.write_text(sync.read_text(encoding="utf-8").replace('    query("done")\n', '    query("done")\n    connect()\n'), encoding="utf-8")
        git(repo, "-c", "user.email=t@example.com", "-c", "user.name=Test", "commit", "-qam", "more")
        index_repository(repo, store)
        change = next(c for c in diff_impact(store, repo, "HEAD")["behaviour_changes"]
                      if c["fqn"] == "app.sync.sync")
        assert change["steps_added"] == [{"kind": "CALLS", "step": "connect"}]

    def test_compare_steps_pairs_repeated_calls_in_order(self):
        step = lambda what, guard=None: ("CALLS", what, guard, (), None, False)
        old = [step("query"), step("query", "retry")]
        new = [step("query"), step("query")]
        assert compare_steps(old, new) == {"condition_changes": [{
            "step": "query", "kind": "CALLS",
            "was": {"kind": "CALLS", "step": "query", "guard": "retry"},
            "now": {"kind": "CALLS", "step": "query"}}]}


class TestSurfaces:
    def test_viewer_marks_conditional_edges_and_carries_outlines(self, flow_repo):
        from repo_insight.viewer import build_payload

        _, store = flow_repo
        payload = build_payload(store)
        edge = next(e for e in payload["edges"]
                    if e["s"] == "app.sync.sync" and e["t"] == "app.db.connect")
        assert edge["c"] == 1
        node = next(n for n in payload["nodes"] if n["id"] == "app.sync.sync")
        assert node["fl"].startswith("if not names")

    def test_cli_flow_prints_steps(self, flow_repo, capsys):
        from repo_insight.cli import main

        repo, _ = flow_repo
        assert main(["-C", str(repo), "flow", "app.sync.sync"]) == 0
        out = capsys.readouterr().out
        assert "steps" in out and "on AuthError" in out and "if not names" in out
