"""Phase 4 of 0.7: Go. The static map (packages through go.mod, receiver methods across
files, interfaces satisfied by method set) and calls seen running through per-test
coverage, used by observe, trace / trace_bug and test --diff."""
from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from repo_insight.cli import main
from repo_insight.indexer import index_repository
from repo_insight.languages.go import _covered, _packages, go_modules, package_dir
from repo_insight.parse import parse_source
from repo_insight.store import GraphStore

FIXTURE = Path(__file__).parent / "fixtures" / "go_app"
try:
    import tree_sitter_go  # noqa: F401  (the optional `go` extra)
    HAS_GRAMMAR = True
except ImportError:
    HAS_GRAMMAR = False
pytestmark = pytest.mark.skipif(not HAS_GRAMMAR, reason="needs tree-sitter-go: pip install '.[go]'")
needs_go = pytest.mark.skipif(shutil.which("go") is None, reason="needs the go toolchain on PATH")

# -- reading Go -----------------------------------------------------------------------

SOURCE = b'''// Package store keeps users.
package store

import (
	"errors"
	m "example.com/shop/internal/model"
	yaml "gopkg.in/yaml.v3"
	"github.com/jackc/pgx/v5"
)

// Repo keeps users.
type Repo interface {
	Reader
	Save(u *m.User) error
}

// MemRepo keeps them in memory.
type MemRepo struct {
	*Base
	users map[string]*m.User
	log   Logger
}

type ID string

func NewMemRepo() *MemRepo { return &MemRepo{} }

// Find looks one up.
func (r *MemRepo) Find(id string) (*m.User, error) {
	r.log.Printf("x")
	return r.lookup(id), errors.New("no")
}

func (MemRepo) Name() string { return helper() }

func helper() string { return "" }
'''


def test_go_declarations():
    pf = parse_source(SOURCE, "internal/store/memory.go")
    assert pf.language == "go" and pf.package == "store" and pf.docstring == "Package store keeps users."
    classes = {c.name: (c.decorators, c.bases) for c in pf.classes}
    assert classes == {"Repo": (["interface"], ["Reader"]), "MemRepo": (["struct"], ["Base"]),
                       "ID": (["type"], [])}
    functions = {f.qualname: (f.is_method, f.class_name) for f in pf.functions}
    assert functions == {"Repo.Save": (True, "Repo"), "NewMemRepo": (False, None),
                         "MemRepo.Find": (True, "MemRepo"), "MemRepo.Name": (True, "MemRepo"),
                         "helper": (False, None)}
    assert ("MemRepo", "log", "Logger") in pf.field_types and ("MemRepo", "users", "") not in pf.field_types
    find = next(f for f in pf.functions if f.qualname == "MemRepo.Find")
    assert find.docstring == "Find looks one up." and find.param_types == {"id": "string"}
    imports = {i.alias: i.module for i in pf.imports}
    assert imports == {"errors": "errors", "m": "example.com/shop/internal/model",
                       "yaml": "gopkg.in/yaml.v3", "pgx": "github.com/jackc/pgx/v5"}
    calls = {(c.caller_qualname, c.callee_expr) for c in pf.calls}
    assert ("MemRepo.Find", "@MemRepo.log.Printf") in calls          # through the receiver
    assert ("MemRepo.Find", "@MemRepo.lookup") in calls
    assert ("MemRepo.Find", "errors.New") in calls
    assert ("NewMemRepo", "MemRepo") in calls                         # &MemRepo{} constructs it
    assert ("MemRepo.Name", "helper") in calls
    assert set(pf.exports) >= {"Repo", "MemRepo", "NewMemRepo", "ID"}


def test_calls_into_a_package_at_the_top_of_the_module_are_linked(tmp_path, monkeypatch):
    """`store.New()` with store/ beside go.mod: its id starts with the import's own name,
    and was expanded a second time (store.repo.repo.New), so the call had no target."""
    monkeypatch.setenv("REPO_INSIGHT_DATA_DIR", str(tmp_path / "maps"))
    root = tmp_path / "app"
    for rel, text in {
        "go.mod": "module example.com/app\n\ngo 1.22\n",
        "store/repo.go": "package store\n\ntype Repo struct{}\n\nfunc New() *Repo { return &Repo{} }\n\n"
                         "func (r *Repo) Save() {}\n",
        "store/store.go": "package store\n\nfunc Open() *Repo { return New() }\n",
        "api/api.go": 'package api\n\nimport "example.com/app/store"\n\n'
                      "func Handle(r *store.Repo) { store.New(); store.Open(); r.Save() }\n",
    }.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")

    def calls(store):
        return {row["dst"] for row in store.conn.execute(
            "SELECT dst FROM edges WHERE src = 'api.api.Handle' AND kind = 'CALLS' AND external = 0")}
    wanted = {"store.repo.New", "store.store.Open", "store.repo.Repo.Save"}
    with GraphStore.open(root) as store:
        index_repository(root, store)
        assert calls(store) == wanted
        # A map 0.7.2 built holds the wrong links: its Go files are read again.
        store.conn.execute("UPDATE edges SET dst = 'store.repo.repo.New', external = 1 WHERE dst = 'store.repo.New'")
        store.set_meta("schema_version", "14")
        store.conn.commit()
    with GraphStore.open(root) as store:
        index_repository(root, store)
        assert calls(store) == wanted


def test_go_mod_says_which_imports_are_the_repositorys(tmp_path):
    (tmp_path / "go.mod").write_text("module example.com/shop\n\ngo 1.22\n", encoding="utf-8")
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "go.mod").write_text('module "example.com/shop/tools"\n', encoding="utf-8")
    modules = go_modules(tmp_path)
    assert modules == [("tools", "example.com/shop/tools"), ("", "example.com/shop")]
    assert package_dir("example.com/shop/internal/store", modules) == "internal/store"
    assert package_dir("example.com/shop/tools/gen", modules) == "tools/gen"
    assert package_dir("example.com/shop", modules) == ""
    assert package_dir("example.com/shopping/x", modules) is None
    assert package_dir("github.com/jackc/pgx/v5", modules) is None


def test_the_test_command_keeps_its_own_flags():
    patterns, flags = _packages(["go", "test", "-tags", "integration", "-run", "TestX", "-v",
                                 "-timeout=30s", "-coverprofile", "c.out", "./internal/...", "./cmd/..."])
    assert patterns == ["./internal/...", "./cmd/..."]
    assert flags == ["-tags", "integration", "-v", "-timeout=30s"]
    assert _packages(["go", "test"]) == (["./..."], [])


def test_a_coverprofile_gives_the_lines_run(tmp_path):
    profile = tmp_path / "c.out"
    profile.write_text("mode: set\n"
                       "example.com/shop/internal/store/memory.go:12.40,14.2 2 1\n"
                       "example.com/shop/internal/store/memory.go:20.2,22.3 1 0\n"
                       "github.com/other/lib/x.go:1.1,2.2 1 1\n", encoding="utf-8")
    assert _covered(profile, [("", "example.com/shop")]) == {"internal/store/memory.go": {12, 13, 14}}


# -- the fixture: a module with three packages and a command -------------------------


@pytest.fixture
def go_app(tmp_path, monkeypatch):
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
    monkeypatch.setenv("REPO_INSIGHT_DATA_DIR", str(tmp_path / "maps"))
    monkeypatch.setenv("GOTOOLCHAIN", "local")
    monkeypatch.setenv("GOFLAGS", "-mod=mod")
    root = tmp_path / "go_app"
    shutil.copytree(FIXTURE, root)
    return root


def edges(store, kind):
    return {(r["src"], r["dst"]) for r in store.conn.execute(
        "SELECT src, dst FROM edges WHERE kind = ? AND external = 0", (kind,))}


def test_the_static_map_of_a_go_module(go_app):
    with GraphStore.open(go_app) as store:
        report = index_repository(go_app, store)
        assert not report.parse_errors and not report.lost_definitions
        calls = edges(store, "CALLS")
        # a package-qualified call, and a constructor
        assert ("cmd.shop.main.main", "internal.store.memory.NewMemRepo") in calls
        assert ("internal.store.memory.NewMemRepo", "internal.store.memory.MemRepo") in calls
        # a method defined in another file of the package, through the receiver
        assert ("internal.store.memory.MemRepo.Find", "internal.store.lookup.MemRepo.lookup") in calls
        # through a field's declared type, read with the declaring file's imports
        assert ("internal.store.memory.MemRepo.Find", "internal.store.logger.Logger.Printf") in calls
        assert ("internal.service.service.Service.Promote", "internal.store.repo.Repo.Find") in calls
        # through an embedded field
        assert ("internal.store.lookup.AuditRepo.Save", "internal.store.memory.MemRepo.Save") in calls
        # interfaces are satisfied by method set (AuditRepo's Find is promoted from MemRepo)
        assert edges(store, "INHERITS") == {("internal.store.memory.MemRepo", "internal.store.repo.Repo"),
                                            ("internal.store.lookup.AuditRepo", "internal.store.repo.Repo")}
        dispatch = edges(store, "DISPATCHES")
        assert ("internal.store.repo.Repo.Find", "internal.store.memory.MemRepo.Find") in dispatch
        assert ("internal.store.repo.Repo.Save", "internal.store.lookup.AuditRepo.Save") in dispatch
        # embedding is not overriding: MemRepo.Save never dispatches to AuditRepo.Save
        assert ("internal.store.memory.MemRepo.Save", "internal.store.lookup.AuditRepo.Save") not in dispatch
        # tests are tests; the standard library stays outside
        tests = {r["id"] for r in store.conn.execute("SELECT id FROM nodes WHERE is_test = 1 AND kind = 'function'")}
        assert "internal.store.memory_test.TestFindMissing" in tests
        externals = {r["dst"] for r in store.conn.execute("SELECT dst FROM edges WHERE external = 1")}
        assert "fmt.Errorf" in externals


def _git(root, *args):
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


@needs_go
def test_init_observe_codebase_search_and_test_diff_on_a_go_module(go_app, monkeypatch, capsys):
    from repo_insight.init import run_init
    from repo_insight.mcp import dispatch
    from repo_insight.mcp.service import RepoInsightService
    from repo_insight.observe import observe

    home = go_app.parent / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))  # Windows reads the home folder from here
    monkeypatch.setenv("APPDATA", f"{home}/AppData/Roaming")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    _git(go_app, "init", "-q")
    _git(go_app, "add", "-A")
    _git(go_app, "-c", "user.email=t@example.com", "-c", "user.name=T", "commit", "-qm", "base")

    # init: the map, no agents, no embeddings
    assert run_init(go_app, yes=True, agents="", say=lambda m: None) == 0

    # observe through coverage: running one subpackage at a time keeps both packages' coverage
    with GraphStore.open(go_app) as store:
        r1 = observe(store, ["go", "test", "./internal/store"], cwd=go_app)
        r2 = observe(store, ["go", "test", "./internal/service"], cwd=go_app)
        assert r1.returncode == 0 and r2.returncode == 0 and r2.merged
        seen = {(src, dst) for src, dst, _ in store.observed_calls()}
    assert ("internal.store.memory_test.TestSaveThenFind", "internal.store.memory.MemRepo.Find") in seen
    assert ("internal.service.service_test.TestPromote", "internal.service.service.Service.Promote") in seen

    # test --diff: a change to Save selects the tests that ran it, and --run runs them
    path = go_app / "internal/store/memory.go"
    path.write_text(path.read_text(encoding="utf-8").replace("r.users[u.ID] = u", "r.users[u.ID+\" \"] = u // bug"), encoding="utf-8")
    capsys.readouterr()
    assert main(["-C", str(go_app), "test", "--diff"]) == 0
    selected = capsys.readouterr().out.split()
    assert set(selected) == {"./internal/store:TestSaveThenFind", "./internal/service:TestPromote"}, selected
    assert main(["-C", str(go_app), "test", "--diff", "--run"]) == 1        # the bug fails them

    # trace_bug traces the failing command: what only the failing tests ran comes first
    service = RepoInsightService(go_app)
    try:
        text = dispatch("trace_bug", {"issue_text": "a saved user cannot be found again",
                                               "failing_test_cmd": "go test ./internal/..."}, service)
    finally:
        service.store.close()
    assert text.startswith("trace: 4 tests ran, 2 failed"), text
    first = next(line for line in text.splitlines() if line.startswith("1. "))
    assert first.startswith("1. [ran] | internal.store.memory.MemRepo.Save |"), text
    assert first.endswith("| ./internal/store:TestSaveThenFind") or first.endswith("| ./internal/service:TestPromote"), text


def test_an_incremental_index_matches_a_fresh_one_when_an_interface_grows(tmp_path, monkeypatch):
    """Satisfaction is worked out across the module: when Repo gains a method no struct has,
    the structs in files that did not change must stop implementing it, as a fresh build says."""
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
    monkeypatch.setenv("REPO_INSIGHT_DATA_DIR", str(tmp_path / "maps"))
    trees = [tmp_path / "incremental", tmp_path / "fresh"]
    for root in trees:
        shutil.copytree(FIXTURE, root)
    with GraphStore.open(trees[0]) as store:
        index_repository(trees[0], store)
    for root in trees:
        path = root / "internal/store/repo.go"
        path.write_text(path.read_text(encoding="utf-8").replace("Save(u *model.User) error", "Save(u *model.User) error\n\tClose() error"), encoding="utf-8")
    snapshots = []
    for root in trees:
        with GraphStore.open(root) as store:
            index_repository(root, store)
            snapshots.append({(r["src"], r["kind"], r["dst"]) for r in store.conn.execute(
                "SELECT src, kind, dst FROM edges")})
    assert snapshots[0] == snapshots[1]
    assert ("internal.store.memory.MemRepo", "INHERITS", "internal.store.repo.Repo") not in snapshots[0]


@pytest.mark.skipif(sys.platform == "win32", reason="a shell-script stand-in for go")
def test_go_runs_share_one_deadline_and_strip_secrets_only_when_asked(tmp_path, monkeypatch):
    """Each test's coverage run used to get the whole timeout. Keys reach go only from
    the CLI (the user's own environment), never from trace_bug (child_env)."""
    import time

    from repo_insight.languages.go import run_go_tests
    from repo_insight.paths import child_env
    seen = tmp_path / "env.txt"
    fake = tmp_path / "bin" / "go"
    fake.parent.mkdir()
    events = "\n".join(json.dumps({"Action": "pass", "Package": "m/p", "Test": f"Test{i}"})
                       for i in range(5))
    fake.write_text("#!/bin/sh\n"
                    f"env > {seen}\n"
                    'case "$*" in *-json*) cat <<"EOF2"\n' + events + "\nEOF2\n;;\n"
                    "*) sleep 1;; esac\n", encoding="utf-8")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("GITHUB_TOKEN", "leak")
    began = time.monotonic()
    _, tests, _ = run_go_tests(["go", "test", "./..."], tmp_path, timeout=1.5, env=child_env())
    assert time.monotonic() - began < 4                   # not 5 tests x 1.5 s
    assert 1 <= len(tests) < 5
    assert "GITHUB_TOKEN" not in seen.read_text(encoding="utf-8")
    run_go_tests(["go", "test", "./..."], tmp_path, timeout=0.2)      # as the CLI runs it
    assert "GITHUB_TOKEN=leak" in seen.read_text(encoding="utf-8")
