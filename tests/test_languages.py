"""Phase 3 of 0.7: languages behind adapters; TypeScript's own declarations; Node
frames mapped back to TypeScript through source maps."""
from __future__ import annotations

import base64
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from repo_insight.indexer import index_repository
from repo_insight.languages import JavaScriptAdapter, LanguageRegistry, PythonAdapter, TypeScriptAdapter, registry
from repo_insight.languages.base import LanguageAdapter
from repo_insight.languages.javascript import node_pairs
from repo_insight.languages.sourcemap import SourceMap, decode_vlq
from repo_insight.parse import language_of, parse_source
from repo_insight.store import GraphStore

FIXTURE = Path(__file__).parent / "fixtures" / "ts_app"


# -- the registry ---------------------------------------------------------------------


def test_every_language_is_an_adapter():
    names = [a.name for a in registry.adapters]
    assert names == ["python", "javascript", "typescript", "go", "c", "cpp", "java", "csharp", "rust", "php", "ruby", "kotlin", "swift"]
    assert all(isinstance(a, LanguageAdapter) for a in registry.adapters)
    assert registry.for_path("a/b.tsx").name == "typescript" and language_of("x.mjs") == "javascript"
    assert registry.for_path("README.md") is None
    assert [r.name for r in registry.recorders()] == ["python", "node"]    # TS shares Node's; Go runs per test


def test_a_language_is_added_by_registering_one_adapter():
    class Toy(PythonAdapter):
        name = "toy"
        extensions = (".toy",)
    mine = LanguageRegistry([PythonAdapter(), Toy()])
    assert mine.for_path("a.toy").name == "toy" and ".toy" in mine.extensions()


def test_a_missing_grammar_leaves_its_extensions_out():
    class Absent(TypeScriptAdapter):
        def grammar(self, extension):
            return None
    mine = LanguageRegistry([PythonAdapter(), JavaScriptAdapter(), Absent()])
    assert mine.for_path("a.ts") is None and ".ts" not in mine.extensions()
    assert mine.missing_extensions() == {".ts": "typescript", ".tsx": "typescript"}


def test_indexing_reports_files_skipped_when_a_grammar_is_missing(tmp_path, monkeypatch, capsys):
    from repo_insight.cli import main

    monkeypatch.setenv("REPO_INSIGHT_DATA_DIR", str(tmp_path / "maps"))
    repo = tmp_path / "poly"
    repo.mkdir()
    (repo / "app.py").write_text("def ok():\n    return 1\n", encoding="utf-8")
    (repo / "ui.ts").write_text("export function run() {}\n", encoding="utf-8")
    (repo / "View.tsx").write_text("export const View = () => null\n", encoding="utf-8")

    class Absent(TypeScriptAdapter):
        def grammar(self, extension):
            return None

    mine = LanguageRegistry([PythonAdapter(), JavaScriptAdapter(), Absent()])
    monkeypatch.setattr("repo_insight.parse._registry", lambda: mine)
    assert main(["index", str(repo), "--no-embed"]) == 0
    out = capsys.readouterr().out
    assert "2 typescript files skipped" in out


# -- TypeScript's own declarations -----------------------------------------------------

TS = b"""
export interface Repo extends Store<User> { find(id: string): User; save(u: User): void }
export type UserId = string;
export enum Color { Red, Green }
export abstract class Base<T> { abstract run(): T; helper() { return 1 } }
export class PgRepo extends Base<number> implements Repo, ns.Other<X> {
  find(id: string): User { return this.load(id) }
  load(id: string): User { return null as any }
  save(u: User) {}
  run() { return 2 }
}
"""


def test_typescript_declarations():
    parsed = parse_source(TS, "src/repo.ts")
    classes = {c.qualname: (c.bases, c.decorators) for c in parsed.classes}
    assert classes == {
        "Repo": (["Store"], ["interface"]), "UserId": ([], ["type"]), "Color": ([], ["enum"]),
        "Base": ([], ["abstract"]), "PgRepo": (["Base", "Repo", "ns.Other"], []),
    }
    functions = {f.qualname for f in parsed.functions}
    assert {"Repo.find", "Repo.save", "Base.run", "Base.helper"} <= functions   # signatures too
    assert "helper" not in functions                     # an abstract class's method stays in it
    assert set(parsed.exports) >= {"Repo", "UserId", "Color", "Base", "PgRepo"}


def test_tsx_uses_the_tsx_grammar():
    parsed = parse_source(b"export function App() { return <div onClick={() => go()}>hi</div> }\n",
                          "src/App.tsx")
    assert [f.qualname for f in parsed.functions][0] == "App" and parsed.parse_error is None


@pytest.fixture
def ts_app(tmp_path, monkeypatch):
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
    monkeypatch.setenv("REPO_INSIGHT_DATA_DIR", str(tmp_path / "maps"))
    root = tmp_path / "ts_app"
    shutil.copytree(FIXTURE, root, ignore=shutil.ignore_patterns("node_modules"))
    store = GraphStore.open(root)
    index_repository(root, store)
    yield root, store
    store.close()


def edges(store, kind):
    return {(r["src"], r["dst"]) for r in store.conn.execute(
        "SELECT src, dst FROM edges WHERE kind = ? AND external = 0", (kind,))}


def test_a_typescript_project_maps_with_its_tsconfig_aliases(ts_app):
    _, store = ts_app
    imports = edges(store, "IMPORTS")
    assert ("src.service", "src.model") in imports            # "@/model"
    assert ("src.service", "src.store") in imports            # "@store" → src/store/index.ts
    assert ("src.service", "src.store.repo") in imports       # "@/store/repo"
    kinds = {r["id"]: json.loads(r["decorators"] or "[]") for r in store.conn.execute(
        "SELECT id, decorators FROM nodes WHERE kind = 'class'")}
    assert kinds["src.model.User"] == ["interface"] and kinds["src.model.Role"] == ["enum"]
    assert kinds["src.model.UserId"] == ["type"] and kinds["src.store.repo.BaseRepo"] == ["abstract"]


def test_implements_and_extends_link_calls_through_an_interface(ts_app):
    _, store = ts_app
    assert ("src.store.repo.BaseRepo", "src.store.repo.UserRepo") in edges(store, "INHERITS")
    dispatch = edges(store, "DISPATCHES")
    assert ("src.store.repo.UserRepo.find", "src.store.repo.BaseRepo.find") in dispatch
    assert ("src.store.repo.BaseRepo.find", "src.store.memory.MemoryRepo.find") in dispatch
    calls = edges(store, "CALLS")
    assert ("src.service.promote", "src.store.repo.UserRepo.find") in calls     # through its type
    assert ("src.store.repo.BaseRepo.exists", "src.store.repo.BaseRepo.find") in calls   # this.find()
    assert ("src.service.createService", "src.store.memory.MemoryRepo") in calls


# -- source maps -----------------------------------------------------------------------

_B64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"


def vlq(*values: int) -> str:
    out = ""
    for value in values:
        value = (-value << 1) | 1 if value < 0 else value << 1
        while True:
            digit, value = value & 31, value >> 5
            out += _B64[digit | (32 if value else 0)]
            if not value:
                break
    return out


def test_vlq_round_trip():
    for numbers in ([0], [1, -1, 15, -16, 16, 1000, -123456], [0, 0, 7, 3]):
        assert decode_vlq(vlq(*numbers)) == numbers


def test_a_compiled_frame_maps_back_to_its_typescript_line(tmp_path):
    # dist/service.js line 3 (0-based 2) came from src/service.ts line 6 (0-based 5); line 5 from 12.
    mappings = ";;" + vlq(0, 0, 5, 0) + ";;" + vlq(4, 0, 6, 2)
    smap = {"version": 3, "sources": ["../src/service.ts"], "mappings": mappings}
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "service.js").write_text("a\nb\nfunction promote() {}\nc\n    function create() {}\n"
                                     "//# sourceMappingURL=service.js.map\n", encoding="utf-8")
    (dist / "service.js.map").write_text(json.dumps(smap), encoding="utf-8")
    found = SourceMap(smap, dist).original(2, 0)
    assert found == (str(tmp_path / "src" / "service.ts"), 5)
    assert SourceMap(smap, dist).original(4, 4) == (str(tmp_path / "src" / "service.ts"), 11)
    # inline maps work too, and a Node profile's frames land on the .ts lines
    inline = base64.b64encode(json.dumps(smap).encode()).decode()
    (dist / "inline.js").write_text("a\nb\nfunction promote() {}\n"
                                    f"//# sourceMappingURL=data:application/json;base64,{inline}\n", encoding="utf-8")
    profile = {"nodes": [
        {"id": 1, "callFrame": {"url": (dist / "inline.js").as_uri(), "lineNumber": -1, "functionName": ""},
         "children": [2]},
        {"id": 2, "callFrame": {"url": (dist / "inline.js").as_uri(), "lineNumber": 2, "columnNumber": 0,
                                "functionName": "caller"}, "children": [3]},
        {"id": 3, "callFrame": {"url": (dist / "service.js").as_uri(), "lineNumber": 4, "columnNumber": 4,
                                "functionName": "create"}, "children": []}]}
    (tmp_path / "p.cpuprofile").write_text(json.dumps(profile), encoding="utf-8")
    pairs = node_pairs([str(tmp_path / "p.cpuprofile")], tmp_path)
    assert (("src/service.ts", 6, "caller"), ("src/service.ts", 12, "create")) in pairs


def test_frames_node_already_mapped_are_kept(tmp_path):
    repo = tmp_path / "repo"
    frame = {"url": str(repo / "src" / "a.ts"), "lineNumber": 9, "functionName": "f", "mapped": True}
    profile = {"nodes": [{"id": 1, "callFrame": frame, "children": [2]},
                         {"id": 2, "callFrame": {**frame, "lineNumber": 19, "functionName": "g"},
                          "children": []}]}
    (tmp_path / "p.cpuprofile").write_text(json.dumps(profile), encoding="utf-8")
    pairs = node_pairs([str(tmp_path / "p.cpuprofile")], repo)
    assert (("src/a.ts", 10, "f"), ("src/a.ts", 20, "g")) in pairs


# -- Node running TypeScript, recorded (needs node, and `npm ci` in the fixture) -------

def _node_ready() -> bool:
    return shutil.which("node") is not None and (FIXTURE / "node_modules" / ".bin" / "tsx").exists()


@pytest.mark.skipif(not _node_ready(), reason="needs node on PATH and `npm ci` in tests/fixtures/ts_app")
def test_observe_records_typescript_calls_on_their_ts_lines(ts_app):
    """tsx compiles each file in memory; the recorder asks Node for its source map, so the
    calls land on the .ts functions, and a test's unnamed callback on its test file."""
    from repo_insight.observe import observe
    root, store = ts_app
    (root / "node_modules").symlink_to(FIXTURE / "node_modules")
    report = observe(store, ["npm", "test", "-s"], cwd=root)
    assert report.returncode == 0, report.notes
    seen = {(r["src"], r["dst"]) for r in store.conn.execute("SELECT src, dst FROM observed_calls")}
    # Statically promote() only reaches the interface; running, it reaches the class.
    assert ("src.service.promote", "src.store.memory.MemoryRepo.find") in seen, seen
    assert ("test.service.test", "src.service.promote") in seen, seen
