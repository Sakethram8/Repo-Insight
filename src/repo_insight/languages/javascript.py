# languages/javascript.py
"""JavaScript and TypeScript: tree-sitter grammars, tsconfig/workspace import aliases,
and Node's sampling profiler.

TypeScript run through Node (compiled by tsc, or loaded by tsx / ts-node, or with Node's
own type stripping) is recorded as the JavaScript that ran. The recorder turns on
`--enable-source-maps`, and at exit asks Node for each sampled function's source map
(`module.findSourceMap`), so a frame in `dist/service.js` is stored as the line of
`src/service.ts` it came from. Files whose maps Node did not load are mapped here,
from the `.map` file or inline map the compiled file names.
"""
from __future__ import annotations

import glob
import json
from collections import defaultdict
from pathlib import Path
from typing import Optional

from ..model import ParsedFile
from .base import Key, Pairs, repo_relative
from .sourcemap import SourceMaps

_NODE_HOOK = r"""// Written by repo-insight observe: sample this process's calls, write them on exit.
const dir = process.env.REPO_INSIGHT_OBSERVE_NODE_DIR;
if (dir) {
  try {
    const inspector = require("node:inspector");
    const fs = require("node:fs");
    const path = require("node:path");
    const url = require("node:url");
    let findSourceMap = null;
    try { findSourceMap = require("node:module").findSourceMap; } catch (e) {}
    const session = new inspector.Session();
    session.connect();
    session.post("Profiler.enable");
    session.post("Profiler.setSamplingInterval", { interval: 50 });
    session.post("Profiler.start");
    // A frame in compiled code → the source it came from, when Node holds its map.
    const original = (frame) => {
      if (!findSourceMap || !frame.url) return;
      try {
        const file = frame.url.startsWith("file:") ? url.fileURLToPath(frame.url) : frame.url;
        const map = findSourceMap(file);
        if (!map) return;
        const entry = map.findEntry(frame.lineNumber, frame.columnNumber);
        if (!entry || !entry.originalSource) return;
        frame.url = entry.originalSource;
        frame.lineNumber = entry.originalLine;
        frame.columnNumber = entry.originalColumn;
        frame.mapped = true;
      } catch (e) {}
    };
    process.on("exit", () => {
      // An in-process session answers synchronously, so this runs before exit.
      session.post("Profiler.stop", (error, result) => {
        if (!error && result && result.profile) {
          for (const node of result.profile.nodes || []) original(node.callFrame || {});
          fs.writeFileSync(path.join(dir, `${process.pid}.cpuprofile`), JSON.stringify(result.profile));
        }
      });
    });
  } catch (error) {
    // Profiling must never stop the program.
  }
}
"""


class NodeRecorder:
    """Every Node process the command starts preloads a script (NODE_OPTIONS --require;
    --cpu-prof itself is not allowed there) that samples calls every 50 us and writes
    the call tree on exit. Every pair in it ran; calls shorter than the interval can be
    missed, and worker threads are not sampled."""
    name = "node"

    def prepare(self, hook_dir: Path, out_dir: Path, env: dict[str, str]) -> None:
        node_dir = out_dir / "node"
        node_dir.mkdir(exist_ok=True)
        (hook_dir / "ri-observe.cjs").write_text(_NODE_HOOK, encoding="utf-8")
        env["REPO_INSIGHT_OBSERVE_NODE_DIR"] = str(node_dir)
        options = [env.get("NODE_OPTIONS"), "--require", json.dumps(str(hook_dir / "ri-observe.cjs"))]
        if "--enable-source-maps" not in (env.get("NODE_OPTIONS") or ""):
            options.append("--enable-source-maps")
        env["NODE_OPTIONS"] = " ".join(filter(None, options))

    def pairs(self, out_dir: Path, repo_root: Path) -> tuple[Pairs, int]:
        profiles = sorted(glob.glob(str(out_dir / "node" / "*.cpuprofile")))
        return node_pairs(profiles, repo_root), len(profiles)


def node_pairs(profiles: list[str], repo_root: Path) -> Pairs:
    """Caller -> callee from Node CPU profiles: each node of the sampled call tree is a
    function (file URL, 0-based first line, name) under its caller."""
    from urllib.parse import urlparse
    from urllib.request import url2pathname
    relative = repo_relative(repo_root)
    maps = SourceMaps()
    pairs: Pairs = defaultdict(int)

    def key(frame: dict) -> Optional[Key]:
        url = frame.get("url") or ""
        path = url2pathname(urlparse(url).path) if url.startswith("file:") else url   # file:///C:/x too
        line = int(frame.get("lineNumber", -1))
        if not frame.get("mapped") and path.endswith((".js", ".cjs", ".mjs")):
            found = maps.original(path, line, int(frame.get("columnNumber", 0)))
            if found is not None:
                path, line = found
        rel = relative(path)
        if rel is None or "node_modules" in rel.split("/"):
            return None
        return (rel, line + 1, frame.get("functionName") or "<anonymous>")

    for path in profiles:
        try:
            nodes = json.loads(Path(path).read_text(encoding="utf-8")).get("nodes", [])
        except (OSError, ValueError):
            continue
        by_id = {node["id"]: node for node in nodes}
        for node in nodes:
            caller = key(node.get("callFrame", {}))
            if caller is None:
                continue
            for child_id in node.get("children", []):
                child = by_id.get(child_id)
                callee = key(child.get("callFrame", {})) if child else None
                if callee is not None and callee != caller:
                    pairs[(caller, callee)] += 1
    return pairs


class JavaScriptAdapter:
    name = "javascript"
    extensions = (".js", ".jsx", ".mjs", ".cjs")
    supports_runtime_trace = False           # observe yes (sampled); trace's per-test spectra no

    def grammar(self, extension: str):
        try:
            import tree_sitter_javascript as grammar
        except ImportError:                  # the optional `js` extra
            return None
        from tree_sitter import Language
        return Language(grammar.language())

    def parse_file(self, path, content: bytes, parser=None) -> ParsedFile:
        from ..parse.javascript import parse_javascript
        if parser is None:
            from tree_sitter import Parser
            parser = Parser(self.grammar(Path(str(path)).suffix))
        return parse_javascript(content, str(path), parser, self.name)

    def resolve_imports(self, files: list[ParsedFile], module_map: dict[str, str], repo_root: Path) -> None:
        resolve_js_family(files, module_map, repo_root)

    def recorder(self) -> NodeRecorder:
        return NodeRecorder()


class TypeScriptAdapter(JavaScriptAdapter):
    """.ts with the typescript grammar, .tsx with the tsx grammar. Interfaces, enums and
    type aliases are kept as classes that say what they are; `implements` counts as a
    base, so a call through an interface reaches the classes implementing it."""
    name = "typescript"
    extensions = (".ts", ".tsx")

    def grammar(self, extension: str):
        try:
            import tree_sitter_typescript as grammar
        except ImportError:
            return None
        from tree_sitter import Language
        return Language(grammar.language_tsx() if extension == ".tsx" else grammar.language_typescript())


def resolve_js_family(files: list[ParsedFile], module_map: dict[str, str], repo_root: Path) -> None:
    """JavaScript and TypeScript import each other, so their imports resolve together, with
    the project's tsconfig paths and workspace packages (parse/js_aliases.py)."""
    from ..parse.js_aliases import ProjectAliases
    from ..resolve import resolve_js_imports
    sources = [path for path in module_map if path.endswith((".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"))]
    resolve_js_imports(files, module_map, ProjectAliases(repo_root, sources))
