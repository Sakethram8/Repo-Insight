# languages/python.py
"""Python: tree-sitter-python, imports remapped to package-relative modules, cProfile."""
from __future__ import annotations

import glob
import os
import pstats
from collections import defaultdict
from pathlib import Path
from typing import Optional

from ..model import ParsedFile
from .base import Pairs, repo_relative

_HOOK = '''\
# Written by repo-insight observe: profile this process, write the call table on exit.
import atexit, cProfile, os, signal, sys
from multiprocessing import util

_out = os.environ.get("REPO_INSIGHT_OBSERVE_DIR")
if _out:
    _prof = cProfile.Profile()

    def _dump(_prof=_prof, _out=_out):
        try:
            _prof.disable()
            _prof.dump_stats(os.path.join(_out, "prof.%d" % os.getpid()))
        except Exception:
            pass

    def _on_term(signum, frame, _dump=_dump):
        # Pool.terminate() and test-runner timeouts end workers with SIGTERM, which
        # skips exit handlers: write the table, then end as SIGTERM would have.
        _dump()
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        os.kill(os.getpid(), signal.SIGTERM)

    def _in_worker(_p):
        # A multiprocessing worker clears the exit handlers it inherited: give it its own.
        util.Finalize(None, _dump, exitpriority=100)
        if signal.getsignal(signal.SIGTERM) in (signal.SIG_DFL, None):
            signal.signal(signal.SIGTERM, _on_term)

    atexit.register(_dump)
    util.Finalize(None, _dump, exitpriority=100)
    util.register_after_fork(_prof, _in_worker)

    if sys.version_info < (3, 12):
        # Before 3.12 a profiler sees only the thread that enabled it (3.12's is built
        # on sys.monitoring and sees them all): give every new thread its own.
        import itertools, marshal, threading
        _live = {}
        _serial = itertools.count()         # thread idents are reused once a thread ends

        def _write_thread(prof, key, _out=_out):
            try:
                prof.snapshot_stats()
                with open(os.path.join(_out, "prof.%d.t%d" % (os.getpid(), key)), "wb") as handle:
                    marshal.dump(prof.stats, handle)
            except Exception:
                pass

        def _run(self, _original=threading.Thread.run):
            prof = cProfile.Profile()
            key = next(_serial)
            _live[key] = prof
            prof.enable()
            try:
                _original(self)
            finally:
                prof.disable()
                _live.pop(key, None)
                _write_thread(prof, key)

        def _dump_live():
            for key, prof in list(_live.items()):      # threads still running at exit
                _write_thread(prof, key)

        threading.Thread.run = _run
        atexit.register(_dump_live)
    _prof.enable()

# Chain to any sitecustomize this one shadows.
_here = os.path.dirname(os.path.abspath(__file__))
import importlib.machinery, importlib.util
_spec = importlib.machinery.PathFinder.find_spec(
    "sitecustomize", [p for p in sys.path if os.path.abspath(p or ".") != _here])
if _spec is not None and _spec.loader is not None:
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
'''


class PythonRecorder:
    """Every Python process the command starts (forked workers too) runs cProfile from a
    `sitecustomize` placed first on PYTHONPATH, and writes its caller → callee table on exit."""
    name = "python"

    def prepare(self, hook_dir: Path, out_dir: Path, env: dict[str, str]) -> None:
        (hook_dir / "sitecustomize.py").write_text(_HOOK, encoding="utf-8")
        env["PYTHONPATH"] = os.pathsep.join([str(hook_dir)] + [p for p in [env.get("PYTHONPATH")] if p])
        env["REPO_INSIGHT_OBSERVE_DIR"] = str(out_dir)

    def pairs(self, out_dir: Path, repo_root: Path) -> tuple[Pairs, int]:
        profiles = sorted(glob.glob(str(out_dir / "prof.*")))
        relative = repo_relative(repo_root)
        pairs: Pairs = defaultdict(int)
        for path in profiles:
            try:
                stats = pstats.Stats(path).stats
            except Exception:
                continue
            for callee, (_, _, _, _, callers) in stats.items():
                callee_file = relative(callee[0])
                if callee_file is None:
                    continue
                for caller, (_, ncalls, _, _) in callers.items():
                    caller_file = relative(caller[0])
                    if caller_file is not None:
                        pairs[((caller_file, caller[1], caller[2]),
                               (callee_file, callee[1], callee[2]))] += ncalls
        return pairs, len({Path(p).name.split(".")[1] for p in profiles})


class PythonAdapter:
    name = "python"
    extensions = (".py", ".pyi")
    supports_runtime_trace = True            # observe, and trace's per-test spectra

    def grammar(self, extension: str):
        from ..parse.python import PY_LANGUAGE
        return PY_LANGUAGE

    def parse_file(self, path, content: bytes, parser=None) -> ParsedFile:
        from ..parse.python import parse_python
        return parse_python(content, str(path), parser or _parser(self.grammar(".py")))

    def resolve_imports(self, files: list[ParsedFile], module_map: dict[str, str], repo_root: Path) -> None:
        from ..resolve import remap_python_imports
        remap_python_imports(files, module_map, repo_root)

    def also_reread(self, store, parsed: list[ParsedFile], touched: set[str], current,
                    module_map: dict[str, str]) -> set[str]:
        """Unchanged files whose imports mean something else now that a Python file was
        added or removed, so an update and a fresh build agree."""
        from ..resolve import ImportNames
        stored = {row["path"]: row["module_fqn"] for row in store.conn.execute("SELECT path, module_fqn FROM files")}
        if not any(path.endswith(self.extensions) for path in stored.keys() ^ set(current)):
            return set()
        names = sorted(ImportNames(module_map, store.repo_root).changed_since(ImportNames(stored, store.repo_root)))
        found: set[str] = set()
        for start in range(0, len(names), 400):
            chunk = names[start:start + 400]
            found |= {row["file_path"] for row in store.conn.execute(
                "SELECT DISTINCT file_path FROM edges WHERE kind = 'IMPORTS' AND file_path IS NOT NULL "
                f"AND dst IN ({','.join('?' * len(chunk))})", chunk)}
        return {path for path in found if path.endswith(self.extensions)}

    def recorder(self) -> Optional[PythonRecorder]:
        return PythonRecorder()


def _parser(language):
    from tree_sitter import Parser
    return Parser(language)
