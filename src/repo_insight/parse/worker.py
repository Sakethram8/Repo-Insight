"""A parse worker: `python -m repo_insight.parse.worker <repo root>`.

Reads a pickled list of (relative path, absolute path) on stdin and writes one
length-prefixed pickle per file to stdout: (relative path, ParsedFile or None, error).

A plain subprocess rather than multiprocessing: spawn and forkserver re-import the
caller's main module in every worker, which re-runs any script without a
`__name__` guard, and would start another MCP server inside each worker (the
server's `__main__` calls `main()`). Fork avoids that but is unsafe in the threaded
server. A subprocess imports nothing of its parent.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path


def main() -> int:
    from ..indexer import _parse_one

    root = Path(sys.argv[1])
    jobs = pickle.load(sys.stdin.buffer)
    out = sys.stdout.buffer
    for rel, path in jobs:
        data = pickle.dumps(_parse_one((rel, Path(path), root)), protocol=pickle.HIGHEST_PROTOCOL)
        out.write(len(data).to_bytes(8, "little"))
        out.write(data)
    out.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
