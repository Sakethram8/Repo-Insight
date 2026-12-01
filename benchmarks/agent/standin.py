#!/usr/bin/env python3
# benchmarks/agent/standin.py
"""A stand-in for a coding agent: no model, no cost, the same interface.

It takes Claude Code's headless flags, reads the prompt on stdin and writes a
stream-json transcript, so the harness can be proved end to end for nothing.
It also gives a free retrieval baseline: with the map it asks `search_code` for
the terms in the issue; without it, it searches the files for the same terms.
That says whether the map's search surfaces the right files from issue text. It
says nothing about agents: a real agent reads, reasons and follows calls.

Run as a script (the harness starts it in the checkout), so no package imports.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from pathlib import Path

MAX_QUERIES = 6
SKIP_DIRS = {".git", ".repo-insight", "node_modules", "__pycache__", ".tox", "build", "dist"}
_STOP = set("""a an and are as at be been but by can could did do does for from had has have how i if in
into is it its may might must not of on or our should so than that the their them then there these
this to was we were what when where which while who will with would you your issue bug error problem
expected actual behavior behaviour description example following using use used work works working
version python code output result results file files line test tests run running return returns true
false none self def class import""".split())
_CODE = re.compile(r"`([^`\n]{2,80})`")
_IDENT = re.compile(r"\b(?:[A-Za-z_][A-Za-z0-9_]*\.)*[A-Za-z_][A-Za-z0-9_]*\b")


def search_terms(issue: str) -> list[str]:
    """Identifiers worth searching for, most telling first: quoted code, then
    dotted, snake_case and CamelCase names, then whatever plain words recur."""
    scores: dict[str, float] = {}
    quoted = {m for chunk in _CODE.findall(issue) for m in _IDENT.findall(chunk)}
    for position, word in enumerate(_IDENT.findall(issue)):
        bare = word.strip("_")
        if len(bare) < 3 or word.lower() in _STOP or bare.isdigit():
            continue
        shape = 3.0 if "." in word else 2.5 if "_" in bare else 2.0 if re.search(r"[a-z][A-Z]", word) else 0.6
        shape += 1.5 if word in quoted else 0.0
        scores[word] = scores.get(word, 0.0) + shape + (0.5 if position < 25 else 0.0)
    return [word for word, _ in sorted(scores.items(), key=lambda item: -item[1])]


def queries(issue: str) -> list[str]:
    title = issue.strip().splitlines()[0][:160] if issue.strip() else ""
    terms = search_terms(issue)
    batches = [" ".join(terms[i:i + 4]) for i in range(0, min(len(terms), 4 * (MAX_QUERIES - 1)), 4)]
    return [q for q in [title, *batches] if q.strip()][:MAX_QUERIES]


def is_test(path: str) -> bool:
    parts = Path(path).parts
    return any(p in ("tests", "test", "testing") for p in parts) or Path(path).name.startswith(("test_", "conftest"))


class Transcript:
    def __init__(self) -> None:
        self.calls = 0

    def emit(self, event: dict) -> None:
        sys.stdout.write(json.dumps(event) + "\n")
        sys.stdout.flush()

    def call(self, name: str, arguments: dict, result: str) -> None:
        self.calls += 1
        call_id = f"standin_{self.calls}"
        self.emit({"type": "assistant", "message": {"role": "assistant", "content": [
            {"type": "tool_use", "id": call_id, "name": name, "input": arguments}]}})
        self.emit({"type": "user", "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": call_id, "content": result[:20000]}]}})


def rank(per_query: list[list[str]], limit: int) -> list[str]:
    """Reciprocal-rank fusion of the files each query surfaced."""
    fused: dict[str, float] = {}
    for files in per_query:
        for position, path in enumerate(dict.fromkeys(files)):
            fused[path] = fused.get(path, 0.0) + 1.0 / (10 + position)
    return [path for path, _ in sorted(fused.items(), key=lambda item: -item[1])][:limit]


async def with_map(server: dict, issue: str, log: Transcript, budget: int) -> tuple[list[str], list[str]]:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    # It measures search_code, one of 0.5's tools, which the server offers on request.
    args = list(server.get("args", []))
    if "--legacy-tools" not in args:
        args.append("--legacy-tools")
    params = StdioServerParameters(command=server["command"], args=args,
                                   env={**os.environ, **server.get("env", {})})
    per_query, functions = [], []
    async with stdio_client(params) as (reader, writer):
        async with ClientSession(reader, writer) as session:
            await session.initialize()
            for query in queries(issue)[:budget]:
                arguments = {"query": query, "limit": 10}
                reply = await session.call_tool("search_code", arguments)
                text = "".join(getattr(part, "text", "") for part in reply.content)
                log.call("mcp__repo-insight__search_code", arguments, text)
                try:
                    hits = json.loads(text).get("results", [])
                except ValueError:
                    hits = []
                per_query.append([hit["file"].rsplit(":", 1)[0] for hit in hits if hit.get("file")])
                functions.extend(f"{hit['file'].rsplit(':', 1)[0]}::{hit['fqn'].rsplit(':', 1)[-1]}"
                                 for hit in hits[:2] if hit.get("kind") == "function" and hit.get("file"))
    return rank(per_query, 5), functions[:5]


def without_map(root: Path, issue: str, log: Transcript, budget: int) -> tuple[list[str], list[str]]:
    sources: dict[str, str] = {}
    for folder, names, files in os.walk(root):
        names[:] = [n for n in names if n not in SKIP_DIRS]
        for name in files:
            relative = os.path.relpath(os.path.join(folder, name), root).replace(os.sep, "/")
            if name.endswith((".py", ".js", ".ts", ".tsx", ".jsx")) and not is_test(relative):
                try:
                    sources[relative] = Path(folder, name).read_text(encoding="utf-8", errors="replace")
                except OSError:
                    pass
    per_query = []
    for query in queries(issue)[:budget]:
        words = [w.rsplit(".", 1)[-1] for w in query.split() if len(w) > 2 and w.lower() not in _STOP]
        patterns = [re.compile(rf"\b{re.escape(w)}\b") for w in words]
        scored = []
        for path, text in sources.items():
            counts = [len(p.findall(text)) for p in patterns]
            matched = sum(1 for c in counts if c)
            if matched:
                scored.append((matched, sum(counts) / (1 + len(text) / 4000), path))
        scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
        files = [path for _, _, path in scored[:10]]
        log.call("Grep", {"pattern": "|".join(words), "output_mode": "files_with_matches"}, "\n".join(files))
        per_query.append(files)
    return rank(per_query, 5), []


def main() -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--mcp-config")
    parser.add_argument("--max-turns", type=int, default=40)
    parser.add_argument("--model", default="standin")
    parser.add_argument("--tools", default="")
    parser.add_argument("--version", action="store_true")
    arguments, _ = parser.parse_known_args()
    if arguments.version:
        print("standin 1 (no model)")
        return 0

    prompt = sys.stdin.read()
    found = re.search(r"<issue>\n?(.*?)</issue>", prompt, re.S)
    issue = (found.group(1) if found else prompt).strip()
    servers = {}
    if arguments.mcp_config:
        servers = json.loads(Path(arguments.mcp_config).read_text(encoding="utf-8")).get("mcpServers", {})
    server = servers.get("repo-insight")

    log = Transcript()
    tools = ["Read", "Grep", "Glob"] + (["mcp__repo-insight__search_code"] if server else [])
    log.emit({"type": "system", "subtype": "init", "model": "standin", "tools": tools,
              "mcp_servers": [{"name": name, "status": "connected"} for name in servers]})
    budget = max(1, arguments.max_turns - 1)
    if server:
        files, functions = asyncio.run(with_map(server, issue, log, budget))
    else:
        files, functions = without_map(Path.cwd(), issue, log, budget)

    answer = "Most likely places:\n\n```json\n" + json.dumps({"files": files, "functions": functions}) + "\n```"
    if "Edit" in arguments.tools.split(",") and files:
        # End to end: a stand-in "fix", so the patch, reset and evaluation steps are exercised.
        target = Path.cwd() / files[0]
        log.call("Edit", {"file_path": str(target)}, "edited")
        target.write_text(target.read_text(encoding="utf-8") + "\n# looked at by the stand-in agent\n", encoding="utf-8")
        answer = f"Edited {files[0]}."
    log.emit({"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": answer}]}})
    log.emit({"type": "result", "subtype": "success", "is_error": False, "num_turns": log.calls + 1,
              "total_cost_usd": 0.0, "result": answer, "permission_denials": [],
              "usage": {"input_tokens": 0, "output_tokens": 0,
                        "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}})
    return 0


if __name__ == "__main__":
    sys.exit(main())
