"""A pass-through in front of a self-hosted model server that keeps Claude Code's
mid-conversation system messages.

Claude Code sends part of its context (the working directory, and the instructions MCP
servers provide, Repo-Insight's among them) as `"role": "system"` messages inside
`messages`. Anthropic's API reads them; Ollama's Anthropic-format endpoint drops them
without a word, so a model behind it never learns what the map is for. This adapter
moves their text to the end of the top-level `system` prompt and forwards everything
else untouched, streamed replies included.

    python -m benchmarks.agent.adapter --upstream http://localhost:11434 --port 11500

then point Claude Code (or `run --base-url`) at http://localhost:11500.
"""
from __future__ import annotations

import argparse
import http.server
import json
import sys
import urllib.error
import urllib.request

_HOP_BY_HOP = {"host", "content-length", "connection", "transfer-encoding", "keep-alive",
               "accept-encoding"}


def _blocks(content) -> list[dict]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    return [block for block in content or [] if isinstance(block, dict)]


def fold_system_messages(body: dict) -> dict:
    """*body* with every system-role message's text appended to the top-level system
    prompt, and the user and assistant messages left either side of it rejoined so
    the roles still alternate."""
    messages = body.get("messages")
    if not isinstance(messages, list) or not any(
            isinstance(m, dict) and m.get("role") == "system" for m in messages):
        return body
    moved: list[dict] = []
    kept: list[dict] = []
    for message in messages:
        if isinstance(message, dict) and message.get("role") == "system":
            moved += [b for b in _blocks(message.get("content")) if b.get("type") == "text"]
        elif kept and kept[-1].get("role") == message.get("role"):
            kept[-1] = {**kept[-1], "content": _blocks(kept[-1].get("content"))
                        + _blocks(message.get("content"))}
        else:
            kept.append(message)
    system = _blocks(body.get("system"))
    return {**body, "system": system + [{"type": "text", "text": b["text"]} for b in moved],
            "messages": kept}


def handler(upstream: str) -> type[http.server.BaseHTTPRequestHandler]:
    upstream = upstream.rstrip("/")

    class Adapter(http.server.BaseHTTPRequestHandler):
        # HTTP/1.0: the reply ends when the connection closes, so a stream can be
        # passed on chunk by chunk without knowing its length.
        protocol_version = "HTTP/1.0"

        def _forward(self) -> None:
            length = int(self.headers.get("content-length") or 0)
            body = self.rfile.read(length) if length else None
            if body and self.path.split("?")[0].endswith("/v1/messages"):
                try:
                    body = json.dumps(fold_system_messages(json.loads(body))).encode()
                except (ValueError, TypeError):
                    pass   # not JSON we understand: let the server judge it
            request = urllib.request.Request(
                upstream + self.path, data=body, method=self.command,
                headers={k: v for k, v in self.headers.items() if k.lower() not in _HOP_BY_HOP})
            try:
                reply = urllib.request.urlopen(request, timeout=3600)
            except urllib.error.HTTPError as error:
                reply = error
            except (urllib.error.URLError, OSError) as error:
                self.send_error(502, f"upstream unreachable: {error}")
                return
            with reply:
                self.send_response(reply.status)
                for key, value in reply.headers.items():
                    if key.lower() not in _HOP_BY_HOP:
                        self.send_header(key, value)
                self.end_headers()
                while chunk := reply.read1(65536) if hasattr(reply, "read1") else reply.read(65536):
                    self.wfile.write(chunk)
                    self.wfile.flush()

        do_GET = do_POST = do_HEAD = do_PUT = do_DELETE = _forward

        def log_message(self, *args) -> None:
            pass

    return Adapter


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m benchmarks.agent.adapter",
                                     description=__doc__.split("\n\n")[0])
    parser.add_argument("--upstream", required=True, help="the model server, e.g. http://localhost:11434")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=11500)
    args = parser.parse_args(argv)
    server = http.server.ThreadingHTTPServer((args.host, args.port), handler(args.upstream))
    print(f"adapter on http://{args.host}:{args.port} -> {args.upstream}", file=sys.stderr, flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
