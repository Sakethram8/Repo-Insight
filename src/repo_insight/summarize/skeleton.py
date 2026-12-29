# summarize/skeleton.py
"""Compact representations of a node: fingerprints and code skeletons.

Both exist to spend as few tokens as possible on "what is this function?".

  fingerprint — assembled from parsed data alone (free): signature, summary,
                what it calls, reads, raises, and how many callers it has.
  skeleton    — the code with implementation noise stripped: control flow,
                returns, raises and assignment targets survive; string bodies,
                call arguments and imports do not.

The skeleton is what gets sent to an LLM to write a summary, so its compression
ratio sets the cost of summarizing a repository.
"""

from __future__ import annotations

import ast
import re
import textwrap
from typing import Optional

from ..model import Node

# ---------------------------------------------------------------------------
# Fingerprints
# ---------------------------------------------------------------------------


def build_fingerprint(
    node: Node,
    calls: Optional[list[str]] = None,
    reads: Optional[list[str]] = None,
    caller_count: int = 0,
) -> str:
    """Build a compact structured fingerprint for *node*.

    Everything here comes from the parse layer and the graph — no source read.
    """
    lines: list[str] = []

    if node.kind == "function":
        ret = f" -> {node.return_type}" if node.return_type else ""
        prefix = "async " if node.is_async else ""
        lines.append(f"{prefix}{node.name}({', '.join(node.params)}){ret}")
    elif node.kind == "class":
        bases = f"({', '.join(node.bases)})" if node.bases else ""
        lines.append(f"class {node.name}{bases}")
    else:
        lines.append(f"module {node.name}")

    hint = node.summary or _docstring_hint(node.docstring)
    if hint:
        lines.append(f"// {hint.strip()[:160]}")

    if calls:
        shown = [c.rsplit(".", 1)[-1] for c in calls[:6]]
        if len(calls) > 6:
            shown.append(f"+{len(calls) - 6} more")
        lines.append(f"calls: {', '.join(shown)}")

    if reads:
        lines.append(f"reads: {', '.join(reads[:4])}")

    if node.raises:
        lines.append(f"raises: {', '.join(node.raises[:4])}")

    if node.decorators:
        lines.append(f"decorators: {', '.join(node.decorators[:3])}")

    lines.append(f"callers: {caller_count}")
    return "\n".join(lines)


def _docstring_hint(docstring: Optional[str]) -> Optional[str]:
    """First sentence of a docstring, which often is the summary already."""
    if not docstring or not docstring.strip():
        return None
    first = docstring.strip().split("\n")[0].strip()
    if not first:
        return None
    sentence = first.split(". ")[0].rstrip(".")
    return sentence[:160] if sentence else None


# ---------------------------------------------------------------------------
# Python skeletons
# ---------------------------------------------------------------------------


class _SkeletonTransformer(ast.NodeTransformer):
    """Strip implementation noise while preserving structure."""

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        self.generic_visit(node)
        return node

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Expr(self, node: ast.Expr) -> Optional[ast.AST]:
        # Keep docstrings (truncated); drop bare expression statements.
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            node.value = ast.Constant(value=node.value.value.strip().split("\n")[0][:80])
            return node
        return None

    def visit_Assign(self, node: ast.Assign) -> ast.AST:
        node.value = ast.Constant(value=...)
        return node

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AST:
        if node.value is not None:
            node.value = ast.Constant(value=...)
        return node

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.AST:
        node.value = ast.Constant(value=...)
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        # Keep the callee, drop the arguments.
        node.args = []
        node.keywords = []
        return node

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if isinstance(node.value, str) and len(node.value) > 40:
            return ast.Constant(value="...")
        return node

    def visit_Import(self, node: ast.Import) -> Optional[ast.AST]:
        return None

    def visit_ImportFrom(self, node: ast.ImportFrom) -> Optional[ast.AST]:
        return None


def build_code_skeleton(source_code: str, language: str = "python") -> str:
    """Return a structural skeleton of *source_code*.

    Falls back to the original source when it cannot be parsed, so callers
    always get something usable.
    """
    if not source_code.strip():
        return source_code
    if language != "python":
        return _js_skeleton(source_code)

    src = textwrap.dedent(source_code)
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return source_code

    new_tree = _SkeletonTransformer().visit(tree)
    ast.fix_missing_locations(new_tree)
    try:
        return ast.unparse(new_tree)
    except Exception:  # pragma: no cover — unparse is total in practice
        return source_code


# Each character can match in one way only. Written as `\\.|(?!\1).`, a backslash could
# match in two, and one unclosed quote in minified code kept `init` busy for minutes.
_JS_STRING = re.compile(r"""'(?:\\.|[^'\\\n]){40,}'|"(?:\\.|[^"\\\n]){40,}"|`(?:\\.|[^`\\]){40,}`""", re.S)
_JS_LIMIT = 40_000          # characters looked at: a bundled file is one line of megabytes
_JS_COMMENT = re.compile(r"/\*.*?\*/|//[^\n]*", re.S)


def _js_skeleton(source_code: str) -> str:
    """Cheap textual skeleton for JS/TS: drop comments, long strings, blank lines.

    There is no ast.unparse equivalent here, so this is deliberately textual —
    enough to cut token count without pretending to understand the syntax.
    """
    text = _JS_COMMENT.sub("", source_code[:_JS_LIMIT])
    text = _JS_STRING.sub("'...'", text)
    lines = [line.rstrip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line.strip())


def extract_source(node: Node, repo_root, max_lines: int = 400) -> Optional[str]:
    """Read the source text for *node* from disk, capped at *max_lines*."""
    from ..paths import inside

    # The path comes from the index, which may have arrived with a cloned repo.
    path = inside(repo_root, node.file_path) if node.file_path else None
    if path is None:
        return None
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    start = max(node.start_line - 1, 0)
    end = min(node.end_line if node.end_line else start + 1, start + max_lines)
    return "\n".join(lines[start:end])


def token_estimate(text: str) -> int:
    """Rough token count — 4 characters per token is close enough for budgeting."""
    return max(1, len(text) // 4)
