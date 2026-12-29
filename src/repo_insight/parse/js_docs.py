"""Types written in JSDoc comments of JavaScript files.

    /** @import { Snapshot } from "./snapshot" */
    /** @typedef {import("./Module")} Module */
    /** @param {Snapshot} snapshot   @returns {Promise<Module[]>} */
    /** @type {Map<string, Module>} */
    const found = /** @type {Module} */ (value)

Large JavaScript projects are typed this way: webpack has 22,000 @param and 16,000 @type, and
its methods are called on parameters whose class only the comment names. The types are read
with the TypeScript grammar and become the same notes as a TypeScript file's."""
from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from typing import Iterator, Optional

from ..model import ImportRef, ParsedFile
from .py_values import Chain

_BLOCK = re.compile(r"/\*\*.*?\*/", re.S)
_IMPORTED = re.compile(r"""import\(\s*(["'])([^"']+)\1\s*\)(?:\.([A-Za-z_$][\w$]*))?""")
_STAR = re.compile(r"^[ \t]*\*(?!/) ?", re.M)
_NAME = re.compile(r"\s*\[?\s*([A-Za-z_$][\w$]*(?:\.[\w$]+)*)")
_ABOVE = ("variable_declarator", "lexical_declaration", "variable_declaration", "assignment_expression",
          "expression_statement", "pair", "export_statement", "parenthesized_expression", "field_definition")


def _text(node) -> str:
    return node.text.decode("utf-8", errors="replace")


def comment_above(node) -> str:
    """The /** … */ that belongs to *node*: right above it, or above the statement that names it."""
    while node is not None:
        before = node.prev_sibling
        if before is not None and before.type == "comment":
            text = _text(before)
            return text if text.startswith("/**") else ""
        parent = node.parent
        if parent is None or parent.type not in _ABOVE or (before is not None and before.is_named
                                                           and parent.type in ("lexical_declaration", "variable_declaration")):
            return ""
        node = parent
    return ""


def tags(comment: str) -> Iterator[tuple[str, str, str]]:
    """("param", "Snapshot", "snapshot") for each `@param {Snapshot} snapshot`."""
    if "@" not in comment or "{" not in comment:
        return
    text = _STAR.sub("", comment[3:-2])
    for found in re.finditer(r"@(param|arg|argument|returns?|type|typedef)\s*\{", text):
        depth, end = 1, found.end()
        while end < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[end], 0)
            end += 1
        name = _NAME.match(text, end)
        kind = {"arg": "param", "argument": "param", "return": "returns"}.get(found[1], found[1])
        yield kind, text[found.end():end - 1].strip(), name[1] if name else ""


def _alias(module: str, name: str) -> str:
    """The name the parser gives `import("./x").Foo` inside a type: none that code would write."""
    return "jsdoc_" + hashlib.sha1(f"{module}:{name}".encode()).hexdigest()[:12]


@lru_cache(maxsize=20_000)
def chain(text: str) -> Optional[Chain]:
    """A JSDoc type as an annotation chain; None when it names nothing that can be followed."""
    from . import _parser_for
    from .js_values import annotation

    text = _IMPORTED.sub(lambda found: _alias(found[2], found[3] or ""), text)
    text = text.strip().lstrip("?!").removesuffix("=").replace(".<", "<")
    many = text.startswith("...")
    if not text or not re.search(r"[A-Za-z_$]", text) or len(text) > 2000:
        return None
    try:
        parser = _parser_for(".ts")[1]
    except (ImportError, ValueError):                          # only the JavaScript grammar is installed
        return None
    root = parser.parse(f"type T = {text[3:] if many else text};".encode()).root_node
    alias = root.named_children[0] if root.named_children else None
    value = alias.child_by_field_name("value") if alias is not None and alias.type == "type_alias_declaration" else None
    if value is None:
        return None
    found = annotation(value)[0][1:]
    return None if found == "None" else (f":list[{found}]" if many else f":{found}",)


def type_above(node) -> Optional[Chain]:
    """What `/** @type {Foo} */` above a declaration, a field or `(value)` says."""
    comment = comment_above(node)
    return next((chain(text) for kind, text, _ in tags(comment) if kind == "type"), None) if "@type" in comment else None


def cast(node) -> Optional[Chain]:
    """`/** @type {Foo} */ (value)`"""
    before = node.prev_sibling
    if before is None or before.type != "comment":
        return None
    return next((chain(text) for kind, text, _ in tags(_text(before)) if kind == "type"), None)


def signature(function) -> Iterator[tuple[str, Chain]]:
    """What the comment above a function says its parameters hold and it gives back."""
    from .js_values import bindings

    comment = comment_above(function)
    if "@param" not in comment and "@return" not in comment and "@arg" not in comment:
        return
    given = function.child_by_field_name("parameters")
    targets = [one.child_by_field_name("left") if one.type == "assignment_pattern" else one
               for one in given.named_children if one.type != "comment"] if given is not None else []
    position = 0
    for kind, text, name in tags(comment):
        found = chain(text)
        if kind == "returns":
            if found:
                yield "return", found
        elif kind == "param" and "." in name:                  # @param {Module} options.module, of ({ module })
            if found and position and targets[position - 1:position] and targets[position - 1].type == "object_pattern":
                yield name.rpartition(".")[2], found
        elif kind == "param":
            target = targets[position] if position < len(targets) else None
            position += 1
            if found and target is not None and target.type == "object_pattern":
                yield from bindings(target, [found])
            elif found and name:
                yield name, found


def read(source: bytes, result: ParsedFile, imports_of) -> None:
    """Note the types a file's comments import. *imports_of* reads an `import … from` text."""
    if b"import" not in source or b"/**" not in source:
        return
    seen: set[tuple[str, str, str]] = set()

    def add(module: str, name: str, alias: str, reexport: bool = False) -> None:
        if (module, name, alias + ("+" if reexport else "")) not in seen:
            seen.add((module, name, alias + ("+" if reexport else "")))
            result.imports.append(ImportRef(result.file_path, module, alias=alias, imported_name=name or None,
                                            reexport=reexport))

    for block in _BLOCK.findall(source.decode("utf-8", errors="replace")):
        if "import" not in block:
            continue
        text = _STAR.sub("", block[3:-2])
        for found in re.finditer(r"@import\s+([^@]*?\sfrom\s+([\"'])[^\"']+\2)", text):
            result.imports.extend(imports_of("import " + found[1]))
        for kind, written, name in tags(block):
            whole = _IMPORTED.match(written)
            if kind == "typedef" and name and whole and "|" not in written:
                add(whole[2], whole[3] or "", name)
                add(whole[2], whole[3] or "", name, reexport=True)
        for found in _IMPORTED.finditer(text):
            add(found[2], found[3] or "", _alias(found[2], found[3] or ""))
