# parse/typed/__init__.py
"""Readers for C, C++, Java, C#, Rust, PHP, Ruby, Kotlin and Swift.

One reader (base.py) walks the syntax tree and knows scopes; each language says which of
its syntax means a function, a type, a call or a variable (one class each). What a name
means across files is worked out later, in languages/typed.py.
"""
from __future__ import annotations

from .cfamily import CReader, CppReader, looks_like_cpp
from .dotnet import CSharpReader
from .jvm import JavaReader, KotlinReader
from .php import PhpReader
from .ruby import RubyReader
from .rust import RustReader
from .swift import SwiftReader

READERS = {"c": CReader, "cpp": CppReader, "java": JavaReader, "csharp": CSharpReader, "rust": RustReader,
           "php": PhpReader, "ruby": RubyReader, "kotlin": KotlinReader, "swift": SwiftReader}


def parse_typed(source: bytes, rel_path: str, parser, language: str, bodies: bool = True):
    """Read one file. With *bodies* False only its declarations: enough to resolve others' calls."""
    return READERS[language](source, rel_path, parser, language, bodies).read()


__all__ = ["READERS", "parse_typed", "looks_like_cpp"]
