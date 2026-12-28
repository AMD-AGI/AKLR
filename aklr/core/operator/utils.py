# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import ast
import hashlib
import inspect
from pathlib import Path
from typing import Any, final


class Hashed:
    """A class that results depend on: they record its code_hash, to tell whether it changed since."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        # @final is for type checkers alone
        if inspect.getattr_static(cls, "code_hash") is not Hashed.__dict__["code_hash"]:
            raise TypeError(f"{cls.__name__} overrides code_hash, which is the framework's")

    @final
    @classmethod
    def code_hash(cls) -> str:
        """hash_code of the file the class is defined in, not of the class alone: its methods call functions
        and read constants beside it. So a change to another class of the file changes it too.
        """
        return hash_code(Path(inspect.getfile(cls)).read_text())


def hash_code(source: str) -> str:
    """sha256 of Python source, but for its comments, docstrings and layout."""
    tree = ast.parse(source)
    documented = ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef
    for node in ast.walk(tree):
        if isinstance(node, documented) and ast.get_docstring(node, clean=False) is not None:
            node.body = node.body[1:] or [ast.Pass()]
    # not ast.dump, which writes the same tree otherwise from one version of Python to another
    return hashlib.sha256(ast.unparse(tree).encode()).hexdigest()
