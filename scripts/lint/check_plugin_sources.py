# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Check the plugins' sources and catalogs by reading them, without loading torch or an inference engine.

1. check_declarations: each declaration is in its module's declaring file, names what it serves as literals
   and its version as a PEP 440 specifier, and no two declarations of one registration key can be served
   by the same installation, their operators' requires, written out as literals, included.
   A declaration of a subclass of an engine's class names a class of the engine and inherits it directly.
2. check_plugin_list: each declaration has exactly one row in its engine's PLUGIN_LIST.md, and each row
   of a registration table has a declaration in the directory it names; the operators a row names are its
   directory's. Each operator of a model's directory has a row in a table of the model's blocks.
3. check_reference_independence: a reference.py, and each file of its own directory it imports, computes
   with a few modules of the standard library, PyTorch's own operators and aklr.core.operator, never with the
   code it checks. A local criterion with no reason next to it is noted for review.
4. check_lazy_engine_imports: an operator's files, and the files of AKLR they import, import nothing but the
   standard library, torch and AKLR when they load, so that they load where an engine or a library of its is
   missing or another version: the engine's own plugin loading, an adapter of another engine, lint and
   Evaluation. What else they need they import where they use it.
5. check_unit_boundaries: the code of an operator's or a model's directory imports no other's, and
   aklr/core and aklr/evaluation import none.

Only the files git tracks are read.

Usage: python3 scripts/lint/check_plugin_sources.py
"""

import ast
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TypeGuard

from packaging.specifiers import SpecifierSet

try:
    from scripts.lint import check_plugin_layout as layout
except ModuleNotFoundError:  # run as python3 scripts/lint/check_plugin_sources.py
    import check_plugin_layout as layout

_PLUGINS = Path(layout.PLUGINS)
_OPERATOR_FILES = {"baseline.py", "operator.py", "initializer.py", "reference.py"}
# What an operator's files import when they load, besides the standard library and relative imports
_LOAD_TIME_MODULES = ("torch", "aklr")
# The code that imports no operator's or model's directory, aklr/plugins/sglang/models/README.md section 3.2
_UNIT_FREE = (Path("aklr/core"), Path("aklr/evaluation"))
# A Reference may import these modules of the standard library, torch less _REFERENCE_FORBIDDEN_TORCH and its
# private modules, _REFERENCE_ALLOWED_MODULES, and the files of its own directory
_REFERENCE_STDLIB = {
    "__future__",
    "abc",
    "bisect",
    "cmath",
    "collections",
    "contextlib",
    "copy",
    "dataclasses",
    "decimal",
    "enum",
    "fractions",
    "functools",
    "heapq",
    "itertools",
    "math",
    "numbers",
    "operator",
    "re",
    "statistics",
    "string",
    "struct",
    "types",
    "typing",
    "warnings",
    "weakref",
}
_REFERENCE_ALLOWED_MODULES = ("aklr.core.operator",)
_REFERENCE_FORBIDDEN_TORCH = ("torch.library", "torch.utils.cpp_extension", "torch.compile")
_REFERENCE_FORBIDDEN_BUILTINS = {"__import__", "compile", "eval", "exec"}
_PYTORCH_OP_NAMESPACES = {"aten", "prims"}
_CRITERION_CLASSES = {"SNRCriterion", "ToleranceCriterion"}
_IMPORT_CALLS = {"__import__", "importlib.import_module"}
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)  # the nodes whose names are their own
_BLOCK_HEADER = "块"  # the first column of a table of a model's blocks in PLUGIN_LIST.md
_OPERATOR_COLUMN = "算子"  # the column a catalog row names its operators in


def _class_name(target: str) -> str:
    return target.rsplit(".", 1)[-1]


@dataclass(frozen=True, kw_only=True)
class _Naming:
    """How a module names what it takes over: in its declarations, to its engine, and in its engine's
    PLUGIN_LIST.md.
    """

    table_header: str  # the first column of the module's registration table in PLUGIN_LIST.md
    arguments: tuple[str, ...] = ("target",)  # the declaration's arguments the name joins with @
    name_column: str = ""  # the column a row writes the name in; "" for the first
    file_column: str = ""  # a column with the file the name is in: the name is then namespace, file, column
    namespace: str = ""  # with file_column: what the name starts with
    class_map: str = ""  # an engine map, shared with other modules, that keys a class by its name alone
    # a module whose declaration is above a subclass of the engine's class: what that class's name starts with
    subclass_of: str = ""


# Every module of layout.MODULES. vLLM keeps the CustomOps and PluggableLayers it registers out of tree in
# one map, by class name.
_NAMING = {
    f"{_PLUGINS}/aiter": _Naming(
        table_header="aiter 的函数", arguments=("target", "op_version"), name_column="op 和版本"
    ),
    f"{_PLUGINS}/sglang/kernels": _Naming(table_header="SGLang 的函数"),
    f"{_PLUGINS}/sglang/layers": _Naming(table_header="SGLang 的类", subclass_of="sglang.srt.layers."),
    f"{_PLUGINS}/sglang/models": _Naming(table_header="架构名", arguments=("architecture",)),
    f"{_PLUGINS}/sglang/monokernels": _Naming(table_header="架构名", arguments=("architecture",)),
    f"{_PLUGINS}/vllm/custom_ops": _Naming(
        table_header="vLLM 的算子类",
        file_column="所在文件",
        namespace="vllm.",
        class_map="vllm out-of-tree",
        subclass_of="vllm.",
    ),
    f"{_PLUGINS}/vllm/pluggable_layers": _Naming(
        table_header="vLLM 的层类",
        file_column="所在文件",
        namespace="vllm.",
        class_map="vllm out-of-tree",
        subclass_of="vllm.",
    ),
    f"{_PLUGINS}/vllm/models": _Naming(table_header="架构名", arguments=("architecture",)),
}
_MODULE_BY_DECORATOR = {spec.declares_with: directory for directory, spec in layout.MODULES.items()}


@dataclass(frozen=True)
class _Declaration:
    """A call of a module's declaring decorator or function, as written in a file."""

    path: Path
    line: int
    plugin_module: str  # the module's directory, a key of layout.MODULES
    decorated_class: ast.ClassDef | None  # the class it decorates
    keywords: dict[str, ast.expr]  # its keyword arguments, a module constant replaced by its value
    imported: dict[str, str]  # the full name of each name the file imports; a relative one keeps its dots

    @property
    def where(self) -> str:
        return f"{self.path}:{self.line}"


@dataclass(frozen=True)
class _Registration:
    """A declaration in its place, with its literal names and version."""

    declaration: _Declaration
    name: str  # what it serves, its names joined by @
    version: str

    @property
    def engine(self) -> str:
        return Path(self.declaration.plugin_module).relative_to(_PLUGINS).parts[0]

    @property
    def catalog_path(self) -> Path:
        return _PLUGINS / self.engine / "PLUGIN_LIST.md"

    @property
    def catalog_directory(self) -> str:
        """Its directory as its engine's catalog writes it."""
        return self.declaration.path.parent.relative_to(_PLUGINS / self.engine).as_posix() + "/"


@dataclass(frozen=True)
class _Row:
    """A row of a registration table or of a table of a model's blocks in a PLUGIN_LIST.md."""

    catalog: Path
    line: int
    name: str | None  # what it serves, as declarations name it; None for a model's block
    directory: str  # its directory, as the catalog writes it
    first_cell: str
    operators: tuple[str, ...] | None  # the operators it names; None where its table has no such column

    @property
    def where(self) -> str:
        return f"{self.catalog}:{self.line}"

    @property
    def path(self) -> Path:
        return _PLUGINS / self.catalog.parent.name / self.directory


def check_declarations(files: dict[Path, str]) -> list[str]:
    """Check that each declaration can be read without running it, and that no two of them collide.

    A declaration is a call of a module's decorator or function: aiter_op, sgl_kernel, sgl_layer,
    sgl_model, sgl_monokernel, vllm_custom_op, vllm_pluggable_layer, vllm_model. For each one:

    1. It is in its module's declaring file (layout.MODULES' declares_in) of a directory under the module:
       sgl_kernel in an operator.py, sgl_layer in a layer.py, sgl_model in a model.py, and so on.
    2. Its names (target; aiter_op's target and op_version; a model's architecture) are literals, or
       module constants bound to literals, and its version is a PEP 440 specifier.
    3. Where it is above an Operator (declares_in is operator.py), the class assigns `requires` exactly
       once, as a dict literal of PEP 440 specifiers.
    4. No two declarations of one key can both match one installation: the declaration's version for its
       engine, and the operator's requires for each library, are intersected. The key is the module and
       the name; for vllm/custom_ops and vllm/pluggable_layers it is the class name alone, since vLLM keeps
       both in one map by class name.
    5. In sglang/layers, vllm/custom_ops and vllm/pluggable_layers, the target is the engine's class
       (starts with sglang.srt.layers. or vllm.), and the class below inherits it and nothing else.

    Passes, in aklr/plugins/sglang/layers/activation/layer.py::

        @sgl_layer(target="sglang.srt.layers.activation.SiluAndMul", version="==1.0.0")
        class AklrSiluAndMul(SiluAndMul): ...

    Fails::

        # in aklr/plugins/sglang/kernels/foo/baseline.py
        @sgl_kernel(target="sglang.kernels.ops.foo.bar", version="==1.0.0")
        -> declare sgl_kernel in a operator.py of a directory under aklr/plugins/sglang/kernels/

        @sgl_kernel(target=f"sglang.kernels.ops.{NAME}", version="1.0")
        -> write target as literals, version as a PEP 440 specifier

        @sgl_kernel(target="sglang.kernels.ops.foo.bar", version="==1.0.0")
        class Bar(Operator):  # no requires, or requires = make_requires()
        -> write the operator's requires once in its class, as a dict literal of PEP 440 specifiers

        @sgl_kernel(target="sglang.kernels.ops.foo.bar", version=">=1.0")    # at a.py:10
        @sgl_kernel(target="sglang.kernels.ops.foo.bar", version=">=1.2")    # at b.py:10
        -> b.py:10: duplicate sgl_kernel sglang.kernels.ops.foo.bar: versions >=1.2 overlap those at a.py:10
        (passes where the two requires exclude each other, e.g. {"torch": "<2.9"} and {"torch": ">=2.9"})

        @sgl_layer(target="mypkg.SiluAndMul", version="==1.0.0")
        -> target mypkg.SiluAndMul is no class of sglang.srt.layers

        @sgl_layer(target="sglang.srt.layers.activation.SiluAndMul", version="==1.0.0")
        class AklrSiluAndMul(MyBase, SiluAndMul): ...
        -> write @sgl_layer above a class that inherits sglang.srt.layers.activation.SiluAndMul directly,
           and nothing else

    Args:
        files: The text of each tracked file, by its path from the repository's root.

    Returns:
        An error for each problem, "<path>:<line>: <what to change>".
    """
    errors = []
    served_by_key: dict[object, list[tuple[str, dict[str, list[str]]]]] = {}
    for declaration in _declarations(_parsed_python(files)):
        problem = _placement_error(declaration)
        if problem:
            errors.append(problem)
            continue
        naming = _NAMING[declaration.plugin_module]
        registration = _read_registration(declaration)
        if registration is None:
            errors.append(
                f"{declaration.where}: write {', '.join(naming.arguments)} as literals, version as a PEP 440"
                " specifier"
            )
            continue
        errors.extend(_subclass_errors(registration))
        name, version = registration.name, registration.version
        key = (naming.class_map, _class_name(name)) if naming.class_map else (declaration.plugin_module, name)
        requirements = _installation_requirements(registration)
        if requirements is None:
            errors.append(
                f"{declaration.where}: write the operator's requires once in its class, as a dict literal of"
                " PEP 440 specifiers"
            )
            continue
        decorator = layout.MODULES[declaration.plugin_module].declares_with
        errors.extend(
            f"{declaration.where}: duplicate {decorator} {name}: versions {version} overlap those at {other}"
            for other, versions in served_by_key.get(key, [])
            if _versions_overlap(requirements, versions)
        )
        served_by_key.setdefault(key, []).append((declaration.where, requirements))
    return errors


def check_plugin_list(files: dict[Path, str]) -> list[str]:
    """Check that each engine's PLUGIN_LIST.md lists exactly what its plugins declare.

    A registration table is one whose first column is a module's table_header in _NAMING ("SGLang 的函数",
    "SGLang 的类", "架构名", ...) and that has a 算子目录 or 模型目录 column. A table of a model's blocks
    has 块 as its first column. Other tables, such as candidates, are not read.

    1. Each row of a registration table names a directory under a module of that table. Each declaration
       has a row in its engine's registration table with the name it declares and the directory it is in;
       a declaration check_declarations rejects is left out.
    2. Each row has a declaration of that name in that directory.
    3. No two rows are identical.
    4. Where a row has a 算子 column, the directory has an operator.py, the column is not empty, and each
       name in it (separated by 、) is the `name` of an Operator in that operator.py. The rows of a
       declaration above an Operator name that operator alone, or, where operators for different versions
       of the engine are declared for one name, each of them. An operator.py that computes the name of an
       operator is not judged by names.
    5. Each Operator in a model's directory (sglang/models, sglang/monokernels, vllm/models) is named in
       the 算子 column of a row of a table of the model's blocks.

    Passes, where aklr/plugins/sglang/kernels/foo/operator.py has
    `@sgl_kernel(target="sglang.kernels.ops.foo.bar", ...)` above an Operator with `name = "sglang.bar@1"`::

        | SGLang 的函数 | 重点模型 | 算子 | 算子目录 |
        |---|---|---|---|
        | `sglang.kernels.ops.foo.bar` | | `sglang.bar@1` | `kernels/foo/` |

    Fails, in aklr/plugins/sglang/PLUGIN_LIST.md::

        no row for that declaration
        -> add a row for sglang.kernels.ops.foo.bar in kernels/foo/, which is declared

        | `sglang.kernels.ops.foo.baz` | | `sglang.bar@1` | `kernels/foo/` |    (nothing declares baz)
        -> sglang.kernels.ops.foo.baz in kernels/foo/ has a row but no declaration there

        | `sglang.kernels.ops.foo.bar` | | `sglang.bar@1` | `kernel/foo/` |
        -> kernel/foo/ is under no module of the SGLang 的函数 table: write a directory under kernels/

        the passing row written twice
        -> sglang.kernels.ops.foo.bar in kernels/foo/ has 2 identical rows

        | `sglang.kernels.ops.foo.bar` | | `sglang.typo@1` | `kernels/foo/` |
        -> sglang.typo@1 is no operator of kernels/foo/operator.py
        -> sglang.kernels.ops.foo.bar is served by the operator sglang.bar@1, not sglang.typo@1

        | `sglang.kernels.ops.foo.bar` | | | `kernels/foo/` |
        -> name the operators of kernels/foo/ in the 算子 column

        | MoE | `sglang.glm53_moe@1` | `models/glm53/` |    (models/glm53/ has no operator.py)
        -> models/glm53/ has no operator.py, so it is no operator's directory

        models/glm53/layers/attn/operator.py defines sglang.glm53_attn@1, and no 块 row names it
        -> add sglang.glm53_attn@1 of aklr/plugins/sglang/models/glm53/layers/attn/ to a table of its
           model's blocks

    Args:
        files: The text of each tracked file, by its path from the repository's root.

    Returns:
        An error for each problem, "<PLUGIN_LIST.md path>[:<line>]: <what to change>".
    """
    trees = _parsed_python(files)
    registrations = [
        registration
        for declaration in _declarations(trees)
        if not _placement_error(declaration) and (registration := _read_registration(declaration))
    ]
    declared = {
        (registration.catalog_path, registration.name, registration.catalog_directory)
        for registration in registrations
    }
    served_by: dict[tuple[Path, str, str], set[str | None]] = {}
    for registration in registrations:
        declaration = registration.declaration
        if layout.MODULES[declaration.plugin_module].declares_in == layout.DECLARING:
            place = (registration.catalog_path, registration.name, registration.catalog_directory)
            constants = _module_constants(trees[declaration.path])
            served_by.setdefault(place, set()).add(_literal_name(declaration.decorated_class, constants))
    catalog_rows = [
        row
        for path, text in files.items()
        if path.name == "PLUGIN_LIST.md"
        for row in _catalog_rows(path, text)
    ]
    errors = [
        error
        for path, text in sorted(files.items())
        if path.name == "PLUGIN_LIST.md"
        for error in _rows_outside_their_modules(path, text)
    ]
    rows = Counter(
        (row.catalog, row.name, row.directory, row.first_cell, row.operators)
        for row in catalog_rows
        if row.name is not None
    )
    listed = {(path, name, directory) for path, name, directory, _, _ in rows}
    errors.extend(
        f"{path}: {name} in {directory} has {count} identical rows"
        for (path, name, directory, _, _), count in rows.items()
        if count > 1
    )
    errors.extend(
        f"{path}: add a row for {name} in {directory}, which is declared"
        for path, name, directory in sorted(declared - listed)
    )
    errors.extend(
        f"{path}: {name} in {directory} has a row but no declaration there"
        for path, name, directory in sorted(listed - declared)
    )
    operators = _operator_names(trees)
    for row in catalog_rows:
        errors.extend(_row_operator_errors(row, operators, served_by))
    errors.extend(_unlisted_served_operators(catalog_rows, served_by))
    errors.extend(_unlisted_block_operators(files, catalog_rows, operators))
    return list(dict.fromkeys(errors))


def check_reference_independence(files: dict[Path, str]) -> list[str]:
    """Check that a Reference computes the answer with PyTorch's own operators, never with what it checks.

    The files checked are each reference.py of an operator's or a model's directory, and each file of
    that same directory it imports, directly or through another, wherever the import is written; an
    import_module or __import__ call of a literal name counts as an import. Each of them imports only:

    - the modules of the standard library in _REFERENCE_STDLIB (math, functools, dataclasses, ...);
    - torch, but not torch.ops.<namespace> other than aten and prims, a private name (torch._*, torch.x._y),
      torch.library, torch.utils.cpp_extension or torch.compile;
    - aklr.core.operator;
    - the files of its own directory, but not baseline.py or anything under impls. A relative import is
      resolved first, so one that leaves the directory is rejected.

    An import under `if TYPE_CHECKING:` or `if __name__ == "__main__":` computes nothing, and is left out.

    The same torch names are rejected when reached through an alias, an import's or an assignment's such
    as `ops = torch.ops`, or a getattr, and so are the builtins eval, exec, compile and __import__.
    Aliases follow each function's imports, assignments and parameters in source order; a function starts
    with the aliases its enclosing code has at its end. A criterion (SNRCriterion, ToleranceCriterion)
    assigned in a
    reference.py with no comment or docstring right before or on it is written to stderr as
    "review: <path>:<line>: verify the rationale for the local criterion"; it is no error.

    Passes, in aklr/plugins/sglang/layers/activation/reference.py::

        import math
        import torch
        from aklr.core.operator import Reference
        from .shapes import split_gate    # shapes.py, of the same directory, is checked too

        out = torch.nn.functional.silu(gate) * up

    Fails, each "-> <path>:<line>: reference code depends on <name>, use independent PyTorch"::

        import numpy                                    -> numpy
        from aklr.plugins.sglang import common          -> aklr.plugins.sglang.common
        from ..common import pack                       -> ..common.pack    (outside its directory)
        from .baseline import run                       -> .baseline.run
        from .impls import kernel                       -> .impls.kernel
        torch.ops.sgl_kernel.silu_and_mul(out, x)       -> torch.ops.sgl_kernel
        ops = torch.ops; ops.aiter.f(x)                 -> torch.ops.aiter
        getattr(torch.ops, name)                        -> torch.ops.<computed>
        torch._C._nn.gelu(x)                            -> torch._C
        torch.compile(fn)                               -> torch.compile
        eval(expression)                                -> eval

    Args:
        files: The text of each tracked file, by its path from the repository's root.

    Returns:
        An error for each import or use, "<path>:<line>: reference code depends on <name>, ...".
    """
    trees = _parsed_python(files)
    units = _units(trees)
    starts = [path for path in trees if path.name == "reference.py" and _unit_of(path, units)]

    def same_unit(path: Path, file: Path) -> bool:
        return _unit_of(file, units) == _unit_of(path, units)

    errors = []
    for path in sorted(_files_loaded(starts, trees, load_time=False, follows=same_unit)):
        unit = _unit_of(path, units)
        errors.extend(_reference_violations(path, trees, unit))
    for path in starts:
        for note in _unexplained_criteria(path, files[path], trees[path]):
            sys.stderr.write(f"review: {note}\n")
    return errors


def check_lazy_engine_imports(files: dict[Path, str]) -> list[str]:
    """Check that an operator's files load where the engine, or a library of the engine's, is missing.

    The files checked are operator.py, baseline.py, initializer.py and reference.py of each operator's or
    model's directory, the __init__.py of each package under aklr/plugins they are in, and each file under
    aklr/plugins they import when they load, directly or through another. What runs when such a file loads
    (module level, a class body, a default value, a decorator; not a function's body, nor a branch that never
    runs then, of `if TYPE_CHECKING:` or `if __name__ == "__main__":`) imports only the standard library,
    torch, AKLR and relative names, in a try as well. An import_module or __import__ call of a literal name
    counts as an import. A function of the file that it calls when it loads runs then too, as far as each of
    its calls runs it: up to a branch that may return, and without what is in a branch.
    Anything else, the engine (sglang, vllm, aiter) or a library of it (sgl_kernel, triton, ...), is
    imported in the function that uses it.

    The files load in the engine's own plugin loading, in an adapter of another engine, in lint and in
    Evaluation, and the engine there may be missing or another version.

    Passes, in aklr/plugins/sglang/kernels/foo/baseline.py::

        import torch
        from aklr.core.operator import Baseline

        class FooBaseline(Baseline):
            def run(self, x: torch.Tensor) -> torch.Tensor:
                from sgl_kernel import foo    # imported where it runs

                return foo(x)

    Fails, each "-> <path>:<line>: defer the <name> import to where it is used: an operator's files load
    where an engine or a library of its is missing"::

        import sgl_kernel                                   -> sgl_kernel
        from sglang.srt.layers.activation import SiluAndMul -> sglang.srt.layers.activation.SiluAndMul
        import triton                                       -> triton
        importlib.import_module("vllm")                     -> vllm
        def run(x, op=__import__("aiter")): ...             -> aiter    (a default runs when the file loads)
        # in aklr/plugins/sglang/common.py, which operator.py imports at its top:
        import sgl_kernel                                   -> sgl_kernel

    Args:
        files: The text of each tracked file, by its path from the repository's root.

    Returns:
        An error for each import that runs when a file loads and may be missing.
    """
    trees = _parsed_python(files)
    units = _units(trees)
    starts = [path for path in trees if path.name in _OPERATOR_FILES and _unit_of(path, units)]
    packages = {
        package / "__init__.py"
        for path in starts
        for package in path.parents
        if package.is_relative_to(_PLUGINS)
    }
    loaded = _files_loaded(
        [*starts, *(packages & trees.keys())],
        trees,
        load_time=True,
        follows=lambda _, file: file.is_relative_to(_PLUGINS),
    )
    errors = []
    for path in sorted(loaded):
        for line, name in _load_time_imports(trees[path]):
            if not _may_load(name):
                errors.append(
                    f"{path}:{line}: defer the {name} import to where it is used: an operator's files load"
                    " where an engine or a library of its is missing"
                )
    return errors


def check_unit_boundaries(files: dict[Path, str]) -> list[str]:
    """Check that operators' and models' directories import no other's, and the framework imports none.

    A unit is an operator's or a model's directory: in sglang/kernels, each directory with an operator.py;
    in the other modules, each directory right under the module, such as sglang/layers/activation/ or
    sglang/models/glm53/. A file in a unit imports nothing from another unit, a unit nested in its own
    included, and no file under aklr/core or aklr/evaluation imports from any unit
    (aklr/plugins/README.md section 5). Imports anywhere in a file count, in a function's body too. The
    framework's files, such as aklr/plugins/sglang/__init__.py, may be imported by anyone. An
    import_module or __import__ call of a literal name counts as an import.

    Passes, in aklr/plugins/sglang/models/glm53/model.py::

        from aklr.core.operator import Operator
        from aklr.plugins.sglang import sgl_model             # the framework
        from .layers.moe import operator as moe                # its own directory

    Fails::

        # in aklr/plugins/sglang/kernels/foo/operator.py
        from aklr.plugins.sglang.layers.activation import reference
        -> aklr.plugins.sglang.layers.activation.reference is code of aklr/plugins/sglang/layers/activation/,
           and aklr/plugins/sglang/kernels/foo/ imports no other directory's code: see
           aklr/plugins/README.md, section 5

        # in aklr/evaluation/runner.py
        from aklr.plugins.aiter.gemm import operator
        -> aklr.plugins.aiter.gemm.operator is code of aklr/plugins/aiter/gemm/, and aklr/core and
           aklr/evaluation import none: see aklr/plugins/README.md, section 5

    Args:
        files: The text of each tracked file, by its path from the repository's root.

    Returns:
        An error for each line and unit it imports that it must not.
    """
    trees = _parsed_python(files)
    units = _units(trees)
    errors = []
    for path, tree in trees.items():
        own = _unit_of(path, units)
        if own is None and not any(path.is_relative_to(directory) for directory in _UNIT_FREE):
            continue
        found: dict[tuple[int, Path], str] = {}
        for line, name, modules in _imports(path, tree, ast.walk(tree)):
            for module in modules:
                unit = _unit_of(Path(*module), units)
                if unit is not None and unit != own:
                    found.setdefault((line, unit), name)
        for (line, unit), name in sorted(found.items(), key=lambda item: (item[0][0], str(item[0][1]))):
            who = (
                f"{own}/ imports no other directory's code"
                if own
                else "aklr/core and aklr/evaluation import none"
            )
            errors.append(
                f"{path}:{line}: {name} is code of {unit}/, and {who}: see {layout.RULES}, section 5"
            )
    return errors


_CHECKS = (
    check_declarations,
    check_plugin_list,
    check_reference_independence,
    check_lazy_engine_imports,
    check_unit_boundaries,
)


def run_checks(files: dict[Path, str]) -> list[str]:
    """Every check's errors on files, those of a Python file that does not parse first."""
    errors = []
    for path, source in files.items():
        if path.suffix == ".py":
            try:
                ast.parse(source, filename=str(path))
            except SyntaxError as error:
                errors.append(f"{path}:{error.lineno}: not Python: {error.msg}")
    for check in _CHECKS:
        errors.extend(check(files))
    return errors


def _parsed_python(files: dict[Path, str]) -> dict[Path, ast.Module]:
    """The Python files that parse. run_checks reports the others."""
    trees = {}
    for path, source in files.items():
        if path.suffix != ".py":
            continue
        try:
            trees[path] = ast.parse(source, filename=str(path))
        except SyntaxError:
            continue
    return trees


def _units(paths: Iterable[Path]) -> set[Path]:
    """The operators' and models' directories paths are in: in a module laid out by the engine's source
    files, each directory with an operator.py; in another, each directory right under the module.
    """
    units = set()
    for path in paths:
        module = next(
            (Path(directory) for directory in layout.MODULES if path.is_relative_to(directory)), None
        )
        if module is None or len(path.relative_to(module).parts) < 2:
            continue
        if layout.MODULES[str(module)].layout == "by_source_file":
            if path.name == layout.DECLARING:
                units.add(path.parent)
        else:
            units.add(module / path.relative_to(module).parts[0])
    return units


def _unit_of(location: Path, units: set[Path]) -> Path | None:
    """The innermost of units that location, a file or a module's path, is or is in; None for none."""
    inside = [unit for unit in units if location.is_relative_to(unit)]
    return max(inside, key=lambda unit: len(unit.parts), default=None)


def _imported_names(node: ast.Import | ast.ImportFrom) -> list[str]:
    """The full name of each thing imported. A relative name keeps its leading dots."""
    if isinstance(node, ast.Import):
        return [item.name for item in node.names]
    prefix = "." * node.level + (node.module or "")
    separator = "." if node.module else ""
    return [prefix + separator + item.name for item in node.names]


def _imports(
    path: Path, tree: ast.Module, nodes: Iterable[ast.AST]
) -> Iterator[tuple[int, str, list[tuple[str, ...]]]]:
    """Each import among nodes of tree: its line, its name as written, and the modules it may load as the
    parts of their paths from the repository's root, a relative one resolved against path: for
    `from a import b`, a and a.b, as b may be a module. An import_module or __import__ call of a literal name
    is one too.
    """
    imported = _names_imported(tree)
    for node in nodes:
        if isinstance(node, ast.Import):
            for item in node.names:
                yield node.lineno, item.name, [tuple(item.name.split("."))]
        elif isinstance(node, ast.Call):
            name = _literal_import(node, imported)
            module = _absolute_name(path, name)
            if module:
                yield node.lineno, name, [tuple(module.split("."))]
        elif isinstance(node, ast.ImportFrom):
            if node.level > len(path.parents):
                continue
            base = path.parents[node.level - 1].parts if node.level else ()
            module = (*base, *(node.module.split(".") if node.module else ()))
            for item, name in zip(node.names, _imported_names(node), strict=True):
                yield node.lineno, name, [module, (*module, item.name)]


def _literal_import(call: ast.Call, imported: dict[str, str]) -> str:
    """The module an import_module or __import__ call names as a literal, by whatever name the file imports
    the function; '' for another call. A relative one is resolved here where its package is a literal, kept
    where that is __package__, and '' where it is computed.
    """
    root, _, rest = ast.unparse(call.func).partition(".")
    if imported.get(root, root) + (f".{rest}" if rest else "") not in _IMPORT_CALLS:
        return ""
    keywords = {keyword.arg: keyword.value for keyword in call.keywords}
    name = call.args[0] if call.args else keywords.get("name")
    if not (isinstance(name, ast.Constant) and isinstance(name.value, str)):
        return ""
    if not name.value.startswith("."):
        return name.value
    package = call.args[1] if len(call.args) > 1 else keywords.get("package")
    if isinstance(package, ast.Constant) and isinstance(package.value, str):
        level = len(name.value) - len(name.value.lstrip("."))
        parts = package.value.split(".")
        return ".".join([*parts[: len(parts) - level + 1], *filter(None, name.value.split("."))])
    return name.value if package is not None and ast.unparse(package) == "__package__" else ""


def _absolute_name(path: Path, name: str) -> str:
    """name as imported from path, a relative one resolved against path's package; '' above the root."""
    level = len(name) - len(name.lstrip("."))
    if not level:
        return name
    if level > len(path.parents):
        return ""
    return ".".join([*path.parents[level - 1].parts, *filter(None, name[level:].split("."))])


def _module_files(path: Path, module: tuple[str, ...], trees: dict[Path, ast.Module]) -> Iterator[Path]:
    """The files among trees that importing module from path runs: each package on the way and the module,
    but the packages path is already in.
    """
    for depth in range(1, len(module) + 1):
        package = Path(*module[:depth])
        for file in (Path(f"{package}.py"), package / "__init__.py"):
            if file in trees and not (file.name == "__init__.py" and path.is_relative_to(file.parent)):
                yield file


def _load_time_nodes(tree: ast.Module) -> Iterator[ast.AST]:
    """The nodes of a module that run when it is imported: all but the bodies of its functions and lambdas,
    and the branches that never run then. The body of a function it calls meanwhile runs too.
    """
    never = _never_true(tree)
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    pending: list[ast.AST] = list(tree.body)
    while pending:
        node = pending.pop()
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            arguments = node.args
            pending += [*arguments.defaults, *(default for default in arguments.kw_defaults if default)]
            if not isinstance(node, ast.Lambda):
                pending += node.decorator_list
        else:
            pending += _children(node, never)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in functions:
            pending += _always_run(functions.pop(node.func.id))


def _always_run(function: ast.FunctionDef) -> list[ast.stmt]:
    """The statements of a function that each call of it runs: none in a branch or a loop, none after one that
    may leave the function, and none of a generator, whose call runs nothing.
    """
    if any(isinstance(node, (ast.Yield, ast.YieldFrom)) for node in ast.walk(function)):
        return []
    statements: list[ast.stmt] = []
    for statement in function.body:
        if isinstance(statement, (ast.If, ast.For, ast.While, ast.Match)):
            if any(isinstance(node, (ast.Return, ast.Raise)) for node in ast.walk(statement)):
                break
            continue
        statements.append(statement)
    return statements


def _running_nodes(tree: ast.Module) -> Iterator[ast.AST]:
    """Every node of a module, its functions' bodies too, but those of branches that never run."""
    never = _never_true(tree)
    pending: list[ast.AST] = [tree]
    while pending:
        node = pending.pop()
        yield node
        pending += _children(node, never)


def _children(node: ast.AST, never: set[str]) -> list[ast.AST]:
    """The nodes right under node, but those of a branch that never runs."""
    value = _known_value(node.test, never) if isinstance(node, ast.If) else None
    if not isinstance(node, ast.If) or value is None:
        return list(ast.iter_child_nodes(node))
    return [node.test, *(node.body if value else node.orelse)]


def _known_value(test: ast.expr, never: set[str]) -> bool | None:
    """What a condition is whenever its file is imported, where its text tells; None where it does not."""
    if ast.unparse(test) in never:
        return False
    if isinstance(test, ast.Constant):
        return bool(test.value)
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        value = _known_value(test.operand, never)
        return None if value is None else not value
    if isinstance(test, ast.BoolOp):
        values = [_known_value(value, never) for value in test.values]
        decides = isinstance(test.op, ast.Or)  # one True decides an or, one False an and
        if decides in values:
            return decides
        return None if None in values else not decides
    return None


def _never_true(tree: ast.Module) -> set[str]:
    """The conditions, as a file writes them, that are false whenever it is imported: typing's TYPE_CHECKING
    by its top-level imports, as t.TYPE_CHECKING for `import typing as t`, a TYPE_CHECKING it sets to False
    itself, and that it is run as a script.
    """
    names = {"__name__ == '__main__'"}
    for node in tree.body:
        if isinstance(node, ast.Import):
            names |= {
                f"{item.asname or item.name}.TYPE_CHECKING" for item in node.names if item.name == "typing"
            }
        elif isinstance(node, ast.ImportFrom) and node.module == "typing":
            names |= {item.asname or item.name for item in node.names if item.name == "TYPE_CHECKING"}
    value = _module_constants(tree).get("TYPE_CHECKING")
    if isinstance(value, ast.Constant) and value.value is False:
        names.add("TYPE_CHECKING")
    return names


def _load_time_imports(tree: ast.Module) -> Iterator[tuple[int, str]]:
    """The line and name of each module a file imports when it loads, by an import statement or a call of a
    literal name.
    """
    imported = _names_imported(tree)
    for node in _load_time_nodes(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for name in _imported_names(node):
                yield node.lineno, name
        elif isinstance(node, ast.Call):
            name = _literal_import(node, imported)
            if name:
                yield node.lineno, name


def _may_load(name: str) -> bool:
    """Whether an operator's files may import name when they load."""
    if name.startswith("."):
        return True
    if name.split(".")[0] in sys.stdlib_module_names:
        return True
    return any(name == module or name.startswith(module + ".") for module in _LOAD_TIME_MODULES)


def _files_loaded(
    starts: Iterable[Path],
    trees: dict[Path, ast.Module],
    *,
    load_time: bool,
    follows: Callable[[Path, Path], bool],
) -> set[Path]:
    """starts, and each file among trees they import, directly or through another: by the imports that run
    when a file loads alone where load_time, and from a file to one that follows allows.
    """
    reached = set(starts)
    pending = list(reached)
    while pending:
        path = pending.pop()
        tree = trees[path]
        nodes = _load_time_nodes(tree) if load_time else _running_nodes(tree)
        for _, _, modules in _imports(path, tree, nodes):
            for module in modules:
                for file in _module_files(path, module, trees):
                    if file not in reached and follows(path, file):
                        reached.add(file)
                        pending.append(file)
    return reached


def _declarations(trees: dict[Path, ast.Module]) -> Iterator[_Declaration]:
    """Each declaration in trees. A module constant stands for its value."""
    for path, tree in trees.items():
        constants = _module_constants(tree)
        imported = _names_imported(tree)
        bound = _names_bound(tree)
        for decorator, module in _MODULE_BY_DECORATOR.items():
            for cls, node in layout.declaration_calls(tree, decorator):
                if not _is_aklrs(node.func, imported, bound):
                    continue
                args = {
                    keyword.arg: constants.get(ast.unparse(keyword.value), keyword.value)
                    for keyword in node.keywords
                    if keyword.arg
                }
                yield _Declaration(path, node.lineno, module, cls, args, imported)


def _names_imported(tree: ast.Module) -> dict[str, str]:
    """The full name of each name a file imports, anywhere in it; a relative one keeps its dots."""
    imported = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                root = item.name.split(".")[0]
                imported[item.asname or root] = item.name if item.asname else root
        elif isinstance(node, ast.ImportFrom):
            for item, name in zip(node.names, _imported_names(node), strict=True):
                imported[item.asname or item.name] = name
    return imported


def _names_bound(tree: ast.Module) -> set[str]:
    """The names a file gives a value of its own: by an assignment, as a parameter, a function or a class."""
    bound = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound.add(node.id)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
    return bound


def _is_aklrs(function: ast.expr, imported: dict[str, str], bound: set[str]) -> bool:
    """Whether a function named as a module's decorator is AKLR's: vllm_model(x) may call a model that a
    baseline has loaded.
    """
    root = ast.unparse(function).partition(".")[0]
    if root in imported:
        return imported[root].startswith(("aklr.", ".")) or imported[root] == "aklr"
    return isinstance(function, ast.Name) and root not in bound


def _placement_error(declaration: _Declaration) -> str:
    """Why the declaration is not in its module's declaring file of a directory under the module, or ''."""
    spec, root, parent = (
        layout.MODULES[declaration.plugin_module],
        Path(declaration.plugin_module),
        declaration.path.parent,
    )
    if declaration.path.name == spec.declares_in and parent != root and parent.is_relative_to(root):
        return ""
    where = declaration.where
    return f"{where}: declare {spec.declares_with} in a {spec.declares_in} of a directory under {root}/"


def _read_registration(declaration: _Declaration) -> _Registration | None:
    """The declaration's names and version, or None unless they are literals and the version PEP 440."""
    arguments = _NAMING[declaration.plugin_module].arguments
    try:
        *names, version = [ast.literal_eval(declaration.keywords[key]) for key in (*arguments, "version")]
        SpecifierSet(version)
        if not isinstance(names[0], str):
            return None
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    return _Registration(declaration, "@".join(map(str, names)), version)


def _subclass_errors(registration: _Registration) -> list[str]:
    """In a module that declares above a subclass of the engine's class: what is wrong with the class it
    names, and with how the class below inherits it.
    """
    declaration = registration.declaration
    prefix = _NAMING[declaration.plugin_module].subclass_of
    if not prefix:
        return []
    target, errors = registration.name, []
    if not target.startswith(prefix):
        errors.append(f"{declaration.where}: target {target} is no class of {prefix.rstrip('.')}")
    cls = declaration.decorated_class
    bases = cls.bases if cls else []
    if (
        len(bases) != 1
        or cls is None
        or cls.keywords
        or not _names_class(bases[0], target, declaration.imported)
    ):
        decorator = layout.MODULES[declaration.plugin_module].declares_with
        errors.append(
            f"{declaration.where}: write @{decorator} above a class that inherits {target} directly, and"
            " nothing else"
        )
    return errors


def _names_class(base: ast.expr, target: str, imported: dict[str, str]) -> bool:
    """Whether a base class, as written, may be the target: by the name it is imported as, or, where the file
    imports no such name, its own. Another module of the engine's may hand on the class of that name, which
    takes the engine to tell: AKLR checks that when it registers the class.
    """
    text = ast.unparse(base)
    root, _, rest = text.partition(".")
    if root in imported:
        name = imported[root] + (f".{rest}" if rest else "")
        same_engine = name.split(".")[0] == target.split(".")[0]
        return name == target or (same_engine and _class_name(name) == _class_name(target))
    return text == target or _class_name(text) == _class_name(target)


def _installation_requirements(registration: _Registration) -> dict[str, list[str]] | None:
    """The specifiers installed libraries meet where a declaration is served: its version, and for a module
    that declares above an Operator, the operator's requires. None where its class does not write requires
    out once as a literal.
    """
    found = {registration.engine: [registration.version]}
    declaration = registration.declaration
    if layout.MODULES[declaration.plugin_module].declares_in != layout.DECLARING:
        return found
    assigned = _assigned_in_class(declaration.decorated_class, "requires")
    try:
        (requires,) = map(ast.literal_eval, assigned)
        for library, specifier in requires.items():
            found.setdefault(library, []).append(str(SpecifierSet(specifier)))
    except (AttributeError, TypeError, ValueError):
        return None
    return found


def _versions_overlap(first: dict[str, list[str]], second: dict[str, list[str]]) -> bool:
    """Can a single installation satisfy both registrations, including their operator requirements?"""
    for library in first.keys() | second.keys():
        constraints = first.get(library, []) + second.get(library, [])
        if SpecifierSet(",".join(constraints), prereleases=True).is_unsatisfiable():
            return False
    return True


def _module_constants(tree: ast.Module) -> dict[str, ast.expr]:
    """The value of each name a file assigns at its top level, annotated or not."""
    constants = {}
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value:
            for target in _targets(node):
                if isinstance(target, ast.Name):
                    constants[target.id] = node.value
    return constants


def _targets(node: ast.Assign | ast.AnnAssign) -> list[ast.expr]:
    return node.targets if isinstance(node, ast.Assign) else [node.target]


def _assigned_in_class(cls: ast.ClassDef | None, name: str) -> list[ast.expr]:
    """Each value the body of a class assigns to name."""
    return [
        node.value
        for node in getattr(cls, "body", [])
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        and node.value
        and any(isinstance(target, ast.Name) and target.id == name for target in _targets(node))
    ]


def _literal_name(cls: ast.ClassDef | None, constants: dict[str, ast.expr]) -> str | None:
    """The name a class writes out as a string in its body, or as a module constant that is one; None for
    none.
    """
    for value in _assigned_in_class(cls, "name"):
        written = constants.get(ast.unparse(value), value)
        if isinstance(written, ast.Constant) and isinstance(written.value, str):
            return written.value
    return None


def _operator_names(trees: dict[Path, ast.Module]) -> dict[Path, set[str] | None]:
    """The names of the operators each operator's directory under aklr/plugins defines in its operator.py;
    None where the file computes one.
    """
    names: dict[Path, set[str] | None] = {}
    for path, tree in trees.items():
        if path.name != layout.DECLARING or not path.is_relative_to(_PLUGINS):
            continue
        constants = _module_constants(tree)
        named = [
            _literal_name(node, constants)
            for node in ast.walk(tree)
            if isinstance(node, ast.ClassDef) and _is_operator(node) and _assigned_in_class(node, "name")
        ]
        makes_classes = any(  # type(name, bases, members)
            isinstance(node, ast.Call) and ast.unparse(node.func) == "type" and len(node.args) == 3
            for node in ast.walk(tree)
        )
        written = {name for name in named if name is not None}
        names[path.parent] = None if makes_classes or None in named else written
    return names


def _is_operator(cls: ast.ClassDef) -> bool:
    """Whether a class is an Operator, as it is written: it inherits one by name, or has a definition."""
    inherits = any(_class_name(ast.unparse(base)).endswith("Operator") for base in cls.bases)
    return inherits or bool(_assigned_in_class(cls, "definition"))


def _row_operator_errors(
    row: _Row,
    operators: dict[Path, set[str] | None],
    served_by: dict[tuple[Path, str, str], set[str | None]],
) -> list[str]:
    """What is wrong with the operators a catalog row names: a row of a model's blocks names them all."""
    if row.operators is None and row.name is not None:
        return []
    if row.path not in operators:
        return [f"{row.where}: {row.directory} has no {layout.DECLARING}, so it is no operator's directory"]
    if not row.operators:
        return [f"{row.where}: name the operators of {row.directory} in the {_OPERATOR_COLUMN} column"]
    here = operators[row.path]
    if here is None:
        return []
    errors = [
        f"{row.where}: {name} is no operator of {row.directory}{layout.DECLARING}"
        for name in row.operators
        if name not in here
    ]
    serving = served_by.get((row.catalog, row.name or "", row.directory), set())
    if serving and None not in serving and not set(row.operators) <= serving:
        errors.append(
            f"{row.where}: {row.name} is served by the operator {', '.join(sorted(map(str, serving)))},"
            f" not {', '.join(row.operators)}"
        )
    return errors


def _unlisted_served_operators(
    rows: list[_Row], served_by: dict[tuple[Path, str, str], set[str | None]]
) -> list[str]:
    """Each operator declared for a name whose rows, in a table with a column for it, name other operators."""
    named: dict[tuple[Path, str, str], set[str]] = {}
    for row in rows:
        if row.name is not None and row.operators:
            named.setdefault((row.catalog, row.name, row.directory), set()).update(row.operators)
    return [
        f"{catalog}: name {operator}, which serves {name}, in its {_OPERATOR_COLUMN} column for {directory}"
        for (catalog, name, directory), written in named.items()
        for operator in sorted(filter(None, served_by.get((catalog, name, directory), set())))
        if operator not in written
    ]


def _unlisted_block_operators(
    files: dict[Path, str], rows: list[_Row], operators: dict[Path, set[str] | None]
) -> list[str]:
    """Each operator of a model's directory that no row of a table of the model's blocks names."""
    listed = {(row.path, name) for row in rows if row.name is None for name in row.operators or ()}
    errors = []
    for catalog in sorted(path for path in files if path.name == "PLUGIN_LIST.md"):
        models = [
            Path(module)
            for module, spec in layout.MODULES.items()
            if spec.unit == "model" and Path(module).is_relative_to(_PLUGINS / catalog.parent.name)
        ]
        for directory, names in sorted(operators.items()):
            if any(directory.is_relative_to(module) for module in models):
                errors.extend(
                    f"{catalog}: add {name} of {directory}/ to a table of its model's blocks"
                    for name in sorted(names or ())
                    if (directory, name) not in listed
                )
    return errors


def _catalog_rows(catalog: Path, text: str) -> Iterator[_Row]:
    """The rows of the catalog's registration tables, a row for each name it serves, and of its tables of a
    model's blocks. Other tables, such as candidates, have another first column or no directory column.
    A row of a directory under none of its table's modules is left to _rows_outside_their_modules.
    """
    engine = catalog.parent.name
    for number, header, row, directory in _directory_rows(text):
        cell = row.get(_OPERATOR_COLUMN)
        operators = None if cell is None else tuple(n.strip("` ") for n in cell.split("、") if n.strip("` "))
        if header[0] == _BLOCK_HEADER:
            yield _Row(catalog, number, None, directory, row[header[0]], operators)
            continue
        for root, naming in _table_modules(engine, header[0]).items():
            if (_PLUGINS / engine / directory).is_relative_to(root):
                for name in _listed_name(naming, row).split("、"):
                    yield _Row(catalog, number, name.strip("` "), directory, row[header[0]], operators)


def _rows_outside_their_modules(catalog: Path, text: str) -> Iterator[str]:
    """An error for each row of a registration table whose directory is under none of the table's modules."""
    engine = catalog.parent.name
    for number, header, _, directory in _directory_rows(text):
        roots = _table_modules(engine, header[0])
        if roots and not any((_PLUGINS / engine / directory).is_relative_to(root) for root in roots):
            modules = " or ".join(f"{root.relative_to(_PLUGINS / engine)}/" for root in roots)
            yield (
                f"{catalog}:{number}: {directory} is under no module of the {header[0]} table: write a"
                f" directory under {modules}"
            )


def _directory_rows(text: str) -> Iterator[tuple[int, list[str], dict[str, str], str]]:
    """Each row of a table of text with a 算子目录 or 模型目录 column: its line, its table's header, its cells
    by column, and the directory it names.
    """
    header: list[str] = []
    for number, line in enumerate(_without_examples(text).splitlines(), 1):
        line = line.strip()
        cells = [_cell(cell) for cell in re.split(r"(?<!\\)\|", line.removeprefix("|").removesuffix("|"))]
        if not line.startswith("|"):
            header = []
        elif not header:
            header = cells
        elif set(line) - set("|-: "):
            row = dict(zip(header, cells, strict=False))
            directory = row.get("算子目录") or row.get("模型目录")
            if directory:
                yield number, header, row, directory.rstrip("/") + "/"


def _without_examples(text: str) -> str:
    """text with each fenced code block and HTML comment blank, on as many lines."""
    examples = re.compile(r"^ *(```|~~~).*?^ *\1|<!--.*?-->", re.MULTILINE | re.DOTALL)
    return examples.sub(lambda example: "\n" * example[0].count("\n"), text)


def _cell(text: str) -> str:
    """A cell of a table without its markup: a link's text for the link, and no quotes around it."""
    linked = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    return linked.replace("\\|", "|").strip().strip("`")


def _table_modules(engine: str, first_column: str) -> dict[Path, _Naming]:
    """The engine's modules whose registration table has first_column as its first column, by directory."""
    return {
        Path(module): naming
        for module, naming in _NAMING.items()
        if naming.table_header == first_column and Path(module).is_relative_to(_PLUGINS / engine)
    }


def _listed_name(naming: _Naming, row: dict[str, str]) -> str:
    """What a row of a module's registration table takes over, as the module's declarations name it."""
    name = row.get(naming.name_column or naming.table_header, "")
    if not naming.file_column:
        return name
    module = row.get(naming.file_column, "").removesuffix(".py").replace("/", ".")
    return f"{naming.namespace}{module}.{name}"


def _non_native_torch(name: str) -> str:
    """The part of a torch name that runs code other than PyTorch's own operators, or is private, or ''."""
    parts = name.split(".")
    if parts[:2] == ["torch", "ops"] and len(parts) > 2 and parts[2] not in _PYTORCH_OP_NAMESPACES:
        return ".".join(parts[:3])
    private = next(
        (
            index
            for index, part in enumerate(parts[1:], 1)
            if part.startswith("_") and not (part.startswith("__") and part.endswith("__"))
        ),
        None,
    )
    if parts[0] == "torch" and private is not None:
        return ".".join(parts[: private + 1])
    return next(
        (prefix for prefix in _REFERENCE_FORBIDDEN_TORCH if name == prefix or name.startswith(prefix + ".")),
        "",
    )


def _reference_may_import(name: str, unit: Path | None, trees: dict[Path, ast.Module]) -> bool:
    """Whether a Reference's file may import name, an absolute name; unit is its own directory."""
    parts = name.split(".")
    if unit and Path(*parts).is_relative_to(unit):
        inside = parts[len(unit.parts) :]
        for depth in range(1, len(inside)):
            if (unit / Path(*inside[:depth])).with_suffix(
                ".py"
            ) in trees:  # a file: the rest is defined in it
                inside = inside[:depth]
                break
        return "baseline" not in inside and "impls" not in inside
    if parts[0] == "torch":
        return not _non_native_torch(name)
    if any(name == module or name.startswith(f"{module}.") for module in _REFERENCE_ALLOWED_MODULES):
        return True
    return parts[0] in _REFERENCE_STDLIB


def _reference_violations(path: Path, trees: dict[Path, ast.Module], unit: Path | None) -> Iterator[str]:
    """What the file imports or calls that is not independent PyTorch: imports anywhere in it, torch names
    through their aliases and getattr, and the builtins that run code from a string.
    """
    tree = trees[path]
    for node in _running_nodes(tree):
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        for name in _imported_names(node):
            if not _reference_may_import(_absolute_name(path, name), unit, trees):
                yield f"{path}:{node.lineno}: reference code depends on {name}, use independent PyTorch"
    for line, name in sorted(set(_unsafe_uses(tree, {}, _never_true(tree)))):
        yield f"{path}:{line}: reference code depends on {name}, use independent PyTorch"


def _unsafe_uses(scope: ast.AST, outer: dict[str, str], never: set[str]) -> list[tuple[int, str]]:
    """The line and name of each use in scope, and in its functions and lambdas, that _unsafe_use rejects.

    The aliases start as outer, less the scope's parameters, and follow its bindings in source order. A
    function or lambda in scope starts with the aliases scope has at its end, as when it is called after
    its module loads.
    """
    aliases = dict(outer)
    if isinstance(scope, _SCOPES):
        aliases |= {node.arg: "" for node in ast.walk(scope.args) if isinstance(node, ast.arg)}
    found: list[tuple[int, str]] = []
    nested: list[ast.AST] = []

    def visit(node: ast.AST) -> None:
        for child in _children(node, never):
            if isinstance(child, _SCOPES):
                nested.append(child)
                if not isinstance(child, ast.Lambda) and not isinstance(node, ast.ClassDef):
                    aliases[child.name] = ""
                continue
            unsafe = _unsafe_use(child, aliases)
            if unsafe:
                found.append((child.lineno, unsafe))
            visit(child)
            _bind(child, aliases)

    visit(scope)
    for child in nested:
        found += _unsafe_uses(child, aliases, never)
    return found


def _bind(node: ast.AST, aliases: dict[str, str]) -> None:
    """Follow a binding in aliases, the full name of what each name of the file stands for: that of an
    import, or of a torch name assigned to it; "" for any other value.
    """
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        for item, name in zip(node.names, _imported_names(node), strict=True):
            if isinstance(node, ast.ImportFrom) or item.asname:
                aliases[item.asname or item.name] = name
            else:
                root = item.name.split(".")[0]
                aliases[root] = root
    elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)) and node.value:
        targets = [node.target] if isinstance(node, ast.NamedExpr) else _targets(node)
        pairs = [(target, node.value) for target in targets]
        while pairs:
            target, value = pairs.pop()
            if isinstance(target, ast.Name):
                name = _full_name(value, aliases)
                aliases[target.id] = name if name.split(".")[0] == "torch" else ""
            elif isinstance(target, (ast.Tuple, ast.List)):
                values = value.elts if isinstance(value, (ast.Tuple, ast.List)) else []
                same = len(values) == len(target.elts)
                pairs += zip(target.elts, values if same else [value] * len(target.elts), strict=True)


def _full_name(node: ast.expr, aliases: dict[str, str]) -> str:
    """The full name an expression stands for, through aliases and each getattr of a literal name:
    torch.ops.aiter for getattr(ops, "aiter") where ops is torch.ops; "" for what has none.
    """
    if isinstance(node, ast.Name):
        return aliases.get(node.id, node.id)
    if isinstance(node, ast.NamedExpr):
        return _full_name(node.value, aliases)
    if isinstance(node, ast.Attribute):
        owner, attribute = _full_name(node.value, aliases), node.attr
    elif _is_getattr(node) and isinstance(node.args[1], ast.Constant):
        owner, attribute = _full_name(node.args[0], aliases), str(node.args[1].value)
    else:
        return ""
    return f"{owner}.{attribute}" if owner else ""


def _is_getattr(node: ast.AST) -> TypeGuard[ast.Call]:
    return isinstance(node, ast.Call) and ast.unparse(node.func) == "getattr" and len(node.args) >= 2


def _unsafe_use(node: ast.AST, aliases: dict[str, str]) -> str:
    """What a node uses that runs code other than PyTorch's own operators: a builtin that runs a string, a
    torch name as _non_native_torch has it, or an operator namespace that a getattr computes; else ''.
    """
    if isinstance(node, ast.Name):
        used = isinstance(node.ctx, ast.Load) and node.id not in aliases
        return node.id if used and node.id in _REFERENCE_FORBIDDEN_BUILTINS else ""
    if _is_getattr(node) and not isinstance(node.args[1], ast.Constant):
        return "torch.ops.<computed>" if _full_name(node.args[0], aliases) == "torch.ops" else ""
    if isinstance(node, ast.Attribute) or _is_getattr(node):
        return _non_native_torch(_full_name(node, aliases))
    return ""


def _unexplained_criteria(path: Path, source: str, tree: ast.Module) -> Iterator[str]:
    """Each assignment of a local criterion with neither a comment nor a docstring right before or on it."""
    lines = source.splitlines()
    doc_ends = {
        node.end_lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    }
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        if not any(
            isinstance(call, ast.Call) and _class_name(ast.unparse(call.func)) in _CRITERION_CLASSES
            for call in ast.walk(node)
        ):
            continue
        previous = node.lineno - 2
        while previous >= 0 and not lines[previous].strip():
            previous -= 1
        if previous + 1 in doc_ends:
            continue
        nearby = lines[max(0, previous) : node.end_lineno]
        if not any(line.partition("#")[2].strip() for line in nearby):
            yield f"{path}:{node.lineno}: verify the rationale for the local criterion"


def main() -> int:
    listed = subprocess.check_output(["git", "ls-files", "-z", *map(str, _UNIT_FREE)], text=True)
    code = [Path(file) for file in listed.split("\0") if file.endswith(".py") and Path(file).is_file()]
    files = {
        path: path.read_text()
        for path in [*layout.tracked_files(), *code]
        if path.suffix == ".py" or path.name == "PLUGIN_LIST.md"
    }
    errors = run_checks(files)
    for message in errors:
        sys.stderr.write(message + "\n")
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
