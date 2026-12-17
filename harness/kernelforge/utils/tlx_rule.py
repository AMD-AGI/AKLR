# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The rule a ``--kernel-backend tlx`` campaign keeps a round by: the kernel's entry must reach a TLX kernel and no
library compute.

The check is static and reuses AKLR's audit reachability (``KernelSources``), so it reads the entry the schema names
and follows calls into the kernel's helper modules. A TLX kernel is a ``@triton.jit`` function that uses a name bound
to ``triton.language.extra.tlx``. Library compute is a GEMM, convolution or attention call of torch, or any aiter
call, on the host path from the entry; PyTorch glue (allocation, views, copies, casts) passes. The check proves that a
TLX kernel is reachable, not that every workload runs it.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from types import SimpleNamespace

TLX_MODULE = "triton.language.extra.tlx"
_JIT = "triton.jit"
_TORCH_COMPUTE = frozenset(
    {
        *("torch.matmul", "torch.mm", "torch.bmm", "torch.addmm", "torch.baddbmm", "torch.einsum"),
        *("torch._scaled_mm", "torch.conv1d", "torch.conv2d", "torch.conv3d"),
        *(f"torch.nn.functional.{name}" for name in ("linear", "bilinear", "scaled_dot_product_attention")),
        *(f"torch.nn.functional.conv{kind}" for kind in ("1d", "2d", "3d", "_transpose1d", "_transpose2d")),
        "torch.nn.functional.conv_transpose3d",
    }
)
# Tensor methods that run a GEMM, whatever the receiver is named.
_GEMM_METHODS = frozenset({"matmul", "mm", "bmm", "addmm", "baddbmm", "__matmul__"})


def _kernel_sources(workspace: Path, kernel: str) -> dict[str, str]:
    """``kernel`` and every module it imports relatively, transitively, as the AKLR driver publishes them."""
    sources: dict[str, str] = {}
    pending = [kernel]
    while pending:
        name = pending.pop()
        path = workspace / name
        if name in sources or not path.is_file():
            continue
        sources[name] = path.read_text(encoding="utf-8")
        try:
            tree = ast.parse(sources[name])
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                pending += [
                    f"{module}.py"
                    for module in ([node.module] if node.module else [a.name for a in node.names])
                ]
    return sources


def _entry_symbol(workspace: Path) -> str:
    """The entry symbol of the AKLR schema that forge_task writes beside the workspace; "" when there is none."""
    schema = workspace.parent / "schema.json"
    if not schema.is_file():
        return ""
    return str(
        json.loads(schema.read_text(encoding="utf-8")).get("kernel", {}).get("entry_point", "")
    ).partition("::")[2]


def _kernel_sources_class():
    try:
        from aklr.core.validation.validators.audit._validator import KernelSources
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        from aklr.core.validation.validators.audit._validator import KernelSources
    return KernelSources


def _is_jit(source, fn: ast.AST) -> bool:
    return any(source.qualname(d.func if isinstance(d, ast.Call) else d) == _JIT for d in fn.decorator_list)


def _library_call(source, node: ast.AST) -> str | None:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
        return "the @ operator"
    if not isinstance(node, ast.Call):
        return None
    qualname = source.qualname(node.func) or ""
    if qualname in _TORCH_COMPUTE or qualname.split(".")[0] == "aiter":
        return qualname
    if isinstance(node.func, ast.Attribute) and node.func.attr in _GEMM_METHODS:
        return f".{node.func.attr}()"
    return None


def tlx_rule_violation(workspace: Path, kernel: str = "kernel.py") -> str:
    """Why the candidate in ``workspace`` breaks the TLX rule, as the agent reads it; "" when it keeps the rule.

    The entry is the schema's (``<workspace>/../schema.json``); without a schema, every public function of ``kernel``
    is an entry. A kernel source that does not parse passes here: AKLR's validation reports it.
    """
    sources = _kernel_sources(workspace, kernel)
    symbol = _entry_symbol(workspace)
    spec = SimpleNamespace(
        sources=[SimpleNamespace(path=name, content=text) for name, text in sorted(sources.items())],
        entry_file=kernel,
        entry_symbol=symbol,
    )
    graph = _kernel_sources_class()(spec, (), (), ())
    if graph.parse_errors:
        return ""
    todo = [(path, fn) for path, fn, _ in graph.reach()]
    if not symbol:
        todo += [(kernel, fn) for name, fn in graph.defs.get(kernel, {}).items() if not name.startswith("_")]
    seen: set[int] = set()
    jit: list[tuple[str, ast.AST]] = []
    library: list[str] = []
    while todo:
        path, fn = todo.pop()
        if id(fn) in seen:
            continue
        seen.add(id(fn))
        source = graph.parsed_sources[path]
        device = _is_jit(source, fn)
        if device:
            jit.append((path, fn))
        for node in ast.walk(fn):
            if not device and (call := _library_call(source, node)) is not None:
                library.append(f"{call} at {path}:{node.lineno}")
            if (
                isinstance(node, (ast.Name, ast.Attribute))
                and isinstance(node.ctx, ast.Load)
                and (definition := graph.function(path, node)) is not None
            ):
                todo.append(definition)
    uses_tlx = [
        fn.name
        for path, fn in jit
        if any(
            isinstance(node, (ast.Name, ast.Attribute))
            and f"{graph.parsed_sources[path].qualname(node)}.".startswith(f"{TLX_MODULE}.")
            for node in ast.walk(fn)
        )
    ]
    entry = f"{kernel}::{symbol}" if symbol else f"the public functions of {kernel}"
    findings = []
    if not uses_tlx:
        plain = ", ".join(sorted({fn.name for _, fn in jit})) or "none"
        findings.append(f"{entry} reaches no TLX kernel (its @triton.jit kernels: {plain})")
    if library:
        findings.append(f"{entry} calls library compute: {', '.join(sorted(library))}")
    if not findings:
        return ""
    return (
        "TLX rule: "
        + "; ".join(findings)
        + ". Do the work in a kernel that uses tlx ops (triton.language.extra.tlx) "
        "and that the entry calls; a round that breaks this rule is not kept."
    )
