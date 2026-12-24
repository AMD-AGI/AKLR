# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The rule a ``--kernel-backend tlx`` campaign keeps a round by: the kernel's entry must launch a TLX kernel and call
no library compute.

The check is static and reuses AKLR's audit reachability (``KernelSources``), so it follows the entry into the
kernel's helper modules. A TLX kernel is a ``@triton.jit`` kernel that the entry launches (``kernel[grid](...)``) and
that calls an op of ``TLX_OPS``, itself or through the ``@triton.jit`` functions it calls. Library compute is a GEMM,
convolution or attention call of torch, or any aiter call, on the host path from the entry; PyTorch glue (allocation,
views, copies, casts) passes. The check proves that the entry can launch a TLX kernel, not that every workload does.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from kernelforge.utils.loop import CampaignError

TLX_MODULE = "triton.language.extra.tlx"
# The uTLX ops that do what plain Triton cannot write: LDS slots, async copies into them and their waits, and warp-
# pipeline stages. Utilities (dtype_of, is_hip), layouts, hints and the barriers of other targets are not TLX work.
TLX_OPS = frozenset(
    {
        *(
            "local_alloc",
            "local_view",
            "local_load",
            "local_store",
            "local_slice",
            "local_trans",
            "local_reinterpret",
        ),
        *("async_load", "async_load_commit_group", "async_load_wait_group", "buffer_load_to_local"),
        "warp_pipeline_stage",
    }
)
_TLX_CALLS = frozenset(f"{TLX_MODULE}.{op}" for op in TLX_OPS)
# The entry forge_task's driver calls when the schema names none.
DEFAULT_ENTRY = "run"
_JIT = "triton.jit"
# GEMM and GEMV spellings that torch has as a function and as a tensor method; those that add to an input also have
# an in-place method.
_GEMM_ADD = ("addmm", "baddbmm", "addbmm", "addmv")
_GEMM = ("matmul", "mm", "bmm", "mv", "inner", *_GEMM_ADD)
_TORCH_COMPUTE = frozenset(
    {
        *(f"torch.{name}" for name in (*_GEMM, "tensordot", "einsum", "chain_matmul", "_scaled_mm")),
        *("torch.linalg.matmul", "torch.linalg.multi_dot"),
        *(f"torch.conv{kind}" for kind in ("1d", "2d", "3d", "_transpose1d", "_transpose2d", "_transpose3d")),
        *(f"torch.nn.functional.{name}" for name in ("linear", "bilinear", "scaled_dot_product_attention")),
        "torch.nn.functional.multi_head_attention_forward",
        *(f"torch.nn.functional.conv{kind}" for kind in ("1d", "2d", "3d", "_transpose1d", "_transpose2d")),
        "torch.nn.functional.conv_transpose3d",
    }
)
# Tensor methods that run a GEMM, whatever the receiver is named.
_GEMM_METHODS = frozenset(
    {*_GEMM, *(f"{name}_" for name in _GEMM_ADD), "__matmul__", "__rmatmul__", "__imatmul__"}
)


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


def _entry_symbol(schema: Path) -> tuple[str, str]:
    """The entry symbol of the AKLR schema that forge_task writes beside the workspace, and where it comes from."""
    if not schema.is_file():
        return DEFAULT_ENTRY, f"no {schema}: forge_task's driver calls {DEFAULT_ENTRY}"
    try:
        kernel = json.loads(schema.read_text(encoding="utf-8")).get("kernel", {})
    except ValueError as error:
        raise CampaignError(f"the TLX rule cannot read {schema}: {error}") from error
    if not isinstance(kernel, dict):
        raise CampaignError(
            f'{schema}: "kernel" is {json.dumps(kernel)}; the TLX rule reads the entry from its "entry_point"'
        )
    symbol = str(kernel.get("entry_point", "")).partition("::")[2]
    if not symbol:
        return (
            DEFAULT_ENTRY,
            f"{schema} names no kernel.entry_point: forge_task's driver calls {DEFAULT_ENTRY}",
        )
    return symbol, f"kernel.entry_point of {schema}"


def _kernel_sources_class():
    try:
        from aklr.core.validation.validators.audit._validator import KernelSources
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        try:
            from aklr.core.validation.validators.audit._validator import KernelSources
        except ImportError as error:
            raise CampaignError(
                f"the TLX rule needs AKLR's source audit, which does not import: {error}"
            ) from error
    return KernelSources


def _is_jit(graph, path: str, fn: ast.AST) -> bool:
    source = graph.parsed_sources[path]
    return isinstance(fn, ast.FunctionDef) and any(
        source.qualname(d.func if isinstance(d, ast.Call) else d) == _JIT for d in fn.decorator_list
    )


def _library_call(source, node: ast.AST) -> str | None:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
        return "the @ operator"
    if isinstance(node, ast.AugAssign) and isinstance(node.op, ast.MatMult):
        return "the @= operator"
    if not isinstance(node, ast.Call):
        return None
    qualname = source.qualname(node.func) or ""
    name = qualname
    if qualname.startswith("torch.ops."):
        # A registered op: torch.ops.aiter.<op> is aiter's, and torch.ops.aten.mm.default is torch.mm.
        namespace, _, op = qualname.removeprefix("torch.ops.").partition(".")
        name = f"{'torch' if namespace == 'aten' else namespace}.{op.partition('.')[0]}"
    if name in _TORCH_COMPUTE or name.split(".")[0] == "aiter":
        return qualname
    if isinstance(node.func, ast.Attribute) and node.func.attr in _GEMM_METHODS:
        return f".{node.func.attr}()"
    return None


def _host_functions(graph, roots) -> list[tuple[str, ast.AST]]:
    """The functions that ``roots`` reach by name on the host; a @triton.jit function is not entered."""
    todo, seen, hosts = list(roots), set(), []
    while todo:
        path, fn = todo.pop()
        if id(fn) in seen or _is_jit(graph, path, fn):
            continue
        seen.add(id(fn))
        hosts.append((path, fn))
        for node in graph.parsed_sources[path].walk(fn):
            if (
                isinstance(node, (ast.Name, ast.Attribute))
                and isinstance(node.ctx, ast.Load)
                and (definition := graph.function(path, node)) is not None
            ):
                todo.append(definition)
    return hosts


def _launched(graph, path: str, scope: ast.AST, expr: ast.expr, seen: set[int]) -> list[tuple[str, ast.AST]]:
    """The @triton.jit kernels that ``expr`` of ``kernel[grid](...)`` in ``scope`` names: a kernel, a local bound to
    one, a choice of kernels, or the result of a call, such as a ``functools.cache`` builder of a nested kernel."""
    if id(expr) in seen:
        return []
    seen.add(id(expr))
    if isinstance(expr, ast.IfExp):
        return [
            *_launched(graph, path, scope, expr.body, seen),
            *_launched(graph, path, scope, expr.orelse, seen),
        ]
    if isinstance(expr, ast.Call):
        builder = graph.function(path, expr.func)
        if builder is None:
            return []
        returns = [node.value for node in ast.walk(builder[1]) if isinstance(node, ast.Return) and node.value]
        return [kernel for value in returns for kernel in _launched(graph, *builder, value, seen)]
    if isinstance(expr, ast.Name):
        nested = [
            (path, node)
            for node in ast.walk(scope)
            if isinstance(node, ast.FunctionDef) and node.name == expr.id
        ]
        values = [node.value for node in ast.walk(scope) if _assigns(node, expr.id)]
        if nested or values:
            return [
                *(kernel for kernel in nested if _is_jit(graph, *kernel)),
                *(kernel for value in values for kernel in _launched(graph, path, scope, value, seen)),
            ]
    definition = graph.function(path, expr)
    return [definition] if definition is not None and _is_jit(graph, *definition) else []


def _assigns(node: ast.AST, name: str) -> bool:
    return isinstance(node, ast.Assign) and any(
        isinstance(t, ast.Name) and t.id == name for t in node.targets
    )


def _calls_tlx_op(graph, kernels: list[tuple[str, ast.AST]]) -> bool:
    """Whether a kernel of ``kernels``, or a @triton.jit function it names, calls an op of ``TLX_OPS``."""
    todo, seen = list(kernels), set()
    while todo:
        path, fn = todo.pop()
        if id(fn) in seen:
            continue
        seen.add(id(fn))
        source = graph.parsed_sources[path]
        for node in ast.walk(fn):
            if isinstance(node, ast.Call) and source.qualname(node.func) in _TLX_CALLS:
                return True
            if (
                isinstance(node, (ast.Name, ast.Attribute))
                and isinstance(node.ctx, ast.Load)
                and (definition := graph.function(path, node)) is not None
                and _is_jit(graph, *definition)
            ):
                todo.append(definition)
    return False


class TlxRule:
    """The TLX rule of one task. It resolves the kernel file, reads the entry from the schema and imports AKLR's
    audit once, so a task the rule cannot check stops before its first round."""

    def __init__(self, kernel_file: Path):
        kernel_file = Path(kernel_file).resolve()
        self.workspace, self.kernel = kernel_file.parent, kernel_file.name
        self.symbol, self.origin = _entry_symbol(self.workspace.parent / "schema.json")
        self.entry = f"{self.kernel}::{self.symbol}"
        self._kernel_sources_class = _kernel_sources_class()

    def violation(self) -> str:
        """Why the candidate breaks the TLX rule, as the agent reads it; "" when it keeps the rule. A kernel source
        that does not parse passes here: AKLR's validation reports it."""
        sources = _kernel_sources(self.workspace, self.kernel)
        spec = SimpleNamespace(
            sources=[SimpleNamespace(path=name, content=text) for name, text in sorted(sources.items())],
            entry_file=self.kernel,
            entry_symbol=self.symbol,
        )
        graph = self._kernel_sources_class(spec, (), (), ())
        if graph.parse_errors:
            return ""
        library = [
            f"{call} at {path}:{node.lineno}"
            for path, fn in _host_functions(graph, [(path, fn) for path, fn, _ in graph.reach()])
            for node in graph.parsed_sources[path].walk(fn)
            if (call := _library_call(graph.parsed_sources[path], node)) is not None
        ]
        entry = [(self.kernel, graph.entry)] if graph.entry is not None else []
        launched = {
            id(target[1]): target
            for path, fn in _host_functions(graph, entry)
            for node in graph.parsed_sources[path].walk(fn)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript)
            for target in _launched(graph, path, fn, node.func.value, set())
        }
        findings = []
        if not _calls_tlx_op(graph, list(launched.values())):
            names = ", ".join(sorted({fn.name for _, fn in launched.values()})) or "none"
            findings.append(
                f"{self.entry} launches no kernel that calls a TLX op (the kernels it launches: {names})"
            )
        if library:
            findings.append(f"{self.entry} calls library compute: {', '.join(sorted(library))}")
        if not findings:
            return ""
        return (
            "TLX rule: "
            + "; ".join(findings)
            + ". Do the work in a @triton.jit kernel that the entry launches and that calls TLX ops, such as "
            "tlx.local_alloc, tlx.async_load and tlx.local_load; a round that breaks this rule is not kept."
        )
