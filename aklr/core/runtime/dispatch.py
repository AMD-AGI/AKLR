# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import inspect
import itertools
import re
import types
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import torch

from aklr.core.kernel import Kernel, build
from aklr.core.operator import Definition, Operator, Tensor
from aklr.core.platform.device import arch, machine
from aklr.core.runtime.table import Row, read_table

MAX_CHOICES = 1_000_000  # choices kept: past it the one longest unused is dropped


@dataclass(frozen=True, kw_only=True)
class Choice:
    """The kernel picked for a call, and its function, which builds the kernel when first called."""

    kernel: Kernel
    run: Callable[..., Any]


_tables: dict[tuple[type[Operator], str, str], tuple[Row, ...]] = {}  # by operator, arch and machine
_has_kernels: dict[type[Operator], bool] = {}  # whether the operator has a kernel on any GPU here
# by operator and fingerprint, the one longest unused first
_choices: OrderedDict[tuple[type[Operator], tuple[Any, ...]], Choice | None] = OrderedDict()
_runs: dict[str, Callable[..., Any]] = {}  # a kernel's function, by its code hash
_dispatcher_count = itertools.count()  # numbers dispatcher's custom ops
_dispatchers: list[tuple[type[Operator], str]] = []  # whose compiled code may be a custom op, and its name


def select(operator: type[Operator], args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> Choice | None:
    """The kernel for this call: the fastest of those qualified here on a workload containing it, None where
    there is none. It runs and builds nothing.
    """
    if torch.compiler.is_compiling():  # no pick is to be fixed in compiled code
        return None
    call = operator.definition.bind(args, kwargs)
    if not _has_kernel(operator):  # before the call is looked at: an engine asks at every call
        return None
    key = (operator, operator.fingerprint(call))
    if key in _choices:
        _choices.move_to_end(key)
        return _choices[key]
    device = _device(call)
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():  # first seen in a capture: its kernel is not compiled
            return None
    choice = _choices[key] = _choose(operator, call, device)
    if len(_choices) > MAX_CHOICES:
        _choices.popitem(last=False)
    return choice


def dispatcher(operator: type[Operator], fallback: Callable[..., Any]) -> Callable[..., Any]:
    """The operator's function: the kernel select picks for a call, else fallback.

    Under torch.compile it is a torch custom op, so the pick is made at each call and not compiled in. The
    compiler fuses nothing across a custom op, so an operator without a kernel here is its fallback, traced
    as the engine's own code is.
    """

    def plain(*args: Any, **kwargs: Any) -> Any:
        choice = select(operator, args, kwargs)
        return (fallback if choice is None else choice.run)(*args, **kwargs)

    # a custom op of its own name: torch keeps one to a name, and each dispatcher has its own fallback
    name = f"{operator.name}_dispatcher{next(_dispatcher_count)}"
    op = torch_custom_op(operator, plain, name)
    if op is None:  # compiled code then runs the fallback
        return plain
    _dispatchers.append((operator, name))

    def function(*args: Any, **kwargs: Any) -> Any:
        if not torch.compiler.is_compiling():
            return plain(*args, **kwargs)
        return (op if _has_kernel(operator) else fallback)(*args, **kwargs)

    return function


@torch.compiler.assume_constant_result  # type: ignore[untyped-decorator]  # torch's decorator has no types
def _has_kernel(operator: type[Operator]) -> bool:
    """Whether the operator has a kernel to pick on any GPU here. Read once a process; the compiler runs it
    and keeps the answer.
    """
    if operator not in _has_kernels:
        gpus = [torch.device("cuda", index) for index in range(torch.cuda.device_count())]
        _has_kernels[operator] = any(_table(operator, gpu) for gpu in gpus)
    return _has_kernels[operator]


def custom_ops_in_compiled_code() -> list[str]:
    """The names of the custom ops the dispatchers made so far are in compiled code: those of operators with
    a kernel here. For an engine that keeps compiled code on disk: it is of other code once this changes.
    """
    return [name for operator, name in _dispatchers if _has_kernel(operator)]


def torch_custom_op(operator: type[Operator], fn: Callable[..., Any], name: str) -> Callable[..., Any] | None:
    """fn as a torch custom op, aklr::<name>: the compiler takes it whole and learns its outputs from
    infer_outputs. None for an operator with an optional output, which torch has no custom op for.
    """
    definition = operator.definition
    if any(output.optional for output in definition.outputs.values()):
        return None
    if definition.inputs.keys() & definition.outputs.keys():
        raise NotImplementedError(
            f"{operator.name} returns an input it writes into, which a custom op may not"
        )

    def body(*args: Any, **kwargs: Any) -> Any:  # a function of its own to set the signature on
        return fn(*args, **kwargs)

    body.__signature__ = _signature(definition)  # type: ignore[attr-defined]  # a function's type has none
    mutable = [key for key, arg in definition.inputs.items() if isinstance(arg, Tensor) and arg.mutable]
    identifier = re.sub(r"\W", "_", name)  # aiter.gemm@2 -> aiter_gemm_2
    op = torch.library.custom_op(f"aklr::{identifier}", body, mutates_args=mutable)

    @op.register_fake
    def fake(*args: Any, **kwargs: Any) -> Any:
        call = definition.bind(args, kwargs)
        device = _device(call)
        outputs = [
            torch.empty(out.shape, dtype=out.dtype, device=device)
            for out in operator.infer_outputs(call).values()
        ]
        if len(outputs) == 1:
            return outputs[0]
        return tuple(outputs) or None  # no output: the function returns nothing

    return op


def _choose(operator: type[Operator], call: dict[str, Any], device: torch.device) -> Choice | None:
    """The choice for a call select has not seen."""
    if not operator.supports(call):
        return None
    workload = operator.workload_from_call(call)
    rows = [row for row in _table(operator, device) if row.workload.contains(workload)]
    # a workload fixed in full first: its speedup was measured at this call's sizes
    rows = [row for row in rows if operator.is_fixed(row.workload)] or rows
    if not rows:
        return None
    kernel = max(rows, key=lambda row: row.speedup).kernel
    code_hash = kernel.code_hash()  # not its id: two kernels may have one
    if code_hash not in _runs:
        _runs[code_hash] = _built_on_first_call(kernel)
    return Choice(kernel=kernel, run=_runs[code_hash])


def _table(operator: type[Operator], device: torch.device) -> tuple[Row, ...]:
    """The operator's table on the device, which is that of every device of its arch and machine."""
    key = (operator, arch(device), machine(device))
    if key not in _tables:
        _tables[key] = read_table(operator, device)
    return _tables[key]


def _device(call: dict[str, Any]) -> torch.device:
    """The device of the call's first tensor on a GPU."""
    return next(value.device for value in call.values() if isinstance(value, torch.Tensor) and value.is_cuda)


def _built_on_first_call(kernel: Kernel) -> Callable[..., Any]:
    """The kernel's function, which builds the kernel when first called."""
    function: Callable[..., Any] | None = None

    def run(*args: Any, **kwargs: Any) -> Any:
        nonlocal function
        if function is None:
            function = build(kernel)
        return function(*args, **kwargs)

    return run


def _signature(definition: Definition) -> inspect.Signature:
    """The function's signature, typed for torch to read the custom op's schema off."""
    parameters = []
    for name, arg in definition.inputs.items():
        kind = torch.Tensor if isinstance(arg, Tensor) else arg.type
        default = None if isinstance(arg, Tensor) else arg.default
        parameters.append(
            inspect.Parameter(
                name,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                annotation=kind | None if arg.optional and default is None else kind,
                default=default if arg.optional else inspect.Parameter.empty,
            )
        )
    count = len(definition.outputs)
    returns = torch.Tensor if count == 1 else types.GenericAlias(tuple, (torch.Tensor,) * count)
    return inspect.Signature(parameters, return_annotation=returns)
