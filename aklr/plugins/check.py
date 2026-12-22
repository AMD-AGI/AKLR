# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import contextlib
import copy
import importlib
import inspect
import itertools
import json
import sys
from collections import OrderedDict
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from types import FrameType, FunctionType, MethodType, ModuleType
from typing import Any
from unittest import mock

import torch
from torch._subclasses.fake_tensor import (
    DataDependentOutputException,
    DynamicOutputShapeException,
    FakeTensorMode,
)

from aklr.core.kernel import Kernel
from aklr.core.operator import DistOperator, FixedValue, Operator, RangeValue, Tensor, Workload
from aklr.core.platform.device import arch
from aklr.core.platform.env import env_flag
from aklr.core.platform.versions import unsatisfied_requirements
from aklr.core.runtime import Choice, dispatch, torch_custom_op
from aklr.evaluation.tasks.base import outputs

PLUGINS = Path(__file__).parent
ENGINES = ("aiter", "sglang", "vllm")


@dataclass(frozen=True, kw_only=True)
class CheckResult:
    """The result of one check."""

    name: str  # the operator, the file that does not load, or the engine
    check: str  # definition, call, registration or takeover
    passed: bool | None  # None: not checked
    reason: str = ""  # why it failed, or why it was not checked


class _NotCheckedError(Exception):
    """The check cannot be made on this machine. The message says why."""


def check() -> Iterator[CheckResult]:
    """Checks every plugin, whether or not its operators have kernels. Yields each result once it is known."""
    operators: list[type[Operator]] = []
    for file in sorted(PLUGINS.rglob("operator.py")):
        name = ".".join(("aklr.plugins", *file.relative_to(PLUGINS).with_suffix("").parts))
        try:
            module = importlib.import_module(name)
        except Exception as e:  # noqa: BLE001 - whatever a plugin's file raises is the finding
            yield CheckResult(name=name, check="definition", passed=False, reason=_describe(e))
            continue
        operators += _operators_defined_in(module)

    for operator in operators:
        yield _run_check(operator.name, "definition", _check_definition, operator)
    for operator in operators:
        yield _run_check(operator.name, "call", _check_call, operator)

    registered = []
    for engine in ENGINES:
        result = _run_check(engine, "registration", _register_plugin, engine)
        yield result
        if result.passed:
            registered.append(engine)

    takeovers = _find_takeovers(registered, operators)
    for operator in operators:
        engine = operator.__module__.split(".")[2]  # aklr.plugins.<engine>
        if engine in registered:
            yield _run_check(operator.name, "takeover", _check_takeover, operator, takeovers.get(operator))


def _run_check(name: str, check_name: str, run: Callable[..., None], *args: Any) -> CheckResult:
    try:
        run(*args)
    except _NotCheckedError as e:
        return CheckResult(name=name, check=check_name, passed=None, reason=str(e))
    except Exception as e:  # noqa: BLE001 - whatever a plugin or an engine raises is the finding
        return CheckResult(name=name, check=check_name, passed=False, reason=_describe(e))
    return CheckResult(name=name, check=check_name, passed=True)


def _describe(error: Exception) -> str:
    return f"{type(error).__name__}: {str(error)[:500]}"


def _operators_defined_in(module: ModuleType) -> list[type[Operator]]:
    """The operators of a module. Imported ones and shared base classes are left out."""
    return [
        value
        for value in vars(module).values()
        if isinstance(value, type)
        and issubclass(value, Operator)
        and value.__module__ == module.__name__
        and hasattr(value, "definition")
    ]


# ---- definition: is the operator declared consistently? ----


def _check_definition(operator: type[Operator]) -> None:
    _check_input_order(operator)
    _check_criteria_names(operator)


def _check_input_order(operator: type[Operator]) -> None:
    """Required inputs come before optional ones, where the runtime makes a torch custom op.

    Wrong:  inputs = {"norm_weight": optional, "q_weight": required}
    Why:    the custom op's signature would be f(norm_weight=None, q_weight), which Python refuses.
    """
    definition = operator.definition
    returns_an_input = bool(definition.inputs.keys() & definition.outputs.keys())
    has_optional_output = any(output.optional for output in definition.outputs.values())
    if returns_an_input or has_optional_output:  # the runtime makes no custom op of these
        return
    first_optional = None
    for name, arg in definition.inputs.items():
        if arg.optional:
            first_optional = first_optional or name
        elif first_optional is not None:
            raise ValueError(f"required input {name!r} comes after optional input {first_optional!r}")


def _check_criteria_names(operator: type[Operator]) -> None:
    """The reference's criteria name every mutable tensor, and no other.

    Wrong:  only `out` is mutable, criteria = {"out": ..., "weight": ...}
    Why:    `weight` is never written, so comparing it says nothing about the result.
    """
    definition = operator.definition
    mutable = {
        name
        for name, arg in (definition.inputs | definition.outputs).items()
        if isinstance(arg, Tensor) and arg.mutable
    }
    compared = set(operator.reference.criteria)
    if compared != mutable:
        raise ValueError(f"criteria compare {sorted(compared)}, the mutable tensors are {sorted(mutable)}")


# ---- call: does the reference do what the definition says? ----


def _check_call(operator: type[Operator]) -> None:
    """Runs the reference on the operator's smallest workloads. Without a GPU the tensors are fake: they
    have a shape and no data, so a workload of tens of GB can be checked too.
    """
    for workload in _smallest_workloads(operator):
        with _gpu_or_fake_tensors():
            try:
                _check_reference(operator, _make_inputs(operator, workload))
            except (DataDependentOutputException, DynamicOutputShapeException):
                raise _NotCheckedError("it reads the values of a tensor, which needs a GPU") from None


def _check_reference(operator: type[Operator], inputs: dict[str, Any]) -> None:
    read_only = [
        name
        for name, arg in operator.definition.inputs.items()
        if isinstance(arg, Tensor) and not arg.mutable and inputs[name] is not None
    ]
    versions = {name: inputs[name]._version for name in read_only}  # torch counts the writes to a tensor
    returned = outputs(operator, operator.reference().run(**inputs))
    _check_read_only_inputs(inputs, versions)
    _check_returned_inputs(inputs, returned)
    _check_inferred_outputs(operator, inputs, returned)


def _check_read_only_inputs(inputs: dict[str, Any], versions: dict[str, int]) -> None:
    """An input not marked mutable is not written.

    Wrong:  def run(self, x, out): return out.copy_(x.mul_(2))
    Why:    mul_ changes x, which the engine may still use.
    """
    written = [name for name, version in versions.items() if inputs[name]._version != version]
    if written:
        raise ValueError(f"inputs {written} are written, but are not marked mutable")


def _check_returned_inputs(inputs: dict[str, Any], returned: dict[str, Any]) -> None:
    """An output that is also an input is returned as the very tensor given.

    Wrong:  def run(self, x, out): return x * 2
    Right:  def run(self, x, out): return out.copy_(x * 2)
    Why:    the engine reads its own `out`, which the first leaves unwritten.
    """
    for name in inputs.keys() & returned.keys():
        if inputs[name] is not None and returned[name] is not inputs[name]:
            raise ValueError(f"{name!r} is returned as a new tensor, not as the one given")


def _check_inferred_outputs(
    operator: type[Operator], inputs: dict[str, Any], returned: dict[str, Any]
) -> None:
    """infer_outputs gives the shapes and dtypes the reference returns.

    Wrong:  infer_outputs says [tokens, 4], run returns [tokens, 5]
    Why:    torch.compile makes the code after the operator for [tokens, 4].
    """
    try:
        custom_op = torch_custom_op(operator, operator.reference().run, f"{operator.name}_check")
    except NotImplementedError:  # it returns an input, which a custom op may not
        return
    if custom_op is None:  # torch.compile never asks for its outputs
        return
    for name, inferred in operator.infer_outputs(inputs).items():
        said, actual = (inferred.shape, inferred.dtype), (returned[name].shape, returned[name].dtype)
        if said != actual:
            raise ValueError(f"infer_outputs says {name!r} is {said}, the reference returns {actual}")


# ---- registration: does the engine accept the plugin? ----


def _register_plugin(engine: str) -> None:
    """Registers the plugin in this process, as the engine does when it starts."""
    if find_spec(engine) is None:
        raise _NotCheckedError(f"{engine} is not installed")
    if not (env_flag("AKLR_PLUGIN") and env_flag(f"AKLR_PLUGIN_{engine.upper()}")):
        raise _NotCheckedError(f"AKLR_PLUGIN or AKLR_PLUGIN_{engine.upper()} is 0")
    if engine == "aiter":
        _register_aiter_provider()
        return
    importlib.import_module(f"aklr.plugins.{engine}").register()
    if engine == "sglang":
        from sglang.srt.plugins.hook_registry import HookRegistry

        HookRegistry.apply_hooks()


def _register_aiter_provider() -> None:
    if find_spec("aiter.plugin") is None:
        raise _NotCheckedError("this aiter has no plugin interface, which 0.1.30 added")
    from aiter import plugin

    from aklr.plugins.aiter import enable_aiter_provider

    enable_aiter_provider("aklr check")
    if "aklr" not in [provider["name"] for provider in plugin.status()["providers"]]:
        raise RuntimeError(
            "aiter did not load AKLR's provider: install aklr with pip, so that aiter finds it"
        )


# ---- takeover: does the engine get the same result with AKLR in place? ----


@dataclass(frozen=True, kw_only=True)
class _Takeover:
    """What an operator takes over: a function of an engine, or a class, by a subclass of it."""

    requires: tuple[dict[str, str], ...]
    subclass: type | None = None  # None for a function


def _find_takeovers(engines: list[str], operators: list[type[Operator]]) -> dict[type[Operator], _Takeover]:
    """What each operator takes over, from the declarations in the plugins of these engines."""
    functions: list[tuple[str, str, type[Operator]]] = []  # engine, its versions, operator
    classes: list[tuple[str, str, type]] = []  # engine, its versions, subclass
    if "aiter" in engines:
        from aklr.plugins import aiter as aiter_ops

        functions += [("aiter", op.version, op.operator) for op in aiter_ops.declared()]
    if "sglang" in engines:
        from aklr.plugins.sglang import kernels as sglang_kernels
        from aklr.plugins.sglang import layers as sglang_layers

        functions += [("sglang", kernel.version, kernel.operator) for kernel in sglang_kernels.declared()]
        classes += [("sglang", layer.version, layer.cls) for layer in sglang_layers.declared()]
    if "vllm" in engines:
        from aklr.plugins.vllm import custom_ops, pluggable_layers

        classes += [("vllm", op.version, op.cls) for op in custom_ops.declared()]
        classes += [("vllm", layer.version, layer.cls) for layer in pluggable_layers.declared()]

    takeovers = {
        operator: _Takeover(requires=({engine: version}, operator.requires))
        for engine, version, operator in functions
    }
    for operator, (engine, version, subclass) in itertools.product(operators, classes):
        if _uses(subclass, operator):
            requires = ({engine: version}, operator.requires)
            takeovers[operator] = _Takeover(requires=requires, subclass=subclass)
    return takeovers


def _uses(subclass: type, operator: type[Operator]) -> bool:
    """Whether a subclass serves an operator: it is in the operator's directory, and names the operator in
    a method, as in dispatcher(operator.SiluAndMul, ...).
    """
    if subclass.__module__.rpartition(".")[0] != operator.__module__.rpartition(".")[0]:
        return False
    methods = [value for value in vars(subclass).values() if isinstance(value, FunctionType)]
    return any(operator.__name__ in method.__code__.co_names for method in methods)


def _check_takeover(operator: type[Operator], takeover: _Takeover | None) -> None:
    if takeover is None:
        raise _NotCheckedError("it is part of a model, which only runs in a server")
    unsatisfied = [text for requires in takeover.requires for text in unsatisfied_requirements(requires)]
    if unsatisfied:
        raise _NotCheckedError("; ".join(dict.fromkeys(unsatisfied)))
    if not torch.cuda.is_available():
        raise _NotCheckedError("the engine's code needs a GPU")
    for workload in _smallest_workloads(operator):
        with _gpu_or_fake_tensors():
            inputs = _make_inputs(operator, workload)
        if takeover.subclass is None:
            _check_function(operator, inputs)
        else:
            _check_subclass(operator, takeover.subclass, inputs)


def _check_function(operator: type[Operator], inputs: dict[str, Any]) -> None:
    """The engine's function reaches AKLR, and returns the same structure with a kernel as without one.
    The baseline calls that function, so it goes through AKLR here.

    Wrong:  mla_decode_fwd returns (None, lse), with a kernel it returns lse
    Why:    the engine unpacks two values.
    """
    baseline = operator.baseline()
    with _without_kernel(operator):
        expected = baseline.run(**copy.deepcopy(inputs))
    with _reference_as_kernel(operator) as kernel_calls:
        returned = baseline.run(**copy.deepcopy(inputs))
    _check_same_structure(returned, expected, "with a kernel")
    if not kernel_calls:
        raise ValueError("the engine's function never reaches AKLR's kernel")


# ---- takeover of a class ----


@dataclass(frozen=True, kw_only=True)
class _EngineCall:
    """A call the engine makes of a method that AKLR's subclass overrides."""

    subclass: type
    method: str
    layer: Any  # the object the method is called on
    args: tuple[Any, ...]
    kwargs: dict[str, Any]

    def run_engine(self, *, compiled: bool) -> Any:
        """The engine's own method, even where the object is of AKLR's subclass."""
        original = getattr(_engine_class(self.subclass), self.method)
        return self._run(MethodType(original, self.layer), compiled)

    def run_aklr(self, *, compiled: bool) -> Any:
        """AKLR's method, on the same object where the engine built it of AKLR's subclass."""
        layer = self.layer if isinstance(self.layer, self.subclass) else _build(self.subclass)
        return self._run(getattr(layer, self.method), compiled)

    def _run(self, method: Callable[..., Any], compiled: bool) -> Any:
        args, kwargs = copy.deepcopy((self.args, self.kwargs))
        if not compiled:
            return method(*args, **kwargs)
        torch.compiler.reset()
        whole = torch.compile(
            lambda *args, **kwargs: method(*args, **kwargs), backend=_check_shapes_backend, fullgraph=True
        )
        return whole(*args, **kwargs)


def _engine_class(subclass: type) -> type:
    """The engine's class. Lint makes sure that it is the subclass's only base."""
    return subclass.__mro__[1]


def _build(subclass: type) -> Any:
    """An object of the subclass, for a baseline that builds the engine's own class."""
    parameters = inspect.signature(_engine_class(subclass)).parameters.values()
    if any(p.default is p.empty and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in parameters):
        raise _NotCheckedError(
            f"building {subclass.__name__} takes arguments that the baseline does not give"
        )
    return subclass()


def _check_subclass(operator: type[Operator], subclass: type, inputs: dict[str, Any]) -> None:
    """AKLR's subclass can stand in for the engine's class, with a kernel, without one, and for calls the
    operator does not support.
    """
    call = _record_engine_call(operator, subclass, inputs)
    if call is None:
        raise _NotCheckedError(f"the baseline calls no method that {subclass.__name__} overrides")
    _check_with_kernel(operator, call)
    _check_fallback(operator, call, "without a kernel")
    for change, changed_inputs in _unsupported_inputs(operator, inputs):
        try:
            unsupported_call = _record_engine_call(operator, subclass, changed_inputs)
        except Exception:  # noqa: BLE001 - the engine refuses these inputs too, so it never passes them
            continue
        if unsupported_call is not None:
            _check_fallback(operator, unsupported_call, change)


def _check_with_kernel(operator: type[Operator], call: _EngineCall) -> None:
    """With a kernel, the subclass returns the structure that the engine's class returns.

    Wrong:  GateLinear returns (y, None), the subclass returns y
    Why:    the engine unpacks two values.
    """
    expected = call.run_engine(compiled=False)
    with _reference_as_kernel(operator) as kernel_calls:
        _check_same_structure(call.run_aklr(compiled=False), expected, "with a kernel")
        if not kernel_calls:
            raise ValueError(f"{call.subclass.__name__}.{call.method} never reaches AKLR's kernel")
        _check_same_structure(call.run_aklr(compiled=True), expected, "with a kernel, compiled")


def _check_fallback(operator: type[Operator], call: _EngineCall, case: str) -> None:
    """Without a kernel to run, the subclass returns the engine's own result, compiled or not.

    Wrong:  a router with a shared expert returns 5 columns, and is handed to a dispatcher that infers 4
    Right:  if self.num_fused_shared_experts != 0: return super().forward(...)
    Why:    torch.compile makes the code after the router for 4 columns.
    """
    with _without_kernel(operator):
        _check_fallback_result(call, call.run_engine(compiled=False), case, compiled=False)
        try:
            expected = call.run_engine(compiled=True)
        except Exception:  # noqa: BLE001 - the engine's own method does not compile, so there is no result
            return
        _check_fallback_result(call, expected, f"{case}, compiled", compiled=True)


def _check_fallback_result(call: _EngineCall, expected: Any, case: str, *, compiled: bool) -> None:
    try:
        returned = call.run_aklr(compiled=compiled)
    except _NotCheckedError:
        raise
    except Exception as e:
        raise ValueError(
            f"{case}: the engine's class runs, {call.subclass.__name__} raises {_describe(e)}"
        ) from e
    _check_same_structure(returned, expected, case)
    if not _same_numbers(returned, expected):
        raise ValueError(f"{case}: the result is not the engine's")


def _record_engine_call(
    operator: type[Operator], subclass: type, inputs: dict[str, Any]
) -> _EngineCall | None:
    """Runs the baseline, and records its first call of a method that the subclass overrides. None where it
    calls none. A profiler sees the call, as a baseline may have kept the method since before.
    """
    engine_class = _engine_class(subclass)
    overridden = {}  # the method's name, by the code of the engine's method
    for name, value in vars(subclass).items():
        code = getattr(getattr(engine_class, name, None), "__code__", None)
        if isinstance(value, FunctionType) and not name.startswith("__") and code is not None:
            overridden[code] = name
    recorded: list[_EngineCall] = []

    def record(frame: FrameType, event: str, _: Any) -> None:
        if recorded or event != "call" or frame.f_code not in overridden:
            return
        names, varargs, keywords, values = inspect.getargvalues(frame)
        layer, *args = (values[name] for name in names)
        if not isinstance(layer, engine_class):
            return
        call = _EngineCall(
            subclass=subclass,
            method=overridden[frame.f_code],
            layer=layer,
            args=(*args, *(values[varargs] if varargs else ())),
            kwargs=dict(values[keywords]) if keywords else {},
        )
        recorded.append(call)

    previous = sys.getprofile()
    with _without_kernel(operator):
        sys.setprofile(record)
        try:
            operator.baseline().run(**copy.deepcopy(inputs))
        finally:
            sys.setprofile(previous)
    return recorded[0] if recorded else None


def _unsupported_inputs(
    operator: type[Operator], inputs: dict[str, Any]
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Inputs the operator does not support, each with one input changed, and the change in words.

    For example "bias = None", "x with one more axis", "num_fused_shared_experts = 1".
    """
    for name, arg in operator.definition.inputs.items():
        value = inputs[name]
        changes: dict[str, Any] = {}
        if isinstance(arg, Tensor):
            if value is not None:
                changes[f"{name} = None"] = None
                changes[f"{name} with one more axis"] = value[None]
                if value.is_floating_point():
                    changes[f"{name} in float32"] = value.float()
        elif not arg.values:  # it takes any value
            continue
        elif arg.type is bool:
            changes[f"{name} = {not value}"] = not value
        elif arg.type is int:
            changes[f"{name} = {max(arg.values) + 1}"] = max(arg.values) + 1
        elif arg.type is torch.dtype:
            changes |= {f"{name} = {dtype}": dtype for dtype in (torch.bfloat16, torch.float32)}
        for change, changed_value in changes.items():
            changed_inputs = inputs | {name: changed_value}
            if not operator.supports(changed_inputs):
                yield change, changed_inputs


def _check_shapes_backend(graph: torch.fx.GraphModule, _: list[Any]) -> Callable[..., Any]:
    """A torch.compile backend that runs the graph as it is, and raises where an op returns another shape or
    dtype than torch.compile was told. A real backend would go wrong there without a word.
    """

    class CheckedGraph(torch.fx.Interpreter):
        def run_node(self, n: torch.fx.Node) -> Any:
            returned = super().run_node(n)
            told = n.meta.get("example_value")
            if n.op == "call_function" and told is not None and _structure(told) != _structure(returned):
                raise ValueError(
                    f"torch.compile was told that {n.target} returns {_structure(told)},"
                    f" it returned {_structure(returned)}"
                )
            return returned

    return CheckedGraph(graph).run


# ---- the reference in the place of a kernel ----


@contextlib.contextmanager
def _without_kernel(operator: type[Operator]) -> Iterator[None]:
    """Meanwhile the runtime finds no kernel for the operator."""
    with _runtime_picks(operator, None):
        yield


@contextlib.contextmanager
def _reference_as_kernel(operator: type[Operator]) -> Iterator[list[dict[str, Any]]]:
    """Meanwhile the runtime picks the reference as the operator's kernel, so an operator without a kernel is
    checked too. Gives the list of the calls that reach it.
    """
    calls: list[dict[str, Any]] = []

    def run(*args: Any, **kwargs: Any) -> Any:
        call = operator.definition.bind(args, kwargs)
        calls.append(call)
        return operator.reference().run(**call)

    kernel = Kernel(
        id="00000000",
        operator=operator.name,
        description="the reference",
        authors=(),
        arch="",
        workloads=(),
        language="",
        requires={},
        entry="",
        sources={},
    )
    with _runtime_picks(operator, Choice(kernel=kernel, run=run)):
        yield calls


@contextlib.contextmanager
def _runtime_picks(operator: type[Operator], choice: Choice | None) -> Iterator[None]:
    """Meanwhile the runtime picks this for the calls the operator supports. Its tables are put back after."""
    choose = dispatch._choose

    def choose_ours(asked: type[Operator], call: dict[str, Any], device: torch.device) -> Choice | None:
        if asked is not operator:
            return choose(asked, call, device)
        return choice if operator.supports(call) else None

    with (
        mock.patch.object(dispatch, "_choose", choose_ours),
        mock.patch.object(dispatch, "_choices", OrderedDict()),
        mock.patch.dict(dispatch._has_kernels, {operator: choice is not None}),
    ):
        yield


# ---- comparing results ----


def _structure(value: Any) -> Any:
    """What the caller of a function relies on beside the numbers. (y, None) gives ((shape, dtype), None)."""
    if isinstance(value, torch.Tensor):
        return tuple(value.shape), value.dtype
    if isinstance(value, tuple | list):
        return tuple(_structure(item) for item in value)
    return None if value is None else type(value)


def _check_same_structure(returned: Any, expected: Any, case: str) -> None:
    if _structure(returned) != _structure(expected):
        raise ValueError(f"{case}: returns {_structure(returned)}, the engine returns {_structure(expected)}")


def _same_numbers(value: Any, other: Any) -> bool:
    """Whether two results of the same structure are equal up to rounding."""
    if isinstance(value, torch.Tensor):
        return torch.allclose(value.double(), other.double(), rtol=1e-2, atol=1e-2, equal_nan=True)
    if isinstance(value, tuple | list):
        return all(map(_same_numbers, value, other))
    return bool(value == other)


# ---- the inputs the checks run on ----


def _smallest_workloads(operator: type[Operator]) -> list[Workload]:
    """One workload for each set of dtypes and scalars, the smallest there is. They are read from the
    operator's workloads/ and from its kernels.
    """
    if issubclass(operator, DistOperator):
        raise _NotCheckedError("it runs on several GPUs")
    directory = Path(inspect.getfile(operator)).parent
    smallest: dict[str, Workload] = {}
    for file in sorted([*directory.glob("workloads/*.json"), *directory.glob("impls/*/*.json")]):
        for data in json.loads(file.read_text())["workloads"]:
            if data["operator"] != operator.name:
                continue
            try:
                workload = operator.workload_from_json(data)
            except ValueError as e:
                raise ValueError(f"{file.relative_to(directory)}: {e}") from e
            dtypes_and_scalars = json.dumps(workload.to_json()["inputs"], sort_keys=True)
            known = smallest.get(dtypes_and_scalars)
            if known is None or _size(workload) < _size(known):
                smallest[dtypes_and_scalars] = workload
    if not smallest:
        raise _NotCheckedError("it has no workload, neither in workloads/ nor in a kernel")
    runnable = [workload for inputs, workload in smallest.items() if not _needs_another_gpu(inputs)]
    if not runnable:
        raise _NotCheckedError("its workloads use the fp8 format of another GPU")
    return runnable


def _needs_another_gpu(dtypes_and_scalars: str) -> bool:
    """Whether a workload is in the fp8 format of the other arch: gfx942 has e4m3fnuz, gfx950 e4m3fn."""
    if not torch.cuda.is_available():
        return False
    others = {"gfx942": '"float8_e4m3fn"', "gfx950": '"float8_e4m3fnuz"'}
    return others[arch(torch.cuda.current_device())] in dtypes_and_scalars


def _size(workload: Workload) -> int:
    """The sum of the axes, a range counted at its largest."""
    fixed = sum(axis.size for axis in workload.axes.values() if isinstance(axis, FixedValue))
    return fixed + sum(axis.max for axis in workload.axes.values() if isinstance(axis, RangeValue))


def _make_inputs(operator: type[Operator], workload: Workload) -> dict[str, Any]:
    try:
        return operator.inputs_from_workload(workload, seed=0)[0]
    except ModuleNotFoundError as e:
        if e.name is None or e.name.partition(".")[0] not in ENGINES:
            raise
        raise _NotCheckedError(f"making its inputs needs {e.name}, which is not installed") from None


@contextlib.contextmanager
def _gpu_or_fake_tensors() -> Iterator[None]:
    """Meanwhile new tensors are on the GPU. Without a GPU they are fake."""
    if not torch.cuda.is_available():
        with FakeTensorMode():
            yield
        return
    previous = torch.get_default_device()
    torch.set_default_device("cuda")
    try:
        yield
    finally:
        torch.set_default_device(previous)
