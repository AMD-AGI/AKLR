# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import ast
import contextlib
import copy
import copyreg
import functools
import importlib
import inspect
import json
import warnings
from collections import OrderedDict
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from importlib.metadata import entry_points
from importlib.util import find_spec
from pathlib import Path
from types import CodeType, FunctionType, ModuleType
from typing import Any
from unittest import mock

import torch
from torch._dynamo.exc import Unsupported
from torch._subclasses.fake_tensor import (
    DataDependentOutputException,
    DynamicOutputShapeException,
    FakeTensorMode,
)

from aklr.core.kernel import Kernel
from aklr.core.operator import (
    Criterion,
    DistOperator,
    FixedValue,
    Operator,
    RangeValue,
    Reference,
    Scalar,
    Tensor,
    Workload,
)
from aklr.core.platform.device import arch
from aklr.core.platform.env import env_flag
from aklr.core.platform.versions import unsatisfied_requirements
from aklr.core.runtime import Choice, dispatch
from aklr.evaluation.processes import Processes
from aklr.evaluation.tasks import base
from aklr.evaluation.tasks.base import outputs

PLUGINS = Path(__file__).parent
ENGINES = ("aiter", "sglang", "vllm")


@dataclass(frozen=True, kw_only=True)
class CheckResult:
    """The result of one check."""

    name: str  # the operator, the file that does not load, or the engine
    check: str  # definition, call, registration, takeover or baseline
    passed: bool | None  # None: not checked
    reason: str = ""  # why it failed, why it was not checked, or what was left out


class _NotCheckedError(Exception):
    """The check cannot be made on this machine. The message says why."""


def check() -> Iterator[CheckResult]:
    """Checks every plugin, whether or not its operators have kernels. Yields each result once it is known."""
    operators: list[type[Operator]] = []
    for file in sorted(PLUGINS.rglob("operator.py")):
        name = ".".join(("aklr.plugins", *file.relative_to(PLUGINS).with_suffix("").parts))
        try:
            defined = _operators_defined_in(importlib.import_module(name))
        except Exception as e:  # noqa: BLE001 - whatever a plugin's file raises is the finding
            yield CheckResult(name=name, check="definition", passed=False, reason=_describe(e))
            continue
        result = _run_check(name, "definition", _check_names, file.parent, defined, operators)
        if not result.passed:
            yield result
        operators += defined

    for operator in operators:
        yield _run_check(operator.name, "definition", _check_definition, operator)
    for operator in operators:
        yield _run_check(operator.name, "call", _check_call, operator)
    for engine in ENGINES:
        yield from _check_engine(engine, [op for op in operators if _engine_of(op) == engine])


def _engine_of(operator: type[Operator]) -> str:
    return operator.__module__.split(".")[2]  # aklr.plugins.<engine>


def _run_check(name: str, check_name: str, run: Callable[..., None], *args: Any) -> CheckResult:
    try:
        run(*args)
    except _NotCheckedError as e:
        return CheckResult(name=name, check=check_name, passed=None, reason=str(e))
    except torch.OutOfMemoryError as e:
        reason = f"this GPU has too little memory: {_describe(e)}"
        return CheckResult(name=name, check=check_name, passed=None, reason=reason)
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
        and hasattr(value, "name")
    ]


# ---- definition: is the operator declared consistently? ----


def _check_names(directory: Path, defined: list[type[Operator]], others: list[type[Operator]]) -> None:
    """An operator's name is its own, and the workloads in its directory are of operators defined there.

    Wrong:  workloads/a.json has "operator": "vllm.gelu@2", operator.py defines vllm.gelu@1
    Why:    nothing ever runs that workload.
    """
    names = [operator.name for operator in defined]
    taken = {operator.name for operator in others}
    repeated = [name for name in names if name in taken or names.count(name) > 1]
    if repeated:
        raise ValueError(f"another operator is named {repeated[0]!r} too")
    for file in sorted(directory.glob("workloads/*.json")):
        for data in _workloads_in(file):
            if data.get("operator") not in names:
                named = data.get("operator")
                raise ValueError(f"workloads/{file.name}: no operator here is named {named!r}")


def _check_definition(operator: type[Operator]) -> None:
    _check_signatures(operator)
    _check_input_order(operator)
    _check_criteria_names(operator)
    _check_criteria_dtypes(operator)
    _check_workload_files(operator)
    _check_dispatcher_calls(operator)
    _check_fallback_defaults(operator)


def _check_signatures(operator: type[Operator]) -> None:
    """The baseline and the reference take the definition's inputs by name, the initializer a seed.

    Wrong:  inputs = {"x": ..., "eps": ...}, def run(self, x)
    Why:    Evaluation calls run(x=..., eps=...).
    """
    inputs = dict.fromkeys(operator.definition.inputs)
    for owner in (operator.baseline, operator.reference):
        try:
            inspect.signature(owner.run).bind(*_self_argument(owner, "run"), **inputs)
        except TypeError as e:
            raise ValueError(f"{owner.__name__}.run: {e}") from None
    initializer = operator.initializer
    try:
        inspect.signature(initializer.generate).bind(*_self_argument(initializer, "generate"), None, 0)
    except TypeError as e:
        raise ValueError(f"{initializer.__name__}.generate: {e}") from None


def _self_argument(owner: type, method: str) -> tuple[None, ...]:
    """What stands for self in a method's signature: nothing for a staticmethod or a classmethod."""
    without_self = isinstance(inspect.getattr_static(owner, method), staticmethod | classmethod)
    return () if without_self else (None,)


def _check_input_order(operator: type[Operator]) -> None:
    """Required inputs come before optional ones, where the runtime makes a torch custom op.

    Wrong:  inputs = {"norm_weight": optional, "q_weight": required}
    Why:    the custom op's signature would be f(norm_weight=None, q_weight), which Python refuses.
    """
    definition = operator.definition
    if not _has_custom_op(operator):
        return
    first_optional = None
    for name, arg in definition.inputs.items():
        if arg.optional:
            first_optional = first_optional or name
        elif first_optional is not None:
            raise ValueError(f"required input {name!r} comes after optional input {first_optional!r}")


def _has_custom_op(operator: type[Operator]) -> bool:
    """Whether the runtime makes a torch custom op of the operator: not where it has an optional output, or
    returns an input it writes.
    """
    definition = operator.definition
    has_optional_output = any(output.optional for output in definition.outputs.values())
    return not has_optional_output and not definition.inputs.keys() & definition.outputs.keys()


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


def _check_criteria_dtypes(operator: type[Operator]) -> None:
    """The reference has a criterion for every dtype a tensor may have. One that overrides check compares in
    its own way.

    Wrong:  out may be float16 or bfloat16, criteria = {"out": {torch.float16: ...}}
    Why:    a kernel's bfloat16 result cannot be compared.
    """
    if operator.reference.check is not Reference.check:
        return
    definition = operator.definition
    for name, arg in (definition.inputs | definition.outputs).items():
        if not isinstance(arg, Tensor) or not arg.mutable:
            continue
        by_dtype = operator.reference.criteria[name]
        for dtype in arg.dtypes:
            if not isinstance(by_dtype.get(dtype), Criterion):
                raise ValueError(f"criteria have none for {name!r} in {dtype}")


def _check_workload_files(operator: type[Operator]) -> None:
    """Every workload in workloads/ is one the definition allows."""
    for file, data in _workload_files(operator, "workloads/*.json"):
        _read_workload(operator, file, data)


def _check_dispatcher_calls(operator: type[Operator]) -> None:
    """The plugin passes a dispatcher every required input. Read from the source, so no engine is needed. A
    call with *args is left to the takeover check.

    Wrong:  inputs = {"x": ..., "eps": ...}, self._dispatch(x)
    Why:    the call raises once the engine makes it.
    """
    for file in sorted(Path(inspect.getfile(operator)).parent.glob("*.py")):
        source = file.read_text()
        if "dispatcher" not in source:
            continue
        tree = ast.parse(source)
        classes = [node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]
        scopes: list[ast.Module | ast.ClassDef] = [tree, *classes]
        for scope in scopes:
            for call in _dispatcher_calls(scope, operator.__name__):
                named = {keyword.arg: None for keyword in call.keywords if keyword.arg}
                try:
                    operator.definition.bind(tuple(call.args), named)
                except TypeError as e:
                    raise ValueError(f"{file.name}:{call.lineno}: {e}") from None


def _dispatcher_calls(scope: ast.Module | ast.ClassDef, operator_name: str) -> list[ast.Call]:
    """The calls in a file or a class of a dispatcher kept for the operator, as self._dispatch(x, eps), and of
    one just made, as dispatcher(...)(x, eps).

    Left out:  self._dispatch = dispatcher(Fp8, ...) in one branch, dispatcher(Mxfp4, ...) in another
    Why:       which of the two a call reaches cannot be read from the source.
    """
    kept: dict[str, list[bool]] = {}  # for each place, whether each value put there is the dispatcher
    for node in ast.walk(scope):
        if isinstance(node, ast.Assign | ast.AnnAssign | ast.NamedExpr | ast.AugAssign) and node.value:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                kept.setdefault(ast.unparse(target), []).append(_makes_dispatcher(node.value, operator_name))
        elif isinstance(node, ast.arg):  # a parameter of the name is another value
            kept.setdefault(node.arg, []).append(False)
    if isinstance(scope, ast.Module):  # self is another object in each class
        kept = {place: made for place, made in kept.items() if place.isidentifier()}
    return [
        node
        for node in ast.walk(scope)
        if isinstance(node, ast.Call)
        and (all(kept.get(ast.unparse(node.func), [False])) or _makes_dispatcher(node.func, operator_name))
        and not any(isinstance(arg, ast.Starred) for arg in node.args)
        and all(keyword.arg for keyword in node.keywords)
    ]


def _check_fallback_defaults(operator: type[Operator]) -> None:
    """A dispatcher's fallback leaves out each optional input at the value the operator does. Read from the
    source: a fallback that is not a lambda or a function of the file is left to the takeover check.

    Wrong:  inputs = {"x": ..., "scale": optional}, fallback=lambda x, scale: ...
    Right:  fallback=lambda x, scale=None: ...
    Why:    torch.compile leaves out the arguments at the end that equal their defaults.
    """
    if not _has_custom_op(operator):
        return
    for file in sorted(Path(inspect.getfile(operator)).parent.glob("*.py")):
        source = file.read_text()
        if "dispatcher" not in source:
            continue
        tree = ast.parse(source)
        functions = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and _makes_dispatcher(node, operator.__name__):
                fallback = _written_fallback(node, functions)
                error = _wrong_default(operator, fallback.args) if fallback else ""
                if error:
                    raise ValueError(f"{file.name}:{node.lineno}: the fallback's {error}")


def _written_fallback(
    made: ast.Call, functions: list[ast.FunctionDef]
) -> ast.FunctionDef | ast.Lambda | None:
    """The fallback of dispatcher(operator, fallback): a lambda, or the function of the name that is defined
    last before it. None where the file does not write it out.
    """
    given = [*made.args[1:2], *(keyword.value for keyword in made.keywords if keyword.arg == "fallback")]
    if given and isinstance(given[0], ast.Lambda):
        return given[0]
    name = ast.unparse(given[0]) if given else ""
    before = [function for function in functions if function.name == name and function.lineno < made.lineno]
    return max(before, key=lambda function: function.lineno, default=None)


def _wrong_default(operator: type[Operator], parameters: ast.arguments) -> str:
    """The first parameter that does not stand for its optional input when left out, and why; "" for none."""
    names = [parameter.arg for parameter in (*parameters.posonlyargs, *parameters.args)]
    without_default = len(names) - len(parameters.defaults)
    for place, (name, arg) in enumerate(zip(names, operator.definition.inputs.values(), strict=False)):
        if not arg.optional:
            continue
        expected = arg.default if isinstance(arg, Scalar) else None
        if place < without_default:
            return f"{name!r} has no default, the operator leaves it out at {expected!r}"
        default = parameters.defaults[place - without_default]
        if isinstance(default, ast.Constant) and default.value != expected:
            return f"{name!r} is {default.value!r} by default, the operator leaves it out at {expected!r}"
    return ""


def _makes_dispatcher(value: ast.expr, operator_name: str) -> bool:
    """Whether an expression is dispatcher(<the operator>, ...)."""
    if not isinstance(value, ast.Call) or ast.unparse(value.func).rpartition(".")[2] != "dispatcher":
        return False
    operators = [*value.args[:1], *(keyword.value for keyword in value.keywords if keyword.arg == "operator")]
    return [ast.unparse(each).rpartition(".")[2] for each in operators] == [operator_name]


# ---- call: does the reference do what the definition says? ----


def _check_call(operator: type[Operator]) -> None:
    """Runs the reference on the operator's smallest workloads. Without a GPU the tensors are fake: they
    have a shape and no data, so a workload of tens of GB can be checked too.
    """
    for workload in _smallest_workloads(operator):
        with _gpu_or_fake_tensors():
            with _fake_tensor_limits():
                inputs = _make_inputs(operator, workload)
            _check_reference(operator, inputs)


@contextlib.contextmanager
def _fake_tensor_limits() -> Iterator[None]:
    """Without a GPU, code of an operator that raises may be right: a fake tensor has no values, and not all
    that a real one can do. With one, what it raises is the finding.
    """
    try:
        yield
    except _NotCheckedError:
        raise
    except (DataDependentOutputException, DynamicOutputShapeException):
        raise _NotCheckedError("it reads the values of a tensor, which needs a GPU") from None
    except Exception as e:
        if torch.cuda.is_available() or not isinstance(
            e, RuntimeError | AssertionError | NotImplementedError
        ):
            raise
        raise _NotCheckedError(
            f"without a GPU, on tensors without values, it raises {_describe(e)}"
        ) from None


def _check_reference(operator: type[Operator], inputs: dict[str, Any]) -> None:
    read_only = [
        name
        for name, arg in operator.definition.inputs.items()
        if isinstance(arg, Tensor)
        and not arg.mutable
        and inputs[name] is not None
        and not inputs[name].is_inference()  # one made in inference mode counts no writes
    ]
    versions = {name: inputs[name]._version for name in read_only}  # torch counts the writes to a tensor
    with _fake_tensor_limits():
        result = operator.reference().run(**inputs)
    returned = outputs(operator, result)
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
    if not _has_custom_op(operator):  # torch.compile never asks for its outputs
        return
    all_inferred = operator.infer_outputs(inputs)
    if list(all_inferred) != list(returned):
        raise ValueError(f"infer_outputs gives {list(all_inferred)}, the definition has {list(returned)}")
    for name, inferred in all_inferred.items():
        said, actual = (inferred.shape, inferred.dtype), (returned[name].shape, returned[name].dtype)
        if said != actual:
            raise ValueError(f"infer_outputs says {name!r} is {said}, the reference returns {actual}")


# ---- registration: does the engine accept the plugin? ----


def _import_engine(engine: str) -> None:
    """An engine that does not load here says nothing about AKLR's plugin."""
    if find_spec(engine) is None:
        raise _NotCheckedError(f"{engine} is not installed")
    try:
        importlib.import_module(engine)
    except Exception as e:  # noqa: BLE001 - the engine's own failure, whatever it is
        raise _NotCheckedError(f"{engine} does not load here: {_describe(e)}") from None


def _register_plugin(engine: str) -> None:
    """Registers the plugin in this process, as the engine does when it starts."""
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
    if not entry_points(group="aiter.plugins", name="aklr"):
        raise _NotCheckedError("aklr is not installed with pip, so aiter cannot find its provider")
    from aiter import plugin

    from aklr.plugins.aiter import enable_aiter_provider

    enable_aiter_provider("aklr check")
    if "aklr" not in [provider["name"] for provider in plugin.status()["providers"]]:
        raise RuntimeError("aiter did not load AKLR's provider")


# ---- takeover: does the engine get the same result with AKLR in place? ----


def _check_engine(engine: str, operators: list[type[Operator]]) -> Iterator[CheckResult]:
    """Registers an engine's plugin, then checks what each operator takes over."""
    process = _EngineProcess(engine)
    try:
        registration = process.registration()
        yield registration
        if registration.passed:
            for operator in operators:
                yield _check_operator_takeover(process, operator)
                if _choices(operator):
                    yield _check_operator_baseline(process, operator)
    finally:
        process.close()


class _EngineProcess:
    """A process with the engine's plugin registered. An engine may bring its process down with inputs it does
    not expect; a new process then takes the next call. Without a GPU no engine code runs, so this process
    does.
    """

    def __init__(self, engine: str) -> None:
        self._engine = engine
        self._processes: Processes | None = None

    def registration(self) -> CheckResult:
        """Loads the engine, then registers the plugin with it. A process that dies loading the engine is the
        engine's failure, one that dies registering is the plugin's.
        """
        if torch.cuda.is_available() and find_spec(self._engine) is not None:
            self._processes = Processes([0], distributed=False)
        for step, passed_if_died in ((_import_engine, None), (_register_plugin, False)):
            run = functools.partial(_run_check, self._engine, "registration", step, self._engine)
            outcome = [run()] if self._processes is None else self._processes.call(run)
            if isinstance(outcome, Exception):
                self.close()
                return CheckResult(
                    name=self._engine, check="registration", passed=passed_if_died, reason=str(outcome)
                )
            result = outcome[0]
            if not result.passed:
                break
        return result

    def call(self, fn: Callable[[], Any]) -> Any:
        """What fn returned. An exception where the process died."""
        if not torch.cuda.is_available():
            return fn()
        if self._processes is None:
            self.registration()
        if self._processes is None:
            return RuntimeError(f"{self._engine}'s plugin does not register again")
        outcome = self._processes.call(fn)
        if isinstance(outcome, Exception):
            self.close()
            return outcome
        return outcome[0]

    def close(self) -> None:
        if self._processes is not None:
            self._processes.close()
            self._processes = None


def _check_operator_takeover(process: _EngineProcess, operator: type[Operator]) -> CheckResult:
    """The results of an operator's cases as one. A case whose process died says nothing about the plugin, as
    the engine may die of the same inputs: it is left out, and named.
    """
    result = functools.partial(CheckResult, name=operator.name, check="takeover")
    cases = process.call(functools.partial(_list_cases, operator))
    if isinstance(cases, Exception):
        return result(passed=None, reason=f"making its inputs: {cases}")
    if isinstance(cases, CheckResult):
        return cases
    left_out = []
    for number, change in cases:
        case = functools.partial(
            _run_check, operator.name, "takeover", _check_takeover, operator, number, change
        )
        outcome = process.call(case)
        if isinstance(outcome, Exception):
            left_out.append(f"{change or 'its workload'}: {outcome}")
            if not change:
                return result(passed=None, reason=left_out[-1])
        elif not outcome.passed:
            return outcome  # type: ignore[no-any-return]  # what _run_check returned in the process
    return result(passed=True, reason=f"left out {'; '.join(left_out)}" if left_out else "")


def _list_cases(operator: type[Operator]) -> list[tuple[int, str]] | CheckResult:
    """The operator's cases: a workload's number, and the change to its inputs, "" for none."""
    cases: list[tuple[int, str]] = []

    def collect() -> None:
        takeover = _find_takeover(operator)
        for number, workload in enumerate(_smallest_workloads(operator)):
            cases.append((number, ""))
            if takeover.subclasses:
                with _gpu_or_fake_tensors():
                    inputs = _make_inputs(operator, workload)
                cases.extend((number, change) for change in _changed_inputs(operator, inputs))

    result = _run_check(operator.name, "takeover", collect)
    return cases if result.passed else result


@dataclass(frozen=True, kw_only=True)
class _Takeover:
    """What an operator takes over: a function of an engine, or classes, each by a subclass of it."""

    subclasses: tuple[type, ...] = ()  # none for a function


def _find_takeover(operator: type[Operator]) -> _Takeover:
    """What the operator takes over in the engine installed, from the declarations in its plugin. Raises
    _NotCheckedError where it cannot be checked here.
    """
    engine = _engine_of(operator)
    functions, classes = _declarations(engine)
    declared: list[tuple[type | None, str]] = [
        (None, version) for served, version in functions if served is operator
    ]
    declared += [(subclass, version) for subclass, version in classes if _uses(subclass, operator)]
    if not declared:
        raise _NotCheckedError("no function or class of the engine is declared for it, as for a model's")
    unsatisfied = {version: unsatisfied_requirements({engine: version}) for _, version in declared}
    here = [taken for taken, version in declared if not unsatisfied[version]]
    missed = unsatisfied_requirements(operator.requires)
    if (
        not here
    ):  # a declaration for another version of the engine is not served, and one that is may be there
        missed = [text for texts in unsatisfied.values() for text in texts] + missed
    if missed:
        raise _NotCheckedError("; ".join(dict.fromkeys(missed)))
    if not torch.cuda.is_available():
        raise _NotCheckedError("the engine's code needs a GPU")
    return _Takeover(subclasses=tuple(taken for taken in here if taken is not None))


def _declarations(engine: str) -> tuple[list[tuple[type[Operator], str]], list[tuple[type, str]]]:
    """The operators an engine's plugin declares for functions, and the subclasses it declares for classes,
    each with the engine's versions.
    """
    if engine == "aiter":
        from aklr.plugins import aiter as aiter_ops

        return [(op.operator, op.version) for op in aiter_ops.declared()], []
    if engine == "sglang":
        from aklr.plugins.sglang import kernels, layers

        functions = [(kernel.operator, kernel.version) for kernel in kernels.declared()]
        return functions, [(layer.cls, layer.version) for layer in layers.declared()]
    from aklr.plugins.vllm import custom_ops, pluggable_layers

    ops = [(op.cls, op.version) for op in custom_ops.declared()]
    return [], ops + [(layer.cls, layer.version) for layer in pluggable_layers.declared()]


def _uses(subclass: type, operator: type[Operator]) -> bool:
    """Whether a subclass serves an operator: it is in the operator's directory, and names the operator in
    a method, as in dispatcher(operator.SiluAndMul, ...).
    """
    if subclass.__module__.rpartition(".")[0] != operator.__module__.rpartition(".")[0]:
        return False
    methods = [value for value in vars(subclass).values() if isinstance(value, FunctionType)]
    return any(operator.__name__ in _names_in(method.__code__) for method in methods)


def _names_in(code: CodeType) -> set[str]:
    """The names a function's code uses, those in the functions inside it too."""
    inner = [_names_in(const) for const in code.co_consts if isinstance(const, CodeType)]
    return set(code.co_names).union(*inner)


def _check_takeover(operator: type[Operator], number: int, change: str) -> None:
    """One case: the operator's workload of this number, with this change to its inputs."""
    takeover = _find_takeover(operator)
    _watch_engine_methods(_engine_of(operator))
    with _gpu_or_fake_tensors():
        inputs = _make_inputs(operator, _smallest_workloads(operator)[number])
    if takeover.subclasses:
        _check_subclasses(operator, takeover.subclasses, inputs, change)
    else:
        _check_function(operator, inputs)


def _check_function(operator: type[Operator], inputs: dict[str, Any]) -> None:
    """The engine's function returns the same structure with a kernel as without one. The baseline calls
    that function, so it goes through AKLR here.

    Wrong:  mla_decode_fwd returns (None, lse), with a kernel it returns lse
    Why:    the engine unpacks two values.
    """
    baseline = operator.baseline()
    with _without_kernel(operator):
        try:
            expected = baseline.run(**copy.deepcopy(inputs))
        except Exception as e:  # noqa: BLE001 - the engine's own function, whatever it raises
            raise _NotCheckedError(f"the baseline raises without AKLR's kernel: {_describe(e)}") from None
    with _reference_as_kernel(operator) as kernel_calls:
        returned = baseline.run(**copy.deepcopy(inputs))
    if not kernel_calls:
        raise _NotCheckedError("the baseline's call does not come to AKLR")
    _check_same_structure(returned, expected, "with a kernel")


def _forms(operator: type[Operator], inputs: dict[str, Any]) -> range:
    """The numbers of the forms a kernel may return its result in, for these inputs."""
    return range(len(_returned_forms(operator, operator.reference().run(**copy.deepcopy(inputs)))))


# ---- takeover of a class ----

_watchers: list[Callable[[Any, tuple[Any, ...], dict[str, Any]], None]] = []  # told of each engine call


def _watch_engine_methods(engine: str) -> None:
    """From now on _watchers are told of each call of a method that AKLR's subclasses override. Done before
    any baseline runs, as a baseline may keep the method it first gets.
    """
    for subclass, _ in _declarations(engine)[1]:
        for name in _overridden_methods(subclass):
            _watch_method(_engine_class(subclass), name)


def _watch_method(engine_class: type, name: str) -> None:
    owner = next(cls for cls in engine_class.__mro__ if name in vars(cls))
    original = vars(owner)[name]
    if hasattr(original, "_aklr_watched"):
        return

    @functools.wraps(original)
    def watched(*args: Any, **kwargs: Any) -> Any:
        if _watchers:
            _watchers[-1](watched, args, kwargs)
        return original(*args, **kwargs)

    watched._aklr_watched = True  # type: ignore[attr-defined]  # a mark of ours on a function
    setattr(owner, name, watched)


def _overridden_methods(subclass: type) -> list[str]:
    """The engine's methods that AKLR's subclass overrides, without __init__ and the like."""
    return [
        name
        for name, value in vars(subclass).items()
        if isinstance(value, FunctionType)
        and not name.startswith("__")
        and isinstance(getattr(_engine_class(subclass), name, None), FunctionType)
    ]


def _engine_class(subclass: type) -> type:
    """The engine's class. Lint makes sure that it is the subclass's only base."""
    return subclass.__mro__[1]


@dataclass(frozen=True, kw_only=True)
class _EngineCall:
    """A call the engine makes of a method that AKLR's subclass overrides. Each run of it is on copies of the
    object and the arguments, as a method may write into both.
    """

    subclass: type
    method: str
    layer: Any  # the object the method is called on, or what a baseline passes in its place
    args: tuple[Any, ...]
    kwargs: dict[str, Any]

    @property
    def on_engine_object(self) -> bool:
        return isinstance(self.layer, _engine_class(self.subclass))

    def arguments(self) -> dict[str, Any]:
        """The arguments by the names of the method's parameters."""
        signature = inspect.signature(getattr(_engine_class(self.subclass), self.method))
        return dict(signature.bind(self.layer, *self.args, **self.kwargs).arguments)

    def run_engine(self, *, compiled: bool) -> Any:
        """The engine's own method, even where the object is of AKLR's subclass. What it raises is no finding
        about the plugin.
        """
        layer, args, kwargs = self._copies()
        original = getattr(_engine_class(self.subclass), self.method)
        try:
            return _run(lambda *args, **kwargs: original(layer, *args, **kwargs), args, kwargs, compiled)
        except Exception as e:  # noqa: BLE001 - the engine's own failure, whatever it is
            raise _NotCheckedError(f"the engine's own {self.method} raises {_describe(e)}") from None

    def run_aklr(self, *, compiled: bool) -> Any:
        """AKLR's method, on an object of its subclass in the state of the engine's."""
        layer, args, kwargs = self._copies()
        try:
            ours = _as_subclass(self.subclass, layer)
            return _run(getattr(ours, self.method), args, kwargs, compiled)
        except AttributeError as e:
            if self.on_engine_object:
                raise
            raise _NotCheckedError(f"the baseline builds no {self.subclass.__name__}: {e}") from None

    def _copies(self) -> tuple[Any, tuple[Any, ...], dict[str, Any]]:
        try:
            with _copied_as_they_are():
                return copy.deepcopy((self.layer, self.args, self.kwargs))
        except (TypeError, RuntimeError) as e:
            raise _NotCheckedError(f"the engine's object cannot be copied: {e}") from None


@contextlib.contextmanager
def _copied_as_they_are() -> Iterator[None]:
    """Meanwhile a copy is of its original's class, and made without the class's __new__. vLLM's makes an
    object of AKLR's subclass in the place of its own class, and its parameters' takes other arguments.
    """

    def new_object(cls: type, *args: Any) -> Any:
        try:
            return object.__new__(cls)
        except TypeError:  # a tuple, a dict and the like
            return cls.__new__(cls, *args)

    def copy_parameter(parameter: torch.nn.Parameter, memo: dict[int, Any]) -> Any:
        if id(parameter) not in memo:
            data = parameter.detach().clone()
            copied = torch.Tensor._make_subclass(type(parameter), data, parameter.requires_grad)
            vars(copied).update(vars(parameter))
            memo[id(parameter)] = copied
        return memo[id(parameter)]

    with (
        mock.patch.object(copyreg, "__newobj__", new_object),
        mock.patch.object(torch.nn.Parameter, "__deepcopy__", copy_parameter),
    ):
        yield


def _run(method: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any], compiled: bool) -> Any:
    if not compiled:
        return method(*args, **kwargs)
    torch.compiler.reset()
    whole = torch.compile(
        lambda *args, **kwargs: method(*args, **kwargs), backend=_check_shapes_backend, fullgraph=True
    )
    return whole(*args, **kwargs)


def _as_subclass(subclass: type, layer: Any) -> Any:
    """An object of AKLR's subclass with the attributes of layer. The subclass's own __init__ runs, and in
    place of the engine's, which takes a model's config, the attributes are put in.
    """

    def take_attributes(self: Any, *_: Any, **__: Any) -> None:
        if isinstance(self, torch.nn.Module):
            torch.nn.Module.__init__(self)
        vars(self).update({} if layer is None else vars(layer))

    ours: Any = object.__new__(subclass)
    with mock.patch.object(_engine_class(subclass), "__init__", take_attributes):
        try:
            inspect.signature(ours.__init__).bind()
        except TypeError as e:
            raise _NotCheckedError(f"building {subclass.__name__}: {e}") from None
        ours.__init__()
    return ours


class _BaselineError(_NotCheckedError):
    """The baseline raises, before it gets to the engine's method or in it."""


def _at_engine_call(
    operator: type[Operator],
    subclass: type,
    inputs: dict[str, Any],
    examine: Callable[[_EngineCall], None],
) -> bool:
    """Runs the baseline, and has examine look at its first call of a method that the subclass overrides,
    while the baseline is in it: what the engine has set up for the call is still there. False where the
    baseline calls none.
    """
    methods = {getattr(_engine_class(subclass), name): name for name in _overridden_methods(subclass)}
    raised: list[Exception] = []
    reached = False

    def on_call(function: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        nonlocal reached
        if function not in methods:
            return
        _watchers.clear()
        reached = True
        layer, *rest = args
        call = _EngineCall(
            subclass=subclass, method=methods[function], layer=layer, args=tuple(rest), kwargs=kwargs
        )
        try:
            examine(call)
        except Exception as e:  # noqa: BLE001 - raised below, out of the baseline's reach
            raised.append(e)

    _watchers.append(on_call)
    try:
        with _without_kernel(operator), torch.no_grad():
            operator.baseline().run(**copy.deepcopy(inputs))
    except Exception as e:  # after the call, what the baseline does with the result is its own affair
        if not reached:
            raise _BaselineError(f"the baseline raises {_describe(e)}") from e
    finally:
        _watchers.clear()
    if raised:
        raise raised[0]
    return reached


def _check_subclasses(
    operator: type[Operator], subclasses: tuple[type, ...], inputs: dict[str, Any], change: str
) -> None:
    """Each subclass can stand in for the engine's class, with a kernel, without one, and for calls the
    operator does not support.
    """
    not_reached = []
    for subclass in subclasses:
        if change:
            _check_changed_inputs(operator, subclass, inputs, change)
        elif not _at_engine_call(
            operator, subclass, inputs, functools.partial(_check_call_of, operator, inputs)
        ):
            not_reached.append(subclass.__name__)
    if not_reached:
        raise _NotCheckedError(f"the baseline calls no method that {', '.join(not_reached)} overrides")


def _check_call_of(operator: type[Operator], inputs: dict[str, Any], call: _EngineCall) -> None:
    _check_fallback(operator, call, "without a kernel")
    _check_with_kernel(operator, inputs, call)


def _check_changed_inputs(
    operator: type[Operator], subclass: type, inputs: dict[str, Any], change: str
) -> None:
    """As _check_call_of, for inputs with one change. Only where the engine may make such a call: its own
    method runs on it, and a tensor that is None is optional to the operator or to the method.
    """
    changed_inputs = _changed_inputs(operator, inputs)[change]
    before: dict[str, Any] = {}
    _at_engine_call(operator, subclass, inputs, lambda call: before.update(call.arguments()))

    def examine(call: _EngineCall) -> None:
        try:
            call.run_engine(compiled=False)
        except Exception:  # noqa: BLE001 - the engine refuses these inputs, so it never passes them
            return
        name = next(name for name, value in changed_inputs.items() if value is not inputs[name])
        is_none = changed_inputs[name] is None
        if is_none and not operator.definition.inputs[name].optional and not _allows_none(call, before):
            return
        if not operator.supports(changed_inputs):
            _check_fallback(operator, call, change)
        else:
            _check_call_of(operator, changed_inputs, call)

    try:
        _at_engine_call(operator, subclass, changed_inputs, examine)
    except _BaselineError:  # the engine refuses these inputs
        return


def _allows_none(call: _EngineCall, before: dict[str, Any]) -> bool:
    """Whether the arguments that are None now, and were not before, are ones the engine's method declares
    optional, as in def forward(self, x, bias: torch.Tensor | None).
    """
    parameters = inspect.signature(getattr(_engine_class(call.subclass), call.method)).parameters
    now_none = [
        name for name, value in call.arguments().items() if value is None and before.get(name) is not None
    ]
    return bool(now_none) and all(
        parameters[name].default is None or "None" in str(parameters[name].annotation) for name in now_none
    )


def _check_with_kernel(operator: type[Operator], inputs: dict[str, Any], call: _EngineCall) -> None:
    """With a kernel, the subclass returns the structure that the engine's class returns.

    Wrong:  GateLinear returns (y, None), a kernel may return y, and the subclass passes it on
    Why:    the engine unpacks two values.
    """
    expected = call.run_engine(compiled=False)
    for form in _forms(operator, inputs):
        with _reference_as_kernel(operator, form) as kernel_calls:
            returned = call.run_aklr(compiled=False)
        if not kernel_calls:  # AKLR's method may leave a call to the engine, as for a setting of this machine
            raise _NotCheckedError(f"{call.subclass.__name__}.{call.method} leaves the call to the engine")
        _check_same_structure(returned, expected, "with a kernel")
    with _reference_as_kernel(operator):
        _check_compiled(call, "with a kernel, compiled", same_numbers=False)


def _check_fallback(operator: type[Operator], call: _EngineCall, case: str) -> None:
    """Without a kernel to run, the subclass returns the engine's own result, compiled or not.

    Wrong:  a router with a shared expert returns 5 columns, and is handed to a dispatcher that infers 4
    Right:  if self.num_fused_shared_experts != 0: return super().forward(...)
    Why:    torch.compile makes the code after the router for 4 columns.
    """
    with _without_kernel(operator):
        expected = call.run_engine(compiled=False)
        try:
            returned = call.run_aklr(compiled=False)
        except (_NotCheckedError, torch.OutOfMemoryError):
            raise
        except Exception as e:
            raise ValueError(f"{case}: {_raises(call, e)}") from e
        _check_same_result(call, returned, expected, case, compiled=False)
        _check_compiled(call, f"{case}, compiled", same_numbers=True)


def _check_compiled(call: _EngineCall, case: str, *, same_numbers: bool) -> None:
    """Under torch.compile, AKLR's method returns what the engine's does. Where the engine's own does not
    compile whole, AKLR's need not either, but what it tells torch.compile must still be right.
    """
    try:
        expected = call.run_engine(compiled=True)
        engine_compiles = True
    except Exception:  # noqa: BLE001 - whatever torch.compile raises: the engine's method is not for it
        engine_compiles = False
    try:
        returned = call.run_aklr(compiled=True)
    except _CompiledShapeError as e:
        raise ValueError(f"{case}: {e}") from e
    except (_NotCheckedError, Unsupported):  # the engine lets torch.compile leave out what it does not take
        return
    except torch.OutOfMemoryError:
        raise
    except Exception as e:
        if not engine_compiles:
            return
        raise ValueError(f"{case}: {_raises(call, e)}") from e
    if not engine_compiles:
        return
    if same_numbers:
        _check_same_result(call, returned, expected, case, compiled=True)
    else:
        _check_same_structure(returned, expected, case)


def _raises(call: _EngineCall, error: Exception) -> str:
    return f"the engine's class runs, {call.subclass.__name__} raises {_describe(error)}"


def _check_same_result(call: _EngineCall, returned: Any, expected: Any, case: str, *, compiled: bool) -> None:
    """The structures are the same, and the numbers. Where the numbers differ both run again: it is a finding
    only where the engine's method agrees with itself each time, and AKLR's never agrees with it. Some
    methods leave a part of their result unwritten.
    """
    _check_same_structure(returned, expected, case)
    if _same_numbers(returned, expected):
        return
    with _uninitialized_memory_filled():
        ours, engines = [], []
        for _ in range(3):
            engines.append(call.run_engine(compiled=compiled))
            ours.append(call.run_aklr(compiled=compiled))
    if all(_same_numbers(engines[0], other) for other in engines[1:]) and not any(
        _same_numbers(engines[0], other) for other in ours
    ):
        raise ValueError(f"{case}: the result is not the engine's")


@contextlib.contextmanager
def _uninitialized_memory_filled() -> Iterator[None]:
    """Meanwhile torch.empty gives NaN, not what the memory held: an unwritten part is the same each time."""
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.use_deterministic_algorithms(True, warn_only=True)
        try:
            yield
        finally:
            torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


def _changed_inputs(operator: type[Operator], inputs: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The inputs with one of them changed, by the change in words: "bias = None" for a tensor, and for a
    scalar a value the definition leaves out, "num_fused_shared_experts = 1". And with every bfloat16 tensor
    in float16, where the definition leaves that out: a server may run a model in either.
    """
    changed = {}
    for name, arg in operator.definition.inputs.items():
        value = inputs[name]
        values: list[Any] = []
        if isinstance(arg, Tensor):
            values = [] if value is None else [None]
        elif arg.values and arg.type is bool:
            values = [not value]
        elif arg.values and arg.type is int:
            values = [max(arg.values) + 1]
        elif arg.values and arg.type is torch.dtype:
            values = [torch.bfloat16, torch.float32]
        for other in values:
            if isinstance(arg, Tensor) or other not in arg.values:
                changed[f"{name} = {other}"] = inputs | {name: other}
    halves = {
        name: value.to(torch.float16)
        for name, value in inputs.items()
        if isinstance(value, torch.Tensor) and value.dtype == torch.bfloat16
    }
    dtypes = [arg.dtypes for name, arg in operator.definition.inputs.items() if name in halves]  # type: ignore[union-attr]  # those of tensors
    if any(torch.float16 not in allowed for allowed in dtypes):
        changed["bfloat16 as float16"] = inputs | halves
    return changed


class _CompiledShapeError(ValueError):
    """An op of AKLR returned another shape or dtype than torch.compile was told."""


def _check_shapes_backend(graph: torch.fx.GraphModule, _: list[Any]) -> Callable[..., Any]:
    """A torch.compile backend that runs the graph as it is, and raises where an op of AKLR returns another
    shape or dtype than torch.compile was told. A real backend would go wrong there without a word.
    """

    class CheckedGraph(torch.fx.Interpreter):
        def run_node(self, n: torch.fx.Node) -> Any:
            returned = super().run_node(n)
            told = n.meta.get("example_value")
            ours = str(n.target).startswith("aklr.") and told is not None
            if ours and _structure(told) != _structure(returned):
                raise _CompiledShapeError(
                    f"torch.compile was told that {n.target} returns {_structure(told)},"
                    f" it returned {_structure(returned)}"
                )
            return returned

    return CheckedGraph(graph).run


# ---- baseline: does it compute what the call asks for? ----


def _check_operator_baseline(process: _EngineProcess, operator: type[Operator]) -> CheckResult:
    check = functools.partial(_run_check, operator.name, "baseline", _check_baseline_choices, operator)
    outcome = process.call(check)
    if isinstance(outcome, Exception):  # the engine may die of these inputs
        return CheckResult(name=operator.name, check="baseline", passed=None, reason=str(outcome))
    return outcome  # type: ignore[no-any-return]  # what _run_check returned in the process


def _check_baseline_choices(operator: type[Operator]) -> None:
    """The baseline follows a choice the definition gives by name, as the reference does.

    Wrong:  scoring_func may be "sigmoid" or "softmax", and the baseline turns on an engine setting under
            which the engine scores by sigmoid whatever it is told
    Why:    a kernel is timed against another computation, and a baseline that is wrong waives the speedup a
            kernel must reach.
    """
    if not torch.cuda.is_available():
        raise _NotCheckedError("the engine's code needs a GPU")
    missed = unsatisfied_requirements(operator.requires)
    if missed:
        raise _NotCheckedError("; ".join(missed))
    for workload in _smallest_workloads(operator):
        with _gpu_or_fake_tensors():
            inputs = _make_inputs(operator, workload)
            failures = _baseline_failures(operator, inputs)
            if failures:  # wrong whatever the choice: Evaluation reports it for each kernel
                raise _NotCheckedError(f"on its workload as it is, {failures}")
            for change, changed in _other_choices(operator, inputs):
                try:
                    failures = _baseline_failures(operator, changed)
                except _BaselineError:  # the engine refuses the choice with these sizes
                    continue
                if failures:
                    raise ValueError(f"{change}: {failures}")


def _other_choices(operator: type[Operator], inputs: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    """The inputs with one choice made otherwise, where the operator supports it, with the change in words."""
    for name, values in _choices(operator).items():
        for other in values:
            changed = inputs | {name: other}
            if other != inputs[name] and operator.supports(changed):
                yield f"{name} = {other!r}", changed


def _choices(operator: type[Operator]) -> dict[str, tuple[str, ...]]:
    """The inputs whose values the definition lists by name, such as a scoring function. A number may go with
    the tensors' shapes, which would have to change with it.
    """
    return {
        name: arg.values
        for name, arg in operator.definition.inputs.items()
        if isinstance(arg, Scalar) and arg.type is str and len(arg.values) > 1
    }


def _baseline_failures(operator: type[Operator], inputs: dict[str, Any]) -> str:
    """What is wrong with the baseline's result by the reference's criteria, "" for nothing."""
    reference = operator.reference()
    expected = base.call(operator, reference.run, inputs)
    try:
        with _without_kernel(operator), torch.no_grad():
            actual = base.call(operator, operator.baseline().run, inputs)
    except torch.OutOfMemoryError:
        raise
    except Exception as e:
        raise _BaselineError(f"the baseline raises {_describe(e)}") from e
    failures = reference.check(actual, expected).failures
    return "; ".join(f"the baseline's {name}: {failure}" for name, failure in failures.items())


# ---- the reference in the place of a kernel ----


@contextlib.contextmanager
def _without_kernel(operator: type[Operator]) -> Iterator[None]:
    """Meanwhile the runtime finds no kernel for the operator."""
    with _runtime_picks(operator, None):
        yield


@contextlib.contextmanager
def _reference_as_kernel(operator: type[Operator], form: int = 0) -> Iterator[list[dict[str, Any]]]:
    """Meanwhile the runtime picks the reference as the operator's kernel, so an operator without a kernel is
    checked too. form is which of _returned_forms it returns. Gives the list of the calls that reach it.
    """
    calls: list[dict[str, Any]] = []

    def run(*args: Any, **kwargs: Any) -> Any:
        call = operator.definition.bind(args, kwargs)
        calls.append(call)
        return _returned_forms(operator, operator.reference().run(**call))[form]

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


def _returned_forms(operator: type[Operator], returned: Any) -> list[Any]:
    """The forms in which a kernel may return this result. It may leave out the optional outputs at the end
    that are None: (y, None), (y,) and y are all right. The first is the one given.
    """
    if not any(output.optional for output in operator.definition.outputs.values()):
        return [returned]
    values = tuple(outputs(operator, returned).values())
    given = max((place for place, value in enumerate(values, 1) if value is not None), default=0)
    if given == 0:
        return [returned]
    forms: list[Any] = [returned, *(values[:count] for count in range(len(values), given - 1, -1))]
    return [*forms, values[0]] if given == 1 else forms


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
    smallest: dict[str, Workload] = {}
    for pattern in ("workloads/*.json", "impls/*/*.json"):
        for file, data in _workload_files(operator, pattern):
            workload = _read_workload(operator, file, data)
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


def _workload_files(operator: type[Operator], pattern: str) -> Iterator[tuple[Path, dict[str, Any]]]:
    """The operator's workloads in the files of its directory that match the pattern, each with its file."""
    for file in sorted(Path(inspect.getfile(operator)).parent.glob(pattern)):
        for data in _workloads_in(file):
            if data.get("operator") == operator.name:
                yield file, data


def _workloads_in(file: Path) -> list[dict[str, Any]]:
    try:
        workloads: list[dict[str, Any]] = json.loads(file.read_text())["workloads"]
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        raise ValueError(f"{file.name} has no list of workloads: {_describe(e)}") from None
    return workloads


def _read_workload(operator: type[Operator], file: Path, data: dict[str, Any]) -> Workload:
    try:
        return operator.workload_from_json(data)
    except ValueError as e:
        raise ValueError(f"{file.name}: {e}") from e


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
    """The operator's inputs for a workload. An initializer may need its engine, in the version it is for, or
    a library of the engine's.
    """
    try:
        return operator.inputs_from_workload(workload, seed=0)[0]
    except ModuleNotFoundError as e:
        if e.name is None or e.name.partition(".")[0] == "aklr":
            raise
        raise _NotCheckedError(f"making its inputs needs {e.name}, which is not installed") from None
    except Exception:
        missed = unsatisfied_requirements(operator.requires)
        if missed and find_spec(_engine_of(operator)) is not None:
            raise _NotCheckedError(f"making its inputs: {'; '.join(missed)}") from None
        raise


@contextlib.contextmanager
def _gpu_or_fake_tensors() -> Iterator[None]:
    """Meanwhile new tensors are on the GPU. Without a GPU they are fake."""
    if not torch.cuda.is_available():
        with FakeTensorMode(allow_non_fake_inputs=True):  # a file's own constants are real tensors
            yield
        return
    previous = torch.get_default_device()
    torch.set_default_device("cuda")
    try:
        yield
    finally:
        torch.set_default_device(previous)
