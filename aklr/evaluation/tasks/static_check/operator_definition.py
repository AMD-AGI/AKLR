# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The rules for how an operator is declared: that its parts agree with one another."""

import ast
import inspect
from collections.abc import Iterator
from pathlib import Path

from aklr.core.operator import Criterion, Operator, Reference, Tensor
from aklr.evaluation.tasks.static_check.base import OperatorCheck


class SignaturesMatchTheInputs(OperatorCheck):
    """The baseline and the reference take the definition's inputs by name, the initializer a workload and a
    seed.

    Wrong:  inputs = {"x": ..., "eps": ...}, def run(self, x)
    Why:    evaluation calls run(x=..., eps=...).
    """

    def check(self, operator: type[Operator]) -> Iterator[str]:
        inputs = dict.fromkeys(operator.definition.inputs)
        for owner in (operator.baseline, operator.reference):
            try:
                inspect.signature(owner.run).bind(*_self_argument(owner, "run"), **inputs)
            except TypeError as e:
                yield f"{owner.__name__}.run: {e}"
        initializer = operator.initializer
        try:
            inspect.signature(initializer.generate).bind(*_self_argument(initializer, "generate"), None, 0)
        except TypeError as e:
            yield f"{initializer.__name__}.generate: {e}"


class RequiredInputsComeFirst(OperatorCheck):
    """Required inputs come before optional ones, where the runtime makes a torch custom op.

    Wrong:  inputs = {"norm_weight": optional, "q_weight": required}
    Why:    the custom op's signature would be f(norm_weight=None, q_weight), which Python refuses.
    """

    def check(self, operator: type[Operator]) -> Iterator[str]:
        if not _has_custom_op(operator):
            return
        first_optional = None
        for name, arg in operator.definition.inputs.items():
            if arg.optional:
                first_optional = first_optional or name
            elif first_optional is not None:
                yield f"required input {name!r} comes after optional input {first_optional!r}"


class CriteriaMatchTheMutableTensors(OperatorCheck):
    """The reference's criteria name every mutable tensor, and no other.

    Wrong:  only `out` is mutable, criteria = {"out": ..., "weight": ...}
    Why:    `weight` is never written, so comparing it says nothing about the result.
    """

    def check(self, operator: type[Operator]) -> Iterator[str]:
        mutable, compared = set(_mutable_tensors(operator)), set(operator.reference.criteria)
        if compared != mutable:
            yield f"criteria compare {sorted(compared)}, the mutable tensors are {sorted(mutable)}"


class CriteriaCoverEveryDtype(OperatorCheck):
    """The reference has a criterion for every dtype a tensor may have. One that overrides check compares in
    its own way.

    Wrong:  out may be float16 or bfloat16, criteria = {"out": {torch.float16: ...}}
    Why:    a kernel's bfloat16 result cannot be compared.
    """

    def check(self, operator: type[Operator]) -> Iterator[str]:
        if operator.reference.check is not Reference.check:
            return
        for name, tensor in _mutable_tensors(operator).items():
            by_dtype = operator.reference.criteria.get(name)
            if by_dtype is None:  # told by CriteriaMatchTheMutableTensors
                continue
            for dtype in tensor.dtypes:
                if not isinstance(by_dtype.get(dtype), Criterion):
                    yield f"criteria have none for {name!r} in {dtype}"


class DispatcherIsGivenTheInputs(OperatorCheck):
    """The plugin passes a dispatcher every required input. Read from the source, so no engine is needed; a
    call with *args is left out.

    Wrong:  inputs = {"x": ..., "eps": ...}, self._dispatch(x)
    Why:    the call raises once the engine makes it.
    """

    def check(self, operator: type[Operator]) -> Iterator[str]:
        for file in sorted(Path(inspect.getfile(operator)).parent.glob("*.py")):
            source = file.read_text()
            if "dispatcher" not in source:
                continue
            tree = ast.parse(source)
            classes = [node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]
            scopes: list[ast.Module | ast.ClassDef] = [tree, *classes]
            # once each: a call in a class is in the file as well
            for call in dict.fromkeys(
                call for scope in scopes for call in _dispatcher_calls(scope, operator.__name__)
            ):
                named = {keyword.arg: None for keyword in call.keywords if keyword.arg}
                try:
                    operator.definition.bind(tuple(call.args), named)
                except TypeError as e:
                    yield f"{file.name}:{call.lineno}: {e}"


def _mutable_tensors(operator: type[Operator]) -> dict[str, Tensor]:
    arguments = operator.definition.inputs | operator.definition.outputs
    return {name: arg for name, arg in arguments.items() if isinstance(arg, Tensor) and arg.mutable}


def _self_argument(owner: type, method: str) -> tuple[None, ...]:
    """What stands for self in a method's signature: nothing for a staticmethod or a classmethod."""
    without_self = isinstance(inspect.getattr_static(owner, method), staticmethod | classmethod)
    return () if without_self else (None,)


def _has_custom_op(operator: type[Operator]) -> bool:
    """Whether the runtime makes a torch custom op of the operator: not where it has an optional output, or
    returns an input it writes.
    """
    definition = operator.definition
    has_optional_output = any(output.optional for output in definition.outputs.values())
    return not has_optional_output and not definition.inputs.keys() & definition.outputs.keys()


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


def _makes_dispatcher(value: ast.expr, operator_name: str) -> bool:
    """Whether an expression is dispatcher(<the operator>, ...)."""
    if not isinstance(value, ast.Call) or ast.unparse(value.func).rpartition(".")[2] != "dispatcher":
        return False
    operators = [*value.args[:1], *(keyword.value for keyword in value.keywords if keyword.arg == "operator")]
    return [ast.unparse(each).rpartition(".")[2] for each in operators] == [operator_name]
