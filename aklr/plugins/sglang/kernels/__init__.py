# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""sglang's kernel functions that AKLR serves. Each is a function under sglang.kernels.ops, and an operator
serving it is that function: its inputs are the function's parameters. Which function an operator is, its
own operator.py says, with sgl_kernel above the class; the Operator itself knows nothing of sglang.

A directory here is a file of sglang's: the functions of sglang/kernels/ops/attention/dsa/triton_sparse_mla.py
are served from attention/dsa/triton_sparse_mla/, an operator each.
"""

import functools
import inspect
import pkgutil
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

from aklr.core.operator import Operator, Scalar
from aklr.core.platform.env import env_flag
from aklr.core.runtime import dispatcher
from aklr.plugins import declare

NAMESPACE = "sglang.kernels.ops."  # where sglang's runtime calls its kernels from


@dataclass(frozen=True, kw_only=True)
class SglKernel:
    """An operator serving one of sglang's kernel functions."""

    target: str  # the function, by its full name
    operator: type[Operator]
    version: str  # the sglang versions where target names that function, as a requires has them: "==1.0.0"


T = TypeVar("T", bound=type[Operator])
_declared: list[SglKernel] = []


def sgl_kernel(*, target: str, version: str) -> Callable[[T], T]:
    """Above an Operator in its operator.py: declares that it serves target in these versions of sglang. The
    operator is left as it is.
    """

    def decorate(operator: T) -> T:
        _declared.append(SglKernel(target=target, operator=operator, version=version))
        return operator

    return decorate


def declared() -> list[SglKernel]:
    """The kernels declared in the operator.py of each directory here, at whatever depth. One declared
    elsewhere is not among them. Raises ValueError for an operator whose directory is the file of none of
    its targets.
    """
    found = declare.gather(
        __name__, "operator", "sglang", _declared, lambda kernel: kernel.operator.__module__, nested=True
    )
    for kernel in found:
        operator = kernel.operator
        # a target outside sglang.kernels.ops has no directory here: register refuses it
        targets = [other.target for other in found if other.operator is operator]
        homes = {_home(target) for target in targets if target.startswith(NAMESPACE)}
        if homes and operator.__module__ not in homes:
            raise ValueError(
                f"{operator.name} is defined in {operator.__module__}: an operator serving {kernel.target}"
                f" is defined in {_home(kernel.target)}"
            )
    return found


def _home(target: str) -> str:
    """The module an operator serving target is defined in: the operator.py of the directory named as the
    file target is in.
    """
    return f"{__name__}.{target.removeprefix(NAMESPACE).rpartition('.')[0]}.operator"


def register() -> None:
    """Has sglang wrap the function of each kernel declared, by its HookRegistry: a call runs the kernel
    AKLR picks for it, and sglang's own function where AKLR has none. A kernel for another sglang than the
    one installed, or whose operator's requires the installed libraries miss, is left out. Nothing with
    AKLR_PLUGIN=0 or AKLR_PLUGIN_SGLANG=0. sglang applies the hooks once its plugins are loaded.

    Raises, and no function is wrapped, for: an operator.py that does not import, an operator in another
    directory than its target's, a target two operators name, an operator that fails _check.
    """
    if not (env_flag("AKLR_PLUGIN") and env_flag("AKLR_PLUGIN_SGLANG")):
        return
    from sglang.srt.plugins.hook_registry import (  # on use: AKLR also loads without sglang
        HookRegistry,
        HookType,
    )

    served: dict[str, SglKernel] = {}  # by the target
    for kernel in declared():
        name = kernel.operator.name
        if not declare.is_for_installed(name, {"sglang": kernel.version}, kernel.operator.requires):
            continue
        if kernel.target in served:
            raise ValueError(f"{kernel.target} is named by {served[kernel.target].operator.name} and {name}")
        _check(kernel.target, kernel.operator)
        served[kernel.target] = kernel
    for target, kernel in served.items():
        HookRegistry.register(target, _around(kernel.operator), HookType.AROUND)
        declare.log_served(kernel.operator.name, target)


def _check(target: str, operator: type[Operator]) -> None:
    """Raises ValueError unless target is a public function under sglang.kernels.ops that the operator is:
    its parameters the operator's inputs, by name and in order, and one sglang may leave out left out at
    the same value by both. So what sglang passes is handed to the operator as it is.
    """
    if not target.startswith(NAMESPACE) or target.rpartition(".")[2].startswith("_"):
        raise ValueError(f"{operator.name}: {target} is not a public function under {NAMESPACE}")
    function = pkgutil.resolve_name(target)
    if not inspect.isfunction(function):
        raise ValueError(f"{target} is not a function")
    parameters = inspect.signature(function).parameters
    inputs = operator.definition.inputs
    if list(inputs) != list(parameters):
        raise ValueError(f"{operator.name} takes {list(inputs)}, {target} takes {list(parameters)}")
    for name, parameter in parameters.items():
        if parameter.default is inspect.Parameter.empty:
            continue
        arg = inputs[name]
        default = arg.default if isinstance(arg, Scalar) else None
        if not arg.optional or default != parameter.default:
            raise ValueError(f"{target} leaves {name} out at {parameter.default!r}, {operator.name} does not")


def _around(operator: type[Operator]) -> Callable[..., Any]:
    """What sglang calls in place of a function, with the function first (HookType.AROUND): the operator's
    kernel for the call, else sglang's own function.
    """

    @functools.cache  # made at the first call: sglang's function is not known before
    def served(original: Callable[..., Any]) -> Callable[..., Any]:
        return dispatcher(operator, original)

    def around(original: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        return served(original)(*args, **kwargs)

    return around
