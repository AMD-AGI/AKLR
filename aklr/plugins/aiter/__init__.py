# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""aiter's ops that AKLR serves. Each is an op of aiter's plugin interface, and an operator serving it is
that op's function: its inputs are the function's parameters. Which op an operator is, its own operator.py
says, with aiter_op above the class; the Operator itself knows nothing of aiter's plugins.
"""

from collections.abc import Callable
from dataclasses import dataclass
from importlib.util import find_spec
from typing import TypeVar

from aklr.core.logger import logger
from aklr.core.operator import Operator
from aklr.core.platform.env import env_flag
from aklr.plugins import declare


@dataclass(frozen=True, kw_only=True)
class AiterOp:
    """An operator serving one of aiter's ops."""

    target: str  # the op, by aiter's name of it: gemm_a8w8_blockscale
    op_version: int  # aiter's version of the op, which it raises when the function changes
    operator: type[Operator]
    version: str  # the aiter versions the operator is written for, as a requires has them: ">=0.1.30"
    path: str  # the source file of the op in aiter: "aiter/ops/gemm_op_a8w8.py"


T = TypeVar("T", bound=type[Operator])
_declared: list[AiterOp] = []


def aiter_op(*, target: str, op_version: int, version: str, path: str) -> Callable[[T], T]:
    """Above an Operator in its operator.py: declares that it serves aiter's op target at op_version, in
    these versions of aiter, defined in path. The operator is left as it is.
    """

    def decorate(operator: T) -> T:
        _declared.append(
            AiterOp(target=target, op_version=op_version, operator=operator, version=version, path=path)
        )
        return operator

    return decorate


def declared() -> list[AiterOp]:
    """The ops declared in the operator.py of each operator directory under here, at whatever depth. One
    declared elsewhere is not among them.
    """
    return declare.gather(
        __name__, "operator", "aiter", _declared, lambda op: op.operator.__module__, nested=True
    )


def enable_aiter_provider(source: str) -> None:
    """Enables AKLR's aiter provider in this process, ahead of the providers already enabled; source is what
    aiter records as having enabled it. Does nothing with AKLR_PLUGIN or AKLR_PLUGIN_AITER at 0, or without an
    aiter that has plugins (before 0.1.30); an aiter that fails to import raises, and so does an operator
    whose inputs are not its op's function's parameters, or an op two operators name. Calling it again
    changes nothing.
    """
    if not (env_flag("AKLR_PLUGIN") and env_flag("AKLR_PLUGIN_AITER")):
        return
    # looking for aiter.plugin imports aiter, which takes seconds and a GPU
    if find_spec("aiter") is None or find_spec("aiter.plugin") is None:
        logger.info("no aiter with plugins here: AKLR serves none of aiter's functions")
        return
    from aiter import plugin

    from aklr.plugins.aiter.provider import Provider

    Provider()  # what it raises stops the engine here: aiter, making its own, would skip AKLR with a warning
    enabled = [name for name in plugin.status()["enabled"] if name != Provider.name]
    plugin.configure(source=source, enable=[Provider.name, *enabled])
