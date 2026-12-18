# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""AKLR's provider to aiter: before each call of a function it routes, aiter asks whether AKLR serves it.
aiter finds it by the entry point in pyproject.toml, and it serves nothing until enabled in the process,
aiter.plugin.configure(enable=["aklr"]), as AKLR's sglang and vLLM plugins are to do.
"""

from collections.abc import Mapping
from typing import Any

from aiter import plugin

from aklr.core import runtime
from aklr.core.operator import Operator
from aklr.core.platform.env import env_flag
from aklr.plugins import declare
from aklr.plugins.aiter import declared


class Provider:
    """Serves the ops declared with aiter_op under aklr/plugins/aiter, those whose aiter versions and whose
    operator's requires the installed libraries meet; the log tells which, and why not the others. An
    operator whose inputs are not its op's function's parameters raises, and so does an op at a version
    that two operators name. Serves nothing with AKLR_PLUGIN or AKLR_PLUGIN_AITER at 0.
    """

    name = "aklr"
    api_versions = {plugin.API_VERSION}

    def __init__(self) -> None:
        on = env_flag("AKLR_PLUGIN") and env_flag("AKLR_PLUGIN_AITER")
        self.operators: dict[tuple[str, int], type[Operator]] = {}
        for op in declared() if on else ():
            if not declare.is_for_installed(op.operator.name, {"aiter": op.version}, op.operator.requires):
                continue
            if (op.target, op.op_version) in self.operators:
                raise ValueError(f"aiter's {op.target} at version {op.op_version} is named by two operators")
            _check(op.operator, op.target)
            self.operators[op.target, op.op_version] = op.operator
            declare.log_served(op.operator.name, f"aiter's {op.target}, version {op.op_version}")
        self.op_versions: dict[str, set[int]] = {}
        for function, version in self.operators:
            self.op_versions.setdefault(function, set()).add(version)
        self._candidates: dict[tuple[str, Any], plugin.KernelCandidate] = {}  # by kernel id and function

    def select(self, op: plugin.Op, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> Any:
        """The kernel AKLR picks for this call, as aiter takes it, or None for aiter to run its own."""
        choice = runtime.select(self.operators[op.name, op.version], args, kwargs)
        if choice is None:
            return None
        kernel = choice.kernel
        key = (kernel.id, choice.run)  # not its id alone: two kernels may have one
        if key not in self._candidates:  # made once: the code hash takes some 8 us
            self._candidates[key] = plugin.KernelCandidate(
                provider=self.name,
                kernel_id=kernel.id,
                artifact_digest=f"aklr:{kernel.code_hash()}",
                run=choice.run,
            )
        return self._candidates[key]


def _check(operator: type[Operator], function: str) -> None:
    """Raises unless the operator is the aiter function: its inputs the function's parameters, by name and
    in order. aiter keeps a function's parameters in a table of its own, not part of its plugin interface; a
    function not found there is not checked.
    """
    routed = getattr(plugin, "_routed_ops", {}).get(function)
    if routed is None:
        return
    inputs, parameters = list(operator.definition.inputs), list(routed.contract.parameters)
    if inputs != parameters:
        raise ValueError(f"{operator.name} takes {inputs}, aiter's {function} takes {parameters}")
