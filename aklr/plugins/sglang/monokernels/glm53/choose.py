# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What spec.py, draft.py and check.py share: the check switch (is_checking), how a part's kernels are picked
when a server starts (choose_kernels), the sizes they were evaluated at (evaluated_sizes), and whether another
plugin serves the model too (conflict_reasons).
"""

import inspect
import json
import logging
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from aklr.core.logger import logger
from aklr.core.operator import DistOperator, FixedValue
from aklr.core.platform.device import arch
from aklr.core.platform.env import env_flag
from aklr.core.platform.versions import unsatisfied_requirements
from aklr.core.runtime import select
from aklr.core.runtime.table import read_table, results_path

CHECK_ENV = "AKLR_PLUGIN_SGLANG_MONO_CHECK"  # the check switch (is_checking)


def is_checking() -> bool:
    """Whether the check switch, AKLR_PLUGIN_SGLANG_MONO_CHECK, is on: 1, or 0, its default; anything else
    raises. With it a model's steps are computed by sglang's own code, and each part AKLR has a kernel for by
    the kernel too, on the same inputs, and the two compared in the log (the model's check.py).
    """
    return env_flag(CHECK_ENV, default=False)


def choose_kernels(operator: type[DistOperator], calls: Mapping[str, dict[str, Any]]) -> Callable[..., Any]:
    """For a spec's build, which every rank runs at once: what tells a call of the operator, by its inputs'
    names, the function of its kernel, called by those names too. calls stand for the calls the steps the
    spec serves make, each its weights and tensors of a step's shapes, under a name an error tells it by,
    such as "4 rows". The runtime is to pick the same kernel for each on every rank, and a step's call is
    to be like one of them, of the same fingerprint: else this raises, on every rank alike, telling why, so
    that no step is left to sglang's own code unseen. Each kernel is run here on its call, so it is compiled
    and set up before sglang captures its graphs.

    With the check switch on (is_checking) nothing raises: what has no kernel is logged, and its call told
    None.
    """
    check = is_checking()
    picked = {name: select(operator, (), call) for name, call in calls.items()}
    mine = {
        name: f"kernel {choice.kernel.id} of code {choice.kernel.code_hash()}"
        if choice
        else _missing_kernel_reason(operator, calls[name])
        for name, choice in picked.items()
    }
    of_ranks: list[dict[str, str]] = [{}] * dist.get_world_size()
    dist.all_gather_object(of_ranks, mine)
    runs, ids = {}, {}
    missing: dict[str, list[str]] = {}  # why -> the calls without a kernel for it
    for name, choice in picked.items():
        told = list(dict.fromkeys(other[name] for other in of_ranks))
        # one rank on a kernel that waits for the others, they on another, would wait for ever
        if choice is None or len(told) > 1:
            why = told[0] if len(told) == 1 else "the ranks differ: " + " | ".join(told)
            missing.setdefault(why, []).append(name)
        else:
            choice.run(**calls[name])
            runs[_fingerprint(operator, calls[name])], ids[name] = choice.run, choice.kernel.id
    # the check's log is for whoever switched it on to see
    if ids:
        logger.log(logging.WARNING if check else logging.INFO, "%s: kernels %s", operator.name, ids, rank=0)
    if missing:
        text = f"{operator.name} has no kernel for " + "; ".join(
            f"{', '.join(names)}: {why}" for why, names in missing.items()
        )
        if not check:
            raise RuntimeError(
                f"{text}. AKLR does not leave a step it took to sglang's own code. AKLR_LOG_LEVEL=INFO logs"
                f" how the kernels were read; {CHECK_ENV}=1 starts the server on sglang's own code, to"
                " compare"
                " with it the kernels there are."
            )
        logger.warning(text, rank=0)

    def kernel_of(**inputs: Any) -> Any:
        key = _fingerprint(operator, inputs)
        if key in runs or check:
            return runs.get(key)
        names = ("ranks", *operator.definition.inputs)  # as a DistOperator's fingerprint has them
        unlike = [
            [
                f"{name} is {now}, was {then}"
                for name, now, then in zip(names, key, other, strict=True)
                if now != then
            ]
            for other in runs
        ]
        raise RuntimeError(
            f"{operator.name}: a step calls it unlike any call a kernel was picked for when the server"
            f" started, so there is no kernel for it: {'; '.join(sorted(unlike, key=len)[0])}"
        )

    return kernel_of


def _missing_kernel_reason(operator: type[DistOperator], call: dict[str, Any]) -> str:
    """Why the runtime picks no kernel for the call, as far as the files it reads tell (read_table)."""
    unsatisfied = unsatisfied_requirements(operator.requires)
    if unsatisfied:
        return "; ".join(unsatisfied)
    bound = operator.definition.bind((), call)
    device = next(value.device for value in bound.values() if isinstance(value, torch.Tensor))
    qualified = {row.kernel.id for row in read_table(operator, device)}
    if qualified:
        if not operator.supports(bound):
            return "the operator does not support the call"
        return (
            f"its kernels ({', '.join(sorted(qualified))}) are qualified on other workloads than this call's"
        )
    directory, told = Path(inspect.getfile(operator)).parent, []
    for path in sorted((directory / "impls" / arch(device)).glob("*.json")):
        data = json.loads(path.read_text())
        results = results_path(directory, device, path.stem)
        if data["operator"] != operator.name:
            continue
        if not results.exists():
            why = f"it has no results file, {results}"
        else:
            why = "; ".join(unsatisfied_requirements(data["requires"])) or (
                "its results do not qualify it: they are of other code, or a required task did not pass"
            )
        told.append(f"kernel {path.stem}: {why}")
    return "; ".join(told) or f"there is no kernel of it in {directory / 'impls' / arch(device)}"


def evaluated_sizes(operator: type[DistOperator], device: torch.device) -> dict[str, int]:
    """The axes the operator's kernels on the device were evaluated at one size of, and that size. A call
    that stands for a step's takes them for what sglang sizes by its server (a cache, a table), which the
    runtime picks a kernel by, though the kernel reads it whatever its size: the operator's fingerprint
    leaves that size out.
    """
    return {
        name: value.size
        for row in read_table(operator, device)
        for name, value in row.workload.axes.items()
        if isinstance(value, FixedValue)
    }


def conflict_reasons(hf_config: Any) -> list[str]:
    """Why a server of the model cannot start, as a spec's config_disable_reasons gives it: another plugin
    has a mono kernel for the model too, and the user is to choose one. Nothing where AKLR's is the only.
    """
    from sglang.kernels.plugin_kernels.amd.spec import spec_registered

    # AKLR registers with a model type, so a spec for the architecture alone is another plugin's
    if not spec_registered(backend="amd", architectures=hf_config.architectures, model_type=None):
        return []
    return [
        f"another plugin has a mono kernel for {hf_config.architectures} too: choose one with"
        " SGLANG_PLUGINS, the plugins sglang loads; AKLR's is aklr"
    ]


def _fingerprint(operator: type[DistOperator], inputs: dict[str, Any]) -> tuple[Any, ...]:
    return operator.fingerprint(operator.definition.bind((), inputs))
