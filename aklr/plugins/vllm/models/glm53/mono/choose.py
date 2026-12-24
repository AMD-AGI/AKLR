# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What spec.py, check.py and the modules' directories share: the check switch (is_checking), how a
module's kernels are picked when a server starts (choose_kernels), and the sizes they were evaluated at
(evaluated_sizes).
"""

import inspect
import json
import logging
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from aklr.core.kernel import Kernel
from aklr.core.kernel.build import missing_to_load
from aklr.core.logger import logger
from aklr.core.operator import DistOperator, FixedValue
from aklr.core.platform.device import arch
from aklr.core.platform.env import env_flag
from aklr.core.platform.versions import unsatisfied_requirements
from aklr.core.runtime import Choice, select
from aklr.core.runtime.table import read_table, results_path

CHECK_ENV = "AKLR_PLUGIN_VLLM_MONO_CHECK"  # the check switch (is_checking)


def is_checking() -> bool:
    """Whether the check switch, AKLR_PLUGIN_VLLM_MONO_CHECK, is on. It is 0 (the default) or 1; anything
    else raises.

    With it on, vLLM's own code computes the steps, and check.py compares the kernels with it in the log.
    """
    return env_flag(CHECK_ENV, default=False)


def choose_kernels(operator: type[DistOperator], calls: Mapping[str, dict[str, Any]]) -> Callable[..., Any]:
    """Picks the operator's kernel for each of calls. Returns a function that, given a step's inputs by
    name, returns the function of its kernel.

    calls maps a name for error messages, such as "4 rows", to inputs shaped like a step's. Every rank
    calls this at once. If a call has no kernel, or the ranks pick different ones, this raises on every
    rank. Each kernel is run once here, so it is compiled before vLLM captures its CUDA graphs.

    The returned function raises for inputs unlike every one of calls, by the operator's fingerprint.

    With the check switch on (is_checking) nothing raises: a missing kernel is logged, and the returned
    function gives None for it.
    """
    checking = is_checking()
    agreed, missing = _pick_on_every_rank(operator, calls)
    run_of: dict[tuple[Any, ...], Callable[..., Any]] = {}  # by a call's fingerprint
    for name, choice in agreed.items():
        choice.run(**calls[name])
        run_of[_fingerprint(operator, calls[name])] = choice.run
    if agreed:
        # with the check switch on, at WARNING: whoever switched it on wants to see this
        logger.log(
            logging.WARNING if checking else logging.INFO,
            "%s: kernels %s",
            operator.name,
            {name: choice.kernel.id for name, choice in agreed.items()},
            rank=0,
        )
    if missing:
        text = f"{operator.name} has no kernel for " + "; ".join(
            f"{', '.join(names)}: {why}" for why, names in missing.items()
        )
        if not checking:
            raise RuntimeError(
                f"--monokernel: {text}. AKLR does not leave a step it took to vLLM's own code."
                f" AKLR_LOG_LEVEL=INFO logs how the kernels were read; {CHECK_ENV}=1 starts the server on"
                " vLLM's own code, to compare with it the kernels there are."
            )
        logger.warning(text, rank=0)

    def kernel_of(**inputs: Any) -> Any:
        key = _fingerprint(operator, inputs)
        if key in run_of or checking:
            return run_of.get(key)
        raise RuntimeError(
            f"{operator.name}: a step calls it unlike any call a kernel was picked for when the server"
            f" started, so there is no kernel for it: {_nearest_difference(operator, key, run_of)}"
        )

    return kernel_of


def _pick_on_every_rank(
    operator: type[DistOperator], calls: Mapping[str, dict[str, Any]]
) -> tuple[dict[str, Choice], dict[str, list[str]]]:
    """Picks a kernel for each call on this rank, and compares the picks of all ranks.

    Returns the calls every rank picked the same kernel for, each with this rank's choice, and the names of
    the other calls by the reason they have no kernel.
    """
    picked = {name: select(operator, (), call) for name, call in calls.items()}
    mine = {
        name: f"kernel {choice.kernel.id} of code {choice.kernel.code_hash()}"
        if choice
        else _missing_kernel_reason(operator, calls[name])
        for name, choice in picked.items()
    }
    of_ranks: list[dict[str, str]] = [{}] * dist.get_world_size()
    dist.all_gather_object(of_ranks, mine)
    agreed: dict[str, Choice] = {}
    missing: dict[str, list[str]] = {}
    for name, choice in picked.items():
        distinct = list(dict.fromkeys(rank[name] for rank in of_ranks))
        # A kernel waits for the other ranks. Ranks on different kernels would wait for ever.
        if choice is not None and len(distinct) == 1:
            agreed[name] = choice
        else:
            why = distinct[0] if len(distinct) == 1 else "the ranks differ: " + " | ".join(distinct)
            missing.setdefault(why, []).append(name)
    return agreed, missing


def _nearest_difference(
    operator: type[DistOperator], key: tuple[Any, ...], known: Mapping[tuple[Any, ...], Any]
) -> str:
    """How the fingerprint key differs from the nearest of known, input by input."""
    names = ("ranks", *operator.definition.inputs)  # the order of a DistOperator's fingerprint
    differences = [
        [
            f"{name} is {now}, was {then}"
            for name, now, then in zip(names, key, other, strict=True)
            if now != then
        ]
        for other in known
    ]
    return "; ".join(sorted(differences, key=len)[0])


def _missing_kernel_reason(operator: type[DistOperator], call: dict[str, Any]) -> str:
    """Why the runtime picks no kernel for the call, as far as the kernel and results files tell."""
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
    directory, reasons = Path(inspect.getfile(operator)).parent, []
    for path in sorted((directory / "impls" / arch(device)).glob("*.json")):
        data = json.loads(path.read_text())
        results = results_path(directory, device, path.stem)
        if data["operator"] != operator.name:
            continue
        if not results.exists():
            why = f"it has no results file, {results}"
        else:
            kernel = Kernel.from_json(path.stem, operator, data)
            missed = unsatisfied_requirements(kernel.requires) + missing_to_load(kernel)
            why = "; ".join(missed) or (
                "its results do not qualify it: they are of other code, or a required task did not pass"
            )
        reasons.append(f"kernel {path.stem}: {why}")
    return "; ".join(reasons) or f"there is no kernel of it in {directory / 'impls' / arch(device)}"


def evaluated_sizes(operator: type[DistOperator], device: torch.device) -> dict[str, int]:
    """The axes that the operator's kernels on the device were evaluated at a fixed size of, with the size.

    spec.py uses them for the inputs vLLM sizes by its server, such as a cache. The runtime picks a kernel
    by those sizes, though the kernel works at any: the operator's fingerprint leaves them out.
    """
    return {
        name: value.size
        for row in read_table(operator, device)
        for name, value in row.workload.axes.items()
        if isinstance(value, FixedValue)
    }


def _fingerprint(operator: type[DistOperator], inputs: dict[str, Any]) -> tuple[Any, ...]:
    return operator.fingerprint(operator.definition.bind((), inputs))
