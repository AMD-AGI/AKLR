# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Run every served Point the loaded model can ask for once before sglang serves, so that no kernel compiles at a
request.

A kernel compiles at its Point's first call (``aklr/plugins/aiter/README.md``). sglang's start calls the Points of its
decode graphs, in their warm-ups and captures; a prefill chunk runs outside a graph, so its Point (its row count) is
first called by the request that brings it, and that request and every other wait for the compiler, on every rank.

Between AKLR's start and the end of sglang's engine init (``ENGINE_INIT``) each dispatcher's table notes the keys it
is asked for, served or not (``Observation``). A scenario, a Point without its var axes, that was asked for is one
the loaded model reaches; the other schemas are other models'. At the end of engine init, on every rank, each served
Point of such a scenario that no call ran yet runs once on inputs drawn from its contract (``run``): the kernel
alone, outputs dropped. Dispatch is left as it was: the tables sglang's start set, no Point marked as run, nothing
counted or traced.

Not run: an op ranks call together (``ranks``), which cannot run on one rank alone; a Point whose inputs do not fit
the scratch budget; what is left when ``AKLR_PREWARM_SECONDS`` are over (0 or less: no prewarm at all). The Points
run from the largest rows down, so what the seconds leave are the smallest rows."""

from __future__ import annotations

import dataclasses
import logging
import math
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch

from aklr.core.contract import semantics
from aklr.core.contract.fastkey import FastKey, FastKeyCodec
from aklr.core.contract.registry import ContractRegistry
from aklr.core.platform import env
from aklr.core.runtime.dispatch import SGLANG_HOOKED_METHOD, DispatcherRegistry

if TYPE_CHECKING:
    from aklr.core.contract.op import OpContract
    from aklr.core.contract.spec import WorkloadSpec
    from aklr.core.runtime.dispatch import DispatchTable, KernelDispatcher

__all__ = ["ENGINE_INIT", "Observation", "Report", "current_device", "install", "read_schemas", "run"]

_LOGGER = logging.getLogger(__name__)
# a rank's scheduler builds its models, captures their graphs and runs sglang's own warm-ups in it, and tells the
# server it is up only after it returns
ENGINE_INIT = "sglang.srt.managers.scheduler.Scheduler.__init__"
# of the device memory free at the end of engine init, the share one Point's scratch inputs may take
_SCRATCH_SHARE = 0.5


@dataclasses.dataclass
class Report:
    """What one ``run`` did: Points run, Points whose kernel raised, Points not run (time or scratch budget)."""

    warmed: int = 0
    failed: int = 0
    left: int = 0
    seconds: float = 0.0


class Observation:
    """The keys every dispatcher of ``registry`` is asked for from now to ``stop``, by contract id: each table is
    replaced by itself with a ``fast_key`` that notes the key, and put back by ``stop``. Dispatchers without a
    served Point, and those of an op ranks call together, are left alone."""

    asked: dict[str, set[FastKey]]

    def __init__(self, registry: DispatcherRegistry) -> None:
        self.registry = registry
        self.asked = {}
        self._tables: dict[str, tuple[DispatchTable, DispatchTable]] = {}
        for contract_id, dispatcher in registry.dispatchers().items():
            table = dispatcher.table
            if table is None or not table.runnables or dispatcher.contract.ranks is not None:
                continue
            asked = self.asked[contract_id] = set()
            noting = dataclasses.replace(table, fast_key=_noting(table.fast_key, asked))
            self._tables[contract_id] = (table, noting)
            dispatcher.set_table(noting, dispatcher.recorder)

    def stop(self) -> None:
        """Every dispatcher serves by its own table again; a table set since is kept."""
        dispatchers = self.registry.dispatchers()
        for contract_id, (table, noting) in self._tables.items():
            dispatcher = dispatchers[contract_id]
            if dispatcher.table is noting:
                dispatcher.set_table(table, dispatcher.recorder)
        self._tables.clear()


def _noting(
    fast_key: Callable[[Any], FastKey | None], asked: set[FastKey]
) -> Callable[[Any], FastKey | None]:
    def noting_fast_key(call: Any) -> FastKey | None:
        key = fast_key(call)
        if key is not None:
            asked.add(key)
        return key

    return noting_fast_key


def read_schemas(op_package: str) -> tuple[OpContract, ...]:
    """The schemas with a kernel that dispatch read for ``op_package`` (``DispatcherRegistry.init``)."""
    schemas, _ = ContractRegistry.default().read_schemas(
        op_package,
        skipped_contract_ids=env.disabled_contracts(),
        measured_dir=env.AKLR_MEASURED_DIR,
    )
    return tuple(schema for _, schema in schemas if schema.kernel.sources)


def current_device() -> torch.device:
    """The rank's device, as dispatch's tables name it."""
    return torch.device("cuda", torch.cuda.current_device())


def run(
    observation: Observation, *, device: torch.device, seconds: float, scratch_bytes: int | None = None
) -> Report:
    """Stop ``observation`` and run, once each, the served Points of the scenarios it saw asked for that no call
    ran yet, for at most ``seconds``; a Point whose inputs take more than ``scratch_bytes`` (``None``: half of the
    device's free memory, no bound on the CPU), or that the device has no memory for, is left. Never raises for a kernel: its error is logged."""
    observation.stop()
    report = Report()
    start = time.monotonic()
    is_cuda = device.type == "cuda"
    if scratch_bytes is None and is_cuda:
        scratch_bytes = int(torch.cuda.mem_get_info(device)[0] * _SCRATCH_SHARE)
    dispatchers = observation.registry.dispatchers()
    served: dict[str, list[float]] = {}  # by contract id: Points run, their seconds
    todo = []
    for contract_id, asked in observation.asked.items():
        dispatcher = dispatchers[contract_id]
        table = dispatcher.table
        if asked and table is not None:
            var_axes = dispatcher.contract.var_axes
            for schema, workload, key in _points(dispatcher, table, asked):
                rows = max((workload.axes.get(name, 0) for name in var_axes), default=0)
                todo.append((rows, contract_id, table, schema, workload, key))
    # the largest rows of all ops first: a prefill chunk's, which no graph of sglang's start runs, and whose
    # compilation every request waits for; what the seconds leave are the smallest
    todo.sort(key=lambda point: -point[0])
    for _, contract_id, table, schema, workload, key in todo:
        if time.monotonic() - start >= seconds:
            report.left += 1
            continue
        point_start = time.monotonic()
        try:
            ran = _run_point(table, schema, workload, key, device, scratch_bytes)
            if is_cuda:
                # a launch's fault shows here, at its Point, and the next Point's scratch is not this one's
                torch.cuda.synchronize(device)
        except torch.cuda.OutOfMemoryError:
            # the draw of its inputs, or the kernel's own scratch, took more than the device has free: left, as one
            # over the scratch budget (the failed allocation took nothing)
            report.left += 1
            continue
        except Exception as e:  # noqa: BLE001 -- the engine starts without this Point compiled
            report.failed += 1
            _LOGGER.warning(
                "aklr prewarm: %s at %s failed: %s: %s", schema.name, workload.axes, type(e).__name__, e
            )
            continue
        if ran:
            report.warmed += 1
            count = served.setdefault(contract_id, [0, 0.0])
            count[0] += 1
            count[1] += time.monotonic() - point_start
        else:
            report.left += 1
    observation.asked.clear()
    if is_cuda:
        # the scratch goes back to the device: sglang sized its pools before
        torch.cuda.empty_cache()
    report.seconds = time.monotonic() - start
    # a warning, so that the line shows at any sglang log level
    _LOGGER.warning(
        "aklr prewarm: ran %d served Points in %.1f s before serving (%s); %d failed, %d left%s",
        report.warmed,
        report.seconds,
        ", ".join(f"{contract_id} {n} in {s:.0f} s" for contract_id, (n, s) in sorted(served.items()))
        or "none",
        report.failed,
        report.left,
        " (AKLR_PREWARM_SECONDS or the scratch budget): these compile at their first request"
        if report.left
        else "",
    )
    return report


def _points(
    dispatcher: KernelDispatcher, table: DispatchTable, asked: set[FastKey]
) -> list[tuple[OpContract, WorkloadSpec, FastKey]]:
    """The schema, workload and match key of each Point ``table`` serves in a scenario of ``asked`` that no call
    ran yet, in schema order."""
    contract = dispatcher.contract
    codec = FastKeyCodec.from_contract(contract)
    var_axes = contract.var_axes
    var = {i for i, name in enumerate(contract.domain.axes) if name in var_axes}

    def scenario(key: FastKey) -> tuple:
        return tuple(value for i, value in enumerate(key) if i not in var)

    scenarios = {scenario(codec.match_key(key)) for key in asked}
    todo = {key for key in table.runnables if key not in table.warmed_keys and scenario(key) in scenarios}
    points = []
    if todo:
        for schema in read_schemas(contract.op_package):
            if schema.contract_id != contract.contract_id:
                continue
            for workload in schema.workloads:
                key = codec.match_key(codec.to_fast_key(schema.point(workload.axes)))
                # the table serves a key by one schema's kernel: the best of those holding it
                if key in todo and table.runnables[key].metadata.content_hash == schema.kernel.content_hash:
                    todo.discard(key)
                    points.append((schema, workload, key))
    return points


def _run_point(
    table: DispatchTable,
    schema: OpContract,
    workload: WorkloadSpec,
    match: FastKey,
    device: torch.device,
    scratch_bytes: int | None,
) -> bool:
    """Run ``table``'s kernel of ``match`` once on inputs drawn from the contract's distributions, stored in the
    schema's layout (a validation trial's call); False if they take more than ``scratch_bytes``."""
    contract = ContractRegistry.default().get(schema.contract_id)
    point = schema.point_with_contract_id(workload.axes, contract.contract_id)
    distributions = schema.distributions_at(point)
    dtypes = point.dtypes
    input_bytes = sum(
        math.prod(contract.storage_shape_of(name, point))
        * max(semantics.DTYPE_TRAITS[dtypes[name]].bits, 8)
        // 8
        for name in distributions
    )
    if scratch_bytes is not None and input_bytes > scratch_bytes:
        return False
    schema_json = schema.model_dump(mode="json", exclude={"kernel", "workloads"})
    workload_json = workload.model_dump(mode="json")
    drawn = semantics.row_major_inputs(
        schema_json, workload_json, distributions, input_set="prewarm", device=str(device)
    )
    call = {param.name: param.default for param in contract.api_params}
    call.update(semantics.stored_inputs(schema_json, drawn, device=str(device)))
    call.update(workload_json.get("scalars", {}))
    for fact in contract.layout_variants.by_name[point.layout_variant_name].detect_facts:
        if (param_name := fact.location.param_name(fact.name)) is not None:
            call[param_name] = fact.expected_value
    for name, attr in contract.attrs.items():
        if attr.param_name is not None:
            call[attr.param_name] = point.attrs[name]
    for name, spec in contract.outputs.items():
        if spec.dtype.param_name is not None:
            call[spec.dtype.param_name] = semantics.torch_dtypes(dtypes[name])[0]
    for name in contract.required_outputs:
        shape = contract.storage_shape_of(name, point)
        call[name] = torch.empty(shape, dtype=semantics.torch_dtypes(dtypes[name])[0], device=device)
    # the Point the engine's call would have: a call drawn otherwise would compile another one's kernel
    key = table.fast_key(call)
    if key is None or table.match_key(key) != match:
        raise RuntimeError(f"the drawn call is not the Point: its key is {key}")
    table.alloc_outputs(key, call)
    table.runnables[match](**call)
    return True


def install() -> None:
    """Hook the observation after AKLR's start and the run after sglang's engine init, on every rank."""
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    observations: list[Observation] = []

    def observe(result: Any, *args: Any, **kwargs: Any) -> None:
        # a draft model's runner starts torch.distributed again: one observation a process
        if not observations:
            registry = DispatcherRegistry.default()
            registry.init_once()
            observations.append(Observation(registry))

    def prewarm(result: Any, *args: Any, **kwargs: Any) -> None:
        if observations:
            run(observations[0], device=current_device(), seconds=env.AKLR_PREWARM_SECONDS)

    HookRegistry.register(SGLANG_HOOKED_METHOD, observe, HookType.AFTER)
    HookRegistry.register(ENGINE_INIT, prewarm, HookType.AFTER)
