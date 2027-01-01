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
alone, outputs dropped. The contract's own draw of an input can take many times the input (int64 keys or f32
values before the cast; a row of distinct slots takes a key per slot of the pool), so an input whose draw is over
``DRAW_BYTES`` is drawn as a few rows and repeated: a kernel compiles for shapes and dtypes, and every row stays
one the contract draws. Dispatch is left as it was: the tables sglang's start set, no Point marked as run, nothing
counted or traced.

A call AKLR serves does not enter the engine's own function, so what that function compiles at its first call
(sglang's tilelang kernels, which without AKLR compile in the capture of its graphs) would compile at the first
request AKLR does not serve, a row count without a Point. So the engine's own code, the contract's baseline, runs
once too, on the same drawn call, at the largest and the smallest rows AKLR serves of each such scenario: the two
ends of what it specializes on.

Not run: an op ranks call together (``ranks``), which cannot run on one rank alone; a Point whose inputs and their
largest draw do not fit the scratch budget, named in the log; what is left when ``AKLR_PREWARM_SECONDS`` are over (0 or less: no prewarm at all). The Points
run from the largest rows down, so what the seconds leave are the smallest rows."""

from __future__ import annotations

import dataclasses
import logging
import math
import time
from collections.abc import Callable, Mapping, Sequence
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

__all__ = [
    "DRAW_BYTES",
    "ENGINE_INIT",
    "Observation",
    "Report",
    "current_device",
    "free_bytes",
    "install",
    "read_schemas",
    "run",
]

_LOGGER = logging.getLogger(__name__)
# a rank's scheduler builds its models, captures their graphs and runs sglang's own warm-ups in it, and tells the
# server it is up only after it returns
ENGINE_INIT = "sglang.srt.managers.scheduler.Scheduler.__init__"
# of the device memory free at the end of engine init, the share one Point's scratch inputs may take
_SCRATCH_SHARE = 0.5
# the device memory one input's draw may take; above it the input is drawn as rows and repeated
DRAW_BYTES = 2**28
# the distributions that draw each row along the first dim by itself: rows of one draw repeated are rows of the
# contract still
_ROW_DRAWN = frozenset({"finite", "int_range", "log_uniform", "lecun_normal"})
# torch draws int64 or f32 and the distribution casts: at most this many bytes a drawn value
_DRAWN_VALUE_BYTES = 8
# free device memory within this of what it was is the same (the allocator's own blocks)
_FREE_SLACK_BYTES = 2**26


@dataclasses.dataclass
class Report:
    """What one ``run`` did: Points run, Points whose kernel raised, Points not run (time or scratch budget), the
    Points the engine's own code ran at and those it raised at, and the device's free memory before and after
    (``None`` on the CPU)."""

    warmed: int = 0
    failed: int = 0
    left: int = 0
    engine: int = 0
    engine_failed: int = 0
    seconds: float = 0.0
    free_before: int | None = None
    free_after: int | None = None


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


def free_bytes(device: torch.device) -> int | None:
    """The free memory of ``device``, as its driver counts it; ``None`` on the CPU."""
    if device.type != "cuda":
        return None
    return torch.cuda.mem_get_info(device)[0]


def run(
    observation: Observation,
    *,
    device: torch.device,
    seconds: float,
    scratch_bytes: int | None = None,
    draw_bytes: int = DRAW_BYTES,
) -> Report:
    """Stop ``observation`` and run, once each, the served Points of the scenarios it saw asked for that no call
    ran yet, for at most ``seconds``. An input whose draw takes more than ``draw_bytes`` is drawn as rows and
    repeated. A Point whose inputs and their largest draw take more than ``scratch_bytes`` (``None``: half of the
    device's free memory, no bound on the CPU) is left and named in the log; one the device has no memory for is
    left. Then the engine's own code, the contract's baseline, runs once at the largest and the smallest served rows
    of each of those scenarios, in what is left of ``seconds``. The device's free memory before and after is logged,
    and what did not come back. Never raises for a kernel or a baseline: its error is logged."""
    observation.stop()
    report = Report()
    start = time.monotonic()
    is_cuda = device.type == "cuda"
    report.free_before = free_bytes(device)
    if scratch_bytes is None and report.free_before is not None:
        scratch_bytes = int(report.free_before * _SCRATCH_SHARE)
    dispatchers = observation.registry.dispatchers()
    served: dict[str, list[float]] = {}  # by contract id: Points run, their seconds
    todo = []
    ends: dict[
        tuple, list
    ] = {}  # by contract id and scenario: its served Points of the largest and smallest rows
    for contract_id, asked in observation.asked.items():
        dispatcher = dispatchers[contract_id]
        table = dispatcher.table
        if asked and table is not None:
            var_axes = dispatcher.contract.var_axes
            for scenario, schema, workload, key in _points(dispatcher, table, asked):
                rows = max((workload.axes.get(name, 0) for name in var_axes), default=0)
                point = (rows, contract_id, table, schema, workload, key)
                if key not in table.warmed_keys:
                    todo.append(point)
                end = ends.setdefault((contract_id, scenario), [point, point])
                if rows > end[0][0]:
                    end[0] = point
                if rows < end[1][0]:
                    end[1] = point
    # the largest rows of all ops first: a prefill chunk's, which no graph of sglang's start runs, and whose
    # compilation every request waits for; what the seconds leave are the smallest
    todo.sort(key=lambda point: -point[0])
    for _, contract_id, table, schema, workload, key in todo:
        if time.monotonic() - start >= seconds:
            report.left += 1
            continue
        point_start = time.monotonic()
        try:
            needed = _run_point(table, schema, workload, key, device, scratch_bytes, draw_bytes)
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
        if needed is None:
            report.warmed += 1
            count = served.setdefault(contract_id, [0, 0.0])
            count[0] += 1
            count[1] += time.monotonic() - point_start
        else:
            report.left += 1
            _LOGGER.warning(
                "aklr prewarm: %s at %s is left, over the scratch budget: its inputs and their largest draw take"
                " %d bytes of the %d bytes a Point may take",
                schema.name,
                workload.axes,
                needed,
                scratch_bytes,
            )
    engine_start = time.monotonic()
    engine_left = 0
    for largest, smallest in ends.values():
        for _, _contract_id, table, schema, workload, key in (largest, smallest)[
            : 1 + (largest is not smallest)
        ]:
            if time.monotonic() - start >= seconds:
                engine_left += 1
                continue
            try:
                needed = _run_point(
                    table, schema, workload, key, device, scratch_bytes, draw_bytes, engine=True
                )
                if is_cuda:
                    torch.cuda.synchronize(device)
            except (NotImplementedError, torch.cuda.OutOfMemoryError):
                # the baseline declines the workload, or the device has no memory for it
                engine_left += 1
                continue
            except Exception as e:  # noqa: BLE001 -- the engine starts as it did without this run
                report.engine_failed += 1
                _LOGGER.warning(
                    "aklr prewarm: the engine's own code of %s at %s failed: %s: %s",
                    schema.name,
                    workload.axes,
                    type(e).__name__,
                    e,
                )
                continue
            if needed is None:
                report.engine += 1
            else:
                engine_left += 1
    engine_seconds = time.monotonic() - engine_start
    observation.asked.clear()
    if is_cuda:
        # the scratch goes back to the device: sglang sized its pools before
        torch.cuda.empty_cache()
    report.free_after = free_bytes(device)
    report.seconds = time.monotonic() - start
    # a warning, so that the line shows at any sglang log level
    _LOGGER.warning(
        "aklr prewarm: ran %d served Points in %.1f s before serving (%s); %d failed, %d left%s; the engine's own code"
        " at %d Points, the largest and smallest served rows of %d scenarios, in %.1f s; %d failed, %d left",
        report.warmed,
        engine_start - start,
        ", ".join(f"{contract_id} {n} in {s:.0f} s" for contract_id, (n, s) in sorted(served.items()))
        or "none",
        report.failed,
        report.left,
        " (AKLR_PREWARM_SECONDS or the scratch budget): these compile at their first request"
        if report.left
        else "",
        report.engine,
        len(ends),
        engine_seconds,
        report.engine_failed,
        engine_left,
    )
    if report.free_before is not None and report.free_after is not None:
        missing = report.free_before - report.free_after
        if missing > _FREE_SLACK_BYTES:
            # sglang sized its pools on what was free before: what the prewarm keeps, a request finds taken
            _LOGGER.warning(
                "aklr prewarm: %.2f GiB of the device's memory did not come back: %.2f GiB free before,"
                " %.2f GiB after",
                missing / 2**30,
                report.free_before / 2**30,
                report.free_after / 2**30,
            )
        else:
            _LOGGER.warning(
                "aklr prewarm: free device memory %.2f GiB before and after", report.free_before / 2**30
            )
    return report


def _points(
    dispatcher: KernelDispatcher, table: DispatchTable, asked: set[FastKey]
) -> list[tuple[tuple, OpContract, WorkloadSpec, FastKey]]:
    """The scenario, schema, workload and match key of each Point ``table`` serves in a scenario of ``asked``, in
    schema order."""
    contract = dispatcher.contract
    codec = FastKeyCodec.from_contract(contract)
    var_axes = contract.var_axes
    var = {i for i, name in enumerate(contract.domain.axes) if name in var_axes}

    def scenario(key: FastKey) -> tuple:
        return tuple(value for i, value in enumerate(key) if i not in var)

    scenarios = {scenario(codec.match_key(key)) for key in asked}
    todo = {key for key in table.runnables if scenario(key) in scenarios}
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
                    points.append((scenario(key), schema, workload, key))
    return points


def _draw_bytes(distribution: Mapping[str, Any], dims: Sequence[int]) -> int:
    """The device memory the contract's own draw of an input of ``dims`` takes: a drawn value's bytes each, and
    for a row of distinct integers a key for each integer of the range."""
    values = math.prod(dims)
    if distribution.get("kind") == "int_range" and distribution.get("distinct") and dims:
        values = max(values, values // dims[-1] * (distribution["hi"] - distribution["lo"] + 1))
    return values * _DRAWN_VALUE_BYTES


def _draw_plan(
    schema_json: Mapping[str, Any],
    workload_json: Mapping[str, Any],
    distributions: Mapping[str, Mapping[str, Any]],
    draw_bytes: int,
) -> tuple[dict[str, tuple[int, int]], int]:
    """How each drawn input of the Point is drawn within ``draw_bytes``: by input drawn as rows, (its rows, the
    rows of one draw), and the bytes the largest draw takes. An input drawn whole is not in the plan; one whose
    distribution does not draw row by row, or whose single row is over ``draw_bytes``, keeps what it takes."""
    axes = schema_json["axes"]
    symbols = {
        name: axis["expr"] if axis["kind"] == "derived" else axis["lo"]
        for name, axis in axes.items()
        if axis["kind"] == "derived" or not axis["is_var"]
    }
    symbols.update(workload_json["axes"])
    rows_drawn: dict[str, tuple[int, int]] = {}
    largest = 0
    for name, distribution in distributions.items():
        dims = [d if isinstance(d, int) else symbols[d] for d in schema_json["inputs"][name]["shape"]]
        taken = _draw_bytes(distribution, dims)
        if taken > draw_bytes and distribution.get("kind") in _ROW_DRAWN and dims and dims[0] > 1:
            a_row = _draw_bytes(distribution, [1, *dims[1:]])
            rows = min(dims[0], max(1, draw_bytes // a_row))
            if rows < dims[0]:
                rows_drawn[name] = (dims[0], rows)
                taken = rows * a_row
        largest = max(largest, taken)
    return rows_drawn, largest


def _run_point(
    table: DispatchTable,
    schema: OpContract,
    workload: WorkloadSpec,
    match: FastKey,
    device: torch.device,
    scratch_bytes: int | None,
    draw_bytes: int,
    engine: bool = False,
) -> int | None:
    """Run ``table``'s kernel of ``match`` (``engine``: the contract's baseline instead) once on inputs drawn from the contract's distributions, stored in the
    schema's layout (a validation trial's call), an input whose draw is over ``draw_bytes`` as rows of one draw
    repeated. ``None`` when it ran; not run, the bytes its inputs and their largest draw take, when they are more
    than ``scratch_bytes``."""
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
    schema_json = schema.model_dump(mode="json", exclude={"kernel", "workloads"})
    workload_json = workload.model_dump(mode="json")
    rows_drawn, largest_draw = _draw_plan(schema_json, workload_json, distributions, draw_bytes)
    if scratch_bytes is not None and input_bytes + largest_draw > scratch_bytes:
        return input_bytes + largest_draw
    if rows_drawn:
        # the same inputs at the rows one draw makes: a shape's literal dims stand as they are
        inputs_json = dict(schema_json["inputs"])
        for name, (_, rows) in rows_drawn.items():
            inputs_json[name] = {**inputs_json[name], "shape": [rows, *inputs_json[name]["shape"][1:]]}
        schema_drawn = {**schema_json, "inputs": inputs_json}
    else:
        schema_drawn = schema_json
    drawn = semantics.row_major_inputs(
        schema_drawn, workload_json, distributions, input_set="prewarm", device=str(device)
    )
    for name, (full, rows) in rows_drawn.items():
        one = drawn[name]
        if one.shape[0] != rows:
            raise RuntimeError(f"{name} drawn at {rows} rows is stored as {tuple(one.shape)}")
        drawn[name] = one.repeat(-(-full // rows), *([1] * (one.ndim - 1)))[:full]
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
    if engine:
        contract.baseline.baseline(**call)
    else:
        table.runnables[match](**call)
    return None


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
