# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The start-up prewarm: every served Point of a scenario the engine's start asked for runs once on scratch inputs
before sglang serves, so that no kernel compiles at a request; on toy gemm kernels that list their calls, sglang's
hook registry and the schema files stood in."""

import logging
import math
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

import aklr.plugins.sglang as plugin
from aklr.core.contract.registry import ContractRegistry
from aklr.core.runtime.dispatch import DispatchTable, FallbackReason
from aklr.plugins.sglang import prewarm
from tests.op_case import KERNEL_TARGET, OpCase

# out = a @ b.T, the rows of each call listed
KERNEL = "ROWS = []\n\n\ndef run(*, a, b, out, **_):\n    ROWS.append(a.shape[0])\n    out.copy_(a @ b.mT)\n"
FAILING_KERNEL = "ROWS = []\n\n\ndef run(*, a, b, out, **_):\n    ROWS.append(a.shape[0])\n    raise RuntimeError('no such tile')\n"
OUT_OF_MEMORY_KERNEL = (
    "import torch\n\n\ndef run(*, a, b, out, **_):\n    raise torch.OutOfMemoryError('126 GiB')\n"
)
CPU = torch.device("cpu")


def gemm_schema(n, rows, source=KERNEL):
    """A schema of gemm@1.0 at ``n`` output columns serving ``rows``, its kernel ``source``."""
    case = next(c for c in OpCase.all() if c.contract_id == "gemm@1.0")
    point = case.point.model_copy(update={"axes": {**case.point.axes, "n": n}})
    contract = case.contract
    return contract.narrow(
        point,
        workloads=[
            contract.workload_for(point.model_copy(update={"axes": {**point.axes, "m": m}}), {}) for m in rows
        ],
        kernel={
            "language": "triton",
            "targets": [KERNEL_TARGET],
            "entry_point": "kernel.py::run",
            # the row counts make each schema's kernel its own content hash
            "sources": [{"path": "kernel.py", "content": f"# n {n} rows {rows}\n{source}"}],
        },
    )


def call_at(schema, m):
    """A call of ``schema``'s scenario at ``m`` rows, on the CPU."""
    contract = ContractRegistry.default().get(schema.contract_id)
    point = schema.point({"m": m}).model_copy(update={"contract_id": contract.contract_id})
    case = OpCase(point)
    return case.call(case.inputs())


@pytest.fixture
def served(default_dispatchers, builder_registry, monkeypatch):
    """gemm@1.0 serving two scenarios, n 16 at 4, 8 and 32 rows and n 24 at 4 and 8, in the process registry; the
    schema files read as these two. ``rows(schema)``: the rows of the calls its kernel got."""
    schemas = (gemm_schema(16, (4, 8, 32)), gemm_schema(24, (4, 8)))
    contract = ContractRegistry.default().get("gemm@1.0")
    dispatcher = default_dispatchers.dispatcher(contract)
    runnables = [builder_registry.build(s) for s in schemas]
    table = DispatchTable.from_schemas(
        contract, CPU, [(s, r, s.workloads) for s, r in zip(schemas, runnables, strict=True)], min_speedup=0
    )
    dispatcher.set_table(table)
    monkeypatch.setattr(
        prewarm, "read_schemas", lambda op_package: schemas if op_package == contract.op_package else ()
    )
    # the driver: no stream captures a graph
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def rows(schema):
        runnable = runnables[schemas.index(schema)]
        return sys.modules[runnable.metadata.misc["module_name"]].ROWS

    return SimpleNamespace(
        registry=default_dispatchers, dispatcher=dispatcher, table=table, schemas=schemas, rows=rows
    )


def test_the_other_points_of_an_asked_scenario_run_once_each(served):
    wide, narrow = served.schemas
    observation = prewarm.Observation(served.registry)
    assert isinstance(served.dispatcher.dispatch(call_at(wide, 4)), torch.Tensor)
    report = prewarm.run(observation, device=CPU, seconds=60)
    # 4 rows ran at the engine's own call; the scenario nobody asked for is left alone
    assert served.rows(wide) == [4, 32, 8]
    assert served.rows(narrow) == []
    assert (report.warmed, report.failed, report.left) == (2, 0, 0)


def test_a_call_that_fell_back_names_its_scenario_too(served):
    wide, narrow = served.schemas
    observation = prewarm.Observation(served.registry)
    # sglang's decode steps at a row count no kernel serves, asked without running (a route's fallback_reason)
    assert served.dispatcher.fallback_reason(call_at(narrow, 5)) is FallbackReason.NO_WORKLOAD
    prewarm.run(observation, device=CPU, seconds=60)
    assert served.rows(narrow) == [8, 4]
    assert served.rows(wide) == []


@pytest.fixture(autouse=True)
def engine_rows(monkeypatch):
    """The rows of each call of gemm@1.0's baseline, the engine's own code for the op, stood in: aiter's gemm, which
    no test here runs."""
    rows = []
    baseline = ContractRegistry.default().get("gemm@1.0").baseline
    monkeypatch.setattr(
        type(baseline), "baseline", lambda self, *, a, out, **_: rows.append(a.shape[0]) or {"out": out}
    )
    return rows


def test_the_engines_own_code_runs_at_the_ends_of_an_asked_scenario(served, engine_rows):
    wide, _ = served.schemas
    observation = prewarm.Observation(served.registry)
    # AKLR serves the calls of sglang's start, so the engine's own function is not entered by them: what it
    # compiles at its first call would compile at the first request AKLR does not serve
    served.dispatcher.dispatch(call_at(wide, 4))
    report = prewarm.run(observation, device=CPU, seconds=60)
    # the largest and the smallest rows AKLR serves, the smallest though a call ran its kernel already; not the
    # scenario nobody asked for
    assert engine_rows == [32, 4]
    assert (report.engine, report.engine_failed) == (2, 0)
    assert (report.warmed, report.failed, report.left) == (2, 0, 0)


def test_dispatch_is_as_it_was_afterwards(served):
    wide, _ = served.schemas
    observation = prewarm.Observation(served.registry)
    assert served.dispatcher.table is not served.table
    served.dispatcher.dispatch(call_at(wide, 4))
    warmed = set(served.table.warmed_keys)
    prewarm.run(observation, device=CPU, seconds=60)
    # the table sglang's start set, and no Point marked as run by a call of the engine
    assert served.dispatcher.table is served.table
    assert served.table.warmed_keys == warmed
    assert len(warmed) == 1


def test_it_stops_at_its_seconds(served, monkeypatch, caplog):
    wide, _ = served.schemas
    clock = iter(range(0, 1000, 40))
    monkeypatch.setattr(prewarm.time, "monotonic", lambda: next(clock))
    observation = prewarm.Observation(served.registry)
    served.dispatcher.dispatch(call_at(wide, 4))
    with caplog.at_level(logging.WARNING, logger=prewarm.__name__):
        report = prewarm.run(observation, device=CPU, seconds=60)
    assert (report.warmed, report.left) == (1, 1)
    assert "1 left" in caplog.text
    # the largest rows first: a prefill chunk's, which no graph of sglang's start runs
    assert served.rows(wide) == [4, 32]


def test_the_largest_rows_of_all_ops_run_first(served, monkeypatch):
    wide, narrow = served.schemas
    clock = iter(range(0, 1000, 10))
    monkeypatch.setattr(prewarm.time, "monotonic", lambda: next(clock))
    observation = prewarm.Observation(served.registry)
    for schema in (narrow, wide):
        served.dispatcher.fallback_reason(call_at(schema, 5))
    # three clock readings a Point: the seconds are over after three of the five
    report = prewarm.run(observation, device=CPU, seconds=85)
    assert served.rows(wide) == [32, 8]
    assert served.rows(narrow) == [8]
    assert (report.warmed, report.left) == (3, 2)


def test_a_point_larger_than_the_scratch_budget_is_left_and_named(served, caplog):
    wide, _ = served.schemas
    observation = prewarm.Observation(served.registry)
    served.dispatcher.dispatch(call_at(wide, 4))
    # a 32-row call's inputs, a 32 x 128 and b 16 x 128 in bf16, and the draw of a, 8 bytes a value
    budget = (32 * 128 + 16 * 128) * 2 + 32 * 128 * 8
    with caplog.at_level(logging.WARNING, logger=prewarm.__name__):
        report = prewarm.run(observation, device=CPU, seconds=60, scratch_bytes=budget - 1)
    assert served.rows(wide) == [4, 8]
    assert (report.warmed, report.left) == (1, 1)
    # named, with what it takes and what it may take
    (line,) = [r.getMessage() for r in caplog.records if "over the scratch budget" in r.getMessage()]
    assert wide.name in line
    assert "'m': 32" in line
    assert f"{budget} bytes" in line
    assert f"{budget - 1} bytes" in line


# sparse MLA's verify step, the inputs of each call listed
SPARSE_KERNEL = (
    "CALLS = []\n\n\ndef run(*, q, kv_cache, topk_indices, output, **_):\n"
    "    CALLS.append((q, kv_cache, topk_indices))\n    output.zero_()\n"
)


@pytest.fixture
def sparse(default_dispatchers, builder_registry, monkeypatch):
    """sparse_mla_verify@1.0 serving 4 and 32 tokens on a 512-row pool (8 heads, 576 bytes a row, top-128), asked
    for at 5 tokens. ``calls``: the inputs its kernel got; ``draws``: the bytes of each of torch's random draws, at
    the 8 bytes a value the bound counts."""
    case = OpCase.of("sparse_mla_verify@1.0")
    contract, point = case.contract, case.point
    points = [point.model_copy(update={"axes": {**point.axes, "n_tokens": n}}) for n in (4, 32)]
    schema = contract.narrow(
        point,
        workloads=[contract.workload_for(p, {}) for p in points],
        kernel={
            "language": "triton",
            "targets": [KERNEL_TARGET],
            "entry_point": "kernel.py::run",
            "sources": [{"path": "kernel.py", "content": SPARSE_KERNEL}],
        },
    )
    dispatcher = default_dispatchers.dispatcher(contract)
    runnable = builder_registry.build(schema)
    dispatcher.set_table(
        DispatchTable.from_schemas(contract, CPU, [(schema, runnable, schema.workloads)], min_speedup=0)
    )
    monkeypatch.setattr(prewarm, "read_schemas", lambda op_package: (schema,))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    draws = []
    for name, shape_at in (("randint", 2), ("randn", 0)):
        draw = getattr(torch, name)

        def recorded(*args, _draw=draw, _shape_at=shape_at, **kwargs):
            draws.append(math.prod(args[_shape_at]) * 8)
            return _draw(*args, **kwargs)

        monkeypatch.setattr(torch, name, recorded)
    observation = prewarm.Observation(default_dispatchers)
    asked = OpCase(point.model_copy(update={"axes": {**point.axes, "n_tokens": 5}}))
    assert dispatcher.fallback_reason(asked.call(asked.inputs())) is FallbackReason.NO_WORKLOAD
    draws.clear()
    calls = sys.modules[runnable.metadata.misc["module_name"]].CALLS
    return SimpleNamespace(observation=observation, schema=schema, calls=calls, draws=draws)


def test_no_draw_takes_more_than_the_draw_bound(sparse):
    # the contract's own draws at 32 tokens: 32 x 512 int64 keys for the top-k (131072 bytes), 512 x 576 and
    # 32 x 8 x 576 f32 for the pool and the queries
    report = prewarm.run(sparse.observation, device=CPU, seconds=60, draw_bytes=65536)
    assert (report.warmed, report.failed, report.left) == (2, 0, 0)
    assert max(sparse.draws) <= 65536
    # the 32-token call: the Point's shapes and dtypes, every index a slot of the pool or -1, a row's distinct
    q, kv_cache, topk_indices = next(call for call in sparse.calls if call[0].shape[0] == 32)
    assert (q.shape, q.dtype) == ((32, 8, 576), torch.float8_e4m3fn)
    assert (kv_cache.shape, kv_cache.dtype) == ((512, 576), torch.float8_e4m3fn)
    assert (topk_indices.shape, topk_indices.dtype) == ((32, 128), torch.int32)
    assert -1 <= int(topk_indices.min()) and int(topk_indices.max()) <= 511
    ordered = topk_indices.sort(dim=-1).values
    assert bool((ordered[:, 1:] != ordered[:, :-1]).all())


def test_a_point_whose_smallest_draw_is_over_the_scratch_budget_is_left_and_named(sparse, caplog):
    # a query row is 8 x 576 values: its draw alone is 36864 bytes, and no smaller draw makes a row
    with caplog.at_level(logging.WARNING, logger=prewarm.__name__):
        report = prewarm.run(sparse.observation, device=CPU, seconds=60, scratch_bytes=30000, draw_bytes=4096)
    assert (report.warmed, report.failed, report.left) == (0, 0, 2)
    assert sparse.calls == []
    assert sparse.draws == []
    named = [r.getMessage() for r in caplog.records if "over the scratch budget" in r.getMessage()]
    assert len(named) == 2
    assert all(sparse.schema.name in line for line in named)
    assert sorted(line.split(" at ")[1].split(" is left")[0] for line in named) == [
        "{'n_tokens': 32, 'n_slots': 512}",
        "{'n_tokens': 4, 'n_slots': 512}",
    ]


@pytest.mark.parametrize(
    ("after", "said"),
    [
        (40 * 2**30, "free device memory 40.00 GiB before and after"),
        (25 * 2**30, "15.00 GiB of the device's memory did not come back"),
    ],
)
def test_the_free_device_memory_before_and_after_is_logged(served, monkeypatch, caplog, after, said):
    wide, _ = served.schemas
    free = iter((40 * 2**30, after))
    monkeypatch.setattr(prewarm, "free_bytes", lambda device: next(free))
    observation = prewarm.Observation(served.registry)
    served.dispatcher.dispatch(call_at(wide, 4))
    with caplog.at_level(logging.WARNING, logger=prewarm.__name__):
        report = prewarm.run(observation, device=CPU, seconds=60)
    assert (report.free_before, report.free_after) == (40 * 2**30, after)
    assert said in caplog.text
    # half of what was free is the scratch budget: both Points fit it
    assert report.warmed == 2


def test_a_kernel_that_fails_is_logged_and_the_rest_still_runs(
    default_dispatchers, builder_registry, monkeypatch, caplog
):
    schemas = (gemm_schema(16, (4, 8, 32), FAILING_KERNEL), gemm_schema(24, (4, 8)))
    contract = ContractRegistry.default().get("gemm@1.0")
    dispatcher = default_dispatchers.dispatcher(contract)
    built = [(s, builder_registry.build(s), s.workloads) for s in schemas]
    dispatcher.set_table(DispatchTable.from_schemas(contract, CPU, built, min_speedup=0))
    monkeypatch.setattr(prewarm, "read_schemas", lambda op_package: schemas)
    observation = prewarm.Observation(default_dispatchers)
    for schema in schemas:
        dispatcher.fallback_reason(call_at(schema, 5))
    with caplog.at_level(logging.WARNING, logger=prewarm.__name__):
        report = prewarm.run(observation, device=CPU, seconds=60)
    assert (report.warmed, report.failed, report.left) == (2, 3, 0)
    assert "no such tile" in caplog.text


def test_a_point_the_device_has_no_memory_for_is_left(
    default_dispatchers, builder_registry, monkeypatch, caplog
):
    schema = gemm_schema(16, (4, 8), OUT_OF_MEMORY_KERNEL)
    contract = ContractRegistry.default().get("gemm@1.0")
    dispatcher = default_dispatchers.dispatcher(contract)
    built = [(schema, builder_registry.build(schema), schema.workloads)]
    dispatcher.set_table(DispatchTable.from_schemas(contract, CPU, built, min_speedup=0))
    monkeypatch.setattr(prewarm, "read_schemas", lambda op_package: (schema,))
    observation = prewarm.Observation(default_dispatchers)
    dispatcher.fallback_reason(call_at(schema, 5))
    with caplog.at_level(logging.WARNING, logger=prewarm.__name__):
        report = prewarm.run(observation, device=CPU, seconds=60)
    # as one over the scratch budget: not a kernel's failure, and one line for all of them
    assert (report.warmed, report.failed, report.left) == (0, 0, 2)
    assert len(caplog.records) == 1


def test_an_op_ranks_call_together_is_not_run_alone(default_dispatchers, builder_registry, monkeypatch):
    case = next(c for c in OpCase.all() if c.contract.ranks is not None)
    schema = case.schema(
        "def run(**call):\n    raise AssertionError('run on one rank alone')\n", language="triton"
    )
    dispatcher = default_dispatchers.dispatcher(case.contract)
    built = [(schema, builder_registry.build(schema), schema.workloads)]
    table = DispatchTable.from_schemas(case.contract, CPU, built, min_speedup=0)
    dispatcher.set_table(table)
    monkeypatch.setattr(prewarm, "read_schemas", lambda op_package: (schema,))
    observation = prewarm.Observation(default_dispatchers)
    assert dispatcher.table is table
    report = prewarm.run(observation, device=CPU, seconds=60)
    assert (report.warmed, report.failed, report.left) == (0, 0, 0)


ENGINE_INIT = "sglang.srt.managers.scheduler.Scheduler.__init__"
AKLR_START = "sglang.srt.model_executor.model_runner.ModelRunner.init_torch_distributed"


@pytest.fixture
def sglang_hooks(monkeypatch):
    """The hooks register() leaves with sglang, by target: [(hook, type)]; AKLR's start, its compatibility patches
    and its routes stood in."""
    registered = {}
    registry = ModuleType("sglang.srt.plugins.hook_registry")
    registry.HookType = SimpleNamespace(AROUND="around", AFTER="after")
    registry.HookRegistry = SimpleNamespace(
        register=lambda target, fn, kind: registered.setdefault(target, []).append((fn, kind))
    )
    monkeypatch.setitem(sys.modules, registry.__name__, registry)
    monkeypatch.setattr(plugin, "register_sglang_plugin", lambda: None)
    monkeypatch.setattr(plugin.compat, "apply", lambda framework: None)
    monkeypatch.setattr(plugin.hook, "install", lambda: None)
    monkeypatch.setattr(plugin.monokernels, "register_specs", lambda: None)
    return registered


@pytest.mark.parametrize(
    ("variables", "hooked"),
    [
        ({"AKLR_SGLANG_PLUGIN": "1"}, True),
        ({"AKLR_AITER_PLUGIN": "1"}, True),
        ({"AKLR_AITER_PLUGIN": "capture"}, False),
        ({"AKLR_SGLANG_PLUGIN": "1", "AKLR_PREWARM_SECONDS": "0"}, False),
        ({"AKLR_SGLANG_PLUGIN": "1", "AKLR_DISABLE": "1"}, False),
        ({}, False),
    ],
)
def test_the_plugin_hooks_it_unless_switched_off(monkeypatch, aiter_plugin, sglang_hooks, variables, hooked):
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    plugin.register()
    assert (ENGINE_INIT in sglang_hooks) == hooked
    assert [kind for _, kind in sglang_hooks.get(ENGINE_INIT, [])] == ["after"] * hooked


def test_the_hooks_observe_from_aklrs_start_and_run_at_the_end_of_engine_init(
    served, monkeypatch, aiter_plugin, sglang_hooks
):
    wide, _ = served.schemas
    monkeypatch.setenv("AKLR_SGLANG_PLUGIN", "1")
    monkeypatch.setattr(prewarm, "current_device", lambda: CPU)
    # AKLR's start has set the tables already (the fixture); init_once then does nothing
    served.registry.is_initialized = True
    plugin.register()
    ((start, _),) = sglang_hooks[AKLR_START]
    ((end, _),) = sglang_hooks[ENGINE_INIT]
    assert start(None, "model runner") is None
    served.dispatcher.dispatch(call_at(wide, 4))
    # a draft model's runner starts torch.distributed again: one observation still
    assert start(None, "draft model runner") is None
    assert end(None, "scheduler") is None
    assert served.rows(wide) == [4, 32, 8]
    assert served.dispatcher.table is served.table
