# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Serving traces, assets/traces/schemas.json, and the trace calls bench runs a workload's trials on."""

import json
from concurrent.futures import Future
from pathlib import Path

import pytest

from aklr.core.contract.registry import ContractRegistry
from aklr.core.platform import toolchain
from aklr.core.platform.device import DeviceTarget
from aklr.core.validation import BenchValidator, ValidationScope, traces
from aklr.core.validation.report import PlatformRecord
from aklr.core.validation.validators.bench import InputSampler
from aklr.plugins.sglang.layers.dsa_backend.trace import row_kv

ROOT = Path(__file__).resolve().parents[3]
TOPK = (
    ROOT
    / "aklr/plugins/sglang/layers/dsa_backend/impls/hip/dsa_topk_transform_topk2048/1a5994b58e0a84ae.json"
)
TARGET = DeviceTarget.from_names("gfx950", "MI355X")
PLATFORM = PlatformRecord("gfx950", "MI355X", 1, "7", "2", "3", "0.3")
HEADER = {"draft_tokens": 6, "page_size": 64, "table_pages": 4}


def load(path):
    registry = ContractRegistry.default()
    schema = registry.parse_schema(path.read_bytes(), str(path))
    return schema, registry.get(schema.contract_id)


def trace_root(tmp_path, kvs, listed=("dsa_topk_transform_topk2048",)):
    """A repository root whose one trace verifies a request of each of ``kvs`` keys, one a step."""
    (tmp_path / traces.DIRECTORY / "m").mkdir(parents=True)
    steps = [((6, kv),) for kv in kvs]
    traces.write(tmp_path / traces.DIRECTORY / f"m/t{traces.SUFFIX}", HEADER, steps)
    (tmp_path / traces.LISTING).write_text(json.dumps({name: ["m/t"] for name in listed}))
    return tmp_path


def test_a_trace_reads_back_as_written(tmp_path):
    root = trace_root(tmp_path, [10, 20])
    assert traces.read(root, "m/t") == (HEADER, (((6, 10),), ((6, 20),)))


def test_every_listed_trace_makes_calls_inside_its_schemas_contract():
    for name in traces.schemas(ROOT):
        schema, contract = load(next(ROOT.glob(f"aklr/plugins/**/impls/*/{name}/*.json")))
        calls = [traces.workload_calls(ROOT, schema, contract, w.axes, 3) for w in schema.workloads]
        assert any(calls)


@pytest.mark.parametrize(
    ("count", "kv"),
    [(3, [[60], [150], [210]]), (1, [[150]]), (20, [[30], [60], [90], [150], [180], [210], [240]])],
    ids=["three parts", "one part", "more parts than calls"],
)
def test_a_workload_takes_each_parts_median_call_by_work(tmp_path, count, kv):
    root = trace_root(tmp_path, [240, 30, 180, 60, 150, 90, 210])
    schema, contract = load(TOPK)
    six = next(w for w in schema.workloads if w.axes["n_tokens"] == 6)
    assert [c["kv"] for c in traces.workload_calls(root, schema, contract, six.axes, count)] == kv


def test_a_workload_no_trace_call_has_or_a_schema_not_listed_is_drawn(tmp_path):
    schema, contract = load(TOPK)
    six, twelve = (next(w for w in schema.workloads if w.axes["n_tokens"] == n) for n in (6, 12))
    root = trace_root(tmp_path, [100])
    assert traces.workload_calls(root, schema, contract, twelve.axes, 3) == ()
    other = trace_root(tmp_path / "other", [100], listed=())
    assert traces.workload_calls(other, schema, contract, six.axes, 3) == ()


@pytest.mark.parametrize(
    ("base", "changed", "names"),
    [
        ({"a": ["m/t"], "b": ["u"]}, [f"{traces.DIRECTORY}/m/t{traces.SUFFIX}"], {"a"}),
        ({"a": ["m/t"]}, [traces.LISTING], {"b"}),
        ({"a": ["m/t"], "b": ["u"], "c": ["m/t"]}, [traces.LISTING], {"c"}),
        (None, [traces.LISTING], {"a", "b"}),
        ({"a": ["m/t"], "b": ["u"]}, [f"{traces.DIRECTORY}/README.md"], set()),
    ],
    ids=["a trace a schema lists", "a schema listed", "a schema unlisted", "the listing new", "the readme"],
)
def test_the_schemas_whose_trace_calls_changed(tmp_path, base, changed, names):
    (tmp_path / traces.DIRECTORY).mkdir(parents=True)
    (tmp_path / traces.LISTING).write_text(json.dumps({"a": ["m/t"], "b": ["u"]}))
    base_text = None if base is None else json.dumps(base)
    assert traces.changed_schemas(tmp_path, changed, base_text) == names


@pytest.fixture
def topk_scope(monkeypatch):
    """The top-k's schema in this checkout, its HIP toolchain taken as installed."""
    monkeypatch.setattr(toolchain, "toolchain_version", lambda name: "7.15.0")
    return ValidationScope(ROOT, "", None, (TOPK,), (TOPK,))


def test_a_listed_schemas_workloads_run_a_trial_on_each_trace_call_at_its_sizes(topk_scope):
    (plan,) = BenchValidator(["cuda:0"]).plan(topk_scope, TARGET)
    traced = [w for w in plan.workloads if w.trace_calls]
    assert 0 < len(traced) < len(plan.workloads)
    workload = traced[0]
    sampler = InputSampler(plan.schema, workload.key.axes, workload.trace_calls)
    assert sampler.num_trials(5) == len(workload.trace_calls) == 3
    call = workload.trace_calls[0]
    sizes = sampler.sizes_of(0)
    assert sizes == workload.key.axes | call["axes"] != workload.key.axes
    (inputs,) = sampler.draw_group(0, 1, "cpu")
    assert inputs["lengths"].tolist() == row_kv(call)
    assert inputs["page_table_size_1"].shape == (sizes["n_seqs"], sizes["n_slots"])
    drawn = next(w for w in plan.workloads if not w.trace_calls)
    (inputs,) = InputSampler(plan.schema, drawn.key.axes).draw_group(0, 1, "cpu")
    assert inputs["page_table_size_1"].shape == (drawn.key.axes["n_seqs"], drawn.key.axes["n_slots"])


class Trials:
    """The bench's task processes, mocked: each workload's trials timed as ``times`` gives (Candidate, opponent)."""

    def __init__(self, times: dict[int, list[tuple[float, float]]]):
        self.times = times

    def for_devices(self, *_args, **_kwargs) -> "Trials":
        return self

    def __enter__(self) -> "Trials":
        return self

    def __exit__(self, *_exc) -> None:
        return None

    def submit(self, run, **_options) -> Future:
        results = []
        for workload in run.__self__.workloads:
            timed = self.times.get(workload.key.axes["n_tokens"], [(1.0, 1.0)] * 3)
            results.append(
                {
                    "key": {"axes": workload.key.axes},
                    "candidate_ms": [c for c, _ in timed],
                    "opponent_ms": [o for _, o in timed],
                }
            )
        future: Future = Future()
        future.devices, future.run_secs = ("cuda:0",), None
        future.set_result(json.dumps(results))
        return future


def test_a_workload_on_trace_calls_reports_each_call_and_its_trials_ratio(topk_scope, monkeypatch):
    (plan,) = BenchValidator(["cuda:0"]).plan(topk_scope, TARGET)
    workload = next(w for w in plan.workloads if w.trace_calls)
    n_tokens = workload.key.axes["n_tokens"]
    trials = Trials({n_tokens: [(1.0, 2.0), (1.0, 1.0), (2.0, 1.0)]})
    monkeypatch.setattr("aklr.core.validation.validators.bench.validator.Executor", trials)
    report = BenchValidator(["cuda:0"]).run(topk_scope, PLATFORM)
    records = {r.workload.axes["n_tokens"]: r for r in report.records}
    assert [(t.call["kv"], t.ratio) for t in records[n_tokens].trace_trials] == [
        (c["kv"], r) for c, r in zip(workload.trace_calls, (2.0, 1.0, 0.5), strict=True)
    ]
    assert records[n_tokens].inputs_cell() == "trace x3: 2.00 1.00 0.50"
    assert next(r for r in report.records if not r.trace_trials).inputs_cell() == "drawn"
