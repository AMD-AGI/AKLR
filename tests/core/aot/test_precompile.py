# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import json
import os
import subprocess
import sys

import pytest

from aklr.core import aot
from aklr.core.platform.device import DeviceTarget
from tests.core.aot.precompile_cases import (
    COMPILE,
    MI355X,
    REPOSITORY,
    committed,
    precompiled,
    requested,
    requests_in,
    scope_of,
    toy_gemm,
)


@pytest.fixture
def any_toolchain(monkeypatch):
    """Every toolchain a kernel requires installed, as on the CI image: planning skips no toy kernel."""
    from aklr.core.platform import toolchain

    monkeypatch.setattr(toolchain, "toolchain_version", lambda name: "3.8.0")


def test_trace_views_keep_storage_offsets_strides_and_aliases_for_compilation():
    import torch

    from aklr.core.validation.validators.bench import ContractWorkload

    base = torch.empty((6, 8), device="meta")
    views = {"left": base[1:, 1::2], "right": base[2:, 3::2], "other": torch.empty_like(base)}
    inputs = ContractWorkload.allocate_views(views, torch.device("cpu"))
    for name, view in views.items():
        assert inputs[name].stride() == view.stride()
        assert inputs[name].storage_offset() == view.storage_offset()
    assert inputs["left"].untyped_storage() == inputs["right"].untyped_storage()
    assert inputs["left"].untyped_storage() != inputs["other"].untyped_storage()


def test_a_schema_on_several_ranks_asks_for_its_calls_on_them_and_aot_leaves_them_to_the_gpu(
    tmp_path, any_toolchain, monkeypatch
):
    from tests.op_case import KERNEL_TARGET, OpCase

    kernel = {
        "language": "triton",
        "targets": [KERNEL_TARGET],
        "requires": {"triton": ">=0"},
        "entry_point": "kernel.py::run",
        "sources": [{"path": "kernel.py", "content": "def run(**_): ...\n"}],
    }
    paths = []
    for index, (contract_id, attrs, axes) in enumerate(
        (
            ("mega_moe@1.0", {"ep_size": 8}, {}),
            ("mega_moe@1.0", {"ep_size": 2}, {}),
            ("kimi_k3_latent_moe_tail@1.0", {"tp_size": 2}, {}),
            ("gemm@1.0", {}, {}),
        )
    ):
        case = OpCase.of(contract_id)
        point = case.point.model_copy(
            update={"attrs": case.point.attrs | attrs, "axes": case.point.axes | axes}
        )
        schema = case.contract.narrow(point, workloads=[case.contract.workload_for(point, {})], kernel=kernel)
        path = (
            tmp_path
            / f"aklr/plugins/aiter/provider/{schema.op_type}/impls/triton/{schema.name}/{index:016}.json"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(schema.schema_text(), encoding="utf-8")
        paths.append(path)
    ep8, ep2, kimi, one_rank = (str(path.relative_to(tmp_path)) for path in paths)
    asked, _ = requested(monkeypatch, tmp_path, paths)
    ranks = {key: request.ranks for key, request in requests_in(asked).items()}
    assert ranks == {
        (ep8, "candidate"): 8,
        (f"{ep8} [baseline]", "baseline"): 8,
        (ep2, "candidate"): 2,
        (f"{ep2} [baseline]", "baseline"): 2,
        (kimi, "candidate"): 2,
        (f"{kimi} [baseline]", "baseline"): 2,
        (one_rank, "candidate"): 1,
        (f"{one_rank} [baseline]", "baseline"): 1,
    }
    several = [request for request in requests_in(asked).values() if request.ranks > 1]
    outcomes = COMPILE(several, target=MI355X)
    assert len(outcomes) == 6 and {outcome.status for outcome in outcomes} == {"fallback"}
    assert all("first call on the GPU" in outcome.reason for outcome in outcomes)


def test_a_schema_asks_for_its_candidates_calls_and_timed_for_its_baselines_too(
    tmp_path, any_toolchain, monkeypatch
):
    path = toy_gemm(tmp_path, "toy", "def run(**_):\n    pass\n")
    relative = str(path.relative_to(tmp_path))
    asked, _ = requested(monkeypatch, tmp_path, [path], timed=False)
    assert [(item.key, item.role) for item in asked] == [
        (relative, "candidate"),
        ("flush_l2_cache", "helper"),
    ]
    candidate = requests_in(asked)[relative, "candidate"]
    assert (candidate.schema.kernel.language, candidate.covers) == ("triton", (relative,))

    asked, _ = requested(monkeypatch, tmp_path, [path])
    assert [(item.key, item.role) for item in asked] == [
        (relative, "candidate"),
        (f"{relative} [baseline]", "baseline"),
        ("flush_l2_cache", "helper"),
    ]
    baseline = requests_in(asked)[f"{relative} [baseline]", "baseline"]
    assert (baseline.schema, baseline.covers) == (None, (relative,))


def test_call_discovery_releases_the_baseline_before_reusing_a_worker(tmp_path, any_toolchain, monkeypatch):
    from aklr.core.validation import OpBench

    path = toy_gemm(tmp_path, "toy", "def run(**_): pass\n")
    asked, _ = requested(monkeypatch, tmp_path, [path])
    request = requests_in(asked)[f"{path.relative_to(tmp_path)} [baseline]", "baseline"]
    events = []
    monkeypatch.setattr(OpBench, "setup", staticmethod(lambda schema: events.append("setup")))
    monkeypatch.setattr(OpBench, "teardown", staticmethod(lambda schema: events.append("teardown")))
    calls = request.calls()
    next(calls)
    calls.close()
    assert events == ["setup", "teardown"]


def test_a_scope_without_schemas_compiles_nothing_without_loading_any_op_or_aiter(tmp_path, monkeypatch):
    (tmp_path / "aklr/plugins").mkdir(parents=True)
    code = (
        "import json, sys\n"
        "sys.modules['aklr.plugins.aiter'] = None\n"
        "from aklr.core.platform.device import DeviceTarget\n"
        "from aklr.core.validation import BenchValidator, ValidationScope\n"
        "scope = ValidationScope.of_working_tree(None, None)\n"
        "stats = BenchValidator(()).precompile(scope, DeviceTarget.from_names('gfx950', 'MI355X'))\n"
        "print(json.dumps([stats['schema_paths'], stats['outcomes'], 'aiter' in sys.modules]))\n"
    )
    committed(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(REPOSITORY), prepend=os.pathsep)
    run = subprocess.run(
        [sys.executable, "-c", code],
        env=os.environ | {"GPU_ARCHS": "gfx950"},
        cwd=tmp_path, capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert run.returncode == 0, run.stdout[-1500:] + run.stderr[-1500:]
    assert json.loads(run.stdout.splitlines()[-1]) == [[], [], False]


@pytest.mark.parametrize(
    ("gpu_archs", "target", "message"),
    [
        ("gfx942", MI355X, "GPU_ARCHS is gfx942, not gfx950"),
        ("gfx950", DeviceTarget.from_names("gfx950", None), "complete"),
        ("gfx942", DeviceTarget.from_names(None, "MI300X"), "complete"),
    ],
    ids=["GPU_ARCHS of another arch", "missing hardware", "missing arch"],
)
def test_a_target_the_cpu_cannot_compile_for_is_refused(tmp_path, monkeypatch, gpu_archs, target, message):
    from aklr.core.validation import BenchValidator

    monkeypatch.setenv("GPU_ARCHS", gpu_archs)
    scope = scope_of(tmp_path, [])
    with pytest.raises(ValueError, match=message):
        BenchValidator(()).precompile(scope, target)


def test_the_precompile_stats_say_what_each_task_did(tmp_path, monkeypatch, any_toolchain):
    monkeypatch.setenv("GPU_ARCHS", "gfx950")
    calls = []

    def compile_batch(tasks, *, target, **options):
        assert target == MI355X
        from aklr.core.aot import CompileOutcome

        calls.append(([task.key for task in tasks], options))
        return tuple(
            CompileOutcome(
                task.key, "triton" if task.role == "helper" else "flydsl", "compiled", role=task.role
            )
            for task in tasks
        )

    monkeypatch.setattr(aot, "compile", compile_batch)
    path = toy_gemm(tmp_path, "toy", "def run(**_):\n    pass\n", "flydsl")
    stats, outcomes = precompiled(scope_of(tmp_path, [path]), timed=False, workers=3, budget_secs=60)
    ((keys, options),) = calls
    assert options == {"workers": 3, "timeout_secs": 1800.0, "budget_secs": 60}
    assert "cpus" not in stats and "memory_gib" not in stats
    assert keys == [str(path.relative_to(tmp_path)), "flush_l2_cache"]
    assert stats["schema_paths"] == [str(path.relative_to(tmp_path))]
    assert (stats["timed"], stats["num_trials"], stats["workers"]) == (False, 3, 3)
    assert stats["target"] == {"arch": "gfx950", "hardware": "MI355X"}
    assert stats["statuses"]["compiled"] == 2 and set(outcomes) == set(keys)
    assert stats["by_backend"]["flydsl"]["compiled"] == 1
    assert stats["by_role"]["helper"]["compiled"] == 1
