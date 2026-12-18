# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Container-owned PMC harness contract tests."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from kernel_agents.mcp_server.tools import pmc


class _CompletedProcess:
    returncode = 0

    async def communicate(self):
        return b"", b""

    def kill(self):
        pass


def _run(coro):
    # dev-john's older tests use asyncio.get_event_loop() after this module.
    # Leave a current loop installed instead of asyncio.run() closing it.
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    return loop.run_until_complete(coro)


def _profile_on_host(monkeypatch, rocm_sdk):
    monkeypatch.setitem(sys.modules, "rocm_sdk", rocm_sdk)
    launches = []

    async def _create(*cmd, **kwargs):
        launches.append((cmd, kwargs["env"]))
        return _CompletedProcess()

    monkeypatch.setattr(pmc.asyncio, "create_subprocess_exec", _create)
    result = _run(pmc.profile_pmc("driver.py", driver_args=["--shape", "b=1"]))
    return result, launches


def test_host_mode_profiles_with_the_rocm_sdk_runtime_torch_loads(monkeypatch):
    runtime_root = Path("/wheel/runtime root")
    libraries = {"rocprofiler-sdk": [runtime_root / "lib" / "librocprofiler-sdk.so.1"]}
    rocm_sdk = SimpleNamespace(find_libraries=libraries.__getitem__)

    _result, [(cmd, environment)] = _profile_on_host(monkeypatch, rocm_sdk)

    assert cmd[:4] == ("rocprofv3", "--rocm-root", str(runtime_root), "--pmc")
    assert cmd[-2:] == ("--shape", "b=1")
    assert environment is None


def test_host_mode_without_rocm_sdk_runs_rocprofv3_from_path(monkeypatch):
    _result, [(cmd, environment)] = _profile_on_host(monkeypatch, None)

    assert cmd[:2] == ("rocprofv3", "--pmc")
    assert "--rocm-root" not in cmd
    assert environment is None


@pytest.mark.parametrize("error", [FileNotFoundError, ModuleNotFoundError])
def test_host_mode_reports_a_missing_rocm_sdk_runtime_without_profiling(monkeypatch, error):
    def find_libraries(name):
        raise error("librocprofiler-sdk.so.1")

    result, launches = _profile_on_host(
        monkeypatch, SimpleNamespace(find_libraries=find_libraries)
    )

    assert result == {
        "success": False,
        "message": "Failed to launch rocprofv3: librocprofiler-sdk.so.1",
    }
    assert launches == []


def test_harness_mode_delegates_profiler_and_ignores_agent_info(
    tmp_path, monkeypatch
):
    def find_libraries(name):
        raise AssertionError("harness mode owns its profiler runtime")

    monkeypatch.setitem(
        sys.modules, "rocm_sdk", SimpleNamespace(find_libraries=find_libraries)
    )
    outdir = tmp_path / "profile"
    outdir.mkdir()
    monkeypatch.setattr(pmc.tempfile, "mkdtemp", lambda prefix: str(outdir))
    captured = {}

    async def _create(*cmd, **kwargs):
        captured["cmd"] = cmd
        captured["env"] = kwargs["env"]
        counters = pmc.json.loads(kwargs["env"][pmc.PMC_HARNESS_COUNTERS_ENV])
        (outdir / "counter_collection.csv").write_text(
            ",".join(
                [
                    "KernelName",
                    "Grid_Size",
                    "Workgroup_Size",
                    *counters,
                ]
            )
            + "\n"
            + ",".join(["kernel", "256", "256", *(["1"] * len(counters))])
            + "\n"
        )
        (outdir / "agent_info.csv").write_text(
            "Name,Cu_Count,Wave_Front_Size\nAgent 2,256,64\n"
        )
        return _CompletedProcess()

    monkeypatch.setattr(pmc.asyncio, "create_subprocess_exec", _create)
    result = _run(
        pmc.profile_pmc(
            "driver.py",
            driver_args=["--shape", "b=1"],
            execution_mode="harness",
            environment={"WORKLOAD_CHECKOUT": "/repo/under/test"},
        )
    )

    assert result["success"] is True
    assert result["n_kernels"] == 1
    assert result["raw_csv_path"].endswith("counter_collection.csv")
    # The profiler runs from its own temp dir, so the driver path is made absolute.
    assert captured["cmd"] == (
        pmc.sys.executable,
        pmc.os.path.abspath("driver.py"),
        "--shape",
        "b=1",
    )
    environment = captured["env"]
    assert environment[pmc.PMC_HARNESS_ENV] == "1"
    assert environment[pmc.PMC_HARNESS_OUTPUT_DIR_ENV] == str(outdir)
    assert pmc.json.loads(environment[pmc.PMC_HARNESS_COUNTERS_ENV]) == (
        pmc.COUNTER_SETS["standard"]
    )
    assert environment[pmc.PMC_HARNESS_OUTPUT_FORMAT_ENV] == "csv"
    assert environment["WORKLOAD_CHECKOUT"] == "/repo/under/test"


def test_profile_pmc_returns_compact_hot_kernel_summary(tmp_path, monkeypatch):
    outdir = tmp_path / "profile"
    outdir.mkdir()
    monkeypatch.setattr(pmc.tempfile, "mkdtemp", lambda prefix: str(outdir))
    long_name = "void very_long_kernel<" + ("x" * 400) + ">"

    async def _create(*cmd, **kwargs):
        counters = pmc.json.loads(kwargs["env"][pmc.PMC_HARNESS_COUNTERS_ENV])
        rows = [
            ["KernelName", "Dispatch_ID", "Grid_Size", "Workgroup_Size",
             "Start_Timestamp", "End_Timestamp", *counters],
            [long_name, "1", "512", "256", "10", "1010", *(["2"] * len(counters))],
            [long_name, "2", "512", "256", "1010", "3010", *(["3"] * len(counters))],
            ["short_kernel", "3", "256", "256", "3010", "3510", *(["1"] * len(counters))],
        ]
        (outdir / "counter_collection.csv").write_text(
            "\n".join(",".join(row) for row in rows) + "\n"
        )
        return _CompletedProcess()

    monkeypatch.setattr(pmc.asyncio, "create_subprocess_exec", _create)
    result = _run(pmc.profile_pmc("driver.py", execution_mode="harness"))

    assert result["success"] is True
    assert result["compact"] is True
    assert result["n_dispatches"] == 3
    assert result["n_kernels"] == 2
    assert "Raw CSV:" in result["message"]
    assert len(result["message"]) < 1000
    hot = result["kernels"][0]
    assert hot["n_dispatches"] == 2
    assert hot["total_duration_ns"] == 3000
    assert hot["avg_duration_ns"] == 1500
    assert hot["name"].endswith("#" + hot["name_hash"][:10])
    assert len(hot["name"]) < len(long_name)


def test_unknown_harness_execution_mode_fails_before_launch():
    result = _run(
        pmc.profile_pmc("driver.py", execution_mode="container-magic")
    )
    assert result["success"] is False
    assert "container-magic" in result["message"]


def test_default_counter_sets_account_for_fp8_mfma():
    assert "SQ_INSTS_VALU_MFMA_F8" in pmc.COUNTER_SETS["standard"]
    assert "SQ_INSTS_VALU_MFMA_F8" in pmc.COUNTER_SETS["full"]
    assert "SQ_INSTS_VALU_MFMA_F8" in pmc.COUNTER_SETS["compute"]
    assert "GRBM_GUI_ACTIVE" in pmc.COUNTER_SETS["full"]
    assert "SQ_LDS_IDX_ACTIVE" in pmc.COUNTER_SETS["full"]
    assert "FETCH_SIZE" in pmc.COUNTER_SETS["full"]
    assert "MeanOccupancyPerCU" in pmc.COUNTER_SETS["full"]
    assert "SIMD_UTILIZATION" not in pmc.COUNTER_SETS["full"]
    assert "SerializedAtomicRatio" not in pmc.COUNTER_SETS["full"]


def test_named_counter_sets_use_hardware_validated_passes():
    expected = {
        "memory": "vmem_issue",
        "compute": "compute_issue",
        "lds": "lds_sync",
        "waves": "wave_occupancy",
        "tcc_cache": "tcc_cache",
        "tcc_dram": "tcc_dram",
        "hbm_read": "hbm_read",
        "hbm_write": "hbm_write",
        "runtime": "runtime",
        "atomic": "atomic",
    }
    for counter_set, pass_id in expected.items():
        assert pmc.COUNTER_SETS[counter_set] == pmc.FULL_COUNTER_PASSES[pass_id]
    assert "SQ_WAIT_INST_VMEM" not in pmc.COUNTER_SETS["memory"]


def test_full_counter_set_runs_hardware_compatible_independent_passes(
    tmp_path, monkeypatch
):
    calls = []

    def _mkdtemp(prefix):
        outdir = tmp_path / f"pass-{len(calls)}"
        outdir.mkdir()
        return str(outdir)

    async def _create(*cmd, **kwargs):
        counters = pmc.json.loads(kwargs["env"][pmc.PMC_HARNESS_COUNTERS_ENV])
        outdir = Path(kwargs["env"][pmc.PMC_HARNESS_OUTPUT_DIR_ENV])
        calls.append(counters)
        (outdir / "counter_collection.csv").write_text(
            ",".join(
                [
                    "KernelName",
                    "Grid_Size",
                    "Workgroup_Size",
                    *counters,
                ]
            )
            + "\n"
            + ",".join(["kernel", "256", "256", *(["1"] * len(counters))])
            + "\n"
        )
        return _CompletedProcess()

    monkeypatch.setattr(pmc.tempfile, "mkdtemp", _mkdtemp)
    monkeypatch.setattr(pmc.asyncio, "create_subprocess_exec", _create)
    result = _run(
        pmc.profile_pmc(
            "driver.py",
            counter_set="full",
            execution_mode="harness",
        )
    )

    assert result["success"] is True
    assert calls == list(pmc.FULL_COUNTER_PASSES.values())
    assert len(result["passes"]) == len(pmc.FULL_COUNTER_PASSES) == 10
    assert len(result["requested_counters"]) == 41
    assert result["actual_counters"] == sorted(result["requested_counters"])
    assert {kernel["pass_id"] for kernel in result["kernels"]} == set(
        pmc.FULL_COUNTER_PASSES
    )
    assert len(result["analysis_kernels"]) == 1
    analysis = result["analysis_kernels"][0]
    assert set(analysis["counters"]) == set(result["requested_counters"])
    assert analysis["pass_ids"] == list(pmc.FULL_COUNTER_PASSES)


def test_compaction_averages_derived_metrics_instead_of_summing_dispatches():
    kernels = [
        pmc.KernelPMC(
            kernel_name="kernel",
            counters={"MeanOccupancyPerCU": value, "SQ_INSTS_VMEM": 10},
            start_timestamp_ns=0,
            end_timestamp_ns=duration,
        )
        for value, duration in ((0.2, 100), (0.4, 300))
    ]

    summary = pmc._compact_kernel_summaries(kernels, 256)[0]

    assert summary["counters"]["MeanOccupancyPerCU"] == 0.35
    assert summary["counters"]["SQ_INSTS_VMEM"] == 20
