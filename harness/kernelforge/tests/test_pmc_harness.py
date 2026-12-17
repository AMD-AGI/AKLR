# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Container-owned PMC harness contract tests."""

from __future__ import annotations

import asyncio
import gc
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from kernel_agents.mcp_server.tools import pmc


class _CompletedProcess:
    returncode = 0

    async def wait(self):
        return 0


class _ExitsWhileStopping:
    returncode = None

    def __init__(self):
        self.waits = 0

    async def wait(self):
        self.waits += 1
        if self.waits == 1:
            await asyncio.sleep(60)
        return 0

    def terminate(self):
        raise ProcessLookupError


def test_profile_pmc_timeout_tolerates_process_exiting_before_terminate(monkeypatch):
    async def _create(*cmd, **kwargs):
        return _ExitsWhileStopping()

    monkeypatch.setattr(pmc.asyncio, "create_subprocess_exec", _create)

    result = _run(pmc.profile_pmc("driver.py", timeout_sec=0.01, execution_mode="harness"))

    assert result == {"success": False, "message": "TIMEOUT after 0.01s"}


def _run(coro):
    # dev-john's older tests use asyncio.get_event_loop() after this module.
    # Leave a current loop installed instead of asyncio.run() closing it.
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    return loop.run_until_complete(coro)


def _process_is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        stat = Path(f"/proc/{pid}/stat").read_text()
    except (ProcessLookupError, FileNotFoundError):
        return False
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


@pytest.mark.parametrize("ending", ["timeout", "cancel"])
def test_profile_pmc_stopping_terminates_driver_without_waiting_for_inherited_stdio(
    tmp_path, monkeypatch, ending
):
    pid_file = tmp_path / "escapee.pid"
    terminated_file = tmp_path / "terminated"
    driver = tmp_path / "driver.py"
    driver.write_text(
        textwrap.dedent(
            """
            import os
            import signal
            import subprocess
            import sys
            import time

            def stop(signum, frame):
                with open(os.environ["PMC_TEST_TERMINATED_FILE"], "w") as handle:
                    handle.write(str(os.getpgrp()))
                sys.exit(0)

            signal.signal(signal.SIGTERM, stop)
            escapee = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(60)"],
                start_new_session=True,
            )
            pid_file = os.environ["PMC_TEST_ESCAPEE_PID_FILE"]
            with open(pid_file + ".tmp", "w") as handle:
                handle.write(str(escapee.pid))
            os.replace(pid_file + ".tmp", pid_file)
            time.sleep(60)
            """
        )
    )
    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    unraisable = []
    monkeypatch.setattr(sys, "unraisablehook", unraisable.append)

    async def stop_profile():
        profile = asyncio.create_task(
            pmc.profile_pmc(
                str(driver),
                timeout_sec=1 if ending == "timeout" else 60,
                execution_mode="harness",
                environment={
                    "PMC_TEST_ESCAPEE_PID_FILE": str(pid_file),
                    "PMC_TEST_TERMINATED_FILE": str(terminated_file),
                },
            )
        )
        if ending == "timeout":
            return await profile
        deadline = time.monotonic() + 10
        while not pid_file.exists():
            if profile.done():
                pytest.fail(f"PMC driver ended before writing its PID: {profile.result()}")
            if time.monotonic() > deadline:
                pytest.fail("PMC driver did not write its PID within 10s")
            await asyncio.sleep(0.05)
        profile.cancel()
        try:
            await profile
        except asyncio.CancelledError:
            return "cancelled"

    escapee_pid = None
    try:
        result = asyncio.run(asyncio.wait_for(stop_profile(), timeout=10))
        assert pid_file.exists(), f"PMC driver did not write its PID: {result}"
        escapee_pid = int(pid_file.read_text())
        gc.collect()

        assert result == {
            "timeout": {"success": False, "message": "TIMEOUT after 1s"},
            "cancel": "cancelled",
        }[ending]
        assert terminated_file.read_text() == str(os.getpgrp())
        assert [str(item.exc_value) for item in unraisable] == []
        assert unrelated.poll() is None
    finally:
        if escapee_pid is not None and _process_is_running(escapee_pid):
            os.kill(escapee_pid, signal.SIGKILL)
        unrelated.kill()
        unrelated.wait()


def test_harness_mode_delegates_profiler_and_ignores_agent_info(
    tmp_path, monkeypatch
):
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
