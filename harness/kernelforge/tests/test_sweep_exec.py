# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for the parallel sweep executor (GPU seam mocked)."""

from __future__ import annotations

import asyncio

from kernel_agents.mcp_server.tools.sweep import parse_bench_output, run_parallel_sweep


def test_parse_median_and_allclose():
    out = "BENCH: median=0.0174 ms (min=0.0173, max=0.0175)\nallclose: True\n"
    ms, correct = parse_bench_output(out)
    assert ms == 0.0174 and correct is True


def test_parse_snr_gates_correctness():
    ms, correct = parse_bench_output("median_ms: 0.009\nSNR: 8.1 dB", snr_threshold=20.0)
    assert ms == 0.009 and correct is False           # SNR below threshold -> incorrect
    ms, correct = parse_bench_output("median_ms: 0.009\nSNR: 82.8 dB", snr_threshold=20.0)
    assert correct is True


def test_parse_no_timing_is_unbenchable():
    assert parse_bench_output("CompilationError: ...") == (None, False)


def test_parse_no_correctness_signal_assumes_ok():
    ms, correct = parse_bench_output("median_ms: 0.010")
    assert ms == 0.010 and correct is True            # driver would have failed loudly


def test_parallel_sweep_benches_every_candidate_on_its_gpu():
    calls = []

    async def fake_bench(gpu, cfg, driver, env_var, args, timeout):
        calls.append((gpu, cfg["SPLIT_K"]))
        await asyncio.sleep(0)   # yield so all workers pick up a candidate before any finishes
        # synthetic: SPLIT_K=5 is fastest
        return {"gpu": gpu, "config": cfg, "wall_ms": abs(cfg["SPLIT_K"] - 5) + 1.0,
                "correct": True}

    cands = [{"SPLIT_K": k} for k in (1, 3, 5, 8)]
    results = asyncio.run(
        run_parallel_sweep(
            "driver.py", cands, [0, 1, 2, 3], "KF_CFG", _bench_one=fake_bench
        )
    )

    assert len(results) == 4
    assert {c[1] for c in calls} == {1, 3, 5, 8}       # all candidates benched
    assert {g for g, _ in calls} == {0, 1, 2, 3}       # spread across all GPUs
    fastest = min(results, key=lambda r: r["wall_ms"])
    assert fastest["config"]["SPLIT_K"] == 5


def test_parallel_sweep_serializes_per_gpu():
    # Two candidates on the SAME gpu must not run concurrently (would contend + mismeasure).
    in_flight = {"n": 0, "max": 0}

    async def fake_bench(gpu, cfg, driver, env_var, args, timeout):
        in_flight["n"] += 1
        in_flight["max"] = max(in_flight["max"], in_flight["n"])
        await asyncio.sleep(0)
        in_flight["n"] -= 1
        return {"gpu": gpu, "config": cfg, "wall_ms": 1.0, "correct": True}

    # 4 candidates, only 1 GPU -> must run strictly one at a time
    asyncio.run(
        run_parallel_sweep(
            "driver.py",
            [{"i": i} for i in range(4)],
            [0],
            "KF_CFG",
            _bench_one=fake_bench,
        )
    )
    assert in_flight["max"] == 1                        # never two benches on gpu 0 at once


def test_empty_returns_empty():
    assert asyncio.run(run_parallel_sweep("driver.py", [], [0], "KF_CFG")) == []
    assert asyncio.run(
        run_parallel_sweep("driver.py", [{"i": 1}], [], "KF_CFG")
    ) == []


def test_a_bench_that_exits_nonzero_is_unbenchable(tmp_path):
    from kernel_agents.mcp_server.tools.sweep import _default_bench_one

    driver = tmp_path / "driver.py"
    driver.write_text("import sys\nprint('median_ms: 0.001')\nprint('allclose: True')\nsys.exit(1)\n")
    result = asyncio.run(_default_bench_one(0, {}, str(driver), "CFG", None, 30))
    assert result["wall_ms"] is None and result["correct"] is False


def test_a_bench_past_its_time_is_killed_with_what_it_started(tmp_path):
    import os
    import time
    from pathlib import Path

    from kernel_agents.mcp_server.tools.sweep import _default_bench_one

    pid_file = tmp_path / "child.pid"
    driver = tmp_path / "driver.py"
    driver.write_text(
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])\n"
        f"open({str(pid_file)!r}, 'w').write(str(child.pid))\n"
        "time.sleep(600)\n"
    )
    result = asyncio.run(_default_bench_one(0, {}, str(driver), "CFG", None, 2))
    assert result["wall_ms"] is None
    child = int(pid_file.read_text())
    stat = Path(f"/proc/{child}/stat")
    for _ in range(50):
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        if stat.is_file() and stat.read_text().split()[2] == "Z":
            break
        time.sleep(0.1)
    else:
        raise AssertionError("the bench's child outlived the timeout")
