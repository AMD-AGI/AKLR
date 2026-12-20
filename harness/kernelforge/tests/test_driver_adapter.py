# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The driver the engine calls: correctness passed through, benchmarks scored against the anchor and paired with the
kernel kept so far."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ADAPTER = Path(__file__).resolve().parents[1] / "utils" / "driver_adapter.py"


def _adapter(workspace: Path, *args: str, **env: str) -> subprocess.CompletedProcess:
    environment = {
        "PATH": "/usr/bin:/bin",
        "AKLR_FORGE_DRIVER": str(workspace / "driver.py"),
        "AKLR_FORGE_STATE": str(workspace / "forge_experiments" / "kernelforge"),
        **env,
    }
    return subprocess.run(
        [sys.executable, str(ADAPTER), *args], env=environment, capture_output=True, text=True
    )


def _median(stdout: str) -> float:
    return float(re.search(r"^median_ms: (\S+)$", stdout, re.MULTILINE).group(1))


def _records(workspace: Path) -> list[dict]:
    path = workspace / "forge_experiments" / "kernelforge" / "bench.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_correctness_is_the_drivers_own_verdict(workspace: Path):
    ran = _adapter(workspace, "--shape", "", "--mode", "smoke")
    assert ran.returncode == 0 and "allclose: True" in ran.stdout
    (workspace / "kernel.py").write_text('TIMES = {"m=8": 1.0, "m=16": 2.0}\nCORRECT = False\n')
    ran = _adapter(workspace, "--shape", "")
    assert "allclose: False" in ran.stdout and "aklr_findings: m=8 numeric_mismatch" in ran.stdout


def test_the_first_kernel_timed_anchors_the_score(workspace: Path):
    ran = _adapter(workspace, "--shape", "", "--warmup", "1", "--iters", "2", "--bench-mode")
    assert ran.returncode == 0, ran.stderr
    assert "case_ms: m=8 1.000000" in ran.stdout
    assert "mean_case_speedup: 1.000000" in ran.stdout and _median(ran.stdout) == pytest.approx(3.0)
    anchor = json.loads((workspace / "forge_experiments" / "kernelforge" / "anchor.json").read_text())
    assert anchor["case_times"] == {"m=8": 1.0, "m=16": 2.0}


def test_the_score_is_the_mean_of_the_per_workload_speedups(workspace: Path):
    _adapter(workspace, "--bench-mode")
    (workspace / "kernel.py").write_text('TIMES = {"m=8": 0.5, "m=16": 2.0}\nCORRECT = True\n')
    ran = _adapter(workspace, "--bench-mode")
    assert "mean_case_speedup: 1.500000" in ran.stdout
    assert _median(ran.stdout) == pytest.approx(3.0 / 1.5)


def test_a_candidate_is_timed_beside_the_incumbent_and_scaled_to_its_time(workspace: Path, git):
    _adapter(workspace, "--bench-mode")
    incumbent = git(workspace, "rev-parse", "HEAD")
    (workspace / "kernel.py").write_text('TIMES = {"m=8": 0.5, "m=16": 1.0}\nCORRECT = True\n')
    git(workspace, "commit", "-qam", "candidate")
    ran = _adapter(
        workspace,
        "--bench-mode",
        AKLR_FORGE_PAIRS="2",
        AKLR_FORGE_INCUMBENT=incumbent,
        AKLR_FORGE_INCUMBENT_MS="2.5",
    )
    assert ran.returncode == 0, ran.stderr
    assert "paired: 2 pairs beside the kept kernel, mean 2.0000x" in ran.stdout
    assert _median(ran.stdout) == pytest.approx(2.5 / 2.0)
    record = _records(workspace)[-1]
    assert record["incumbent"] == incumbent and record["speedup"] == pytest.approx(2.0)


def test_a_bench_run_that_fails_is_timed_again_in_a_fresh_process(workspace: Path):
    driver = workspace / "driver.py"
    driver.write_text(
        "import sys\nfrom pathlib import Path\n"
        "if '--bench-mode' in sys.argv and not Path(__file__).with_name('.failed_once').exists():\n"
        "    Path(__file__).with_name('.failed_once').touch()\n    sys.exit(1)\n" + driver.read_text()
    )
    ran = _adapter(workspace, "--bench-mode")
    assert ran.returncode == 0 and "run 1 of 3" in ran.stderr
    assert _median(ran.stdout) == pytest.approx(3.0)


def test_the_engines_speed_stage_is_not_timed_twice(workspace: Path):
    ran = _adapter(workspace, "--shape", "", "--bench-mode", "candidate", "--warmup", "10", "--bench-mode")
    assert ran.returncode == 0 and "median_ms" not in ran.stdout
    assert not (workspace / "forge_experiments" / "kernelforge" / "bench.jsonl").exists()


def test_a_profiled_run_runs_the_kernel_untimed(workspace: Path):
    ran = _adapter(workspace, "--shape", "", AKLR_FORGE_PROFILE_RUN="1")
    assert ran.returncode == 0 and ran.stdout == ""


def test_a_timing_failure_keeps_the_drivers_findings(workspace: Path):
    (workspace / "driver.py").write_text(
        "import sys\n"
        'print("aklr_findings: m=8 numeric_mismatch")\n'
        'print("allclose: False")\n'
        'print("warning " * 1000, file=sys.stderr)\n'
        "sys.exit(1 if '--bench-mode' in sys.argv else 0)\n"
    )
    ran = _adapter(workspace, "--bench-mode")
    assert ran.returncode == 1
    record = _records(workspace)[-1]
    assert "aklr_findings: m=8 numeric_mismatch" in record["error"]
