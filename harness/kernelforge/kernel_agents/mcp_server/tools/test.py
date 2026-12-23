# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Test tool — run kernel correctness checks with SNR gating."""

from __future__ import annotations

import asyncio
import os
import re
import sys

from kernel_agents.pipeline.driver_contract import parse_kf_result

# Default correctness-run timeout. Env-overridable (behaviour-preserving default)
# so a slow-to-JIT backend (e.g. a large FlyDSL kernel recompiling after an edit)
# doesn't time out and return empty — which reads to the fellow as "no metric".
_DEFAULT_TEST_TIMEOUT = int(os.environ.get("FORGE_TEST_TIMEOUT_SEC", "120"))


def driver_output_tail(stdout_text: str, stderr_text: str, limit: int = 1500) -> str:
    """The end of a driver run kept for a failure: the stdout tail first, where the driver prints its findings and
    numbers, and a bounded stderr tail after it — a long stream of warnings on stderr cannot push the findings out."""
    stdout = stdout_text.strip()
    stderr = stderr_text.strip()
    if not stderr:
        return stdout[-limit:].strip()
    marker = "\n[stderr]\n"
    reserve = min(len(stderr), max(0, min(limit // 2, max(100, limit // 4))))
    stdout_room = max(0, limit - reserve - len(marker))
    out = stdout[-stdout_room:].strip() if stdout_room else ""
    room = limit - len(out) - len(marker)
    if room > 0:
        tail = stderr[-room:].strip()
        if tail:
            out = f"{out}{marker}{tail}".strip()
    return out


async def test_correctness(
    driver_script: str,
    driver_args: list[str] | None = None,
    snr_threshold: float = 30.0,
    timeout_sec: int = _DEFAULT_TEST_TIMEOUT,
) -> dict:
    """Run a kernel test driver and extract SNR for correctness gating.

    The driver script MUST print at least one of:
      - "SNR: XX.XX dB"  (preferred)
      - "allclose: True/False"
      - "max_diff: X.XXe-XX"

    It MAY also print one ``KF_RESULT {json}`` line with per-check verdicts and
    output digests (see ``kernel_agents.driver_api``). The parsed payload is
    returned as ``kf_result`` (and its digests as ``digests``) for the
    validation pipeline to judge against the task's correctness block.

    Args:
        driver_script: Path to Python test driver.
        driver_args: Additional arguments to pass to the driver.
        snr_threshold: Minimum SNR in dB to pass (default 30.0).
        timeout_sec: Maximum runtime before killing (default 120s).

    Returns:
        Dict with: passed, snr_db, max_diff, allclose, output.
    """
    cmd = [sys.executable, driver_script] + (driver_args or [])

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
    except asyncio.TimeoutError:
        proc.kill()
        return {
            "passed": False,
            "message": f"TIMEOUT after {timeout_sec}s",
            "output": "",
        }

    stdout_text = stdout.decode(errors="replace")
    stderr_text = stderr.decode(errors="replace")
    full_output = stdout_text + "\n" + stderr_text

    if proc.returncode != 0:
        return {
            "passed": False,
            "message": f"DRIVER CRASHED (exit {proc.returncode})",
            "output": driver_output_tail(stdout_text, stderr_text, 2000),
        }

    # Parse SNR
    snr_match = re.search(r"SNR:\s*([-\d.]+)\s*dB", full_output)
    snr_db = float(snr_match.group(1)) if snr_match else None

    # Parse allclose
    allclose_match = re.search(r"allclose:\s*(True|False)", full_output, re.IGNORECASE)
    allclose = allclose_match.group(1).lower() == "true" if allclose_match else None

    # Parse max_diff
    diff_match = re.search(r"max_diff:\s*([\d.eE+-]+)", full_output)
    max_diff = float(diff_match.group(1)) if diff_match else None

    # Determine pass/fail
    if snr_db is not None:
        passed = snr_db >= snr_threshold
        verdict = f"SNR={snr_db:.2f} dB (threshold={snr_threshold})"
    elif allclose is not None:
        passed = allclose
        verdict = f"allclose={allclose}"
    else:
        passed = False
        verdict = "NO CORRECTNESS METRIC FOUND in output"

    result = {
        "passed": passed,
        "snr_db": snr_db,
        "max_diff": max_diff,
        "allclose": allclose,
        "message": f"{'PASS' if passed else 'FAIL'}: {verdict}",
    }
    kf_result = parse_kf_result(full_output)
    if kf_result is not None:
        result["kf_result"] = kf_result
        digests = kf_result.get("digests")
        if isinstance(digests, dict):
            result["digests"] = {str(k): str(v) for k, v in digests.items()}
    # The contract probe compares correctness lines across shapes/modes.
    result["signal"] = "\n".join(
        line.strip()
        for line in stdout_text.splitlines()
        if line.strip().startswith(("SNR:", "allclose:", "max_diff:"))
    )
    # On PASS, SNR/max_diff/allclose already carry the signal — the raw tail
    # is dead weight against the next turn's input budget. Keep on FAIL so
    # the agent can inspect warnings / numerical context.
    if not passed:
        result["output"] = driver_output_tail(stdout_text, stderr_text)
    return result
