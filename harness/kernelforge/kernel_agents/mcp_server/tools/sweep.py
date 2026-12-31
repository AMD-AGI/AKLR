# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Parallel config-sweep executor — fan a batch of candidates out across the idle GPUs.

The loop benches one candidate at a time on one GPU while the other 7 sit at 0%. A config
sweep is embarrassingly parallel: this runs each candidate's bench on its assigned GPU
(``HIP_VISIBLE_DEVICES`` pinned, config passed through the driver's config-override env var),
one bench per GPU at a time, all GPUs at once. Planning (which candidates, which GPU) is the
pure ``pipeline.sweep`` layer; this is the GPU seam.

The output parser is pure (unit-tested); the per-candidate subprocess is injectable so the
orchestration is testable without a GPU.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import signal

from kernel_agents.pipeline.hardware import DEFAULT_CU_COUNT

_MS_RE = re.compile(r"(?:median_ms|median)\s*[:=]\s*([0-9]*\.?[0-9]+)")
_SNR_RE = re.compile(r"SNR\s*[:=]\s*(-?[0-9]*\.?[0-9]+)")
_ALLCLOSE_RE = re.compile(r"allclose\s*[:=]\s*(True|False)", re.IGNORECASE)


def parse_bench_output(text: str, *, snr_threshold: float = 20.0) -> tuple[float | None, bool]:
    """Parse a driver's stdout into (wall_ms, correct). Correct iff allclose is True or SNR
    clears ``snr_threshold``; when neither correctness signal is present, correctness is
    assumed True (the driver would have failed loudly otherwise). Returns (None, False) when
    no timing is found (a build/run failure)."""
    text = text or ""
    m = _MS_RE.search(text)
    wall_ms = float(m.group(1)) if m else None
    correct = True
    ac = _ALLCLOSE_RE.search(text)
    snr = _SNR_RE.search(text)
    if ac is not None:
        correct = ac.group(1).lower() == "true"
    elif snr is not None:
        correct = float(snr.group(1)) >= snr_threshold
    if wall_ms is None:
        return None, False
    return wall_ms, correct


async def _default_bench_one(gpu: int, cfg: dict, driver_script: str,
                             config_env_var: str, driver_args: list[str] | None,
                             timeout_sec: int) -> dict:
    """Run one candidate's bench as a subprocess pinned to ``gpu`` with ``cfg`` in the driver's
    config-override env var. Best-effort: any failure — a nonzero exit included — yields an
    unbenchable result. A bench past ``timeout_sec`` is killed with everything it started and
    reaped before the worker moves on, so it cannot overlap the GPU's next candidate."""
    env = dict(os.environ)
    env["HIP_VISIBLE_DEVICES"] = str(gpu)
    env[config_env_var] = json.dumps(cfg)
    cmd = ["python3", driver_script, "bench", *(driver_args or [])]
    wall_ms, correct = None, False
    proc = None
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd, env=env, start_new_session=True,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
        if proc.returncode == 0:
            wall_ms, correct = parse_bench_output(out.decode(errors="replace"))
    except (OSError, asyncio.TimeoutError, ValueError):
        pass
    finally:
        if proc is not None and proc.returncode is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await asyncio.shield(proc.wait())
    return {"gpu": gpu, "config": cfg, "wall_ms": wall_ms, "correct": correct}


async def run_parallel_sweep(driver_script: str, candidates: list[dict], gpus: list[int],
                             config_env_var: str, *, driver_args: list[str] | None = None,
                             timeout_sec: int = 300, _bench_one=None) -> list[dict]:
    """Bench ``candidates`` across ``gpus``, dynamically load-balanced: one worker per GPU pulls
    the next candidate as it frees up, so a slow (or timed-out) config can't idle the rest of
    the pool the way static round-robin assignment would. One bench per GPU at a time (a worker
    is inherently serial on its GPU — no lock needed). Returns a result dict per candidate
    (gpu / config / wall_ms / correct) in COMPLETION order; callers rank by wall_ms.
    ``_bench_one`` is injectable for tests."""
    if not candidates or not gpus:
        return []
    bench_one = _bench_one or _default_bench_one
    queue: asyncio.Queue = asyncio.Queue()
    for c in candidates:
        queue.put_nowait(c)
    results: list[dict] = []

    async def worker(gpu: int) -> None:
        while True:
            try:
                cfg = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            results.append(await bench_one(gpu, cfg, driver_script, config_env_var,
                                           driver_args, timeout_sec))

    await asyncio.gather(*(worker(g) for g in gpus))
    return results


async def plan_and_run_sweep(driver_script: str, spec, *, M=None, N=None,
                             cu_count: int = DEFAULT_CU_COUNT, gpus: list[int],
                             config_env_var: str = "KF_CONFIG",
                             driver_args: list[str] | None = None, min_occ: float = 0.5,
                             timeout_sec: int = 300, _bench_one=None) -> dict:
    """Full joint sweep, shared by the CLI and the MCP tool: generate the coupled candidate
    grid, prune launch-starved configs by occupancy (when M/N given), bench the rest across
    ``gpus``, and pick the winner. Returns {candidates, pruned, kept, results, best}."""
    from kernel_agents.pipeline.sweep import best_result, prune_by_occupancy
    candidates = spec.generate()
    if isinstance(M, int) and isinstance(N, int):
        kept, pruned = prune_by_occupancy(candidates, M, N, cu_count, min_occ=min_occ)
    else:
        kept, pruned = candidates, []
    results = await run_parallel_sweep(
        driver_script, kept, gpus, config_env_var, driver_args=driver_args,
        timeout_sec=timeout_sec, _bench_one=_bench_one) if kept else []
    return {"candidates": candidates, "pruned": pruned, "kept": kept,
            "results": results, "best": best_result(results)}
