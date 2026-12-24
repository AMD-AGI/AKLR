# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for the `sweep` MCP tool handler (loop integration), GPU seam mocked."""

from __future__ import annotations

import asyncio
import json

from kernel_agents.mcp_server import server


def _run(coro):
    return asyncio.run(coro)


def _fake_bench(best_split=5):
    async def bench(gpu, cfg, driver, env_var, args, timeout):
        # synthetic: closest SPLIT_K to `best_split` is fastest
        return {"gpu": gpu, "config": cfg, "correct": True,
                "wall_ms": abs(cfg["SPLIT_K"] - best_split) * 1e-3 + 1e-3}
    return bench


def test_sweep_tool_returns_joint_optimum(monkeypatch):
    monkeypatch.setenv("KF_SWEEP_GPUS", "0,1,2,3")
    server.set_sweep_bench_one(_fake_bench(best_split=5))
    try:
        res = _run(server.handle_tool_call("sweep", {
            "axes": {"SPLIT_K": [1, 3, 5, 8], "BLOCK_N": [16]},
            "driver_script": "driver.py", "M": 32, "N": 2112,
        }))
    finally:
        server.set_sweep_bench_one(None)
    payload = json.loads(res["content"][0]["text"])
    assert payload["success"] is True
    assert payload["best_config"]["SPLIT_K"] == 5        # joint optimum picked
    assert payload["gpus"] == [0, 1, 2, 3]
    assert payload["n_benched"] == 4 and payload["n_pruned"] == 0


def test_sweep_tool_prunes_starved_before_benching(monkeypatch):
    monkeypatch.setenv("KF_SWEEP_GPUS", "0,1")
    benched = []

    async def bench(gpu, cfg, driver, env_var, args, timeout):
        benched.append(cfg["BLOCK_N"])
        return {"gpu": gpu, "config": cfg, "correct": True, "wall_ms": 1e-3}

    server.set_sweep_bench_one(bench)
    try:
        res = _run(server.handle_tool_call("sweep", {
            "axes": {"SPLIT_K": [1], "BLOCK_N": [16, 128]},   # 128 -> 17 wg (starved)
            "driver_script": "driver.py", "M": 32, "N": 2112, "min_occ": 0.5,
        }))
    finally:
        server.set_sweep_bench_one(None)
    payload = json.loads(res["content"][0]["text"])
    assert payload["n_pruned"] == 1 and payload["n_benched"] == 1
    assert 128 not in benched and 16 in benched          # starved config never benched


def test_sweep_tool_empty_axes_is_failure():
    res = _run(server.handle_tool_call("sweep", {"axes": {}, "driver_script": "d.py"}))
    payload = json.loads(res["content"][0]["text"])
    assert payload["success"] is False


def test_sweep_tool_is_registered():
    names = {t["name"] for t in server.get_tool_definitions()}
    assert "sweep" in names
