# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Made-up Fully-Async runs for the tests of the G3 verdict: an arm's run JSON and the lines of its log."""

from __future__ import annotations

import json
from pathlib import Path

from rl_e2e.gates import g3_verdict


def step(n: int, **over) -> dict:
    """One step as the run JSON carries it: a rollout_bound steady step unless told otherwise."""
    row = {
        "step": n,
        "step_time_s": 95.0,
        "rollout_s": 30.0,
        "actor_s": 47.0,
        "ref_logprob_s": 11.0,
        "weight_sync_s": 3.8,
        "abs_diff": 0.0068,
        "train_rollout_kl": 0.00024,
        "grad_norm": 0.07,
        "raw_reward": 0.06,
        "mean_response_len": 8000.0,
        "num_training_samples": 128,
        "truncated_ratio": 0.93,
        "queue_size": 0,
    }
    if n == 0:
        row |= {"step_time_s": 300.0, "rollout_s": 120.0}
    return row | over


def arm(steps: int = 12, each=None, **every) -> list[dict]:
    """`steps` steps; `every` overrides a field on all of them, `each(n)` returns the overrides of step n."""
    return [step(n, **every, **((each(n) if each else None) or {})) for n in range(steps)]


def backlog_until(last: int, steps: int) -> list[dict]:
    """An arm whose backlog lasts through step `last`: no wait, the buffer draining and never full again."""
    return arm(
        steps,
        each=lambda n: {"rollout_s": 0.002, "queue_size": min(last - n, 15)} if 1 <= n <= last else None,
    )


def run_json(rows: list[dict], **train_metrics) -> dict:
    return {"config": {}, "train_metrics": train_metrics, "health_metrics": {}, "per_step": rows}


def engine_lines() -> list[str]:
    return [
        "(RayWorkerManager pid=1) [2026-01-01 00:00:00.000 worker_manager] backend.py:108 - Launch router with args: {}",
        *(
            f"(CommandActor pid={10 + e}) [2026-01-01 00:02:00] INFO:     Uvicorn running on http://10.0.0.1:2000{e}"
            for e in range(4)
        ),
    ]


def aklr_on_lines(epochs: int) -> list[str]:
    """Four engines that hooked, traced a route and counted the weight epochs 1..`epochs`."""
    return [
        *(
            f"(CommandActor pid={10 + e}) [2026-01-01 00:00:20] aklr hooks 8 sglang functions on sglang 1.0.1.dev99"
            for e in range(4)
        ),
        "[aklr plugin] pid=20 framework=sglang target=sglang.srt.models.qwen3_5.Block.forward route=gdn "
        "result=fallback reason=out_of_contract",
        *(
            f"(CommandActor pid={10 + e}) aklr weight epoch {epoch} (end_weight_update): 0 callbacks, "
            "weight_loader on 784 of 966 parameters"
            for epoch in range(1, epochs + 1)
            for e in range(4)
        ),
    ]


def write_pair(
    tmp_path: Path,
    off: list[dict],
    on: list[dict],
    *,
    off_metrics: dict | None = None,
    on_metrics: dict | None = None,
    off_log: list[str] | None = None,
    on_log: list[str] | None = None,
) -> None:
    """The files a pair leaves: its run JSONs under g3/ and the arms' logs."""
    out = tmp_path / "g3"
    out.mkdir(exist_ok=True)
    (out / "off.json").write_text(json.dumps(run_json(off, **(off_metrics or {}))))
    (out / "on.json").write_text(json.dumps(run_json(on, **(on_metrics or {}))))
    on_log = aklr_on_lines(len(on) + 1) if on_log is None else on_log
    (tmp_path / "g3_aklr_off.log").write_text("\n".join(engine_lines() + (off_log or [])) + "\n")
    (tmp_path / "g3_aklr_on.log").write_text("\n".join(engine_lines() + on_log) + "\n")


def arguments(tmp_path: Path, *flags: str, steps: int) -> list[str]:
    return ["--logs", str(tmp_path), "--out", str(tmp_path / "g3"), "--off-id", "off", "--on-id", "on",
            "--steps", str(steps), *flags]  # fmt: skip


def judge(tmp_path: Path, off: list[dict], on: list[dict], *flags: str, steps: int = 12, **files) -> dict:
    write_pair(tmp_path, off, on, **files)
    return g3_verdict.verdict(g3_verdict.build_parser().parse_args(arguments(tmp_path, *flags, steps=steps)))
