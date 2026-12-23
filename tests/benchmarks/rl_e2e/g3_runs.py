# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Made-up Fully-Async runs for the tests of the G3 verdict: an arm's run JSON and the lines of its log."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "benchmarks" / "rl_e2e"
from rl_e2e.gates import g3_verdict

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "g3_pair_20261216"
OFF_ID, ON_ID = "20261216_g3_async_4p4_aklr_off", "20261216_g3_async_4p4_aklr_on"


# ------------------------------------------------------------------ made-up runs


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
        "tis_clip_ratio": None,
        "policy_entropy": 0.0,  # as Miles writes train/entropy_loss when the loss computes no entropy
        "pg_clipfrac": 0.0,
        "ess_ratio": 1.0,
    }
    if n == 0:
        row |= {"step_time_s": 300.0, "rollout_s": 120.0}
    return row | over


def arm(steps: int = 12, each=None, **every) -> list[dict]:
    """`steps` steps; `every` overrides a field on all of them, `each(n)` returns the overrides of step n."""
    return [step(n, **every, **((each(n) if each else None) or {})) for n in range(steps)]


def run_json(rows: list[dict], **train_metrics) -> dict:
    return {
        "run_id": "made_up",
        "config": {"global_batch_size": 128},
        "step_time_breakdown": {},
        "train_metrics": train_metrics,
        "health_metrics": {},
        "per_step": rows,
    }


def engine_lines(ready_at: str = "00:02:00") -> list[str]:
    return [
        "(RayWorkerManager pid=1) [2026-01-01 00:00:00.000 worker_manager] backend.py:108 - Launch router with args: {}",
        *(
            f"(CommandActor pid={10 + e}) [2026-01-01 {ready_at}] INFO:     Uvicorn running on http://10.0.0.1:2000{e}"
            for e in range(4)
        ),
    ]


def aklr_on_lines(steps: int) -> list[str]:
    lines = [
        f"(CommandActor pid={10 + e}) [2026-01-01 00:00:20] aklr hooks 8 sglang functions on sglang 1.0.1.dev99; "
        "not sgl_kernel.top_k.fast_topk_transform_fused, outside their version policy"
        for e in range(4)
    ]
    lines += [
        "[aklr plugin] pid=20 framework=sglang target=sglang.srt.models.qwen3_5.Block.forward route=gdn "
        "result=fallback reason=out_of_contract"
    ]
    for epoch in range(1, steps + 1):
        lines += [
            f"(CommandActor pid={10 + e}) aklr weight epoch {epoch} (end_weight_update): 0 callbacks, "
            f"weight_loader on 784 of 966 parameters"
            for e in range(4)
        ]
    return lines


def judge(
    tmp_path: Path,
    off: list[dict],
    on: list[dict],
    *flags: str,
    steps: int | None = None,
    off_metrics: dict | None = None,
    on_metrics: dict | None = None,
) -> dict:
    """The verdict on a made-up pair: its run JSONs and two logs an AKLR-on and an AKLR-off run would leave."""
    steps = len(on) if steps is None else steps
    out = tmp_path / "g3"
    out.mkdir(parents=True, exist_ok=True)
    (out / "off.json").write_text(json.dumps(run_json(off, **(off_metrics or {}))))
    (out / "on.json").write_text(json.dumps(run_json(on, **(on_metrics or {}))))
    (tmp_path / "g3_aklr_off.log").write_text("\n".join(engine_lines()) + "\n")
    (tmp_path / "g3_aklr_on.log").write_text("\n".join(engine_lines() + aklr_on_lines(steps)) + "\n")
    args = g3_verdict.build_parser().parse_args(
        [
            "--logs",
            str(tmp_path),
            "--out",
            str(out),
            "--off-id",
            "off",
            "--on-id",
            "on",
            "--steps",
            str(steps),
            *flags,
        ]
    )
    return g3_verdict.verdict(args)


def screen(result: dict, name: str) -> dict:
    return result["checks"]["4_convergence_risk_screen"]["metrics"][name]


SERIES = {
    "GAIN_CONFIRMED": [3.0, 3.2, 2.9, 3.1],
    "INCONCLUSIVE": [0.1, -0.2, 0.15, -0.1],
    "REGRESSION": [-3.0, -3.2, -2.9, -3.1],
}
SWEEP_ARMS = {
    "incremental": ("base_on", "head_on"),
    "ablation": ("base_on", "head_on"),
    "global": ("off", "head_on"),
}


def sweep_raw(by_point: dict[str, dict[str, list[float]]], roles: list[str], *, segments: int = 2) -> dict:
    """A raw file of ruler A: at each point, head-ON over each role's reference by the given percent a round."""
    import math

    rounds = len(next(iter(next(iter(by_point.values())).values())))
    arms = sorted({arm for role in roles for arm in SWEEP_ARMS[role]})
    out = []
    for r in range(rounds):
        values = {arm: {} for arm in arms}
        for point, by_role in by_point.items():
            head = by_role.get("global", by_role[roles[0]])[
                r
            ]  # head-ON over AKLR off, where that is compared
            values["head_on"][point] = 1000.0 * math.exp(head / 100.0)
            for role in roles:
                reference = SWEEP_ARMS[role][0]
                values[reference][point] = 1000.0 * math.exp((head - by_role[role][r]) / 100.0)
        out.append(
            {
                "round": r,
                "order": arms,
                "launches": [
                    {"arm": arm, "position": i, "ok": True, "values_tok_s": values[arm], "invalid_points": {}}
                    for i, arm in enumerate(arms)
                ],
            }
        )
    return {
        "protocol": {"decode_bs": [int(p.removeprefix("decode_bs")) for p in by_point], "prefill": []},
        "protocol_id": "p" * 16,
        "arms": {arm: {"name": arm} for arm in arms},
        "comparisons": [
            {"role": role, "reference": SWEEP_ARMS[role][0], "candidate": SWEEP_ARMS[role][1]}
            for role in roles
        ],
        "rounds": out,
        "segments": [{"first_round": 0, "rounds": rounds}] * segments,
    }


def write_sweep_verdict(tmp_path: Path, raw: dict, name: str = "sweep_verdict.json") -> str:
    from rl_e2e.gates import sweep_verdict as ruler

    calibration = {
        "calibration_version": 1,
        "protocol_id": "p" * 16,
        "floor_pct": 0.5,
        "points": {f"decode_bs{bs}": {"sigma_pair_pct": 0.8} for bs in raw["protocol"]["decode_bs"]},
    }
    path = tmp_path / name
    path.write_text(json.dumps(ruler.judge(raw, calibration)))
    return str(path)


def sweep_verdict(tmp_path: Path, *comparisons: tuple[str, str]) -> str:
    """Ruler A's final verdict (the one re-test done), written by gates/sweep_verdict.py itself: (role, the state
    of its one point) per comparison."""
    roles = [role for role, _ in comparisons]
    raw = sweep_raw({"decode_bs32": {role: SERIES[state] for role, state in comparisons}}, roles)
    return write_sweep_verdict(tmp_path, raw)


def replay_verdict(replay: Path, *flags: str) -> dict:
    args = g3_verdict.build_parser().parse_args(
        ["--logs", str(replay / "logs"), "--out", str(replay), "--off-id", OFF_ID, "--on-id", ON_ID, *flags]
    )
    return g3_verdict.verdict(args)


def backlog_until(last: int, steps: int) -> list[dict]:
    """An arm whose backlog lasts through step `last`: no wait, the buffer draining and never full again."""
    return arm(
        steps,
        each=lambda n: (
            {"rollout_s": 0.002, "step_time_s": 65.0, "queue_size": max(last - n, 0)}
            if 1 <= n <= last
            else None
        ),
    )


def draining(n: int) -> dict | None:
    """A backlog on its way out: no wait, and a buffer that empties step by step and is never full."""
    return {"rollout_s": 0.002, "queue_size": max(14 - n, 1)} if n else None


def instrumented(tokens: float, **over):
    return lambda n: (
        ({"gen_output_tokens": tokens, "gen_paused_weight_sync_s": 4.0, "gen_queue_full_idle_s": 0.0} | over)
        if n
        else None
    )


# ------------------------------------------------------------------ ruler A is its final verdict, or it is nothing


def never_waits_full(n: int) -> dict | None:
    return {"rollout_s": 0.002, "queue_size": 16} if n else None


# ------------------------------------------------------------------ the trend's windows do not move with the run


def kl_bump(n: int) -> dict:
    return {"train_rollout_kl": 0.0002 if 7 <= n <= 11 else 0.0001}


# ------------------------------------------------------------------ a verdict file is of this format, point by point


OLD_VERDICT = (
    Path(__file__).resolve().parent / "fixtures" / "sweep_verdicts" / "20261217_l1b_smoke_as_run_v1.json"
)


# ------------------------------------------------------------------ the KL trend is of steps 3-6 and 7-11, whatever is skipped


def kl_step_up(n: int) -> dict:
    return {"train_rollout_kl": 0.0002 if 3 <= n <= 6 else 0.0003 if 7 <= n <= 11 else 0.00024}
