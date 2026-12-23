#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Parse Miles GRPO training log + mem_monitor CSV into summary JSON and schema-v1.0.0 run JSON.

What a Fully-Async run's log carries per step, and what it does not (Miles 4998bbe87c, sglang 1.0.1.dev99):

  logged      perf/rollout_time (the trainer's exposed wait for its batch), perf/step_time, perf/update_weights_time,
              rollout/fully_async/queue_size (groups left in the buffer after the step took its batch),
              rollout/fully_async/*staleness, rollout/weight_version/*, rollout/response_len/*, the train/* numerics,
              and a timestamp on every record
  not logged  the tokens the rollout engines generated in an interval, the time the producer stood blocked on a
              full buffer, the time generation stood paused in place for a weight update as the engines saw it,
              batches produced (only consumed: one per step); train/tis_clipfrac needs --use-tis, and
              train/entropy_loss is a constant 0.0 unless the loss computes the entropy

So `Rollout Active tok/GPU/s` (rollout_active() below) is NOT_INSTRUMENTED for such a log: it is computed only
from the generation-side fields GEN_FIELDS, which no Miles release logs yet.
"""

import argparse
import ast
import csv
import datetime as dt
import json
import math
import re
import statistics
from pathlib import Path

# The generation-side record `Rollout Active tok/GPU/s` is computed from: per step, over the interval since the
# rollout executor's previous perf record. A log without them is NOT_INSTRUMENTED; none is guessed from the trainer.
GEN_OUTPUT_TOKENS = (
    "rollout/gen/output_tokens"  # tokens the rollout engines finished generating (no prompt tokens)
)
GEN_PAUSED_S = "rollout/gen/paused_weight_sync_s"  # generation paused in place for a weight update
GEN_QUEUE_FULL_IDLE_S = (
    "rollout/gen/queue_full_idle_s"  # the producer blocked on a full buffer (back-pressure)
)
GEN_WALL_S = (
    "rollout/gen/wall_s"  # the interval's wall time as the rollout side saw it; perf/step_time without it
)
GEN_FIELDS = (GEN_OUTPUT_TOKENS, GEN_PAUSED_S, GEN_QUEUE_FULL_IDLE_S)
NOT_INSTRUMENTED, NOT_LOGGED, MEASURED = "NOT_INSTRUMENTED", "NOT_LOGGED", "MEASURED"

RECORD_TIME = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(?:\.\d+)?)")
ENGINES_LAUNCHED = re.compile(r"backend\.py:\d+ - Launch router with args")
ENGINE_READY = re.compile(r"Uvicorn running on \S+")
FREEZE_GC_FAILED = "post-warmup freeze_gc failed"


def _log_time(line: str) -> float | None:
    """The first timestamp of a log line as seconds; the log's own clock, read as UTC (only differences are used)."""
    m = RECORD_TIME.search(line)
    if not m:
        return None
    text = m.group(1)
    fmt = "%Y-%m-%d %H:%M:%S.%f" if "." in text else "%Y-%m-%d %H:%M:%S"
    return dt.datetime.strptime(text, fmt).replace(tzinfo=dt.timezone.utc).timestamp()


def engine_health(log_path: Path) -> dict:
    """How long the rollout engines took to come up, and how many of them could not freeze their GC.

    engine_startup_s runs from Miles launching the engines ("Launch router with args", logged as the engine
    processes are exec'ed) to the last engine's "Uvicorn running on". A log without those lines (a single server
    started by a gate, not by Miles) has no startup time: None, not a guess.
    """
    launched, ready, freeze_gc_failed = None, [], 0
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if FREEZE_GC_FAILED in line:
                freeze_gc_failed += 1
            elif launched is None and ENGINES_LAUNCHED.search(line):
                launched = _log_time(line)
            elif ENGINE_READY.search(line):
                t = _log_time(line)
                if t is not None:
                    ready.append(t)
    startup = round(max(ready) - launched, 1) if launched is not None and ready else None
    return {
        "engine_startup_s": startup,
        "engine_startup_status": MEASURED if startup is not None else NOT_LOGGED,
        "engines_ready": len(ready),
        "freeze_gc_failed_count": freeze_gc_failed,
    }


def rollout_active(per_step: list[dict], steps, n_rollout_gpus: int = 4) -> dict:
    """`Rollout Active tok/GPU/s` over the steps given (the steady window):

        sum(output_tokens) / (n_rollout_gpus * T_active_gen)
        T_active_gen = window wall - in_place weight-sync pause - queue-full back-pressure idle

    from the generation-side fields of each step (run-JSON per_step keys gen_output_tokens, gen_paused_weight_sync_s,
    gen_queue_full_idle_s, and gen_wall_s or else step_time_s). When a step of the window lacks one of them the
    result is NOT_INSTRUMENTED with the fields missing, and its value is None.
    """
    wanted = {
        "gen_output_tokens": GEN_OUTPUT_TOKENS,
        "gen_paused_weight_sync_s": GEN_PAUSED_S,
        "gen_queue_full_idle_s": GEN_QUEUE_FULL_IDLE_S,
    }
    rows = [r for r in per_step if r.get("step") in set(steps)]
    base = {"steps": sorted(r["step"] for r in rows), "n_rollout_gpus": n_rollout_gpus, "value": None}
    if not rows:
        return {**base, "status": "NO_STEADY_STEPS", "missing_fields": []}
    missing = sorted(log_key for key, log_key in wanted.items() if any(r.get(key) is None for r in rows))
    if missing:
        return {**base, "status": NOT_INSTRUMENTED, "missing_fields": missing}
    walls = [r.get("gen_wall_s") if r.get("gen_wall_s") is not None else r.get("step_time_s") for r in rows]
    if any(w is None for w in walls):
        return {**base, "status": NOT_INSTRUMENTED, "missing_fields": [GEN_WALL_S]}
    tokens = sum(r["gen_output_tokens"] for r in rows)
    wall = sum(walls)
    paused = sum(r["gen_paused_weight_sync_s"] for r in rows)
    idle = sum(r["gen_queue_full_idle_s"] for r in rows)
    active = wall - paused - idle
    detail = {
        "output_tokens": tokens,
        "window_wall_s": round(wall, 3),
        "paused_weight_sync_s": round(paused, 3),
        "queue_full_idle_s": round(idle, 3),
        "active_gen_s": round(active, 3),
    }
    parts = [tokens, wall, paused, idle, *(r["gen_output_tokens"] for r in rows)]
    if not all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in parts):
        return {
            **base,
            **detail,
            "status": "INVALID",
            "missing_fields": [],
            "error": "a generation-side count or time is negative or not a number",
        }
    if not (active > 0 and math.isfinite(active)):
        return {
            **base,
            **detail,
            "status": "INVALID",
            "missing_fields": [],
            "error": "the pause and idle time logged are not less than the window",
        }
    return {
        **base,
        **detail,
        "status": MEASURED,
        "missing_fields": [],
        "value": round(tokens / (n_rollout_gpus * active), 1),
    }


def parse_miles_log(log_path: Path) -> list[dict]:
    steps = {}
    re_rollout_perf = re.compile(r"rollout_executor\] metrics\.py:\d+ - perf (\d+): (\{.*\})")
    re_train_step = re.compile(r"log_utils\.py:\d+ - step (\d+): (\{.*\})")
    re_train_perf = re.compile(r"perf\.py:\d+ - perf (\d+): (\{.*\})")
    re_rollout_log = re.compile(r"log_utils\.py:\d+ - rollout (\d+): (\{.*\})")

    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            for pat in (re_rollout_perf, re_train_step, re_train_perf, re_rollout_log):
                m = pat.search(line)
                if m:
                    sid = int(m.group(1))
                    try:
                        d = ast.literal_eval(m.group(2))
                    except Exception:
                        continue
                    steps.setdefault(sid, {"step": sid}).update(d)
                    # when the trainer had its batch (the rollout executor's record) and when the step ended
                    stamp = _log_time(line)
                    if stamp is not None and pat is re_rollout_perf:
                        steps[sid]["_t/rollout_ready"] = stamp
                    elif stamp is not None and pat is re_train_perf:
                        steps[sid]["_t/step_end"] = stamp
                    break

    return [steps[k] for k in sorted(steps.keys())]


def summarize_steps(rows: list[dict], skip_first: int = 1) -> dict:
    steady = [r for r in rows if r["step"] >= skip_first and "perf/step_time" in r]
    keys = [
        "perf/step_time",
        "perf/rollout_time",
        "perf/actor_train_time",
        "perf/ref_log_probs_time",
        "perf/update_weights_time",
        "perf/update_weights_implementation_time",
        "perf/finalize_and_resume_engines_time",
        "perf/train_wait_time",
        "perf/train_time",
        "perf/data_preprocess_time",
        "perf/replay_fill_time",
        "perf/tokens_per_gpu_per_sec",
        "perf/longest_sample_tokens_per_sec",
        "perf/actor_train_tok_per_s",
        "perf/actor_train_tflops",
        "perf/ref_log_probs_tflops",
        "rollout/response_len/mean",
        "rollout/response_len/median",
        "rollout/truncated_ratio",
        "rollout/raw_reward",
        "train/train_rollout_logprob_abs_diff",
        "train/train_rollout_kl",
        "train/kl_loss",
        "train/grad_norm",
    ]
    out = {
        "num_total_steps": len(rows),
        "num_steady_steps": len(steady),
        "steady_step_start": steady[0]["step"] if steady else skip_first,
        "steady_step_end": steady[-1]["step"] if steady else skip_first,
        "metrics": {},
    }
    for k in keys:
        vals = [float(r[k]) for r in steady if k in r and r[k] is not None]
        if vals:
            out["metrics"][k] = {
                "median": round(statistics.median(vals), 6),
                "mean": round(statistics.mean(vals), 6),
                "min": round(min(vals), 6),
                "max": round(max(vals), 6),
            }
    bubbles = []
    for r in steady:
        st = float(r.get("perf/step_time", 0))
        ro = float(r.get("perf/rollout_time", 0))
        at = float(r.get("perf/actor_train_time", 0))
        rl = float(r.get("perf/ref_log_probs_time", 0))
        uw = float(r.get("perf/update_weights_time", 0))
        bubbles.append(max(0.0, st - ro - at - rl - uw))
    if bubbles:
        out["metrics"]["derived/env_reward_sched_bubble_time"] = {
            "median": round(statistics.median(bubbles), 4),
            "mean": round(statistics.mean(bubbles), 4),
            "min": round(min(bubbles), 4),
            "max": round(max(bubbles), 4),
        }
    return out


def parse_mem_csv(csv_path: Path, start_epoch: int | None = None, end_epoch: int | None = None) -> dict:
    host_used, train_vram, rollout_vram, train_busy, rollout_busy, all_busy, epochs = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                ep = int(float(row["epoch"]))
                if start_epoch is not None and ep < start_epoch:
                    continue
                if end_epoch is not None and ep > end_epoch:
                    continue
                host_used.append(float(row["host_used_gib"]))
                epochs.append(ep)
                tv = [float(row[f"gpu{i}_vram_gib"]) for i in range(4)]
                rv = [float(row[f"gpu{i}_vram_gib"]) for i in range(4, 8)]
                tb = [float(row[f"gpu{i}_busy_pct"]) for i in range(4)]
                rb = [float(row[f"gpu{i}_busy_pct"]) for i in range(4, 8)]
                train_vram.append(max(tv))
                rollout_vram.append(max(rv))
                train_busy.append(sum(tb) / 4.0)
                rollout_busy.append(sum(rb) / 4.0)
                all_busy.append((sum(tb) + sum(rb)) / 8.0)
            except Exception:
                continue
    ordered = sorted(rollout_vram)
    return {
        "samples": len(host_used),
        "sample_period_s": round(statistics.median(b - a for a, b in zip(epochs, epochs[1:])), 1)
        if len(epochs) > 1
        else None,
        "host_ram_peak_gib": round(max(host_used), 2) if host_used else None,
        "train_gpu_vram_peak_gib": round(max(train_vram), 2) if train_vram else None,
        "rollout_gpu_vram_peak_gib": round(max(rollout_vram), 2) if rollout_vram else None,
        # the level held, apart from transients a sampler of this period catches once or not at all
        "rollout_gpu_vram_p95_gib": round(ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))], 2)
        if ordered
        else None,
        "train_gpu_busy_mean_pct": round(statistics.mean(train_busy), 2) if train_busy else None,
        "rollout_gpu_busy_mean_pct": round(statistics.mean(rollout_busy), 2) if rollout_busy else None,
        "all_gpu_busy_mean_pct": round(statistics.mean(all_busy), 2) if all_busy else None,
    }


def _m(metrics: dict, key: str, field: str = "mean", digits: int | None = None):
    if key not in metrics:
        return None
    v = metrics[key][field]
    return round(v, digits) if digits is not None else v


def _num(row: dict, key: str, digits: int):
    return round(float(row[key]), digits) if row.get(key) is not None else None


def _entropy(row: dict):
    """The policy entropy a step logged: rollout/entropy, or train/entropy_loss when the loss computed it."""
    for key in ("rollout/entropy", "train/entropy_loss"):
        if row.get(key) is not None:
            return round(float(row[key]), 6)
    return None


def build_schema_run_json(
    summary: dict, rows: list[dict], mem: dict | None, args, engines: dict | None = None
) -> dict:
    m = summary["metrics"]
    step_mean = _m(m, "perf/step_time", "mean", 2)
    ro_s = _m(m, "perf/rollout_time", "mean", 2)
    ac_s = _m(m, "perf/actor_train_time", "mean", 2)
    rl_s = _m(m, "perf/ref_log_probs_time", "mean", 2)
    ws_s = _m(m, "perf/update_weights_time", "mean", 2)
    bu_s = _m(m, "derived/env_reward_sched_bubble_time", "mean", 2)
    resp_len = _m(m, "rollout/response_len/mean", "mean", 1)

    e2e_tok = None
    if step_mean and resp_len:
        e2e_tok = round((args.global_batch_size * resp_len) / (step_mean * 8.0), 1)

    train_tot = (ac_s or 0.0) + (rl_s or 0.0)
    bottleneck = "rollout" if (args.mode == "async" or (ro_s or 0.0) >= train_tot) else "train"

    abs_diff = _m(m, "train/train_rollout_logprob_abs_diff", "mean", 6)
    kl = _m(m, "train/train_rollout_kl", "mean", 6)
    gate_pass = args.status != "fail"
    if abs_diff is not None and abs_diff > 0.010:
        gate_pass = False
    if kl is not None and kl > 0.0005:
        gate_pass = False

    per_step = []
    for r in rows:
        per_step.append(
            {
                "step": int(r["step"]),
                "step_time_s": round(float(r["perf/step_time"]), 3) if "perf/step_time" in r else None,
                "rollout_s": round(float(r["perf/rollout_time"]), 3) if "perf/rollout_time" in r else None,
                "actor_s": round(float(r["perf/actor_train_time"]), 3)
                if "perf/actor_train_time" in r
                else None,
                "ref_logprob_s": round(float(r["perf/ref_log_probs_time"]), 3)
                if "perf/ref_log_probs_time" in r
                else None,
                "weight_sync_s": round(float(r["perf/update_weights_time"]), 3)
                if "perf/update_weights_time" in r
                else None,
                "abs_diff": round(float(r["train/train_rollout_logprob_abs_diff"]), 6)
                if "train/train_rollout_logprob_abs_diff" in r
                else None,
                "train_rollout_kl": round(float(r["train/train_rollout_kl"]), 6)
                if "train/train_rollout_kl" in r
                else None,
                "grad_norm": round(float(r["train/grad_norm"]), 5) if "train/grad_norm" in r else None,
                "raw_reward": round(float(r["rollout/raw_reward"]), 5) if "rollout/raw_reward" in r else None,
                # the losses as the trainer logged them: the last steps' means are compared between the arms of a pair
                "loss": float(f"{float(r['train/loss']):.6g}") if "train/loss" in r else None,
                "kl_loss": float(f"{float(r['train/kl_loss']):.6g}") if "train/kl_loss" in r else None,
                "mean_response_len": round(float(r["rollout/response_len/mean"]), 1)
                if "rollout/response_len/mean" in r
                else None,
                # what the steady-state regime, the convergence screen and Rollout Active read (None: not logged)
                "num_training_samples": int(r["rollout/num_training_samples"])
                if "rollout/num_training_samples" in r
                else None,
                "truncated_ratio": _num(r, "rollout/truncated_ratio", 5),
                "train_wait_s": _num(r, "perf/train_wait_time", 3),
                "queue_size": int(r["rollout/fully_async/queue_size"])
                if "rollout/fully_async/queue_size" in r
                else None,
                "avg_staleness": _num(r, "rollout/fully_async/avg_staleness", 4),
                "weight_version_mean": _num(r, "rollout/weight_version/mean", 4),
                "tis_clip_ratio": _num(r, "train/tis_clipfrac", 6)
                if "train/tis_clipfrac" in r
                else _num(r, "train/tis_clip_ratio", 6),
                "pg_clipfrac": _num(r, "train/pg_clipfrac", 6),
                "ess_ratio": _num(r, "train/ess_ratio", 6),
                "policy_entropy": _entropy(r),
                "t_rollout_ready_s": _num(r, "_t/rollout_ready", 3),
                "t_step_end_s": _num(r, "_t/step_end", 3),
                "gen_output_tokens": _num(r, GEN_OUTPUT_TOKENS, 1),
                "gen_paused_weight_sync_s": _num(r, GEN_PAUSED_S, 3),
                "gen_queue_full_idle_s": _num(r, GEN_QUEUE_FULL_IDLE_S, 3),
                "gen_wall_s": _num(r, GEN_WALL_S, 3),
            }
        )
    steady_steps = [
        s["step"] for s in per_step if s["step"] >= args.skip_first and s["step_time_s"] is not None
    ]
    active = rollout_active(per_step, steady_steps, n_rollout_gpus=4)
    is_async = args.mode == "async"

    return {
        "schema_version": "1.0.0",
        "run_id": args.run_id,
        "title": args.title or args.run_id,
        "created_at": args.created_at or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": args.mode,
        "phase": args.phase,
        "status": args.status,
        "same_node_group": args.same_node_group,
        "environment": {
            "cluster_type": "mi355x-8gpu-rocm10",
            "gpu_model": "AMD Instinct MI355X (288 GB HBM3E, gfx950)",
            "num_gpus": 8,
            "node_tag": args.node_tag,
            "whitelist_verified": args.whitelist_verified,
            "driver_version": "6.16.13",
            "rocm_hip_version": "7.15.26333",
            "torch_version": "2.11.0+rocm10.0.0",
        },
        "versions": {
            "image": args.image,
            "miles_commit": args.miles_commit,
            "megatron_commit": args.megatron_commit,
            "sglang_commit": args.sglang_commit,
            "aiter_commit": args.aiter_commit,
            "aklr_enabled": args.aklr_enabled,
            "aklr_commit": args.aklr_commit,
            "aklr_disable": args.aklr_disable,
            "aklr_pr_url": args.aklr_pr_url,
        },
        "config": {
            "model": "Qwen3.5-35B-A3B",
            "dataset": "dapo-math-17k",
            "topology": "4+4 disaggregated (4xTP1 Rollout + Megatron EP4 Train)",
            "train_gpus": 4,
            "rollout_gpus": 4,
            "rollout_batch_size": 16,
            "n_samples_per_prompt": 8,
            "global_batch_size": args.global_batch_size,
            "max_response_len": args.max_response_len,
            "max_tokens_per_gpu": args.max_tokens_per_gpu,
            "r3_enabled": not args.r3_off,
            "recompute": args.recompute,
            "log_probs_backend": args.log_probs_backend,
            "log_probs_chunk_size": args.log_probs_chunk_size,
            "rollout_shuffle": not args.no_shuffle,
            "seed": args.seed,
        },
        "step_time_breakdown": {
            "steady_step_start": summary["steady_step_start"],
            "steady_step_end": summary["steady_step_end"],
            "num_total_steps": summary["num_total_steps"],
            "num_steady_steps": summary["num_steady_steps"],
            "global_step_time_median_s": _m(m, "perf/step_time", "median", 2),
            "global_step_time_mean_s": step_mean,
            "global_step_time_min_s": _m(m, "perf/step_time", "min", 2),
            "global_step_time_max_s": _m(m, "perf/step_time", "max", 2),
            "rollout_s": ro_s,
            "actor_update_s": ac_s,
            "ref_logprob_s": rl_s,
            "weight_sync_s": ws_s,
            "env_reward_bubble_s": bu_s,
            "e2e_effective_tok_per_gpu_s": e2e_tok,
            "bottleneck": bottleneck,
        },
        "rollout_metrics": {
            # Fully-Async: Miles' perf/tokens_per_gpu_per_sec divides a batch by the trainer's wait for it (~0 s on a
            # backlog), so it is no rollout throughput; the generation-side one is rollout_active below
            "online_tok_per_gpu_s": None if is_async else _m(m, "perf/tokens_per_gpu_per_sec", "mean", 1),
            "online_tok_per_gpu_s_status": active["status"] if is_async else MEASURED,
            "longest_sample_tok_per_s": None
            if is_async
            else _m(m, "perf/longest_sample_tokens_per_sec", "mean", 1),
            "rollout_active_tok_per_gpu_s": active["value"],
            "rollout_active": active,
            "mean_response_len": resp_len,
            "truncated_ratio": _m(m, "rollout/truncated_ratio", "mean", 4),
            "decode_sweep": [],
        },
        "train_metrics": {
            "actor_tok_per_s": _m(m, "perf/actor_train_tok_per_s", "mean", 1),
            "actor_tflops_per_gpu": _m(m, "perf/actor_train_tflops", "mean", 2),
            "ref_logprob_tflops_per_gpu": _m(m, "perf/ref_log_probs_tflops", "mean", 2),
            "train_peak_hbm_gib": mem.get("train_gpu_vram_peak_gib") if mem else None,
            "rollout_peak_hbm_gib": mem.get("rollout_gpu_vram_peak_gib") if mem else None,
            "rollout_p95_hbm_gib": mem.get("rollout_gpu_vram_p95_gib") if mem else None,
            "hbm_samples": mem.get("samples") if mem else None,
            "hbm_sample_period_s": mem.get("sample_period_s") if mem else None,
            "host_ram_peak_gib": mem.get("host_ram_peak_gib") if mem else None,
            "steady_gpu_util_pct": mem.get("all_gpu_busy_mean_pct") if mem else None,
            "job_mean_gpu_util_pct": None,
        },
        "health_metrics": {
            "abs_diff_mean": abs_diff,
            "train_rollout_kl_mean": kl,
            "kl_loss_mean": _m(m, "train/kl_loss", "mean", 6),
            "grad_norm_mean": _m(m, "train/grad_norm", "mean", 5),
            "raw_reward_mean": _m(m, "rollout/raw_reward", "mean", 5),
            "gate_pass": gate_pass,
            "engine_startup_s": (engines or {}).get("engine_startup_s"),
            "engines_ready": (engines or {}).get("engines_ready"),
            "freeze_gc_failed_count": (engines or {}).get("freeze_gc_failed_count"),
        },
        "per_step": per_step,
        "notes": args.notes or "",
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log", required=True)
    p.add_argument("--mem-csv", default=None)
    p.add_argument("--start-epoch", type=int, default=None)
    p.add_argument("--end-epoch", type=int, default=None)
    p.add_argument("--skip-first", type=int, default=1)
    p.add_argument("--out", default=None, help="Raw summary JSON output path")
    p.add_argument("--export-run-json", default=None, help="Schema v1.0.0 run JSON output path")
    p.add_argument("--run-id", default="unnamed_run")
    p.add_argument("--title", default=None)
    p.add_argument("--created-at", default=None)
    p.add_argument("--mode", default="sync", choices=["sync", "async"])
    p.add_argument("--phase", default="p0_probe")
    p.add_argument("--status", default="pass", choices=["pass", "warn", "fail", "fallback"])
    p.add_argument("--same-node-group", default=None)
    p.add_argument("--node-tag", default="mi355x-node")
    p.add_argument("--whitelist-verified", action="store_true")
    p.add_argument("--image", default="rocm/sgl-dev:miles-rocm10-mi35x-20261214")
    p.add_argument("--miles-commit", default="4998bbe87c")
    p.add_argument("--megatron-commit", default="e82afba6b")
    p.add_argument("--sglang-commit", default="afce681fd5")
    p.add_argument("--aiter-commit", default="581579ab51")
    p.add_argument("--aklr-enabled", action="store_true")
    p.add_argument("--aklr-commit", default=None)
    p.add_argument("--aklr-disable", default=None)
    p.add_argument("--aklr-pr-url", default=None)
    p.add_argument("--recompute", default="full (uniform, 1 layer)")
    p.add_argument("--log-probs-backend", default="torch")
    p.add_argument("--log-probs-chunk-size", type=int, default=4096)
    p.add_argument("--max-response-len", type=int, default=8192)
    p.add_argument("--max-tokens-per-gpu", type=int, default=16384)
    p.add_argument("--global-batch-size", type=int, default=128)
    p.add_argument("--r3-off", action="store_true")
    p.add_argument("--no-shuffle", action="store_true")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--notes", default="")
    args = p.parse_args()

    rows = parse_miles_log(Path(args.log))
    summary = summarize_steps(rows, skip_first=args.skip_first)
    summary["per_step"] = rows
    mem = None
    if args.mem_csv and Path(args.mem_csv).exists():
        mem = parse_mem_csv(Path(args.mem_csv), args.start_epoch, args.end_epoch)
        summary["memory_and_busy"] = mem

    if args.out:
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=2)

    if args.export_run_json:
        run_obj = build_schema_run_json(summary, rows, mem, args, engine_health(Path(args.log)))
        Path(args.export_run_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.export_run_json, "w") as f:
            json.dump(run_obj, f, indent=2)
        print(f"[parse_baseline_logs] Exported schema v1.0.0 run JSON -> {args.export_run_json}")

    print(f"Parsed {summary['num_total_steps']} total steps ({summary['num_steady_steps']} steady-state):")
    for k, v in summary["metrics"].items():
        print(
            f"  {k:45s} median={v['median']:10.4f}  mean={v['mean']:10.4f}  [{v['min']:.4f}, {v['max']:.4f}]"
        )
    if mem:
        print("Memory & Busy:", json.dumps(mem))
    if args.mode == "async":
        missing = [k for k in GEN_FIELDS if not any(k in r for r in rows)]
        print(
            "Rollout Active tok/GPU/s:",
            f"{NOT_INSTRUMENTED} (the log has no {', '.join(missing)})"
            if missing
            else "generation-side fields logged",
        )


if __name__ == "__main__":
    main()
