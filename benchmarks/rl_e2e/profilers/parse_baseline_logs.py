#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""A Fully-Async Miles run as one run JSON: its log's per-step records, their means over the steps from --skip-first
on, and the memory samples of its window (runners/mem_monitor.sh). run_track_b.py calls it once an arm;
gates/g3_verdict.py, convergence_verdict.py and report.py read the file. A field the log does not carry is null.

`rollout_s` is the trainer's exposed wait for its batch and `queue_size` the groups left in the buffer after the step
took its batch. Miles logs neither the tokens the engines generated in a step nor the time the producer stood
blocked, so a run JSON has no throughput of the rollout side alone.
"""

from __future__ import annotations

import argparse
import ast
import csv
import datetime as dt
import re
import statistics
import sys
from pathlib import Path

BENCHMARKS = Path(__file__).resolve().parents[2]
if str(BENCHMARKS) not in sys.path:  # started by its path, as in a pod: benchmarks/ holds the packages
    sys.path.insert(0, str(BENCHMARKS))
from utils.files import utc_now, write_json

RECORD = re.compile(
    r"(?:rollout_executor\] metrics\.py:\d+ - perf|log_utils\.py:\d+ - (?:step|rollout)|perf\.py:\d+ - perf)"
    r" (\d+): (\{.*\})"
)
RECORD_TIME = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(?:\.\d+)?)")
ENGINES_LAUNCHED = re.compile(r"backend\.py:\d+ - Launch router with args")
ENGINE_READY = re.compile(r"Uvicorn running on \S+")
FREEZE_GC_FAILED = "post-warmup freeze_gc failed"

# a step's fields: (Miles's key, digits kept; None: a count)
STEP_FIELDS = {
    "step_time_s": ("perf/step_time", 3),
    "rollout_s": ("perf/rollout_time", 3),
    "actor_s": ("perf/actor_train_time", 3),
    "ref_logprob_s": ("perf/ref_log_probs_time", 3),
    "weight_sync_s": ("perf/update_weights_time", 3),
    "abs_diff": ("train/train_rollout_logprob_abs_diff", 6),
    "train_rollout_kl": ("train/train_rollout_kl", 6),
    "grad_norm": ("train/grad_norm", 5),
    "raw_reward": ("rollout/raw_reward", 5),
    "mean_response_len": ("rollout/response_len/mean", 1),
    "truncated_ratio": ("rollout/truncated_ratio", 5),
    "num_training_samples": ("rollout/num_training_samples", None),
    "queue_size": ("rollout/fully_async/queue_size", None),
}
LOSSES = {"loss": "train/loss", "kl_loss": "train/kl_loss"}  # around 1e-7: six significant digits are kept
TRAIN_GPUS, ROLLOUT_GPUS = range(4), range(4, 8)
GLOBAL_BATCH_SIZE = 128
MAX_ABS_DIFF, MAX_KL = 0.010, 0.0005  # the red lines of `gate_pass`


def _log_time(line: str) -> dt.datetime | None:
    match = RECORD_TIME.search(line)
    return dt.datetime.fromisoformat(match.group(1)) if match else None


def engine_health(log_text: str) -> dict:
    """How long the rollout engines took to come up, from Miles launching them to the last one listening, how many
    did, and how many could not freeze their GC. No startup time (None) where the log lacks those lines."""
    launched, ready, freeze_gc_failed = None, [], 0
    for line in log_text.splitlines():
        if FREEZE_GC_FAILED in line:
            freeze_gc_failed += 1
        elif launched is None and ENGINES_LAUNCHED.search(line):
            launched = _log_time(line)
        elif ENGINE_READY.search(line):
            ready.append(_log_time(line))
    ready = [t for t in ready if t is not None]
    return {
        "engine_startup_s": round((max(ready) - launched).total_seconds(), 1) if launched and ready else None,
        "engines_ready": len(ready),
        "freeze_gc_failed_count": freeze_gc_failed,
    }


def parse_miles_log(log_path: Path) -> list[dict]:
    """Every step's metrics by Miles's own keys, in order."""
    steps: dict[int, dict] = {}
    with open(log_path, encoding="utf-8", errors="replace") as log:
        for line in log:
            if match := RECORD.search(line):
                step = int(match.group(1))
                try:
                    metrics = ast.literal_eval(match.group(2))
                except (
                    ValueError,
                    SyntaxError,
                ):  # a nan in the record: the verdicts fail on the step without it
                    continue
                steps.setdefault(step, {"step": step}).update(metrics)
    return [steps[step] for step in sorted(steps)]


def step_row(record: dict) -> dict:
    row = {"step": record["step"]}
    for name, (key, digits) in STEP_FIELDS.items():
        value = record.get(key)
        row[name] = None if value is None else round(float(value), digits)
    for name, key in LOSSES.items():
        value = record.get(key)
        row[name] = None if value is None else float(f"{float(value):.6g}")
    return row


def read_memory(csv_path: Path, start_epoch: int, end_epoch: int) -> dict:
    """The highest card of each group, over the samples of the window. p95 is the level held: a peak is one sample
    of a transient."""
    train, rollout = [], []
    with open(csv_path) as samples:
        for row in csv.DictReader(samples):
            try:
                epoch = int(float(row["epoch"]))
                used = [float(row[f"gpu{i}_vram_gib"]) for i in range(8)]
            except (TypeError, ValueError):  # the monitor was still writing its last row
                continue
            if start_epoch <= epoch <= end_epoch:
                train.append(max(used[i] for i in TRAIN_GPUS))
                rollout.append(max(used[i] for i in ROLLOUT_GPUS))
    if not rollout:
        return {}
    return {
        "train_peak_hbm_gib": round(max(train), 2),
        "rollout_peak_hbm_gib": round(max(rollout), 2),
        "rollout_p95_hbm_gib": round(sorted(rollout)[min(len(rollout) - 1, int(0.95 * len(rollout)))], 2),
    }


def build_run_json(records: list[dict], args: argparse.Namespace) -> dict:
    steady = [r for r in records if r["step"] >= args.skip_first and "perf/step_time" in r]

    def mean(key: str, digits: int) -> float | None:
        values = [float(r[key]) for r in steady if r.get(key) is not None]
        # by way of six digits, as the run JSONs on record: once would move a last digit now and then
        return round(round(statistics.mean(values), 6), digits) if values else None

    step_time, response_len = mean("perf/step_time", 2), mean("rollout/response_len/mean", 1)
    abs_diff, kl = mean("train/train_rollout_logprob_abs_diff", 6), mean("train/train_rollout_kl", 6)
    memory = read_memory(args.mem_csv, args.start_epoch, args.end_epoch) if args.mem_csv else {}
    return {
        "schema_version": "1.0.0",
        "run_id": args.run_id,
        "title": args.title,
        "created_at": utc_now(),
        "mode": args.mode,
        "phase": args.phase,
        "status": args.status,
        "same_node_group": args.same_node_group,
        "environment": {"node_tag": args.node_tag, "whitelist_verified": args.whitelist_verified},
        "versions": {
            "image": args.image,
            "aiter_commit": args.aiter_commit,
            "aklr_enabled": args.aklr_enabled,
            "aklr_commit": args.aklr_commit,
        },
        "config": {"max_response_len": args.max_response_len, "seed": args.seed},
        "step_time_breakdown": {
            "num_total_steps": len(records),
            "num_steady_steps": len(steady),
            "global_step_time_mean_s": step_time,
            "global_step_time_median_s": round(
                statistics.median(float(r["perf/step_time"]) for r in steady), 2
            )
            if steady
            else None,
            "rollout_s": mean("perf/rollout_time", 2),
            "actor_update_s": mean("perf/actor_train_time", 2),
            "ref_logprob_s": mean("perf/ref_log_probs_time", 2),
            "weight_sync_s": mean("perf/update_weights_time", 2),
            "e2e_effective_tok_per_gpu_s": round(GLOBAL_BATCH_SIZE * response_len / (step_time * 8), 1)
            if step_time and response_len
            else None,
        },
        "rollout_metrics": {
            "mean_response_len": response_len,
            "truncated_ratio": mean("rollout/truncated_ratio", 4),
        },
        "train_metrics": memory,
        "health_metrics": {
            "abs_diff_mean": abs_diff,
            "train_rollout_kl_mean": kl,
            "raw_reward_mean": mean("rollout/raw_reward", 5),
            "gate_pass": args.status == "pass" and (abs_diff or 0) <= MAX_ABS_DIFF and (kl or 0) <= MAX_KL,
        },
        "per_step": [step_row(r) for r in records],
        "notes": args.notes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--export-run-json", type=Path, required=True)
    parser.add_argument("--skip-first", type=int, required=True)
    parser.add_argument("--mem-csv", type=Path, default=None, help="the job's memory samples")
    parser.add_argument("--start-epoch", type=int, required=True, help="the arm's window in them")
    parser.add_argument("--end-epoch", type=int, required=True)
    record = parser.add_argument_group("written into the run JSON as given")
    record.add_argument("--run-id", required=True)
    record.add_argument("--title", default="")
    record.add_argument("--mode", default="async")
    record.add_argument("--phase", default="")
    record.add_argument("--status", default="pass", choices=("pass", "fail"))
    record.add_argument("--same-node-group", default=None)
    record.add_argument("--node-tag", default=None)
    record.add_argument("--whitelist-verified", action="store_true")
    record.add_argument("--image", default=None)
    record.add_argument("--aiter-commit", default=None)
    record.add_argument("--aklr-enabled", action="store_true")
    record.add_argument("--aklr-commit", default=None)
    record.add_argument("--max-response-len", type=int, default=None)
    record.add_argument("--seed", type=int, default=None)
    record.add_argument("--notes", default="")
    args = parser.parse_args()

    run = build_run_json(parse_miles_log(args.log), args)
    write_json(args.export_run_json, run)
    print(f"{args.export_run_json}: {run['step_time_breakdown']['num_total_steps']} steps")
    return 0


if __name__ == "__main__":
    sys.exit(main())
