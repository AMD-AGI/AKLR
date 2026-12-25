# SPDX-License-Identifier: MIT
"""A Fully-Async Miles run as the pair verdict reads it: what Miles logged of each step, and the memory its rollout
cards held (runners/mem_monitor.sh).

`rollout_s` is the trainer's exposed wait for its batch, `queue_size` the groups left in the buffer after the step
took its batch. A field the log does not carry is None.
"""

from __future__ import annotations

import ast
import csv
import re
from pathlib import Path

RECORD = re.compile(
    r"(?:rollout_executor\] metrics\.py:\d+ - perf|log_utils\.py:\d+ - (?:step|rollout)|perf\.py:\d+ - perf)"
    r" (\d+): (\{.*\})"
)
# a step's fields: (Miles's key, digits kept; None: a count)
STEP_FIELDS = {
    "step_time_s": ("perf/step_time", 3),
    "rollout_s": ("perf/rollout_time", 3),
    "actor_s": ("perf/actor_train_time", 3),
    "ref_logprob_s": ("perf/ref_log_probs_time", 3),
    "weight_sync_s": ("perf/update_weights_time", 3),
    "abs_diff": ("train/train_rollout_logprob_abs_diff", 6),
    "train_rollout_kl": ("train/train_rollout_kl", 6),
    "kl_loss": ("train/kl_loss", 9),
    "grad_norm": ("train/grad_norm", 5),
    "raw_reward": ("rollout/raw_reward", 5),
    "mean_response_len": ("rollout/response_len/mean", 1),
    "num_training_samples": ("rollout/num_training_samples", None),
    "queue_size": ("rollout/fully_async/queue_size", None),
}
ROLLOUT_CARDS = range(4, 8)


def read_steps(log: str) -> list[dict]:
    """Every step of a run's log, in order."""
    logged: dict[int, dict] = {}
    for line in log.splitlines():
        if match := RECORD.search(line):
            try:
                metrics = ast.literal_eval(match[2])
            except (ValueError, SyntaxError):  # a nan in the record: the verdict fails on the step without it
                continue
            logged.setdefault(int(match[1]), {}).update(metrics)
    steps = []
    for step in sorted(logged):
        row = {"step": step}
        for name, (key, digits) in STEP_FIELDS.items():
            value = logged[step].get(key)
            row[name] = None if value is None else round(float(value), digits)
        steps.append(row)
    return steps


def rollout_memory(samples: Path, start_epoch: int, end_epoch: int) -> float | None:
    """The memory in GiB the fullest rollout card held between two times: the p95 of the samples, since a peak is one
    sample of a transient. None without samples."""
    held = []
    with open(samples) as rows:
        for row in csv.DictReader(rows):
            try:
                epoch, used = int(row["epoch"]), [float(row[f"gpu{card}_vram_gib"]) for card in ROLLOUT_CARDS]
            except (TypeError, ValueError):  # the monitor was still writing its last row
                continue
            if start_epoch <= epoch <= end_epoch:
                held.append(max(used))
    return round(sorted(held)[min(len(held) - 1, int(0.95 * len(held)))], 2) if held else None
