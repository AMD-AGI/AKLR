# SPDX-License-Identifier: MIT
"""Per-problem scores of a Miles run's fixed eval, one JSON line a sample.

Miles logs an eval as one mean per dataset (`eval/<name>`). The L4 convergence verdict (rl_e2e/convergence_verdict.py)
compares two runs problem by problem, so it needs each problem's 0 / 1. Miles calls a custom function with the eval's
data before its own logging (`--custom-eval-rollout-log-function-path eval_scores_hook.log_eval_scores`, this file's
directory on the run's PYTHONPATH); this one appends to the file named by RL_EVAL_SCORES_FILE and returns False, so
Miles's own logging goes on as it would.

A line: {"rollout_id", "dataset", "index", "problem", "reward", "truncated", "response_len", "at"}. `index` is the
sample's position in the dataset file times the samples per prompt (Miles sorts an eval's samples by it), `problem`
the position of its prompt in the file. A reward that is None (an aborted sample) is written as None: the verdict
counts it as 0 and says how many there were.

Standard library only; it must not raise into the run it reports on.
"""

from __future__ import annotations

import json
import os
import time


def _reward(sample_reward, key):
    if isinstance(sample_reward, dict):
        sample_reward = sample_reward.get(key) if key else None
    if isinstance(sample_reward, bool):
        return int(sample_reward)
    return sample_reward if isinstance(sample_reward, (int, float)) or sample_reward is None else None


def rows_of(rollout_id, args, data) -> list[dict]:
    """The eval's samples as rows. `data` is Miles's {dataset: {"rewards": [...], "truncated": [...], "samples": [...]}}."""
    per_prompt = int(getattr(args, "n_samples_per_eval_prompt", 1) or 1)
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rows = []
    for dataset, block in data.items():
        rewards = list(block.get("rewards") or ())
        truncated = list(block.get("truncated") or ())
        samples = list(block.get("samples") or ())
        for position, reward in enumerate(rewards):
            sample = samples[position] if position < len(samples) else None
            index = getattr(sample, "index", None)
            index = position if index is None else index
            rows.append({
                "rollout_id": rollout_id,
                "dataset": dataset,
                "index": index,
                "problem": index // per_prompt,
                "reward": _reward(reward, None),
                "truncated": bool(truncated[position]) if position < len(truncated) else None,
                "response_len": getattr(sample, "response_length", None),
                "at": now,
            })  # fmt: skip
    return rows


def log_eval_scores(rollout_id, args, data, extra_metrics) -> bool:
    path = os.environ.get("RL_EVAL_SCORES_FILE")
    if not path:
        return False
    try:
        rows = rows_of(rollout_id, args, data)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "a") as out:
            for row in rows:
                out.write(json.dumps(row) + "\n")
        print(f"[eval_scores_hook] rollout {rollout_id}: {len(rows)} sample scores -> {path}", flush=True)
    except Exception as error:  # reported, never raised: the run is worth more than this file
        print(
            f"[eval_scores_hook] rollout {rollout_id}: not written ({type(error).__name__}: {error})",
            flush=True,
        )
    return False
