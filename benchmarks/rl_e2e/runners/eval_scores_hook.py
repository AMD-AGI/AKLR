# SPDX-License-Identifier: MIT
"""Per-problem scores of a Miles run's fixed eval, one JSON line a sample, to the file RL_EVAL_SCORES_FILE names.

Miles logs an eval as one mean a dataset; the verdicts compare two runs problem by problem. Miles calls this with the
eval's data (`--custom-eval-rollout-log-function-path eval_scores_hook.log_eval_scores`, this directory on the run's
PYTHONPATH), then logs as it would. A reward that is None (an aborted sample) stays None. Standard library only.
"""

from __future__ import annotations

import json
import os
import time


def rows_of(rollout_id, args, data) -> list[dict]:
    """`data` is Miles's {dataset: {"rewards": [...], "truncated": [...], "samples": [...]}}, sorted by sample index."""
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return [
        {
            "rollout_id": rollout_id,
            "dataset": dataset,
            "index": sample.index,
            "problem": sample.index // args.n_samples_per_eval_prompt,
            "reward": int(reward) if isinstance(reward, bool) else reward,
            "truncated": bool(truncated),
            "response_len": sample.response_length,
            "at": now,
        }
        for dataset, block in data.items()
        for reward, truncated, sample in zip(block["rewards"], block["truncated"], block["samples"])
    ]


def log_eval_scores(rollout_id, args, data, extra_metrics) -> bool:
    """False: Miles goes on to its own logging."""
    try:
        rows = rows_of(rollout_id, args, data)
        with open(os.environ["RL_EVAL_SCORES_FILE"], "a") as out:
            out.writelines(json.dumps(row) + "\n" for row in rows)
        print(f"[eval_scores_hook] rollout {rollout_id}: {len(rows)} sample scores", flush=True)
    except (
        Exception
    ) as error:  # hours of training are not lost to this file: without it the verdict says NOT_RUN
        print(
            f"[eval_scores_hook] rollout {rollout_id}: not written ({type(error).__name__}: {error})",
            flush=True,
        )
    return False
