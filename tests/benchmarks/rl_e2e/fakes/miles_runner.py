# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""runners/run_miles_grpo.sh for the tests: one Miles run's log in Miles's own record formats, its line of
run_windows.jsonl, and its last eval's scores through the real hook.

    FAKE_AKLR_LINES   a file of what the engines of an AKLR-on run log
    FAKE_RIGHT_ON     how many of the eval's 100 problems the AKLR-on run gets right (default 90, as the off run)
"""

import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

env = os.environ
name, out, steps, on = (
    env["RUN_NAME"],
    Path(env["RUN_LOG_DIR"]),
    int(env["NUM_ROLLOUT"]),
    env["AKLR_ENABLE"] == "1",
)
(out / f"env_{name}.json").write_text(json.dumps(dict(env)))
started = int(time.time())

lines = [f"CMD: python3 train_async.py {env['EXTRA_MILES_ARGS']}", "  rollout_seed ......... 42", "  rollout_shuffle ......... True", "  seed ......... 1234",
         "(RayWorkerManager pid=1) [2026-12-16 09:17:04.131 worker_manager] backend.py:108 - Launch router with args: {}"]  # fmt: skip
for engine in range(4):
    lines += [f"(CommandActor pid={engine}) [2026-12-16 09:20:52] INFO:     Uvicorn running on http://10.0.0.1:2000{engine}",
              f"(CommandActor pid={engine}) [2026-12-16 09:21:00 PID{engine}] [WeightChecker] handle action=compare"]  # fmt: skip
if on:
    lines += Path(env["FAKE_AKLR_LINES"]).read_text().splitlines()
trainer = "(MegatronTrainRayActor pid=5) [2026-12-16 09:33:33.504 actor_cell00000_rank00000]"
for step in range(steps):
    rollout = {"rollout/fully_async/queue_size": 0, "rollout/raw_reward": 0.3, "rollout/num_training_samples": 128,
               "rollout/response_len/mean": 8000.0, "rollout/truncated_ratio": 0.9, "perf/rollout_time": 30.0}  # fmt: skip
    trained = {"train/loss": 7e-7, "train/train_rollout_logprob_abs_diff": 0.007, "train/train_rollout_kl": 0.00024,
               "train/kl_loss": 0.0007, "train/grad_norm": 0.08}  # fmt: skip
    timed = {"perf/update_weights_time": 4.0, "perf/ref_log_probs_time": 11.0, "perf/actor_train_time": 45.0,
             "perf/step_time": 100.0}  # fmt: skip
    lines += [f"(RolloutExecutor pid=6) [2026-12-16 09:32:35.566 rollout_executor] metrics.py:99 - perf {step}: {rollout}",
              f"{trainer} log_utils.py:596 - step {step}: {trained}", f"{trainer} perf.py:64 - perf {step}: {timed}"]  # fmt: skip
(out / f"{name}.log").write_text("\n".join(lines) + "\n")

sys.path[:0] = env["EXTRA_PYTHONPATH"].split(os.pathsep)
import eval_scores_hook  # noqa: E402  as Miles finds it

right = int(env.get("FAKE_RIGHT_ON", "90")) if on else 90
scored = {"rewards": [int(i < right) for i in range(100)], "truncated": [False] * 100,
          "samples": [SimpleNamespace(index=i, response_length=100) for i in range(100)]}  # fmt: skip
eval_scores_hook.log_eval_scores(
    steps - 1, SimpleNamespace(n_samples_per_eval_prompt=1), {"math500_100": scored}, {}
)
with open(out / "run_windows.jsonl", "a") as windows:
    windows.write(
        json.dumps({"run_name": name, "start_epoch": started, "end_epoch": started + 1, "rc": 0}) + "\n"
    )
