# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""runners/run_miles_grpo.sh for the tests: one Miles run's log in Miles's own record formats, its line of
run_windows.jsonl, its last eval's scores through the real hook, and beside it the job's memory samples.

    FAKE_ON_LINES   a file of what the engines of an AKLR-on run log
    FAKE_RIGHT_ON   how many of the eval's 100 problems the AKLR-on run gets right (default 90, as the off run)
"""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

env = os.environ
name, out = env["RUN_NAME"], Path(env["RUN_LOG_DIR"])
steps = int(env["MILES_ARGS"].partition("--num-rollout ")[2].split()[0])
is_on = env["AKLR_ENABLE"] == "1"
(out / f"env_{name}.json").write_text(json.dumps(dict(env)))

if is_on:
    lines = Path(env["FAKE_ON_LINES"]).read_text().splitlines()
else:
    compared = "[2026-12-16 09:21:00 PID{}] [WeightChecker] handle action=compare"
    lines = [f"(CommandActor pid=7) \x1b[36m{compared.format(engine)}\x1b[0m" for engine in range(4)]
trainer = "(MegatronTrainRayActor pid=5) [2026-12-16 09:33:33.504 actor_cell00000_rank00000]"
lines.append(f"{trainer} log_utils.py:596 - step 0: {{'train/entropy': nan}}")
for step in range(steps):
    rollout = {
        "rollout/fully_async/queue_size": 0,
        "rollout/raw_reward": 0.3,
        "rollout/num_training_samples": 128,
        "rollout/response_len/mean": 8000.0,
        "perf/rollout_time": 30.0,
    }
    trained = {
        "train/train_rollout_logprob_abs_diff": 0.007,
        "train/train_rollout_kl": 0.00024,
        "train/kl_loss": 0.0007,
        "train/grad_norm": 0.08,
    }
    timed = {
        "perf/update_weights_time": 4.0,
        "perf/ref_log_probs_time": 11.0,
        "perf/actor_train_time": 45.0,
        "perf/step_time": 100.0,
    }
    lines += [
        f"(RolloutExecutor pid=6) [2026-12-16 09:32:35.566 rollout_executor] metrics.py:99 - perf {step}: {rollout}",
        f"{trainer} log_utils.py:596 - step {step}: {trained}",
        f"{trainer} perf.py:64 - perf {step}: {timed}",
    ]
(out / f"{name}.log").write_text("\n".join(lines) + "\n")

sys.path[:0] = env["EXTRA_PYTHONPATH"].split(os.pathsep)
import eval_scores_hook  # noqa: E402  as Miles finds it

right = int(env.get("FAKE_RIGHT_ON", "90")) if is_on else 90
scored = {
    "rewards": [int(i < right) for i in range(100)],
    "truncated": [False] * 100,
    "samples": [SimpleNamespace(index=i, response_length=100) for i in range(100)],
}
eval_scores_hook.log_eval_scores(steps - 1, None, {"math500_100": scored}, {})
with open(out / "run_windows.jsonl", "a") as windows:
    windows.write(json.dumps({"run_name": name, "start_epoch": 1, "end_epoch": 2, "rc": 0}) + "\n")
# the training cards hold more, and so did a rollout card before the run; the last row is still being written
samples = [f"epoch,{','.join(f'gpu{card}_vram_gib' for card in range(8))}", "0" + ",280" * 8]
samples += ["1" + ",280" * 4 + ",190,200,190,190", "2" + ",280" * 3]
(out / "mem_monitor_job.csv").write_text("\n".join(samples))
