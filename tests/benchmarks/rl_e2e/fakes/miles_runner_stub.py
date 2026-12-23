# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""One Miles run for the tests, as runners/run_miles_grpo.sh leaves it: <RUN_LOG_DIR>/<RUN_NAME>.log, a line of
run_windows.jsonl and, through the real hook, the eval's scores. The test says what the log holds:

    STUB_LOG_OFF / STUB_LOG_ON     the log of an AKLR-off / AKLR-on run (copied, without its weight epochs)
    STUB_EVAL_SCORES[_<RUN_NAME>]  a JSON file {dataset: [0 / 1 by problem]}: every eval of the run's cadence scores so
    STUB_WEIGHT_EPOCHS             the epochs every scheduler logs ("1,2,3"; default 1..NUM_ROLLOUT + 1)
    STUB_MOE_BLOCK=served          every scheduler serves a whole MoE block
    STUB_WINDOW_<RUN_NAME>         "start,end" epochs of the run's window (default: now)
    STUB_HANG=1                    the run never ends by itself

The run named *_evidence starts the fake sglang server as its engine and logs its steps one at a time: steps 1 and 2
find their batch ready, the last one waits for it and lasts long enough for a window to be opened in it.
"""

import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

env = os.environ
name, out, steps = env["RUN_NAME"], Path(env["RUN_LOG_DIR"]), int(env["NUM_ROLLOUT"])
log, started, extra = out / f"{name}.log", int(time.time()), env.get("EXTRA_MILES_ARGS", "").split()
(out / f"stub_env_{name}.json").write_text(json.dumps(dict(env)))
source = env["STUB_LOG_ON" if env["AKLR_ENABLE"] == "1" else "STUB_LOG_OFF"]
lines = [line for line in Path(source).read_text().splitlines() if "aklr weight epoch " not in line]
schedulers = list(dict.fromkeys(re.findall(r"role=scheduler pid=(\d+)", "\n".join(lines))))
head = [f"CMD: python3 train_async.py --num-rollout {steps} {' '.join(extra)}"]
if env.get("STUB_HANG"):
    log.write_text("\n".join(head + lines) + "\n")
    time.sleep(600)

tail = []
if "--check-weight-update-equal" in extra:
    tail += [f"(CommandActor pid=1{pid}) [2026-12-16 03:00:00 PID{pid}] [WeightChecker] handle action=compare"
             for pid in schedulers or ("9001", "9002", "9003", "9004")]  # fmt: skip
epochs = env.get("STUB_WEIGHT_EPOCHS") or ",".join(str(n) for n in range(1, steps + 2))
tail += [f"(CommandActor pid=1{pid}) [2026-12-16 03:00:00 PID{pid}] aklr weight epoch {epoch} (end_weight_update): "
         "0 callbacks, weight_loader on 784 of 966 parameters" for epoch in epochs.split(",") for pid in schedulers]  # fmt: skip
if env.get("STUB_MOE_BLOCK") == "served":
    tail += [f"[aklr op] pid={pid} contract=qwen2_moe_mxfp4_router_experts@1.0 scenario=qwen2_moe_block point=tokens=1 "
             "result=served kernel=triton:qwen2_moe_block:0123456789ab reason=-" for pid in schedulers]  # fmt: skip

evals = []
if "--eval-interval" in extra:
    interval = int(extra[extra.index("--eval-interval") + 1])
    evals = [0] if "--skip-eval-before-train" not in extra else []
    evals += range(interval - 1, steps, interval)
for minute, rollout in enumerate(evals, 40):
    tail += [f"(RolloutExecutor pid=7) [2026-12-16 09:{minute}:00.000 rollout_executor] fully_async_rollout.py:136 - Pausing "
             "fully-async producer submissions for shared-engine eval",
             f"(RolloutExecutor pid=7) [2026-12-16 09:{minute}:59.000 rollout_executor] metrics.py:58 - eval {rollout}: {{}}"]  # fmt: skip


def evidence_steps(write) -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    engine = subprocess.Popen(
        [sys.executable, "-m", "sglang.launch_server", "--model-path", "/no/model", "--port", str(port)],
        env={**env, "PYTHONPATH": str(Path(__file__).resolve().parent)}, stdout=subprocess.DEVNULL)  # fmt: skip
    write(f"python3 -m sglang.launch_server --model-path /no/model --host 127.0.0.1 --port {port}")
    for step in range(steps):
        wait = 0.002 if 0 < step <= 2 else 30.0
        write(f"(RolloutManager pid=7) [2026-12-20 10:00:{step:02d}.000 rollout_executor] metrics.py:120 - perf {step}: "
              f"{{'perf/rollout_time': {wait}}}")  # fmt: skip
        time.sleep(6 if step == steps - 1 else 0.1)
        write(f"(MegatronTrainRayActor pid=9) [2026-12-20 10:00:{step:02d}.500 actor] perf.py:64 - perf {step}: "
              "{'perf/step_time': 1.0}")  # fmt: skip
    engine.terminate()
    engine.wait()


if name.endswith("_evidence"):
    with open(log, "w") as opened:
        print("\n".join(head + [line for line in lines if " - perf " not in line]), file=opened, flush=True)
        evidence_steps(lambda line: print(line, file=opened, flush=True))
else:
    log.write_text("\n".join(head + lines + tail) + "\n")

scores = env.get(f"STUB_EVAL_SCORES_{name}", env.get("STUB_EVAL_SCORES"))
if evals and scores:
    sys.path[:0] = env["EXTRA_PYTHONPATH"].split(os.pathsep)
    import eval_scores_hook  # as Miles finds it

    blocks = {
        dataset: {"rewards": rewards, "truncated": [False] * len(rewards),
                  "samples": [SimpleNamespace(index=i, response_length=100) for i in range(len(rewards))]}
        for dataset, rewards in json.loads(Path(scores).read_text()).items()
    }  # fmt: skip
    for rollout in evals:
        eval_scores_hook.log_eval_scores(rollout, SimpleNamespace(n_samples_per_eval_prompt=1), blocks, {})

window = env.get(f"STUB_WINDOW_{name}", f"{started},{int(time.time())}").split(",")
with open(out / "run_windows.jsonl", "a") as windows:
    windows.write(
        json.dumps({"run_name": name, "start_epoch": int(window[0]), "end_epoch": int(window[1]), "rc": 0})
        + "\n"
    )
