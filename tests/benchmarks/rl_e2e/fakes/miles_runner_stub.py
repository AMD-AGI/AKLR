# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""One arm of a Miles run for the tests, as runners/run_miles_grpo.sh leaves it: <RUN_LOG_DIR>/<RUN_NAME>.log and
a line of <RUN_LOG_DIR>/run_windows.jsonl. What the log holds comes from files the test names:

    STUB_LOG_OFF / STUB_LOG_ON   the log of an AKLR-off / AKLR-on arm (copied)
    STUB_RC_<RUN_NAME>           the arm's exit code (default 0)
    STUB_WINDOW_<RUN_NAME>       "start,end" epochs of the arm's window (default: now)

and from what the arm was started with, as a real arm's does. The log begins with the runner's `CMD:` line (the
Miles arguments the variables turn into: --num-rollout, --use-rollout-routing-replay, EXTRA_MILES_ARGS, and
--check-weight-update-equal with CHECK_WEIGHT_UPDATE_EQUAL=1). Then, each of them steered by a variable that may
carry the run's name (STUB_<KEY>_<RUN_NAME> before STUB_<KEY>):

    the weight-update check   with CHECK_WEIGHT_UPDATE_EQUAL=1 every engine logs one `[WeightChecker] handle
                              action=compare`. STUB_WEIGHT_CHECK: equal (default), unequal (a tensor is said
                              unequal too), never (asked for, no engine compared), not_requested (the runner did
                              not pass the flag on: no flag in the CMD line, no compare)
    the weight epochs         an AKLR-on arm whose log has confirmed schedulers (`aklr applied ... role=scheduler
                              pid=N`): each of them logs `aklr weight epoch E` for E = 1..NUM_ROLLOUT + 1 (the first
                              sync, then one a step) in place of the copied log's own epoch lines.
                              STUB_WEIGHT_EPOCHS: the epochs each scheduler logs, in that order ("1,2,2,3")
    the MoE block's routes    the same schedulers each log the `[aklr plugin]` line of the two MoE block routes
                              where the arm is traced at route level (AKLR_TRACE=plugin or all: op prints none,
                              as AKLR's does). STUB_MOE_BLOCK: fallback (default), served (at op level a served
                              `[aklr op]` line of a block contract), none
    the fixed eval            with `--eval-interval N` in EXTRA_MILES_ARGS and STUB_EVAL_SCORES (a JSON file) the
                              eval-score hook (runners/eval_scores_hook.py, found on EXTRA_PYTHONPATH as Miles would
                              find it) is called as Miles calls it, and the log gets the eval's two lines (the
                              producers paused, the eval's metrics; STUB_EVAL_WALL_S apart, default 89).
                              {"<dataset>": [0, 1, ...]}: the scores of every eval of Miles's cadence: before
                              training under rollout id 0 unless --skip-eval-before-train, and after every N steps
                              under id k * N - 1. {"<rollout id>": {"<dataset>": [...]}}: the evals a test names
                              itself, as given ({}: the run made none)

A run named *_evidence starts tests/benchmarks/rl_e2e/fakes' sglang server as its one engine, logs its launch line and a `perf N`
record a step, and keeps the engine up for STUB_EVIDENCE_HOLD_S after the last one, so that
runners/kineto_window.py can open its window on it.
"""

import json
import os
import re
import socket
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

env = os.environ
name, out = env["RUN_NAME"], Path(env["RUN_LOG_DIR"])
out.mkdir(parents=True, exist_ok=True)
log = out / f"{name}.log"
started = time.time()
steps = int(env.get("NUM_ROLLOUT", "12"))
on = env.get("AKLR_ENABLE") == "1"
source = env.get("STUB_LOG_ON" if on else "STUB_LOG_OFF")
record = {
    k: env.get(k)
    for k in (
        "MODE",
        "AKLR_ENABLE",
        "AKLR_TRACE",
        "NUM_ROLLOUT",
        "SEED",
        "SGLANG_PLUGINS_BASE",
        "AKLR_AITER_PLUGIN",
        "AKLR_MEASURED_DIR",
        "EXTRA_PYTHONPATH",
        "EXTRA_MILES_ARGS",
        "RUNTIME_ENV_EXTRA",
        "RL_EVAL_SCORES_FILE",
        "AITER_JIT_DIR",
        "PYTHONPATH",
        "CHECK_WEIGHT_UPDATE_EQUAL",
        "USE_R3",
        "ROLLOUT_SHUFFLE",
        "ROLLOUT_SEED",
    )
}
(out / f"stub_env_{name}.json").write_text(json.dumps(record))


def knob(key: str, default: str = "") -> str:
    return env.get(f"STUB_{key}_{name}", env.get(f"STUB_{key}", default))


extra = env.get("EXTRA_MILES_ARGS", "").split()
weight_check = knob("WEIGHT_CHECK", "equal") if env.get("CHECK_WEIGHT_UPDATE_EQUAL") == "1" else None
# the command line, in the order runners/run_miles_grpo.sh builds it
cmd = [
    "python3",
    "train_async.py",
    "--num-rollout",
    str(steps),
    "--seed",
    env.get("SEED", "1234"),
    "--check-weight-update-skip-list",
    "visual",
    "--rollout-shuffle" if env.get("ROLLOUT_SHUFFLE", "1") == "1" else "--no-rollout-shuffle",
]
if env.get("ROLLOUT_SEED"):
    cmd += ["--rollout-seed", env["ROLLOUT_SEED"]]
if env.get("USE_R3", "1") == "1":
    cmd.append("--use-rollout-routing-replay")
if weight_check and weight_check != "not_requested":
    cmd.append("--check-weight-update-equal")
head = f"[run_miles] Launching {name}...\nCMD: {' '.join(cmd + extra)} \n"
text = Path(source).read_text() if source else ""
stamps = re.findall(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", text)
first, last = (
    datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
    for s in ((stamps[0], stamps[-1]) if stamps else ("2026-12-20 10:00:00",) * 2)
)


def evals_made() -> list[tuple[int, dict]]:
    """(rollout id, {dataset: [0 / 1 by problem]}) of each eval of this run, in the order they are made."""
    scores_file = knob("EVAL_SCORES")
    if "--eval-interval" not in extra or not scores_file:
        return []
    scores = json.loads(Path(scores_file).read_text())
    if all(key.isdigit() for key in scores):  # the evals a test names itself
        return [(int(rollout), datasets) for rollout, datasets in scores.items()]
    interval = int(extra[extra.index("--eval-interval") + 1])
    before = [] if "--skip-eval-before-train" in extra else [0]
    return [(rollout, scores) for rollout in before + [k - 1 for k in range(interval, steps + 1, interval)]]


def eval_lines(rollout: int, datasets: dict, at: datetime) -> list[str]:
    """What Miles logs of one eval: the producers paused for it, and its metrics under the rollout id."""
    done = at + timedelta(seconds=float(knob("EVAL_WALL_S", "89")))
    means = {
        f"eval/{d}": round(sum(bool(r) for r in rewards) / len(rewards), 4)
        for d, rewards in datasets.items()
        if rewards
    }
    return [
        f"(RolloutExecutor pid=7) [{at:%Y-%m-%d %H:%M:%S}.817 rollout_executor] fully_async_rollout.py:136 - Pausing "
        "fully-async producer submissions for shared-engine eval\n",
        f"(RolloutExecutor pid=7) [{done:%Y-%m-%d %H:%M:%S}.249 rollout_executor] metrics.py:58 - eval {rollout}: {means}\n",
    ]


evals = evals_made()
before_training, tail = [], []
schedulers = (
    list(
        dict.fromkeys(
            re.findall(r"aklr applied \d+/\d+ sglang hooks on sglang \S+; role=scheduler pid=(\d+)", text)
        )
    )
    if on
    else []
)
if weight_check in ("equal", "unequal"):
    for engine in schedulers or ["9001", "9002", "9003", "9004"]:
        prefix = f"(CommandActor pid=1{engine}) [{first:%Y-%m-%d %H:%M:%S} PID{engine}] "
        tail.append(prefix + "[WeightChecker] handle action=compare allow_quant_error=False\n")
    if weight_check == "unequal":
        tail.append(
            prefix
            + "AssertionError: check tensor equality failed: model.layers.3.mlp.experts.0.down_proj.weight\n"
        )
if schedulers and not name.endswith("_evidence"):
    # the schedulers the copied log confirms are this arm's engines: its weight epochs and MoE block routes are theirs
    text = "".join(line for line in text.splitlines(keepends=True) if "aklr weight epoch " not in line)
    epochs = [int(e) for e in knob("WEIGHT_EPOCHS").split(",") if e] or list(range(1, steps + 2))
    for position, epoch in enumerate(epochs):
        at = first + timedelta(seconds=60 * position)
        tail += [
            f"(CommandActor pid=1{pid}) [{at:%Y-%m-%d %H:%M:%S} PID{pid}] aklr weight epoch {epoch} (end_weight_update): "
            "0 callbacks, weight_loader on 784 of 966 parameters\n"
            for pid in schedulers
        ]
    moe = knob("MOE_BLOCK", "fallback")
    trace = env.get("AKLR_TRACE", "plugin")
    if moe == "served" and trace in ("op", "all"):
        # a whole block served is an op dispatch: the op-level trace has it, once a scheduler
        tail += [
            f"[aklr op] pid={pid} contract=qwen2_moe_mxfp4_router_experts@1.0 scenario=qwen2_moe_block point=tokens=1 "
            "result=served kernel=triton:qwen2_moe_block:0123456789ab reason=-\n"
            for pid in schedulers
        ]
    if moe != "none" and trace in (
        "plugin",
        "all",
    ):  # AKLR_TRACE=op prints no route line (measured 2026-12-22)
        block = "sglang.srt.models.qwen2_moe.Qwen2MoeSparseMoeBlock"
        tail += [
            f"[aklr plugin] pid={pid} framework=sglang target={block}.{target} route=aklr.plugins.sglang.models."
            f"qwen2_moe.api.{route} result={moe} reason={'out_of_contract' if moe == 'fallback' else '-'}\n"
            for pid in schedulers
            for target, route in (("forward", "_forward"), ("_forward_router_experts",) * 2)
        ]
for position, (rollout, datasets) in enumerate(evals):
    if position == 0 and rollout == 0 and "--skip-eval-before-train" not in extra:  # the weights as shipped
        before_training += eval_lines(rollout, datasets, first - timedelta(seconds=200))
    else:
        tail += eval_lines(rollout, datasets, last + timedelta(seconds=5 + 200 * position))

if name.endswith("_evidence"):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    fakes = str(Path(__file__).resolve().parent)
    engine = subprocess.Popen(
        [sys.executable, "-m", "sglang.launch_server", "--model-path", "/no/model", "--port", str(port)],
        env={**env, "PYTHONPATH": fakes},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    with open(log, "w") as f:
        f.write(head)
        f.write(
            f"(CommandActor pid=11) python3 -m sglang.launch_server --model-path /no/model --host 127.0.0.1 --port {port}\n"
        )
        f.write("".join(before_training))
        if source:  # the arm's AKLR lines; its steps are logged below, one at a time
            f.write("".join(line for line in text.splitlines(keepends=True) if "perf.py" not in line))
        f.flush()
        time.sleep(0.5)
        # steps up to STUB_BACKLOG_STEPS find their batch ready (what step 0 left behind); the later ones wait for it
        backlog = int(env.get("STUB_BACKLOG_STEPS", "2"))
        for step in range(steps):
            wait = 0.002 if 0 < step <= backlog else 30.0
            f.write(
                f"(RolloutManager pid=7) [2026-12-20 10:00:{step:02d}.000 rollout_executor] metrics.py:120 - perf {step}: "
                f"{{'perf/rollout_time': {wait}}}\n"
            )
            f.flush()
            time.sleep(float(env.get("STUB_STEP_S", "0.3")))
            f.write(
                f"(MegatronTrainRayActor pid=9) [2026-12-20 10:00:{step:02d}.500 actor] perf.py:64 - perf {step}: {{'perf/step_time': 1.0}}\n"
            )
            f.flush()
        f.write("".join(tail))
    time.sleep(float(env.get("STUB_EVIDENCE_HOLD_S", "3")))
    engine.terminate()
    engine.wait()
else:
    log.write_text(head + "".join(before_training) + text + "".join(tail))

if evals:
    for entry in env.get("EXTRA_PYTHONPATH", "").split(os.pathsep):
        sys.path.insert(0, entry)
    import eval_scores_hook  # as Miles finds it: a top-level module on EXTRA_PYTHONPATH

    for rollout, datasets in evals:
        data = {
            dataset: {
                "rewards": rewards,
                "truncated": [False] * len(rewards),
                "samples": [SimpleNamespace(index=i, response_length=100 + i) for i in range(len(rewards))],
            }
            for dataset, rewards in datasets.items()
        }
        eval_scores_hook.log_eval_scores(rollout, SimpleNamespace(n_samples_per_eval_prompt=1), data, {})

rc = int(env.get(f"STUB_RC_{name}", "0"))
window = env.get(f"STUB_WINDOW_{name}")
start, end = (int(v) for v in window.split(",")) if window else (int(started), int(time.time()))
with open(out / "run_windows.jsonl", "a") as f:
    f.write(json.dumps({"run_name": name, "start_epoch": start, "end_epoch": end, "rc": rc}) + "\n")
sys.exit(rc)
