#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""The daily job (`run`) and the long run (`convergence`), on one 8-GPU node, inside the Miles image, as root.

    run_track_b.py run --stages sweep,e2e[,evidence] --model-id <id> --out <results> --local <node-local root> ...
    run_track_b.py convergence --arm on|off --seed 1234 ... (the same places)

The weights and the data are on the node's own disk: <local>/<model name>, <local>/datasets. `run` has these stages:

    sweep      the calibrated rollout sweep, one round (an AKLR-off and an AKLR-on server, one after the other) on each
               card at once, judged by gates/sweep_verdict.py. A regression at any point turns the run red
    e2e        the Fully-Async 4+4 pair, AKLR off then on, judged by gates/g3_verdict.py
    evidence   on request: a short AKLR-on run traced in full, with a Kineto window on one engine. It gates nothing

What the AKLR-on arm served is judged on its own op-level trace, never on another run's. The exit code is the verdict
in <out>/track_b_summary.json (EXIT):

    PASS                       every stage holds
    FAIL                       a stage failed, or an engine guard did
    INVALID_NO_TARGET_SERVED   the AKLR-on arm served none of what the recipe registers: it is no AKLR arm
    INCOMPLETE                 nothing failed, and the pair was cut short, has too few steady steps or was not judged
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent
if str(REPO.parent) not in sys.path:  # started by its path, as in a pod
    sys.path.insert(0, str(REPO.parent))
from utils.files import read_json, utc_now, write_json
from utils.gh import ConfigError
from utils.server import stop

from rl_e2e import convergence_verdict, eval_sets, smoke_verdict, triage
from rl_e2e.gates import g3_verdict, sweep_verdict, verify_target_served
from rl_e2e.gates.gate_common import PLUGIN
from rl_e2e.plan import load_config
from rl_e2e.profilers import parse_baseline_logs

PASS, FAIL, INVALID_NO_TARGET, INCOMPLETE = "PASS", "FAIL", "INVALID_NO_TARGET_SERVED", "INCOMPLETE"
EXIT = {PASS: 0, FAIL: 1, INCOMPLETE: 3, INVALID_NO_TARGET: 5}
CARDS = 8
ENGINES = 4
PORT_BASE = 31000
SWEEP_TIMEOUT_S = 3000.0
MILES_RUNNER = REPO / "runners" / "run_miles_grpo.sh"
ON_ARM, EVIDENCE_RUN = "track_b_aklr_on", "track_b_aklr_on_evidence"


def group_of(config: dict, model_id: str) -> dict:
    if model_id not in config["models"]:
        raise ConfigError(f"model {model_id!r} is not in the config ({sorted(config['models'])})")
    return config["models"][model_id]


def note(text: str) -> None:
    print(f"=== [track_b] {text} ({utc_now()}) ===", flush=True)


def read_log(path: str | Path) -> str:
    """A run's log; empty where the runner ended before it made one."""
    return Path(path).read_text(errors="replace") if Path(path).is_file() else ""


def written(path: str | Path) -> dict | None:
    """What a program left at `path`; None where it left nothing."""
    return read_json(path) if Path(path).is_file() else None


# ------------------------------------------------------------------ the sweep, a round a card


def sweep_commands(ctx: dict) -> list[dict]:
    """One call of the sweep runner a card: its own round, port, work directory and JIT directory. The order of a
    round's two arms follows from its index, so it alternates from card to card."""
    out = Path(ctx["out"]) / "sweep"
    on_arm = f"on:on,aklr_src={ctx['aklr_root']},aiter_mode={ctx['aiter_mode']}"
    if ctx["measured_dir"]:
        on_arm += f",measured_dir={ctx['measured_dir']}"
    commands = []
    for card in range(CARDS):
        work = Path(ctx["local"]) / "track_b_work" / f"sweep_gpu{card}"
        part = out / f"part_gpu{card}.json"
        cmd = [sys.executable, str(REPO / "runners" / "rollout_sweep_abba.py"), "--model-path", ctx["model_path"],
               "--work-dir", str(work), "--out", str(part), "--log-dir", str(out / f"sweep_logs_gpu{card}"),
               "--arm", "off:off", "--arm", on_arm, "--compare", "global:off:on",
               "--rounds", "1", "--first-round", str(card), "--gpu", str(card), "--port", str(PORT_BASE + card),
               *(("--site", ctx["site"]) if ctx["site"] else ())]  # fmt: skip
        commands.append({"card": card, "cmd": cmd, "work": work, "part": part, "log": out / f"sweep_gpu{card}.log",
                         "env": {"AITER_JIT_DIR": str(work / "aiter_jit")} if ctx["aiter_jit_dir"] else {}})  # fmt: skip
    return commands


def merge_sweep_parts(parts: dict[int, dict], asked: int) -> dict:
    """The cards' raw files ({card: file}) as one run of `asked` rounds: a card that left no file leaves it incomplete."""
    per_card = ("rounds", "segments", "note")
    shared = [{key: value for key, value in part.items() if key not in per_card} for part in parts.values()]
    differing = sorted(
        {key for part in shared for key in shared[0] | part if part.get(key) != shared[0].get(key)}
    )
    if differing:
        raise ValueError(f"the cards' files are not of one measurement: they differ in {differing}")
    segments = [part["segments"][0] for part in parts.values()]
    return {
        **shared[0],
        "rounds": sorted(
            ({**r, "gpu": card} for card, part in parts.items() for r in part["rounds"]),
            key=lambda r: r["round"],
        ),
        "segments": [
            {
                "first_round": 0,
                "rounds": asked,
                "started": min(s["started"] for s in segments),
                "ended": max(s.get("ended") or "" for s in segments),
                "gpus": sorted(parts),
            }
        ],
    }


def run_sweep(ctx: dict) -> dict:
    """The cards' rounds at once, merged: {raw} or {error}, with every card's exit code."""
    commands, started, running = sweep_commands(ctx), time.time(), []
    for command in commands:
        command["work"].mkdir(parents=True)
        command["log"].parent.mkdir(parents=True, exist_ok=True)
        if ctx["aiter_jit_dir"]:  # a copy a card, or the cards' builds collide
            shutil.copytree(ctx["aiter_jit_dir"], command["work"] / "aiter_jit", symlinks=True)
    for command in commands:
        with open(command["log"], "w") as log:
            print("CMD:", shlex.join(command["cmd"]), file=log, flush=True)
            running.append(subprocess.Popen(command["cmd"], env={**os.environ, **command["env"]}, stdout=log,
                                            stderr=subprocess.STDOUT, start_new_session=True))  # fmt: skip
    for process in running:
        try:
            process.wait(timeout=max(started + SWEEP_TIMEOUT_S - time.time(), 1))
        except subprocess.TimeoutExpired:
            stop(process)
    result = {"cards": list(range(CARDS)), "wall_s": round(time.time() - started, 1), "raw": None,
              "exit_codes": {str(command["card"]): process.returncode for command, process in zip(commands, running)}}  # fmt: skip
    parts = {command["card"]: part for command in commands if (part := written(command["part"])) is not None}
    if not parts:
        return {**result, "error": "no card wrote a raw file"}
    raw = Path(ctx["out"]) / "sweep" / "sweep_raw.json"
    try:
        write_json(raw, merge_sweep_parts(parts, CARDS))
    except ValueError as error:  # the sweep failed; the pair is measured all the same
        return {**result, "error": str(error)}
    return {**result, "raw": str(raw)}


POINT_FIELDS = ("state", "why", "delta_pct", "ci_lo_pct", "ci_hi_pct", "mde_pct", "sd_pair_pct", "sigma_calibrated_pct",
                "noise_ratio", "rounds_used")  # fmt: skip


def board_view(verdict: dict) -> dict:
    """A sweep verdict as the daily board shows it: every point's state with its interval, and what alarms."""
    points = {name: {k: point.get(k) for k in POINT_FIELDS}
              for comparison in verdict["comparisons"] for name, point in comparison["points"].items()}  # fmt: skip
    of = {state: sorted(name for name, point in points.items() if point["state"] == state)
          for state in (sweep_verdict.GAIN, sweep_verdict.REGRESSION, sweep_verdict.INCONCLUSIVE)}  # fmt: skip
    state = "INVALID" if verdict["outcome"] == "invalid" else next(
        (state for state in (sweep_verdict.REGRESSION, sweep_verdict.INCONCLUSIVE) if of[state]), sweep_verdict.GAIN)  # fmt: skip
    return {
        "state": state,
        "alerts": [{"point": name, **{k: point[k] for k in ("delta_pct", "ci_hi_pct", "mde_pct")}}
                   for name, point in points.items() if point["state"] == sweep_verdict.REGRESSION],
        "gained": of[sweep_verdict.GAIN],
        "inconclusive": of[sweep_verdict.INCONCLUSIVE],
        "regressed": of[sweep_verdict.REGRESSION],
        "points": points,
        "rounds": verdict["rounds"],
        "problems": verdict.get("problems", []),
        "policy": "daily board: REGRESSION at any point alarms; INCONCLUSIVE is shown and does not block",
    }  # fmt: skip


def sweep_stage(result: dict, calibration_path: str | Path, out: Path, *, min_rounds: int) -> dict:
    """A measured sweep, judged: its verdict file, its board and its state."""
    stage = {**result, "state": FAIL}
    if not result["raw"]:
        return {**stage, "why": result["error"]}
    verdict = sweep_verdict.judge(read_json(result["raw"]), sweep_verdict.load_calibration(calibration_path), min_rounds=min_rounds,
                                  checks={f"runner_gpu{card}": code for card, code in result["exit_codes"].items()})  # fmt: skip
    board = board_view(verdict)
    stage.update(verdict_file=str(write_json(out / "sweep_verdict.json", verdict)), board=board)
    if board["state"] == "INVALID":
        return {**stage, "why": f"the sweep is not a valid measurement: {board['problems'][:3]}"}
    if board["state"] == "REGRESSION":
        return {**stage, "why": f"REGRESSION at {board['regressed']}"}
    why = f"{board['state']}: gained {board['gained']}, inconclusive {board['inconclusive']}"
    return {**stage, "state": PASS, "why": why}


# ------------------------------------------------------------------ one Miles run


def runner_env(ctx: dict, *, name: str, enable: bool, steps: int, trace: str = "op", extra: dict) -> dict:
    """What runners/run_miles_grpo.sh is told of one run. What steers AKLR is told to an AKLR-on run alone."""
    site = [ctx["site"]] if ctx["site"] else []
    env = {
        "BENCH_ROOT": str(REPO), "LOCAL_ROOT": ctx["local"], "RUN_LOG_DIR": ctx["out"], "RUN_NAME": name,
        "NUM_ROLLOUT": str(steps), "SEED": str(ctx["seed"]), "ROLLOUT_SEED": str(ctx["rollout_seed"]),
        "MODEL_NAME": ctx["model_name"], "MILES_MODEL_KEY": ctx["miles_model_key"],
        "MAX_RESP_LEN": str(ctx["max_response_len"]), "AKLR_ENABLE": "1" if enable else "0",
        "PYTHONPATH": os.pathsep.join([*site, *filter(None, [os.environ.get("PYTHONPATH")])]),
        "EXTRA_PYTHONPATH": os.pathsep.join([*site, str(REPO / "runners")]),
    }  # fmt: skip
    if ctx["aiter_jit_dir"]:
        env["AITER_JIT_DIR"] = ctx["aiter_jit_dir"]
    if enable:
        env.update(AKLR_SRC=ctx["aklr_root"], AKLR_TRACE=trace)
        if ctx["aiter_mode"] == "stack":
            env["AKLR_AITER_PLUGIN"] = "1"
        if ctx["measured_dir"]:
            env["AKLR_MEASURED_DIR"] = ctx["measured_dir"]
    return {**env, **extra}


def run_arm(ctx: dict, env: dict) -> dict:
    """One Miles run to its end. `window` is its span, by which the job's memory samples are cut."""
    name, started = env["RUN_NAME"], time.time()
    inherited = {k: v for k, v in os.environ.items() if not k.startswith("AKLR_")}
    with open(Path(ctx["out"]) / f"runner_{name}.out", "w") as out:
        rc = subprocess.run(["bash", str(MILES_RUNNER)], env={**inherited, **env}, stdout=out, stderr=subprocess.STDOUT,
                            cwd=ctx["cwd"]).returncode  # fmt: skip
    windows = Path(ctx["out"]) / "run_windows.jsonl"
    own = [row for line in read_log(windows).splitlines() if (row := json.loads(line))["run_name"] == name]
    # a runner that was killed wrote none: its span is then as this process saw it
    window = (
        own[-1]
        if own
        else {"run_name": name, "start_epoch": int(started), "end_epoch": int(time.time()), "rc": rc}
    )
    return {"name": name, "rc": rc, "wall_s": round(time.time() - started, 1), "window": window,
            "log": str(Path(ctx["out"]) / f"{name}.log")}  # fmt: skip


def fixed_eval(
    ctx: dict, recipe: dict, out: Path, name: str, *, interval: int, before_training: bool
) -> tuple[dict, dict]:
    """A run's fixed eval every `interval` steps: (what is on record of it, what the runner is told). Every set is
    scored with the training's own reward model."""
    manifest, settings = read_json(REPO / recipe["sets"]), recipe["settings"]
    out.mkdir(parents=True, exist_ok=True)
    config, scores = out / f"eval_config_{name}.yaml", out / f"eval_scores_{name}.jsonl"
    config.write_text(yaml.safe_dump({"eval": {
        "defaults": {"n_samples_per_eval_prompt": settings["n_samples_per_prompt"], "temperature": settings["temperature"],
                     "max_response_len": settings["max_response_len"], "input_key": "prompt", "label_key": "label"},
        "datasets": [{"name": entry["name"], "path": str(Path(ctx["eval_dir"]) / entry["file"]), "rm_type": settings["rm_type"]}
                     for entry in manifest["sets"]]}}, sort_keys=False))  # fmt: skip
    info = {"manifest": manifest["name"], "sha256": manifest["sha256"], "problems": manifest["problems"], "interval": interval,
            "before_training": before_training, "datasets": [entry["name"] for entry in manifest["sets"]],
            "settings": settings, "scores_file": str(scores)}  # fmt: skip
    miles_args = (f"--eval-interval {interval} --eval-config {config} "
                  "--custom-eval-rollout-log-function-path eval_scores_hook.log_eval_scores")  # fmt: skip
    if not before_training:
        miles_args += " --skip-eval-before-train"
    return info, {"EXTRA_MILES_ARGS": miles_args, "RL_EVAL_SCORES_FILE": str(scores)}


def check_eval_sets(ctx: dict, recipe: dict) -> None:
    """Before anything runs: a job must not find out after its sweep that it has no eval set."""
    manifest = read_json(REPO / recipe["sets"])
    wrong = eval_sets.check(manifest, Path(ctx["eval_dir"]))
    if wrong:
        raise ConfigError(f"--eval-dir {ctx['eval_dir']} does not hold {manifest['name']}: {wrong}")


def eval_summary(scores_file: str | Path) -> dict:
    """An eval-score file by rollout and dataset: problems, how many were right, how many had no reward."""
    table: dict[str, dict[str, dict]] = {}
    for line in read_log(scores_file).splitlines():
        row = json.loads(line)
        cell = table.setdefault(str(row["rollout_id"]), {}).setdefault(row["dataset"], {"n": 0, "correct": 0, "no_reward": 0})  # fmt: skip
        cell["n"] += 1
        cell["correct"] += int(bool(row["reward"]))
        cell["no_reward"] += row["reward"] is None
        cell["accuracy"] = round(cell["correct"] / cell["n"], 4)
    return table


def data_order_of(ctx: dict, log: str) -> dict:
    """The data order a run was asked for beside the one Miles says it took, in the dump of its arguments at the head
    of the log (None where the log does not say)."""
    requested = {"rollout_shuffle": True, "rollout_seed": ctx["rollout_seed"], "seed": ctx["seed"]}
    effective = {}
    for name in requested:
        found = re.search(rf"(?<![\w.]){name} \.{{3,}} (True|False|\d+)\b", log[:2_000_000])
        effective[name] = None if found is None else json.loads(found[1].lower())
    return {"requested": requested, "effective": effective, "match": effective == requested}


def export_run(ctx: dict, arm: dict, *, run_id: str, title: str, phase: str, skip: int, enable: bool, notes: str,
               out: Path) -> int:  # fmt: skip
    """The run's log as a run JSON (profilers/parse_baseline_logs.py). Its exit code."""
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{run_id}.json"
    cmd = [sys.executable, str(REPO / "profilers" / "parse_baseline_logs.py"), "--log", arm["log"], "--mode", "async",
           "--skip-first", str(skip), "--phase", phase, "--seed", str(ctx["seed"]), "--run-id", run_id, "--title", title,
           "--same-node-group", ctx["same_node_group"], "--node-tag", ctx["node"],
           "--max-response-len", str(ctx["max_response_len"]), "--status", "pass" if arm["rc"] == 0 else "fail",
           "--notes", notes, "--start-epoch", str(arm["window"]["start_epoch"]),
           "--end-epoch", str(arm["window"]["end_epoch"]), "--export-run-json", str(target)]  # fmt: skip
    for flag, value in (("--image", ctx["image"]), ("--aiter-commit", ctx["aiter_sha"])):
        if value:
            cmd += [flag, value]
    for samples in Path(ctx["out"]).glob("mem_monitor_*.csv"):
        cmd += ["--mem-csv", str(samples)]
    if enable:
        cmd += ["--aklr-enabled", "--aklr-commit", ctx["aklr_sha"]]
    with open(out / f"{run_id}.parse.log", "w") as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
    arm["data_order"] = data_order_of(ctx, read_log(arm["log"]))
    exported = written(target)
    if exported is not None:  # what Miles ran with, not what it was asked for
        exported["config"].update(
            {k: arm["data_order"]["effective"][k] for k in ("rollout_shuffle", "rollout_seed")}
        )
        write_json(target, exported)
    return rc


# ------------------------------------------------------------------ the Fully-Async pair


def run_pair(ctx: dict, recipe: dict) -> dict:
    """AKLR off, then on, started alike: what differs between the arms is AKLR."""
    arms = {}
    for arm in ("off", "on"):
        name = f"track_b_aklr_{arm}"
        info, extra = fixed_eval(ctx, recipe["eval"], Path(ctx["out"]) / "e2e", name, interval=recipe["steps"],
                                 before_training=ctx["eval_before_train"])  # fmt: skip
        extra["EXTRA_MILES_ARGS"] += " --check-weight-update-equal"
        arms[arm] = run_arm(
            ctx, runner_env(ctx, name=name, enable=arm == "on", steps=recipe["steps"], extra=extra)
        )
        arms[arm]["fixed_eval"] = {**info, "scores": eval_summary(info["scores_file"])}
    return arms


def judge_pair(ctx: dict, recipe: dict, arms: dict, *, stamp: str, sweep_verdict_path: str | None) -> dict:
    """The two arms' logs as run JSONs, and the G3 verdict on them."""
    steps, skip = recipe["steps"], recipe["skip_first"]
    out = Path(ctx["out"]) / "e2e"
    ids = {arm: f"{stamp}_track_b_async_4p4_aklr_{arm}" for arm in arms}
    parsed = {}
    for arm in arms:
        served = (f"AKLR {ctx['aklr_sha']} serving from {'AKLR_MEASURED_DIR' if ctx['measured_dir'] else 'the committed schemas'}"
                  if arm == "on" else "AKLR not discoverable")  # fmt: skip
        parsed[arm] = export_run(ctx, arms[arm], run_id=ids[arm], phase="track_b", skip=skip, enable=arm == "on", out=out,
                                 title=f"Track B Fully-Async 4+4, AKLR {arm} ({steps} steps, same node)",
                                 notes=f"Daily Track B, AKLR {arm}: aiter mode {ctx['aiter_mode']}, training seed {ctx['seed']}; {served}.")  # fmt: skip
    verdict_file, tail = out / "g3_e2e_ab.json", recipe["tail_window"]
    scores = {arm: str(out / f"eval_scores_track_b_aklr_{arm}.jsonl") for arm in arms}
    cmd = [sys.executable, str(REPO / "gates" / "g3_verdict.py"), "--logs", ctx["out"], "--out", str(out),
           "--off-id", ids["off"], "--on-id", ids["on"], "--off-run-name", "track_b_aklr_off", "--on-run-name", ON_ARM,
           "--steps", str(steps), "--skip-first", str(skip), "--rc-off", str(arms["off"]["rc"]), "--rc-on", str(arms["on"]["rc"]),
           "--parse-rc-off", str(parsed["off"]), "--parse-rc-on", str(parsed["on"]),
           "--max-abs-diff", str(recipe["max_abs_diff"]), "--max-kl", str(recipe["max_kl"]),
           "--min-steady-steps", str(recipe["min_steady_steps"]), "--hbm-stat", recipe["hbm_stat"],
           "--max-rollout-hbm-delta-gib", str(recipe["max_rollout_hbm_delta_gib"]),
           "--expect-weight-epochs", str(steps + 1),  # the first sync, then one a step
           "--expect-weight-update-equal", "--expect-r3-guard",
           "--eval-scores-off", scores["off"], "--eval-scores-on", scores["on"], "--eval-delta", str(recipe["eval"]["delta"]),
           "--eval-problems", str(read_json(REPO / recipe["eval"]["sets"])["problems"]),
           "--tail-window", str(tail["steps"]), "--tail-reward-delta", str(tail["reward_delta"]),
           "--tail-kl-loss-ratio", str(tail["kl_loss_ratio"]),
           *(("--sweep-verdict", sweep_verdict_path) if sweep_verdict_path else ()), "--out-json", str(verdict_file)]  # fmt: skip
    with open(out / "g3_verdict.log", "w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    return {"arms": arms, "run_ids": ids, "g3": written(verdict_file), "verdict_file": str(verdict_file),
            "run_json": {arm: str(out / f"{ids[arm]}.json") for arm in ids}}  # fmt: skip


CANCEL_SIGNALS = (
    signal.SIGHUP,
    signal.SIGINT,
    signal.SIGKILL,
    signal.SIGTERM,
)  # what a scheduler or an operator sends


def killed_arms(arms: dict) -> dict[str, int]:
    """The arms a signal ended, with the signal: a negative exit code, or 128 + the signal as a shell gives it."""
    codes = {arm: record["rc"] for arm, record in arms.items()}
    return {arm: -rc if rc < 0 else rc - 128 for arm, rc in codes.items() if rc < 0 or 128 < rc < 160}


def e2e_stage(pair: dict, termination: dict | None = None) -> dict:
    """The pair's state. A pair with an arm that a signal ended was cut short (INCOMPLETE) only where this process was
    told to stop too (`termination`). A crash, or a kill nobody accounts for (the kernel's out-of-memory killer
    sends one as well), is the run's own failure."""
    g3, killed = pair["g3"], killed_arms(pair["arms"])
    stage = {**pair, "state": FAIL}
    if killed:
        ended = ", ".join(
            f"the AKLR-{arm} arm was ended by signal {number}" for arm, number in killed.items()
        )
        if termination and all(number in CANCEL_SIGNALS for number in killed.values()):
            return {**stage, "state": INCOMPLETE, "cut_short": killed, "termination": termination,
                    "why": f"the pair was cut short: {ended} ({termination['source']})"}  # fmt: skip
        return {**stage, "killed": killed, "why": f"{ended}, and the job was not told to stop"}
    if g3 is None:
        return {**stage, "why": "the G3 verdict was not written (g3_verdict.log)"}
    if g3["state"] == "PASS":
        return {**stage, "state": PASS, "why": f"G3 PASS ({g3['regime']})"}
    if g3["state"] == "INSUFFICIENT_STEADY_STEPS":
        return {
            **stage,
            "state": INCOMPLETE,
            "why": "G3 INSUFFICIENT_STEADY_STEPS: too few steady steps in common",
        }
    return {**stage, "why": f"G3 FAIL: {g3['failed_checks']}"}


# ------------------------------------------------------------------ what the AKLR-on engines served


def table_a(log: str) -> dict:
    """Table A: what AKLR's dispatch decided in the engines' schedulers, each distinct call once a process, with how
    many schedulers logged it. Not how often a kernel ran or what it cost (table B)."""
    text = verify_target_served.ANSI.sub("", log)
    processes = verify_target_served.read_processes(text)["processes"]
    schedulers = {pid: process for pid, process in processes.items() if "scheduler" in process["roles"]}
    ops: dict[tuple, set] = {}
    for pid, process in schedulers.items():
        for _pid, *call in process["ops"]:
            ops.setdefault(tuple(call), set()).add(pid)
    routes: dict[tuple, set] = {}
    for pid, *decision in PLUGIN.findall(text):
        if int(pid) in schedulers:
            routes.setdefault(tuple(decision), set()).add(pid)
    op_fields = ("contract", "scenario", "point", "result", "kernel", "reason")
    op_rows = [{**dict(zip(op_fields, call)), "schedulers": len(pids)} for call, pids in sorted(ops.items())]
    contracts = []
    for contract in sorted({row["contract"] for row in op_rows}):
        rows = [row for row in op_rows if row["contract"] == contract]
        served = [row for row in rows if row["result"] == "served"]
        contracts.append({
            "contract": contract, "served_points": len(served), "fallback_points": len(rows) - len(served),
            "kernels": sorted({row["kernel"] for row in served}),
            "reasons": sorted({row["reason"] for row in rows if row["result"] != "served"}),
        })  # fmt: skip
    return {
        "source": "AKLR_TRACE lines of the schedulers, each distinct call once a process",
        "schedulers": len(schedulers),
        "contracts": contracts,
        "ops": op_rows,
        "routes": [{**dict(zip(("target", "route", "result", "reason"), decision)), "schedulers": len(pids)}
                   for decision, pids in sorted(routes.items())],
    }  # fmt: skip


def judge_served(guard_log: str, ops_log: str, registered: list[dict] | None, ctx: dict, *,
                 weight_epochs: int | None = None, r3: bool = False) -> dict:  # fmt: skip
    """An AKLR-on run's engines against what the recipe registers for this aiter mode, by the run's op-level trace, and
    the engine guard: every scheduler confirmed its hooks and, when asked, logged the weight epochs 1..N
    (`weight_epochs`) and served no whole MoE block under the routing replay (`r3`)."""
    guard = verify_target_served.verify(guard_log, aklr_enabled=True, expected_engines=ENGINES, aiter_mode=ctx["aiter_mode"],
                                        expect_weight_epochs=weight_epochs, expect_r3_guard=r3)  # fmt: skip
    expected = smoke_verdict.judge_expected(
        ops_log, registered, aklr_root=ctx["aklr_root"], aiter_mode=ctx["aiter_mode"]
    )
    targets = expected.get("targets") or []
    qualified = [t for t in targets if t["qualified"]]
    by_some = [
        t for t in qualified if any(answer["state"] == "served" for answer in t["schedulers"].values())
    ]
    by_every = [t for t in qualified if t["served"]]
    if expected.get("problem"):
        state = "NOT_JUDGED"
    elif registered and not qualified:
        state = "NOTHING_QUALIFIED"
    elif registered and not by_some:
        state = "NO_TARGET_SERVED"
    elif len(by_every) < len(qualified):
        state = "PARTIAL"
    elif not expected["pass"]:
        state = "UNREGISTERED_SERVED"
    else:
        state = "SERVED" if registered else "NOTHING_REGISTERED"
    return {
        "state": state,
        "registered": len(targets),
        "qualified": len(qualified),
        "served_by_some_scheduler": len(by_some),
        "served_by_every_scheduler": len(by_every),
        "startup_guard": {"pass": guard["verdict"] == "PASS", "errors": guard["errors"][:20]},
        "weight_epochs": guard.get("weight_epochs"),
        "r3_guard": guard.get("r3_guard"),
        "expected_ops": expected,
    }


# ------------------------------------------------------------------ the evidence run


def table_b_of(kineto: dict, log_path: str | Path, skip: int) -> dict:
    """The profiler window's table with the class G3 gives the step it opened in: outside a legal steady step it is a
    cold-start diagnostic, not the steady state."""
    if kineto["status"] != "CAPTURED":
        return {**kineto, "steady": None, "sample": None}
    step = kineto["window_in_step"]
    rows = {row["step"]: row for row in parse_baseline_logs.parse_miles_log(Path(log_path))}
    per_step = [{"step": n, "step_time_s": row.get("perf/step_time"), "rollout_s": row.get("perf/rollout_time"),
                 "queue_size": row.get("rollout/fully_async/queue_size")} for n, row in rows.items()]  # fmt: skip
    found = g3_verdict.classify_arm(per_step, skip=skip)["classes"].get(str(step))
    steady = found in g3_verdict.LEGAL
    return {**kineto, "steady": steady, "sample": "steady_state" if steady else "cold_start_diagnostic",
            "window_step_class": found, "window_step_rollout_wait_s": rows.get(step, {}).get("perf/rollout_time")}  # fmt: skip


def run_evidence(ctx: dict, recipe: dict) -> tuple[dict, dict]:
    """A short AKLR-on run traced in full with a Kineto window on one engine: (its stage, table B)."""
    out = Path(ctx["out"]) / "evidence"
    out.mkdir()
    ended, window = out / "run_ended", out / "kineto_window.json"
    with open(out / "kineto_window.log", "w") as log:
        watcher = subprocess.Popen(
            [sys.executable, str(REPO / "runners" / "kineto_window.py"), "--log", str(Path(ctx["out"]) / f"{EVIDENCE_RUN}.log"),
             "--trace-dir", str(Path(ctx["local"]) / "track_b_kineto"), "--summary-out", str(window), "--stop-file", str(ended)],
            stdout=log, stderr=subprocess.STDOUT)  # fmt: skip
    arm = run_arm(
        ctx,
        runner_env(
            ctx, name=EVIDENCE_RUN, enable=True, steps=recipe["evidence"]["steps"], trace="all", extra={}
        ),
    )
    ended.touch()
    watcher.wait()
    kineto = written(window) or {
        "status": "NOT_CAPTURED",
        "error": "the watcher wrote no summary (kineto_window.log)",
    }
    table = table_b_of(kineto, arm["log"], recipe["e2e"]["skip_first"])
    captured = arm["rc"] == 0 and table["status"] == "CAPTURED"
    return {"state": PASS if captured and table["steady"] else "NOT_STEADY" if captured else "NOT_CAPTURED", "arm": arm,
            "why": f"run rc={arm['rc']}, Kineto {table['status']}, {table['sample'] or 'no sample'}"}, table  # fmt: skip


# ------------------------------------------------------------------ the verdict


def gpu_util(log: str | Path | None, windows: dict[str, tuple[float, float]]) -> dict:
    """The mean of gpu_util_log.sh's minute lines (`<epoch> <mean %> <card %> ...`) over the log and over each window."""
    if not log or not Path(log).is_file():
        return {"status": "NOT_PROVIDED"}
    lines = Path(log).read_text().splitlines()
    rows = [[float(field) for field in line.split()] for line in lines if line[:1].isdigit()]

    def mean(selected: list) -> float | None:
        return round(sum(row[1] for row in selected) / len(selected), 1) if selected else None

    by_stage = {
        name: [row for row in rows if start <= row[0] <= end + 60] for name, (start, end) in windows.items()
    }
    return {
        "status": "MEASURED" if rows else "EMPTY",
        "minutes": len(rows),
        "cards": len(rows[0]) - 2 if rows else None,
        "mean_pct_so_far": mean(rows),
        "logger_final_line": next(
            (line for line in reversed(lines) if line.startswith("mean GPU use")), None
        ),
        "by_stage": {name: {"mean_pct": mean(own), "minutes": len(own)} for name, own in by_stage.items()},
    }


def pair_metrics(g3: dict) -> list[dict]:
    """The numbers of a failed pair that are out of line, each with its limit."""
    failed, checks, found = g3["failed_checks"], g3["checks"], []

    def add(metric: str, limit, **by_step) -> None:
        found.append({"leg": "e2e", "metric": metric, "limit": limit, "by_step": by_step})

    screen = checks.get("4_convergence_risk_screen") or {}
    for name in screen.get("failed", ()):
        metric = screen["metrics"].get(name) or {}
        add(name, metric.get("limits"), off=metric.get("off"), on=metric.get("on"))
    if "6_e2e_no_regression" in failed:
        check = checks["6_e2e_no_regression"]
        add(
            "E2E tok/GPU/s",
            check.get("limits"),
            off=check.get("off"),
            on=check.get("on"),
            delta_pct=check.get("delta_pct"),
        )
    if "7_rollout_peak_hbm" in failed:
        check = checks["7_rollout_peak_hbm"]
        add(
            f"rollout HBM ({check.get('stat')})",
            check.get("limits"),
            off=check.get("off"),
            on=check.get("on"),
        )
    if "11_final_eval" in failed:
        check = checks["11_final_eval"]
        accuracy = {arm: (scored or {}).get("accuracy") for arm, scored in (check.get("arms") or {}).items()}
        add(
            "eval after the last step", f"on - off >= -{check.get('delta')}", **accuracy, why=check.get("why")
        )
    if "12_tail_window" in failed:
        check = checks["12_tail_window"]
        for name in check.get("failed", ()):
            metric = check["metrics"][name]
            add(
                f"{name} of the last steps",
                metric.get("limits"),
                off=metric.get("off_mean"),
                on=metric.get("on_mean"),
            )
    return found


def fingerprint(stages: dict, served: dict, table: dict) -> dict:
    """What failed, in the terms triage.py ranks commits by."""
    sweep, e2e = stages["sweep"], stages["e2e"]
    failed = {name for name in ("sweep", "e2e") if stages[name]["state"] != PASS}
    checks, metrics, weights, hooks, provider = [], [], [], [], []
    if "sweep" in failed:
        board = sweep.get("board") or {"alerts": [], "problems": [sweep["why"]]}
        checks += [f"sweep:{problem}"[:300] for problem in board["problems"][:6]]
        metrics += [{"leg": "sweep", "metric": f"rollout tok/s at {alert['point']}", "limit": f"-MDE {alert['mde_pct']}%",
                     "by_step": {k: alert[k] for k in ("delta_pct", "ci_hi_pct")}} for alert in board["alerts"]]  # fmt: skip
    if "e2e" in failed and e2e["g3"]:
        checks += [f"e2e:{name}" for name in e2e["g3"]["failed_checks"]]
        metrics += pair_metrics(e2e["g3"])
        weights += [
            check
            for check in checks
            if check in ("e2e:3_weight_epochs_and_no_traceback", "e2e:9_weight_update_equal")
        ]
    for error in served["startup_guard"]["errors"]:
        kind = provider if "AITER PROVIDER" in error else weights if "weight epochs" in error else hooks
        kind.append(f"e2e: {error}"[:400])
    if served["state"] in ("NO_TARGET_SERVED", "UNREGISTERED_SERVED", "NOTHING_QUALIFIED"):
        failed.add("e2e")
    ops = served["expected_ops"]
    lines = [
        {"contract": c["contract"], "kernel_refs": c["kernels"]}
        for c in table["contracts"]
        if c["served_points"]
    ]
    routes: dict[str, set] = {}
    for route in table["routes"]:
        routes.setdefault(route["target"], set()).add(f"{route['result']}:{route['reason']}")
    return {
        "failed_legs": sorted(failed),
        "failed_stages": sorted(failed),
        "failed_checks": sorted(checks),
        "hook_errors": hooks,
        "provider_errors": provider,
        "expected_ops_errors": [f"e2e: {problem}"[:400] for problem in ops.get("problems") or filter(None, [ops.get("problem")])],
        "weight_update_errors": weights,
        "metrics_out_of_line": metrics,
        "served": lines,
        "served_by_failed_legs": lines if failed else [],
        "fallback": [{"contract": c["contract"], "reasons": c["reasons"]} for c in table["contracts"] if c["fallback_points"]],
        "routes": {target: sorted(outcomes) for target, outcomes in sorted(routes.items())},
    }  # fmt: skip


def decide(stages: dict, served: dict, stages_wanted: list[str]) -> tuple[str, list[str]]:
    """The run's verdict and why: the first of INVALID_NO_TARGET_SERVED, FAIL, INCOMPLETE that applies, else PASS."""
    if served["state"] == "NO_TARGET_SERVED":
        return INVALID_NO_TARGET, [f"the AKLR-on arm's schedulers served none of the {served['qualified']} registered "
                                   "operators the checkout qualifies: the arm ran no AKLR kernel that was expected"]  # fmt: skip
    gating = [name for name in stages_wanted if name != "evidence"]
    failed = [f"{name}: {stages[name]['why']}" for name in gating if stages[name]["state"] == FAIL]
    if served["state"] in ("NOTHING_QUALIFIED", "UNREGISTERED_SERVED"):
        failed.append(f"expected operators: {served['state']} ({served['expected_ops']['problems'][:2]})")
    if not served["startup_guard"]["pass"]:
        failed.append(
            f"engine guard (startup, weight epochs, routing replay): {served['startup_guard']['errors'][:2]}"
        )
    if failed:
        return FAIL, failed
    unfinished = [f"{name}: {stages[name]['why']}" for name in gating if stages[name]["state"] != PASS]
    if served["state"] == "NOT_JUDGED":
        unfinished.append(f"expected operators: NOT_JUDGED: {served['expected_ops']['problem']}")
    return (INCOMPLETE, unfinished) if unfinished else (PASS, [])


def gain_card_blocked_because(verdict: str, served: dict, publish: bool) -> str | None:
    """Why a run is not published as "AKLR on against off" (None: it may be). A red run may: it is shown red."""
    if not publish:
        return "a re-test of one commit (or a run on schemas that are not committed) is never published"
    if verdict == INVALID_NO_TARGET:
        return INVALID_NO_TARGET
    if served["state"] == "NOT_JUDGED":
        return "NOT_JUDGED: what the timed AKLR-on arm served is not known"
    return None


def write_triage(summary: dict, args: argparse.Namespace, out: Path) -> None:
    """The ticket of a run that is not PASS: what failed, and the commits since the last green run ranked against it."""
    git, commits, last_green, basis = triage.Git(args.aklr_root), None, args.last_green, None
    try:
        if not last_green:
            last_green = git.day_before(args.aklr_sha)
            basis = "no green run on record: the 24 hours before the failed commit"
        if not last_green:
            raise ValueError("no green run is on record, and the history does not go back a day")
        commits = git.commits(last_green, args.aklr_sha)
    except ValueError as error:  # the ticket still says what failed
        git, basis = None, f"no commit was ranked: {error}"
    result = triage.triage(summary, commits or [], git=git, last_green=last_green or "", failed=args.aklr_sha)
    ticket = result.pop("ticket_md") + (f"\n> Range: {basis}\n" if basis else "")
    write_json(out / "triage.json", {**result, "commits_listed": commits is not None, "range_basis": basis})
    (out / "triage_ticket.md").write_text(ticket)


# ------------------------------------------------------------------ the two commands


def stop_is_recorded() -> dict:
    """From here on SIGTERM (the job's limit, a cancellation) ends the arm in flight and not this process, which has a
    minute left to judge and write what there is (pod_setup.sh rl_run). The dict says so once it came."""
    termination: dict = {}

    def told_to_stop(number, _frame) -> None:
        termination.update(signal=number, at=utc_now(), source="this process was sent SIGTERM")

    signal.signal(signal.SIGTERM, told_to_stop)
    return termination


def plan_of(args: argparse.Namespace, *, track: str, said: dict) -> dict:
    """The plan a run was started from, held to the run; empty without --plan. A plan of another group, or made of other
    inputs, is refused: published under its key, the run would make a later plan skip what was never measured."""
    if not args.plan:
        return {}
    plan = read_json(args.plan)
    expected = {"track": track, "model_id": args.model_id, "miles_image_digest": args.image_digest,
                "aiter_mode": args.aiter_mode, "aiter_sha": args.aiter_sha, **said}  # fmt: skip
    planned = {**plan, **plan["run_key_parts"]}
    problems = [f"{name}: the plan has {planned[name]!r}, this run {value!r}" for name, value in expected.items() if planned[name] != value]  # fmt: skip
    if problems:
        raise ConfigError("--plan is not this run's: " + "; ".join(problems))
    return plan


def context(args: argparse.Namespace, group: dict, *, seed: int, kind: str) -> dict:
    """What the stages of a job share."""
    return {
        "out": args.out,
        "local": args.local,
        "model_name": group["name"],
        "model_path": str(Path(args.local) / group["name"]),
        "miles_model_key": group["miles_model_key"],
        "max_response_len": group["max_response_len"],
        "seed": seed,
        "rollout_seed": group["rollout_seed"],
        "eval_dir": args.eval_dir,
        "site": args.site,
        "aiter_jit_dir": args.aiter_jit_dir,
        "aiter_mode": args.aiter_mode,
        "aiter_sha": args.aiter_sha,
        "aklr_root": args.aklr_root,
        "aklr_sha": args.aklr_sha,
        "measured_dir": args.measured_dir,
        "node": args.node,
        "image": args.image,
        "same_node_group": f"{kind}_{args.node}_{args.stamp}",
        "cwd": args.cwd,
    }


def provenance(args: argparse.Namespace, group: dict, plan: dict, seed: int) -> dict:
    """What a run was made of and where, for its summary. report.py finds the files it names under a copy of `out_dir`
    and takes the places out of what it publishes."""
    return {
        "run_key": plan.get("run_key"), "model_id": args.model_id, "model": group["name"], "seed": seed,
        "aklr_sha": args.aklr_sha, "bench_sha": args.bench_sha, "image": args.image, "image_digest": args.image_digest,
        "aiter_mode": args.aiter_mode, "aiter_sha": args.aiter_sha, "node": args.node,
        "config": args.config, "config_sha256": hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
        "out_dir": str(Path(args.out).resolve()), "local_dir": str(Path(args.local).resolve()), "aklr_root": args.aklr_root,
    }  # fmt: skip


def run(args: argparse.Namespace) -> int:
    group = group_of(load_config(args.config), args.model_id)
    recipe, stages_wanted = group["track_b"], args.stages.split(",")
    plan = plan_of(args, track="track_b", said={"aklr_sha": args.aklr_sha})
    seed = plan["run_key_parts"]["seed"] if plan else group["seed"]
    ctx = {**context(args, group, seed=seed, kind="track_b"), "eval_before_train": args.eval_before_train}
    check_eval_sets(ctx, recipe["e2e"]["eval"])
    out, started = Path(args.out), time.time()
    out.mkdir(parents=True, exist_ok=True)
    # a run that serves schemas nobody committed, or that is not the recipe's daily run, is a re-test
    publish = not (args.no_publish or args.measured_dir or args.eval_before_train)
    stages: dict[str, dict] = {}
    windows: dict[str, list[int]] = {}
    summary = {
        "track": "B", "run_id": f"{args.stamp}_track_b_{args.model_id}", "verdict": "RUNNING", "started": utc_now(),
        **provenance(args, group, plan, seed), "target": group["target"], "topology": group["topology"], "publish": publish,
        "measured_dir": args.measured_dir, "schemas": "AKLR_MEASURED_DIR" if args.measured_dir else "committed",
        "gpu_layout": f"sweep on {CARDS} cards, then Fully-Async 4+4 on {CARDS}", "stages": stages, "windows": windows,
    }  # fmt: skip
    summary_path = write_json(out / "track_b_summary.json", summary)
    termination = stop_is_recorded()

    def ended(name: str, since: float) -> None:
        windows[name] = [int(since), int(time.time())]
        write_json(summary_path, summary)
        note(f"{name}: {stages[name]['state']} ({stages[name]['why']})")

    since = time.time()
    note(f"sweep: a round on each of {CARDS} cards")
    stages["sweep"] = sweep_stage(run_sweep(ctx), REPO / recipe["sweep"]["calibration"], out / "sweep",
                                  min_rounds=recipe["sweep"]["min_rounds"])  # fmt: skip
    ended("sweep", since)

    since = time.time()
    note(f"e2e: Fully-Async 4+4, {recipe['e2e']['steps']} steps an arm, AKLR off then on")
    arms = run_pair(ctx, recipe["e2e"])
    windows.update(
        {f"e2e_{arm}": [arms[arm]["window"][k] for k in ("start_epoch", "end_epoch")] for arm in arms}
    )
    # a sweep that is no measurement is not handed to G3 as a ruler
    valid = stages["sweep"].get("board", {}).get("state") not in (None, "INVALID")
    pair = judge_pair(ctx, recipe["e2e"], arms, stamp=args.stamp,
                      sweep_verdict_path=stages["sweep"]["verdict_file"] if valid else None)  # fmt: skip
    stages["e2e"] = e2e_stage(pair, termination)
    on_log = read_log(arms["on"]["log"])
    registered = recipe["expect_served"].get(args.aiter_mode)
    # an arm that a signal ended did not live to make all its weight epochs: that is not held against the engines
    served = judge_served(on_log, on_log, registered, ctx, r3=True,
                          weight_epochs=None if killed_arms(arms) else recipe["e2e"]["steps"] + 1)  # fmt: skip
    served.update(guard_judged_on=ON_ARM, operators_judged_on=ON_ARM)
    table, table_b, evidence_served = {**table_a(on_log), "from": ON_ARM}, None, None
    ended("e2e", since)

    if "evidence" in stages_wanted:
        since = time.time()
        note("evidence: a short AKLR-on run traced in full, with a Kineto window")
        stages["evidence"], table_b = run_evidence(ctx, recipe)
        ended("evidence", since)
        log = read_log(stages["evidence"]["arm"]["log"])
        full = table_a(log)
        if full["ops"]:
            table = {**full, "from": EVIDENCE_RUN}
        judged = judge_served(log, log, registered, ctx)
        evidence_served = {k: judged[k] for k in ("state", "registered", "qualified", "served_by_some_scheduler",
                                                  "served_by_every_scheduler")}  # fmt: skip

    verdict, reasons = decide(stages, served, stages_wanted)
    blocked = gain_card_blocked_because(verdict, served, publish)
    util = gpu_util(args.gpu_util_log, windows)
    summary.update(
        verdict=verdict, reasons=reasons, ended=utc_now(), wall_s=round(time.time() - started, 1),
        publishable=blocked is None, gain_card_blocked=publish and blocked is not None, gain_card_blocked_because=blocked,
        alerts=stages["sweep"].get("board", {}).get("alerts", []), served=served, evidence_served=evidence_served,
        table_a=table, table_b=table_b, gpu_util=util, fingerprint=fingerprint(stages, served, table),
    )  # fmt: skip
    write_json(summary_path, summary)
    if verdict != PASS:
        write_triage(summary, args, out)
    print(json.dumps({"track_b": verdict, "reasons": reasons, "expected_operators": served["state"],
                      "gpu_util_pct": util.get("mean_pct_so_far"), "summary": str(summary_path)}))  # fmt: skip
    return EXIT[verdict]


def convergence(args: argparse.Namespace) -> int:
    """One long run with the fixed eval before training and every `eval.interval` steps, and the record of it that
    convergence_verdict.py judges."""
    group = group_of(load_config(args.config), args.model_id)
    recipe, enable = group["convergence"], args.arm == "on"
    # an AKLR-off run's key holds no commit
    said = {"arm": args.arm, "seed": args.seed} | ({"aklr_sha": args.aklr_sha} if enable else {})
    plan = plan_of(args, track="convergence", said=said)
    ctx = context(args, group, seed=args.seed, kind="l4")
    check_eval_sets(ctx, recipe["eval"])
    out, steps = Path(args.out), recipe["steps"]
    name = f"l4_aklr_{args.arm}_seed{args.seed}"
    run_id = f"{args.stamp}_l4_long{steps}_async_4p4_aklr_{args.arm}_seed{args.seed}"
    info, extra = fixed_eval(
        ctx, recipe["eval"], out, name, interval=recipe["eval"]["interval"], before_training=True
    )
    stop_is_recorded()
    note(f"{name}: {steps} steps, eval every {info['interval']} on {info['problems']} problems")
    arm = run_arm(ctx, runner_env(ctx, name=name, enable=enable, steps=steps, extra=extra))
    parse_rc = export_run(ctx, arm, run_id=run_id, phase="l4_convergence", skip=recipe["skip_first"], enable=enable, out=out / "l4",
                          title=f"L4 Fully-Async 4+4, AKLR {args.arm} ({steps} steps, seed {args.seed})",
                          notes=f"L4 convergence run, fixed eval {info['manifest']} every {info['interval']} steps; "
                                f"aiter mode {args.aiter_mode}.")  # fmt: skip
    record = {
        "run_id": run_id, "arm": args.arm, "steps_wanted": steps, **provenance(args, group, plan, args.seed),
        "aklr_sha": args.aklr_sha if enable else None,
        # what a golden baseline's band is of (convergence_verdict.py BAND_INPUTS), by content
        "inputs": {
            "model_weights_rev": group["weights"]["revision"],
            "dataset_sha256": group["dataset"]["sha256"],
            "miles_recipe_sha256": hashlib.sha256((REPO / group["recipe"]).read_bytes()).hexdigest(),
            **{k: arm["data_order"]["effective"][k] for k in ("rollout_shuffle", "rollout_seed")},
        },
        "rc": arm["rc"], "parse_rc": parse_rc, "wall_s": arm["wall_s"], "window": arm["window"], "log": arm["log"],
        "eval": {**info, "scores": eval_summary(info["scores_file"])}, "run_json": str(out / "l4" / f"{run_id}.json"),
        # counted on the whole log here: what goes back from the node is its tail
        "log_scan": convergence_verdict.scan_log(read_log(arm["log"])),
        "gpu_util": gpu_util(args.gpu_util_log, {"run": [arm["window"][k] for k in ("start_epoch", "end_epoch")]}),
        "ended": utc_now(),
    }  # fmt: skip
    write_json(out / "l4" / "convergence_run.json", record)
    print(
        json.dumps(
            {"convergence_run": run_id, "rc": arm["rc"], "parse_rc": parse_rc, "wall_s": arm["wall_s"]}
        )
    )
    return 0 if arm["rc"] == 0 and parse_rc == 0 else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    daily = commands.add_parser("run", help="the daily job")
    long_run = commands.add_parser("convergence", help="one long run with the fixed eval")
    for sub in (daily, long_run):
        sub.add_argument("--config", default=str(REPO / "recipes" / "rl_e2e.yaml"))
        sub.add_argument("--plan", help="plan.py's plan.json of this group: its run key goes into the result")
        sub.add_argument("--model-id", required=True, help="a model of the config")
        sub.add_argument("--out", required=True, help="the results: a fresh directory")
        sub.add_argument("--local", required=True, help="the node-local root: weights, datasets, scratch")
        sub.add_argument("--eval-dir", required=True, help="the fixed eval sets' files (eval_sets.py)")
        sub.add_argument("--aklr-root", required=True, help="the AKLR checkout under test")
        sub.add_argument("--aklr-sha", required=True, help="its commit")
        sub.add_argument("--measured-dir", default="", help="AKLR_MEASURED_DIR of the AKLR-on arms: a validation run's "
                         "schemas, for a commit whose kernels carry no measurement (default: the committed ones)")  # fmt: skip
        sub.add_argument("--aiter-mode", required=True, choices=("image", "stack"))
        sub.add_argument("--aiter-sha", help="the AITER commit the engines run")
        sub.add_argument("--site", help="the stack AITER's site directory, on the PYTHONPATH of both arms")
        sub.add_argument("--aiter-jit-dir", help="the stack AITER's JIT directory")
        sub.add_argument("--image")
        sub.add_argument("--image-digest")
        sub.add_argument("--bench-sha", help="this repository's commit")
        sub.add_argument("--node", default="mi355x-node", help="a name for the node")
        sub.add_argument("--gpu-util-log", help="gpu_util_log.sh's log of the job")
        sub.add_argument("--cwd", help="where the Miles runner starts")
        sub.add_argument(
            "--stamp", default=time.strftime("%Y%m%d", time.gmtime()), help="the run ids' prefix"
        )
    daily.add_argument("--stages", default="sweep,e2e", choices=("sweep,e2e", "sweep,e2e,evidence"))
    daily.add_argument(
        "--last-green", help="the commit of the last green run: where the ticket's range starts"
    )
    daily.add_argument("--no-publish", action="store_true", help="a re-test of one commit: never published")
    daily.add_argument("--eval-before-train", action="store_true", help="evaluate each arm before training too: a "
                       "diagnosis, never published")  # fmt: skip
    long_run.add_argument("--arm", required=True, choices=("off", "on"))
    long_run.add_argument("--seed", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        return run(args) if args.command == "run" else convergence(args)
    except (ValueError, OSError) as error:
        print(f"run_track_b: {type(error).__name__}: {error}", file=sys.stderr)
        return 64


if __name__ == "__main__":
    sys.exit(main())
