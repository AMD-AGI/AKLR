#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""The daily job on one 8-GPU node, inside the Miles image, as root.

    run_daily.py --plan <plan.json> --out <results> --local <node-local root> --aklr-root <AKLR under test>
                 --site <the stack AITER's tree> --aiter-jit-dir <its built modules> ...

What it runs is the plan's (plan.py). The weights and the data are on the node's own disk: <local>/<model name>,
<local>/datasets. Two stages:

    sweep      the calibrated rollout sweep, one round (an AKLR-off and an AKLR-on server, one after the other) on each
               card at once, judged by gates/sweep_verdict.py. A regression at any point turns the run red
    e2e        the Fully-Async 4+4 pair, AKLR off then on, judged by gates/pair_verdict.py

What the AKLR-on arm served is judged on its own op-level trace. The exit code is the verdict in
<out>/daily_summary.json (EXIT):

    PASS                       both stages hold
    FAIL                       a stage failed, the AKLR-on arm served what the recipe does not register, or the
                               checkout qualifies none of what it registers
    INVALID_NO_TARGET_SERVED   the AKLR-on arm served none of what the recipe registers: it is no AKLR arm
    INCOMPLETE                 nothing failed, and the pair was cut short, has too few steady steps or was not judged
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import yaml

REPO = Path(__file__).resolve().parent
if str(REPO.parent) not in sys.path:  # started by its path, as in a pod
    sys.path.insert(0, str(REPO.parent))
from utils.files import read_json, utc_now, write_json
from utils.gh import ConfigError
from utils.server import stop

from rl_e2e import triage
from rl_e2e.gates import engine_log, miles_log, pair_verdict, sweep_verdict

PASS, FAIL, INVALID_NO_TARGET, INCOMPLETE = "PASS", "FAIL", "INVALID_NO_TARGET_SERVED", "INCOMPLETE"
EXIT = {PASS: 0, FAIL: 1, INCOMPLETE: 3, INVALID_NO_TARGET: 5}
CARDS = 8
PORT_BASE = 31000
SWEEP_TIMEOUT_S = 3000.0
MILES_RUNNER = REPO / "runners" / "run_miles_grpo.sh"
ANSI = re.compile(r"\x1b\[[0-9;]*m")
# what a scheduler or an operator sends to end a job
CANCEL_SIGNALS = (signal.SIGHUP, signal.SIGINT, signal.SIGKILL, signal.SIGTERM)


def note(text: str) -> None:
    print(f"=== [daily] {text} ({utc_now()}) ===", flush=True)


def read_log(path: Path) -> str:
    """A run's log without its colors; empty where the runner ended before it made one."""
    return ANSI.sub("", path.read_text(errors="replace")) if path.is_file() else ""


# ------------------------------------------------------------------ the sweep, a round a card


def sweep_command(job: SimpleNamespace, card: int, work: Path, raw: Path) -> list[str]:
    """The sweep runner on one card: its own round, port and work directory. The order of a round's two arms follows
    from its index, so it alternates from card to card."""
    on_arm = f"on:on,aklr_src={job.aklr_root}"
    if job.measured_dir:
        on_arm += f",measured_dir={job.measured_dir}"
    flags = {
        "--model-path": job.local / job.recipe["name"],
        "--work-dir": work,
        "--out": raw,
        "--rounds": 1,
        "--first-round": card,
        "--gpu": card,
        "--port": PORT_BASE + card,
        "--site": job.site,
    }
    command = [sys.executable, REPO / "runners" / "rollout_sweep.py", "--arm=off:off", f"--arm={on_arm}"]
    return [str(part) for part in (*command, *itertools.chain(*flags.items()))]


def run_sweep(job: SimpleNamespace) -> dict | None:
    """The cards' rounds, run at once, as one measurement of a round a card; None where no card left one."""
    out, started, running = job.out / "sweep", time.time(), []
    out.mkdir()
    raws = [out / f"gpu{card}.json" for card in range(CARDS)]
    for card, raw in enumerate(raws):
        work = job.local / "daily_work" / f"sweep_gpu{card}"
        # a copy a card, or the cards' builds collide
        shutil.copytree(job.aiter_jit_dir, work / "aiter_jit", symlinks=True)
        command = sweep_command(job, card, work, raw)
        with open(out / f"gpu{card}.log", "w") as log:
            print("CMD:", shlex.join(command), file=log, flush=True)
            env = {**os.environ, "AITER_JIT_DIR": str(work / "aiter_jit")}
            running.append(
                subprocess.Popen(
                    command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
                )
            )
    for card, process in enumerate(running):
        try:
            process.wait(timeout=max(started + SWEEP_TIMEOUT_S - time.time(), 1))
        except subprocess.TimeoutExpired:
            note(f"sweep: card {card} did not end within {SWEEP_TIMEOUT_S:.0f} s")
            stop(process)
    parts = [read_json(raw) for raw in raws if raw.is_file()]
    return {**sweep_verdict.merged(parts), "asked": list(range(CARDS))} if parts else None


def sweep_stage(raw: dict | None, calibration: dict, min_rounds: int) -> dict:
    """The sweep, judged: {state, why, verdict}."""
    verdict = {"state": sweep_verdict.INVALID, "problems": ["no card wrote a raw file"], "points": {}}
    if raw is not None:
        verdict = sweep_verdict.judge(raw, calibration, min_rounds=min_rounds)
    points: dict[str, list[str]] = {}
    for name, point in verdict["points"].items():
        points.setdefault(point["state"], []).append(name)
    why = f"the sweep is not a valid measurement: {verdict['problems'][:3]}"
    if points:
        why = "; ".join(f"{state} at {', '.join(names)}" for state, names in sorted(points.items()))
    failed = verdict["state"] in (sweep_verdict.INVALID, sweep_verdict.REGRESSION)
    return {"state": FAIL if failed else PASS, "why": why, "verdict": verdict}


# ------------------------------------------------------------------ the Fully-Async pair


def runner_env(job: SimpleNamespace, name: str, enable: bool, eval_config: Path) -> dict[str, str]:
    """What runners/run_miles_grpo.sh is told of one run. What steers AKLR is told to an AKLR-on run alone."""
    recipe, steps = job.recipe, job.recipe["daily"]["e2e"]["steps"]
    miles_args = recipe["miles_args"] | {
        "--num-rollout": steps,
        "--eval-interval": steps,
        "--eval-config": eval_config,
        "--custom-eval-rollout-log-function-path": "eval_scores_hook.log_eval_scores",
        "--check-weight-update-equal": True,
    }
    if not job.eval_before_train:
        miles_args["--skip-eval-before-train"] = True
    env = {
        "BENCH_ROOT": REPO,
        "LOCAL_ROOT": job.local,
        "RUN_LOG_DIR": job.out,
        "RUN_NAME": name,
        "MODEL_NAME": recipe["name"],
        "MILES_MODEL_KEY": recipe["miles_model_key"],
        "AKLR_ENABLE": int(enable),
        "AITER_JIT_DIR": job.aiter_jit_dir,
        "PYTHONPATH": os.pathsep.join(filter(None, [job.site, os.environ.get("PYTHONPATH")])),
        "EXTRA_PYTHONPATH": os.pathsep.join([job.site, str(REPO / "runners")]),
        "MILES_ARGS": " ".join(k if v is True else f"{k} {v}" for k, v in miles_args.items()),
        "RL_EVAL_SCORES_FILE": job.out / f"eval_scores_{name}.jsonl",
    }
    if enable:
        env |= {"AKLR_SRC": job.aklr_root, "AKLR_TRACE": "op", "AKLR_AITER_PLUGIN": "1"}
        if job.measured_dir:
            env["AKLR_MEASURED_DIR"] = job.measured_dir
    return {variable: str(value) for variable, value in env.items()}


def write_eval_config(job: SimpleNamespace) -> Path:
    """The fixed eval as Miles reads it."""
    recipe = job.recipe["daily"]["e2e"]["eval"]
    manifest = read_json(REPO / recipe["set"])
    data = str(job.local / "datasets" / "eval" / manifest["file"])
    dataset = {"name": manifest["name"], "path": data, "rm_type": recipe["rm_type"]}
    path = job.out / "eval_config.yaml"
    path.write_text(yaml.safe_dump({"eval": {"defaults": recipe["defaults"], "datasets": [dataset]}}))
    return path


def run_arm(job: SimpleNamespace, name: str, enable: bool, eval_config: Path) -> int:
    """One Miles run to its end: its exit code."""
    inherited = {k: v for k, v in os.environ.items() if not k.startswith("AKLR_")}
    env = {**inherited, **runner_env(job, name, enable, eval_config)}
    with open(job.out / f"runner_{name}.out", "w") as out:
        return subprocess.run(
            ["bash", MILES_RUNNER], env=env, stdout=out, stderr=subprocess.STDOUT
        ).returncode


def arm_of(out: Path, name: str, code: int) -> dict:
    """What pair_verdict.judge takes of a run, from the files it left."""
    log, memory = read_log(out / f"{name}.log"), None
    windows, samples = out / "run_windows.jsonl", out / "mem_monitor_job.csv"
    if windows.is_file() and samples.is_file():
        spans = {row["run_name"]: row for row in map(json.loads, windows.read_text().splitlines())}
        if span := spans.get(name):  # a run that was killed wrote none
            memory = miles_log.rollout_memory(samples, span["start_epoch"], span["end_epoch"])
    steps, scores = miles_log.read_steps(log), out / f"eval_scores_{name}.jsonl"
    return {"rc": code, "log": log, "steps": steps, "memory_gib": memory, "scores_file": scores}


def run_pair(job: SimpleNamespace, told_to_stop: threading.Event) -> dict[str, dict]:
    """AKLR off, then on, started alike: what differs between the arms is AKLR. The second is not started once the job
    was told to stop."""
    codes, eval_config = {}, write_eval_config(job)
    for arm in ("off", "on"):
        if not told_to_stop.is_set():
            codes[arm] = run_arm(job, f"aklr_{arm}", arm == "on", eval_config)
    return {arm: arm_of(job.out, f"aklr_{arm}", code) for arm, code in codes.items()}


def ended_by(code: int) -> int | None:
    """The signal that ended a run: a negative exit code, or 128 + the signal as a shell gives it."""
    return -code if code < 0 else code - 128 if 128 < code < 160 else None


def e2e_stage(arms: dict[str, dict], recipe: dict, *, told_to_stop: bool) -> dict:
    """The pair, judged: {state, why, verdict}, the verdict None without a second arm. A pair with an arm that a signal
    ended was cut short (INCOMPLETE) only where this process was told to stop too: a crash, or a kill nobody accounts
    for (the kernel's out-of-memory killer sends one as well), is the run's own failure."""
    if len(arms) < 2:
        why = "the job was told to stop before the AKLR-on arm was started"
        return {"state": INCOMPLETE, "why": why, "verdict": None}
    eval_problems = len(read_json(REPO / recipe["eval"]["set"])["ids"])
    verdict = pair_verdict.judge(arms, recipe, eval_problems=eval_problems)
    signals = {arm: number for arm, run in arms.items() if (number := ended_by(run["rc"])) is not None}
    state = FAIL
    if signals:
        why = "; ".join(f"the AKLR-{arm} arm was ended by signal {number}" for arm, number in signals.items())
        if told_to_stop and all(number in CANCEL_SIGNALS for number in signals.values()):
            state, why = INCOMPLETE, f"{why}: the job was told to stop"
    elif verdict["state"] == pair_verdict.PASS:
        state, why = PASS, "the pair holds"
    elif verdict["state"] == pair_verdict.INSUFFICIENT:
        state, why = INCOMPLETE, "too few steady steps in common"
    else:
        failed = []
        for name in verdict["failed_checks"]:
            problems = verdict["checks"][name].get("problems")
            failed.append(name.replace("_", " ") + (f" ({problems[0]})" if problems else ""))
        why = f"the pair failed: {', '.join(failed)}"
    return {"state": state, "why": why, "verdict": verdict}


# ------------------------------------------------------------------ the verdict


def dispatched(schedulers: dict[int, dict]) -> tuple[list[dict], list[dict]]:
    """What AKLR's dispatch decided in the engines' schedulers: every distinct call, with how many schedulers logged
    it, and by contract the points served and not, the kernels, and why not. Not how often a kernel ran."""
    calls: dict[tuple, int] = {}
    for scheduler in schedulers.values():
        for call in set(scheduler["ops"]):
            calls[call] = calls.get(call, 0) + 1
    names = ("contract", "scenario", "point", "result", "kernel", "reason")
    rows = [{**dict(zip(names, call)), "schedulers": count} for call, count in sorted(calls.items())]
    contracts = []
    for contract in sorted({row["contract"] for row in rows}):
        served = [row for row in rows if row["contract"] == contract and row["result"] == "served"]
        fallback = [row for row in rows if row["contract"] == contract and row["result"] != "served"]
        contracts.append(
            {
                "contract": contract,
                "served_points": len(served),
                "fallback_points": len(fallback),
                "kernels": sorted({row["kernel"] for row in served}),
                "reasons": sorted({row["reason"] for row in fallback}),
            }
        )
    return rows, contracts


def mean_gpu_use(log: Path) -> float | None:
    """The mean of gpu_util_log.sh's minute lines (`<epoch> <mean %> <card %> ...`)."""
    lines = log.read_text().splitlines() if log.is_file() else []
    minutes = [float(line.split()[1]) for line in lines if re.match(r"\d+ [\d.]+ [\d.]", line)]
    return round(sum(minutes) / len(minutes), 1) if minutes else None


def decide(stages: dict, served: dict) -> tuple[str, list[str]]:
    """The run's verdict and why: the first of INVALID_NO_TARGET_SERVED, FAIL, INCOMPLETE that applies, else PASS."""
    operators = f"expected operators: {served['state']}: {'; '.join(served['problems'][:2])}"
    if served["state"] == "NO_TARGET_SERVED":
        return INVALID_NO_TARGET, [operators]
    failed = [f"{name}: {stage['why']}" for name, stage in stages.items() if stage["state"] == FAIL]
    if served["state"] in ("NOTHING_QUALIFIED", "UNREGISTERED_SERVED"):
        failed.append(operators)
    if failed:
        return FAIL, failed
    unfinished = [f"{name}: {stage['why']}" for name, stage in stages.items() if stage["state"] != PASS]
    if served["state"] == "NOT_JUDGED":
        unfinished.append(operators)
    return (INCOMPLETE, unfinished) if unfinished else (PASS, [])


# ------------------------------------------------------------------ the job


def job_of(args: argparse.Namespace) -> SimpleNamespace:
    """The arguments with the plan's recipe. A checkout of another commit than the plan's is refused: published under
    its run key, the run would make a later plan skip what was never measured."""
    plan = read_json(args.plan)
    commit = triage.Git(args.aklr_root).run("rev-parse", "HEAD").strip()
    if commit != plan["aklr_sha"]:
        raise ConfigError(f"--plan measures {plan['aklr_sha']}, and --aklr-root is at {commit}")
    return SimpleNamespace(**vars(args) | {"plan": plan}, recipe=plan["recipe"])


def run(job: SimpleNamespace) -> int:
    plan, recipe, started = job.plan, job.recipe["daily"], time.time()
    job.out.mkdir(parents=True, exist_ok=True)
    stages: dict[str, dict] = {}
    summary = {
        "verdict": "RUNNING",
        **{name: plan[name] for name in ("run_key", "model", "target", "aklr_sha", "image", "aiter_sha")},
        "topology": job.recipe["topology"],
        "measured_dir": job.measured_dir,
        "out_dir": str(job.out.resolve()),
        "local_dir": str(job.local.resolve()),
        "aklr_root": job.aklr_root,
        "stages": stages,
    }
    summary_file = write_json(job.out / "daily_summary.json", summary)
    # From here on SIGTERM (the job's limit, a cancellation) ends the arm in flight and not this process, which has a
    # minute left to judge and write what there is (pod_setup.sh rl_run).
    told_to_stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: told_to_stop.set())

    def ended(name: str, stage: dict) -> None:
        stages[name] = stage
        write_json(summary_file, summary)
        note(f"{name}: {stage['state']} ({stage['why']})")

    note(f"sweep: a round on each of {CARDS} cards")
    calibration, min_rounds = job.recipe["sweep_calibration"], recipe["sweep"]["min_rounds"]
    ended("sweep", sweep_stage(run_sweep(job), calibration, min_rounds))
    note(f"e2e: Fully-Async 4+4, {recipe['e2e']['steps']} steps an arm, AKLR off then on")
    arms = run_pair(job, told_to_stop)
    ended("e2e", e2e_stage(arms, recipe["e2e"], told_to_stop=told_to_stop.is_set()))

    schedulers = engine_log.read_schedulers(arms["on"]["log"]) if "on" in arms else {}
    served = engine_log.judge_served(schedulers, plan["model"], Path(job.aklr_root), job.measured_dir)
    calls, contracts = dispatched(schedulers)
    verdict, reasons = decide(stages, served)
    summary.update(
        verdict=verdict,
        reasons=reasons,
        ended=utc_now(),
        wall_s=round(time.time() - started),
        served=served,
        contracts=contracts,
        calls=calls,
        gpu_use_pct=mean_gpu_use(job.out / "gpu_util_job.log"),
    )
    write_json(summary_file, summary)
    if verdict != PASS:
        failure = triage.failure_of(stages, served, contracts)
        text = triage.triage(failure, job.aklr_root, last_green=job.last_green, failed=plan["aklr_sha"])
        (job.out / "triage_ticket.md").write_text(text)
    note(f"{verdict}: {'; '.join(reasons) or 'every check holds'}")
    return EXIT[verdict]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--plan", required=True, type=Path, help="plan.py's plan.json of the group")
    parser.add_argument("--out", required=True, type=Path, help="the results: a fresh directory")
    parser.add_argument(
        "--local", required=True, type=Path, help="the node-local root: weights, datasets, scratch"
    )
    parser.add_argument("--aklr-root", required=True, help="the AKLR checkout under test")
    parser.add_argument(
        "--site", required=True, help="the stack AITER's tree, on the PYTHONPATH of both arms"
    )
    parser.add_argument("--aiter-jit-dir", required=True, help="the stack AITER's JIT directory")
    parser.add_argument(
        "--measured-dir",
        default="",
        help="AKLR_MEASURED_DIR of the AKLR-on arms: a validation run's schemas, for a commit whose kernels carry no "
        "measurement (default: the committed ones)",
    )
    parser.add_argument(
        "--last-green", default="", help="the commit of the last green run: where the ticket's range starts"
    )
    parser.add_argument(
        "--eval-before-train", action="store_true", help="a diagnosis: evaluate each arm before training too"
    )
    args = parser.parse_args(argv)
    try:
        return run(job_of(args))
    except (ValueError, OSError) as error:
        print(f"run_daily: {type(error).__name__}: {error}", file=sys.stderr)
        return 64


if __name__ == "__main__":
    sys.exit(main())
