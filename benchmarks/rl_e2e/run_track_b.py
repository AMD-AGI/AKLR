#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""The daily job: one representative model measured whole on one 8-GPU node, AKLR off against AKLR on, as ONE job
of two stages (a sweep that uses every card, then a 25-step pair); and the long run of the on-demand L4
(`convergence`).

    run_track_b.py run --config recipes/rl_e2e.yaml --model-id qwen35-35b-a3b --out <results> --local <node-local root> \\
        --aklr-root <AKLR checkout> --aklr-sha <commit> --aiter-mode stack --site <stack AITER site> \\
        --eval-dir <the fixed eval's files> [--stages sweep,e2e[,evidence][,aa]]
    run_track_b.py convergence --arm off --seed 1234 ... (the same places)   one long run with the fixed eval
    run_track_b.py aa-compare --raw <A/A raw.json> --calibration recipes/sweep_mde_calibration.yaml --out <json>
    run_track_b.py merge-sweep --out <raw.json> <part.json>...

Inside the Miles image, as root, weights and data on the node's own disk (<local>/<model name>, <local>/datasets).

Stage 1, ruler A (`sweep`): the calibrated rollout sweep (runners/rollout_sweep_abba.py), its rounds spread over
the cards. A round is an (off, on) pair of fresh TP1 servers on one card, one after the other: both arms of a
difference ran on the same card, so a card's own speed cancels. --sweep-gpus 8 runs eight rounds at once, one a
card; 4 runs four on cards 0-3 and leaves 4-7 to --side-cmd (another command); 1 runs the recipe's serial rounds on
one card (a small pod). The order of a round's arms alternates from card to card (round index = card position),
as it alternates from round to round on one card. The parts are merged into one raw file and judged against the
A/A calibration by gates/sweep_verdict.py in its daily reading: every point is GAIN_CONFIRMED, REGRESSION or
INCONCLUSIVE with its 95% interval, a REGRESSION at any point turns the run red, and an INCONCLUSIVE point (the
prefill points of a change to decode) is shown as measured and blocks nothing.

`aa` is the same on AKLR-off arms alone: an out-of-sample A/A run under the daily run's own conditions (the cards
of one node at once). `aa-compare` sets its sigma beside the committed calibration's.

Stage 2, ruler B (`e2e`): Fully-Async 4+4 on all eight cards, 25 steps an arm, AKLR off then on, back to back
(runners/run_miles_grpo.sh), parsed and judged by gates/g3_verdict.py with the rollout memory check on the level
held (--hbm-stat p95). One pass of the pair answers three questions:

  speed        the steps after the cold-start backlog (about 20 in a row), AKLR on against off. No eval runs
               inside the pair: an eval holds the engines and the next step starts late.
  mechanisms   on the pair's own logs, at no cost to a steady step: the timed AKLR-on arm traces at op level
               (AKLR_TRACE=op: `expect_served` and table A are its own), every scheduler's weight epoch rose
               once at the first sync and once a step, Miles's --check-weight-update-equal found no tensor
               unequal after the first sync, and the routing-replay guard holds (no select_experts hooked, no
               whole MoE block served).
  convergence  the fixed eval (MATH-500, 100 problems, greedy) after the LAST step of each arm, compared problem
               by problem, and the mean reward of the last steps: with a tolerance, never step against step.

`evidence` is not part of the daily job (--stages sweep,e2e,evidence asks for it, once a week at most): a short
AKLR-on run traced in full (AKLR_TRACE=all), with one Kineto window on one engine in a steady step
(runners/kineto_window.py): what the GPU really ran (table B). It took 23 min at 41% GPU use on 2026-12-20.

The summary (track_b_summary.json) carries one verdict:

    PASS                       every stage that ran holds
    FAIL                       a stage failed: a sweep point regressed, a sweep or an arm broke, G3 failed
    INVALID_NO_TARGET_SERVED   the AKLR-on arm's schedulers served none of what the recipe registers: the arm is
                               not an AKLR arm, nothing of it is a gain, and no gain card is published
    INCOMPLETE                 nothing failed, and the pair has too few steady steps or a stage did not run

A run that is not PASS writes its fingerprint in the terms rl_e2e/triage.py ranks commits by, and the ticket when
the last green commit and a git checkout are at hand.

A job that was cut short (preempted) is made again with --resume-from <the cut run's results>: a stage that ran
to its end there is taken over with its files (the evidence run, the A/A run, the sweep's rounds: each is whole
in itself, and a sweep's round is a pair on one card whichever node it was), the sweep is judged again on its own
rounds against the calibration of this call, and the pair is always run again whole: its two arms are one node's.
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

# benchmarks/rl_e2e: recipes/, gates/, runners/, profilers/ and site/ are under it
REPO = Path(__file__).resolve().parent
if str(REPO.parent) not in sys.path:  # started by its path, as in a pod: benchmarks/ holds the packages
    sys.path.insert(0, str(REPO.parent))
from rl_e2e.gates import sweep_verdict, verify_target_served
from rl_e2e.gates.gate_common import PLUGIN

SUMMARY_VERSION = 1
PASS, FAIL, INVALID_NO_TARGET, INCOMPLETE = "PASS", "FAIL", "INVALID_NO_TARGET_SERVED", "INCOMPLETE"
STAGES = ("aa", "sweep", "e2e", "evidence")
DAILY_STAGES = (
    "sweep",
    "e2e",
)  # the daily job; `evidence` (a traced run with a Kineto window) only when asked for
SWEEP_GPUS = (1, 4, 8)


class ConfigError(ValueError):
    pass


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def load_config(path: str | Path) -> dict:
    import yaml

    config = yaml.safe_load(Path(path).read_text())
    if (
        not isinstance(config, dict)
        or config.get("schema") != "rl_e2e/1"
        or not isinstance(config.get("models"), dict)
    ):
        raise ConfigError(f"{path}: not an rl_e2e/1 config with models")
    return config


def group_of(config: dict, model_id: str) -> dict:
    group = config["models"].get(model_id)
    if group is None:
        raise ConfigError(f"model {model_id!r} is not in the config ({sorted(config['models'])})")
    if not group.get("enabled"):
        raise ConfigError(f"model {model_id!r} is disabled in the config")
    return {"id": model_id, **group}


def write_json(path: str | Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def read_json(path: str | Path) -> dict | None:
    try:
        value = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


# ------------------------------------------------------------------ stage 1: the sweep, a round a card


def sweep_layout(sweep_gpus: int, gpus: list[int], recipe: dict) -> dict:
    """Which cards run the sweep's rounds and which are left: {cards, rounds_per_card, free}."""
    if sweep_gpus not in SWEEP_GPUS:
        raise ConfigError(f"--sweep-gpus {sweep_gpus}: one of {list(SWEEP_GPUS)}")
    if sweep_gpus > len(gpus):
        raise ConfigError(f"--sweep-gpus {sweep_gpus} on a pod of {len(gpus)} cards")
    cards = gpus[:sweep_gpus]
    per_card = (
        int(recipe.get("rounds_serial", 4)) if sweep_gpus == 1 else int(recipe.get("rounds_per_gpu", 1))
    )
    rounds = per_card * len(cards)
    if rounds < int(recipe.get("min_rounds", 3)):
        raise ConfigError(
            f"{rounds} rounds on {len(cards)} cards: the verdict needs {recipe.get('min_rounds', 3)}"
        )
    return {"cards": cards, "rounds_per_card": per_card, "rounds": rounds, "free": gpus[sweep_gpus:]}


def sweep_commands(kind: str, layout: dict, arms: list[str], compares: list[str], ctx: dict) -> list[dict]:
    """One call of the sweep runner a card: its own rounds, port, work directory, log and JIT directory."""
    out = Path(ctx["out"]) / kind
    commands = []
    for position, gpu in enumerate(layout["cards"]):
        work = Path(ctx["work"]) / f"{kind}_gpu{gpu}"
        cmd = [
            sys.executable, str(REPO / "runners" / "rollout_sweep_abba.py"),
            "--model-path", ctx["model_path"],
            "--work-dir", str(work),
            "--out", str(out / f"part_gpu{gpu}.json"),
            "--log-dir", str(out / f"sweep_logs_gpu{gpu}"),
            *(x for arm in arms for x in ("--arm", arm)),
            *(x for compare in compares for x in ("--compare", compare)),
            "--rounds", str(layout["rounds_per_card"]),
            "--first-round", str(position * layout["rounds_per_card"]),
            "--gpu", str(gpu),
            "--port", str(ctx["port_base"] + gpu),
            *(x for site in ctx["sites"] for x in ("--site", site)),
            "--fingerprint", ctx["fingerprint"],
            "--note", f"Track B {kind}: card {gpu}, {len(layout['cards'])} cards at once",
            *ctx.get("sweep_args", ()),
        ]  # fmt: skip
        env = {"SGLANG_PLUGINS_BASE": ctx["plugins_base"], **ctx.get("env", {})}
        # the stack AITER builds into its JIT directory: a copy a card, or the cards' builds collide
        if ctx.get("aiter_jit_dir"):
            env["AITER_JIT_DIR"] = str(work / "aiter_jit")
        commands.append({"gpu": gpu, "cmd": cmd, "env": env, "log": str(out / f"sweep_gpu{gpu}.log"),
                         "part": str(out / f"part_gpu{gpu}.json"), "work": str(work)})  # fmt: skip
    return commands


def run_parallel(commands: list[dict], *, side: dict | None = None, timeout_s: float) -> dict:
    """Start every command at once (and the side command beside them), wait for all, return their exit codes."""
    started = time.time()
    running = []
    for command in [*commands, side] if side else commands:
        Path(command["log"]).parent.mkdir(parents=True, exist_ok=True)
        log = open(command["log"], "w")
        log.write("CMD: " + " ".join(shlex.quote(c) for c in command["cmd"]) + "\n")
        log.flush()
        process = subprocess.Popen(command["cmd"], env={**os.environ, **command["env"]}, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)  # fmt: skip
        running.append((command, process, log))
    codes, timed_out = {}, []
    for command, process, log in running:
        try:
            rc = process.wait(timeout=max(started + timeout_s - time.time(), 1))
        except subprocess.TimeoutExpired:
            timed_out.append(command.get("gpu", "side"))
            try:
                os.killpg(process.pid, 15)
                rc = process.wait(timeout=90)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    os.killpg(process.pid, 9)
                except OSError:
                    pass
                rc = process.wait()
        log.close()
        codes[str(command.get("gpu", "side"))] = rc
    return {"exit_codes": codes, "timed_out": timed_out, "wall_s": round(time.time() - started, 1),
            "started_epoch": int(started), "ended_epoch": int(time.time())}  # fmt: skip


MERGE_SAME = (
    "tool",
    "raw_version",
    "protocol",
    "corpus_sha256",
    "protocol_id",
    "model",
    "tokenizer",
    "arms",
    "arm_order",
    "arm_identity",
    "fingerprint",
    "comparisons",
)


def merge_sweep_parts(parts: list[dict], gpus: list[int] | None = None, asked: int | None = None) -> dict:
    """The cards' raw files as one: the same measurement on every card, each round once, every round with its card.

    `asked` is how many rounds the run asked for in all (the file says so in its one segment, so that a card
    whose part is missing leaves the file incomplete rather than smaller)."""
    if not parts:
        raise ValueError("no part to merge")
    first = parts[0]
    for key in MERGE_SAME:
        differing = [i for i, part in enumerate(parts) if part.get(key) != first.get(key)]
        if differing:
            raise ValueError(
                f"the parts differ in {key!r} (parts {differing} against part 0): not one measurement"
            )
    rounds, by_round = [], {}
    for index, part in enumerate(parts):
        segments = part.get("segments") or []
        if len(segments) != 1:
            raise ValueError(
                f"part {index} has {len(segments)} segments: a card's part is one call of the runner"
            )
        gpu = segments[0].get("gpu") if gpus is None else gpus[index]
        for this_round in part.get("rounds", ()):
            if this_round["round"] in by_round:
                raise ValueError(
                    f"round {this_round['round']} is in part {by_round[this_round['round']]} and in part {index}"
                )
            by_round[this_round["round"]] = index
            rounds.append({**this_round, "gpu": gpu})
        if part.get("rounds_rerun"):
            raise ValueError(f"part {index} re-ran rounds: a daily run measures each round once")
    rounds.sort(key=lambda r: r["round"])
    seg = [part["segments"][0] for part in parts]
    first_round = min(s["first_round"] for s in seg)
    total = asked if asked is not None else sum(s["rounds"] for s in seg)
    merged = {key: first.get(key) for key in MERGE_SAME}
    merged.update(
        rounds=rounds,
        rounds_rerun=[],
        # one segment: the cards' rounds are one run, measured at once, and no re-test
        segments=[{"first_round": first_round, "rounds": total,
                   "started": min((s.get("started") or "" for s in seg), default=""),
                   "ended": max((s.get("ended") or "" for s in seg), default=""),
                   "gpus": [s.get("gpu") for s in seg], "parallel": len(parts) > 1}],
        note=f"merged from {len(parts)} card(s): " + "; ".join(str(part.get("note", "")) for part in parts[:1]),
        merged_from=len(parts),
    )  # fmt: skip
    return merged


def run_sweep(kind: str, layout: dict, arms: list[str], compares: list[str], ctx: dict, *, side: dict | None = None,
              timeout_s: float = 3600.0) -> dict:  # fmt: skip
    """The rounds of one sweep on their cards, merged. The result names the merged raw file, or why there is none."""
    commands = sweep_commands(kind, layout, arms, compares, ctx)
    for command in commands:
        Path(command["work"]).mkdir(parents=True, exist_ok=True)
        if ctx.get("aiter_jit_dir"):
            target = Path(command["work"]) / "aiter_jit"
            if not target.exists():
                shutil.copytree(ctx["aiter_jit_dir"], target, symlinks=True)
    ran = run_parallel(commands, side=side, timeout_s=timeout_s)
    parts = [read_json(command["part"]) for command in commands]
    result = {"kind": kind, "cards": layout["cards"], "rounds_asked": layout["rounds"], **ran,
              "parts": [command["part"] for command in commands], "raw": None}  # fmt: skip
    present = [(command["gpu"], part) for command, part in zip(commands, parts) if part is not None]
    if not present:
        return {**result, "error": "no card wrote a raw file"}
    try:
        merged = merge_sweep_parts(
            [part for _gpu, part in present], [gpu for gpu, _part in present], asked=layout["rounds"]
        )
    except ValueError as error:
        return {**result, "error": f"the cards' files do not merge: {error}"}
    raw = Path(ctx["out"]) / kind / f"{kind}_raw.json"
    write_json(raw, merged)
    return {**result, "raw": str(raw), "rounds_measured": len(merged["rounds"])}


def board_view(verdict: dict) -> dict:
    """A sweep verdict as the daily board shows it: every point's state with its interval, and what alarms."""
    points, alerts = {}, []
    for comparison in verdict.get("comparisons", ()):
        if comparison["role"] == "aa":
            continue
        for name, point in comparison["points"].items():
            points[name] = {k: point.get(k) for k in ("state", "why", "delta_pct", "ci_lo_pct", "ci_hi_pct", "mde_pct",
                                                      "sd_pair_pct", "sigma_calibrated_pct", "noise_ratio", "rounds_used")}  # fmt: skip
            points[name]["comparison"] = (
                f"{comparison['role']}:{comparison['reference']}:{comparison['candidate']}"
            )
            if point.get("state") == sweep_verdict.REGRESSION:
                alerts.append({"point": name, "delta_pct": point.get("delta_pct"), "ci_hi_pct": point.get("ci_hi_pct"),
                               "mde_pct": point.get("mde_pct")})  # fmt: skip
    states = {p["state"] for p in points.values()}
    if verdict.get("outcome") == "invalid" or sweep_verdict.INVALID in states or not points:
        state = "INVALID"
    elif alerts:
        state = "REGRESSION"
    elif states == {sweep_verdict.GAIN}:
        state = "GAIN_CONFIRMED"
    else:
        state = "INCONCLUSIVE"
    return {
        "state": state,
        "alerts": alerts,
        "gained": sorted(n for n, p in points.items() if p["state"] == sweep_verdict.GAIN),
        "inconclusive": sorted(n for n, p in points.items() if p["state"] == sweep_verdict.INCONCLUSIVE),
        "regressed": sorted(a["point"] for a in alerts),
        "points": points,
        "rounds": verdict.get("rounds"),
        "problems": verdict.get("problems", []),
        # an INCONCLUSIVE point is shown as measured and blocks nothing; a REGRESSION turns the run red; a sweep
        # that is not valid is no measurement and is not shown as one
        "policy": "daily board: REGRESSION at any point alarms; INCONCLUSIVE is shown and does not block",
    }


def aa_compare(raw: dict, committed: dict, *, floor_pct: float | None = None) -> dict:
    """An A/A run's sigma beside a committed calibration's, point by point, and what it says about the calibration.

    The A/A run is judged with the committed calibration too: a point it calls GAIN_CONFIRMED or REGRESSION is a
    false positive of that calibration under this run's conditions. Sigma of n pairs is known within a factor
    (0.53 to 1.48 for 8 pairs, 95%): the committed sigma is `outside` when the new one, as measured, lies beyond
    that band around it."""
    floor = committed["floor_pct"] if floor_pct is None else floor_pct
    new = sweep_verdict.calibrate(raw, floor_pct=floor, min_pairs=min(8, max(len(raw.get("rounds", ())), 2)))
    judged = sweep_verdict.judge(raw, committed, dashboard=True)
    rows, outside = {}, []
    for point in sweep_verdict.point_names(raw):
        old, fresh = committed["points"].get(point), new["points"].get(point, {})
        if old is None or "sigma_pair_pct" not in fresh:
            rows[point] = {
                "committed_sigma_pct": (old or {}).get("sigma_pair_pct"),
                "error": fresh.get("error", "not measured"),
            }
            continue
        n = fresh["n_pairs"]
        # chi-square 95% band of a root mean square of n zero-mean pairs: sqrt(chi2(0.025 / 0.975, n) / n)
        lo, hi = SIGMA_BAND.get(n, (0.5, 1.5))
        ratio = fresh["sigma_pair_pct"] / old["sigma_pair_pct"] if old["sigma_pair_pct"] else None
        rows[point] = {
            "committed_sigma_pct": old["sigma_pair_pct"],
            "committed_n_pairs": old.get("n_pairs"),
            "new_sigma_pct": fresh["sigma_pair_pct"],
            "new_n_pairs": n,
            "ratio_new_over_committed": round(ratio, 3) if ratio is not None else None,
            "band_95": [lo, hi],
            "within_band": ratio is not None and lo <= ratio <= hi,
            "new_bias_pct": fresh["bias_pct"],
            "new_bias_ci95_pct": fresh["bias_ci95_pct"],
            "new_bias_ci_holds_zero": fresh["bias_ci_holds_zero"],
            "new_max_abs_pair_pct": fresh["max_abs_pair_pct"],
            "new_second_minus_first_pct": fresh["second_minus_first_pct"],
            "committed_mde_pct": {str(k): v for k, v in (old.get("mde_pct_by_rounds") or {}).items()},
            "new_mde_pct": {str(k): v for k, v in fresh["mde_pct_by_rounds"].items()},
            "new_paired_diffs_pct": fresh["paired_diffs_pct"],
        }
        if not rows[point]["within_band"]:
            outside.append(point)
    false_positives = judged.get("aa_false_positives", [])
    biased = sorted(p for p, r in rows.items() if r.get("new_bias_ci_holds_zero") is False)
    reasons = []
    if outside:
        reasons.append(f"sigma outside the committed calibration's 95% band at {outside}")
    if false_positives:
        reasons.append(f"{len(false_positives)} false positive(s) under the committed calibration: "
                       f"{[fp['point'] + ' ' + fp['state'] for fp in false_positives]}")  # fmt: skip
    if judged.get("outcome") == "invalid":
        reasons.append(f"the A/A run is not a valid measurement: {judged.get('problems')}")
    return {
        "tool": "aa_compare",
        "protocol_id": raw.get("protocol_id"),
        "committed_protocol_id": committed.get("protocol_id"),
        "same_protocol": raw.get("protocol_id") == committed.get("protocol_id"),
        "rounds": len(raw.get("rounds", ())),
        "points": rows,
        "sigma_outside_band": outside,
        "bias_ci_excludes_zero": biased,
        "false_positives_under_committed": false_positives,
        "aa_outcome_under_committed": judged.get("outcome"),
        "update_recommended": bool(reasons) and judged.get("outcome") != "invalid",
        "reasons": reasons,
        "new_calibration": new,
    }


# sqrt(chi2.ppf([0.025, 0.975], n) / n): the 95% band of sigma_measured / sigma_true for n zero-mean pairs
SIGMA_BAND = {4: (0.348, 1.669), 5: (0.408, 1.602), 6: (0.454, 1.551), 7: (0.491, 1.512), 8: (0.522, 1.480),
              12: (0.606, 1.394), 16: (0.657, 1.342)}  # fmt: skip


# ------------------------------------------------------------------ stage 2: the Fully-Async pair


def runner_env(
    ctx: dict, *, name: str, enable: bool, steps: int, seed: int, trace: str, extra: dict | None = None
) -> dict:
    """The environment of one runners/run_miles_grpo.sh call: one Fully-Async arm."""
    env = {
        "BENCH_ROOT": str(REPO), "LOCAL_ROOT": ctx["local"], "RUN_LOG_DIR": ctx["out"],
        "MODE": "async", "RUN_NAME": name, "AKLR_ENABLE": "1" if enable else "0", "NUM_ROLLOUT": str(steps),
        "ROLLOUT_SHUFFLE": "1" if ctx.get("rollout_shuffle", True) else "0", "ROLLOUT_SEED": str(ctx.get("rollout_seed", 42)),
        "USE_R3": "1", "SEED": str(seed), "AKLR_TRACE": trace, "AKLR_EXPORT": "0",
        "MODEL_NAME": ctx["model_name"], "MILES_MODEL_KEY": ctx["miles_model_key"],
        "MAX_RESP_LEN": str(ctx["max_response_len"]), "AKLR_SRC": ctx["aklr_root"],
        "SGLANG_PLUGINS_BASE": ctx["plugins_base"], "MILES_HARDWARE_PLATFORM": "rocm",
    }  # fmt: skip
    sites = list(ctx["sites"])
    if sites:
        # a stack AITER beside the image's: on the PYTHONPATH of both arms, of the runner and of every Ray process
        env["PYTHONPATH"] = os.pathsep.join([*sites, *filter(None, [os.environ.get("PYTHONPATH", "")])])
        env.update(AITER_USE_SYSTEM_TRITON="1", GPU_ARCHS="gfx950")
    env["EXTRA_PYTHONPATH"] = os.pathsep.join([*sites, *ctx.get("extra_pythonpath", ())])
    if ctx.get("aiter_jit_dir"):
        env["AITER_JIT_DIR"] = ctx["aiter_jit_dir"]
    # what steers AKLR is the AKLR-on arm's alone: the off arm is told nothing of it
    if enable and ctx["aiter_mode"] == "stack":
        env["AKLR_AITER_PLUGIN"] = "1"
    elif enable and ctx["aiter_mode"] == "capture":
        env["AKLR_AITER_PLUGIN"] = "capture"
    if enable and ctx.get("measured_dir"):
        env["AKLR_MEASURED_DIR"] = ctx["measured_dir"]
    env.update(extra or {})
    return env


def run_arm(ctx: dict, env: dict) -> dict:
    """One arm: the runner to its end. Its log is <out>/<RUN_NAME>.log; its window the last line of run_windows.jsonl."""
    name = env["RUN_NAME"]
    windows_file = Path(ctx["out"]) / "run_windows.jsonl"
    try:  # the windows already there are earlier runs': only a line this run adds is its own
        before = len([line for line in windows_file.read_text().splitlines() if line.strip()])
    except OSError:
        before = 0
    started = time.time()
    full = {k: v for k, v in os.environ.items() if not k.startswith("AKLR_")}
    full.update(env)
    if not env.get("EXTRA_PYTHONPATH"):
        full.pop("EXTRA_PYTHONPATH", None)
    with open(Path(ctx["out"]) / f"runner_{name}.out", "w") as out:
        rc = subprocess.run(["bash", ctx.get("runner") or str(REPO / "runners" / "run_miles_grpo.sh")], env=full, stdout=out,
                            stderr=subprocess.STDOUT, cwd=ctx.get("cwd")).returncode  # fmt: skip
    ended = time.time()
    window = None
    try:
        rows = [json.loads(line) for line in windows_file.read_text().splitlines() if line.strip()][before:]
        window = {**[row for row in rows if row["run_name"] == name][-1], "source": "runner"}
    except (OSError, ValueError, IndexError, KeyError):
        pass
    if window is None:
        # a runner that was killed wrote no window: the arm's own start and end as this process saw them. An arm
        # is never given another arm's samples, nor the whole job's
        window = {
            "run_name": name,
            "start_epoch": int(started),
            "end_epoch": int(ended),
            "rc": rc,
            "source": "orchestrator",
        }
    return {"name": name, "rc": rc, "wall_s": round(ended - started, 1), "window": window,
            "started_epoch": int(started), "ended_epoch": int(ended), "log": str(Path(ctx["out"]) / f"{name}.log")}  # fmt: skip


ARG_LINE = {
    name: re.compile(rf"(?<![\w.]){name} \.{{3,}} (\S+)")
    for name in ("rollout_shuffle", "rollout_seed", "seed")
}


def effective_data_order(log_text: str) -> dict:
    """What Miles says it runs with (its own dump of the parsed arguments at the head of the log): whether the
    prompts are shuffled, the seed of that shuffle, the training seed. None where the log does not say."""
    found = {}
    for name, pattern in ARG_LINE.items():
        match = pattern.search(log_text)
        value = match.group(1) if match else None
        found[name] = (
            None
            if value is None
            else value == "True"
            if value in ("True", "False")
            else int(value)
            if value.isdigit()
            else value
        )
    return found


def data_order_of(ctx: dict, arm: dict, seed: int) -> dict:
    """The data order an arm was asked for beside the one Miles took: a request that did not take effect is said."""
    try:
        effective = effective_data_order(Path(arm["log"]).read_text(errors="replace")[:2_000_000])
    except OSError:
        effective = dict.fromkeys(ARG_LINE)
    if ctx.get("data_order_request_not_on_record"):
        # a run read again: what its runner was asked is not in its files (a runner before 2026-12-21 was asked for
        # no shuffle and did not pass that on to Miles); only what Miles took is said
        return {
            "requested": None,
            "effective": effective,
            "match": None,
            "differing": [],
            "note": "the request is not on record; `effective` is what Miles ran with",
        }
    requested = {
        "rollout_shuffle": bool(ctx.get("rollout_shuffle", True)),
        "rollout_seed": int(ctx.get("rollout_seed", 42)),
        "seed": seed,
    }
    differing = sorted(k for k in requested if effective.get(k) is not None and effective[k] != requested[k])
    return {
        "requested": requested,
        "effective": effective,
        "match": not differing and None not in effective.values(),
        "differing": differing,
    }


def export_run(ctx: dict, arm: dict, *, run_id: str, title: str, phase: str, skip: int, seed: int, enable: bool,
               notes: str, out_dir: Path) -> int:  # fmt: skip
    """The arm's log as a run JSON (profilers/parse_baseline_logs.py). Its exit code."""
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{run_id}.json"
    target.unlink(missing_ok=True)  # what an earlier call left under this name is not this arm's result
    cmd = [sys.executable, str(REPO / "profilers" / "parse_baseline_logs.py"), "--log", arm["log"],
           "--skip-first", str(skip), "--mode", "async", "--phase", phase, "--seed", str(seed),
           "--run-id", run_id, "--title", title, "--same-node-group", ctx["same_node_group"],
           "--node-tag", ctx["node"], "--max-response-len", str(ctx["max_response_len"]),
           "--status", "pass" if arm["rc"] == 0 else "fail", "--notes", notes, "--export-run-json", str(target)]  # fmt: skip
    if ctx.get("whitelist_verified"):
        cmd.append("--whitelist-verified")
    for flag, value in (("--image", ctx.get("image")), ("--aiter-commit", ctx.get("aiter_sha"))):
        if value:  # unsaid, the parser's defaults stand: the image the recipe names and its own AITER
            cmd += [flag, value]
    if arm.get("window"):
        cmd += [
            "--start-epoch",
            str(arm["window"]["start_epoch"]),
            "--end-epoch",
            str(arm["window"]["end_epoch"]),
        ]
    mem = sorted(Path(ctx["out"]).glob("mem_monitor_*.csv"), key=lambda p: p.stat().st_mtime)
    if mem and arm.get(
        "window"
    ):  # without the arm's own window its memory is not known: no sample is better than another arm's
        cmd += ["--mem-csv", str(mem[-1])]
    if enable:
        cmd += ["--aklr-enabled", "--aklr-commit", ctx["aklr_sha"]]
    order = data_order_of(ctx, arm, seed)
    arm["data_order"] = order
    if order["effective"].get("rollout_shuffle") is False:
        cmd.append("--no-shuffle")
    with open(out_dir / f"{run_id}.parse.log", "w") as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
    exported = read_json(target)
    if exported is not None:
        # the run JSON says what Miles ran with, not what was asked of the runner
        exported.setdefault("config", {}).update(rollout_shuffle=order["effective"].get("rollout_shuffle"),
                                                 rollout_seed=order["effective"].get("rollout_seed"),
                                                 data_order_as_requested=order["match"])  # fmt: skip
        exported.setdefault("environment", {})["window_source"] = (arm.get("window") or {}).get("source")
        write_json(target, exported)
    return rc


def run_pair(ctx: dict, recipe: dict, *, stamp: str, sweep_verdict_path: str | None) -> dict:
    """Stage 2: AKLR off, then on, their run JSONs and the G3 verdict."""
    steps, seed = int(recipe["steps"]), ctx["seed"]
    arms = {}
    for arm, enable in (("off", False), ("on", True)):
        name = f"track_b_aklr_{arm}"
        # both arms are started alike (the same Miles arguments, the same eval, the same weight-update check): what
        # differs between them is AKLR
        fixed_eval, extra = pair_eval(ctx, recipe, name)
        if recipe.get("check_weight_update_equal"):
            extra = {**extra, "CHECK_WEIGHT_UPDATE_EQUAL": "1"}
        arms[arm] = run_arm(ctx, runner_env(ctx, name=name, enable=enable, steps=steps, seed=seed, extra=extra,
                                            trace=recipe.get("aklr_trace", "plugin") if enable else "plugin"))  # fmt: skip
        if fixed_eval:
            arms[arm]["fixed_eval"] = {**fixed_eval, "scores": eval_summary(fixed_eval["scores_file"])}
    return judge_pair(ctx, recipe, arms, stamp=stamp, sweep_verdict_path=sweep_verdict_path)


def pair_scores(ctx: dict, arm: str) -> Path:
    """Where an arm of the pair leaves its eval scores (runners/eval_scores_hook.py)."""
    return Path(ctx["out"]) / "e2e" / f"eval_scores_track_b_aklr_{arm}.jsonl"


def pair_eval(ctx: dict, recipe: dict, name: str) -> tuple[dict | None, dict]:
    """The fixed eval of one arm of the pair, where the recipe asks for it: after the last step (`interval` is
    the run's length) and, unless the recipe says otherwise, not before training. ({...info} | None, {...env})"""
    wanted = recipe.get("eval") or {}
    if not wanted.get("enabled"):
        return None, {}
    info, extra = eval_extra(REPO / wanted["sets"], Path(ctx["eval_dir"]), wanted, Path(ctx["out"]) / "e2e", name,
                             int(wanted.get("interval", recipe["steps"])),
                             skip_before_train=bool(wanted.get("skip_eval_before_train", True)))  # fmt: skip
    if info.get("problems_with_sets"):
        raise ConfigError(
            f"the fixed eval sets in {ctx['eval_dir']} are not the manifest's: {info['problems_with_sets']}"
        )
    return info, extra


def judge_pair(
    ctx: dict,
    recipe: dict,
    arms: dict,
    *,
    stamp: str,
    sweep_verdict_path: str | None,
    ids: dict | None = None,
) -> dict:
    """The two arms' logs as run JSONs and the G3 verdict. Also what reads a pair again from its files (`reread`):
    nothing here runs an arm."""
    steps, skip, seed = int(recipe["steps"]), int(recipe.get("skip_first", 3)), ctx["seed"]
    out = Path(ctx["out"]) / "e2e"
    ids = ids or {arm: f"{stamp}_track_b_async_4p4_aklr_{arm}" for arm in arms}
    parse = {}
    for arm, enable in (("off", False), ("on", True)):
        parse[arm] = export_run(
            ctx, arms[arm], run_id=ids[arm], phase="track_b", skip=skip, seed=seed, enable=enable, out_dir=out,
            title=f"Track B Fully-Async 4+4, AKLR {arm} ({steps} steps, same node)",
            notes=(f"Daily Track B {'candidate' if enable else 'control'} arm: aiter mode {ctx['aiter_mode']}, "
                   f"SGLANG_PLUGINS={ctx['plugins_base']}{',aklr' if enable else ''}, training seed {seed}, prompts "
                   f"{'shuffled with rollout seed ' + str(ctx.get('rollout_seed', 42)) if ctx.get('rollout_shuffle', True) else 'in file order'}; "
                   + (f"AKLR {ctx['aklr_sha']} serving from "
                      f"{'AKLR_MEASURED_DIR' if ctx.get('measured_dir') else 'the committed schemas'}, "
                      f"AKLR_TRACE={recipe.get('aklr_trace', 'plugin')}." if enable else "AKLR not discoverable.")),
        )  # fmt: skip
    verdict_path = out / "g3_e2e_ab.json"
    verdict_path.unlink(missing_ok=True)
    cmd = [sys.executable, str(REPO / "gates" / "g3_verdict.py"), "--logs", ctx["out"], "--out", str(out),
           "--off-id", ids["off"], "--on-id", ids["on"], "--off-run-name", "track_b_aklr_off",
           "--on-run-name", "track_b_aklr_on", "--steps", str(steps), "--skip-first", str(skip),
           "--rc-off", str(arms["off"]["rc"]), "--rc-on", str(arms["on"]["rc"]),
           "--parse-rc-off", str(parse["off"]), "--parse-rc-on", str(parse["on"]),
           "--max-abs-diff", str(recipe["max_abs_diff"]), "--max-kl", str(recipe["max_kl"]),
           "--min-steady-steps", str(recipe.get("min_steady_steps", 6)),
           "--hbm-stat", str(recipe.get("hbm_stat", "p95")),
           "--max-rollout-hbm-delta-gib", str(recipe.get("max_rollout_hbm_delta_gib", 4.0)),
           # the daily pair is run once at its length: short of steady steps it is INSUFFICIENT_STEADY_STEPS
           "--fixed-length", "--max-steps", str(steps), "--out-json", str(verdict_path)]  # fmt: skip
    # the mechanisms and the convergence of the pair, on its own logs (gates/daily_checks.py)
    if recipe.get("expect_weight_epochs"):
        cmd += ["--expect-weight-epochs", str(steps + 1)]  # the first sync, then one a step
    if recipe.get("check_weight_update_equal"):
        cmd.append("--expect-weight-update-equal")
    if recipe.get("r3_guard"):
        cmd.append("--expect-r3-guard")
    scored = recipe.get("eval") or {}
    if scored.get("enabled"):
        cmd += ["--eval-scores-off", str(pair_scores(ctx, "off")), "--eval-scores-on", str(pair_scores(ctx, "on")),
                "--eval-delta", str(scored.get("delta", 0.05)),
                "--eval-problems", str(json.loads((REPO / scored["sets"]).read_text())["problems"])]  # fmt: skip
    tail = recipe.get("tail_window") or {}
    if tail.get("steps"):
        cmd += ["--tail-window", str(tail["steps"]), "--tail-reward-delta", str(tail.get("reward_delta", 0.05)),
                "--tail-kl-loss-ratio", str(tail.get("kl_loss_ratio", 1.5))]  # fmt: skip
    if sweep_verdict_path:
        cmd += ["--sweep-verdict", sweep_verdict_path]
    if recipe.get("require_rollout_gain"):
        cmd.append("--require-rollout-gain")
    with open(out / "g3_verdict.log", "w") as log:
        g3_rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
    return {"arms": arms, "run_ids": ids, "parse_rc": parse, "g3_rc": g3_rc, "g3": read_json(verdict_path),
            "run_json": {arm: str(out / f"{ids[arm]}.json") for arm in ids}, "verdict_file": str(verdict_path)}  # fmt: skip


# ------------------------------------------------------------------ what the AKLR-on arm's log says


def table_a(log: str) -> dict:
    """Table A: what AKLR's dispatch decided in the rollout engines' schedulers, each distinct call once (AKLR's own
    trace is once a distinct call a process): the op decisions by contract, point and kernel with how many
    schedulers logged each, and the hooked functions' route decisions. It says what was decided, not how often
    a kernel ran or what it cost (table B)."""
    text = verify_target_served.ANSI.sub("", log)
    processes = verify_target_served.read_processes(text)["processes"]
    schedulers = {pid: process for pid, process in processes.items() if "scheduler" in process["roles"]}
    ops: dict[tuple, set] = {}
    for pid, process in schedulers.items():
        for _pid, contract, scenario, point, result, kernel, reason in process["ops"]:
            ops.setdefault((contract, scenario, point, result, kernel, reason), set()).add(pid)
    routes: dict[tuple, set] = {}
    for pid, target, route, result, reason in PLUGIN.findall(text):
        if int(pid) in schedulers:
            routes.setdefault((target, route, result, reason), set()).add(int(pid))
    op_rows = [{"contract": c, "scenario": s, "point": p, "result": r, "kernel": k, "reason": why, "schedulers": len(pids)}
               for (c, s, p, r, k, why), pids in sorted(ops.items())]  # fmt: skip
    by_contract: dict[str, dict] = {}
    for row in op_rows:
        entry = by_contract.setdefault(row["contract"], {"contract": row["contract"], "served_points": 0,
                                                         "fallback_points": 0, "kernels": set(), "reasons": set()})  # fmt: skip
        if row["result"] == "served":
            entry["served_points"] += 1
            entry["kernels"].add(row["kernel"])
        else:
            entry["fallback_points"] += 1
            entry["reasons"].add(row["reason"])
    return {
        "source": "AKLR_TRACE lines of the schedulers, each distinct call once a process",
        "schedulers": len(schedulers),
        "contracts": [
            {**entry, "kernels": sorted(entry["kernels"]), "reasons": sorted(entry["reasons"])}
            for _name, entry in sorted(by_contract.items())
        ],  # fmt: skip
        "ops": op_rows,
        "routes": [
            {"target": t, "route": route, "result": r, "reason": why, "schedulers": len(pids)}
            for (t, route, r, why), pids in sorted(routes.items())
        ],  # fmt: skip
    }


def judge_served(guard_log: str, ops_log: str | None, registered: list[dict] | None, ctx: dict, *,
                 weight_epochs: int | None = None, r3: bool = False) -> dict:  # fmt: skip
    """One AKLR-on run's engines against the recipe's registrations: the startup guard (every scheduler confirmed
    its hooks, and under the stack AITER asks AKLR) on `guard_log`; the expected operators on `ops_log`, the SAME
    run's log where it is traced at op level, and whether any registered operator was served at all. A run that
    is not traced at op level (`ops_log` None) is NOT_JUDGED: another run's trace (the evidence run's, a run of
    another job) says nothing of what this run's engines served, and is never taken in its place.

    `weight_epochs`: every scheduler logged the weight epochs 1..N, each once and in rising order (a run of S
    steps makes S + 1). `r3`: the run has the rollout routing replay on, and its log shows that no select_experts
    was hooked and no whole MoE block was served. Both are part of the guard: what they find is in its errors."""
    from rl_e2e import smoke_verdict

    guard = verify_target_served.verify(
        {"run": guard_log}, aklr_enabled=True, expected_engines=ctx["n_engines"], pooled=True,
        targets=smoke_verdict.daily_targets(ctx["aklr_sha"]), aiter_mode=ctx["aiter_mode"], expect_tested=ctx["aklr_sha"],
        expect_weight_epochs=weight_epochs, expect_r3_guard=r3,
    )  # fmt: skip
    if ops_log is None:
        expected = {"pass": False, "problem": "this run's log is not traced at op level (AKLR_TRACE=op or all): what its "
                                              "engines served cannot be judged, and another run's trace is not evidence of it"}  # fmt: skip
    else:
        expected = smoke_verdict.judge_expected(
            ops_log, registered, aklr_root=ctx["aklr_root"], aiter_mode=ctx["aiter_mode"]
        )
    targets = expected.get("targets") or []
    qualified = [t for t in targets if t.get("qualified")]
    hit = [t for t in qualified if any(a["state"] == "served" for a in t["schedulers"].values())]
    everywhere = [t for t in qualified if t["served"]]
    if registered is None or expected.get("problem"):
        state = "NOT_JUDGED"
    elif not registered:
        state = "NOTHING_REGISTERED" if expected["pass"] else "UNREGISTERED_SERVED"
    elif not qualified:
        state = "NOTHING_QUALIFIED"
    elif not hit:
        state = "NO_TARGET_SERVED"
    elif len(everywhere) < len(qualified):
        state = "PARTIAL"
    else:
        state = "SERVED" if expected["pass"] else "UNREGISTERED_SERVED"
    return {
        "state": state,
        "registered": len(targets),
        "qualified": len(qualified),
        "served_by_some_scheduler": len(hit),
        "served_by_every_scheduler": len(everywhere),
        "startup_guard": {"pass": guard["verdict"] == "PASS", "errors": guard["errors"][:20]},
        "weight_epochs": guard.get("weight_epochs"),
        "r3_guard": (guard.get("r3_guard") or {}).get("run"),
        "expected_ops": expected,
    }


# ------------------------------------------------------------------ GPU utilization


def gpu_util(log: str | None, windows: dict[str, tuple[float, float]]) -> dict:
    """The mean of gpu_util.sh's minute lines (`<epoch> <mean %> <card %> ...`) over the whole log and over each
    window. The job's own figure is the logger's last line, written when the job ends."""
    if not log:
        return {"status": "NOT_PROVIDED"}
    try:
        lines = Path(log).read_text().splitlines()
    except OSError as error:
        return {"status": "UNREADABLE", "error": str(error)}
    rows = []
    for line in lines:
        fields = line.split()
        if len(fields) >= 3 and fields[0].isdigit():
            try:
                rows.append((int(fields[0]), float(fields[1]), [float(v) for v in fields[2:]]))
            except ValueError:
                continue
    final = next((line for line in reversed(lines) if line.startswith("mean GPU use")), None)

    def mean_of(selected):
        return round(sum(r[1] for r in selected) / len(selected), 1) if selected else None

    return {
        "status": "MEASURED" if rows else "EMPTY",
        "minutes": len(rows),
        "cards": len(rows[0][2]) if rows else None,
        "mean_pct_so_far": mean_of(rows),
        "logger_final_line": final,
        "by_stage": {
            name: {
                "mean_pct": mean_of([r for r in rows if start <= r[0] <= end + 60]),
                "minutes": len([r for r in rows if start <= r[0] <= end + 60]),
            }
            for name, (start, end) in windows.items()
        },  # fmt: skip
    }


# ------------------------------------------------------------------ the verdict


def fingerprint(stages: dict, served: dict | None, a: dict | None) -> dict:
    """What failed, in the terms rl_e2e/triage.py ranks commits by (the fields its failure_of reads)."""
    failed, checks, hooks, provider, expected, metrics, weights = [], [], [], [], [], [], []
    sweep = stages.get("sweep") or {}
    board = sweep.get("board") or {}
    if sweep and sweep.get("state") != PASS:
        failed.append("sweep")
        for alert in board.get("alerts", ()):
            metrics.append({"leg": "sweep", "metric": f"rollout tok/s at {alert['point']}", "limit": f"-MDE {alert['mde_pct']}%",
                            "by_step": {"delta_pct": alert["delta_pct"], "ci_hi_pct": alert["ci_hi_pct"]}})  # fmt: skip
        checks += [f"sweep:{problem}"[:300] for problem in board.get("problems", ())[:6]]
    e2e = stages.get("e2e") or {}
    g3 = e2e.get("g3") or {}
    if e2e and e2e.get("state") != PASS:
        failed.append("e2e")
        checks += [f"e2e:{name}" for name in g3.get("failed_checks", ())]
        screen = (g3.get("checks") or {}).get("4_convergence_risk_screen") or {}
        for name in screen.get("failed", ()):
            metric = (screen.get("metrics") or {}).get(name) or {}
            metrics.append({"leg": "e2e", "metric": name, "limit": metric.get("limits"),
                            "by_step": {"off": metric.get("off"), "on": metric.get("on")}})  # fmt: skip
        if "6_e2e_no_regression" in g3.get("failed_checks", ()):
            check = g3["checks"]["6_e2e_no_regression"]
            metrics.append({"leg": "e2e", "metric": "E2E tok/GPU/s", "limit": check.get("limits"),
                            "by_step": {"off": check.get("off"), "on": check.get("on"), "delta_pct": check.get("delta_pct")}})  # fmt: skip
        if "7_rollout_peak_hbm" in g3.get("failed_checks", ()):
            check = g3["checks"]["7_rollout_peak_hbm"]
            metrics.append({"leg": "e2e", "metric": f"rollout HBM ({check.get('stat')})", "limit": check.get("limits"),
                            "by_step": {"off": check.get("off"), "on": check.get("on")}})  # fmt: skip
        if "11_final_eval" in g3.get("failed_checks", ()):
            check = g3["checks"]["11_final_eval"]
            metrics.append({"leg": "e2e", "metric": "eval after the last step", "limit": f"on - off >= -{check.get('delta')}",
                            "by_step": {arm: (found or {}).get("accuracy") for arm, found in (check.get("arms") or {}).items()}
                                       | {"why": check.get("why")}})  # fmt: skip
        if "12_tail_window" in g3.get("failed_checks", ()):
            check = g3["checks"]["12_tail_window"]
            for name in check.get("failed", ()):
                metric = (check.get("metrics") or {}).get(name) or {}
                metrics.append({"leg": "e2e", "metric": f"{name} of the last steps", "limit": metric.get("limits"),
                                "by_step": {"off": metric.get("off_mean"), "on": metric.get("on_mean")}})  # fmt: skip
        weights += [f"e2e:{name}" for name in ("3_weight_epochs_and_no_traceback", "9_weight_update_equal")
                    if name in g3.get("failed_checks", ())]  # fmt: skip
    if served:
        for error in served["startup_guard"]["errors"]:
            (
                provider if "AITER PROVIDER" in error else weights if "weight epochs" in error else hooks
            ).append(f"e2e: {error}"[:400])
        ops = served["expected_ops"]
        expected += [
            f"e2e: {problem}"[:400]
            for problem in [*(ops.get("problems") or ()), *filter(None, [ops.get("problem")])]
        ]
        if (
            served["state"] in ("NO_TARGET_SERVED", "UNREGISTERED_SERVED", "NOTHING_QUALIFIED")
            and "e2e" not in failed
        ):
            failed.append("e2e")
    lines = [
        {"contract": c["contract"], "kernel_refs": c["kernels"]}
        for c in (a or {}).get("contracts", ())
        if c["served_points"]
    ]
    fallback = [
        {"contract": c["contract"], "reasons": c["reasons"]}
        for c in (a or {}).get("contracts", ())
        if c["fallback_points"]
    ]
    routes: dict[str, set] = {}
    for route in (a or {}).get("routes", ()):
        routes.setdefault(route["target"], set()).add(f"{route['result']}:{route['reason']}")
    return {
        "failed_legs": sorted(set(failed)),
        "failed_stages": sorted(set(failed)),
        "failed_checks": sorted(set(checks)),
        "hook_errors": hooks,
        "provider_errors": provider,
        "expected_ops_errors": expected,
        "weight_update_errors": weights,
        "metrics_out_of_line": metrics,
        "probe_not_hit": [],
        "served": lines,
        "served_by_failed_legs": lines if failed else [],
        "fallback": fallback,
        "routes": {t: sorted(o) for t, o in sorted(routes.items())},
    }


def pair_guard(recipe: dict, stage: dict | None) -> dict:
    """What the timed AKLR-on arm's guard is told to expect (judge_served's keywords). An arm that was cut short
    did not make all its weight epochs: the count is not held against it, the cut is what is said of it."""
    cut = bool((stage or {}).get("cut_short")) or bool((stage or {}).get("killed"))
    return {"weight_epochs": int(recipe["steps"]) + 1 if recipe.get("expect_weight_epochs") and not cut else None,
            "r3": bool(recipe.get("r3_guard"))}  # fmt: skip


def resumable(previous: dict, wanted: list[str], this: dict) -> dict[str, str]:
    """Which stages of a run that was cut short are taken over, and why the others are not: {stage: reason or ""}.

    Only between runs of one measurement (the commit, the image, the aiter mode and what the AKLR-on arms serve
    from, the model). The pair is never taken over: its arms are compared on one node, within one job."""
    same = all(previous.get(k) == this.get(k) for k in ("aklr_sha", "image_digest", "aiter_mode", "aiter_sha", "measured_dir",
                                                         "model_id", "seed"))  # fmt: skip
    verdicts = {}
    for name in wanted:
        stage = (previous.get("stages") or {}).get(name)
        if not same:
            verdicts[name] = "the run to resume is of another commit, image, aiter mode or model"
        elif stage is None:
            verdicts[name] = "it did not run there"
        elif name == "e2e":
            verdicts[name] = "the pair is one job's: both arms are run again"
        elif name in ("aa", "sweep"):
            whole = (
                stage.get("raw")
                and stage.get("rounds_measured") == stage.get("rounds_asked")
                and not stage.get("timed_out")
                and all(code == 0 for card, code in (stage.get("exit_codes") or {}).items() if card != "side")
            )
            verdicts[name] = "" if whole else "its rounds are not whole there"
        else:  # evidence
            verdicts[name] = "" if (stage.get("arm") or {}).get("rc") == 0 else "its run did not end there"
    return verdicts


def take_over(name: str, stage: dict, previous_dir: Path, previous_out: str, out: Path) -> dict:
    """A finished stage's files copied under this run's results, and its record with the paths of the copies."""
    for item in ({"aa": ["aa"], "sweep": ["sweep"], "evidence": ["evidence", "track_b_aklr_on_evidence.log",
                                                                  "freeze_gc_track_b_aklr_on_evidence.jsonl"]}[name]):  # fmt: skip
        source, target = previous_dir / item, out / item
        if source.is_dir():
            shutil.copytree(source, target, dirs_exist_ok=True)
        elif source.is_file():
            shutil.copyfile(source, target)
    moved = json.loads(json.dumps(stage).replace(json.dumps(previous_out)[1:-1], json.dumps(str(out))[1:-1]))
    return {**moved, "resumed": True}


def decide(stages: dict, served: dict | None, wanted: list[str]) -> tuple[str, list[str]]:
    """The run's verdict and why: the first of INVALID_NO_TARGET_SERVED, FAIL, INCOMPLETE that applies, else PASS."""
    reasons = []
    if served is not None and served["state"] == "NO_TARGET_SERVED":
        return INVALID_NO_TARGET, [f"the AKLR-on arm's schedulers served none of the {served['qualified']} registered "
                                   "operators the checkout qualifies: the arm ran no AKLR kernel that was expected"]  # fmt: skip
    for name in wanted:
        stage = stages.get(name)
        if stage is None:
            continue
        if stage.get("state") == FAIL:
            reasons.append(f"{name}: {stage.get('why', 'failed')}")
    if served is not None and served["state"] in ("NOTHING_QUALIFIED", "UNREGISTERED_SERVED"):
        reasons.append(
            f"expected operators: {served['state']} ({(served['expected_ops'].get('problems') or [served['expected_ops'].get('problem')])[:2]})"
        )
    if served is not None and not served["startup_guard"]["pass"]:
        reasons.append(
            f"engine guard (startup, weight epochs, routing replay): {served['startup_guard']['errors'][:2]}"
        )
    if reasons:
        return FAIL, reasons
    gating = [name for name in wanted if name in ("sweep", "e2e")]
    open_ = [f"{name}: {(stages.get(name) or {}).get('why', 'did not run')}" for name in gating
             if (stages.get(name) or {}).get("state") != PASS]  # fmt: skip
    if served is not None and served["state"] == "NOT_JUDGED":
        # nothing failed and nothing is shown: what the timed AKLR-on arm served is not known, so it is no gain card
        open_.append("expected operators: NOT_JUDGED: " + str(served["expected_ops"].get("problem") or "the recipe registers "
                     "nothing for this aiter mode"))  # fmt: skip
    if open_:
        return INCOMPLETE, open_
    return PASS, []


def gain_card(verdict: str, served: dict | None, stages: dict, publish: bool) -> tuple[bool, str | None]:
    """Whether a run may be published as a gain card, and why not. Only a pair whose timed AKLR-on arm is itself
    shown to have served what the recipe registers; never a re-test of one commit."""
    if not publish:
        return (
            False,
            "a re-test of one commit (or a run on schemas that are not committed) is never published",
        )
    if "e2e" not in stages:
        return False, "the pair did not run"
    if verdict == INVALID_NO_TARGET or (served or {}).get("state") == "NO_TARGET_SERVED":
        return False, INVALID_NO_TARGET
    if served is None or served["state"] == "NOT_JUDGED":
        return False, "NOT_JUDGED: the timed AKLR-on arm carries no op-level trace of its own"
    return True, None


def sweep_stage(result: dict, calibration_path: str, out: Path, *, min_rounds: int) -> dict:
    """A measured sweep, judged in the daily reading: its verdict file, its board view and its state."""
    stage = {**result, "state": FAIL}
    if not result.get("raw"):
        return {**stage, "why": result.get("error", "no raw file")}
    raw = json.loads(Path(result["raw"]).read_text())
    codes = {f"runner_gpu{gpu}": code for gpu, code in result["exit_codes"].items() if gpu != "side"}
    try:
        verdict = sweep_verdict.judge(raw, sweep_verdict.load_calibration(calibration_path), min_rounds=min_rounds,
                                      checks=codes, dashboard=True)  # fmt: skip
    except Exception as error:  # a calibration or a raw file that does not read is no measurement
        return {**stage, "why": f"the sweep could not be judged: {type(error).__name__}: {error}"[:500]}
    verdict_path = out / "sweep_verdict.json"
    write_json(verdict_path, verdict)
    board = board_view(verdict)
    stage.update(
        verdict_file=str(verdict_path), board=board, outcome=verdict["outcome"], calibration=calibration_path
    )
    if board["state"] == "INVALID":
        return {**stage, "why": f"the sweep is not a valid measurement: {board['problems'][:3]}"}
    if board["state"] == "REGRESSION":
        return {**stage, "why": f"REGRESSION at {board['regressed']}"}
    return {
        **stage,
        "state": PASS,
        "why": f"{board['state']}: gained {board['gained']}, inconclusive {board['inconclusive']}",
    }


CANCEL_SIGNALS = {
    1: "SIGHUP",
    2: "SIGINT",
    9: "SIGKILL",
    15: "SIGTERM",
}  # what a scheduler or an operator sends


def killed_arms(pair: dict) -> dict[str, int]:
    """The arms whose runner was ended by a signal (a negative exit code, or 128 + the signal as a shell gives it),
    with the signal."""
    signals = {}
    for arm, record in (pair.get("arms") or {}).items():
        rc = record.get("rc")
        if isinstance(rc, int) and (rc < 0 or 128 < rc < 160):
            signals[arm] = -rc if rc < 0 else rc - 128
    return signals


def e2e_stage(pair: dict, termination: dict | None = None) -> dict:
    """The pair's state. An arm that a signal ended is a pair cut short (INCOMPLETE) only where the signal is one a
    cancellation sends AND there is evidence that the job was ended from outside (`termination`: the scheduler's
    record of a preemption or cancellation, or this process having been told to stop). A segmentation fault, an
    abort, or a kill nobody accounts for (the kernel's out-of-memory killer sends one too) is the run's own
    failure and stays FAIL."""
    g3 = pair.get("g3")
    stage = {**pair, "state": FAIL}
    killed = killed_arms(pair)
    cut = (
        {arm: sig for arm, sig in killed.items() if sig in CANCEL_SIGNALS}
        if termination and len([s for s in killed.values() if s in CANCEL_SIGNALS]) == len(killed)
        else {}
    )
    if killed and not cut:
        why = ", ".join(f"the AKLR-{arm} arm was ended by signal {sig}" for arm, sig in killed.items())
        return {**stage, "killed": killed,
                "why": f"{why}: " + ("not a signal a cancellation sends" if any(s not in CANCEL_SIGNALS for s in killed.values())
                                     else "no record that the job was preempted or cancelled") + f"; G3 {(g3 or {}).get('state')}: "
                       f"{(g3 or {}).get('failed_checks')}"}  # fmt: skip
    if cut:
        stage["termination"] = termination
        # the pair is not whole: what G3 says of it (a run that did not finish, a traceback of the client that was
        # killed, a last step without its metrics) is the cut's doing and is kept, but it is not a verdict
        steps = {
            arm: ((g3 or {}).get("checks", {}).get("1_both_runs_finished", {}).get("steps_parsed") or {}).get(
                arm
            )
            for arm in cut
        }
        return {
            **stage,
            "state": INCOMPLETE,
            "cut_short": cut,
            "why": "the pair was cut short: "
            + ", ".join(
                f"the AKLR-{arm} arm was killed by signal {sig}"
                + (f" with {steps[arm]} steps logged" if steps.get(arm) is not None else "")
                for arm, sig in cut.items()
            )
            + f" ({termination.get('source', 'ended from outside')}); G3 on what there is: "
            + str((g3 or {}).get("state")),
        }
    if g3 is None:
        return {**stage, "why": "the G3 verdict was not written"}
    if g3["state"] == "PASS":
        return {**stage, "state": PASS, "why": f"G3 PASS ({g3.get('regime')})"}
    if g3["state"] in ("NEEDS_TOPUP", "INSUFFICIENT_STEADY_STEPS"):
        return {**stage, "state": INCOMPLETE, "why": f"G3 {g3['state']}: too few steady steps in common"}
    return {**stage, "why": f"G3 FAIL: {g3.get('failed_checks')}"}


def bind_plan(plan: dict | None, *, track: str, model_id: str, said: dict, arm: str | None = None) -> dict:
    """The plan a run was started from, held to the run: its track, model (and arm) are this run's, and every part
    of its run key that this call states (the commit, the image digest, the aiter mode and commit, the seed) is
    the plan's. A plan of another group, or one whose key was made of other inputs, is refused: published under
    its key, the run would make a later plan skip a measurement that was never made. Returns the key's parts."""
    if plan is None:
        return {}
    parts = plan.get("run_key_parts") or {}
    problems = []
    if plan.get("track") != track:
        problems.append(f"the plan is of track {plan.get('track')!r}, this run of {track!r}")
    if plan.get("model_id") != model_id:
        problems.append(f"the plan is of model {plan.get('model_id')!r}, this run of {model_id!r}")
    if arm is not None and plan.get("arm") != arm:
        problems.append(f"the plan is of the AKLR-{plan.get('arm')} arm, this run of AKLR-{arm}")
    for name, value in said.items():
        if value is not None and parts.get(name) != value:
            problems.append(f"{name}: the plan's run key has {parts.get(name)!r}, this run {value!r}")
    if not plan.get("run_key") or not parts:
        problems.append("the plan carries no run key with its parts")
    if problems:
        raise ConfigError("--plan is not this run's: " + "; ".join(problems))
    return parts


def window_step_class(log_path: str | Path, step: int | None, skip: int) -> dict:
    """How G3 classes the train step a profiler window opened in (gates/g3_verdict.py classify_arm, on the run's
    own log): a window is a steady-state sample only in a legal steady step (rollout_bound, train_bound, or a
    batch found ready after the buffer was emptied). A step that trained on what step 0 left behind is not."""
    from rl_e2e.gates import g3_verdict
    from rl_e2e.profilers import parse_baseline_logs

    try:
        rows = parse_baseline_logs.parse_miles_log(Path(log_path))
    except OSError:
        rows = []
    per_step = [{"step": r["step"], "step_time_s": r.get("perf/step_time"), "rollout_s": r.get("perf/rollout_time"),
                 "queue_size": r.get("rollout/fully_async/queue_size")} for r in rows]  # fmt: skip
    classes = g3_verdict.classify_arm(per_step, skip=skip)["classes"] if per_step else {}
    found = classes.get(step, classes.get(str(step)))
    return {"step": step, "class": found, "steady": found in g3_verdict.LEGAL,
            "classes": {str(k): v for k, v in sorted(classes.items(), key=lambda kv: int(kv[0]))},
            "rollout_wait_s": next((r.get("perf/rollout_time") for r in rows if r["step"] == step), None)}  # fmt: skip


def table_b_of(kineto: dict | None, log_path: str | Path, skip: int) -> dict | None:
    """The profiler window's table with what its step was: a window outside a legal steady step is kept as a
    cold-start diagnostic and is not the steady-state table the dashboard's table B is meant to be."""
    if not kineto:
        return kineto
    if kineto.get("status") != "CAPTURED":
        return {**kineto, "steady": None, "sample": None}
    where = window_step_class(log_path, kineto.get("window_in_step"), skip)
    return {**kineto, "steady": where["steady"], "window_step_class": where["class"], "window_step_rollout_wait_s": where["rollout_wait_s"],
            "step_classes": where["classes"], "sample": "steady_state" if where["steady"] else "cold_start_diagnostic"}  # fmt: skip


def run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    group = group_of(config, args.model_id)
    recipe = group["track_b"]
    scored = (recipe.get("e2e") or {}).get("eval") or {}
    if args.eval_before_train and scored.get("enabled"):
        # for a diagnosis: the score before training beside the one after the last step. It costs each arm an
        # eval and delays its first step, so the run is not the recipe's daily run and is not published as one
        recipe = {**recipe, "e2e": {**recipe["e2e"], "eval": {**scored, "skip_eval_before_train": False}}}
    gpus = [int(g) for g in args.gpus.split(",")] if args.gpus else list(range(8))
    stages_wanted = [s for s in (args.stages.split(",") if args.stages else DAILY_STAGES) if s]
    unknown = sorted(set(stages_wanted) - set(STAGES))
    if unknown:
        raise ConfigError(f"--stages {unknown}: of {list(STAGES)}")
    sweep_gpus = args.sweep_gpus or int(recipe["sweep"]["gpus"])
    # a stage that is not asked for needs no cards: a small pod may run the pair alone
    layout = (
        sweep_layout(sweep_gpus, gpus, recipe["sweep"])
        if "sweep" in stages_wanted
        else {"cards": [], "rounds": 0, "free": gpus}
    )
    aa_layout = (sweep_layout(args.aa_gpus or max(n for n in SWEEP_GPUS if n <= len(gpus)), gpus,
                              {**recipe["sweep"], "rounds_serial": 8, "min_rounds": 2}) if "aa" in stages_wanted else None)  # fmt: skip
    registered = (recipe.get("expect_served") or {}).get(args.aiter_mode)
    out = Path(args.out)
    stamp = args.stamp or time.strftime("%Y%m%d", time.gmtime())
    calibration = args.calibration or str(REPO / recipe["sweep"]["calibration"])
    plan = read_json(args.plan) if args.plan else None
    if args.plan and plan is None:
        raise ConfigError(f"--plan {args.plan}: not a plan")
    key_parts = bind_plan(
        plan,
        track="track_b",
        model_id=args.model_id,
        said={
            "aklr_sha": args.aklr_sha,
            "miles_image_digest": args.image_digest,
            "aiter_mode": args.aiter_mode,
            "aiter_sha": args.aiter_sha,
        },
    )
    seed = key_parts.get("seed", group["seed"])  # the plan's seed is the run's
    order = group.get("data_order") or {}
    # a run whose AKLR-on arms serve schemas that are not committed is a re-test of a change: never published
    retest = bool(args.no_publish or args.measured_dir or args.eval_before_train)
    meta = {
        "run_id": args.run_id or f"{stamp}_track_b_{args.model_id}",
        "run_key": (plan or {}).get("run_key") or args.run_key, "run_key_parts": key_parts or None,
        "model_id": args.model_id, "model": group["name"], "target": group["target"], "topology": group["topology"],
        "aklr_sha": args.aklr_sha, "bench_sha": args.bench_sha, "image": args.image, "image_digest": args.image_digest,
        "aiter_mode": args.aiter_mode, "aiter_sha": args.aiter_sha, "measured_dir": args.measured_dir or None,
        "schemas": "AKLR_MEASURED_DIR" if args.measured_dir else "committed",
        "node": args.node, "whitelist_verified": bool(args.whitelist_verified), "seed": seed,
        "config": str(args.config), "config_sha256": hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
        "gpu_layout": f"sweep on {len(layout['cards'])} card(s), then Fully-Async 4+4 on {len(gpus)}",
        "stages_wanted": stages_wanted, "publish": not retest, "retest": retest, "gpus": gpus,
        # where the files this summary names were written: rl_e2e/report.py finds them again under a copy of it
        "out_dir": str(Path(args.out).resolve()), "local_dir": str(Path(args.local).resolve()), "aklr_root": args.aklr_root,
    }  # fmt: skip
    ctx = {
        "out": str(out),
        "work": str(Path(args.local) / "track_b_work"),
        "local": args.local,
        "model_path": str(Path(args.local) / group["name"]),
        "model_name": group["name"],
        "miles_model_key": group["miles_model_key"],
        "max_response_len": group.get("max_response_len", 8192),
        "sites": list(args.site),
        "aiter_jit_dir": args.aiter_jit_dir,
        "aiter_mode": args.aiter_mode,
        "aiter_sha": args.aiter_sha or "",
        "aklr_root": args.aklr_root,
        "aklr_sha": args.aklr_sha,
        "measured_dir": args.measured_dir,
        "plugins_base": args.plugins_base,
        "seed": seed,
        "rollout_shuffle": bool(order.get("rollout_shuffle", True)),
        "rollout_seed": int(order.get("rollout_seed", 42)),
        "port_base": int(recipe["sweep"].get("port_base", 31000)),
        "node": args.node or "mi355x-node",
        "image": args.image or "",
        "whitelist_verified": bool(args.whitelist_verified),
        "same_node_group": f"track_b_{args.node or 'node'}_{stamp}",
        "n_engines": 4,
        "cwd": args.cwd,
        "runner": args.runner,
        "sweep_args": list(args.sweep_arg),
        "extra_pythonpath": [str(REPO / "runners")],
        "eval_dir": args.eval_dir,
        "fingerprint": hashlib.sha256(
            json.dumps(
                [args.aklr_sha, args.aiter_mode, args.image_digest, args.measured_dir, meta["config_sha256"]]
            ).encode()
        ).hexdigest()[:16],  # fmt: skip
    }
    # the pair's eval is checked before anything runs: a job must not find out after its sweep that it has no eval set
    pair_eval_plan = None
    scored = recipe["e2e"].get("eval") or {}
    if "e2e" in stages_wanted and scored.get("enabled"):
        from rl_e2e import eval_sets

        manifest = json.loads((REPO / scored["sets"]).read_text())
        pair_eval_plan = {"manifest": manifest["name"], "sha256": manifest["sha256"], "problems": manifest["problems"],
                          "after_step": int(scored.get("interval", recipe["e2e"]["steps"])),
                          "before_training": not scored.get("skip_eval_before_train", True), "dir": args.eval_dir}  # fmt: skip
        if not args.dry_run:
            if not args.eval_dir:
                raise ConfigError(
                    "the recipe's pair has a fixed eval (track_b.e2e.eval): --eval-dir is needed"
                )
            wrong = eval_sets.check(manifest, Path(args.eval_dir))
            if wrong:
                raise ConfigError(f"--eval-dir {args.eval_dir} does not hold {manifest['name']}: {wrong}")
    on_arm = (
        "on:on,aklr_src="
        + args.aklr_root
        + f",aiter_mode={args.aiter_mode}"
        + (f",measured_dir={args.measured_dir}" if args.measured_dir else "")
    )
    plan_view = {
        "meta": meta,
        "aa": sweep_commands("aa", aa_layout, ["off_a:off", "off_b:off"], ["aa:off_a:off_b"], ctx) if aa_layout else [],
        "sweep": sweep_commands("sweep", layout, ["off:off", on_arm], ["global:off:on"], ctx) if "sweep" in stages_wanted else [],
        "side_cmd": {"gpus": layout["free"], "cmd": args.side_cmd} if args.side_cmd else None,
        "e2e": {"steps": recipe["e2e"]["steps"], "arms": ["track_b_aklr_off", "track_b_aklr_on"],
                "eval": pair_eval_plan, "checks": {k: bool(recipe["e2e"].get(k)) for k in (
                    "expect_weight_epochs", "check_weight_update_equal", "r3_guard")},
                "tail_window": recipe["e2e"].get("tail_window")} if "e2e" in stages_wanted else None,
        "evidence": recipe.get("evidence") if "evidence" in stages_wanted else None,
        "expect_served": registered,
    }  # fmt: skip
    if args.dry_run:
        print(json.dumps(plan_view, indent=2, default=str))
        return 0
    out.mkdir(parents=True, exist_ok=True)
    Path(ctx["work"]).mkdir(parents=True, exist_ok=True)
    write_json(out / "track_b_plan.json", json.loads(json.dumps(plan_view, default=str)))
    started = time.time()
    stages: dict[str, dict] = {}
    windows: dict[str, tuple[float, float]] = {}
    summary_path = out / (args.summary_name or "track_b_summary.json")
    termination: dict = {}

    def told_to_stop(signum, _frame) -> None:
        # the job is being ended from outside (a preemption, a cancellation): said at once, in a file of its own,
        # so that an arm the same event kills is told apart from one that died of itself
        if not termination:
            termination.update(
                signal=signum,
                at=now(),
                source="this process was sent " + CANCEL_SIGNALS.get(signum, str(signum)),
            )
            try:
                write_json(out / "terminated.json", termination)
            except OSError:
                pass

    signal.signal(signal.SIGTERM, told_to_stop)

    def note(text: str) -> None:
        print(f"=== [track_b] {text} ({now()}) ===", flush=True)

    def save(verdict: str = "RUNNING", reasons: list[str] | None = None, **more) -> dict:
        summary = {"summary_version": SUMMARY_VERSION, "track": "B", **meta, "started": time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)), "updated": now(), "verdict": verdict, "pass": verdict == PASS,
            "reasons": reasons or [], "stages": stages, **more}  # fmt: skip
        write_json(summary_path, summary)
        return summary

    save()
    sweep_verdict_file = served = a_timed = a_evidence = kineto = None
    logs: dict[
        str, str
    ] = {}  # the AKLR-on logs by run name: the timed arm's, the evidence run's (when it ended 0)
    resumed: dict = {}
    if args.resume_from:
        previous_dir = Path(args.resume_from)
        previous = read_json(previous_dir / "track_b_summary.json")
        if previous is None:
            raise ConfigError(f"--resume-from {previous_dir}: no track_b_summary.json there")
        taken = resumable(previous, stages_wanted, meta)
        resumed = {"run_dir": str(previous_dir), "run_id": previous.get("run_id"), "node": previous.get("node"),
                   "stages": [name for name, why in taken.items() if not why],
                   "not_taken": {name: why for name, why in taken.items() if why},
                   "gpu_util_by_stage": {name: ((previous.get("gpu_util") or {}).get("by_stage") or {}).get(name)
                                         for name, why in taken.items() if not why},
                   "windows": {name: (previous.get("windows") or {}).get(name) for name, why in taken.items() if not why}}  # fmt: skip
        for name in resumed["stages"]:
            stages[name] = take_over(
                name,
                previous["stages"][name],
                previous_dir,
                previous.get("out_dir") or str(previous_dir),
                out,
            )
            note(f"{name}: taken over from {previous_dir.name} ({stages[name].get('state')})")
        if "aa" in resumed["stages"] and (out / "aa" / "aa_raw.json").is_file():
            # what the A/A run says is said against the calibration of this call (it may be the one made from it)
            compared = aa_compare(
                json.loads((out / "aa" / "aa_raw.json").read_text()),
                sweep_verdict.load_calibration(calibration),
            )
            write_json(out / "aa" / "aa_compare_resumed.json", compared)
            stages["aa"].update(compare_file_at_resume=str(out / "aa" / "aa_compare_resumed.json"),
                                update_recommended_at_resume=compared["update_recommended"], reasons_at_resume=compared["reasons"])  # fmt: skip
        if "sweep" in resumed["stages"]:
            # the rounds are the cut run's; their verdict is this call's, against this call's calibration
            as_run = stages["sweep"]
            if as_run.get("verdict_file") and Path(as_run["verdict_file"]).is_file():
                shutil.copyfile(as_run["verdict_file"], out / "sweep" / "sweep_verdict_as_run.json")
            again = sweep_stage({k: as_run[k] for k in ("kind", "cards", "rounds_asked", "exit_codes", "timed_out", "wall_s",
                                                        "started_epoch", "ended_epoch", "parts", "raw", "rounds_measured") if k in as_run},
                                calibration, out / "sweep", min_rounds=int(recipe["sweep"].get("min_rounds", 3)))  # fmt: skip
            stages["sweep"] = {**again, "resumed": True, "as_run": {"state": as_run.get("state"), "why": as_run.get("why"),
                                                                    "calibration": as_run.get("calibration"),
                                                                    "verdict_file": str(out / "sweep" / "sweep_verdict_as_run.json")}}  # fmt: skip
            sweep_verdict_file = stages["sweep"].get("verdict_file")
            note(
                f"sweep: judged again on the cut run's rounds: {stages['sweep']['state']} ({stages['sweep'].get('why')})"
            )
        if "evidence" in resumed["stages"]:
            kineto = table_b_of(
                read_json(out / "evidence" / "kineto_window.json") or {"status": "NOT_CAPTURED"},
                out / "track_b_aklr_on_evidence.log",
                int(recipe["e2e"].get("skip_first", 3)),
            )
            try:
                logs["evidence"] = (out / "track_b_aklr_on_evidence.log").read_text(errors="replace")
                a_evidence = {**table_a(logs["evidence"]), "from": "track_b_aklr_on_evidence"}
            except OSError:
                pass
        save(resumed_from=resumed)

    def stage_aa() -> None:
        note(f"aa: {aa_layout['rounds']} A/A round(s) on cards {aa_layout['cards']}")
        t0 = time.time()
        result = run_sweep(
            "aa", aa_layout, ["off_a:off", "off_b:off"], ["aa:off_a:off_b"], ctx, timeout_s=args.sweep_timeout
        )
        windows["aa"] = (t0, time.time())
        stage = {**result, "state": FAIL}
        if result.get("raw"):
            raw = json.loads(Path(result["raw"]).read_text())
            try:
                compared = aa_compare(raw, sweep_verdict.load_calibration(calibration))
                write_json(out / "aa" / "aa_compare.json", compared)
                import yaml

                (out / "aa" / "aa_calibration.yaml").write_text(
                    "# Written by rl_e2e/run_track_b.py from the out-of-sample A/A run of this job (gates/sweep_verdict.py calibrate).\n"
                    + yaml.safe_dump(compared["new_calibration"], sort_keys=False, width=110)
                )
                failed_servers = any(code != 0 for gpu, code in result["exit_codes"].items() if gpu != "side")
                stage.update(state=FAIL if failed_servers or compared["aa_outcome_under_committed"] == "invalid" else PASS,
                             compare_file=str(out / "aa" / "aa_compare.json"),
                             calibration_file=str(out / "aa" / "aa_calibration.yaml"),
                             update_recommended=compared["update_recommended"], reasons=compared["reasons"],
                             sigma={p: {k: r.get(k) for k in ("committed_sigma_pct", "new_sigma_pct", "ratio_new_over_committed",
                                                              "within_band")} for p, r in compared["points"].items()},
                             false_positives=compared["false_positives_under_committed"])  # fmt: skip
                stage["why"] = "an A/A server failed" if stage["state"] == FAIL else "measured"
            except Exception as error:
                stage["why"] = f"the A/A run could not be compared: {type(error).__name__}: {error}"[:500]
        else:
            stage["why"] = result.get("error", "no raw file")
        stages["aa"] = stage
        note(f"aa: {stage['state']} ({stage.get('why')}) in {result['wall_s']} s")

    def stage_sweep() -> None:
        nonlocal sweep_verdict_file
        note(
            f"sweep: {layout['rounds']} round(s) on cards {layout['cards']}"
            + (f", side command on {layout['free']}" if args.side_cmd else "")
        )
        side = None
        if args.side_cmd and layout["free"]:
            visible = ",".join(str(g) for g in layout["free"])
            side = {"cmd": ["bash", "-c", args.side_cmd], "log": str(out / "side_cmd.log"),
                    "env": {"HIP_VISIBLE_DEVICES": visible, "CUDA_VISIBLE_DEVICES": visible, "TRACK_B_SIDE_GPUS": visible}}  # fmt: skip
        t0 = time.time()
        result = run_sweep(
            "sweep",
            layout,
            ["off:off", on_arm],
            ["global:off:on"],
            ctx,
            side=side,
            timeout_s=args.sweep_timeout,
        )
        windows["sweep"] = (t0, time.time())
        stages["sweep"] = sweep_stage(
            result, calibration, out / "sweep", min_rounds=int(recipe["sweep"].get("min_rounds", 3))
        )
        if side:
            stages["sweep"]["side_cmd"] = {"cmd": args.side_cmd, "gpus": layout["free"], "rc": result["exit_codes"].get("side"),
                                           "log": side["log"], "judged": False}  # fmt: skip
        sweep_verdict_file = stages["sweep"].get("verdict_file")
        note(f"sweep: {stages['sweep']['state']} ({stages['sweep'].get('why')}) in {result['wall_s']} s")

    def stage_e2e() -> None:
        nonlocal a_timed
        note(
            f"e2e: Fully-Async 4+4, {recipe['e2e']['steps']} steps an arm, AKLR off then on"
            + (
                f", {pair_eval_plan['manifest']} ({pair_eval_plan['problems']} problems) after the last step"
                if pair_eval_plan
                else ""
            )
        )
        t0 = time.time()
        # a sweep that is not a measurement is not handed to G3 as a ruler: G3 then says ruler A was not provided
        usable = (
            sweep_verdict_file
            if (stages.get("sweep") or {}).get("board", {}).get("state") not in (None, "INVALID")
            else None
        )
        pair = run_pair(ctx, recipe["e2e"], stamp=stamp, sweep_verdict_path=usable)
        windows["e2e"] = (t0, time.time())
        windows["e2e_off"] = tuple(
            (pair["arms"]["off"].get("window") or {}).get(k, t0) for k in ("start_epoch", "end_epoch")
        )
        windows["e2e_on"] = tuple(
            (pair["arms"]["on"].get("window") or {}).get(k, t0) for k in ("start_epoch", "end_epoch")
        )
        stages["e2e"] = e2e_stage(pair, termination or None)
        try:
            on_log = Path(pair["arms"]["on"]["log"]).read_text(errors="replace")
        except OSError:
            on_log = ""
        logs["timed"] = on_log
        a_timed = {**table_a(on_log), "from": "track_b_aklr_on"}
        note(f"e2e: {stages['e2e']['state']} ({stages['e2e'].get('why')})")

    def stage_evidence() -> None:
        nonlocal kineto, a_evidence
        evidence = recipe.get("evidence") or {}
        window = evidence.get("kineto") or {}
        steps = int(evidence.get("steps", 4))
        note(
            f"evidence: AKLR on, {steps} steps, AKLR_TRACE=all, a Kineto window after step {window.get('after_step', 2)}"
        )
        name = "track_b_aklr_on_evidence"
        trace_dir = Path(args.local) / "track_b_kineto"
        stop_file = out / "evidence" / "run_ended"
        (out / "evidence").mkdir(parents=True, exist_ok=True)
        stop_file.unlink(missing_ok=True)
        log_path = out / f"{name}.log"
        log_path.unlink(missing_ok=True)  # the watcher reads this run's log, not an earlier one's
        watcher = subprocess.Popen(
            [sys.executable, str(REPO / "runners" / "kineto_window.py"), "--log", str(log_path),
             "--after-step", str(window.get("after_step", 2)), "--num-steps", str(window.get("num_steps", 128)),
             *(("--steady-rollout-s", str(window["steady_rollout_s"])) if window.get("steady_rollout_s") is not None else ()),
             *(("--poll-s", str(window["poll_s"])) if window.get("poll_s") is not None else ()),
             "--engine-index", str(window.get("engine_index", 0)), "--top", str(window.get("top", 60)),
             "--trace-dir", str(trace_dir), "--summary-out", str(out / "evidence" / "kineto_window.json"),
             "--stop-file", str(stop_file), "--timeout", str(args.arm_timeout)],
            stdout=open(out / "evidence" / "kineto_window.log", "w"), stderr=subprocess.STDOUT)  # fmt: skip
        # the fixed eval of L4 before training and after the last step: every problem's 0 / 1 of the AKLR-on engines
        # on the weights as shipped, and the eval path of a long run exercised daily
        fixed_eval, extra = None, {}
        wanted_eval = evidence.get("fixed_eval") or {}
        if wanted_eval.get("enabled") and args.eval_dir:
            fixed_eval, extra = eval_extra(REPO / group["convergence"]["eval"]["sets"], Path(args.eval_dir),
                                           group["convergence"]["eval"], out / "evidence", name,
                                           int(wanted_eval.get("interval", steps)))  # fmt: skip
            if fixed_eval.get("problems_with_sets"):
                note(f"evidence: no fixed eval: {fixed_eval['problems_with_sets']}")
                fixed_eval, extra = None, {}
        t0 = time.time()
        arm = run_arm(
            ctx,
            runner_env(ctx, name=name, enable=True, steps=steps, seed=ctx["seed"], trace="all", extra=extra),
        )
        windows["evidence"] = (t0, time.time())
        stop_file.write_text(now() + "\n")
        try:
            watcher.wait(timeout=float(window.get("trace_timeout", 600)) + 60)
        except subprocess.TimeoutExpired:
            watcher.kill()
        kineto = read_json(out / "evidence" / "kineto_window.json") or {
            "status": "NOT_CAPTURED",
            "error": "the watcher wrote no summary",
        }
        kineto = table_b_of(kineto, arm["log"], int(recipe["e2e"].get("skip_first", 3)))
        try:
            text = Path(arm["log"]).read_text(errors="replace")
        except OSError:
            text = ""
        evidence_a = table_a(text)
        arm["data_order"] = data_order_of(ctx, arm, ctx["seed"])
        captured = arm["rc"] == 0 and kineto.get("status") == "CAPTURED"
        stages["evidence"] = {"state": PASS if captured and kineto.get("steady") else "NOT_STEADY" if captured else "NOT_CAPTURED",
                              "arm": arm, "kineto_status": kineto.get("status"), "kineto_sample": kineto.get("sample"), "gating": False,
                              "why": f"run rc={arm['rc']}, Kineto {kineto.get('status')}" + (
                                  "" if not captured else f", window in step {kineto.get('window_in_step')} "
                                  f"({kineto.get('window_step_class')}): {kineto.get('sample')}")}  # fmt: skip
        if fixed_eval:
            stages["evidence"]["fixed_eval"] = {
                **fixed_eval,
                "scores": eval_summary(fixed_eval["scores_file"]),
            }
        # the traced run saw the same engines' calls with every route line: table A is its, where it ran
        if arm["rc"] == 0:
            logs["evidence"] = text
            a_evidence = {**evidence_a, "from": name}
        note(f"evidence: {stages['evidence']['why']}")

    stage_runners = {"aa": stage_aa, "sweep": stage_sweep, "e2e": stage_e2e, "evidence": stage_evidence}
    for stage_name in stages_wanted:  # in the order asked for
        if stage_name in resumed.get("stages", ()):
            continue
        stage_runners[stage_name]()
        save(**({"resumed_from": resumed} if resumed else {}))
    a_table = a_evidence if a_evidence and (a_evidence["ops"] or not a_timed) else a_timed
    evidence_served = None
    if "timed" in logs:
        # the timed AKLR-on arm is held to its own log: the guard on its start, the operators on its own op-level
        # trace. The evidence run's trace is another run's (after a resume, another job's and node's): it is
        # reported beside, and never stands in for the timed arm's
        traced = logs["timed"] if recipe["e2e"].get("aklr_trace", "op") in ("op", "all") else None
        served = judge_served(
            logs["timed"], traced, registered, ctx, **pair_guard(recipe["e2e"], stages.get("e2e"))
        )
        served["guard_judged_on"] = "track_b_aklr_on"
        served["operators_judged_on"] = "track_b_aklr_on" if traced is not None else None
        note(f"expected operators of the timed arm: {served['state']} ({served['served_by_some_scheduler']} of "
             f"{served['qualified']} qualified served), startup guard {'PASS' if served['startup_guard']['pass'] else 'FAIL'}")  # fmt: skip
    if "evidence" in logs:
        judged = judge_served(logs["evidence"], logs["evidence"], registered, ctx)
        evidence_served = {k: judged[k] for k in ("state", "registered", "qualified", "served_by_some_scheduler",
                                                  "served_by_every_scheduler")} | {
            "run": "track_b_aklr_on_evidence", "taken_over_from": resumed.get("run_id") if "evidence" in resumed.get("stages", ()) else None,
            "note": "the evidence run's own engines: not evidence of what the timed arm served"}  # fmt: skip
    verdict, reasons = decide(stages, served, stages_wanted)
    publishable, blocked_because = gain_card(verdict, served, stages, meta["publish"])
    prints = fingerprint(stages, served, a_table)
    util = gpu_util(args.gpu_util_log, windows)
    summary = save(
        verdict, reasons,
        ended=now(), wall_s=round(time.time() - started, 1),
        # a gain card is what the dashboard shows as "AKLR on against off": only from a pair whose AKLR-on arm
        # served what it is registered to, and never from a re-test of one commit
        publishable=publishable, gain_card_blocked=not publishable and meta["publish"] and "e2e" in stages,
        gain_card_blocked_because=blocked_because, evidence_served=evidence_served,
        termination=termination or None,
        alerts=((stages.get("sweep") or {}).get("board") or {}).get("alerts", []),
        served=served, table_a=a_table, table_b=kineto, gpu_util=util, fingerprint=prints,
        legs={name: {"state": stage.get("state"), "kind": name, "gating": name in ("sweep", "e2e"),
                     "model": group["name"]} for name, stage in stages.items()},
        windows={name: [int(a), int(b)] for name, (a, b) in windows.items()},
        **({"resumed_from": resumed} if resumed else {}),
    )  # fmt: skip
    if verdict != PASS:
        write_triage(summary, args, out)
    print(json.dumps({"track_b": verdict, "reasons": reasons, "stages": {n: s.get("state") for n, s in stages.items()},
                      "expected_operators": (served or {}).get("state"), "gpu_util_pct": util.get("mean_pct_so_far"),
                      "summary": str(summary_path)}))  # fmt: skip
    return {PASS: 0, FAIL: 1, INVALID_NO_TARGET: 5, INCOMPLETE: 3}[verdict]


def reread(args: argparse.Namespace) -> int:
    """A finished run's results read again by this version, from the files in (a copy of) its directory: the two
    arms' logs parsed again with each arm's own window, G3 on them, what the timed arm served by its own log, the
    profiler window's step, and the verdict. Nothing is run. What the run said of itself is kept under `reread`."""
    run_dir = Path(args.run_dir).resolve()
    summary = read_json(run_dir / (args.summary or "track_b_summary.json"))
    if summary is None or summary.get("track") != "B":
        raise ConfigError(f"{run_dir}: no Track B summary")
    group = group_of(load_config(args.config), summary["model_id"])
    recipe = group["track_b"]
    as_run = {
        k: summary.get(k) for k in ("verdict", "reasons", "bench_sha", "publishable", "gain_card_blocked")
    }
    out_dir = summary.get("out_dir") or str(run_dir)

    def here(recorded: str | None) -> str | None:
        """A file the summary names, in this copy of the run's directory."""
        if not recorded:
            return None
        try:
            return str(run_dir / Path(recorded).relative_to(out_dir))
        except ValueError:
            return recorded

    order = group.get("data_order") or {}
    stamp = summary["run_id"].split("_")[0]
    ctx = {"out": str(run_dir), "node": summary.get("node") or "mi355x-node", "image": summary.get("image") or "",
           "aiter_sha": summary.get("aiter_sha") or "", "aklr_sha": summary.get("aklr_sha"), "aklr_root": args.aklr_root,
           "aiter_mode": summary.get("aiter_mode"), "whitelist_verified": bool(summary.get("whitelist_verified")),
           "same_node_group": f"track_b_{summary.get('node') or 'node'}_{stamp}", "n_engines": 4, "seed": summary.get("seed"),
           "max_response_len": group.get("max_response_len", 8192), "plugins_base": "sgl_amd_mono",
           "measured_dir": summary.get("measured_dir"), "rollout_shuffle": bool(order.get("rollout_shuffle", True)),
           "rollout_seed": int(order.get("rollout_seed", 42)), "data_order_request_not_on_record": True}  # fmt: skip
    stages = summary["stages"]
    skip = int(recipe["e2e"].get("skip_first", 3))
    termination = None
    if args.scheduler_state:
        if args.scheduler_state.split()[0] not in ("PREEMPTED", "CANCELLED"):
            raise ConfigError(
                "--scheduler-state: the scheduler's own record of a job ended from outside (PREEMPTED or CANCELLED ...)"
            )
        termination = {
            "source": f"the scheduler's record: {args.scheduler_state}",
            "signal": None,
            "at": None,
        }
    given = dict(item.split("=", 1) for item in args.window)
    windows = summary.setdefault("windows", {})
    logs: dict[str, str] = {}
    if "e2e" in stages:
        pair = {
            k: v
            for k, v in stages["e2e"].items()
            if k not in ("state", "why", "cut_short", "killed", "termination")
        }
        for arm, record in pair["arms"].items():
            record["log"] = str(run_dir / f"track_b_aklr_{arm}.log")
            if arm in given:
                first, last = (int(v) for v in given[arm].split(","))
                record["window"] = {"run_name": record.get("name"), "start_epoch": first, "end_epoch": last, "rc": record.get("rc"),
                                    "source": args.window_source or "given to reread"}  # fmt: skip
            elif record.get("window"):
                record["window"].setdefault("source", "runner")
            if record.get("window"):
                windows[f"e2e_{arm}"] = [record["window"]["start_epoch"], record["window"]["end_epoch"]]
            else:
                windows.pop(f"e2e_{arm}", None)  # not known: no utilization is made up for it
        verdict_file = here((stages.get("sweep") or {}).get("verdict_file"))
        usable = (
            verdict_file
            if (stages.get("sweep") or {}).get("board", {}).get("state") not in (None, "INVALID")
            else None
        )
        stages["e2e"] = e2e_stage(judge_pair(ctx, recipe["e2e"], pair["arms"], stamp=stamp, sweep_verdict_path=usable,
                                             ids=pair.get("run_ids")), termination)  # fmt: skip
        try:
            logs["timed"] = (run_dir / "track_b_aklr_on.log").read_text(errors="replace")
        except OSError:
            pass
    evidence_log = run_dir / "track_b_aklr_on_evidence.log"
    if "evidence" in stages:
        kineto = table_b_of(
            read_json(run_dir / "evidence" / "kineto_window.json") or summary.get("table_b"),
            evidence_log,
            skip,
        )
        summary["table_b"] = kineto
        arm = stages["evidence"].get("arm") or {}
        captured = arm.get("rc") == 0 and (kineto or {}).get("status") == "CAPTURED"
        stages["evidence"].update(state=PASS if captured and kineto.get("steady") else "NOT_STEADY" if captured else "NOT_CAPTURED",
                                  kineto_sample=(kineto or {}).get("sample"),
                                  why=f"run rc={arm.get('rc')}, Kineto {(kineto or {}).get('status')}" + (
                                      "" if not captured else f", window in step {kineto.get('window_in_step')} "
                                      f"({kineto.get('window_step_class')}): {kineto.get('sample')}"))  # fmt: skip
        if arm.get("rc") == 0 and evidence_log.is_file():
            logs["evidence"] = evidence_log.read_text(errors="replace")
            arm["log"] = str(evidence_log)
            arm["data_order"] = data_order_of(ctx, arm, ctx["seed"])
    registered = (recipe.get("expect_served") or {}).get(summary.get("aiter_mode"))
    served = evidence_served = None
    if "timed" in logs:
        # whether the timed arm was traced at op level is read from its log: it then holds `[aklr op]` lines
        traced = logs["timed"] if verify_target_served.OP.search(logs["timed"]) else None
        served = judge_served(
            logs["timed"], traced, registered, ctx, **pair_guard(recipe["e2e"], stages.get("e2e"))
        )
        served["guard_judged_on"] = "track_b_aklr_on"
        served["operators_judged_on"] = "track_b_aklr_on" if traced is not None else None
        a_timed = {**table_a(logs["timed"]), "from": "track_b_aklr_on"}
        if not (summary.get("table_a") or {}).get("ops"):
            summary["table_a"] = a_timed
    if "evidence" in logs:
        judged = judge_served(logs["evidence"], logs["evidence"], registered, ctx)
        resumed = summary.get("resumed_from") or {}
        evidence_served = {k: judged[k] for k in ("state", "registered", "qualified", "served_by_some_scheduler",
                                                  "served_by_every_scheduler")} | {
            "run": "track_b_aklr_on_evidence", "taken_over_from": resumed.get("run_id") if "evidence" in resumed.get("stages", ()) else None,
            "note": "the evidence run's own engines: not evidence of what the timed arm served"}  # fmt: skip
    verdict, reasons = decide(stages, served, summary["stages_wanted"])
    publish = bool(summary.get("publish", True)) and not summary.get("measured_dir")
    publishable, blocked_because = gain_card(verdict, served, stages, publish)
    summary.update(
        verdict=verdict, reasons=reasons, updated=now(), served=served, evidence_served=evidence_served, publish=publish,
        publishable=publishable, gain_card_blocked=not publishable and publish and "e2e" in stages,
        gain_card_blocked_because=blocked_because, termination=termination,
        fingerprint=fingerprint(stages, served, summary.get("table_a")),
        legs={name: {"state": stage.get("state"), "kind": name, "gating": name in ("sweep", "e2e"), "model": summary.get("model")}
              for name, stage in stages.items()},
        reread={"of": args.summary or "track_b_summary.json", "as_run": as_run, "by_bench_sha": args.bench_sha,
                "windows_given": given, "scheduler_state": args.scheduler_state},
    )  # fmt: skip
    summary["pass"] = verdict == PASS
    write_json(run_dir / args.out, summary)
    print(json.dumps({"reread": str(run_dir / args.out), "verdict": verdict, "verdict_as_run": as_run["verdict"], "reasons": reasons,
                      "expected_operators": (served or {}).get("state"), "gain_card": publishable, "blocked_because": blocked_because,
                      "table_b_sample": (summary.get("table_b") or {}).get("sample")}))  # fmt: skip
    return 0


def write_triage(summary: dict, args: argparse.Namespace, out: Path) -> None:
    """The failed run's fingerprint as triage reads it, and the ticket where the commits can be listed."""
    from rl_e2e import triage

    try:
        git = commits = fallback = None
        last_green = args.last_green or ""
        if (Path(args.aklr_root) / ".git").exists():
            git = triage.Git(args.aklr_root)
            if not last_green:
                # no run was green yet (the first runs of a new section): the day before the failed commit
                last_green = fallback = git.day_before(args.aklr_sha) or ""
            if last_green:
                commits = git.commits(last_green, args.aklr_sha)
        result = triage.triage(summary, commits or [], git=git, last_green=last_green, failed=args.aklr_sha)
        result["commits_listed"] = commits is not None
        if fallback:
            result["range_basis"] = "no green run on record: the 24 hours before the failed commit"
        if commits is None:
            result["note"] = ("no commit was ranked here: " + ("the checkout in the job has no .git" if git is None
                              else "no green run on record and no commit a day before the failed one") + "; run rl_e2e/triage.py on this summary with "
                              "--last-green and a git checkout")  # fmt: skip
        write_json(out / "triage.json", {k: v for k, v in result.items() if k != "ticket_md"})
        (out / "triage_ticket.md").write_text(
            result["ticket_md"]
            + ("\n\n> Range: " + result["range_basis"] + "\n" if "range_basis" in result else "")
            + ("\n\n> " + result["note"] + "\n" if "note" in result else "")
        )
    except Exception as error:  # the summary stands without it
        (out / "triage_error.txt").write_text(f"{type(error).__name__}: {error}\n")


# ------------------------------------------------------------------ the long run of L4


def eval_extra(manifest_path: Path, eval_dir: Path, settings: dict, out: Path, name: str, interval: int, *,
               skip_before_train: bool = False) -> tuple[dict, dict]:  # fmt: skip
    """What a run needs for the fixed eval: Miles's eval config written under `out`, and the runner's variables that
    hand Miles the config, the cadence and the per-problem score hook. ({...info}, {...environment})"""
    import yaml

    from rl_e2e import eval_sets

    manifest = json.loads(Path(manifest_path).read_text())
    info = {"manifest": manifest["name"], "sha256": manifest["sha256"], "problems": manifest["problems"], "interval": interval,
            "before_training": not skip_before_train,
            # what the fixed eval is, by name: rl_e2e/convergence_verdict.py judges these and leaves the extra sets out
            "datasets": [entry["name"] for entry in manifest["sets"]],
            "extra_datasets": [entry["name"] for entry in settings.get("extra_datasets") or ()],
            "settings": {k: settings.get(k) for k in ("temperature", "n_samples_per_prompt", "max_response_len", "rm_type")}}  # fmt: skip
    problems = eval_sets.check(manifest, eval_dir)
    if problems:
        return {**info, "problems_with_sets": problems}, {}
    out.mkdir(parents=True, exist_ok=True)
    config = out / f"eval_config_{name}.yaml"
    config.write_text(yaml.safe_dump(eval_config(manifest, eval_dir, settings), sort_keys=False))
    scores = out / f"eval_scores_{name}.jsonl"
    scores.unlink(missing_ok=True)
    return {**info, "scores_file": str(scores), "config": str(config)}, {
        # Miles evaluates before training too unless it is told not to (train_async.py: --skip-eval-before-train)
        "EXTRA_MILES_ARGS": f"--eval-interval {interval} --eval-config {config} "
                            "--custom-eval-rollout-log-function-path eval_scores_hook.log_eval_scores"
                            + (" --skip-eval-before-train" if skip_before_train else ""),
        "RL_EVAL_SCORES_FILE": str(scores),
        "RUNTIME_ENV_EXTRA": "RL_EVAL_SCORES_FILE",
    }  # fmt: skip


def eval_summary(scores_file: str | Path) -> dict:
    """An eval-score file by rollout and dataset: problems, how many were right, how many had no reward."""
    table: dict[str, dict[str, dict]] = {}
    try:
        lines = Path(scores_file).read_text().splitlines()
    except OSError:
        return {}
    for line in lines:
        row = json.loads(line)
        cell = table.setdefault(str(row["rollout_id"]), {}).setdefault(
            row["dataset"], {"n": 0, "correct": 0, "no_reward": 0}
        )
        cell["n"] += 1
        cell["correct"] += int(bool(row["reward"]))
        cell["no_reward"] += row["reward"] is None
    for datasets in table.values():
        for cell in datasets.values():
            cell["accuracy"] = round(cell["correct"] / cell["n"], 4) if cell["n"] else None
    return table


def eval_config(manifest: dict, directory: Path, settings: dict) -> dict:
    """Miles's --eval-config for the fixed sets: every set with the run's own reward model, greedy, one sample.
    `settings["extra_datasets"]` ({name, file, max_response_len}, ...) adds further sets under names of their own: a
    file of the manifest once more at another response limit, or another file of the eval directory (AIME 2024 in
    dapo-math-17k's wording, so that its answers come boxed, beyond the 8192 tokens none of them is solved within).
    Such a set is not part of the fixed eval: its rows are left out before a run is judged against the baselines."""
    names = {entry["name"] for entry in manifest["sets"]}
    extra = []
    for entry in settings.get("extra_datasets") or ():
        if entry["name"] in names or not (directory / entry["file"]).is_file():
            raise ConfigError(
                f"extra eval dataset {entry!r}: its name must be a new one and its file in {directory}"
            )
        names.add(entry["name"])
        extra.append(
            {
                "name": entry["name"],
                "path": str(directory / entry["file"]),
                "rm_type": settings.get("rm_type", "deepscaler"),
                "max_response_len": int(entry["max_response_len"]),
            }
        )
    return {"eval": {
        "defaults": {"n_samples_per_eval_prompt": int(settings.get("n_samples_per_prompt", 1)),
                     "temperature": float(settings.get("temperature", 0.0)),
                     "max_response_len": int(settings.get("max_response_len", 8192)),
                     "input_key": "prompt", "label_key": "label"},
        "datasets": [{"name": entry["name"], "path": str(directory / entry["file"]),
                      "rm_type": settings.get("rm_type", "deepscaler")} for entry in manifest["sets"]] + extra,
    }}  # fmt: skip


def run_inputs(group: dict, data_order: dict) -> dict:
    """What a long run trains on and with, by content: the checkpoint's revision, the training set's digest, the
    Miles recipe file's digest (its content, not its path), and the data order Miles took."""
    recipe_file = REPO / group["recipe"] if group.get("recipe") else None
    return {
        "model_weights_rev": (group.get("weights") or {}).get("revision"),
        "dataset": (group.get("dataset") or {}).get("name"),
        "dataset_sha256": (group.get("dataset") or {}).get("sha256"),
        "miles_recipe": group.get("recipe"),
        "miles_recipe_sha256": hashlib.sha256(recipe_file.read_bytes()).hexdigest()
        if recipe_file and recipe_file.is_file()
        else None,
        "rollout_shuffle": (data_order.get("effective") or {}).get("rollout_shuffle"),
        "rollout_seed": (data_order.get("effective") or {}).get("rollout_seed"),
        "data_order_as_requested": data_order.get("match"),
    }


def whole_log_scan(log: str | None) -> dict | None:
    """rl_e2e/convergence_verdict.py's scan of a run's whole log, with the log's size; None where there is no log."""
    from rl_e2e import convergence_verdict

    try:
        text = Path(log).read_text(errors="replace")
    except (OSError, TypeError):
        return None
    return {**convergence_verdict.scan_log(text), "log_bytes": len(text.encode(errors="replace"))}


def convergence(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    group = group_of(config, args.model_id)
    recipe = group["convergence"]
    steps = args.steps or int(recipe["steps"])
    plan = read_json(args.plan) if args.plan else None
    if args.plan and plan is None:
        raise ConfigError(f"--plan {args.plan}: not a plan")
    key_parts = bind_plan(plan, track="convergence", model_id=args.model_id, arm=args.arm, said={
        "aklr_sha": args.aklr_sha if args.arm == "on" else None, "miles_image_digest": args.image_digest,
        "aiter_mode": args.aiter_mode, "aiter_sha": args.aiter_sha, "seed": args.seed})  # fmt: skip
    seed = args.seed if args.seed is not None else key_parts.get("seed", group["seed"])
    order = group.get("data_order") or {}
    enable = args.arm == "on"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = args.stamp or time.strftime("%Y%m%d", time.gmtime())
    name = f"l4_aklr_{args.arm}_seed{seed}"
    interval = int(recipe["eval"]["interval"])
    fixed_eval, extra = eval_extra(
        REPO / recipe["eval"]["sets"], Path(args.eval_dir), recipe["eval"], out, name, interval
    )
    if fixed_eval.get("problems_with_sets"):
        print(f"[convergence] the fixed eval sets in {args.eval_dir} are not the manifest's: "
              f"{fixed_eval['problems_with_sets']}", file=sys.stderr)  # fmt: skip
        return 64
    scores = Path(fixed_eval["scores_file"])
    ctx = {
        "out": str(out), "local": args.local, "model_name": group["name"], "miles_model_key": group["miles_model_key"],
        "max_response_len": group.get("max_response_len", 8192), "sites": list(args.site),
        "aiter_jit_dir": args.aiter_jit_dir, "aiter_mode": args.aiter_mode, "aiter_sha": args.aiter_sha or "",
        "aklr_root": args.aklr_root, "aklr_sha": args.aklr_sha or "", "measured_dir": args.measured_dir,
        "plugins_base": args.plugins_base, "seed": seed, "node": args.node or "mi355x-node", "image": args.image or "",
        "rollout_shuffle": bool(order.get("rollout_shuffle", True)), "rollout_seed": int(order.get("rollout_seed", 42)),
        "whitelist_verified": bool(args.whitelist_verified), "same_node_group": f"l4_{args.node or 'node'}_{stamp}",
        "extra_pythonpath": [str(REPO / "runners")], "cwd": args.cwd, "runner": args.runner,
    }  # fmt: skip
    print(
        f"=== [convergence] {name}: {steps} steps, eval every {interval} on {fixed_eval['problems']} problems ({now()}) ===",
        flush=True,
    )
    arm = run_arm(ctx, runner_env(ctx, name=name, enable=enable, steps=steps, seed=seed,
                                  trace=args.aklr_trace if enable else "plugin", extra=extra))  # fmt: skip
    run_id = args.run_id or f"{stamp}_l4_long{steps}_async_4p4_aklr_{args.arm}_seed{seed}"
    parse_rc = export_run(
        ctx, arm, run_id=run_id, phase="l4_convergence", skip=int(recipe.get("skip_first", 3)), seed=seed, enable=enable,
        out_dir=out / "l4", title=f"L4 Fully-Async 4+4, AKLR {args.arm} ({steps} steps, seed {seed}, fixed eval every {interval})",
        notes=f"L4 convergence run: {steps} steps, training seed {seed}, prompts "
              f"{'shuffled with rollout seed ' + str(ctx['rollout_seed']) if ctx['rollout_shuffle'] else 'in file order'}; fixed eval {fixed_eval['manifest']} "
              f"({fixed_eval['problems']} problems, sha256 {fixed_eval['sha256'][:12]}) before training and every {interval} steps, "
              f"greedy, one sample a problem; aiter mode {args.aiter_mode}.",
    )  # fmt: skip
    record = {
        "tool": "run_track_b.convergence", "run_id": run_id, "run_name": name, "arm": args.arm, "seed": seed,
        "out_dir": str(out.resolve()), "local_dir": str(Path(args.local).resolve()),
        "run_key": (plan or {}).get("run_key") or args.run_key, "run_key_parts": key_parts or None,
        # what the run was made of: a golden baseline's band is of exactly these (rl_e2e/convergence_verdict.py)
        "inputs": run_inputs(group, arm.get("data_order") or {}),
        "steps_wanted": steps, "rc": arm["rc"], "parse_rc": parse_rc, "wall_s": arm["wall_s"], "window": arm["window"],
        "model_id": args.model_id, "model": group["name"], "aklr_sha": args.aklr_sha if enable else None,
        "aiter_mode": args.aiter_mode, "aiter_sha": args.aiter_sha, "image": args.image, "image_digest": args.image_digest,
        "bench_sha": args.bench_sha, "node": args.node, "whitelist_verified": bool(args.whitelist_verified),
        "eval": {**fixed_eval, "scores": eval_summary(scores)},
        "run_json": str(out / "l4" / f"{run_id}.json"), "log": arm["log"],
        # the red lines only the log shows (out of memory, a metric that is not finite), counted here on the whole
        # log: what goes back from a node is the log's tail, and the verdict must not be made of a tail
        "log_scan": whole_log_scan(arm["log"]),
        "config_sha256": hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
        "gpu_util": gpu_util(args.gpu_util_log, {"run": tuple((arm.get("window") or {}).get(k, 0) for k in ("start_epoch", "end_epoch"))}),
        "ended": now(),
    }  # fmt: skip
    write_json(out / "l4" / "convergence_run.json", record)
    print(json.dumps({"convergence_run": run_id, "rc": arm["rc"], "parse_rc": parse_rc,
                      "eval_scores": scores.exists() and sum(1 for _ in open(scores)), "wall_s": arm["wall_s"]}))  # fmt: skip
    return 0 if arm["rc"] == 0 and parse_rc == 0 else 1


# ------------------------------------------------------------------ command line


def common_arguments(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("--config", default=str(REPO / "recipes" / "rl_e2e.yaml"))
    sub.add_argument("--model-id", default="qwen35-35b-a3b", help="a model of the config")
    sub.add_argument(
        "--out", required=True, help="results on shared storage: the summary, each stage's files, the logs"
    )
    sub.add_argument(
        "--local", required=True, help="the node-local root: <local>/<model name>, <local>/datasets, scratch"
    )
    sub.add_argument("--aklr-root", required=True, help="the AKLR checkout under test")
    sub.add_argument("--aklr-sha", required=True, help="its commit")
    sub.add_argument("--aiter-mode", required=True, choices=("image", "stack"))
    sub.add_argument("--aiter-sha", help="the AITER commit the engines run (the image's, or the stack's)")
    sub.add_argument("--measured-dir", default="", help="AKLR_MEASURED_DIR of the AKLR-on arms: an `aklr validate` run's "
                     "validation-report/schemas (a fix not on the tested branch yet); default: the committed schemas")  # fmt: skip
    sub.add_argument(
        "--site",
        action="append",
        default=[],
        help="a PYTHONPATH entry of both arms (a stack AITER's site directory)",
    )
    sub.add_argument("--aiter-jit-dir", help="the stack AITER's JIT directory (copied a card for the sweeps)")
    sub.add_argument(
        "--plugins-base", default="sgl_amd_mono", help="the image's own SGLang plugins, loaded in both arms"
    )
    sub.add_argument("--stamp", help="the run ids' date prefix (default: today, UTC)")
    sub.add_argument("--run-id")
    sub.add_argument("--node", help="a name for the node, for the results")
    sub.add_argument("--whitelist-verified", action="store_true")
    sub.add_argument("--image")
    sub.add_argument("--image-digest")
    sub.add_argument("--bench-sha", help="this repository's commit")
    sub.add_argument("--gpu-util-log", help="gpu_util.sh's log of the job, for the stages' utilization")
    sub.add_argument("--cwd", help="where the runner starts (default: wherever this was called from)")
    sub.add_argument(
        "--plan", help="rl_e2e/plan.py's plan.json of this group: its run key goes into the result"
    )
    sub.add_argument("--run-key")
    sub.add_argument(
        "--runner",
        help="the script that runs one arm (default runners/run_miles_grpo.sh; the tests' stand-in)",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("run", help="the daily run on one 8-GPU node")
    common_arguments(sub)
    sub.add_argument(
        "--stages", help=f"comma-separated, of {list(STAGES)} (default: {','.join(DAILY_STAGES)})"
    )
    sub.add_argument(
        "--sweep-gpus",
        type=int,
        choices=SWEEP_GPUS,
        help="cards the sweep's rounds run on (default: the config's)",
    )
    sub.add_argument(
        "--aa-gpus", type=int, choices=SWEEP_GPUS, help="cards of the A/A stage (default: every card)"
    )
    sub.add_argument("--gpus", help="device ids of this pod, comma-separated (default 0..7)")
    sub.add_argument("--side-cmd", help="a shell command run beside the sweep on the cards it leaves free: its exit "
                     "code is reported, not judged")  # fmt: skip
    sub.add_argument(
        "--calibration", help="the A/A calibration the sweep is judged against (default: the config's)"
    )
    sub.add_argument(
        "--last-green", help="the commit of the last green run, for the ticket of a run that is not PASS"
    )
    sub.add_argument(
        "--no-publish", action="store_true", help="a re-test of one commit: never published to the board"
    )
    sub.add_argument(
        "--eval-before-train",
        action="store_true",
        help="the pair's fixed eval before training too (the recipe's is after the last step alone): a diagnosis, "
        "never published",
    )
    sub.add_argument("--resume-from", help="the results of a run of this measurement that was cut short (a preempted "
                     "job): its finished evidence, A/A and sweep stages are taken over; the pair is run again whole")  # fmt: skip
    sub.add_argument("--sweep-timeout", type=float, default=3000.0)
    sub.add_argument(
        "--sweep-arg", action="append", default=[], help="a further argument of every sweep runner call"
    )
    sub.add_argument("--arm-timeout", type=float, default=5400.0)
    sub.add_argument("--summary-name")
    sub.add_argument("--eval-dir", help="the fixed eval sets' files (rl_e2e/eval_sets.py): needed where the recipe's "
                     "pair has a fixed eval after its last step; the evidence run, when asked for, evaluates from it too")  # fmt: skip
    sub.add_argument(
        "--dry-run", action="store_true", help="print the plan (cards, ports, commands) and run nothing"
    )
    sub = commands.add_parser("convergence", help="one long run with the fixed eval (weekly L4)")
    common_arguments(sub)
    sub.add_argument("--arm", required=True, choices=("off", "on"))
    sub.add_argument("--seed", type=int)
    sub.add_argument("--steps", type=int)
    sub.add_argument(
        "--eval-dir", required=True, help="the fixed eval sets' files, built by rl_e2e/eval_sets.py"
    )
    sub.add_argument("--aklr-trace", default="op", help="AKLR_TRACE of an AKLR-on long run")
    sub = commands.add_parser("aa-compare", help="an A/A run's sigma beside a committed calibration's")
    sub.add_argument("--raw", required=True)
    sub.add_argument("--calibration", required=True)
    sub.add_argument("--out", required=True)
    sub.add_argument("--out-calibration", help="write the A/A run's own calibration here (yaml)")
    sub = commands.add_parser("reread", help="a finished run's summary read again by this version: the stages' states "
                              "and the verdict from the files as they are (nothing is run)")  # fmt: skip
    sub.add_argument("--run-dir", required=True, help="(a copy of) the run's results directory")
    sub.add_argument("--summary", help="the summary's file name there (default track_b_summary.json)")
    sub.add_argument(
        "--out", required=True, help="the file name the summary read again is written under, in --run-dir"
    )
    sub.add_argument("--config", default=str(REPO / "recipes" / "rl_e2e.yaml"))
    sub.add_argument(
        "--aklr-root",
        required=True,
        help="the AKLR checkout the run tested: the registered schemas are read from it",
    )
    sub.add_argument("--window", action="append", default=[], metavar="ARM=START,END",
                     help="the epoch window of an arm whose runner left none (it was killed)")  # fmt: skip
    sub.add_argument("--window-source", help="where a --window comes from, for the record")
    sub.add_argument("--scheduler-state", help="the scheduler's record of how the job ended (`PREEMPTED 00:56:10 <node>`): "
                     "the evidence that an arm a signal ended was cut from outside")  # fmt: skip
    sub.add_argument("--bench-sha")
    sub = commands.add_parser("merge-sweep", help="the cards' raw files of one sweep as one")
    sub.add_argument("--out", required=True)
    sub.add_argument("parts", nargs="+")
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            return run(args)
        if args.command == "convergence":
            return convergence(args)
        if args.command == "aa-compare":
            compared = aa_compare(
                json.loads(Path(args.raw).read_text()), sweep_verdict.load_calibration(args.calibration)
            )
            write_json(args.out, compared)
            if args.out_calibration:
                import yaml

                Path(args.out_calibration).write_text(
                    yaml.safe_dump(compared["new_calibration"], sort_keys=False, width=110)
                )
            print(json.dumps({"update_recommended": compared["update_recommended"], "reasons": compared["reasons"],
                              "sigma_new_over_committed": {p: r.get("ratio_new_over_committed") for p, r in compared["points"].items()}}))  # fmt: skip
            return 0
        if args.command == "reread":
            return reread(args)
        merged = merge_sweep_parts([json.loads(Path(p).read_text()) for p in args.parts])
        write_json(args.out, merged)
        print(json.dumps({"merged": args.out, "rounds": len(merged["rounds"])}))
        return 0
    except (ConfigError, ValueError, OSError) as error:
        print(f"run_track_b: {type(error).__name__}: {error}", file=sys.stderr)
        return 64


if __name__ == "__main__":
    sys.exit(main())
