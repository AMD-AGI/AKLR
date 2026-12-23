# SPDX-License-Identifier: MIT
"""Publish an RL run into the `rl` section of AKLR's site.

    python3 -m rl_e2e report track-b --run-dir <results> --plan <plan.json> <section>
    python3 -m rl_e2e report convergence --judge --record <run.json> --verdict <out.json> --plan <plan.json> <section>
    python3 -m rl_e2e report manifest <section>      rebuild the page and its data from what the section holds

<section> is rl/ in a checkout of site-data; .github/scripts/commit_site_data.sh gives it as the last argument.

- A gain card needs a timed AKLR-on arm that shows, by its own trace, what it served. A run without one is kept
  under rl_e2e/no_gain_card/, out of the history and of latest.json (what plan.py skips on).
- A re-test of one commit, a run on schemas that are not committed and a run without a verdict are never published.
- A run is published only under the run key of its own plan.
- A red run is published red, and does not move `last_green` (where triage.py's range starts).
- No path, address or node number of where a run was made is published.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import statistics
import sys
from pathlib import Path

from utils.files import read_json, utc_now, write_json

from rl_e2e import convergence_verdict, run_track_b

BENCH = Path(__file__).resolve().parent
PAGE = BENCH / "site" / "index.html"
MANIFEST_VERSION = "1.1.0"
LATEST_SCHEMA = "rl_e2e/latest/1"
DAILY_SCHEMA = "rl_e2e/daily/1"
CONVERGENCE_SCHEMA = "rl_e2e/convergence/1"
# Runs the page carries whole; older ones stay in the history, in the ledger and in their own files.
TRACK_B_RUNS_KEPT = 30
VERDICTS = ("PASS", "FAIL", "INCOMPLETE", "INVALID_NO_TARGET_SERVED")
NO_GAIN_CARD = "no_gain_card"
SEGMENTS = ("rollout_wait_s", "actor_update_s", "ref_logprob_s", "weight_sync_s")

# What is left once a run's own directories are replaced by name (places_of).
SANITIZE = (
    (re.compile(r"/shared_nfs/[\w.\-/]+"), "<shared>"),
    (re.compile(r"/mnt/[\w.\-]+/[\w.\-/]+"), "<node-local>"),
    (re.compile(r"/workspace/aklr\b"), "<aklr>"),
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "<ip>"),
    # A node tag keeps its kind and loses its number, also inside an identifier (`track_b_<tag>_<date>`).
    (re.compile(r"(?<![A-Za-z0-9])(mi\d{3}x-[a-z]+)-\d{2,4}(?!\d)"), r"\1"),
)

SECTION_ID = "rl"
TITLE = {"en": "RL end-to-end (Miles)", "zh": "RL 端到端（Miles）"}
# A verdict as one of the statuses the home page counts (build_site.py's STATUS_LABELS).
SITE_STATUS = {
    "PASS": "ok",
    "FAIL": "failed",
    "INCOMPLETE": "partial",
    "INVALID_NO_TARGET_SERVED": "not-served",
    "BASELINE_CALIBRATING": "informational",
    "NEEDS_RECHECK": "partial",
}


def sanitize(value, places: tuple[tuple[str, str], ...] = ()):
    """A result without the places it was made in: `places` first, then what SANITIZE matches."""
    if isinstance(value, str):
        for literal, replacement in places:
            value = value.replace(literal, replacement)
        for pattern, replacement in SANITIZE:
            value = pattern.sub(replacement, value)
        return value
    if isinstance(value, list):
        return [sanitize(v, places) for v in value]
    if isinstance(value, dict):
        return {sanitize(k, places): sanitize(v, places) for k, v in value.items()}
    return value


def places_of(record: dict, *results: Path) -> tuple[tuple[str, str], ...]:
    """The directories a run was made in, longest first, each with its placeholder."""
    named = [
        (record.get("out_dir"), "<results>"),
        (record.get("local_dir"), "<node-local>"),
        (record.get("aklr_root"), "<aklr>"),
        (str(BENCH), "<bench>"),
        *((str(path), "<results>") for path in results),
    ]
    if record.get("config"):
        named.append((str(Path(record["config"]).parent), "<bench>/recipes"))
    return tuple(sorted(((p, r) for p, r in named if p and len(p) > 3), key=lambda pair: -len(pair[0])))


def located(run_dir: Path, recorded: str | None) -> Path | None:
    """A file a run names by its path on the node (<results>/<stage>/<name>), in the copy that came back."""
    if not recorded:
        return None
    path = run_dir / Path(recorded).parent.name / Path(recorded).name
    return path if path.is_file() else None


def pick(source: dict | None, *names: str) -> dict:
    return {name: (source or {}).get(name) for name in names}


def pct(on, off) -> float | None:
    return round((on / off - 1) * 100, 2) if on is not None and off else None


def gpu_util_log(run_dir: Path) -> Path | None:
    return next(iter(sorted(run_dir.glob("gpu_util_*.log"))), None)


def final_gpu_util(log: Path | None, windows: dict) -> dict:
    """The job's utilization once its logger has ended: its closing line covers minutes the run itself did not see."""
    util = run_track_b.gpu_util(str(log) if log else None, {name: tuple(w) for name, w in windows.items()})
    match = re.search(r"mean GPU use ([\d.]+)% over \d+ min", util.get("logger_final_line") or "")
    util["job_mean_pct"] = float(match.group(1)) if match else util.get("mean_pct_so_far")
    return util


# ------------------------------------------------------------------ a daily run as the page shows it


def arm_kpi(steady: dict | None) -> dict | None:
    """One arm's steady step: its mean time, what it is made of, and the throughput it stands for."""
    if not steady:
        return None
    parts = pick(steady, *SEGMENTS)
    step = steady.get("global_step_time_mean_s")
    whole = step is not None and None not in parts.values()
    parts["other_s"] = round(step - sum(parts.values()), 3) if whole else None
    return {
        "step_time_s": step,
        "e2e_tok_per_gpu_s": steady.get("e2e_effective_tok_per_gpu_s"),
        "mean_response_len": steady.get("mean_response_len"),
        "segments": parts,
    }


def health_lights(checks: dict) -> dict:
    lights = {
        name: {
            "status": metric.get("status"),
            "off": metric.get("off", metric.get("off_mean")),
            "on": metric.get("on", metric.get("on_mean")),
            "limits": metric.get("limits"),
        }
        for name, metric in (checks.get("4_convergence_risk_screen", {}).get("metrics") or {}).items()
    }
    hbm = checks.get("7_rollout_peak_hbm", {})
    lights["rollout_hbm"] = {
        "status": hbm.get("status", "PASS" if hbm.get("pass") else "FAIL"),
        "delta_gib": hbm.get("on_minus_off_gib"),
        **pick(hbm, "stat", "off", "on", "limits", "peak_gib", "p95_gib"),
    }
    lights["e2e_tok_per_gpu_s"] = pick(
        checks.get("6_e2e_no_regression"), "status", "off", "on", "delta_pct", "limits"
    )
    return lights


def mechanisms(checks: dict) -> dict:
    """The RL mechanisms the pair was held to; None where its recipe did not ask."""
    epochs = checks.get("3_weight_epochs_and_no_traceback")
    equal, guard = checks.get("9_weight_update_equal"), checks.get("10_r3_route_guard")
    return {
        "weight_epochs": {
            "expected": epochs.get("expected_epochs"),
            **pick(epochs, "pass", "last_epoch", "engines_per_epoch", "failure_lines"),
        }
        if epochs
        else None,
        "weight_update_equal": {
            "pass": equal.get("pass"),
            **{
                arm: pick(equal.get(arm), "requested", "compares", "unequal_tensors") for arm in ("off", "on")
            },
        }
        if equal
        else None,
        "r3_guard": pick(guard, "pass", "judged_on", "select_experts_hooked_in", "select_experts_routed", "moe_block_routes",
                         "moe_block_routes_hooked", "moe_block_ops_served", "problems") if guard else None,
    }  # fmt: skip


def step_series(run: dict | None, classes: dict) -> list[dict]:
    names = ("step", "step_time_s", "rollout_s", "abs_diff", "train_rollout_kl", "raw_reward", "kl_loss")
    return [
        {**pick(row, *names), "class": classes.get(str(row["step"]))}
        for row in (run or {}).get("per_step", [])
    ]


def e2e_view(g3: dict | None, run_json: dict[str, dict | None]) -> dict | None:
    """The pair's G3 verdict and its two run JSONs as the page shows them."""
    if not g3:
        return None
    checks, reported = g3.get("checks", {}), g3.get("reported_not_gated") or {}
    common = reported.get("common_legal_steady_steps") or {}
    arms = {arm: arm_kpi(common.get(arm)) for arm in ("off", "on")}
    off, on = arms["off"] or {}, arms["on"] or {}
    screen, gain = checks.get("4_convergence_risk_screen", {}), checks.get("8_rollout_net_gain", {})
    steady = {
        arm: (checks.get("5_steady_state", {}).get("arms") or {}).get(arm) or {} for arm in ("off", "on")
    }
    final, tail = checks.get("11_final_eval"), checks.get("12_tail_window")
    return {
        "g3_state": g3.get("state"),
        "failed_checks": g3.get("failed_checks", []),
        "regime": g3.get("regime"),
        "steady_steps": common.get("steps", []),
        "arms": arms,
        "delta_pct": {
            "step_time": pct(on.get("step_time_s"), off.get("step_time_s")),
            "e2e_tok_per_gpu_s": pct(on.get("e2e_tok_per_gpu_s"), off.get("e2e_tok_per_gpu_s")),
            "rollout_wait": pct(
                (on.get("segments") or {}).get("rollout_wait_s"),
                (off.get("segments") or {}).get("rollout_wait_s"),
            ),
        },
        "mechanisms": mechanisms(checks),
        "final_eval": pick(final, "pass", "state", "why", "delta", "dataset", "arms", "paired", "per_problem")
        if final
        else None,
        "tail_window": pick(tail, "pass", "steps", "window", "metrics", "failed", "curve", "why")
        if tail
        else None,
        "evals": reported.get("evals"),
        "eval_delayed_steps": {arm: steady[arm].get("eval_delayed_steps") for arm in ("off", "on")},
        "rollout_net_gain": pick(gain, "state", "basis"),
        "screen_positioning": screen.get("positioning"),
        "screen_alarms": screen.get("alarms", []),
        "health": health_lights(checks),
        "engine": g3.get("health"),
        "per_step": {
            arm: step_series(run, steady[arm].get("classes") or {}) for arm, run in run_json.items()
        },
    }


def sweep_view(stage: dict | None, raw: dict | None) -> dict | None:
    """The sweep's points in the protocol's order, each with its reading and each arm's median tok/s."""
    if not stage:
        return None
    board, raw = stage.get("board") or {}, raw or {}
    protocol = raw.get("protocol", {})
    kinds = {f"decode_bs{bs}": {"kind": "decode", "batch_size": bs} for bs in protocol.get("decode_bs", ())}
    kinds |= {
        p["name"]: {"kind": "prefill", **pick(p, "prompt_tokens", "requests")}
        for p in protocol.get("prefill", ())
    }
    points = []
    for name, kind in kinds.items():
        medians = {}
        for arm in ("off", "on"):
            values = [
                launch["values_tok_s"][name]
                for r in raw.get("rounds", ())
                for launch in r["launches"]
                if launch["arm"] == arm and name in launch.get("values_tok_s", {})
            ]
            medians[arm] = round(statistics.median(values), 2) if values else None
        reading = pick((board.get("points") or {}).get(name), "state", "why", "delta_pct", "ci_lo_pct", "ci_hi_pct", "mde_pct",
                       "sd_pair_pct", "sigma_calibrated_pct", "noise_ratio", "rounds_used")  # fmt: skip
        points.append({"name": name, **kind, **reading, "tok_s": medians})
    return {
        "stage_state": stage.get("state"),
        "parallel": len(stage.get("cards") or ()) > 1,
        "alerts": board.get("alerts", []),
        "problems": board.get("problems", []),
        "points": points,
        **pick(stage, "why", "cards", "wall_s"),
        **pick(board, "state", "rounds", "policy"),
    }


def served_view(summary: dict) -> dict | None:
    served = summary.get("served")
    if not served:
        return None
    ops = served.get("expected_ops") or {}
    problems = ops.get("problems") or ([ops["problem"]] if ops.get("problem") else [])
    return {
        **pick(served, "state", "registered", "qualified", "served_by_some_scheduler", "served_by_every_scheduler",
               "guard_judged_on", "operators_judged_on", "weight_epochs", "r3_guard"),
        "startup_guard_pass": (served.get("startup_guard") or {}).get("pass"),
        "problems": problems[:8],
        "evidence_run": summary.get("evidence_served"),
    }  # fmt: skip


def table_a_view(table: dict | None) -> dict | None:
    """Table A: what AKLR's dispatch decided, each distinct call once."""
    if not table:
        return None
    ops = table.get("ops") or []
    return {
        **pick(table, "from", "source", "schedulers"),
        "contracts": table.get("contracts", []),
        "ops": ops[:200],
        "ops_total": len(ops),
        "routes": (table.get("routes") or [])[:60],
    }


def table_b_view(table: dict | None) -> dict:
    """Table B: what the GPU ran in one profiler window."""
    if not table:
        return {
            "status": "NOT_RUN",
            "sample": None,
            "steady": None,
            "note": "table B is low-frequency: run_track_b.py --stages sweep,e2e,evidence makes it",
        }
    return pick(table, "status", "error", "engine_index", "after_step", "window_in_step", "num_steps", "steady", "sample",
                "window_step_class", "window_step_rollout_wait_s", "gpu_kernel_events", "distinct_symbols", "gpu_kernel_ms",
                "window_span_ms", "gpu_busy_pct_of_span", "categories", "kernels", "kernels_listed", "share_pct_listed",
                "trace_mb")  # fmt: skip


def track_b_entry(summary: dict, run_dir: Path) -> dict:
    """A daily run as one entry of the page's data (not sanitized)."""
    stages = summary.get("stages", {})
    e2e, sweep = stages.get("e2e") or {}, stages.get("sweep") or {}
    arms = e2e.get("arms") or {}
    runs = {
        arm: read_json(path) if (path := located(run_dir, recorded)) else None
        for arm, recorded in pick(e2e.get("run_json"), "off", "on").items()
    }
    raw = located(run_dir, sweep.get("raw"))
    return {
        "schema": DAILY_SCHEMA,
        "date": (summary.get("started") or "")[:10],
        "reasons": summary.get("reasons", []),
        "alerts": summary.get("alerts", []),
        "publishable": bool(summary.get("publishable")),
        "gain_card_blocked": bool(summary.get("gain_card_blocked")),
        **pick(
            summary, "run_id", "started", "ended", "wall_s", "verdict", "gain_card_blocked_because"
        ),
        "stages": {name: pick(stage, "state", "why", "wall_s") for name, stage in stages.items()},
        "env": pick(summary, "model_id", "model", "target", "topology", "aklr_sha", "bench_sha", "image", "image_digest",
                    "aiter_mode", "aiter_sha", "schemas", "node", "whitelist_verified", "seed", "run_key", "gpu_layout",
                    "config_sha256"),
        "e2e": e2e_view(e2e.get("g3"), runs),
        "sweep": sweep_view(sweep, read_json(raw) if raw else None),
        "served": served_view(summary),
        "data_order": {arm: (record or {}).get("data_order") for arm, record in arms.items()},
        "arm_windows": {arm: (record or {}).get("window") for arm, record in arms.items()},
        **pick(e2e, "cut_short", "termination"),
        "table_a": table_a_view(summary.get("table_a")),
        "table_b": table_b_view(summary.get("table_b")),
        "pair_eval": {
            arm: pick(record["fixed_eval"], "manifest", "sha256", "problems", "interval", "before_training", "settings", "scores")
            for arm, record in arms.items()
            if (record or {}).get("fixed_eval")
        } or None,
        "gpu_util": pick(summary["gpu_util"], "job_mean_pct", "minutes", "cards", "by_stage", "logger_final_line"),
    }  # fmt: skip


# ------------------------------------------------------------------ publishing


def read_latest(section: Path) -> dict:
    path = section / "rl_e2e" / "latest.json"
    return read_json(path) if path.is_file() else {"schema": LATEST_SCHEMA, "groups": {}, "last_green": {}}


def write_latest(section: Path, latest: dict, places: tuple[tuple[str, str], ...]) -> None:
    latest["updated"] = utc_now()
    write_json(section / "rl_e2e" / "latest.json", sanitize(latest, places))


def never_published(summary: dict) -> list[str]:
    """Why a run is no run of the board, whatever it measured (empty: it is one)."""
    problems = []
    if summary.get("publish") is False:
        problems.append("it is a re-test of one commit (publish: false)")
    if summary.get("measured_dir") or summary.get("schemas") not in (None, "committed"):
        problems.append("its AKLR-on arms served a measured dir, not the committed schemas")
    return problems


def copy_results(summary: dict, run_dir: Path, section: Path, tag: str, places) -> list[str]:
    """The files a run names, sanitized, under the section; their paths there."""
    stages = summary.get("stages", {})
    sweep, e2e = stages.get("sweep") or {}, stages.get("e2e") or {}
    sources = {
        f"sweeps/{tag}_sweep_off_vs_on_raw.json": located(run_dir, sweep.get("raw")),
        f"gates/{tag}_sweep_verdict.json": located(run_dir, sweep.get("verdict_file")),
        f"gates/{tag}_g3_e2e_ab.json": located(run_dir, e2e.get("verdict_file")),
        f"gates/{tag}_kineto_window.json": run_dir / "evidence" / "kineto_window.json",
        **{
            f"runs/{e2e['run_ids'][arm]}.json": located(run_dir, recorded)
            for arm, recorded in (e2e.get("run_json") or {}).items()
        },
    }
    copied = [target for target, source in sources.items() if source and source.is_file()]
    for target in copied:
        write_json(section / target, sanitize(read_json(sources[target]), places))
    slim = {k: v for k, v in summary.items() if k not in ("table_a", "table_b")}
    write_json(section / f"gates/{tag}_summary.json", sanitize(slim, places))
    return sorted([*copied, f"gates/{tag}_summary.json"])


def track_b(args: argparse.Namespace, section: Path) -> dict | None:
    """Publish a daily run; the run's record, or None where nothing of it may be published."""
    run_dir = Path(args.run_dir)
    summary, plan = read_json(run_dir / "track_b_summary.json"), read_json(args.plan)
    if summary.get("track") != "B" or summary.get("verdict") not in VERDICTS:
        raise ValueError(
            f"{run_dir}/track_b_summary.json is not a finished daily run (track {summary.get('track')}, verdict "
            f"{summary.get('verdict')}): nothing of it is published"
        )
    if problems := never_published(summary):
        print(json.dumps({"published": False, "run_id": summary["run_id"], "why": "; ".join(problems)}))
        return None
    if plan["run_key"] != summary.get("run_key"):
        raise ValueError(
            f"--plan's run key {plan['run_key'][:12]} is not the run's {str(summary.get('run_key'))[:12]}: "
            "a run is published under the key of the plan it was made from"
        )
    if plan["track"] != "track_b" or plan["model_id"] != summary["model_id"]:
        raise ValueError("--plan is of another track or model than the run")

    run_id, verdict = summary["run_id"], summary["verdict"]
    places = places_of(summary, run_dir.resolve())
    tag = f"{run_id.split('_')[0]}_track_b"
    log = gpu_util_log(run_dir)
    summary |= {"gpu_util": final_gpu_util(log, summary.get("windows") or {}), "job": args.job}
    entry = track_b_entry(summary, run_dir) | {"files": copy_results(summary, run_dir, section, tag, places)}
    if log:
        shutil.copyfile(log, section / f"gates/{tag}_gpu_util.txt")

    # A re-run of the same workflow run has the same run id: its earlier outcome is replaced, wherever it was.
    for folder in ("daily", NO_GAIN_CARD):
        (section / "rl_e2e" / folder / f"{run_id}.json").unlink(missing_ok=True)
    latest = read_latest(section)
    latest["groups"] = {k: group for k, group in latest["groups"].items() if group.get("run_id") != run_id}

    blocked = summary.get("gain_card_blocked_because")
    if verdict == "INVALID_NO_TARGET_SERVED":
        blocked = blocked or verdict
    elif summary.get("publishable") is False:
        blocked = blocked or "the run says it is not publishable"
    if blocked:
        entry["gain_card_blocked_because"] = blocked
        if (latest["last_green"].get("track_b") or {}).get("run_id") == run_id:
            del latest["last_green"]["track_b"]
    else:
        stages = summary.get("stages", {})
        latest["groups"][f"{summary['model_id']}/{summary['target']}/track_b"] = {
            "run_key": summary["run_key"],
            "run_key_parts": plan.get("run_key_parts"),
            # A red run is complete (measured again with nothing changed it is red again); one cut short is not.
            "complete": verdict in ("PASS", "FAIL")
            and all((stages.get(name) or {}).get("state") in ("PASS", "FAIL") for name in ("sweep", "e2e")),
            "verdict": verdict,
            "run_id": run_id,
            "aklr_sha": summary.get("aklr_sha"),
            "published_at": utc_now(),
            "file": f"rl_e2e/daily/{run_id}.json",
        }
        if verdict == "PASS":
            latest["last_green"]["track_b"] = {
                "aklr_sha": summary.get("aklr_sha"),
                "miles_image_digest": summary.get("image_digest"),
                "run_id": run_id,
                "at": summary.get("ended"),
            }
    file = f"rl_e2e/{NO_GAIN_CARD if blocked else 'daily'}/{run_id}.json"
    write_json(section / file, sanitize(entry, places))
    write_latest(section, latest, places)
    print(
        json.dumps(
            {"published": not blocked, "run_id": run_id, "verdict": verdict, "file": file, "why": blocked}
        )
    )
    return summary


def convergence(args: argparse.Namespace, section: Path) -> dict:
    """Judge a long run against the section's golden baselines and publish it with its verdict; the run's record."""
    record, plan = read_json(args.record), read_json(args.plan)
    run_id = record["run_id"]
    if (
        plan["track"] != "convergence"
        or (plan["model_id"], plan["arm"]) != (record["model_id"], record["arm"])
        or plan["run_key_parts"].get("seed") != record["seed"]
    ):
        raise ValueError("--plan is of another track, model, arm or seed than the run")
    if plan["run_key"] != record["run_key"]:
        raise ValueError(
            f"--plan's run key {plan['run_key'][:12]} is not the run's {str(record['run_key'])[:12]}"
        )

    previous = None
    if args.recheck_of:
        asked = section / "convergence" / f"{args.recheck_of}.json"
        if not re.fullmatch(r"[a-z0-9_.-]+", args.recheck_of) or not asked.is_file():
            raise ValueError(f"--recheck-of {args.recheck_of}: no such published long run")
        previous = read_json(asked)["verdict"]
    verdict = convergence_verdict.judge_record(
        Path(args.record),
        config=args.config,
        baselines=section / "convergence" / "baselines.json",
        role=args.role,
        register_run=args.register,
        previous=previous,
    )
    write_json(args.verdict, verdict)

    run_dir = Path(args.record).resolve().parents[1]
    places = places_of(record, run_dir)
    run_json = located(run_dir, record.get("run_json"))
    if run_json:
        write_json(section / "runs" / f"{run_id}.json", sanitize(read_json(run_json), places))
    window, log = record.get("window") or {}, gpu_util_log(run_dir)
    util = final_gpu_util(log, {"run": (window.get("start_epoch", 0), window.get("end_epoch", 0))})
    file = f"convergence/{run_id}.json"
    entry = {
        "schema": CONVERGENCE_SCHEMA,
        "date": (record.get("ended") or "")[:10],
        "job": args.job,
        "steps": record.get("steps_wanted"),
        **pick(record, "run_id", "arm", "seed", "wall_s"),
        "env": pick(record, "model_id", "model", "aklr_sha", "bench_sha", "image", "image_digest", "aiter_mode", "aiter_sha",
                    "node", "whitelist_verified", "run_key"),
        "gpu_util": pick(util, "job_mean_pct", "minutes", "by_stage", "logger_final_line"),
        "eval_sets": pick(record.get("eval"), "manifest", "sha256", "problems", "interval", "settings"),
        "verdict": verdict,
    }  # fmt: skip
    write_json(section / file, sanitize(entry, places))
    if log:
        shutil.copyfile(log, section / "convergence" / f"{run_id}_gpu_util.txt")
    latest = read_latest(section)
    latest["groups"][f"{record['model_id']}/{plan['target']}/convergence/{record['arm']}"] = {
        "run_key": record["run_key"],
        "run_key_parts": plan["run_key_parts"],
        "complete": record.get("rc") == 0 and verdict["priority"] != "P1",
        "verdict": verdict["state"],
        "run_id": run_id,
        "aklr_sha": record.get("aklr_sha"),
        "published_at": utc_now(),
        "file": file,
    }
    write_latest(section, latest, places)
    print(json.dumps({"published": True, "run_id": run_id, "state": verdict["state"], "file": file}))
    return record


# ------------------------------------------------------------------ the page's data


def run_row(path: Path) -> dict:
    """A run JSON as a row of the page's run ledger."""
    data = read_json(path)
    step, health = data["step_time_breakdown"], data["health_metrics"]
    return {
        "file": f"runs/{path.name}",
        **pick(data, "run_id", "title", "created_at", "mode", "phase", "status"),
        "node_tag": data["environment"].get("node_tag"),
        **pick(data["versions"], "aklr_enabled", "aklr_commit"),
        **pick(step, "global_step_time_mean_s", "e2e_effective_tok_per_gpu_s"),
        **pick(health, "abs_diff_mean", "train_rollout_kl_mean", "gate_pass"),
    }


def history_point(entry: dict) -> dict:
    e2e = entry.get("e2e") or {}
    arms = {arm: (e2e.get("arms") or {}).get(arm) or {} for arm in ("off", "on")}
    return {
        **pick(entry, "run_id", "date", "verdict"),
        **pick(entry["env"], "aklr_sha", "node"),
        **pick(e2e, "regime", "delta_pct"),
        "step_time_s": {arm: kpi.get("step_time_s") for arm, kpi in arms.items()},
        "e2e_tok_per_gpu_s": {arm: kpi.get("e2e_tok_per_gpu_s") for arm, kpi in arms.items()},
    }


def baseline_row(run: dict) -> dict:
    return {
        **pick(
            run, "run_id", "seed", "node", "reward_tail_mean", "abs_diff_mean", "kl_mean", "step_time_mean_s"
        ),
        "eval_final_accuracy": run["eval_final"]["accuracy"],
        "eval_points": [{"step": p["steps_trained"], "accuracy": p["accuracy"]} for p in run["eval_points"]],
        "reward_by_step": [None if v is None else round(v, 4) for v in run["reward_by_step"]],
    }


def verdict_row(entry: dict) -> dict:
    v = entry["verdict"]
    return {
        "file": f"convergence/{entry['run_id']}.json",
        **pick(entry, "run_id", "date", "arm", "seed", "steps", "wall_s"),
        **pick(entry["env"], "node", "aklr_sha"),
        **pick(v, "role", "state", "priority", "why", "comparison", "time_to_target", "health"),
        "gpu_util_pct": entry["gpu_util"]["job_mean_pct"],
        "baselines_label": v["baselines"]["label"],
        "band": v["baselines"]["band"],
        "band_lines": v["band"],
        "is_recheck": v["recheck"]["is_recheck"],
        "eval_final_accuracy": v["eval"]["final_accuracy"],
        "reward_tail_mean": v["reward"]["tail_mean"],
        "reward_by_step": v["reward"]["by_step"],
    }


def convergence_data(section: Path) -> dict:
    store = convergence_verdict.load_store(section / "convergence" / "baselines.json")
    entries = [
        read_json(p) for p in sorted((section / "convergence").glob("*.json")) if p.name != "baselines.json"
    ]
    return {
        "states": ["PASS", "BASELINE_CALIBRATING", "NEEDS_RECHECK", "FAIL"],
        "bands": [
            {
                "band": band,
                **pick(body["key"], "model_id", "steps", "image_digest", "eval_sets_sha256"),
                "needed": body["needed"],
                "count": len(body["runs"]),
                "baselines": [baseline_row(run) for run in body["runs"]],
            }
            for band, body in store["bands"].items()
        ],
        "verdicts": [verdict_row(entry) for entry in entries],
    }


def build_manifest(section: Path) -> dict:
    daily = [read_json(p) for p in (section / "rl_e2e" / "daily").glob("*.json")]
    daily.sort(key=lambda e: (e.get("started") or "", e["run_id"]))
    invalid = [read_json(p) for p in sorted((section / "rl_e2e" / NO_GAIN_CARD).glob("*.json"))]
    latest, long_runs = read_latest(section), convergence_data(section)
    ledger = [{**pick(e, "run_id", "date", "verdict"), "track": "B", **e["env"]} for e in daily]
    ledger += [
        {**pick(v, "run_id", "date", "node", "aklr_sha", "seed"), "track": "L4", "verdict": v["state"]}
        for v in long_runs["verdicts"]
    ]
    return {
        "schema_version": MANIFEST_VERSION,
        "generated_at": utc_now(),
        "project": "AKLR-RL (Qwen3.5-35B-A3B + Miles + MI355X)",
        "health_thresholds": {"max_abs_diff": 0.010, "max_train_rollout_kl": 0.0005},
        "runs": [run_row(path) for path in sorted((section / "runs").glob("*.json"))],
        "track_b": {
            "latest": daily[-1]["run_id"] if daily else None,
            "last_green": latest.get("last_green", {}).get("track_b"),
            "groups": latest.get("groups", {}),
            "history": [history_point(e) for e in daily],
            "runs": daily[-TRACK_B_RUNS_KEPT:],
            "runs_total": len(daily),
            "invalid": [
                {
                    **pick(e, "run_id", "date", "verdict", "reasons", "env", "served", "stages"),
                    "blocked_because": e.get("gain_card_blocked_because"),
                    "file": f"rl_e2e/{NO_GAIN_CARD}/{e['run_id']}.json",
                }
                for e in invalid
            ],
        },
        "convergence": long_runs,
        "env_ledger": sorted(ledger, key=lambda r: (r.get("date") or "", r["run_id"])),
    }


def render(section: Path, last_run: dict | None) -> None:
    """The page, its data, and section.json, the section's entry on the site's home page (build_site.py reads it).
    Without `last_run`, a re-render, the one on record stays."""
    manifest = build_manifest(section)
    write_json(section / "manifest.json", manifest)
    # A script, not a JSON file: the page then opens from a file:// URL too.
    (section / "data.js").write_text(
        "// Written by rl_e2e/report.py: manifest.json as the page reads it. Do not edit.\n"
        f"window.RL_MANIFEST = {json.dumps(manifest, separators=(',', ':'))};\n"
    )
    shutil.copyfile(PAGE, section / "index.html")
    groups = manifest["track_b"]["groups"]
    counts: dict[str, int] = {}
    for group in groups.values():
        status = SITE_STATUS.get(group.get("verdict"), "failed")
        counts[status] = counts.get(status, 0) + 1
    entry = section / "section.json"
    if last_run is None and entry.is_file():
        last_run = read_json(entry).get("last_run")
    write_json(
        entry,
        {
            "schema": 1,
            "id": SECTION_ID,
            "title": TITLE,
            "path": "index.html",
            "updated_at": read_latest(section).get("updated") or utc_now(),
            "last_run": last_run,
            "targets": len(groups),
            "status_counts": counts,
        },
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    daily = commands.add_parser("track-b", help="publish a daily run")
    daily.add_argument("--run-dir", required=True, help="the run's results, with track_b_summary.json")
    long_run = commands.add_parser("convergence", help="judge and publish a long run")
    long_run.add_argument("--record", required=True, help="the run's convergence_run.json")
    long_run.add_argument("--verdict", required=True, help="where its verdict is written")
    long_run.add_argument(
        "--judge", action="store_true", required=True, help="against the section's baselines"
    )
    long_run.add_argument("--role", choices=("candidate", "baseline"), default="candidate")
    long_run.add_argument("--register", action="store_true", help="a baseline: it joins its band")
    long_run.add_argument("--config", required=True, help="the recipe the run was made from")
    long_run.add_argument(
        "--recheck-of", help="the run id of the published NEEDS_RECHECK run this one re-runs"
    )
    for sub in (daily, long_run):
        sub.add_argument("--plan", required=True, help="the plan.json the run was made from")
        sub.add_argument("--job", help="the job's id, for the record")
    rebuild = commands.add_parser("manifest", help="rebuild the page and its data")
    for sub in (daily, long_run, rebuild):
        sub.add_argument("--run-url", help="the workflow run that publishes, for the site's home page")
        sub.add_argument("section", type=Path, help="rl/ in a checkout of site-data")
    args = parser.parse_args(argv)
    section = args.section
    try:
        if args.command == "manifest":
            if not any((section / name).exists() for name in ("rl_e2e", "convergence")):
                print(f"{section} holds no result; nothing to re-render")
                return 0
            commit = None
        else:
            published = (track_b if args.command == "track-b" else convergence)(args, section)
            if published is None:
                return 0
            commit = published.get("aklr_sha")
        run = None
        if args.run_url:
            run_id = args.run_url.rstrip("/").rsplit("/", 1)[-1]
            run = {"run_id": run_id, "run_url": args.run_url, "commit": commit}
        render(section, run)
        return 0
    except (OSError, ValueError, KeyError) as error:
        print(f"report: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
