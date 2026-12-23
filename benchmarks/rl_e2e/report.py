#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""What the RL runs publish: their results as files of the `rl` section of AKLR's site (the site-data branch),
the index the dashboard reads (manifest.json, schema 1.1), the dashboard's own copy of it, and the section's entry
on the site's home page.

    report.py track-b --run-dir <the job's results> --plan <plan.json> [--run-url URL] <section>   a daily run
    report.py convergence --verdict <verdict.json> --record <convergence_run.json> <section>       an L4 run
    report.py manifest <section>                      rebuild manifest.json, data.js, the page and section.json
    report.py validate <section> [--manifest FILE]    the manifest against its JSON Schema

<section> is rl/ in a checkout of site-data: .github/scripts/commit_site_data.sh hands it to the command as its
last argument and pushes what the command changed there. It is the results' root, and it holds the dashboard's
page (site/index.html, copied) with its data beside it. --results and --docs name the two apart (the tests do).

track-b reads <run-dir>/track_b_summary.json and the files it names, takes out what must not be published
(a run's own directories, shared-storage and node-local paths, addresses), and writes under the results' root

    rl_e2e/daily/<run id>.json      the run as the dashboard shows it (KPI, the five parts of a step, the
                                    sweep's points with their intervals, the health lights, table A and
                                    table B, the utilization of the job)
    gates/<stamp>_track_b_*.json    the summary, the G3 verdict, the sweep verdict, the A/A comparison
    sweeps/<stamp>_*_raw.json       the sweep's and the A/A run's raw measurements
    runs/<run id>.json              the two arms' run JSONs
    rl_e2e/latest.json              the published groups by run key (what plan.py skips on), and `last_green`:
                                    the commit and image of the last PASS, the start of the range triage.py
                                    looks in when a later run is red

Four rules decide what is published. A run has a gain card only if its timed AKLR-on arm is itself shown to have
served what the recipe registers: one whose arm served none of it (INVALID_NO_TARGET_SERVED), or whose arm carries
no op-level trace of its own (NOT_JUDGED: another run's trace is not evidence of it), is kept under
rl_e2e/no_gain_card/, named in the manifest's `track_b.invalid`, and enters neither the history nor latest.json's
groups. A re-test of one commit (`publish: false` in its summary, or --no-publish), and any run whose AKLR-on arms
served schemas that are not committed (a measured dir), writes nothing here, whatever it is called with. A run is
published under the run key of its own plan: a plan whose key is not the run's is refused. A run that is FAIL is
published as it is, red: the board shows what happened; it does not move `last_green`.

The dashboard (site/index.html) is one file with no network access of its own: it reads `window.RL_MANIFEST` from
data.js, which `manifest` writes beside it. That works on the Pages site, from a file:// URL and from
`python3 -m http.server`.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import statistics
import sys
import time
from pathlib import Path

# benchmarks/rl_e2e: recipes/, gates/, runners/, profilers/ and site/ are under it
REPO = Path(__file__).resolve().parent
if str(REPO.parent) not in sys.path:  # started by its path, as in a pod: benchmarks/ holds the packages
    sys.path.insert(0, str(REPO.parent))
MANIFEST_VERSION = "1.1.0"
# Track B runs the manifest carries whole (the newest): an older run stays in the history line, in the ledger and
# in its own file under results/rl_e2e/daily/, so that the dashboard's data does not grow by a run a day for ever
TRACK_B_RUNS_KEPT = 30
LATEST_SCHEMA = "rl_e2e/latest/1"
DAILY_SCHEMA = "rl_e2e/daily/1"
SCHEMA_FILE = REPO / "gates" / "schema" / "manifest_v1_1.schema.json"
INVALID_NO_TARGET = "INVALID_NO_TARGET_SERVED"
NO_GAIN_CARD = "no_gain_card"  # results/rl_e2e/<this>/: runs that are on record and are no gain card
SEGMENTS = ("rollout_wait_s", "actor_update_s", "ref_logprob_s", "weight_sync_s", "other_s")

# What a result must not carry to a public site: where it was made. A run's own directories are replaced by name
# (places_of); these catch what is left: shared storage, a node's own disks, addresses.
SANITIZE = (
    (re.compile(r"/shared_nfs/[\w.\-/]+"), "<shared>"),
    (re.compile(r"/mnt/[\w.\-]+/[\w.\-/]+"), "<node-local>"),
    (re.compile(r"/workspace/aklr\b"), "<aklr>"),
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "<ip>"),
    # a node's tag keeps its kind and loses its number: which node of the cluster it was is not published
    (re.compile(r"\b(mi\d{3}x-[a-z]+)-\d{2,4}\b"), r"\1"),
)
# The section of AKLR's site (the site-data branch, .github/scripts/build_site.py) this publishes into: the
# results' root, the dashboard's page and data, and section.json for the home page.
SECTION_ID = "rl"
TITLE = {"en": "RL end-to-end (Miles)", "zh": "RL 端到端（Miles）"}
PAGE = REPO / "site" / "index.html"
# a group's verdict as one of the statuses the home page counts (build_site.py's STATUS_LABELS)
SITE_STATUS = {
    "PASS": "ok",
    "FAIL": "failed",
    "INCOMPLETE": "partial",
    INVALID_NO_TARGET: "not-served",
    "BASELINE_CALIBRATING": "informational",
    "NEEDS_RECHECK": "partial",
}


def sanitize(value, places: tuple[tuple[str, str], ...] = ()):
    """A result without the places it was made in: `places` (a run's own directories, each with what stands for it),
    then paths of the node and of shared storage, host names, addresses."""
    if isinstance(value, str):
        for literal, replacement in places:
            value = value.replace(literal, replacement)
        for pattern, replacement in SANITIZE:
            value = pattern.sub(replacement, value)
        return value
    if isinstance(value, list):
        return [sanitize(v, places) for v in value]
    if isinstance(value, dict):
        return {
            sanitize(k, places) if isinstance(k, str) else k: sanitize(v, places) for k, v in value.items()
        }
    return value


def places_of(record: dict, *more: str | None) -> tuple[tuple[str, str], ...]:
    """The directories a summary says it was made in, longest first, each with its placeholder."""
    named = [(record.get("out_dir"), "<results>"), (record.get("local_dir"), "<node-local>"), (record.get("aklr_root"), "<aklr>"),
             (str(REPO), "<bench>"), *((path, "<results>") for path in more)]  # fmt: skip
    if record.get("config"):  # the recipe the run read, wherever the job's copy of this repository was
        named.append((str(Path(record["config"]).parent), "<bench>/recipes"))
    return tuple(sorted(((p, r) for p, r in named if p and len(p) > 3), key=lambda pair: -len(pair[0])))


def read_json(path: Path):
    return json.loads(Path(path).read_text())


def write_json(path: Path, payload, *, indent: int | None = 1) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=indent, sort_keys=True, separators=None if indent else (",", ":")) + "\n"
    )
    tmp.replace(path)


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def located(summary_dir: Path, recorded: str | None, out_dir: str | None) -> Path | None:
    """A file a summary names, under the copy of the run's directory the summary was read from."""
    if not recorded:
        return None
    path = Path(recorded)
    if out_dir:
        try:
            return summary_dir / path.relative_to(out_dir)
        except ValueError:
            pass
    return path if path.is_file() else summary_dir / path.name


# ------------------------------------------------------------------ a Track B run as the dashboard shows it


def arm_kpi(steady: dict | None) -> dict | None:
    """One arm's steady step: its mean time, what it is made of, and the throughput it stands for."""
    if not steady:
        return None
    parts = {name: steady.get(name) for name in SEGMENTS[:-1]}
    step = steady.get("global_step_time_mean_s")
    known = [v for v in parts.values() if v is not None]
    parts["other_s"] = round(step - sum(known), 3) if step is not None and len(known) == len(parts) else None
    return {"step_time_s": step, "e2e_tok_per_gpu_s": steady.get("e2e_effective_tok_per_gpu_s"),
            "mean_response_len": steady.get("mean_response_len"), "segments": parts}  # fmt: skip


def pct(on, off) -> float | None:
    return round((on / off - 1) * 100, 2) if on is not None and off else None


def e2e_view(g3: dict | None, run_json: dict[str, dict | None]) -> dict | None:
    if not g3:
        return None
    checks = g3.get("checks", {})
    common = (g3.get("reported_not_gated") or {}).get("common_legal_steady_steps") or {}
    arms = {arm: arm_kpi(common.get(arm)) for arm in ("off", "on")}
    screen = checks.get("4_convergence_risk_screen", {})
    hbm = checks.get("7_rollout_peak_hbm", {})
    e2e = checks.get("6_e2e_no_regression", {})
    gain = checks.get("8_rollout_net_gain", {})
    steady = checks.get("5_steady_state", {})
    lights = {name: {"status": metric.get("status"), "off": metric.get("off", metric.get("off_mean")),
                     "on": metric.get("on", metric.get("on_mean")), "limits": metric.get("limits")}
              for name, metric in (screen.get("metrics") or {}).items()}  # fmt: skip
    lights["rollout_hbm"] = {"status": hbm.get("status", "PASS" if hbm.get("pass") else "FAIL"), "stat": hbm.get("stat"),
                             "off": hbm.get("off"), "on": hbm.get("on"), "delta_gib": hbm.get("on_minus_off_gib"),
                             "limits": hbm.get("limits"), "peak_gib": hbm.get("peak_gib"), "p95_gib": hbm.get("p95_gib")}  # fmt: skip
    lights["e2e_tok_per_gpu_s"] = {"status": e2e.get("status"), "off": e2e.get("off"), "on": e2e.get("on"),
                                   "delta_pct": e2e.get("delta_pct"), "limits": e2e.get("limits")}  # fmt: skip
    series = {}
    for arm, run in run_json.items():
        classes = ((steady.get("arms") or {}).get(arm) or {}).get("classes") or {}
        series[arm] = [{"step": row["step"], "step_time_s": row.get("step_time_s"), "rollout_s": row.get("rollout_s"),
                        "abs_diff": row.get("abs_diff"), "train_rollout_kl": row.get("train_rollout_kl"),
                        "raw_reward": row.get("raw_reward"), "kl_loss": row.get("kl_loss"), "class": classes.get(str(row["step"]))}
                       for row in (run or {}).get("per_step", [])]  # fmt: skip
    off, on = arms["off"] or {}, arms["on"] or {}
    epochs, equal, guard = (checks.get(name) or {} for name in ("3_weight_epochs_and_no_traceback", "9_weight_update_equal",
                                                                 "10_r3_route_guard"))  # fmt: skip
    final, tail = checks.get("11_final_eval"), checks.get("12_tail_window")
    return {
        # the RL mechanisms of the pair, each checked on its own logs at no cost to a steady step; None: not asked for
        "mechanisms": {
            "weight_epochs": {"pass": epochs.get("pass"), "expected": epochs.get("expected_epochs"),
                              "last_epoch": epochs.get("last_epoch"), "engines_per_epoch": epochs.get("engines_per_epoch"),
                              "failure_lines": epochs.get("failure_lines")} if epochs else None,
            "weight_update_equal": {"pass": equal.get("pass"), **{arm: {k: (equal.get(arm) or {}).get(k) for k in (
                "requested", "compares", "unequal_tensors")} for arm in ("off", "on")}} if equal else None,
            "r3_guard": {k: guard.get(k) for k in ("pass", "judged_on", "select_experts_hooked_in", "select_experts_routed",
                                                   "moe_block_routes", "moe_block_routes_hooked", "moe_block_ops_served",
                                                   "problems")} if guard else None,
        },
        # the fixed eval after the last step of each arm, AKLR on against off problem by problem
        "final_eval": {k: final.get(k) for k in ("pass", "state", "why", "delta", "dataset", "arms", "paired",
                                                 "per_problem")} if final else None,
        # the last steps' window means and the reward curve by blocks of steps: a tolerance, never step against step
        "tail_window": {k: tail.get(k) for k in ("pass", "steps", "window", "metrics", "failed", "curve", "why")} if tail else None,
        # when each arm's evals ran and what they held the engines for; the steps an eval delayed are no steady steps
        "evals": (g3.get("reported_not_gated") or {}).get("evals"),
        "eval_delayed_steps": {arm: ((steady.get("arms") or {}).get(arm) or {}).get("eval_delayed_steps") for arm in ("off", "on")},
        "g3_state": g3.get("state"),
        "failed_checks": g3.get("failed_checks", []),
        # which side limits a steady step: rollout_bound (the trainer waits for the engines) or train_bound
        "regime": g3.get("regime"),
        "steady_steps": common.get("steps", []),
        "arms": arms,
        "delta_pct": {"step_time": pct(on.get("step_time_s"), off.get("step_time_s")),
                      "e2e_tok_per_gpu_s": pct(on.get("e2e_tok_per_gpu_s"), off.get("e2e_tok_per_gpu_s")),
                      "rollout_wait": pct((on.get("segments") or {}).get("rollout_wait_s"), (off.get("segments") or {}).get("rollout_wait_s"))},
        "rollout_active": {"status": gain.get("rollout_active_status"),
                           **{arm: (g3.get("rollout_active_tok_per_gpu_s") or {}).get(arm, {}).get("value") for arm in ("off", "on")}},
        "rollout_net_gain": {"state": gain.get("state"), "basis": gain.get("basis")},
        "screen_positioning": screen.get("positioning"),
        "screen_alarms": screen.get("alarms", []),
        "not_logged": screen.get("not_logged", []),
        "health": lights,
        "engine": g3.get("health"),
        "per_step": series,
    }  # fmt: skip


def point_meta(name: str, protocol: dict) -> dict:
    if name.startswith("decode_bs"):
        return {"kind": "decode", "batch_size": int(name.removeprefix("decode_bs"))}
    prefill = next((p for p in protocol.get("prefill", ()) if p["name"] == name), {})
    return {
        "kind": "prefill",
        "prompt_tokens": prefill.get("prompt_tokens"),
        "requests": prefill.get("requests"),
    }


def sweep_view(stage: dict | None, raw: dict | None) -> dict | None:
    """The sweep's points in the protocol's order, each with its state, interval and MDE, and each arm's median tok/s."""
    if not stage:
        return None
    board = stage.get("board") or {}
    points = []
    protocol = (raw or {}).get("protocol", {})
    names = [f"decode_bs{bs}" for bs in protocol.get("decode_bs", ())] + [
        p["name"] for p in protocol.get("prefill", ())
    ]
    for name in names or sorted(board.get("points", {})):
        point = (board.get("points") or {}).get(name, {})
        medians = {}
        for arm in ("off", "on"):
            values = [launch["values_tok_s"][name] for r in (raw or {}).get("rounds", ()) for launch in r["launches"]
                      if launch["arm"] == arm and name in launch.get("values_tok_s", {})]  # fmt: skip
            medians[arm] = round(statistics.median(values), 2) if values else None
        points.append({"name": name, **point_meta(name, protocol), **{k: point.get(k) for k in (
            "state", "why", "delta_pct", "ci_lo_pct", "ci_hi_pct", "mde_pct", "sd_pair_pct", "sigma_calibrated_pct",
            "noise_ratio", "rounds_used")}, "tok_s": medians})  # fmt: skip
    return {"stage_state": stage.get("state"), "state": board.get("state"), "why": stage.get("why"),
            "rounds": board.get("rounds"), "cards": stage.get("cards"), "parallel": len(stage.get("cards") or ()) > 1,
            "alerts": board.get("alerts", []), "policy": board.get("policy"), "wall_s": stage.get("wall_s"),
            "problems": board.get("problems", []), "points": points}  # fmt: skip


def aa_view(stage: dict | None, compared: dict | None) -> dict | None:
    if not stage:
        return None
    rows = [{"name": name, **{k: row.get(k) for k in ("committed_sigma_pct", "new_sigma_pct", "ratio_new_over_committed",
                                                      "band_95", "within_band", "new_bias_pct", "new_bias_ci95_pct",
                                                      "new_bias_ci_holds_zero", "new_max_abs_pair_pct", "new_n_pairs",
                                                      "committed_n_pairs")}}
            for name, row in ((compared or {}).get("points") or {}).items()]  # fmt: skip
    return {"state": stage.get("state"), "why": stage.get("why"), "rounds": (compared or {}).get("rounds"),
            "cards": stage.get("cards"), "wall_s": stage.get("wall_s"),
            "update_recommended": stage.get("update_recommended"), "reasons": stage.get("reasons", []),
            "false_positives_under_committed": (compared or {}).get("false_positives_under_committed", []),
            "points": rows}  # fmt: skip


def track_b_entry(summary: dict, summary_dir: Path) -> dict:
    """A Track B summary as one entry of the dashboard's data."""
    stages = summary.get("stages", {})
    out_dir = summary.get("out_dir")
    e2e = stages.get("e2e") or {}
    runs = {arm: (read_json(p) if (p := located(summary_dir, (e2e.get("run_json") or {}).get(arm), out_dir)) and p.is_file() else None)
            for arm in ("off", "on")}  # fmt: skip
    raw_path = located(summary_dir, (stages.get("sweep") or {}).get("raw"), out_dir)
    raw = read_json(raw_path) if raw_path and raw_path.is_file() else None
    compare_path = located(summary_dir, (stages.get("aa") or {}).get("compare_file"), out_dir)
    compared = read_json(compare_path) if compare_path and compare_path.is_file() else None
    served = summary.get("served") or {}
    a, b = summary.get("table_a") or {}, summary.get("table_b") or {}
    evidence = stages.get("evidence") or {}
    util = summary.get("gpu_util") or {}
    entry = {
        "schema": DAILY_SCHEMA,
        "run_id": summary["run_id"],
        "date": (summary.get("started") or "")[:10],
        "started": summary.get("started"),
        "ended": summary.get("ended"),
        "wall_s": summary.get("wall_s"),
        "verdict": summary["verdict"],
        "reasons": summary.get("reasons", []),
        "alerts": summary.get("alerts", []),
        "publishable": bool(summary.get("publishable")),
        "gain_card_blocked": bool(summary.get("gain_card_blocked")),
        "stages": {name: {"state": stage.get("state"), "why": stage.get("why"), "wall_s": stage.get("wall_s")}
                   for name, stage in stages.items()},
        "env": {k: summary.get(k) for k in ("model_id", "model", "target", "topology", "aklr_sha", "bench_sha", "image",
                                            "image_digest", "aiter_mode", "aiter_sha", "schemas", "node",
                                            "whitelist_verified", "seed", "run_key", "gpu_layout", "config_sha256")},
        "e2e": e2e_view(e2e.get("g3"), runs),
        "sweep": sweep_view(stages.get("sweep"), raw),
        "aa": aa_view(stages.get("aa"), compared),
        "served": ({k: served.get(k) for k in ("state", "registered", "qualified", "served_by_some_scheduler",
                                               "served_by_every_scheduler", "guard_judged_on", "operators_judged_on",
                                               "weight_epochs", "r3_guard")}
                   | {"startup_guard_pass": (served.get("startup_guard") or {}).get("pass"),
                      "problems": ((served.get("expected_ops") or {}).get("problems")
                                   or list(filter(None, [(served.get("expected_ops") or {}).get("problem")])))[:8],
                      # the evidence run's engines, beside: never what the timed arm is judged on
                      "evidence_run": summary.get("evidence_served")}) if served else None,
        "gain_card_blocked_because": summary.get("gain_card_blocked_because"),
        "data_order": {arm: (record or {}).get("data_order") for arm, record in ((e2e.get("arms") or {}).items())},
        "arm_windows": {arm: (record or {}).get("window") for arm, record in ((e2e.get("arms") or {}).items())},
        "cut_short": e2e.get("cut_short"), "termination": e2e.get("termination"),
        # table A: what AKLR's dispatch decided, each distinct call once (its own trace)
        "table_a": {"from": a.get("from"), "source": a.get("source"), "schedulers": a.get("schedulers"),
                    "contracts": a.get("contracts", []), "ops": (a.get("ops") or [])[:200],
                    "ops_total": len(a.get("ops") or []), "routes": (a.get("routes") or [])[:60]} if a else None,
        # table B: what the GPU ran in one short profiler window: calls and share of GPU time by kernel symbol
        "table_b": {k: b.get(k) for k in ("status", "error", "engine_index", "after_step", "window_in_step", "num_steps",
                                          "steady", "sample", "window_step_class", "window_step_rollout_wait_s",
                                          "gpu_kernel_events", "distinct_symbols", "gpu_kernel_ms", "window_span_ms",
                                          "gpu_busy_pct_of_span", "categories", "kernels", "kernels_listed",
                                          "share_pct_listed", "trace_mb")} if b else
                   # no evidence run in the daily job: table B is made on request, not every day
                   {"status": "NOT_RUN", "sample": None, "steady": None,
                    "note": "table B is low-frequency: run_track_b.py --stages sweep,e2e,evidence makes it"},
        # the evidence run's eval, when that run was asked for (the pair's own eval is e2e.final_eval)
        "fixed_eval": evidence.get("fixed_eval"),
        "pair_eval": {arm: {k: ((record or {}).get("fixed_eval") or {}).get(k) for k in (
            "manifest", "sha256", "problems", "interval", "before_training", "settings", "scores")}
            for arm, record in (e2e.get("arms") or {}).items() if (record or {}).get("fixed_eval")} or None,
        "resumed_from": ({k: (summary.get("resumed_from") or {}).get(k) for k in ("run_id", "node", "stages", "not_taken")}
                         if summary.get("resumed_from") else None),
        "gpu_util": {"job_mean_pct": util.get("job_mean_pct", util.get("mean_pct_so_far")), "minutes": util.get("minutes"),
                     "cards": util.get("cards"), "by_stage": util.get("by_stage"), "logger_final_line": util.get("logger_final_line")},
    }  # fmt: skip
    return sanitize(entry, places_of(summary, str(summary_dir.resolve())))


def final_gpu_util(log: Path | None, summary: dict) -> dict:
    """The job's utilization once its logger has ended: every minute it wrote, and its own closing line."""
    from rl_e2e import run_track_b

    windows = {name: tuple(pair) for name, pair in (summary.get("windows") or {}).items()}
    util = run_track_b.gpu_util(str(log) if log else None, windows)
    match = re.search(r"mean GPU use ([\d.]+)% over (\d+) min", util.get("logger_final_line") or "")
    if match:
        util["job_mean_pct"], util["job_minutes"] = float(match.group(1)), int(match.group(2))
    else:
        util["job_mean_pct"] = util.get("mean_pct_so_far")
    return util


def publish_latest(results: Path, entry: dict, summary: dict) -> dict:
    """latest.json after this run: its group under its run key, and last_green when it passed."""
    path = results / "rl_e2e" / "latest.json"
    latest = read_json(path) if path.is_file() else {"schema": LATEST_SCHEMA, "groups": {}, "last_green": {}}
    key = f"{summary['model_id']}/{summary['target']}/track_b"
    plan_parts = None
    latest["groups"][key] = {
        "run_key": summary.get("run_key"),
        # complete: every gating stage ran to a verdict. A run that is red is complete: measuring it again
        # with nothing changed would be red again; a run cut short is not
        "complete": summary["verdict"] in ("PASS", "FAIL")
        and all(
            (summary.get("stages", {}).get(name) or {}).get("state") in ("PASS", "FAIL")
            for name in ("sweep", "e2e")
        ),
        "verdict": summary["verdict"],
        "run_id": summary["run_id"],
        "aklr_sha": summary.get("aklr_sha"),
        "published_at": utc_now(),
        "file": f"rl_e2e/daily/{summary['run_id']}.json",
        "run_key_parts": plan_parts,
    }
    if summary["verdict"] == "PASS":
        latest["last_green"]["track_b"] = {"aklr_sha": summary.get("aklr_sha"), "miles_image_digest": summary.get("image_digest"),
                                           "run_id": summary["run_id"], "at": summary.get("ended")}  # fmt: skip
    latest["updated"] = utc_now()
    write_json(path, sanitize(latest, places_of(summary)))
    return latest


def track_b(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    summary = read_json(run_dir / (args.summary_name or "track_b_summary.json"))
    if summary.get("track") != "B":
        print("report: not a Track B summary", file=sys.stderr)
        return 2
    results = Path(args.results)
    stamp = args.stamp or summary["run_id"].split("_")[0]
    out_dir = summary.get("out_dir")
    gpu_log = (
        Path(args.gpu_util_log)
        if args.gpu_util_log
        else next(iter(sorted(run_dir.glob("gpu_util_*.log"))), None)
    )
    summary["gpu_util"] = final_gpu_util(gpu_log, summary)
    for name, measured in ((summary.get("resumed_from") or {}).get("gpu_util_by_stage") or {}).items():
        if measured:  # a stage taken over from a run that was cut short: its minutes are that job's
            summary["gpu_util"].setdefault("by_stage", {})[name] = {**measured, "job": "resumed_from"}
    if args.job:
        summary["job"] = args.job
    entry = track_b_entry(summary, run_dir)
    # a re-test is never published: said by the run (publish: false), by the caller, or by what the run served from
    retest = [why for why, is_one in (
        ("--no-publish", args.no_publish), ("the summary says publish: false", summary.get("publish") is False),
        ("its AKLR-on arms served a measured dir, not the committed schemas", bool(summary.get("measured_dir"))
         or summary.get("schemas") not in (None, "committed"))) if is_one]  # fmt: skip
    if retest:
        print(json.dumps({"published": False, "why": "a re-test of one commit is never published: " + "; ".join(retest),
                          "run_id": summary["run_id"]}))  # fmt: skip
        return 0
    plan = read_json(args.plan) if args.plan else None
    if plan is not None and plan.get("run_key") != summary.get("run_key"):
        raise ValueError(
            f"--plan's run key {str(plan.get('run_key'))[:12]} is not the run's {str(summary.get('run_key'))[:12]}: "
            "a run is published under the key of the plan it was made from"
        )
    if plan is not None and (
        plan.get("track") != "track_b" or plan.get("model_id") != summary.get("model_id")
    ):
        raise ValueError("--plan is of another track or model than the run")
    stages = summary.get("stages", {})
    places = places_of(summary, str(run_dir.resolve()))
    copies = []  # (source, destination under results/)
    tag = f"{stamp}_track_b"
    for name, recorded, target in (
        ("sweep raw", (stages.get("sweep") or {}).get("raw"), f"sweeps/{tag}_sweep_off_vs_on_raw.json"),
        ("sweep verdict", (stages.get("sweep") or {}).get("verdict_file"), f"gates/{tag}_sweep_verdict.json"),
        ("aa raw", (stages.get("aa") or {}).get("raw"), f"sweeps/{stamp}_aa_off_vs_off_parallel_raw.json"),
        ("aa compare", (stages.get("aa") or {}).get("compare_file"), f"gates/{tag}_aa_compare.json"),
        ("g3 verdict", (stages.get("e2e") or {}).get("verdict_file"), f"gates/{tag}_g3_e2e_ab.json"),
        ("kineto", str(run_dir / "evidence" / "kineto_window.json"), f"gates/{tag}_kineto_window.json"),
        *((f"run {arm}", path, f"runs/{(stages.get('e2e') or {}).get('run_ids', {}).get(arm)}.json")
          for arm, path in ((stages.get("e2e") or {}).get("run_json") or {}).items()),
    ):  # fmt: skip
        source = located(run_dir, recorded, out_dir)
        if source and source.is_file():
            write_json(results / target, sanitize(read_json(source), places))
            copies.append(target)
    slim = {k: v for k, v in summary.items() if k not in ("table_a", "table_b")}
    write_json(results / f"gates/{tag}_summary.json", sanitize(slim, places))
    if gpu_log and gpu_log.is_file():
        (results / "gates").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(gpu_log, results / f"gates/{tag}_gpu_util.txt")
    entry["files"] = sorted([*copies, f"gates/{tag}_summary.json"])
    blocked = summary.get("gain_card_blocked_because") or (
        INVALID_NO_TARGET if summary["verdict"] == INVALID_NO_TARGET else None
    )
    if blocked or summary.get("publishable") is False:
        # no gain card: kept apart, named in the manifest, out of the history and out of latest.json's groups
        entry["gain_card_blocked_because"] = blocked or "the run says it is not publishable"
        (results / "rl_e2e" / "daily" / f"{summary['run_id']}.json").unlink(missing_ok=True)
        write_json(results / "rl_e2e" / NO_GAIN_CARD / f"{summary['run_id']}.json", entry)
        latest_path = results / "rl_e2e" / "latest.json"
        if (
            latest_path.is_file()
        ):  # a run published before it was known to be no gain card leaves the groups again
            latest = read_json(latest_path)
            for key in [
                k for k, group in latest.get("groups", {}).items() if group.get("run_id") == summary["run_id"]
            ]:
                del latest["groups"][key]
            if (latest.get("last_green", {}).get("track_b") or {}).get("run_id") == summary["run_id"]:
                del latest["last_green"]["track_b"]
            write_json(latest_path, latest)
        print(json.dumps({"published": False, "why": entry["gain_card_blocked_because"],
                          "kept": f"rl_e2e/{NO_GAIN_CARD}/{summary['run_id']}.json"}))  # fmt: skip
        return 0
    write_json(results / "rl_e2e" / "daily" / f"{summary['run_id']}.json", entry)
    latest = publish_latest(results, entry, summary)
    if plan:
        key = f"{summary['model_id']}/{summary['target']}/track_b"
        latest["groups"][key]["run_key_parts"] = plan.get("run_key_parts")
        write_json(results / "rl_e2e" / "latest.json", sanitize(latest, places))
    print(json.dumps({"published": True, "run_id": summary["run_id"], "verdict": summary["verdict"],
                      "daily": f"rl_e2e/daily/{summary['run_id']}.json", "files": len(entry["files"]),
                      "gpu_util_pct": summary["gpu_util"].get("job_mean_pct")}))  # fmt: skip
    return 0


# ------------------------------------------------------------------ an L4 run


def judged(args: argparse.Namespace) -> None:
    """--judge: the long run's verdict made here, against the golden baselines the results hold
    (convergence/baselines.json), and written to --verdict. A golden baseline (--role baseline --register) joins
    its band in that store, which is then published with the run: the store and the run that changed it are one
    commit of site-data."""
    from rl_e2e import convergence_verdict

    command = ["judge", "--record", args.record, "--baselines", str(Path(args.results) / "convergence" / "baselines.json"),
               "--role", args.role, "--out-json", args.verdict]  # fmt: skip
    if args.config:
        command += ["--config", args.config]
    if args.register:
        command.append("--register")
    if args.recheck_of:
        # the NEEDS_RECHECK verdict this run is the re-run of, as it was published with its run
        previous = Path(args.results) / "convergence" / f"{args.recheck_of}.json"
        if not re.fullmatch(r"[a-z0-9_.-]+", args.recheck_of) or not previous.is_file():
            raise ValueError(f"--recheck-of {args.recheck_of}: no such published long run")
        asked = Path(args.verdict).with_name("recheck_of_verdict.json")
        write_json(asked, read_json(previous)["verdict"])
        command += ["--recheck-of", str(asked)]
    # 2 is a run that could not be judged; every other exit code is a verdict's (convergence_verdict.py, EXIT)
    if convergence_verdict.main(command) == 2 or not Path(args.verdict).is_file():
        raise ValueError("the long run could not be judged: nothing of it is published")


def convergence(args: argparse.Namespace) -> int:
    if args.judge:
        judged(args)
    verdict, record = read_json(args.verdict), read_json(args.record)
    results = Path(args.results)
    record_dir = Path(args.record).resolve().parent
    run_path = located(
        record_dir, record.get("run_json"), record.get("out_dir") and str(Path(record["out_dir"]) / "l4")
    )
    places = places_of(record, str(record_dir), str(record_dir.parent))
    if run_path and run_path.is_file():
        write_json(results / "runs" / f"{record['run_id']}.json", sanitize(read_json(run_path), places))
    gpu_log = Path(args.gpu_util_log) if args.gpu_util_log else None
    util = final_gpu_util(gpu_log, {"windows": {"run": [(record.get("window") or {}).get("start_epoch", 0),
                                                        (record.get("window") or {}).get("end_epoch", 0)]}})  # fmt: skip
    entry = {
        "schema": "rl_e2e/convergence/1",
        "run_id": record["run_id"],
        "date": (record.get("ended") or "")[:10],
        "job": args.job,
        "arm": record.get("arm"), "seed": record.get("seed"), "steps": record.get("steps_wanted"),
        "env": {k: record.get(k) for k in ("model_id", "model", "aklr_sha", "bench_sha", "image", "image_digest",
                                           "aiter_mode", "aiter_sha", "node", "whitelist_verified", "run_key")},
        "wall_s": record.get("wall_s"),
        "gpu_util": {"job_mean_pct": util.get("job_mean_pct"), "minutes": util.get("minutes"),
                     "by_stage": util.get("by_stage"), "logger_final_line": util.get("logger_final_line")},
        "eval_sets": {k: (record.get("eval") or {}).get(k) for k in ("manifest", "sha256", "problems", "interval", "settings")},
        "verdict": verdict,
    }  # fmt: skip
    write_json(results / "convergence" / f"{record['run_id']}.json", sanitize(entry, places))
    plan = read_json(args.plan) if args.plan else None
    rekeyed = None
    if plan:
        if (
            plan.get("track") != "convergence"
            or plan.get("model_id") != record.get("model_id")
            or plan.get("arm") != record.get("arm")
            or (plan.get("run_key_parts") or {}).get("seed") != record.get("seed")
        ):
            raise ValueError("--plan is of another track, model, arm or seed than the run")
        if plan["run_key"] != record.get("run_key"):
            # the run's own key is not the plan's: only where the key's definition moved since the run, and said so
            if not args.rekey_reason:
                raise ValueError(
                    f"--plan's run key {plan['run_key'][:12]} is not the run's {str(record.get('run_key'))[:12]} "
                    "(--rekey-reason says why a run is published under a key made after it)"
                )
            rekeyed = {"run_key_as_run": record.get("run_key"), "reason": args.rekey_reason}
            record = {**record, "run_key": plan["run_key"]}
    if record.get("run_key"):
        # the long run's group, by its run key: what a weekly plan (rl_e2e/plan.py --track convergence) skips on
        import yaml

        target = (
            yaml.safe_load((REPO / "recipes" / "rl_e2e.yaml").read_text())["models"].get(record["model_id"])
            or {}
        ).get("target", "?")
        path = results / "rl_e2e" / "latest.json"
        latest = (
            read_json(path) if path.is_file() else {"schema": LATEST_SCHEMA, "groups": {}, "last_green": {}}
        )
        latest["groups"].pop(
            f"{record['model_id']}/{target}/convergence", None
        )  # the key before the arms were told apart
        latest["groups"][f"{record['model_id']}/{target}/convergence/{record.get('arm')}"] = {
            "run_key": record["run_key"],
            "complete": record.get("rc") == 0 and verdict.get("priority") != "P1",
            "verdict": verdict["state"],
            "run_id": record["run_id"],
            "aklr_sha": record.get("aklr_sha"),
            "published_at": utc_now(),
            "file": f"convergence/{record['run_id']}.json",
            "run_key_parts": (plan or {}).get("run_key_parts"),
            "rekeyed": rekeyed,
        }
        latest["updated"] = utc_now()
        write_json(path, sanitize(latest, places))
    if gpu_log and gpu_log.is_file():
        shutil.copyfile(gpu_log, results / "convergence" / f"{record['run_id']}_gpu_util.txt")
    print(json.dumps({"published": True, "run_id": record["run_id"], "state": verdict["state"],
                      "baselines": verdict["baselines"].get("label"), "gpu_util_pct": util.get("job_mean_pct")}))  # fmt: skip
    return 0


# ------------------------------------------------------------------ the manifest


RUN_REQUIRED = {
    "schema_version",
    "run_id",
    "title",
    "created_at",
    "mode",
    "phase",
    "status",
    "environment",
    "versions",
    "config",
    "step_time_breakdown",
    "rollout_metrics",
    "train_metrics",
    "health_metrics",
    "per_step",
}


def run_entry(path: Path) -> dict:
    data = read_json(path)
    missing = RUN_REQUIRED - set(data)
    if missing:
        raise ValueError(f"{path} missing required schema keys: {sorted(missing)}")
    sb, tm, hm, cfg, ver = (
        data[k] for k in ("step_time_breakdown", "train_metrics", "health_metrics", "config", "versions")
    )
    return {
        "run_id": data["run_id"], "file": f"runs/{path.name}", "title": data["title"], "created_at": data["created_at"],
        "mode": data["mode"], "phase": data["phase"], "status": data["status"],
        "same_node_group": data.get("same_node_group"), "node_tag": data["environment"].get("node_tag"),
        "whitelist_verified": data["environment"].get("whitelist_verified"),
        "aklr_enabled": ver.get("aklr_enabled", False), "aklr_commit": ver.get("aklr_commit"),
        "r3_enabled": cfg.get("r3_enabled", True), "recompute": cfg.get("recompute"),
        "log_probs_backend": cfg.get("log_probs_backend"), "max_response_len": cfg.get("max_response_len"),
        "num_total_steps": sb.get("num_total_steps"),
        "global_step_time_mean_s": sb.get("global_step_time_mean_s"),
        "global_step_time_median_s": sb.get("global_step_time_median_s"),
        "actor_update_s": sb.get("actor_update_s"), "rollout_s": sb.get("rollout_s"),
        "ref_logprob_s": sb.get("ref_logprob_s"), "weight_sync_s": sb.get("weight_sync_s"),
        "env_reward_bubble_s": sb.get("env_reward_bubble_s"),
        "e2e_effective_tok_per_gpu_s": sb.get("e2e_effective_tok_per_gpu_s"), "bottleneck": sb.get("bottleneck"),
        "train_peak_hbm_gib": tm.get("train_peak_hbm_gib"), "rollout_p95_hbm_gib": tm.get("rollout_p95_hbm_gib"),
        "abs_diff_mean": hm.get("abs_diff_mean"), "train_rollout_kl_mean": hm.get("train_rollout_kl_mean"),
        "raw_reward_mean": hm.get("raw_reward_mean"), "gate_pass": hm.get("gate_pass"),
    }  # fmt: skip


def history_point(entry: dict) -> dict:
    """What the history line keeps of a daily run."""
    e2e = entry.get("e2e") or {}
    arms = e2e.get("arms") or {}
    return {
        "run_id": entry["run_id"],
        "date": entry["date"],
        "source": "track_b",
        "verdict": entry["verdict"],
        "aklr_sha": (entry.get("env") or {}).get("aklr_sha"),
        "node": (entry.get("env") or {}).get("node"),
        "regime": e2e.get("regime"),
        "step_time_s": {arm: (arms.get(arm) or {}).get("step_time_s") for arm in ("off", "on")},
        "e2e_tok_per_gpu_s": {arm: (arms.get(arm) or {}).get("e2e_tok_per_gpu_s") for arm in ("off", "on")},
        "delta_pct": e2e.get("delta_pct"),
    }


def earlier_pairs(runs: list[dict], taken: set[str]) -> list[dict]:
    """The same-node AKLR off / on pairs of the gate G3 from before the daily track: the history's first points.
    Their numbers are each arm's own gate window, not the two arms' common steady steps."""
    groups: dict[str, dict] = {}
    for run in runs:
        if (
            run["mode"] != "async"
            or not run.get("same_node_group")
            or "g3" not in run["phase"]
            or "long" in run["run_id"]
        ):
            continue
        if (
            run["run_id"] in taken
            or run.get("num_total_steps") not in (None, 12)
            or run.get("max_response_len") not in (None, 8192)
        ):
            continue
        groups.setdefault(run["same_node_group"], {})["on" if run["aklr_enabled"] else "off"] = run
    points = []
    for group, arms in sorted(groups.items()):
        if set(arms) != {"off", "on"}:
            continue
        off, on = arms["off"], arms["on"]
        points.append({
            "run_id": group, "date": on["created_at"][:10], "source": "g3_pair", "verdict": None,
            "aklr_sha": on.get("aklr_commit"), "node": on.get("node_tag"), "regime": None,
            "step_time_s": {"off": off.get("global_step_time_mean_s"), "on": on.get("global_step_time_mean_s")},
            "e2e_tok_per_gpu_s": {"off": off.get("e2e_effective_tok_per_gpu_s"), "on": on.get("e2e_effective_tok_per_gpu_s")},
            "delta_pct": {"step_time": pct(on.get("global_step_time_mean_s"), off.get("global_step_time_mean_s")),
                          "e2e_tok_per_gpu_s": pct(on.get("e2e_effective_tok_per_gpu_s"), off.get("e2e_effective_tok_per_gpu_s"))},
        })  # fmt: skip
    return points


def track_a_entries(results: Path) -> list[dict]:
    """Every Track A summary under results/gates: its verdict and each leg's light."""
    entries = []
    for path in sorted((results / "gates").glob("*track_a*summary*.json")):
        data = read_json(path)
        if data.get("track") != "A" or "legs" not in data:
            continue
        legs = [{"name": name, "kind": leg.get("kind"), "model": leg.get("model"), "state": leg.get("state"),
                 "gating": leg.get("gating", True), "gpus": leg.get("gpus"), "wall_s": leg.get("wall_s"),
                 # why a leg is not green, where the summary says: its own reason, or the checks that failed
                 "why": leg.get("reason") or leg.get("why") or "; ".join(
                     f"{step.get('kind')}: {', '.join(c for c, ok in (step.get('result', {}).get('checks') or {}).items() if ok is False) or step.get('state')}"
                     for step in leg.get("steps", ()) if step.get("state") not in ("PASS", None)) or None}
                for name, leg in data["legs"].items()]  # fmt: skip
        stamp = path.name[:8]
        entries.append({"file": f"gates/{path.name}", "run_id": data.get("run_id") or path.stem,
                        "date": f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:]}" if stamp.isdigit() else stamp,
                        "verdict": data.get("verdict"), "partial": bool(data.get("partial")),
                        "gpu_layout": data.get("gpu_layout"), "aklr_sha": data.get("aklr_sha"),
                        "aiter_mode": data.get("aiter_mode"), "node": data.get("node"),
                        "failed_legs": data.get("failed_legs", []), "legs": legs})  # fmt: skip
    return entries


def convergence_section(results: Path) -> dict:
    bands = []
    store_path = results / "convergence" / "baselines.json"
    if store_path.is_file():
        for band, body in read_json(store_path)["bands"].items():
            bands.append({
                "band": band, "model_id": body["key"].get("model_id"), "steps": body["key"].get("steps"),
                "needed": body["needed"], "count": len(body["runs"]),
                "image_digest": body["key"].get("image_digest"), "eval_sets_sha256": body["key"].get("eval_sets_sha256"),
                "baselines": [{"run_id": r["run_id"], "seed": r.get("seed"), "node": r.get("node"),
                               "eval_final_accuracy": r["eval_final"]["accuracy"], "eval_final_step": r["eval_final"]["steps_trained"],
                               "reward_tail_mean": r["reward_tail_mean"],
                               "eval_points": [{"step": p["steps_trained"], "accuracy": p["accuracy"], "by_dataset": {
                                   d: v["accuracy"] for d, v in (p.get("by_dataset") or {}).items()}} for p in r["eval_points"]],
                               "reward_by_step": [None if v is None else round(v, 4) for v in r["reward_by_step"]],
                               "abs_diff_mean": r.get("abs_diff_mean"), "kl_mean": r.get("kl_mean"),
                               "step_time_mean_s": r.get("step_time_mean_s")} for r in body["runs"]],
            })  # fmt: skip
    verdicts = []
    for path in sorted((results / "convergence").glob("*.json")):
        if path.name == "baselines.json":
            continue
        entry = read_json(path)
        if entry.get("schema") != "rl_e2e/convergence/1":
            continue
        v = entry["verdict"]
        verdicts.append({
            "file": f"convergence/{path.name}", "run_id": entry["run_id"], "date": entry.get("date"), "arm": entry.get("arm"),
            "seed": entry.get("seed"), "steps": entry.get("steps"), "role": v.get("role"), "state": v["state"],
            "priority": v.get("priority"), "why": v.get("why", []), "baselines_label": (v.get("baselines") or {}).get("label"),
            "band": (v.get("baselines") or {}).get("band"), "is_recheck": (v.get("recheck") or {}).get("is_recheck"),
            "eval_final_accuracy": (v.get("eval") or {}).get("final_accuracy"),
            "eval_points": [{"step": p["steps_trained"], "accuracy": p["accuracy"], "wall_s": p.get("wall_s"),
                             "by_dataset": {d: x["accuracy"] for d, x in (p.get("by_dataset") or {}).items()}}
                            for p in (v.get("eval") or {}).get("points", [])],
            "reward_tail_mean": (v.get("reward") or {}).get("tail_mean"), "band_lines": v.get("band"),
            "reward_by_step": (v.get("reward") or {}).get("by_step"),
            "comparison": v.get("comparison"), "time_to_target": v.get("time_to_target"), "health": v.get("health"),
            "gpu_util_pct": (entry.get("gpu_util") or {}).get("job_mean_pct"), "wall_s": entry.get("wall_s"),
            "node": (entry.get("env") or {}).get("node"), "aklr_sha": (entry.get("env") or {}).get("aklr_sha"),
        })  # fmt: skip
    return {
        "states": ["PASS", "BASELINE_CALIBRATING", "NEEDS_RECHECK", "FAIL"],
        "bands": bands,
        "verdicts": verdicts,
    }


def build_manifest(results: Path) -> dict:
    runs = [run_entry(path) for path in sorted((results / "runs").glob("*.json"))]
    daily = [read_json(p) for p in sorted((results / "rl_e2e" / "daily").glob("*.json"))]
    daily.sort(key=lambda e: (e.get("started") or "", e["run_id"]))
    invalid = [read_json(p) for p in sorted((results / "rl_e2e" / NO_GAIN_CARD).glob("*.json"))]
    latest_path = results / "rl_e2e" / "latest.json"
    latest = read_json(latest_path) if latest_path.is_file() else None
    taken = {
        rid
        for e in daily
        for rid in (
            (
                e.get("files")
                and [f.split("/")[-1].removesuffix(".json") for f in e["files"] if f.startswith("runs/")]
            )
            or []
        )
    }
    ledger = [
        {
            "run_id": e["run_id"],
            "date": e["date"],
            "track": "B",
            "verdict": e["verdict"],
            **(e.get("env") or {}),
        }
        for e in daily
    ]
    conv = convergence_section(results)
    ledger += [{"run_id": v["run_id"], "date": v.get("date"), "track": "L4", "verdict": v["state"], "node": v.get("node"),
                "aklr_sha": v.get("aklr_sha"), "seed": v.get("seed")} for v in conv["verdicts"]]  # fmt: skip
    track_a = track_a_entries(results)
    ledger += [{"run_id": a["run_id"], "date": a["date"], "track": "A", "verdict": a["verdict"], "node": a.get("node"),
                "aklr_sha": a.get("aklr_sha"), "aiter_mode": a.get("aiter_mode"), "gpu_layout": a.get("gpu_layout")} for a in track_a]  # fmt: skip
    return {
        "schema_version": MANIFEST_VERSION,
        "generated_at": utc_now(),
        "project": "AKLR-RL (Qwen3.5-35B-A3B + Miles + MI355X)",
        "health_thresholds": {"max_abs_diff": 0.010, "max_train_rollout_kl": 0.0005},
        "runs": runs,
        "track_b": {
            "latest": daily[-1]["run_id"] if daily else None,
            "last_green": ((latest or {}).get("last_green") or {}).get("track_b"),
            "groups": (latest or {}).get("groups", {}),
            # oldest first, whatever their source
            "history": sorted([*earlier_pairs(runs, taken), *(history_point(e) for e in daily)],
                              key=lambda point: (point["date"], point["source"] != "g3_pair", point["run_id"])),
            "runs": daily[-TRACK_B_RUNS_KEPT:],
            "runs_total": len(daily),
            # runs that are no gain card (the timed AKLR-on arm served nothing registered, or cannot be shown to have
            # served it): on record, not in the history. What each measured is in its own file
            "invalid": [{"run_id": e["run_id"], "date": e["date"], "verdict": e["verdict"], "reasons": e.get("reasons", []),
                         "blocked_because": e.get("gain_card_blocked_because"), "file": f"rl_e2e/{NO_GAIN_CARD}/{e['run_id']}.json",
                         "env": e.get("env"), "served": e.get("served"), "stages": e.get("stages")} for e in invalid],
        },
        "track_a": {"history": track_a},
        "convergence": conv,
        "env_ledger": sorted(ledger, key=lambda r: (r.get("date") or "", r["run_id"])),
    }  # fmt: skip


def write_manifest(results: Path, docs: Path) -> dict:
    manifest = build_manifest(results)
    problems = validate(manifest, read_json(SCHEMA_FILE))
    if problems:
        raise ValueError(f"the manifest does not hold its schema: {problems[:5]}")
    write_json(results / "manifest.json", manifest)
    # the dashboard's copy: a script, so that a page with no network access of its own can read it
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "data.js").write_text("// Written by rl_e2e/report.py manifest: manifest.json as the dashboard reads it. Do not edit.\n"
                                  "window.RL_MANIFEST = " + json.dumps(manifest, sort_keys=True, separators=(",", ":")) + ";\n")  # fmt: skip
    return manifest


# ------------------------------------------------------------------ the section of AKLR's site


def write_section(section: Path, last_run: dict | None = None) -> dict:
    """The section as .github/scripts/build_site.py reads it: the dashboard's page beside the data.js
    `write_manifest` wrote there, and section.json, the section's entry on the home page (its groups' verdicts as
    the home page's statuses, and the run that published last). `last_run` None keeps the one on record: a
    re-render publishes no run."""
    section.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(PAGE, section / "index.html")
    latest_path = section / "rl_e2e" / "latest.json"
    latest = read_json(latest_path) if latest_path.is_file() else {}
    groups = latest.get("groups") or {}
    counts: dict[str, int] = {}
    for group in groups.values():
        status = SITE_STATUS.get(group.get("verdict"), "failed")
        counts[status] = counts.get(status, 0) + 1
    summary_path = section / "section.json"
    if last_run is None and summary_path.is_file():
        last_run = read_json(summary_path).get("last_run")
    summary = {
        "schema": 1,
        "id": SECTION_ID,
        "title": dict(TITLE),
        "path": "index.html",
        "updated_at": latest.get("updated") or utc_now(),
        "last_run": last_run,
        "targets": len(groups),
        "status_counts": counts,
    }
    write_json(summary_path, summary)
    return summary


# ------------------------------------------------------------------ a JSON Schema check without a dependency


def validate(value, schema: dict, path: str = "$", root: dict | None = None) -> list[str]:
    """Why a value does not hold a JSON Schema (empty: it does). The keywords the manifest's schema uses: type,
    enum, const, required, properties, additionalProperties (false or a schema), items, minItems, $ref to
    #/$defs/<name>, anyOf."""
    root = root if root is not None else schema
    if "$ref" in schema:
        name = schema["$ref"].removeprefix("#/$defs/")
        return validate(value, root["$defs"][name], path, root)
    problems: list[str] = []
    if "anyOf" in schema:
        if not any(not validate(value, option, path, root) for option in schema["anyOf"]):
            problems.append(f"{path}: none of the alternatives holds")
        return problems
    types = schema.get("type")
    if types is not None:
        types = [types] if isinstance(types, str) else types
        checks = {"object": lambda v: isinstance(v, dict), "array": lambda v: isinstance(v, list),
                  "string": lambda v: isinstance(v, str), "boolean": lambda v: isinstance(v, bool),
                  "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
                  "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool), "null": lambda v: v is None}  # fmt: skip
        if not any(checks[t](value) for t in types):
            return [f"{path}: {type(value).__name__} is not {' or '.join(types)}"]
    if "enum" in schema and value not in schema["enum"]:
        problems.append(f"{path}: {value!r} is not one of {schema['enum']}")
    if "const" in schema and value != schema["const"]:
        problems.append(f"{path}: {value!r} is not {schema['const']!r}")
    if isinstance(value, dict):
        for name in schema.get("required", ()):
            if name not in value:
                problems.append(f"{path}: `{name}` is missing")
        properties = schema.get("properties", {})
        for name, item in value.items():
            if name in properties:
                problems += validate(item, properties[name], f"{path}.{name}", root)
            elif schema.get("additionalProperties") is False:
                problems.append(f"{path}: `{name}` is not a field of the schema")
            elif isinstance(schema.get("additionalProperties"), dict):
                problems += validate(item, schema["additionalProperties"], f"{path}.{name}", root)
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            problems.append(f"{path}: {len(value)} items, at least {schema['minItems']}")
        if "items" in schema:
            for index, item in enumerate(value):
                problems += validate(item, schema["items"], f"{path}[{index}]", root)
    return problems


def published_commit(args: argparse.Namespace) -> str | None:
    """The AKLR commit of the run a call publishes, for the home page."""
    try:
        if args.command == "track-b":
            return read_json(Path(args.run_dir) / (args.summary_name or "track_b_summary.json")).get(
                "aklr_sha"
            )
        if args.command == "convergence":
            return read_json(args.record).get("aklr_sha")
    except (OSError, ValueError):
        pass
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)

    def common(sub):
        sub.add_argument("--results", help="the results' root (default: the section)")
        sub.add_argument("--docs", help="where data.js is written (default: the section)")
        sub.add_argument(
            "--run-url", help="the workflow run that publishes, for the section's entry on the home page"
        )
        sub.add_argument("section", nargs="?", help="rl/ in a checkout of site-data: the results' root, the page with "
                         "its data, and section.json (.github/scripts/commit_site_data.sh gives it last)")  # fmt: skip

    sub = commands.add_parser("track-b", help="publish a daily Track B run")
    common(sub)
    sub.add_argument("--run-dir", required=True, help="the run's results, with track_b_summary.json")
    sub.add_argument("--summary-name")
    sub.add_argument(
        "--plan", help="the plan.json the run was made from: its run key's parts go to latest.json"
    )
    sub.add_argument(
        "--gpu-util-log", help="gpu_util.sh's log of the whole job (default: <run-dir>/gpu_util_*.log)"
    )
    sub.add_argument("--job", help="the job's id, for the record")
    sub.add_argument("--stamp", help="the published files' date prefix (default: the run id's)")
    sub.add_argument("--no-publish", action="store_true")
    sub.add_argument(
        "--no-manifest", action="store_true", help="leave results/manifest.json and docs/data.js as they are"
    )
    sub = commands.add_parser("convergence", help="publish an L4 run and its verdict")
    common(sub)
    sub.add_argument(
        "--verdict", required=True, help="the verdict's file (with --judge: where it is written)"
    )
    sub.add_argument("--record", required=True)
    sub.add_argument("--judge", action="store_true", help="make the verdict here, against the results' own "
                     "golden baselines (convergence/baselines.json), before the run is published")  # fmt: skip
    sub.add_argument("--role", choices=("candidate", "baseline"), default="candidate", help="with --judge")
    sub.add_argument(
        "--register", action="store_true", help="with --judge --role baseline: the run joins its band"
    )
    sub.add_argument("--config", help="with --judge: the config the run was made from (default: the recipe)")
    sub.add_argument("--recheck-of", help="with --judge: the run id of the published NEEDS_RECHECK run this one is "
                     "the re-run of (another seed, the same candidate and band): a second borderline result fails")  # fmt: skip
    sub.add_argument(
        "--plan", help="the plan.json of the run's group: its run key and the key's parts go to latest.json"
    )
    sub.add_argument("--rekey-reason", help="why the run is published under the plan's key though it ran under another "
                     "(the definition of the key moved after the run)")  # fmt: skip
    sub.add_argument("--gpu-util-log")
    sub.add_argument("--job")
    sub.add_argument("--no-manifest", action="store_true")
    sub = commands.add_parser("manifest", help="rebuild results/manifest.json and docs/data.js")
    common(sub)
    sub = commands.add_parser("validate", help="the manifest against gates/schema/manifest_v1_1.schema.json")
    common(sub)
    sub.add_argument("--manifest")
    args = parser.parse_args(argv)
    if not (args.results or args.section):
        parser.error("name the section (rl/ in a checkout of site-data), or --results and --docs")
    results, docs = Path(args.results or args.section), Path(args.docs or args.section or args.results)
    args.results = str(results)
    try:
        if args.command == "validate":
            problems = validate(read_json(args.manifest or results / "manifest.json"), read_json(SCHEMA_FILE))
            print(json.dumps({"valid": not problems, "problems": problems[:20]}))
            return 1 if problems else 0
        if (
            args.command == "manifest"
            and args.section
            and not any((results / name).exists() for name in ("rl_e2e", "convergence", "runs", "gates"))
        ):
            # a re-render of a section no run has published to yet: nothing to render, and no empty section is made
            print(f"{args.section} holds no result; nothing to re-render")
            return 0
        rc = 0
        if args.command == "track-b":
            rc = track_b(args)
        elif args.command == "convergence":
            rc = convergence(args)
        if rc == 0 and not getattr(args, "no_manifest", False):
            manifest = write_manifest(results, docs)
            print(json.dumps({"manifest": str(results / "manifest.json"), "schema_version": manifest["schema_version"],
                              "runs": len(manifest["runs"]), "track_b_runs": len(manifest["track_b"]["runs"]),
                              "track_a_runs": len(manifest["track_a"]["history"]),
                              "l4_verdicts": len(manifest["convergence"]["verdicts"])}))  # fmt: skip
            if args.section:
                run = args.run_url and {"run_id": args.run_url.rstrip("/").rsplit("/", 1)[-1], "run_url": args.run_url,
                                        "commit": published_commit(args)}  # fmt: skip
                print(json.dumps({"section": write_section(Path(args.section), run or None)}))
        return rc
    except (OSError, ValueError, KeyError) as error:
        print(f"report: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
