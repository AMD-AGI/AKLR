# SPDX-License-Identifier: MIT
"""Publish an RL run into the `rl` section of AKLR's site.

    python3 -m rl_e2e report daily --run-dir <results> --plan <plan.json> <section>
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

from rl_e2e import run_daily

BENCH = Path(__file__).resolve().parent
PAGE = BENCH / "site" / "index.html"
MANIFEST_VERSION = "1.1.0"
LATEST_SCHEMA = "rl_e2e/latest/1"
DAILY_SCHEMA = "rl_e2e/daily/1"
# Runs the page carries whole; older ones stay in the history, in the ledger and in their own files.
RUNS_KEPT = 30
VERDICTS = ("PASS", "FAIL", "INCOMPLETE", "INVALID_NO_TARGET_SERVED")
NO_GAIN_CARD = "no_gain_card"
SEGMENTS = ("rollout_wait_s", "actor_update_s", "ref_logprob_s", "weight_sync_s")

# What is left once a run's own directories are replaced by name (places_of).
SANITIZE = (
    (re.compile(r"/shared_nfs/[\w.\-/]+"), "<shared>"),
    (re.compile(r"/mnt/[\w.\-]+/[\w.\-/]+"), "<node-local>"),
    (re.compile(r"/workspace/aklr\b"), "<aklr>"),
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "<ip>"),
    # A node tag keeps its kind and loses its number, also inside an identifier (`daily_<tag>_<date>`).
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
    util = run_daily.gpu_util(str(log) if log else None, {name: tuple(w) for name, w in windows.items()})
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
    equal, guard = checks.get("9_weight_update_equal"), checks.get("10_routing_replay_guard")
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
        "routing_replay_guard": pick(guard, "pass", "judged_on", "select_experts_hooked_in", "select_experts_routed", "moe_block_routes",
                         "moe_block_routes_hooked", "moe_block_ops_served", "problems") if guard else None,
    }  # fmt: skip


def step_series(run: dict | None, classes: dict) -> list[dict]:
    names = ("step", "step_time_s", "rollout_s", "abs_diff", "train_rollout_kl", "raw_reward", "kl_loss")
    return [
        {**pick(row, *names), "class": classes.get(str(row["step"]))}
        for row in (run or {}).get("per_step", [])
    ]


def e2e_view(pair_verdict: dict | None, run_json: dict[str, dict | None]) -> dict | None:
    """The pair's verdict and its two run JSONs as the page shows them."""
    if not pair_verdict:
        return None
    checks, reported = pair_verdict.get("checks", {}), pair_verdict.get("reported_not_gated") or {}
    common = reported.get("common_legal_steady_steps") or {}
    arms = {arm: arm_kpi(common.get(arm)) for arm in ("off", "on")}
    off, on = arms["off"] or {}, arms["on"] or {}
    screen, gain = checks.get("4_convergence_risk_screen", {}), checks.get("8_rollout_net_gain", {})
    steady = {
        arm: (checks.get("5_steady_state", {}).get("arms") or {}).get(arm) or {} for arm in ("off", "on")
    }
    final, tail = checks.get("11_final_eval"), checks.get("12_tail_window")
    return {
        "pair_state": pair_verdict.get("state"),
        "failed_checks": pair_verdict.get("failed_checks", []),
        "regime": pair_verdict.get("regime"),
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
        "engine": pair_verdict.get("health"),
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
               "guard_judged_on", "operators_judged_on", "weight_epochs", "routing_replay_guard"),
        "startup_guard_pass": (served.get("startup_guard") or {}).get("pass"),
        "problems": problems[:8],
    }  # fmt: skip


def dispatch_table_view(table: dict | None) -> dict | None:
    """The dispatch table: what AKLR's dispatch decided, each distinct call once."""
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


def daily_entry(summary: dict, run_dir: Path) -> dict:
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
                    "aiter_mode", "aiter_sha", "schemas", "node", "seed", "run_key", "gpu_layout",
                    "config_sha256"),
        "e2e": e2e_view(e2e.get("pair_verdict"), runs),
        "sweep": sweep_view(sweep, read_json(raw) if raw else None),
        "served": served_view(summary),
        "data_order": {arm: (record or {}).get("data_order") for arm, record in arms.items()},
        "arm_windows": {arm: (record or {}).get("window") for arm, record in arms.items()},
        **pick(e2e, "cut_short", "termination"),
        "dispatch_table": dispatch_table_view(summary.get("dispatch_table")),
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
        f"gates/{tag}_pair_verdict.json": located(run_dir, e2e.get("verdict_file")),
        **{
            f"runs/{e2e['run_ids'][arm]}.json": located(run_dir, recorded)
            for arm, recorded in (e2e.get("run_json") or {}).items()
        },
    }
    copied = [target for target, source in sources.items() if source and source.is_file()]
    for target in copied:
        write_json(section / target, sanitize(read_json(sources[target]), places))
    slim = {k: v for k, v in summary.items() if k != "dispatch_table"}
    write_json(section / f"gates/{tag}_summary.json", sanitize(slim, places))
    return sorted([*copied, f"gates/{tag}_summary.json"])


def publish_daily(args: argparse.Namespace, section: Path) -> dict | None:
    """Publish a daily run; the run's record, or None where nothing of it may be published."""
    run_dir = Path(args.run_dir)
    summary, plan = read_json(run_dir / "daily_summary.json"), read_json(args.plan)
    if summary.get("verdict") not in VERDICTS:
        raise ValueError(
            f"{run_dir}/daily_summary.json is not a finished daily run (verdict "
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
    if plan["model_id"] != summary["model_id"]:
        raise ValueError("--plan is of another model than the run")

    run_id, verdict = summary["run_id"], summary["verdict"]
    places = places_of(summary, run_dir.resolve())
    tag = f"{run_id.split('_')[0]}_daily"
    log = gpu_util_log(run_dir)
    summary |= {"gpu_util": final_gpu_util(log, summary.get("windows") or {}), "job": args.job}
    entry = daily_entry(summary, run_dir) | {"files": copy_results(summary, run_dir, section, tag, places)}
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
        if (latest["last_green"].get("daily") or {}).get("run_id") == run_id:
            del latest["last_green"]["daily"]
    else:
        stages = summary.get("stages", {})
        latest["groups"][f"{summary['model_id']}/{summary['target']}/daily"] = {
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
            latest["last_green"]["daily"] = {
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


# ------------------------------------------------------------------ the page's data


def run_row(path: Path) -> dict:
    """A run JSON as a row of the page's run ledger."""
    data = read_json(path)
    step, health = data["step_time_breakdown"], data["health_metrics"]
    return {
        "file": f"runs/{path.name}",
        **pick(data, "run_id", "title", "created_at", "status"),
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


def build_manifest(section: Path) -> dict:
    daily = [read_json(p) for p in (section / "rl_e2e" / "daily").glob("*.json")]
    daily.sort(key=lambda e: (e.get("started") or "", e["run_id"]))
    invalid = [read_json(p) for p in sorted((section / "rl_e2e" / NO_GAIN_CARD).glob("*.json"))]
    latest = read_latest(section)
    ledger = [{**pick(e, "run_id", "date", "verdict"), **e["env"]} for e in daily]
    return {
        "schema_version": MANIFEST_VERSION,
        "generated_at": utc_now(),
        "project": "AKLR-RL (Qwen3.5-35B-A3B + Miles + MI355X)",
        "health_thresholds": {"max_abs_diff": 0.010, "max_train_rollout_kl": 0.0005},
        "runs": [run_row(path) for path in sorted((section / "runs").glob("*.json"))],
        "daily": {
            "latest": daily[-1]["run_id"] if daily else None,
            "last_green": latest.get("last_green", {}).get("daily"),
            "groups": latest.get("groups", {}),
            "history": [history_point(e) for e in daily],
            "runs": daily[-RUNS_KEPT:],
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
    groups = manifest["daily"]["groups"]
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
    daily = commands.add_parser("daily", help="publish a daily run")
    daily.add_argument("--run-dir", required=True, help="the run's results, with daily_summary.json")
    daily.add_argument("--plan", required=True, help="the plan.json the run was made from")
    daily.add_argument("--job", help="the job's id, for the record")
    rebuild = commands.add_parser("manifest", help="rebuild the page and its data")
    for sub in (daily, rebuild):
        sub.add_argument("--run-url", help="the workflow run that publishes, for the site's home page")
        sub.add_argument("section", type=Path, help="rl/ in a checkout of site-data")
    args = parser.parse_args(argv)
    section = args.section
    try:
        if args.command == "manifest":
            if not (section / "rl_e2e").exists():
                print(f"{section} holds no result; nothing to re-render")
                return 0
            commit = None
        else:
            published = publish_daily(args, section)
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
