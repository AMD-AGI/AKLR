#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""The verdict of a pruned model's two-step Miles smoke (runners/run_miles_pruned_smoke.sh), read from its run log.

A pruned model answers nothing right, so its rewards are drawn (`--rm-type deterministic_random`) and nothing
here looks at a score. What two steps of it can show is that the whole loop holds together with AKLR in the
rollout engine: the engine starts with AKLR's hooks, its scheduler runs the kernels AKLR commits for this model,
the trainer's weights arrive in it tensor for tensor, a gradient flows, and the trainer scores the rollout's
tokens as the engine did. The checks:

    ran                  the runner ended 0, every step of --num-rollout logged its metrics, and the log has no
                         traceback, out-of-memory or segfault line. Every such line counts: a warning SGLang logs
                         with a traceback and carries on from (gates/gate_common.py's TOLERATED) is left out only
                         where --tolerate names it, and the result says how many lines that left out
    finite_metrics       no metric of any train step, rollout or perf record is NaN or infinite: every record of a
                         step (Miles logs a step twice), every metric in it, whichever way the number is written
    weight_update_equal  the run was started with --check-weight-update-equal, SGLang's weight checker compared
                         (`[WeightChecker] handle action=compare`) and reported no tensor unequal
    startup_guard        AKLR on: every engine's scheduler applied all its hooks (and, under --aiter-mode stack,
                         aiter asks AKLR there), by gates/verify_target_served.py: against --targets where a
                         validation run gave some (its commits stated with --expect-base / --expect-pr-head for a
                         pull request's), else as a start with no point to serve.
                         AKLR off: no line of AKLR in the log
    expected_ops         AKLR on: the scheduler served what the recipe registers for this aiter mode
                         (`runtime.expect_served.<mode>`), and nothing of a contract it does not register. A
                         registration is a schema file of the AKLR checkout and workloads of it: those the
                         checkout qualifies (accuracy passed, speedup at least --min-speedup) must each be served
                         by that file's kernel at that workload's point, in the scheduler's own `[aklr op]` lines
                         after its `aklr applied` line (gates/verify_target_served.py's reading: another
                         process's line, or one from before the hooks were confirmed, is nobody's proof). A mode
                         the recipe registers nothing for fails: an empty list says "nothing is served here", and
                         is held to it; no entry says nothing was decided. With no registered workload qualified
                         in the checkout there is nothing left to verify, which fails too
    grad_norm            every step's train/grad_norm is finite and above 0: the weights moved
    red_lines            every step's train/train_rollout_logprob_abs_diff is below --max-abs-diff and its
                         train/train_rollout_kl below --max-kl, both finite

Exit 0 when all pass, 1 otherwise. The result is standard JSON: a number that is not finite is written as the
string it was ("nan", "inf"). Standard library, and PyYAML where --recipe is given.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

# benchmarks/rl_e2e: recipes/, gates/, runners/, profilers/ and site/ are under it
REPO = Path(__file__).resolve().parent
if str(REPO.parent) not in sys.path:  # started by its path, as in a pod: benchmarks/ holds the packages
    sys.path.insert(0, str(REPO.parent))
from rl_e2e.gates import targets_contract, verify_bench_contract, verify_target_served
from rl_e2e.gates.gate_common import FAILURE, PLUGIN, count_failures

STEP = re.compile(r"\bstep (\d+): (\{.*\})")
ROLLOUT = re.compile(r"\b(rollout|perf) (\d+): (\{.*\})")
# a metric as Miles prints a dict of them: 0.5, 1e-06, nan, NaN, -inf, Infinity, tensor(nan), np.float64(nan),
# float('nan')
NUMBER = r"[-+]?(?:\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?|nan|inf(?:inity)?)"
PAIR = re.compile(r"'([^']+)': (?:[A-Za-z_][\w.]*\()*['\"]?(" + NUMBER + r")(?![\w.])", re.IGNORECASE)
COMPARE = re.compile(r"\[WeightChecker\] handle action=compare")
UNEQUAL = re.compile(r"check tensor equality failed")
GRAD_NORM, ABS_DIFF, KL = "train/grad_norm", "train/train_rollout_logprob_abs_diff", "train/train_rollout_kl"
REPORTED = (GRAD_NORM, ABS_DIFF, KL, "train/loss", "train/ppo_kl", "train/pg_clipfrac", "train/kl_loss")
MIN_SPEEDUP = 1.05


def metrics(text: str) -> dict[str, float]:
    return {name: float(value) for name, value in PAIR.findall(text)}


def read_step_records(log: str) -> dict[int, list[dict[str, float]]]:
    """Every record of every train step, in the order logged: Miles logs a step's metrics twice."""
    steps: dict[int, list[dict[str, float]]] = {}
    for step, body in STEP.findall(log):
        found = metrics(body)
        if any(name.startswith("train/") for name in found):
            steps.setdefault(int(step), []).append(found)
    return steps


def read_steps(log: str) -> dict[int, dict[str, float]]:
    """Each train step's metrics as its first record has them."""
    return {step: records[0] for step, records in read_step_records(log).items()}


def read_rollout_records(log: str) -> list[tuple[str, int, dict[str, float]]]:
    return [(kind, int(index), metrics(body)) for kind, index, body in ROLLOUT.findall(log)]


def read_rollouts(log: str) -> dict[int, dict[str, float]]:
    rollouts: dict[int, dict[str, float]] = {}
    for _kind, rollout, found in read_rollout_records(log):
        rollouts.setdefault(rollout, {}).update(found)
    return rollouts


def not_finite(log: str) -> list[dict]:
    """Every metric of a train step, rollout or perf record that is NaN or infinite."""
    found = []
    for step, records in sorted(read_step_records(log).items()):
        for number, record in enumerate(records):
            found += [{"record": "step", "index": step, "copy": number, "metric": name, "value": str(value)}
                      for name, value in record.items() if not math.isfinite(value)]  # fmt: skip
    for kind, index, record in read_rollout_records(log):
        found += [{"record": kind, "index": index, "copy": 0, "metric": name, "value": str(value)}
                  for name, value in record.items() if not math.isfinite(value)]  # fmt: skip
    return found


def daily_targets(tested_sha: str) -> dict:
    """The targets of a run that tests no change: a commit, and no point a validation run proved. The startup
    guard then holds every scheduler to its hooks; what must be served is the recipe's (`expected_ops`)."""
    targets = {
        "targets_version": targets_contract.TARGETS_VERSION,
        "shas": {"tested_sha": tested_sha, "pr_head_sha": tested_sha, "base_sha": None},
        "mode": "full_no_base",
        "has_bench_paths": False,
        "measurement_artifact": targets_contract.NOT_REQUIRED,
        "bench_contract_verdict": "PASS",
        "counts": {"mandatory": 0, "uncovered": 0, "renewal": 0},
        "no_mandatory_reason": "route_only",
        "mandatory": [],
        "uncovered": [],
    }
    return {**targets, "targets_sha256": targets_contract.digest(targets)}


def schedulers_of(log: str) -> dict[int, dict]:
    """The log's schedulers by pid, each with the `[aklr op]` lines it logged after its `aklr applied` line
    (gates/verify_target_served.py binds them: a line is a process's by the pid in it)."""
    processes = verify_target_served.read_processes(verify_target_served.ANSI.sub("", log))["processes"]
    return {pid: process for pid, process in processes.items() if "scheduler" in process["roles"]}


def aklr_trace(log: str) -> dict:
    """What the schedulers' own lines say AKLR served and fell back from, by contract and by hooked function.
    Lines of other processes (the engine, the detokenizer) say nothing of what the model ran, and are only
    counted."""
    schedulers = schedulers_of(log)
    served: dict[str, dict[str, set]] = {}
    fallback: dict[str, set] = {}
    for process in schedulers.values():
        for _pid, contract, _scenario, point, result, kernel, reason in process["ops"]:
            if result == "served":
                served.setdefault(contract, {}).setdefault(kernel, set()).add(point)
            else:
                fallback.setdefault(contract, set()).add(reason)
    routes: dict[str, dict[str, set]] = {}
    elsewhere = 0
    for pid, target, _route, result, reason in PLUGIN.findall(log):
        if int(pid) in schedulers:
            routes.setdefault(target, {}).setdefault(result, set()).add(reason)
    for pid, *_rest, result, _kernel, _reason in verify_target_served.OP.findall(log):
        elsewhere += result == "served" and int(pid) not in schedulers
    return {
        "schedulers": sorted(schedulers),
        "served": [
            {
                "contract": c,
                "kernel_refs": sorted(kernels),
                "points": sorted({point for points in kernels.values() for point in points}),
            }
            for c, kernels in sorted(served.items())
        ],  # fmt: skip
        "fallback": [{"contract": c, "reasons": sorted(r)} for c, r in sorted(fallback.items())],
        "routes": {t: {r: sorted(why) for r, why in sorted(d.items())} for t, d in sorted(routes.items())},
        "served_lines_of_other_processes": elsewhere,
    }


def expected_targets(aklr_root: str, registered: list[dict], min_speedup: float = MIN_SPEEDUP) -> list[dict]:
    """The recipe's registrations as targets: each named workload of each schema file as the file of the checkout
    has it (its scenario, point and kernel, read by gates/verify_bench_contract.py committed_targets), and
    whether the checkout qualifies it: the dispatch serves a workload whose accuracy passed and whose speedup is
    at least AKLR_MIN_SPEEDUP."""
    targets = []
    for entry in registered:
        path = entry["schema"]
        measured = {
            ",".join(f"{axis}={value}" for axis, value in workload["axes"].items()): workload
            for workload in json.loads((Path(aklr_root) / path).read_text()).get("workloads", ())
        }
        wanted = entry.get("workloads")
        for target in verify_bench_contract.committed_targets(aklr_root, [path]):
            key = target["workload_key"]
            if wanted is not None and key not in wanted:
                continue
            workload = measured[key]
            speedup = workload.get("speedup")
            target["any_size_axes"] = [
                a for a in entry.get("any_size_axes") or () if a in targets_contract.axes(target["point"])
            ]
            target["qualified"] = (
                workload.get("accuracy") == "passed" and speedup is not None and speedup >= min_speedup
            )
            target["speedup"] = speedup
            targets.append(target)
        absent = sorted(set(wanted or ()) - set(measured))
        if absent:
            raise ValueError(f"{path} has no workload {absent}")
    return targets


def judge_expected(log: str, registered: list[dict] | None, *, aklr_root: str | None, aiter_mode: str | None,
                   allowed_contracts: tuple[str, ...] = (), min_speedup: float = MIN_SPEEDUP) -> dict:  # fmt: skip
    """The `expected_ops` check: the schedulers against the recipe's registrations for this aiter mode."""
    schedulers = schedulers_of(log)
    check: dict = {"pass": False, "aiter_mode": aiter_mode, "schedulers": sorted(schedulers)}
    if registered is None:
        return {**check, "problem": f"the recipe registers nothing for aiter mode {aiter_mode!r} "
                                    "(runtime.expect_served): what the scheduler must serve was never decided"}  # fmt: skip
    if not schedulers:
        return {**check, "problem": "no scheduler confirmed its hooks: there is no process to look in"}
    served_contracts = sorted(
        {line[1] for process in schedulers.values() for line in process["ops"] if line[4] == "served"}
    )
    try:
        targets = expected_targets(aklr_root or "", registered, min_speedup) if registered else []
    except (OSError, ValueError, KeyError) as e:
        return {
            **check,
            "problem": f"the registrations do not read against the checkout: {type(e).__name__}: {e}",
        }
    registered_contracts = sorted({target["contract_id"] for target in targets})
    unregistered = sorted(set(served_contracts) - set(registered_contracts) - set(allowed_contracts))
    judged, problems = [], []
    for target in targets:
        answers = {f"scheduler pid={pid}": verify_target_served.judge_target(target, process["ops"])
                   for pid, process in sorted(schedulers.items())}  # fmt: skip
        ok = all(answer["state"] == "served" for answer in answers.values())
        judged.append({k: target[k] for k in ("schema_path", "workload_key", "contract_id", "scenario", "point",
                                              "kernel_refs", "qualified", "speedup")} | {
            "schedulers": answers, "served": ok})  # fmt: skip
        if target["qualified"] and not ok:
            for label, answer in answers.items():
                if answer["state"] != "served":
                    problems.append(f"[{label}] {target['contract_id']} {target['point']} by {target['kernel_refs'][0]}: "
                                    f"{answer['state']}" + (f" ({answer['detail']})" if answer.get("detail") else ""))  # fmt: skip
    qualified = [target for target in judged if target["qualified"]]
    if targets and not qualified:
        problems.append("none of the registered workloads is qualified in the checkout (accuracy passed, speedup "
                        f"at least {min_speedup}): nothing is left to verify, and the registration must be renewed")  # fmt: skip
    if unregistered:
        problems.append(f"the scheduler served {unregistered}, which the recipe does not register for aiter mode "
                        f"{aiter_mode!r}: register what is served, so that it is held to it")  # fmt: skip
    return {
        **check,
        "pass": not problems,
        "problems": problems,
        "registered": len(targets),
        "qualified": len(qualified),
        "qualified_and_served": sum(target["served"] for target in qualified),
        "served_contracts": served_contracts,
        "targets": judged,
    }


def judge(log: str, *, rc: int, aklr: str, num_rollout: int, aiter_mode: str | None = None,
          expect_tested: str | None = None, targets: dict | None = None, expect_base: str | None = None,
          expect_pr_head: str | None = None, expect_served: list[dict] | None = None, aklr_root: str | None = None,
          expected_engines: int = 1, max_abs_diff: float = 0.010, max_kl: float = 0.0005,
          tolerate: tuple[str, ...] = (), min_speedup: float = MIN_SPEEDUP) -> dict:  # fmt: skip
    checks: dict[str, dict] = {}
    records, rollouts = read_step_records(log), read_rollouts(log)
    steps = {step: copies[0] for step, copies in records.items()}
    every_line = len(FAILURE.findall(log))
    after_tolerance, tolerated = count_failures(log)
    # a known warning is left out only where the caller names it; one it does not name leaves every line counted
    applied = bool(tolerated) and set(tolerated) <= set(tolerate)
    failures = after_tolerance if applied else every_line
    missing = [step for step in range(num_rollout) if step not in steps]
    checks["ran"] = {
        "pass": rc == 0 and not missing and failures == 0,
        "runner_exit": rc,
        "steps_logged": sorted(steps),
        "steps_missing": missing,
        "failure_lines": failures,
        "failure_lines_before_tolerance": every_line,
        "known_warnings_in_log": tolerated,
        "tolerate": sorted(tolerate),
        "tolerance_applied": applied,
    }
    odd = not_finite(log)
    checks["finite_metrics"] = {"pass": not odd, "not_finite": odd[:50], "count": len(odd)}
    compares, unequal = len(COMPARE.findall(log)), len(UNEQUAL.findall(log))
    checks["weight_update_equal"] = {
        "pass": "--check-weight-update-equal" in log and compares > 0 and unequal == 0,
        "requested": "--check-weight-update-equal" in log,
        "compares": compares,
        "unequal_reports": unequal,
    }

    trace = aklr_trace(log)
    if aklr == "on":
        given = targets is not None
        targets = targets if given else daily_targets(expect_tested or "")
        served = verify_target_served.verify(
            {"run": log}, aklr_enabled=True, expected_engines=expected_engines, pooled=True, targets=targets,
            aiter_mode=aiter_mode, expect_tested=expect_tested, expect_base=expect_base, expect_pr_head=expect_pr_head,
        )  # fmt: skip
        checks["startup_guard"] = {
            "pass": served["verdict"] == "PASS",
            "verify_target_served": served["verdict"],
            "errors": served["errors"][:20],
            "schedulers": sorted(s for log_ in served.get("engines", {}).values() for s in log_["schedulers"]),
            "targets": {"from": "validation run" if given else "none (no change under test)",
                        "mandatory": len(targets.get("mandatory", ())),
                        "served": sum(t["pass"] for t in served.get("targets", ()))},
            "aiter_mode": aiter_mode,
        }  # fmt: skip
        # a validation run's own points are held by the startup guard: their contracts may be served here too
        proven = tuple(sorted({t["contract_id"] for t in targets.get("mandatory", ())})) if given else ()
        checks["expected_ops"] = judge_expected(log, expect_served, aklr_root=aklr_root, aiter_mode=aiter_mode,
                                                allowed_contracts=proven, min_speedup=min_speedup)  # fmt: skip
    else:
        off = verify_target_served.verify(
            {"run": log}, aklr_enabled=False, expected_engines=expected_engines, pooled=True
        )
        checks["startup_guard"] = {"pass": off["verdict"] == "PASS", "verify_target_served": off["verdict"],
                                   "errors": off["errors"][:20]}  # fmt: skip
        checks["expected_ops"] = {
            "pass": True,
            "not_applicable": "AKLR is off in this arm: the startup guard holds the log to no line of it",
        }

    # the worst any record of a step says: a step logged twice is held to both
    norms = {step: min((copy.get(GRAD_NORM, math.nan) for copy in copies), key=lambda v: v if math.isfinite(v) else -math.inf)
             for step, copies in sorted(records.items())}  # fmt: skip
    checks["grad_norm"] = {
        "pass": bool(norms) and all(math.isfinite(v) and v > 0 for v in norms.values()),
        "by_step": norms,
    }
    lines = {}
    for name, limit in ((ABS_DIFF, max_abs_diff), (KL, max_kl)):
        values = {step: max((abs(copy.get(name, math.nan)) for copy in copies), key=lambda v: v if math.isfinite(v) else math.inf)
                  for step, copies in sorted(records.items())}  # fmt: skip
        lines[name] = {
            "pass": bool(values) and all(math.isfinite(v) and v < limit for v in values.values()),
            "limit": limit,
            "by_step": values,
        }
    checks["red_lines"] = {"pass": all(line["pass"] for line in lines.values()), **lines}
    return {
        "gate": "pruned_smoke",
        "aklr": aklr,
        "pass": all(check["pass"] for check in checks.values()),
        "checks": checks,
        "steps": [
            {"step": step, **{k: v for k, v in values.items() if k in REPORTED}}
            for step, values in sorted(steps.items())
        ],  # fmt: skip
        "rollouts": [
            {
                "rollout": r,
                **{
                    k: v
                    for k, v in values.items()
                    if k
                    in (
                        "rollout/raw_reward",
                        "rollout/train_rollout_logprob_abs_diff",
                        "rollout/entropy",
                        "rollout/response_len/mean",
                    )
                },
            }
            for r, values in sorted(rollouts.items())
        ],  # fmt: skip
        "aklr_trace": trace,
    }


def jsonable(value):
    """The value with every number that is not finite as the string it prints as: standard JSON has none."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def write_result(path: str, result: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(jsonable(result), indent=2, sort_keys=True, allow_nan=False) + "\n")


def recipe_settings(path: str, aiter_mode: str | None) -> dict:
    """What a pruned model's recipe says of its smoke: what must be served under this aiter mode (None where it
    says nothing of the mode), and its red lines."""
    import yaml

    recipe = yaml.safe_load(Path(path).read_text())
    runtime = recipe.get("runtime") or {}
    registered = runtime.get("expect_served")
    lines = runtime.get("red_lines") or {}
    return {
        "model": recipe.get("name", ""),
        "expect_served": registered.get(aiter_mode) if isinstance(registered, dict) else None,
        "max_abs_diff": lines.get("train_rollout_logprob_abs_diff"),
        "max_kl": lines.get("train_rollout_kl"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run-log", required=True)
    parser.add_argument("--rc", type=int, required=True, help="the exit code the Miles run ended with")
    parser.add_argument("--aklr", required=True, choices=("on", "off"))
    parser.add_argument(
        "--recipe", help="the pruned model's recipe: its registrations (runtime.expect_served) and red lines"
    )
    parser.add_argument(
        "--model", default="", help="the pruned model's name, for the result (default: the recipe's)"
    )
    parser.add_argument("--num-rollout", type=int, default=2)
    parser.add_argument("--aiter-mode", choices=("image", "stack", "capture"))
    parser.add_argument(
        "--aklr-root", help="the AKLR checkout the engines ran: the registered schema files are read from it"
    )
    parser.add_argument("--expect-tested", help="the commit the run's AKLR checkout is at")
    parser.add_argument("--targets", help="gates/verify_bench_contract.py --out-targets of a validation run")
    parser.add_argument("--expect-base", help="a pull request's base, for its --targets")
    parser.add_argument("--expect-pr-head", help="a pull request's head, where it is not the commit tested")
    parser.add_argument("--expected-engines", type=int, default=1)
    parser.add_argument("--max-abs-diff", type=float, help="default: the recipe's, else 0.010")
    parser.add_argument("--max-kl", type=float, help="default: the recipe's, else 0.0005")
    parser.add_argument(
        "--min-speedup", type=float, default=MIN_SPEEDUP, help="the engines' AKLR_MIN_SPEEDUP"
    )
    parser.add_argument("--tolerate", action="append", default=[], metavar="MARKER",
                        help="a known warning whose traceback is not a failure (gates/gate_common.py TOLERATED), as "
                             "often as wanted. None by default: every traceback line fails the run")  # fmt: skip
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args(argv)
    try:
        log = Path(args.run_log).read_text(errors="replace")
    except OSError as e:
        log, args.rc = "", args.rc or 1
        print(f"smoke_verdict: no run log: {e}", file=sys.stderr)
    settings = recipe_settings(args.recipe, args.aiter_mode) if args.recipe else {}
    result = judge(
        log, rc=args.rc, aklr=args.aklr, num_rollout=args.num_rollout, aiter_mode=args.aiter_mode,
        expect_tested=args.expect_tested,
        targets=json.loads(Path(args.targets).read_text()) if args.targets else None,
        expect_base=args.expect_base, expect_pr_head=args.expect_pr_head,
        expect_served=settings.get("expect_served"), aklr_root=args.aklr_root,
        expected_engines=args.expected_engines,
        max_abs_diff=args.max_abs_diff if args.max_abs_diff is not None else settings.get("max_abs_diff") or 0.010,
        max_kl=args.max_kl if args.max_kl is not None else settings.get("max_kl") or 0.0005,
        tolerate=tuple(args.tolerate), min_speedup=args.min_speedup,
    )  # fmt: skip
    result.update(model=args.model or settings.get("model", ""), run_log=args.run_log, tested_sha=args.expect_tested,
                  recipe=args.recipe)  # fmt: skip
    write_result(args.out_json, result)
    print(json.dumps({"gate": "pruned_smoke", "model": result["model"], "aklr": args.aklr, "pass": result["pass"],
                      "checks": {name: check["pass"] for name, check in result["checks"].items()}}))  # fmt: skip
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
