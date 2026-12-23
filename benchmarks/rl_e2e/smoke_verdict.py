#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""The verdict of a pruned model's two-step Miles smoke (runners/run_miles_pruned_smoke.sh), read from its run log.

A pruned model answers nothing right, so its rewards are drawn (`--rm-type deterministic_random`) and nothing here
looks at a score. The checks:

    ran                  the runner ended 0, both steps logged their metrics, no traceback, out-of-memory or
                         segfault line
    finite_metrics       no metric of any train step, rollout or perf record is NaN or infinite
    weight_update_equal  SGLang's weight checker compared (Miles's --check-weight-update-equal), no tensor unequal
    startup_guard        gates/verify_target_served.py
    expected_ops         the scheduler served what the recipe registers for this aiter mode
                         (`runtime.expect_served.<mode>`), and nothing of a contract it does not register
    grad_norm            every step's train/grad_norm is above 0: the weights moved
    red_lines            every step's logprob abs diff and KL against the rollout are below the recipe's red lines

`expected_ops` (the daily run uses it too, judge_expected): a registration is a schema file of the AKLR checkout and
workloads of it. Those the checkout qualifies (accuracy passed, speedup at least 1.05: what dispatch serves) must
each be served by that file's kernel at that point in every scheduler. A mode without an entry fails, as nothing was
decided for it; an empty list says nothing is served, and is held to it. With no registered workload qualified there
is nothing left to verify, which fails too.

Exit 0 when all pass, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import yaml

BENCHMARKS = Path(__file__).resolve().parents[1]
if str(BENCHMARKS) not in sys.path:  # started by its path, as in a pod: benchmarks/ holds the packages
    sys.path.insert(0, str(BENCHMARKS))
from utils.files import write_json

from rl_e2e.gates import verify_target_served
from rl_e2e.gates.gate_common import count_failures
from rl_e2e.gates.verify_bench_contract import impls_directory, kernel_hash, parse_schema, workload_key

STEPS = 2  # the runner's --num-rollout
RECORD = re.compile(r"\b(step|rollout|perf) (\d+): (\{.*\})")
# a metric as Miles prints a dict of them: 0.5, 1e-06, nan, NaN, -inf, Infinity, tensor(nan), np.float64(nan),
# float('nan')
NUMBER = r"[-+]?(?:\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?|nan|inf(?:inity)?)"
PAIR = re.compile(r"'([^']+)': (?:[A-Za-z_][\w.]*\()*['\"]?(" + NUMBER + r")(?![\w.])", re.IGNORECASE)
COMPARE = re.compile(r"\[WeightChecker\] handle action=compare")
UNEQUAL = re.compile(r"check tensor equality failed")
GRAD_NORM = "train/grad_norm"
RED_LINES = (
    "train_rollout_logprob_abs_diff",
    "train_rollout_kl",
)  # the recipe's names; Miles's have train/ before
MIN_SPEEDUP = 1.05  # AKLR_MIN_SPEEDUP's default


def read_records(log: str) -> list[tuple[str, int, dict[str, float]]]:
    """Every metrics record of the log, (kind, index, metrics): Miles logs a train step's twice."""
    return [
        (kind, int(index), {name: float(value) for name, value in PAIR.findall(body)})
        for kind, index, body in RECORD.findall(log)
    ]


def expected_targets(aklr_root: str, registered: list[dict]) -> list[dict]:
    """The recipe's registrations as targets: each named workload as its schema file has it (the scenario is the
    schema's name, the point its axes), and whether the checkout qualifies it."""
    root, targets = Path(aklr_root), []
    for entry in registered:
        path = entry["schema"]
        if (schema := parse_schema((root / path).read_text())) is None:
            raise ValueError(f"{path} holds no kernel")
        # a kernel is built once and traced under the name of the first schema it was built for: any that holds it
        own, refs = kernel_hash(schema["kernel"]), []
        for other in [root / path, *sorted((root / impls_directory(path)).glob("*/*/*.json"))]:
            held = parse_schema(other.read_text())
            if held is not None and kernel_hash(held["kernel"]) == own:
                refs.append(f"{held['kernel']['language']}:{held['name']}:{own[:12]}")
        workloads = {workload_key(w["axes"]): w for w in schema["workloads"]}
        for key in entry["workloads"]:
            if key not in workloads:
                raise ValueError(f"{path} has no workload {key}")
            workload = workloads[key]
            sizes = {
                name: workload["axes"][name] if axis["type"] == "var" else axis["value"]
                for name, axis in schema["axes"].items()
            }
            speedup = workload.get("speedup")
            targets.append(
                {
                    "schema_path": path,
                    "workload_key": key,
                    "contract_id": schema["contract_id"],
                    "scenario": schema["name"],
                    "point": workload_key(sizes),
                    "kernel_refs": list(dict.fromkeys(refs)),
                    "qualified": workload.get("accuracy") == "passed" and (speedup or 0) >= MIN_SPEEDUP,
                    "speedup": speedup,
                }
            )
    return targets


def judge_expected(
    log: str, registered: list[dict] | None, *, aklr_root: str | None, aiter_mode: str
) -> dict:
    """The `expected_ops` check: the schedulers against the recipe's registrations for this aiter mode."""
    schedulers = verify_target_served.schedulers_of(verify_target_served.read_processes(log)["processes"])
    check: dict = {"pass": False, "aiter_mode": aiter_mode, "schedulers": sorted(schedulers)}
    if registered is None:
        return {**check, "problem": f"the recipe registers nothing for aiter mode {aiter_mode!r} "
                                    "(runtime.expect_served): what the scheduler must serve was never decided"}  # fmt: skip
    if not schedulers:
        return {**check, "problem": "no scheduler confirmed its hooks: there is no process to look in"}
    try:
        targets = expected_targets(aklr_root, registered) if registered else []
    except (OSError, ValueError, KeyError) as e:
        return {
            **check,
            "problem": f"the registrations do not read against the checkout: {type(e).__name__}: {e}",
        }
    judged, problems = [], []
    for target in targets:
        answers = {
            f"scheduler pid={pid}": verify_target_served.judge_target(target, process["ops"])
            for pid, process in schedulers.items()
        }
        missed = {label: answer for label, answer in answers.items() if answer["state"] != "served"}
        judged.append({**target, "schedulers": answers, "served": not missed})
        if target["qualified"]:
            problems += [
                f"[{label}] {target['contract_id']} {target['point']} by {target['kernel_refs'][0]}: "
                f"{answer['state']} ({answer['detail']})"
                for label, answer in missed.items()
            ]
    qualified = [target for target in judged if target["qualified"]]
    if targets and not qualified:
        problems.append("none of the registered workloads is qualified in the checkout (accuracy passed, speedup "
                        f"at least {MIN_SPEEDUP}): nothing is left to verify, and the registration must be renewed")  # fmt: skip
    served_contracts = sorted(
        {line[1] for process in schedulers.values() for line in process["ops"] if line[4] == "served"}
    )
    unregistered = sorted(set(served_contracts) - {target["contract_id"] for target in targets})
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


def judge(log: str, *, rc: int, runtime: dict, aklr_root: str, aiter_mode: str) -> dict:
    """The smoke's checks. `runtime`: that section of the pruned model's recipe."""
    records = read_records(log)
    steps: dict[int, list[dict[str, float]]] = {}
    for kind, index, metrics in records:
        if kind == "step" and any(name.startswith("train/") for name in metrics):
            steps.setdefault(index, []).append(metrics)

    def by_step(name: str) -> dict[int, list[float]]:
        return {step: [copy.get(name, math.nan) for copy in copies] for step, copies in sorted(steps.items())}

    def every(values: dict[int, list[float]], holds) -> bool:
        """Whether every record of every step holds; not where there is none."""
        return bool(values) and all(
            math.isfinite(value) and holds(value) for copies in values.values() for value in copies
        )

    failures, _tolerated = count_failures(log)
    odd = [
        {"record": kind, "index": index, "metric": name, "value": value}
        for kind, index, metrics in records
        for name, value in metrics.items()
        if not math.isfinite(value)
    ]
    compares, unequal = len(COMPARE.findall(log)), len(UNEQUAL.findall(log))
    guard = verify_target_served.verify(log, aklr_enabled=True, expected_engines=1, aiter_mode=aiter_mode)
    norms = by_step(GRAD_NORM)
    lines = {}
    for name in RED_LINES:
        limit, values = runtime["red_lines"][name], by_step(f"train/{name}")
        is_below = every(values, lambda value, limit=limit: abs(value) < limit)
        lines[name] = {"pass": is_below, "limit": limit, "by_step": values}
    checks = {
        "ran": {
            "pass": rc == 0 and failures == 0 and set(range(STEPS)) <= set(steps),
            "runner_exit": rc,
            "steps_logged": sorted(steps),
            "failure_lines": failures,
        },
        "finite_metrics": {"pass": not odd, "not_finite": odd},
        "weight_update_equal": {
            "pass": compares > 0 and unequal == 0,
            "compares": compares,
            "unequal_reports": unequal,
        },
        "startup_guard": {"pass": guard["verdict"] == "PASS", "errors": guard["errors"]},
        "expected_ops": judge_expected(
            log, runtime["expect_served"].get(aiter_mode), aklr_root=aklr_root, aiter_mode=aiter_mode
        ),
        "grad_norm": {"pass": every(norms, lambda value: value > 0), "by_step": norms},
        "red_lines": {"pass": all(line["pass"] for line in lines.values()), **lines},
    }
    return {
        "gate": "pruned_smoke",
        "pass": all(check["pass"] for check in checks.values()),
        "checks": checks,
    }


def jsonable(value):
    """The value with every number that is not finite as the string it prints as: standard JSON has none."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [jsonable(item) for item in value]
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run-log", required=True, type=Path)
    parser.add_argument("--rc", type=int, required=True, help="the exit code the Miles run ended with")
    parser.add_argument("--recipe", required=True, type=Path, help="the pruned model's recipe")
    parser.add_argument("--aiter-mode", required=True, choices=("image", "stack"))
    parser.add_argument("--aklr-root", required=True, help="the AKLR checkout the engines ran")
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args(argv)
    recipe = yaml.safe_load(args.recipe.read_text())
    result = {"model": recipe["name"]} | judge(
        args.run_log.read_text(errors="replace"),
        rc=args.rc,
        runtime=recipe["runtime"],
        aklr_root=args.aklr_root,
        aiter_mode=args.aiter_mode,
    )
    write_json(args.out_json, jsonable(result))
    print(json.dumps({"gate": "pruned_smoke", "model": result["model"], "pass": result["pass"],
                      "checks": {name: check["pass"] for name, check in result["checks"].items()}}))  # fmt: skip
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
