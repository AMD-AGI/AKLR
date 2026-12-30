"""What may enter a round, an acceptance or a delivery: comparable gains, kernels without a decision, delivered files."""

import json
import sys

from scenarios.inference.acceptance.decision import judged_metrics
from scenarios.inference.workers.version import PROTECTED, Candidate, is_changeable


def check_load(target, rounds):
    """Exit when the step has another load or goal than the baseline: the gains of the rounds could not be multiplied."""
    for name in ("workload", "concurrency", "metric"):
        measured = rounds[0].get(name, target[name]) if rounds else target[name]
        if measured != target[name]:
            sys.exit(
                f"The request's baseline has {name} {measured}, not {target[name]}: that needs another issue"
            )
    needed = judged_metrics(target["metric"], target["limits"])
    if missing := [name for name in needed if rounds and name not in rounds[0]["noise"]]:
        sys.exit(f"The request's baseline did not measure {', '.join(missing)}: that needs another issue")


def check_delivered(paths):
    """Exit unless a delivery changes something, and neither the workflows nor the measurements."""
    refused = [path for path in paths if not is_changeable(path)]
    if refused or not paths:
        sys.exit(f"A delivery changes files, but none below {', '.join(PROTECTED)}: {refused}")


def is_accepted(result, limits):
    """Whether it is a final acceptance that passed under the same limits."""
    details = result["details"]
    is_passed = result["outcome"] == "success" and details.get("mode") == "acceptance"
    return is_passed and list_bounds(details.get("limits", {})) == list_bounds(limits)


def list_bounds(limits):
    """The limits without the words in which the user set them."""
    return {
        metric: {name: value for name, value in limit.items() if name != "said"}
        for metric, limit in limits.items()
    }


def find_decided(rounds, limits):
    """The candidates that a round has decided on. A trade-off is open again once the user set a limit for what it costs."""
    decided = {}
    for record in rounds:
        last_trials = {name: trial for trial in record.get("trials", ()) for name in trial["tested"]}
        for candidate in record["candidates"]:
            trade_offs = last_trials.get(Candidate(**candidate).name, {}).get("trade_offs")
            decided[Candidate(**candidate)] = not trade_offs or not limits.keys() >= set(trade_offs)
    return [candidate for candidate, is_decided in decided.items() if is_decided]


def find_beaten(schemas, others):
    """The candidates that dispatch would never choose: at every Point another kernel is at least as fast.

    `schemas` has the measured schema of each candidate, the oldest first, and `others` those of the version.
    """
    best = {}
    for owner, schema in [*((None, other) for other in others), *schemas.items()]:
        for point, speedup in read_speedups(schema).items():
            if speedup >= best.get(point, (0, None))[0]:
                best[point] = (speedup, owner)
    winners = [owner for _, owner in best.values()]
    return [candidate for candidate in schemas if candidate not in winners]


def read_speedups(schema):
    return {
        (
            schema["contract_id"],
            json.dumps([workload["axes"], workload.get("scalars")], sort_keys=True),
        ): workload["speedup"]
        for workload in schema["workloads"]
        if workload.get("speedup")
    }
