"""The final acceptance of an inference request and of what it delivers, without an agent."""

from common.worker.reporter import ProgressReporter
from common.worker.result import Outcome, Result
from scenarios.inference.acceptance.decision import compare, dashboard_columns, judged_metrics
from scenarios.inference.acceptance.metrics import percent
from scenarios.inference.workers.version import Version
from scenarios.inference.workers.workload import WorkloadError

# How often both versions are measured at the goal's concurrency.
REPEATS = 3


class Acceptance:
    """Measure the original baseline against the accumulated version, everywhere, and its accuracy.

    A delivery is measured against the main that it is based on. It needs a gain, but not the goal: a person may ask for
    it earlier. The goal's concurrency decides. The others are only reported.
    """

    def __init__(self, target, state, workload):
        self.target = target
        self.state = state
        self.workload = workload

    def run(self):
        rounds = self.state["rounds"]
        if not rounds:
            raise WorkloadError("the request has no baseline yet")
        is_delivery = self.target.mode == "delivery"
        if is_delivery and self.state["accepted"]:
            return self._carry_over(**self.state["accepted"])
        measured_from = self.state["measured_from"] if is_delivery else ""
        baseline = Version(
            self.state["baseline"] if is_delivery else rounds[0]["commit"], measured_from=measured_from
        )
        version = Version(self.state["version"], measured_from=measured_from)
        progress = ProgressReporter()
        progress.stage(self.target.id, "final acceptance: every concurrency")
        everywhere = self.workload.measure_everywhere(baseline, version)
        progress.stage(self.target.id, "final acceptance: the goal")
        measured = self.workload.measure(baseline, version, repeats=REPEATS)
        at_goal = compare(self.target, measured, rounds[0]["noise"], is_final=True)
        progress.stage(self.target.id, "final acceptance: accuracy")
        accuracy = self.workload.accuracy(version)
        failures = [at_goal.objection] if at_goal.objection else []
        if not at_goal.is_improved:
            failures.append("no gain beyond the noise")
        if not is_delivery and self.target.goal is not None and at_goal.gain < self.target.goal:
            failures.append(f"{percent(at_goal.gain)} misses the goal of {percent(self.target.goal)}")
        if accuracy != "pass":
            failures.append(f"the accuracy is {accuracy}")
        verdict = [f"not accepted: {'; '.join(failures)}" if failures else "accepted"]
        points = {f"concurrency {self.target.concurrency}, repeated": at_goal}
        for concurrency, metrics in everywhere.items():
            point = compare(self.target, metrics, rounds[0]["noise"], is_final=True)
            points[f"concurrency {concurrency}"] = point
            if point.worse_metrics and concurrency != str(self.target.concurrency):
                verdict.append(f"worse at concurrency {concurrency}: {', '.join(point.worse_metrics)}")
        progress.stage(
            self.target.id,
            "final acceptance: done",
            dashboard_columns(self.state["round"] - 1, at_goal.gain, self.target.goal),
        )
        details = {
            "mode": self.target.mode,
            "baseline": baseline.commit,
            "version": version.commit,
            "round": self.state["round"] - 1,
            "metric": self.target.metric,
            "goal": self.target.goal,
            "limits": self.target.limits,
            "judged": judged_metrics(self.target.metric, self.target.limits),
            "total_gain": at_goal.gain,
            "total_gains": at_goal.gains,
            "accuracy": accuracy,
            "trials": [
                {
                    "tested": [name],
                    "kept": None,
                    "reason": ", ".join(f"{metric} is worse" for metric in point.worse_metrics)
                    or "not worse",
                    "gains": point.gains,
                    "also_worse": point.also_worse,
                }
                for name, point in points.items()
            ],
        }
        outcome = Outcome.UNMET if failures else Outcome.SUCCESS
        return Result(target=self.target, outcome=outcome, reason="; ".join(verdict), details=details)

    def _carry_over(self, run, details):
        """The verdict of the final acceptance, for a delivery that has its code."""
        details = {**details, "mode": self.target.mode, "version": self.state["version"]}
        reason = f"run {run} accepted the same code"
        return Result(target=self.target, outcome=Outcome.SUCCESS, reason=reason, details=details)
