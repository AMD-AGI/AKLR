"""How an inference request looks: the gain so far, what works on it, and what every end-to-end round decided."""

from common.github import as_code, as_text
from common.progress.dashboard import Dashboard, folded, link, section
from scenarios.inference.decision import percent
from scenarios.inference.version import Candidate
from scenarios.inference.workload_target import E2E_TARGET_ID

METRICS = {
    "total_token_throughput": "Total throughput",
    "p90_ttft_ms": "P90 TTFT",
    "p90_tpot_ms": "P90 TPOT",
}


class InferenceDashboard(Dashboard):
    def __init__(self, facts):
        super().__init__(facts)
        ended = [target for target in facts.targets if target.state in ("success", "unmet")]
        steps = [target for target in ended if target.id == E2E_TARGET_ID and "trials" in target.details]
        self.rounds = [step for step in steps if "mode" not in step.details]
        self.acceptances = [step for step in steps if "mode" in step.details]
        # A delivery is measured against a newer main, so its gain is not that of the request.
        self.measured = [step for step in steps if step.details.get("mode") != "delivery"]
        # By its run and its file, as a round names it.
        self.kernels = {
            (target.run, target.details["delivered"]): target
            for target in ended
            if target.details.get("delivered")
        }
        self.tested = {
            (candidate["run"], candidate["path"])
            for step in self.rounds
            for candidate in step.details["candidates"]
        }

    def headline(self):
        if not self.measured:
            return "## Measuring the baseline, no end-to-end result yet"
        details = self.measured[-1].details
        gain, goal = details["total_gain"], details["goal"]
        text = f"## {METRICS[details['metric']]} {percent(gain)}"
        if goal is None:
            return f"{text}, as much as possible is wanted"
        if gain >= goal:
            return f"{text}, goal of {percent(goal)} reached"
        return f"{text}, {goal - gain:.1%} short of the goal of {percent(goal)}"

    def label(self, target):
        return "⏳ awaiting end-to-end test" if self.is_waiting(target) else super().label(target)

    def is_waiting(self, target):
        kernel = (target.run, target.details.get("delivered"))
        return kernel in self.kernels and kernel not in self.tested

    def active(self):
        return [target for target in self.targets if target.state == "running" or self.is_waiting(target)]

    def progress(self, target):
        return "awaiting end-to-end test" if self.is_waiting(target) else super().progress(target)

    def next_step(self):
        active = self.active()
        if any(target.id == E2E_TARGET_ID for target in active):
            return "The end-to-end test is running."
        return "The end-to-end test follows when the kernels are done." if active else super().next_step()

    def columns(self, target):
        if "schema" not in target.given:
            return {"Alone": "-", "Over what serves today": "-"}
        if target.state == "running":
            return {"Alone": as_text(target.columns.get("Best alone")), "Over what serves today": "-"}
        return {"Alone": format_speedup(alone(target)), "Over what serves today": over_served(target)}

    def history(self, limit):
        steps = sorted([*self.rounds, *self.acceptances], key=lambda step: step.run, reverse=True)
        # A round is told by its kernels, so what it tested is not listed again.
        shown = {step.run for step in steps} | {run for run, _ in self.tested}
        active = self.active()
        others = [target for target in self.targets if target not in active and target.run not in shown]
        parts = [
            section("End-to-end rounds", [self.step_row(step) for step in steps]),
            *(self.trials(step) for step in list(reversed(self.rounds))[:limit]),
            self.ended_targets("Other ended tasks", others, limit),
        ]
        return "\n\n".join(filter(None, parts))

    def step_row(self, step):
        details = step.details
        if step in self.rounds:
            name, result = f"Round {details['round']}", describe_trials(details["trials"])
        else:
            name = "Delivery acceptance" if details["mode"] == "delivery" else "Final acceptance"
            result = f"{super().label(step)}; accuracy: {as_text(details['accuracy'])}"
        return {
            "Round": link(step, name),
            "What it settles": as_text(step.why),
            "This round": percent(details.get("gain")),
            "Total": f"**{percent(details['total_gain'])}**",
            "Result": result,
        }

    def trials(self, step):
        """What the round tested, each with the last decision on it."""
        details = step.details
        last_trials = {name: trial for trial in details["trials"] for name in trial["tested"]}
        candidates = {Candidate(**candidate).name: candidate for candidate in details["candidates"]}
        rows = []
        for name, trial in last_trials.items():
            candidate = candidates.get(name, {})
            kernel = self.kernels.get((candidate.get("run"), candidate.get("path")))
            rows.append(
                {
                    "Change": link(kernel) if kernel else as_code(name),
                    "Alone": format_speedup(alone(kernel)) if kernel else "-",
                    "Over what serves today": over_served(kernel) if kernel else "-",
                    f"End-to-end {METRICS[details['metric']].replace('Total ', '')}": describe_gain(
                        trial, details["metric"]
                    ),
                    "Decision": describe_decision(trial),
                }
            )
        return folded(f"Round {details['round']}: {describe_trials(details['trials'])}", rows) if rows else ""

    def footer(self):
        return f"<sub>The end-to-end result decides what is kept. Speedups measured alone are only a lead.</sub>\n{super().footer()}"


def alone(kernel):
    """The speedup over the baseline at the slowest Point, measured without the model. None when there is none."""
    speedups = [point["speedup"] for point in kernel.details.get("points", []) if point["speedup"]]
    return min(speedups, default=None)


def over_served(kernel):
    """The speedup at the slowest Point over what served the call in the trace, or else over AKLR's present kernel."""
    points = kernel.details.get("points", [])
    served = {
        frozenset(point["axes"].items()): point["microseconds"] for point in kernel.given.get("served") or []
    }
    speedups = [
        served[axes] / point["microseconds"]
        for point in points
        if point["microseconds"] and (axes := frozenset(point["axes"].items())) in served
    ]
    speedups = speedups or [point["over_served"] for point in points if point["over_served"]]
    return format_speedup(min(speedups)) if speedups else "unknown"


def format_speedup(speedup):
    return f"{speedup:.3f}x" if speedup else "-"


def describe_trials(trials):
    names = {name: trial["kept"] for trial in trials for name in trial["tested"]}
    if not names:
        return "baseline only"
    return f"{len(names)} tested, {sum(names.values())} kept"


def describe_gain(trial, metric):
    if metric not in trial["gains"]:
        return "not measured"
    together = f" ({len(trial['tested'])} together)" if len(trial["tested"]) > 1 else ""
    return f"{percent(trial['gains'][metric])}{together}"


def describe_decision(trial):
    if trial["kept"]:
        icon = "✅ kept"
    else:
        icon = "❌ dropped" if trial["gains"] else "➖ not tested"
    return f"{icon}: {as_text(trial['reason'])}"


TEMPLATE = InferenceDashboard
