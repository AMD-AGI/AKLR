"""How an inference request looks: the gain so far, what works on it, and what every end-to-end round decided."""

from common.github import as_code, as_text
from common.request.dashboard import (
    LABELS,
    counts,
    ended_row,
    ended_targets,
    fit,
    folded,
    footer,
    link,
    newest_targets,
    notice,
    reported_progress,
    running_row,
    section,
)
from scenarios.inference.acceptance.metrics import label, measurement, percent
from scenarios.inference.workers.version import Candidate
from scenarios.inference.workers.workload import E2E_TARGET_ID


def render(facts):
    return InferencePage(facts).render()


class InferencePage:
    def __init__(self, facts):
        self.facts = facts
        self.targets = newest_targets(facts)
        ended = [target for target in facts.targets if target.state in ("success", "unmet")]
        steps = [target for target in ended if target.id == E2E_TARGET_ID and "trials" in target.details]
        self.rounds = [step for step in steps if "mode" not in step.details]
        # The first round measures the baseline that every total gain is over.
        self.baseline = next((step for step in reversed(self.rounds) if "baseline" in step.details), None)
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
        self.active = [
            target for target in self.targets if target.state == "running" or self.is_waiting(target)
        ]

    def render(self):
        running = [
            running_row(target, self.label(target), self.progress(target), self.columns(target))
            for target in self.active
        ]
        note = (
            "<sub>The end-to-end result decides what is kept. Speedups measured alone are only a lead.</sub>"
        )
        return fit(
            lambda limit: [
                self.headline(),
                counts(map(self.label, self.targets)),
                self.measurements(),
                notice(self.facts, self.next_step()),
                section("Running", running),
                self.history(limit),
                f"{note}\n{footer(self.facts)}",
            ]
        )

    def headline(self):
        if not self.measured:
            return "## Measuring the baseline, no end-to-end result yet"
        details = self.measured[-1].details
        if self.measured[-1] is self.baseline:
            metric = details["metric"]
            value = measurement(metric, details["baseline"].get(metric))
            text = f"## Baseline measured: {as_text(label(metric))} {value}"
            return text if details["goal"] is None else f"{text}, to improve by {details['goal']:.1%}"
        gain, goal = details["total_gain"], details["goal"]
        text = f"## {as_text(label(details['metric']))} {percent(gain)}"
        if goal is None:
            return f"{text}, as much as possible is wanted"
        if gain >= goal:
            return f"{text}, goal of {percent(goal)} reached"
        return f"{text}, {goal - gain:.1%} short of the goal of {percent(goal)}"

    def measurements(self):
        """What the baseline measured in the metrics that decide, and the gain over it.

        Rounds run on different machines, which differ more than versions do, so no later value stands beside it.
        """
        if not self.baseline:
            return ""
        first, last = self.baseline.details, self.measured[-1].details
        is_compared = self.measured[-1] is not self.baseline
        rows = []
        for metric in first["judged"]:
            name, noise = as_text(label(metric)), first["noise"].get(metric)
            row = {
                "Metric": f"**{name}**" if metric == first["metric"] else name,
                "Baseline": measurement(metric, first["baseline"].get(metric)),
                "Noise": "-" if noise is None else f"{noise:.1%}",
            }
            if is_compared:
                row["Gain so far"] = percent(last["total_gains"].get(metric))
            rows.append(row)
        table = section(f"Measured at concurrency {first['concurrency']}", rows)
        note = "<sub>Each gain compares two versions on one machine. The baseline is of a machine of its own.</sub>"
        return f"{table}\n\n{note}" if is_compared else table

    def label(self, target):
        return "⏳ awaiting end-to-end test" if self.is_waiting(target) else LABELS[target.state]

    def is_waiting(self, target):
        kernel = (target.run, target.details.get("delivered"))
        return kernel in self.kernels and kernel not in self.tested

    def progress(self, target):
        return "awaiting end-to-end test" if self.is_waiting(target) else reported_progress(target)

    def next_step(self):
        tests = [target for target in self.active if target.id == E2E_TARGET_ID]
        if any(target.stage for target in tests):
            return "The end-to-end test is running."
        if tests:
            return "The end-to-end test waits for a machine or is being prepared."
        if self.active:
            return "The end-to-end test follows when the kernels are done."
        return "Shepherd decides what follows."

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
        others = [
            ended_row(target, self.label(target), self.columns(target))
            for target in self.targets
            if target not in self.active and target.run not in shown
        ]
        parts = [
            section("End-to-end rounds", [self.step_row(step) for step in steps]),
            *(self.trials(step) for step in list(reversed(self.rounds))[:limit]),
            ended_targets("Other ended tasks", others, limit),
        ]
        return "\n\n".join(filter(None, parts))

    def step_row(self, step):
        details = step.details
        if step in self.rounds:
            name, result = f"Round {details['round']}", describe_trials(details["trials"])
        else:
            name = "Delivery acceptance" if details["mode"] == "delivery" else "Final acceptance"
            result = f"{LABELS[step.state]}; accuracy: {as_text(details['accuracy'])}"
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
                    # Those that decide. The Worker's report and its results have the others.
                    **{
                        f"End-to-end {as_text(label(name))}": describe_gain(trial, name)
                        for name in details.get("judged", [details["metric"]])
                    },
                    "Decision": describe_decision(trial),
                }
            )
        return folded(f"Round {details['round']}: {describe_trials(details['trials'])}", rows) if rows else ""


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
    elif trial.get("trade_offs"):
        icon = "⚖️ your choice"
    else:
        icon = "❌ dropped" if trial["gains"] else "➖ not tested"
    worse = trial.get("also_worse", {})
    note = f"; {len(worse)} other metrics are clearly worse, see the run's report" if worse else ""
    return f"{icon}: {as_text(trial['reason'])}{note}"
