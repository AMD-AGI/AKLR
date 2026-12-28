"""A round of an inference request, without an agent: what is new is measured, and what helps is kept."""

import json
import tempfile
from pathlib import Path

from common.reporter import ProgressReporter
from common.result import Outcome, Result
from common.scenario import describe_error
from scenarios.inference.decision import METRICS, compare, compound, dashboard_columns, next_step, percent
from scenarios.inference.version import Candidate, Version, save_patch
from scenarios.inference.workload_cli import (
    TRACES,
    NotMeasuredError,
    NotServedError,
    VersionError,
    WorkloadError,
)

# How often the baseline is measured to learn the noise.
NOISE_REPEATS = 3
# How often both versions are measured again after a first pair that was too close to the noise.
CLOSE_REPEATS = 2
INTERFACES = ["new interfaces"]
# A schema without a kernel needs one, but a campaign may write its kernel in any other.
EXPORT_LANGUAGE = "flydsl"


class InferenceRound:
    """Test the new kernels and settings on the accumulated version, keep what passes and profile the result."""

    def __init__(self, target, state, workload):
        self.target = target
        self.state = state
        self.workload = workload
        rounds = state["rounds"]
        self.head = Version(state["version"])
        # What the last round measured. A plugin run may have moved the branch since.
        self.start = self.current = Version(rounds[-1]["commit"]) if rounds else self.head
        self.noise = rounds[0]["noise"] if rounds else None
        # What the current version measured, and what the last comparison did.
        self.metrics = rounds[-1].get("metrics", {}) if rounds else {}
        self.measured = {}
        self.has_tests = bool(rounds and (state["candidates"] or state["skipped"] or target.settings))
        self.trials = []
        self.gain = 0.0

    def run(self):
        candidates = [Candidate(**candidate) for candidate in self.state["candidates"]]
        baseline = {}
        is_first = self.noise is None
        for skipped in self.state["skipped"]:
            reason = (
                "differs from the measured kernel" if is_first else "another kernel is as fast at every Point"
            )
            self._drop([Candidate(**skipped).name], reason)
        if is_first:
            baseline = self._measure_baseline(candidates)
        else:
            candidates = self.test_interfaces(candidates)
            self.take_back()
            self._report(f"measuring {len(candidates)} kernels")
            self.test_kernels(candidates)
            self.test_settings()
            self._report("measured")
        details = {**self._summarize(), **baseline}
        is_valid = details["improved"] is not None or not self.has_tests
        outcome = Outcome.SUCCESS if is_valid else Outcome.UNMET
        reason = next_step(details["total_gain"], self.target.goal, details["rounds_without_improvement"])
        is_reached = self.target.goal is not None and details["total_gain"] >= self.target.goal
        is_dropped = self.has_tests and self.current == self.start
        # A version that did not change keeps its trace, and one that reached the goal needs none. The version that
        # missed the final acceptance has none yet.
        if self.state["acceptance"] or not (is_dropped or is_reached):
            self._report("profiling")
            try:
                self.workload.profile(self.current)
                self._save_context(details)
            except WorkloadError as error:
                outcome, reason = Outcome.UNMET, f"no complete trace: {describe_error(error)}"
        with tempfile.TemporaryDirectory() as directory:
            self.current.create(Path(directory))
            save_patch(Path(directory, "checkout"), base=self.head.commit)
        return Result(target=self.target, outcome=outcome, reason=reason, details=details)

    def _measure_baseline(self, candidates):
        """The first round completes the measurements of the committed kernels and the schemas, and changes no kernel.

        The baseline has every committed kernel that qualifies, so none may lack its measurements.
        """
        self.current = self.current.with_kernels(candidates)
        exported = self._export_schemas()
        self._report("measuring the baseline and its noise")
        measured = self.workload.measure(self.current, repeats=NOISE_REPEATS)
        self.noise = {metric: measured[metric]["noise"] for metric in METRICS}
        self.metrics = {metric: measured[metric]["value"] for metric in METRICS}
        return {"baseline": self.metrics, **exported}

    def _export_schemas(self):
        """Add the schemas that a kernel for the workload can be written for, where no file has the Points."""
        self._report("checking what AKLR serves and exporting the Points without a schema")
        try:
            schemas = self.workload.export_schemas(self.current, EXPORT_LANGUAGE)
        except NotMeasuredError:
            raise
        except Exception as error:
            # Whatever else failed, the baseline can be measured.
            print(f"No schemas were added: {describe_error(error)}", flush=True)
            return {"schemas": {}, "export_failure": describe_error(error)}
        self.current = self.current.with_schemas(schemas)
        return {"schemas": schemas}

    def test_interfaces(self, kernels):
        """Keep the interfaces that plugin runs committed since the last round unless they cost time by themselves.

        Returns the kernels that are left to test.
        """
        if self.head == self.start:
            return kernels
        self._report("measuring the new interfaces")
        if self._test(self.head, INTERFACES):
            return kernels
        lost = [kernel for kernel in kernels if self.head.has(kernel.op) and not self.start.has(kernel.op)]
        for kernel in lost:
            self._drop([kernel.name], "its interface was dropped")
        return [kernel for kernel in kernels if kernel not in lost]

    def take_back(self):
        """Set what the target removes back to the baseline, whatever it costs, and measure the difference."""
        if not self.target.remove:
            return
        self._report("measuring the version without what is taken back")
        new = self.current.without(self.target.remove, self.state["rounds"][0]["commit"])
        names = self._names_of_removed()
        try:
            comparison = self._compare(new, ())
        except VersionError as error:
            self._drop(names, describe_error(error))
            return
        self._keep(new, names, comparison, "taken back")

    def _names_of_removed(self):
        return [f"without {path}" for path in self.target.remove]

    def test_kernels(self, kernels, must_gain=False):
        """Keep the kernels together when they are better, else each one that gains by itself. A lone one may be neutral."""
        if not kernels:
            return
        names = [kernel.name for kernel in kernels]
        is_single = len(kernels) == 1
        try:
            new = self.current.with_kernels(kernels)
            is_kept = self._test(
                new, names, confirm=kernels, attempts=2 if is_single else 1, must_gain=must_gain
            )
        except NotServedError as error:
            unused = [kernel for kernel in kernels if kernel.path in error.paths]
            self._drop([kernel.name for kernel in unused], "AKLR did not serve it")
            self.test_kernels([kernel for kernel in kernels if kernel not in unused], must_gain)
            return
        if not is_kept and not is_single:
            for kernel in kernels:
                # Small losses, each within the noise, would add up again to what was just refused.
                self.test_kernels([kernel], must_gain=True)

    def _test(self, new, names, confirm=(), attempts=2, must_gain=False):
        """Keep the new version unless it is worse, or fails to run in every attempt. Returns whether it was kept."""
        try:
            comparison = self._compare(new, confirm)
        except VersionError as error:
            if attempts > 1:
                return self._test(new, names, confirm, attempts - 1, must_gain)
            self._drop(names, describe_error(error))
            return False
        if comparison.worse_metrics:
            self._drop(names, f"worse beyond the noise: {', '.join(comparison.worse_metrics)}", comparison)
            return False
        if len(confirm) > 1 and not comparison.is_improved:
            # One that is worse could hide behind the others.
            self._drop(names, "no gain together: measured one by one", comparison)
            return False
        if must_gain and comparison.gain <= 0:
            self._drop(names, "no gain by itself", comparison)
            return False
        self._keep(new, names, comparison)
        return True

    def test_settings(self):
        for setting in self.target.settings:
            self._report(f"measuring {name_of(setting)}")
            self._test_setting(setting)

    def _test_setting(self, setting):
        """A setting is kept only when it is better twice, because it changes what the user deploys."""
        new = self.current.with_setting(setting)
        try:
            comparisons = [self._compare_once(new)]
            if is_better(comparisons[0]):
                comparisons.append(self._compare_once(new))
        except VersionError as error:
            self._drop([name_of(setting)], describe_error(error))
            return
        smallest = min(comparisons, key=lambda comparison: comparison.gain)
        if all(map(is_better, comparisons)):
            self._keep(new, [name_of(setting)], smallest)
        else:
            self._drop([name_of(setting)], "not better beyond the noise in two measurements", comparisons[-1])

    def _compare(self, new, confirm):
        """One pair decides when it is clear of the noise."""
        comparison = self._compare_once(new, confirm=confirm)
        return self._compare_once(new, repeats=CLOSE_REPEATS) if comparison.is_close_to_noise else comparison

    def _compare_once(self, new, **options):
        self.measured = self.workload.measure(self.current, new, **options)
        return compare(self.target.metric, self.measured, self.noise)

    def _keep(self, version, names, comparison, reason=None):
        self.current = version
        self.metrics = {metric: self.measured[metric]["value"] for metric in METRICS}
        self.gain = compound([self.gain, comparison.gain])
        verdict = "better" if comparison.is_improved else "not worse, the gain is within the noise"
        self._record(names, True, reason or verdict, comparison)

    def _drop(self, names, reason, comparison=None):
        self._record(names, False, reason, comparison)

    def _record(self, names, kept, reason, comparison):
        gains = comparison.gains if comparison else {}
        self.trials.append({"tested": names, "kept": kept, "reason": reason, "gains": gains})

    def _summarize(self):
        rounds = self.state["rounds"]
        metric = self.target.metric
        # Neither says whether the round's kernels and settings brought anything. The gain of the round has both.
        others = (INTERFACES, self._names_of_removed())
        measured = [trial for trial in self.trials if trial["gains"] and trial["tested"] not in others]
        gain_of_new = compound(trial["gains"][metric] for trial in measured if trial["kept"])
        improved = gain_of_new > self.noise[metric] if measured else None
        without_improvement = rounds[-1]["rounds_without_improvement"] if rounds else 0
        if improved is not None:
            without_improvement = 0 if improved else without_improvement + 1
        total_gain = compound([self.state["total_gain"], self.gain])
        kept = [name for trial in self.trials if trial["kept"] for name in trial["tested"]]
        return {
            "round": self.state["round"],
            "workload": self.target.workload,
            "concurrency": self.target.concurrency,
            "metric": metric,
            "goal": self.target.goal,
            "version": self.state["version"],
            "candidates": [*self.state["candidates"], *self.state["skipped"]],
            "trials": self.trials,
            "noise": self.noise,
            "metrics": self.metrics,
            "gain": self.gain,
            "total_gain": total_gain,
            "improved": improved,
            "rounds_without_improvement": without_improvement,
            "summary": f"round {self.state['round']}: {', '.join(kept) or 'baseline'} ({percent(self.gain)})",
        }

    def _save_context(self, details):
        """What the diagnosis reads beside the traces."""
        if TRACES.is_dir():
            names = ("metric", "goal", "noise", "gain", "total_gain", "baseline", "metrics")
            # Only the first round measures the baseline itself. The gains of the others are over it.
            first_round = self.state["rounds"][0] if self.state["rounds"] else {}
            facts = {**first_round, **details}
            measured = {name: facts[name] for name in names if name in facts}
            (TRACES / "measured.json").write_text(json.dumps(measured, indent=2))

    def _report(self, activity):
        total = compound([self.state["total_gain"], self.gain])
        columns = dashboard_columns(self.state["round"], total, self.target.goal)
        ProgressReporter().stage(self.target.id, activity, columns)


def is_better(comparison):
    return comparison.is_improved and not comparison.worse_metrics


def name_of(setting):
    return ", ".join(f"{name}={value}" for values in setting.values() for name, value in values.items())
