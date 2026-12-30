"""Has `aklr validate` measure and judge kernels, in a sandbox of its own with a fresh clone that no agent could touch.

A kernel runs while it is validated. It cannot change the clone, so not the code that judges it, but it could write
where the report is written.
"""

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

from common.worker.reporter import ProgressReporter
from common.worker.result import RESULTS_DIRECTORY
from scenarios.kernel.workers.kernel.gpu import run_on_gpu
from scenarios.kernel.workers.kernel.sandbox import Sandbox

WORK_DIRECTORY = Path("/tmp/aklr-kernel")


class CampaignError(RuntimeError):
    """A step failed, so the target has no result."""


@dataclass(frozen=True)
class Verdict:
    """What `aklr validate` found on one kernel file."""

    path: str
    # False when the platform failed, which says nothing about the kernel.
    is_judged: bool
    # Why the kernel is not accepted, or "".
    rejection: str
    # Each Point's axes, accuracy, microseconds a call, and speedup over the baseline and over the served kernel, None where none is served.
    points: list
    # The file with its measurements, or "" when AKLR has none that differ from the file's own.
    measured: str
    # What AKLR objects to, as codes with their details.
    problems: list = field(default_factory=list)
    # For each Point with a served kernel to compare with, by its axes, the speedup over it in every trial.
    trials: dict = field(default_factory=dict)
    # What went wrong at a Point that is not accurate, by its axes: `task_crashed` or `numeric_mismatch`, for instance.
    failures: dict = field(default_factory=dict)


class KernelValidator:
    def __init__(self, target):
        self.target = target
        # Python would import from a directory that a kernel can write.
        self.sandbox = Sandbox(
            WORK_DIRECTORY / target.id / "validator", {"PYTHONNOUSERSITE": "1"}, target.ranks
        )

    def measure(self, paths, hours):
        """The verdict on each of the committed kernel files."""
        ProgressReporter().stage(self.target.id, "measuring")
        self.sandbox.prepare()
        return self._validate("measuring", paths, hours=hours)

    def compare(self, path, text, schema_file):
        """The verdict on a new kernel, which has to beat the one of its schema file where AKLR serves that.

        The sandbox is prepared, and may hold the file already.
        """
        ProgressReporter().stage(self.target.id, "validating")
        if schema_file.has_kernel and not schema_file.is_measured:
            # `aklr validate` compares only with kernels whose measurements are in the base.
            served = str(schema_file.path)
            [verdict] = self._validate("measuring the served kernel", [served], "--validators", "bench")
            if not verdict.measured:
                raise CampaignError(f"the served kernel could not be measured: {verdict.rejection}")
            self._commit(served, verdict.measured)
        self._commit(path, text)
        is_exported = self._run("validating", ["python", "-m", "aklr", "export", "check"])
        [verdict] = self._validate("validating", [path], "--base", "HEAD~1")
        return verdict if is_exported else replace(verdict, rejection="`aklr export check` rejects its file")

    def stress(self, script, path):
        """What is wrong with the kernel when it does not have the GPU to itself, or ""."""
        stage = "stress testing"
        self._run_on_gpu(stage, ["python", script, path], minutes=60)
        lines = [line for line in self.log(stage).read_text().splitlines() if line.startswith("stress: ")]
        if not lines:
            raise CampaignError("the stress test did not run to its end")
        return "" if lines[-1] == "stress: PASS" else lines[-1]

    def _validate(self, stage, paths, *options, hours=2):
        directory = self.sandbox.home / stage.replace(" ", "_")
        command = ["python", "-m", "aklr", "validate", "--out", directory, *options, *paths]
        self._run_on_gpu(stage, command, hours * 60)
        report = self.sandbox.read(directory / "report.json")
        if not report:
            raise CampaignError(f"{stage}: aklr validate wrote no report")
        report = json.loads(report)
        return [read_verdict(report, path, self.sandbox.read(directory / "schemas" / path)) for path in paths]

    def _commit(self, path, text):
        self.sandbox.write(self.sandbox.clone / path, text)
        for command in (["git", "add", "-A"], ["git", "commit", "-qm", "for the validation"]):
            if not self._run("validating", command):
                raise CampaignError(f"{path} could not be committed for the validation")

    def _run(self, stage, command):
        """Run the command without a GPU, logged under its stage. Returns whether it succeeded."""
        return self.sandbox.run(command, hours=0.25, log=self.log(stage))[0] == 0

    def _run_on_gpu(self, stage, command, minutes):
        """Run the command where it can use GPUs, and cannot change the code."""
        confined = self.sandbox.command(command, can_change_code=False, can_use_gpu=True)
        options = {"gpus": self.target.ranks, "note": f"{self.target.id}: {stage}", "cwd": self.sandbox.clone}
        with open(self.log(stage), "a") as log:
            run_on_gpu(confined, self.sandbox.env, minutes, log, **options)

    def log(self, stage):
        log = RESULTS_DIRECTORY / "logs" / self.target.id / f"{stage.replace(' ', '_')}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        return log


def read_verdict(report, path, measured):
    validators = {validator["name"]: validator for validator in report["validators"]}
    problems = [
        (finding["code"], finding["detail"])
        for validator in validators.values()
        for finding in validator["findings"]
        if finding["schema_path"] in (path, None)
    ]
    # One that crashed has no findings.
    problems += [
        ("platform_fault", validator["detail"])
        for validator in validators.values()
        if validator["status"] == "aborted" and not validator["findings"]
    ]
    bench = validators.get("bench", {"records": [], "evaluations": {}})
    if path in bench.get("skipped_schemas", {}):
        problems.append(("skipped", bench["skipped_schemas"][path]))
    return Verdict(
        path=path,
        is_judged=all(code != "platform_fault" for code, _ in problems),
        rejection="; ".join(f"{code}: {detail}" for code, detail in problems),
        points=read_points(bench, path),
        measured=measured,
        problems=problems,
        trials={
            axes: [other / own for own, other in zip(comparison["candidate_ms"], comparison["opponent_ms"])]
            for axes, comparison in read_comparisons(bench, path).items()
        },
        failures={
            json.dumps(record["workload"]["axes"], sort_keys=True): record["verdict"]
            for record in bench["records"]
            if record["schema_path"] == path and record["versus"] == "baseline"
        },
    )


def read_comparisons(bench, path):
    """How the kernel compares with the served one, by the axes of the Point."""
    return {
        json.dumps(record["workload"]["axes"], sort_keys=True): record["comparison"]
        for record in bench["records"]
        if record["schema_path"] == path and record["versus"] == "incumbent" and record["comparison"]
    }


def read_points(bench, path):
    over_served = {axes: comparison["speedup"] for axes, comparison in read_comparisons(bench, path).items()}
    return [
        {
            "kernel": path,
            **{name: point.get(name) for name in ("axes", "accuracy", "speedup", "microseconds")},
            "over_served": over_served.get(json.dumps(point["axes"], sort_keys=True)),
        }
        for point in bench["evaluations"].get(path, {}).values()
    ]


def save_schema(directory, path, text):
    """Save a schema file among the results, in `kernels` or `measured`."""
    saved = RESULTS_DIRECTORY / directory / path
    saved.parent.mkdir(parents=True, exist_ok=True)
    saved.write_text(text)
