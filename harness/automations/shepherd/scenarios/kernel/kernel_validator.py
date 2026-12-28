"""Has `aklr validate` measure and judge kernels, in a sandbox of its own with a fresh clone that no agent could touch.

A kernel runs while it is validated. It cannot change the clone, so not the code that judges it, but it could write
where the report is written.
"""

import json
from dataclasses import dataclass, replace
from pathlib import Path

from common.reporter import ProgressReporter
from common.result import RESULTS_DIRECTORY
from scenarios.kernel.sandbox import Sandbox, gpu_environment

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


class KernelValidator:
    def __init__(self, target, devices):
        self.target = target
        # Python would import from a directory that a kernel can write.
        environment = {**gpu_environment(devices), "PYTHONNOUSERSITE": "1"}
        self.sandbox = Sandbox(WORK_DIRECTORY / target.id / "validator", environment)

    def measure(self, paths, hours):
        """The verdict on each of the committed kernel files."""
        self.sandbox.prepare()
        return self._validate("measuring", paths, hours=hours)

    def compare(self, path, text, schema_file):
        """The verdict on a new kernel, which has to beat the one of its schema file where AKLR serves that."""
        self.sandbox.prepare()
        if schema_file.has_kernel and not schema_file.is_measured:
            # `aklr validate` compares only with kernels whose measurements are in the base.
            served = str(schema_file.path)
            [verdict] = self._validate("measuring the served kernel", [served], "--validators", "bench")
            if not verdict.measured:
                raise CampaignError(f"the served kernel could not be measured: {verdict.rejection}")
            self._commit(served, verdict.measured)
        self._commit(path, text)
        is_exported = self._run("validating", ["python", "-m", "aklr", "export", "check"], hours=0.25)
        [verdict] = self._validate("validating", [path], "--base", "HEAD~1")
        return verdict if is_exported else replace(verdict, rejection="`aklr export check` rejects its file")

    def _validate(self, stage, paths, *options, hours=2):
        ProgressReporter().stage(self.target.id, stage)
        directory = self.sandbox.home / stage.replace(" ", "_")
        command = ["python", "-m", "aklr", "validate", "--out", directory, *options, *paths]
        self._run(stage, command, hours, can_change_code=False)
        report = self.sandbox.read(directory / "report.json")
        if not report:
            raise CampaignError(f"{stage}: aklr validate wrote no report")
        report = json.loads(report)
        return [read_verdict(report, path, self.sandbox.read(directory / "schemas" / path)) for path in paths]

    def _commit(self, path, text):
        self.sandbox.write(self.sandbox.clone / path, text)
        for command in (["git", "add", path], ["git", "commit", "-qm", "for the validation"]):
            if not self._run("validating", command, hours=0.05):
                raise CampaignError(f"{path} could not be committed for the validation")

    def _run(self, stage, command, hours, can_change_code=True):
        """Run the command, logged under its stage. Returns whether it succeeded."""
        log = RESULTS_DIRECTORY / "logs" / self.target.id / f"{stage.replace(' ', '_')}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        return self.sandbox.run(command, hours, log, can_change_code)[0] == 0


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
    bench = validators["bench"]
    if path in bench.get("skipped_schemas", {}):
        problems.append(("skipped", bench["skipped_schemas"][path]))
    return Verdict(
        path=path,
        is_judged=all(code != "platform_fault" for code, _ in problems),
        rejection="; ".join(f"{code}: {detail}" for code, detail in problems),
        points=read_points(bench, path),
        measured=measured,
    )


def read_points(bench, path):
    over_served = {
        json.dumps(record["workload"]["axes"], sort_keys=True): record["comparison"]["speedup"]
        for record in bench["records"]
        if record["schema_path"] == path and record["versus"] == "incumbent" and record["comparison"]
    }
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
