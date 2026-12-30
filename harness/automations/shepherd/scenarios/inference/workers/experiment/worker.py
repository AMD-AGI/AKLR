"""An experiment Worker: temporary versions of AKLR run the workload through the one interface, without an agent.

Nothing of it reaches the request's branch. Its patches are in the plan, and what they write to $EXPERIMENT_DIR is kept with
the results.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from common.github import as_code
from common.worker.base import Worker, describe_error
from common.worker.reporter import ProgressReporter
from common.worker.result import Outcome, Result
from scenarios.inference.acceptance.metrics import OFFICIAL, percent
from scenarios.inference.workers.experiment.target import ExperimentTarget
from scenarios.inference.workers.version import PREPARED, VERSION, Candidate, StepError, Version, target_files
from scenarios.inference.workers.workload import (
    NotServedError,
    VersionError,
    WorkloadCli,
    check_accuracy,
    check_workloads,
)

FILES = "files"
# Shepherd downloads the results of every run in each of its rounds.
MAX_FILES_SIZE = 50 * 2**20
OUTPUT_LENGTH = 4000


class ExperimentWorker(Worker[ExperimentTarget]):
    title = "Experiment report"
    target_type = ExperimentTarget

    def check_plan(self, targets, inputs):
        check_workloads(targets)
        for target in targets:
            if target.run == "accuracy":
                check_accuracy(target)

    def run_target(self, target):
        state = json.loads((PREPARED / "state.json").read_text())
        version, rounds = state["version"], state["rounds"]
        baseline = rounds[0]["commit"] if rounds else version
        kernels = {kernel["path"]: Candidate(**kernel) for kernel in state.get("candidates", ())}
        with tempfile.TemporaryDirectory(prefix="aklr-experiment-") as directory:
            experiment = Experiment(target, Version(version), baseline, Path(directory), kernels)
            try:
                arms = experiment.run()
                ending = {"outcome": Outcome.SUCCESS, "reason": "the experiment ran; what it means is open"}
            except (StepError, VersionError, NotServedError) as error:
                # A fault of the experiment's own changes. The arms before it are still evidence.
                arms = experiment.results
                ending = {"outcome": Outcome.UNMET, "reason": describe_error(error)}
            finally:
                skipped = experiment.keep_files()
        details = {"version": version, "arms": arms, "files_too_large": skipped}
        return Result(target=target, details=details, **ending)

    def report_columns(self, target, result):
        return {"Question": as_code(target.question), "Runs": as_code(target.run)}

    def report_details(self, target, result):
        arms = result.details.get("arms", {}) if result else {}
        return [
            {
                "Arm": as_code(name),
                **{
                    title: percent(arm.get("metrics", {}).get(name, {}).get("gain"))
                    for name, title in OFFICIAL.items()
                },
            }
            for name, arm in arms.items()
        ]


class Experiment:
    """Runs the arms one after the other. `results` has what each gave."""

    def __init__(self, target, version, baseline, directory, kernels=None):
        self.target = target
        self.version = version
        self.baseline = baseline
        self.directory = directory
        # The kernels that the arms name, by path, as prepare.py saved them.
        self.kernels = kernels or {}
        self.workload = WorkloadCli(target, directory / "runs")
        self.results = {}

    def run(self):
        run_arm = getattr(self, f"_{self.target.run}")
        for arm in self.target.arms:
            ProgressReporter().stage(self.target.id, f"running {arm['name']}")
            self.results[arm["name"]] = run_arm(arm)
        return self.results

    def keep_files(self):
        """Move what the arms wrote to the results. Returns the files left out for their size."""
        left, skipped = MAX_FILES_SIZE, []
        written = self.directory / FILES
        files = (path for path in written.rglob("*") if path.is_file() and not path.is_symlink())
        for file in sorted(files, key=lambda path: path.stat().st_size):
            name = file.relative_to(written)
            left -= file.stat().st_size
            if left < 0:
                skipped.append(str(name))
                continue
            kept = target_files(self.target) / name
            kept.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, kept)
        return skipped

    def _measure(self, arm):
        """The metrics of the first arm, and those of every other one in turns with the first."""
        first = self.target.arms[0]
        versions = [self._create(first)] if arm is first else [self._create(first), self._create(arm)]
        # A kernel that AKLR does not serve would be measured as no difference.
        new = {} if arm is first or not arm.get("kernels") else {"confirm": self._kernels_of(arm)}
        return {"metrics": self.workload.measure(*versions, repeats=self.target.repeats, **new)}

    def _served(self, arm):
        return {"calls": self.workload.list_calls(self._create(arm))}

    def _profile(self, arm):
        self.workload.profile(self._create(arm), self.target.windows)
        return {}

    def _accuracy(self, arm):
        """The verdict of the accuracy benchmark, which serves the job's own checkout: the target has no other arm."""
        version = self._create(arm)
        version.change(VERSION)
        return {"accuracy": self.workload.accuracy(version)}

    def _script(self, arm):
        """Run the script in the arm's checkout, on the machine's GPUs, without a server."""
        checkout = self.directory / "checkouts" / arm["name"]
        checkout.mkdir(parents=True)
        self._create(arm).create(checkout)
        code = checkout / "checkout"
        environment = {**os.environ, **self._environment(arm), "PYTHONPATH": str(code)}
        command = [sys.executable, self.target.script]
        done = subprocess.run(
            command, cwd=code, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        print(done.stdout, flush=True)
        output = done.stdout[-OUTPUT_LENGTH:]
        if done.returncode:
            raise StepError(f"{self.target.script} of {arm['name']} ended with {done.returncode}: {output}")
        return {"output": output}

    def _create(self, arm):
        changed = self.version.without(arm.get("remove", ()), self.baseline).with_patch(arm.get("patch", ""))
        changed = changed.with_kernels(self._kernels_of(arm)).with_packages(arm.get("packages", {}))
        return changed.with_setting({"env": self._environment(arm), "arguments": arm.get("arguments", {})})

    def _kernels_of(self, arm):
        return [self.kernels[path] for path in arm.get("kernels", ())]

    def _environment(self, arm):
        """The variables of the arm, and the directory whose files are kept."""
        directory = (self.directory / FILES / arm["name"]).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        return {**arm.get("env", {}), "EXPERIMENT_DIR": str(directory)}


if __name__ == "__main__":
    sys.exit(ExperimentWorker().main())
