"""An experiment campaign: temporary versions of AKLR run the workload through the one interface, without an agent.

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

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.github import as_code
from common.reporter import ProgressReporter
from common.result import RESULTS_DIRECTORY, Outcome, Result
from common.scenario import Scenario, describe_error
from scenarios.inference.decision import METRICS, percent
from scenarios.inference.experiment_target import ExperimentTarget
from scenarios.inference.version import PREPARED, StepError, Version
from scenarios.inference.workload_cli import VersionError, WorkloadCli, check_workload

FILES = "files"
# Shepherd downloads the results of every run in each of its rounds.
MAX_FILES_SIZE = 50 * 2**20
OUTPUT_LENGTH = 4000


class ExperimentScenario(Scenario[ExperimentTarget]):
    title = "Experiment report"
    target_type = ExperimentTarget
    max_targets = 1

    def check_plan(self, targets, inputs):
        (target,) = targets
        check_workload(target)

    def run_target(self, target):
        state = json.loads((PREPARED / "state.json").read_text())
        version, rounds = state["version"], state["rounds"]
        baseline = rounds[0]["commit"] if rounds else version
        with tempfile.TemporaryDirectory(prefix="aklr-experiment-") as directory:
            experiment = Experiment(target, Version(version), baseline, Path(directory))
            try:
                arms = experiment.run()
                ending = {"outcome": Outcome.SUCCESS, "reason": "the experiment ran; what it means is open"}
            except (StepError, VersionError) as error:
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
                **{metric: percent(arm.get("metrics", {}).get(metric, {}).get("gain")) for metric in METRICS},
            }
            for name, arm in arms.items()
        ]


class Experiment:
    """Runs the arms one after the other. `results` has what each gave."""

    def __init__(self, target, version, baseline, directory):
        self.target = target
        self.version = version
        self.baseline = baseline
        self.directory = directory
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
            kept = RESULTS_DIRECTORY / FILES / self.target.id / name
            kept.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, kept)
        return skipped

    def _measure(self, arm):
        """The metrics of the first arm, and those of every other one in turns with the first."""
        first = self.target.arms[0]
        versions = [self._create(first)] if arm is first else [self._create(first), self._create(arm)]
        return {"metrics": self.workload.measure(*versions, repeats=self.target.repeats)}

    def _served(self, arm):
        return {"calls": self.workload.list_calls(self._create(arm))}

    def _profile(self, arm):
        self.workload.profile(self._create(arm))
        return {}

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
        return changed.with_setting({"env": self._environment(arm)})

    def _environment(self, arm):
        """The variables of the arm, and the directory whose files are kept."""
        directory = (self.directory / FILES / arm["name"]).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        return {**arm.get("env", {}), "EXPERIMENT_DIR": str(directory)}


if __name__ == "__main__":
    sys.exit(ExperimentScenario().main())
