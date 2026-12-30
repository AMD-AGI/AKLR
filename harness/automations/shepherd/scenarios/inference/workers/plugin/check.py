"""Confirm on a GPU that the workload calls the interface an agent wrote, and take the schemas its kernels need. A
change without an interface is confirmed to run the workload.

The agent's code runs here, in a job without secrets. Nothing is committed unless the workload calls it.
"""

import json
import re
import subprocess
import sys
import textwrap
from pathlib import Path

from common.worker.reporter import ProgressReporter, replace_file
from scenarios.inference.workers.version import (
    VERSION,
    StepError,
    Version,
    is_changeable,
    run_in_version,
    target_files,
)
from scenarios.inference.workers.workload import WorkloadCli

# What the agent of add-aklr-plugin.md uploads, in the directory that agent_files names.
AGENT_PATCH = "plugin.patch"
AGENT_REPORT = "report.md"
CALLS = "calls.json"
# AKLR's findings that a kernel's outputs or its speed were judged, so it ran.
JUDGED = {"wrong_outputs", "numeric_mismatch", "regressed", "not_faster", "no_qualifying_workload"}
BASELINE_KERNEL = """from aklr.core.contract.registry import ContractRegistry


def run(**call):
    return ContractRegistry.default().get("{contract}").baseline.baseline(**call)
"""


class PluginCheck:
    def __init__(self, target, directory):
        self.target = target
        self.directory = directory
        self.progress = ProgressReporter()

    def run(self):
        report, patch = (agent_files(self.target) / name for name in (AGENT_REPORT, AGENT_PATCH))
        if report.is_file():
            replace_file(target_files(self.target) / "agent_report.md", report.read_text())
        if not patch.is_file() or not patch.read_bytes():
            raise StepError(
                "the agent wrote no interface; agent_report.md or the summary of the run says why"
            )
        subprocess.run(["git", "apply", "--index", patch.resolve()], cwd=VERSION, check=True)
        changed = run_git("diff", "--cached", "--no-renames", "--name-only").splitlines()
        if refused := [path for path in changed if not is_changeable(path)]:
            raise StepError(f"the agent changed files that no request changes: {', '.join(refused)}")
        framework = self.target.workload.split("/")[2]
        own_tests = [path for path in changed if Path(path).match("test_*.py") and (VERSION / path).is_file()]
        self._stage("hook tests")
        run_in_version("hook tests", "pytest", "-q", f"tests/plugins/{framework}/test_hook.py", *own_tests)
        self._stage("running the workload")
        workload = WorkloadCli(self.target, self.directory)
        if not self.target.interface:
            # There is nothing to export. What the change gives, the next round measures.
            workload.list_calls(self._commit())
            return {}
        added = workload.export_schemas(self._commit(), self.target.language, changed)
        if not added:
            replace_file(target_files(self.target) / CALLS, json.dumps(workload.calls, indent=2))
            raise StepError(
                f"no call reached the new interface with a Point to export; {CALLS} has those that AKLR saw"
            )
        self._stage("running the baseline")
        for schema in added:
            check_baseline(schema, self.directory / "validation" / Path(schema).stem)
        return added

    def _stage(self, name):
        self.progress.stage(self.target.id, name)

    def _commit(self):
        """The version with the interface, committed so that the benchmarks can check it out."""
        identity = ["-c", "user.name=AKLR shepherd", "-c", "user.email=shepherd@users.noreply.github.com"]
        tree = run_git("write-tree")
        return Version(run_git(*identity, "commit-tree", tree, "-p", "HEAD", "-m", "interface"))


def agent_files(target):
    """The directory of the target's agent, which is the name of its artifact too: a run has an agent for each target."""
    return Path(f"interface-{target.id}")


def check_baseline(schema, report):
    """Raise StepError when AKLR's validation cannot run the op's Baseline, which every kernel is compared with.

    It validates a kernel that calls the Baseline. Whether that one is accurate or fast says nothing here.
    """
    text = (VERSION / schema).read_text()
    kernel = BASELINE_KERNEL.format(contract=json.loads(text)["contract_id"])
    # AKLR accepts only its own layout of a schema's text, so everything else stays as it is.
    sources = textwrap.indent(
        json.dumps([{"path": "kernel.py", "content": kernel}], indent=2), "    "
    ).strip()
    for old, new in {
        r'"language": "\w+"': '"language": "flydsl"',
        r'"entry_point": "[^"]+"': '"entry_point": "kernel.py::run"',
        r'"sources": \[\]': f'"sources": {sources}',
    }.items():
        text = re.sub(old, lambda _, new=new: new, text, count=1)
    file = VERSION / Path(schema).with_name("baseline.json")
    file.write_text(text)
    try:
        # A fault of the machine is reported like one of the Baseline, but does not repeat.
        problem = validation_problem(file, report / "first") and validation_problem(file, report / "second")
    finally:
        file.unlink()
    if problem:
        raise StepError(f"AKLR's validation cannot run the baseline of {schema}: {problem}")


def validation_problem(file, report):
    """Why AKLR's validation could not run the kernel in the schema file, or None."""
    command = [sys.executable, "-m", "aklr", "validate", "--validators", "bench", "--num-trials", "1"]
    done = subprocess.run([*command, "--out", report.resolve(), file.relative_to(VERSION)], cwd=VERSION)
    if not (report / "report.json").is_file():
        return f"it ended with {done.returncode} and without a report; the job's log has its output"
    (bench,) = json.loads((report / "report.json").read_text())["validators"]
    findings = [*bench["findings"], *bench["demotions"]]
    problems = [finding["detail"] for finding in findings if finding["code"] not in JUDGED]
    return next(iter([*problems, *bench.get("skipped_schemas", {}).values()]), None)


def run_git(*arguments):
    done = subprocess.run(["git", *arguments], cwd=VERSION, check=True, capture_output=True, text=True)
    return done.stdout.strip()
