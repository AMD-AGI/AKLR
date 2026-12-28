"""The one class that a scenario extends: how its targets are checked, carried out and reported."""

import argparse
import json
import os
import socket
import sys
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Generic

from common.github import as_code, set_output, table_lines
from common.reporter import ProgressReporter
from common.result import Outcome, Result
from common.target import TargetT

# GitHub allows 65,536 characters in the body of a pull request, which adds a few of its own.
MAX_REPORT_LENGTH = 60_000
PLAN_FILE = Path("plan.json")
REPORT_FILE = Path("report.md")


class Scenario(ABC, Generic[TargetT]):
    # A scenario must give these: two attributes of its class and how to carry out a target.

    @property
    @abstractmethod
    def title(self) -> str:
        """The title of the report."""

    @property
    @abstractmethod
    def target_type(self) -> type[TargetT]:
        """The scenario's subclass of Target."""

    @abstractmethod
    def run_target(self, target: TargetT) -> Result:
        """Do what the target asks and return its Result. An exception is a FAILURE with the exception as the reason."""

    # A scenario overrides these where it differs.

    max_targets: int = 64

    def check_plan(self, targets: Sequence[TargetT], inputs: dict) -> None:
        """Check what no target can check by itself. Raise ValueError to refuse the plan."""

    def group_targets(self, targets: Sequence[TargetT]) -> list[list[TargetT]]:
        """Split the targets into groups. A group shares one job; by default every target has its own."""
        return [[target] for target in targets]

    def run_targets(self, targets: Sequence[TargetT]) -> Iterator[Result]:
        """Yield the Result of each target as soon as it ends, from `attempt`. By default one runs after the other."""
        for target in targets:
            yield self.attempt(target)

    def report_columns(self, target: TargetT, result: Result | None) -> dict:
        """More columns for the target's row in the report, by heading. `result` is None when it has none."""
        return {}

    def report_details(self, target: TargetT, result: Result | None) -> list[dict]:
        """Rows of evidence on the target, shown in a table of their own. `result` is None when it has none."""
        return []

    # What all scenarios share. Each job of the Worker workflow runs the scenario's module with its command.

    def main(self, argv: Sequence[str] | None = None) -> int:
        """Run the command. Returns the exit code."""
        parser = argparse.ArgumentParser(description=self.title)
        commands = {"plan": self._write_plan, "run": self._run, "report": self._write_report}
        parser.add_argument("command", choices=commands)
        return commands[parser.parse_args(argv).command]() or 0

    def attempt(self, target: TargetT) -> Result:
        """The target's Result, also when run_target raises, so that the other targets go on."""
        try:
            return self.run_target(target)
        except Exception as error:
            return Result(target=target, outcome=Outcome.FAILURE, reason=describe_error(error))

    def _write_plan(self):
        """Save the checked plan and output the matrix. A refused plan is saved with the reason."""
        inputs = json.loads(os.environ["INPUTS"])
        plan = {**inputs, "workflow": os.environ["GITHUB_WORKFLOW"], "head": os.environ["GITHUB_SHA"]}
        try:
            targets = self._parse_targets(inputs["targets"])
            self.check_plan(targets, inputs)
        except ValueError as error:
            PLAN_FILE.write_text(json.dumps({**plan, "refused": str(error)}, indent=2) + "\n")
            sys.exit(f"The plan was refused: {error}")
        plan["targets"] = [asdict(target) for target in targets]
        PLAN_FILE.write_text(json.dumps(plan, indent=2) + "\n")
        jobs = [
            {"group": index, "targets": [asdict(target) for target in group]}
            for index, group in enumerate(self.group_targets(targets))
        ]
        set_output("matrix", {"include": jobs})

    def _parse_targets(self, text):
        requested = json.loads(text)
        if not isinstance(requested, list) or not 1 <= len(requested) <= self.max_targets:
            raise ValueError(f"targets must be a JSON array of at least 1 and at most {self.max_targets}")
        targets = [self.target_type.from_dict(target) for target in requested]
        ids = [target.id for target in targets]
        if len(set(ids)) != len(ids):
            raise ValueError(f"target ids must be unique: {ids}")
        return targets

    def _run(self):
        """Run the job's unfinished targets and save each result as soon as there is one. 1 when a target broke down."""
        has_failed = False
        for result in self.run_targets(self._unfinished_targets()):
            result.save()
            ending = f"{result.outcome.value}, {result.reason}"
            ProgressReporter().stage(result.target.id, ending)
            print(f"{result.target.id}: {ending}", flush=True)
            has_failed |= result.outcome == Outcome.FAILURE
        return int(has_failed)

    def _unfinished_targets(self):
        """The targets of the job, without those that ended before a person had GitHub run the job again."""
        unfinished = []
        for data in json.loads(os.environ["GROUP_TARGETS"]):
            target = self.target_type.from_dict(data)
            result = Result.load(target)
            if result and result.outcome.is_final:
                print(f"{target.id}: finished in an earlier attempt", flush=True)
            else:
                unfinished.append(target)
        return unfinished

    def _write_report(self):
        """Write the report and output whether every target met its goal."""
        plan = json.loads(PLAN_FILE.read_text()) if PLAN_FILE.is_file() else {}
        run = f"{os.environ['GITHUB_RUN_ID']}, attempt {os.environ['GITHUB_RUN_ATTEMPT']}"
        if not plan or "refused" in plan:
            reason = plan.get("refused") or "planning failed before the plan was saved; see the run's log"
            achieved = False
            lines = [f"No target was started in run {run}: {as_code(reason)}"]
        else:
            targets = [self.target_type.from_dict(target) for target in plan["targets"]]
            results = [Result.load(target) for target in targets]
            achieved = all(result and result.outcome == Outcome.SUCCESS for result in results)
            lines = [
                f"- Run: {run}",
                f"- Commit: `{plan['head']}`",
                f"- Why: {as_code(plan.get('reason') or 'dispatched by a person')}",
                f"- Every goal met: {json.dumps(achieved)}",
                "",
                *table_lines([self._report_row(*pair) for pair in zip(targets, results)]),
                "",
                self._next_steps(plan, results),
            ]
            details = [row for pair in zip(targets, results) for row in self.report_details(*pair)]
            if details:
                evidence = [
                    "",
                    "<details><summary>Evidence</summary>",
                    "",
                    *table_lines(details),
                    "",
                    "</details>",
                ]
                is_too_long = len("\n".join([*lines, *evidence])) > MAX_REPORT_LENGTH
                lines += (
                    ["", "The evidence is too long to show here: see the results in the run's artifacts."]
                    if is_too_long
                    else evidence
                )
        REPORT_FILE.write_text("\n".join([f"# {self.title}", "", *lines]) + "\n")
        set_output("achieved", achieved)

    def _report_row(self, target, result):
        return {
            "Target": target.id,
            "Status": result.outcome.value if result else "missing",
            **self.report_columns(target, result),
            "Why it ended": as_code(result.reason if result else None),
        }

    def _next_steps(self, plan, results):
        """How a person dispatches the targets again. Shepherd does it by itself where it is asked to."""
        pairs = zip(plan["targets"], results)
        unfinished = [target for target, result in pairs if not (result and result.outcome.is_final)]
        issue = plan.get("issue", "")
        targets = json.dumps(unfinished or plan["targets"], separators=(",", ":"))
        command = f"gh workflow run {plan['workflow']}.yml -f issue={issue} -f targets='{targets}'"
        which = "the unfinished targets" if unfinished else "the targets"
        start = "from their last checkpoints" if issue else "from the start"
        return f"To run {which} again, {start}: `{command}`."


def describe_error(error):
    """The error without the machine's name: the repository may be public."""
    return str(error).replace(socket.gethostname(), "the machine")[-500:]
