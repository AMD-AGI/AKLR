"""The runs of a repository's Workers and Shepherds. GitHub's runs and artifacts are the only record: nothing is stored here."""

import json
import re
import tempfile
from datetime import datetime, timedelta, timezone
from functools import cached_property
from pathlib import Path

SHEPHERD = Path(__file__).resolve().parents[2]
EVENTS_WORKFLOW = SHEPHERD / "workflows/shepherd-events.yml"
# The triage, which finds the scenario of a request that names none. Its name is also the label that asks for it.
TRIAGE = "shepherd"
MAIN = "main"
# Shepherd repairs the automation on a branch of the request, and runs its Workers from there before a person merges it.
REPAIR_BRANCH = "shepherd/fix-"
# The run-name of every Worker workflow, of every Shepherd and of the triage.
RUN_TITLE = re.compile(r"[^#]+ #(\d+)")
# As long as publisher.cjs keeps what a run left.
HISTORY_PERIOD = timedelta(days=65)


class WorkerRun:
    """One Worker run, as of its latest attempt."""

    def __init__(self, repository, issue, data):
        self.repository = repository
        # 0 for a trial that a person dispatched without an issue. It belongs to no request.
        self.issue = issue
        self.id = data["id"]
        self.attempt = data["run_attempt"]
        # The file of the workflow. GitHub may add the ref.
        self.workflow = data["path"].split("@")[0]
        # The automation it runs: a branch, and the commit of it.
        self.branch = data["head_branch"]
        self.commit = data["head_sha"]
        self.is_finished = data["status"] == "completed"
        # None until the run finished.
        self.conclusion = data["conclusion"]
        self.started_at = parse_time(data["run_started_at"])
        # Only for a finished run.
        self.ended_at = parse_time(data["updated_at"])

    @cached_property
    def artifacts(self):
        return self.repository.list_artifacts(self.id)

    @cached_property
    def target_ids(self):
        """The ids of the targets. Empty while the run has no plan, and when planning failed before it had one."""
        if not self.plan:
            return set()
        targets = self.plan["targets"]
        # A plan that was not accepted still holds the text it was given.
        return read_target_ids(targets if isinstance(targets, str) else json.dumps(targets))

    @property
    def targets(self):
        """The targets it was started for. Empty while the run has no plan, and when the plan was refused."""
        return self.plan["targets"] if self.plan and "refused" not in self.plan else []

    @cached_property
    def plan(self):
        """The saved plan, or None. One that was not accepted has the reason in `refused`."""
        plan = self._read_artifact("plan", "plan.json")
        return json.loads(plan) if plan else None

    @cached_property
    def refusal(self):
        """Why the run was refused before it started anything, or None. A refused run has no plan."""
        return None if self.find_artifact("plan") else self._read_artifact("refused", "refused.txt")

    def find_artifact(self, name):
        return next((artifact for artifact in self.artifacts if artifact["name"] == name), None)

    def _read_artifact(self, name, file):
        artifact = self.find_artifact(name)
        if not artifact:
            return None
        with tempfile.TemporaryDirectory() as directory:
            self.repository.download_artifact(artifact, directory)
            return Path(directory, file).read_text()


def worker_runs(repository, issue=None):
    """The recent Worker runs, oldest first: those of the issue, or all."""
    runs = [
        WorkerRun(repository, run_issue, data)
        for workflow in worker_workflows()
        for run_issue, data in recent_runs(repository, workflow)
        if issue in (None, run_issue)
    ]
    return sorted(runs, key=lambda run: run.id)


def scenario_shepherds():
    """The Shepherd of every scenario, the workflow <scenario>-orchestrator, by the label that asks for it."""
    sources = SHEPHERD.glob("workflows/*-orchestrator.md")
    # Beside a source lies its Chinese version, <name>.zh.md.
    names = sorted(source.stem for source in sources if "." not in source.stem)
    return {f"shepherd-{name.removesuffix('-orchestrator')}": name for name in names}


def shepherd_workflows():
    """The triage and the Shepherd of every scenario, by the name of the workflow."""
    return [TRIAGE, *scenario_shepherds().values()]


def worker_workflows():
    """The Worker workflow of every scenario: those shepherd-events.yml listens to, but for the Shepherds."""
    names = re.search(r"^    workflows: \[(.+)\]$", EVENTS_WORKFLOW.read_text(), re.M)[1].split(",")
    return [f"{name.strip()}.yml" for name in names if name.strip() not in shepherd_workflows()]


def recent_runs(repository, workflow):
    """The workflow's runs on main or a repair whose title names an issue, each as the issue and GitHub's data."""
    since = (datetime.now(timezone.utc) - HISTORY_PERIOD).strftime("%Y-%m-%d")
    query = f"event=workflow_dispatch&per_page=100&created=%3E%3D{since}"
    runs = repository.list(f"actions/workflows/{workflow}/runs?{query}", "workflow_runs")
    titled_runs = [
        (RUN_TITLE.fullmatch(data["display_title"]), data)
        for data in runs
        if data["head_branch"] == MAIN or is_repair(data["head_branch"])
    ]
    return [(int(title[1]), data) for title, data in titled_runs if title]


def is_repair(branch):
    return branch.startswith(REPAIR_BRANCH)


def read_target_ids(targets):
    """The ids in the targets a Worker was given as JSON. Invalid targets have none: the plan's check refuses them."""
    try:
        return {target["id"] for target in json.loads(targets)}
    except (ValueError, TypeError, KeyError):
        return set()


def parse_time(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))
