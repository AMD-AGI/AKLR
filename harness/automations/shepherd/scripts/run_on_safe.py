"""What the shepherd's scripts agree on about a run of the workflow run-on-safe: where GitHub publishes it,
the title its run-name gives a run, its campaign job, and that job's state. Standard library alone.

The job execute runs on a CPU runner, which takes it at once: it waits there for the run's SaFE pod in its
step POD_WAIT_STEP_NAME, then runs the campaigns in the pod in its step CAMPAIGN_STEP_NAME. Only that step,
once it runs or ran, is a campaign that started; a runner, the job's status and its earlier steps are not.
"""

import re

WORKFLOW = "run-on-safe.yml"
WORKFLOW_PATH = f".github/workflows/{WORKFLOW}"
EXECUTE_JOB_NAME = "execute"
POD_WAIT_STEP_NAME = "Wait for SaFE pod"
CAMPAIGN_STEP_NAME = "Run campaigns as UID 65534"
WAITING_JOB_STATUSES = ("queued", "waiting", "pending", "requested")
# A step not yet run is listed `pending` or `queued`; one that ran or runs, `in_progress` or `completed`.
STARTED_STEP_STATUSES = ("in_progress", "completed")
STEP_STATUSES = (*WAITING_JOB_STATUSES, *STARTED_STEP_STATUSES)
CAMPAIGN_TITLE_PATTERN = re.compile(r"campaign #([1-9][0-9]{0,9}) (\S+)(?: x([1-9]))?")


def issue_number_from_title(run):
    found = CAMPAIGN_TITLE_PATTERN.match(run.get("display_title") or "")
    return found.group(1) if found else None


def campaign_count_from_title(run):
    """How many campaigns the run has: its title says so when they are several."""
    found = CAMPAIGN_TITLE_PATTERN.match(run.get("display_title") or "")
    return int(found.group(3) or 1) if found else 0


def execute_jobs(jobs):
    """The jobs of a listing that are the run's campaign job."""
    return [job for job in jobs if isinstance(job, dict) and job.get("name") == EXECUTE_JOB_NAME]


def started_steps(job):
    """The names of the job's steps that run or ran, not those `pending` or `queued`; None when its steps are
    not a list of steps of a status GitHub lists. A step skipped is listed `completed` but never ran."""
    steps = job.get("steps") or []
    if not isinstance(steps, list) or not all(
        isinstance(step, dict) and step.get("status") in STEP_STATUSES for step in steps
    ):
        return None
    return [
        step.get("name")
        for step in steps
        if step.get("status") in STARTED_STEP_STATUSES and step.get("conclusion") != "skipped"
    ]


def execute_state(job):
    """What the campaign job is, as a listing of its attempt's jobs gives it: `waiting` until its campaign
    step runs, for its runner or its pod, `started` once that step runs or ran, `ended` once the job
    completed; None for a status, or steps, GitHub does not list."""
    status, started = job.get("status"), started_steps(job)
    if started is None:
        return None
    if status == "completed":
        return "ended"
    if status in (*WAITING_JOB_STATUSES, "in_progress"):
        return "started" if CAMPAIGN_STEP_NAME in started else "waiting"
    return None
