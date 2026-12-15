import re

WORKFLOW = "run-on-safe.yml"
WORKFLOW_PATH = f".github/workflows/{WORKFLOW}"
EXECUTE_JOB_NAME = "execute"
POD_WAIT_STEP_NAME = "Wait for SaFE pod"
CAMPAIGN_STEP_NAME = "Run campaigns as UID 65534"
WAITING_JOB_STATUSES = ("queued", "waiting", "pending", "requested")
STARTED_STEP_STATUSES = ("in_progress", "completed")
STEP_STATUSES = (*WAITING_JOB_STATUSES, *STARTED_STEP_STATUSES)
CAMPAIGN_TITLE_PATTERN = re.compile(r"campaign #([1-9][0-9]{0,9}) (\S+)(?: x([1-9]))?")


def issue_number_from_title(run):
    match = CAMPAIGN_TITLE_PATTERN.match(run.get("display_title") or "")
    return match.group(1) if match else None


def campaign_count_from_title(run):
    match = CAMPAIGN_TITLE_PATTERN.match(run.get("display_title") or "")
    return int(match.group(3) or 1) if match else 0


def find_execute_jobs(jobs):
    return [job for job in jobs if isinstance(job, dict) and job.get("name") == EXECUTE_JOB_NAME]


def get_started_step_names(job):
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


def resolve_execute_state(job):
    status, started_step_names = job.get("status"), get_started_step_names(job)
    if started_step_names is None:
        return None
    if status == "completed":
        return "ended"
    if status in (*WAITING_JOB_STATUSES, "in_progress"):
        return "started" if CAMPAIGN_STEP_NAME in started_step_names else "waiting"
    return None
