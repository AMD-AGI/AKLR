import re

WORKFLOW = "run-on-safe.yml"
WORKFLOW_PATH = f".github/workflows/{WORKFLOW}"
WAIT_STEP_NAME = "Wait for SaFE pod"
CREATE_STEP_NAME = "Create SaFE workload"
EXECUTE_STEP_NAME = "Run campaigns as UID 65534"
DELETE_STEP_NAME = "Delete SaFE workload"
WAITING_JOB_STATUSES = ("queued", "waiting", "pending", "requested")
STEP_STATUSES = (*WAITING_JOB_STATUSES, "in_progress", "completed")
CAMPAIGN_TITLE_PATTERN = re.compile(r"campaign #([1-9][0-9]{0,9}) (\S+)(?: x([1-9]))?")
RUN_ID_PATTERN = re.compile(r"[1-9][0-9]{0,19}")
RUN_ATTEMPT_PATTERN = re.compile(r"[1-9][0-9]{0,9}")


class RunStateError(RuntimeError):
    pass


def is_strict_integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def issue_number_from_title(run):
    match = CAMPAIGN_TITLE_PATTERN.match(run.get("display_title") or "")
    return match.group(1) if match else None


def campaign_count_from_title(run):
    match = CAMPAIGN_TITLE_PATTERN.match(run.get("display_title") or "")
    return int(match.group(3) or 1) if match else 0


def build_run_url(environ, run_id):
    server = environ.get("GITHUB_SERVER_URL", "https://github.com").rstrip("/")
    return f"{server}/{environ['GITHUB_REPOSITORY']}/actions/runs/{run_id}"


def format_track_line(run_id, run_url, pod_url):
    return f"Track: [{run_id}]({run_url}) · [pod]({pod_url})"


def rejected_before_launch(jobs, attempt):
    """A failed-jobs rerun can enter execute without repeating check."""
    ran = {
        job["name"]: job
        for job in jobs
        if job.get("run_attempt") == attempt and job.get("conclusion") != "skipped"
    }
    job = ran.get("execute") or ran.get("check")
    if not job or job.get("conclusion") not in ("failure", "cancelled") or "provision" in ran:
        return False
    if job["name"] == "check":
        return True
    steps = {step["name"]: step.get("conclusion") for step in job.get("steps", [])}
    if CREATE_STEP_NAME in steps:
        return steps[CREATE_STEP_NAME] == "skipped"
    return steps.get("Check the attempt's campaign") == "failure"


def pod_steps(jobs, attempt):
    """Collect the lifecycle steps of one pod attempt."""
    found = {}
    fallback = {}
    for job in jobs:
        for step in job.get("steps") or []:
            name = step.get("name")
            if name not in (CREATE_STEP_NAME, WAIT_STEP_NAME, EXECUTE_STEP_NAME, DELETE_STEP_NAME):
                continue
            steps = fallback if name == DELETE_STEP_NAME and job.get("name") == "cleanup" else found
            if (
                name in steps
                or not is_strict_integer(job.get("run_attempt"))
                or job["run_attempt"] != attempt
                or job.get("status") not in STEP_STATUSES
                or step.get("status") not in STEP_STATUSES
            ):
                raise RunStateError(f"invalid or ambiguous {name} for attempt {attempt}")
            steps[name] = step
    # A failed key revocation can trigger cleanup after the pod was already released.
    if found.get(DELETE_STEP_NAME, {}).get("conclusion") != "success":
        found.update(fallback)
    return found


def is_main_dispatch(run, repository):
    head = run.get("head_repository")
    return (
        run.get("event") == "workflow_dispatch"
        and run.get("head_branch") == "main"
        and isinstance(head, dict)
        and head.get("full_name") == repository
    )


def fetch_request_run(client, run_id, issue, *, minimum_attempt=1):
    run = client.request("GET", f"/actions/runs/{run_id}")
    run = run if isinstance(run, dict) else {}
    path = run.get("path")
    if run.get("id") != int(run_id) or not isinstance(path, str) or path.split("@", 1)[0] != WORKFLOW_PATH:
        raise RunStateError(f"run {run_id} is not a run of {WORKFLOW}")
    if not is_main_dispatch(run, client.repository):
        raise RunStateError(f"run {run_id} is not a dispatched run of main in {client.repository}")
    if issue is not None and issue_number_from_title(run) != issue:
        raise RunStateError(f"run {run_id} is not a campaign of issue {issue}: {run.get('display_title')!r}")
    attempt = run.get("run_attempt")
    if not is_strict_integer(attempt) or attempt < minimum_attempt:
        raise RunStateError(f"run {run_id} is at attempt {attempt!r}, before {minimum_attempt}")
    return run
