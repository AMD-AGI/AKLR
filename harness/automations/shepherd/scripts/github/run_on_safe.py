import re

WORKFLOW = "run-on-safe.yml"
WORKFLOW_PATH = f".github/workflows/{WORKFLOW}"
PROVISION_JOB_NAME = "provision"
WAIT_JOB_NAME = "wait"
EXECUTE_JOB_NAME = "execute"
WAIT_STEP_NAME = "Wait for SaFE pod"
CREATE_STEP_NAME = "Create SaFE workload"
WAITING_JOB_STATUSES = ("queued", "waiting", "pending", "requested")
STARTED_STEP_STATUSES = ("in_progress", "completed")
STEP_STATUSES = (*WAITING_JOB_STATUSES, *STARTED_STEP_STATUSES)
CAMPAIGN_TITLE_PATTERN = re.compile(r"campaign #([1-9][0-9]{0,9}) (\S+)(?: x([1-9]))?")
RUN_ID_PATTERN = re.compile(r"[1-9][0-9]{0,19}")
RUN_ATTEMPT_PATTERN = re.compile(r"[1-9][0-9]{0,9}")


class RunStateError(Exception):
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


def format_track_links(run_id, run_url, pod_url):
    return f"[{run_id}]({run_url}) · [pod]({pod_url})"


def format_track_line(run_id, run_url, pod_url):
    return f"Track: {format_track_links(run_id, run_url, pod_url)}"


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


def step_succeeded(job, name):
    return any(step.get("conclusion") == "success" for step in find_steps(job, name))


def find_steps(job, name):
    steps = job.get("steps") if isinstance(job.get("steps"), list) else []
    return [step for step in steps if isinstance(step, dict) and step.get("name") == name]


def find_attempt_job(jobs, name, attempt):
    listed = [job for job in jobs if isinstance(job, dict) and job.get("name") == name]
    if len(listed) > 1:
        raise RunStateError(f"has {len(listed)} jobs {name}, not one")
    if not listed:
        return None
    job = listed[0]
    job_attempt = job.get("run_attempt")
    if not is_strict_integer(job_attempt) or job_attempt != int(attempt):
        raise RunStateError(f"listed its job {name} of attempt {job_attempt}, not {attempt}")
    if job.get("status") not in STEP_STATUSES or get_started_step_names(job) is None:
        raise RunStateError(
            f"its job {name} is {job.get('status')!r} with steps, a state GitHub does not list"
        )
    return job


def fetch_request_run(client, run_id, issue):
    run = client.request("GET", f"/actions/runs/{run_id}")
    run = run if isinstance(run, dict) else {}
    path = run.get("path")
    if run.get("id") != int(run_id) or not isinstance(path, str) or path.split("@", 1)[0] != WORKFLOW_PATH:
        raise RunStateError(f"run {run_id} is not a run of {WORKFLOW}")
    head = run.get("head_repository")
    if (
        run.get("event") != "workflow_dispatch"
        or run.get("head_branch") != "main"
        or not isinstance(head, dict)
        or head.get("full_name") != client.repository
    ):
        raise RunStateError(f"run {run_id} is not a dispatched run of main in {client.repository}")
    if issue_number_from_title(run) != issue:
        raise RunStateError(f"run {run_id} is not a campaign of issue {issue}: {run.get('display_title')!r}")
    return run
