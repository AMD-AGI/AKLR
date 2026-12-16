import re

WORKFLOW = "run-on-safe.yml"
WORKFLOW_PATH = f".github/workflows/{WORKFLOW}"
TRACK_WORKFLOW = "run-on-safe-track.yml"
EXECUTE_JOB_NAME = "execute"
POD_WAIT_STEP_NAME = "Wait for SaFE pod"
CAMPAIGN_STEP_NAME = "Run campaigns as UID 65534"
RECORD_STEP_NAMES = ("Create SaFE workload", "Upload SaFE workload metadata")
WAITING_JOB_STATUSES = ("queued", "waiting", "pending", "requested")
STARTED_STEP_STATUSES = ("in_progress", "completed")
STEP_STATUSES = (*WAITING_JOB_STATUSES, *STARTED_STEP_STATUSES)
CAMPAIGN_TITLE_PATTERN = re.compile(r"campaign #([1-9][0-9]{0,9}) (\S+)(?: x([1-9]))?")
RUN_ID_PATTERN = re.compile(r"[1-9][0-9]{0,19}")
RUN_ATTEMPT_PATTERN = re.compile(r"[1-9][0-9]{0,9}")
JOBS_PER_PAGE = 100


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


def step_succeeded(job, name):
    steps = job.get("steps") if isinstance(job.get("steps"), list) else []
    return any(
        isinstance(step, dict) and step.get("name") == name and step.get("conclusion") == "success"
        for step in steps
    )


def resolve_execute_state(job):
    status, started_step_names = job.get("status"), get_started_step_names(job)
    if started_step_names is None:
        return None
    if status == "completed":
        return "ended"
    if status in (*WAITING_JOB_STATUSES, "in_progress"):
        started = CAMPAIGN_STEP_NAME in started_step_names or step_succeeded(job, POD_WAIT_STEP_NAME)
        return "started" if started else "waiting"
    return None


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


def fetch_execute_job(client, run_id, attempt):
    job_list = client.request(
        "GET", f"/actions/runs/{run_id}/attempts/{attempt}/jobs?per_page={JOBS_PER_PAGE}"
    )
    job_list = job_list if isinstance(job_list, dict) else {}
    jobs, total = job_list.get("jobs"), job_list.get("total_count")
    if not isinstance(jobs, list) or not is_strict_integer(total) or len(jobs) != total:
        raise RunStateError(f"run {run_id} attempt {attempt}: not a whole list of jobs")
    execute_jobs = find_execute_jobs(jobs)
    if len(execute_jobs) != 1:
        raise RunStateError(
            f"run {run_id} attempt {attempt} has {len(execute_jobs)} jobs {EXECUTE_JOB_NAME}, not one"
        )
    return execute_jobs[0]


def resolve_campaign_state(client, run_id, attempt, issue, bot):
    run = fetch_request_run(client, run_id, issue)
    actor = (run.get("actor") or {}).get("login")
    if actor != bot:
        raise RunStateError(f"run {run_id} was not started by {bot}: {actor!r}")
    latest = run.get("run_attempt")
    if latest != int(attempt) or not is_strict_integer(latest):
        return None, f"run {run_id} is at attempt {latest}, not {attempt}", run
    status = run.get("status")
    if status == "completed":
        return None, f"run {run_id} has completed", run
    if status not in (*WAITING_JOB_STATUSES, "in_progress"):
        raise RunStateError(f"run {run_id} is {status!r}, a status GitHub does not list")
    job = fetch_execute_job(client, run_id, attempt)
    job_attempt = job.get("run_attempt")
    if job_attempt != int(attempt) or not is_strict_integer(job_attempt):
        raise RunStateError(
            f"run {run_id} listed its job {EXECUTE_JOB_NAME} of attempt {job_attempt}, not {attempt}"
        )
    state = resolve_execute_state(job)
    if state is None:
        raise RunStateError(
            f"run {run_id} attempt {attempt}: its job {EXECUTE_JOB_NAME} is {job.get('status')!r}"
            " with steps, a state GitHub does not list"
        )
    if state == "ended":
        return None, f"{EXECUTE_JOB_NAME} has ended", run
    if not all(step_succeeded(job, name) for name in RECORD_STEP_NAMES):
        return None, f"run {run_id} attempt {attempt} has not recorded its pod", run
    return ("queued" if state == "waiting" else "running"), None, run
