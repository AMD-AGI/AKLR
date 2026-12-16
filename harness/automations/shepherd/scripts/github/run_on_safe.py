import re

WORKFLOW = "run-on-safe.yml"
WORKFLOW_PATH = f".github/workflows/{WORKFLOW}"
PROVISION_JOB_NAME = "provision"
WAIT_JOB_NAME = "wait"
EXECUTE_JOB_NAME = "execute"
WAIT_STEP_NAME = "Wait for SaFE pod"
CAMPAIGN_STEP_NAME = "Run campaigns as UID 65534"
CREATE_STEP_NAME = "Create SaFE workload"
RECORD_STEP_NAMES = (CREATE_STEP_NAME, "Upload SaFE workload metadata")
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


def resolve_attempt_state(jobs, attempt):
    provision = find_attempt_job(jobs, PROVISION_JOB_NAME, attempt)
    wait = find_attempt_job(jobs, WAIT_JOB_NAME, attempt)
    execute = find_attempt_job(jobs, EXECUTE_JOB_NAME, attempt)
    if provision is None:
        raise RunStateError(f"has 0 jobs {PROVISION_JOB_NAME}, not one")
    recorded = all(step_succeeded(provision, name) for name in RECORD_STEP_NAMES)
    if not recorded:
        if wait is not None or execute is not None:
            early = WAIT_JOB_NAME if wait is not None else EXECUTE_JOB_NAME
            raise RunStateError(f"has {early} before its pod's record")
        return "unrecorded"
    if wait is None and execute is None:
        provision_failed = provision["status"] == "completed" and provision.get("conclusion") != "success"
        return "provision-ended" if provision_failed else "waiting"
    if wait is None:
        raise RunStateError(f"has {EXECUTE_JOB_NAME} without {WAIT_JOB_NAME}")
    if wait["status"] != "completed":
        if execute is not None:
            raise RunStateError(f"has {EXECUTE_JOB_NAME} before {WAIT_JOB_NAME} ended")
        return "waiting"
    wait_ready = wait.get("conclusion") == "success" and step_succeeded(wait, WAIT_STEP_NAME)
    if not wait_ready:
        if execute is not None and execute["status"] == "completed":
            return "skipped"
        return "wait-ended"
    if execute is None:
        return "started"
    if execute["status"] == "completed":
        return "ended" if CAMPAIGN_STEP_NAME in get_started_step_names(execute) else "skipped"
    for step in find_steps(execute, CAMPAIGN_STEP_NAME):
        if step.get("status") == "completed":
            return "skipped" if step.get("conclusion") == "skipped" else "ended"
    return "started"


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


def fetch_attempt_jobs(client, run_id, attempt):
    job_list = client.request(
        "GET", f"/actions/runs/{run_id}/attempts/{attempt}/jobs?per_page={JOBS_PER_PAGE}"
    )
    job_list = job_list if isinstance(job_list, dict) else {}
    jobs, total = job_list.get("jobs"), job_list.get("total_count")
    if not isinstance(jobs, list) or not is_strict_integer(total) or len(jobs) != total:
        raise RunStateError(f"run {run_id} attempt {attempt}: not a whole list of jobs")
    return jobs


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
    try:
        state = resolve_attempt_state(fetch_attempt_jobs(client, run_id, attempt), attempt)
    except RunStateError as error:
        raise RunStateError(f"run {run_id} attempt {attempt}: {error}") from None
    skipped = {
        "unrecorded": f"run {run_id} attempt {attempt} has not recorded its pod",
        "provision-ended": f"{PROVISION_JOB_NAME} has ended without {WAIT_JOB_NAME}",
        "wait-ended": f"{WAIT_JOB_NAME} has ended without {EXECUTE_JOB_NAME}",
        "ended": f"{EXECUTE_JOB_NAME} has ended",
        "skipped": f"{EXECUTE_JOB_NAME} has ended",
    }
    if state in skipped:
        return None, skipped[state], run
    return ("running" if state == "started" else "queued"), None, run
