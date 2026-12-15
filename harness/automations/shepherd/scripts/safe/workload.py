"""Start the one-GPU pod on Primus-SaFE that a run of run-on-safe.yml runs its campaign in, delete it once
the run is done with it, and put the run's links in the shepherd's progress comment: the provision, cleanup
and publish-track steps of run-on-safe.yml.

    workload.py provision --config safe-mcp.md --stack stack.json
    workload.py cleanup --config safe-mcp.md
    workload.py publish-track --config safe-mcp.md

provision and cleanup read Primus-SaFE alone, at the origin of the primus-safe MCP server's url in the
frontmatter of --config, harness/automations/shepherd/workflows/shared/safe-mcp.md, with USER_APIKEY, the
key SaFE puts in the workloads of its runners, or else SAFE_API_KEY, and trust the PEM CA chain of
SHEPHERD_SAFE_CA for SaFE alone when one is given. Neither needs a GitHub token. No key is ever printed.

provision reads the run's inputs from SHEPHERD_INPUTS_JSON (toJSON(inputs)), or from SHEPHERD_INPUTS when
that is not set, and checks only the pod's: a workspace of `allowed_workspaces`, every size within
`limits`, `defaults` for a size the inputs leave out (missing, null or empty), and fewer than
`max_concurrent` pods of the shepherd's that have not ended.
The campaign's own inputs are scripts/campaign/manager.py check's. It starts the pod
shepherd-<GITHUB_RUN_ID>-<GITHUB_RUN_ATTEMPT>, a PyTorchJob of one GPU in stack.json's aiter image, whose
entry point only sleeps for the pod's timeout_minutes, the timeout SaFE ends it at: the run's job execute
runs the campaign in it through SaFE's SSH, which execs a shell in the pod's running container.
The pod mounts none of the workspace's storage (useWorkspaceStorage false): the campaign works in the pod's
own disk, and SaFE's launcher volume, /shared-data, is mounted whatever the workspace's storage. It writes
workload_id and attempt to GITHUB_OUTPUT; a pod whose id cannot be written there is removed again, since
nothing would ever delete it. It prints one line of JSON of what it started and exits 0, or says on stderr
what it refused and exits 1.

cleanup deletes the pod WORKLOAD_ID, provision's output, only when SaFE has it as the pod
shepherd-<GITHUB_RUN_ID>-<PROVISION_ATTEMPT> in an allowed workspace, whatever its phase. SaFE's delete
marks the workload Stopped, asks the cluster to remove it and marks its record deleted before it answers;
its job manager tears the pod down after that. A workload SaFE no longer has is no failure: when the
delete finds none, a read confirms it is gone. It prints one line of JSON and exits 0, or says on stderr
what it refused and exits 1.

publish-track puts the run's and the pod's links, `[<run id>](<url>) · [pod](<url>)`, in the Track cell of
each target of CAMPAIGN_PAYLOAD (the run's input payload) in the shepherd's progress comment, and moves its
Status on to what the attempt's campaign is now. Its GH_TOKEN reads issues and actions and writes issues;
it has no SaFE key and calls SaFE for nothing: WORKLOAD_ID is the id the run's own provision job gave, of the
form SaFE gives an id. It reads the comment and, just before it writes, the run and the jobs of the attempt
PROVISION_ATTEMPT: the run must be this repository's dispatched run of run-on-safe.yml on main whose title
names ISSUE, and its one job execute must be of that attempt. Status is what
run_on_safe_status.resolve_execute_state makes of that job: `queued` until its campaign has started,
`running` once it has; it goes from `planned`
to `queued` or `running`, or from `queued` to `running`, never back, and no other Status changes. An
attempt that is no longer the run's latest, a run that has completed or an execute that has ended writes
nothing: it prints `"track": "skipped"` with the reason and exits 0, the completed run's wake being the one
to write. A run, job or step status GitHub does not list is never taken as running: like any other run
than this one, it edits nothing and exits 1. A target's row is the one row of a table with a Track column
whose first cell's first code span is the target's schema path, or a suffix of it after a `/`. When a path
begins more than one row, each must carry the code span `run:<payload slug>`, and only rows with this
payload's tag are its own; a payload's targets of one schema need as many rows. It writes over only a
Track that is empty, `—`, this run's, or that of a target still `planned` or `reworking`; it removes the
Track line that an earlier version appended after the table for this same attempt; every other row and
line stays as the comment has it. A target with no such row, rows that do not match its count or are
untagged, a row that names two targets, or a Track of another run edits nothing and exits 1.

fetch_verified_workload is the one check, for cleanup, ssh.py and campaign/execute.py, that a workload id is
the pod of one run attempt in an allowed workspace. A 404 means SaFE has no such workload only with SaFE's
own errorCode; a gateway's 404 is a failure. SafeTransientError is a failure the same call may get past: no
connection, 429 or 5xx.

Each exits 2 when its configuration or environment is wrong, having done nothing.
"""

import argparse
import base64
import json
import os
import re
import ssl
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_on_safe_status  # noqa: E402
from run_on_safe_status import EXECUTE_JOB_NAME, WAITING_JOB_STATUSES, WORKFLOW  # noqa: E402

from safe import config as safe_config  # noqa: E402

WORKLOAD_NAME_PATTERN = re.compile(r"shepherd-[1-9][0-9]{0,19}-[1-9][0-9]{0,9}")
TERMINAL_WORKLOAD_PHASES = ("Succeeded", "Failed", "Stopped", "Evicted")
WORKLOAD_PAGE_SIZE = 1000
WORKLOAD_KIND = "PyTorchJob"
RESOURCE_FIELDS = safe_config.RESOURCE_FIELDS
RESOURCE_CONFIG_KEYS = ("max_concurrent", "allowed_workspaces", "defaults", "limits")
WORKLOAD_ID_PATTERN = safe_config.WORKLOAD_ID_PATTERN
workload_name = safe_config.workload_name
RUN_ID_PATTERN = re.compile(r"[1-9][0-9]{0,19}")
RUN_ATTEMPT_PATTERN = re.compile(r"[1-9][0-9]{0,9}")
ISSUE_PATTERN = re.compile(r"[1-9][0-9]{0,9}")
SAFE_KEY_VARIABLES = ("USER_APIKEY", "SAFE_API_KEY")
# SaFE's launcher runs the entry point with bash, or sh without it, and the pod ends when it returns.
IDLE_ENTRYPOINT = (
    "# The campaign's pod: it idles until its timeout, while the run's job execute works in it over SSH.\n"
    "exec sleep {seconds}\n"
)
SHEPHERD_WORKFLOW_ID = "shepherd"
REACTION_MARKER = "<!-- gh-aw-comment-type: reaction -->"
APP_SLUG_PATTERN = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")
COMMENT_PAGE_SIZE = 100
MAX_COMMENT_LENGTH = 65536
SCHEMA_PATH_PATTERN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._/-]*\.json")
CAMPAIGN_SLUG_PATTERN = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")
TABLE_CELL_SEPARATOR_PATTERN = re.compile(r"(?<!\\)\|")
TABLE_DELIMITER_CELL_PATTERN = re.compile(r"\s*:?-+:?\s*")
CODE_SPAN_PATTERN = re.compile(r"`([^`]+)`")
EMPTY_TRACKS = ("", "—", "-")
RELAUNCHED_STATUSES = ("planned", "reworking")
LIVE_STATUSES = ("planned", "queued", "running")
REPOSITORY_PATTERN = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
REDACTED_VALUES = set()


class SafeRequestError(Exception):
    """A call this script does not do, or a step of it that failed."""


class SafeTransientError(SafeRequestError):
    """A call that did not get through, was throttled (429) or met a server error (5xx): the same call may
    work again. Any other refusal is final."""


class NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


OPENER = urllib.request.build_opener(NoRedirectHandler)


def build_https_opener(environ, ca_variable):
    """An opener with the system's trust, and the CA chain of the variable (PEM) when one is given."""
    extra = environ.get(ca_variable, "").strip()
    if not extra:
        return OPENER
    context = ssl.create_default_context()
    try:
        context.load_verify_locations(cadata=extra)
    except ssl.SSLError as error:
        raise ValueError(f"{ca_variable} is not a PEM certificate: {error}") from None
    return urllib.request.build_opener(NoRedirectHandler, urllib.request.HTTPSHandler(context=context))


def register_sensitive_values(*values):
    """Keep these strings out of everything printed."""
    REDACTED_VALUES.update(value for value in values if isinstance(value, str) and value)


def redact(text):
    for value in sorted(REDACTED_VALUES, key=len, reverse=True):
        text = text.replace(value, "***")
    return text


def send_http_request(method, url, headers, body, opener=OPENER):
    """The one call to the network: the answer's status and body."""
    request = urllib.request.Request(url, data=body, method=method, headers=headers)
    try:
        with opener.open(request, timeout=60) as response:
            return response.status, response.read(16 << 20)
    except urllib.error.HTTPError as error:
        return error.code, error.read(16 << 20)


def request_json(
    method, url, token, body=None, accept="application/json", tolerated=(), quiet=False, opener=OPENER
):
    """An API call whose answer is JSON or nothing; SafeRequestError for any status but 2xx and tolerated.
    A quiet call's refusal gives only the status: its answer may echo a credential. A tolerated status's
    answer that is not JSON is None."""
    where = f"{method} {urllib.parse.urlsplit(url).path}"
    headers = {"Authorization": f"Bearer {token}", "Accept": accept, "User-Agent": "aklr-shepherd"}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    try:
        status, text = send_http_request(method, url, headers, data, opener=opener)
    except OSError as error:
        raise SafeTransientError(redact(f"{where}: {error}")) from None
    if not 200 <= status < 300 and status not in tolerated:
        failure = SafeTransientError if status == 429 or status >= 500 else SafeRequestError
        if quiet:
            raise failure(f"{where}: {status}")
        error_preview = redact(text.decode(errors="replace"))[:300]
        raise failure(redact(f"{where}: {status} {error_preview}"))
    if not text.strip():
        return status, None
    try:
        return status, json.loads(text)
    except ValueError:
        if not 200 <= status < 300:
            return status, None
        raise SafeRequestError(f"{where}: {status}, and the answer is not JSON") from None


class WorkflowApiClient:
    def __init__(self, config, environ, enable_github=True, enable_safe=True):
        if enable_github:
            require_env_vars(environ, "GITHUB_REPOSITORY", "GH_TOKEN")
        self.safe_api_key, self.github_token = None, None
        if enable_safe:
            keys = [environ.get(name) for name in SAFE_KEY_VARIABLES]
            register_sensitive_values(*keys)
            self.safe_api_key = next((key for key in keys if key), None)
            if not self.safe_api_key:
                raise ValueError(f"needs {' or '.join(SAFE_KEY_VARIABLES)}")
            self.safe_url = config["url"].rstrip("/") + "/api/v1"
            self.safe_opener = build_https_opener(environ, "SHEPHERD_SAFE_CA")
        if enable_github:
            if not REPOSITORY_PATTERN.fullmatch(environ["GITHUB_REPOSITORY"]):
                raise ValueError("GITHUB_REPOSITORY is not <owner>/<repo>")
            self.github_url = environ.get("GITHUB_API_URL", "https://api.github.com").rstrip("/")
            self.repository = environ["GITHUB_REPOSITORY"]
            self.github_token = environ["GH_TOKEN"]
            register_sensitive_values(self.github_token)

    def request_github(self, method, path, body=None, tolerated=(), quiet=False):
        url = f"{self.github_url}/repos/{self.repository}{path}"
        return request_json(
            method, url, self.github_token, body, "application/vnd.github+json", tolerated, quiet
        )

    def request_safe(self, method, path, body=None, tolerated=(), quiet=False):
        """A call to SaFE. A tolerated 404 is SaFE's own only with its errorCode: a gateway's 404 says
        nothing of the workload, and is refused."""
        status, answer = request_json(
            method,
            self.safe_url + path,
            self.safe_api_key,
            body,
            tolerated=tolerated,
            quiet=quiet,
            opener=self.safe_opener,
        )
        if status == 404 and not (isinstance(answer, dict) and isinstance(answer.get("errorCode"), str)):
            where = urllib.parse.urlsplit(self.safe_url + path).path
            raise SafeRequestError(f"{method} {where}: 404, and the answer is not SaFE's own")
        return status, answer


def is_strict_integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def require_env_vars(environ, *names):
    missing = [name for name in names if not environ.get(name)]
    if missing:
        raise ValueError(f"needs {', '.join(missing)}")


def build_track_entry(environ, safe_origin, run_id, workload_id):
    """The Track links of a run and its pod, as the request's comment writes them, and the two URLs."""
    server = environ.get("GITHUB_SERVER_URL", "https://github.com").rstrip("/")
    run_url = f"{server}/{environ['GITHUB_REPOSITORY']}/actions/runs/{run_id}"
    pod_url = f"{safe_origin}/training/detail?id={workload_id}"
    return f"Track: {format_track_links(run_id, run_url, pod_url)}", run_url, pod_url


def format_track_links(run_id, run_url, pod_url):
    return f"[{run_id}]({run_url}) · [pod]({pod_url})"


def read_config(path):
    """The page's resource configuration, whole: what a provision and a cleanup are checked against."""
    resources = safe_config.read_resources(path)
    wrong = []
    extra = sorted(set(resources) - {*RESOURCE_CONFIG_KEYS, "url"})
    if extra:
        wrong.append(f"{safe_config.SECTION} has keys it should not: {', '.join(extra)}")
    max_concurrent = resources.get("max_concurrent")
    if not is_strict_integer(max_concurrent) or max_concurrent < 1:
        wrong.append("max_concurrent is not a whole number of at least 1")
    workspaces = resources.get("allowed_workspaces")
    if not isinstance(workspaces, list) or not workspaces:
        wrong.append("allowed_workspaces is not a list of workspaces")
    elif not all(isinstance(workspace, str) and workspace for workspace in workspaces):
        wrong.append("allowed_workspaces is not a list of workspaces")
    defaults, limits = resources.get("defaults"), resources.get("limits")
    if not isinstance(defaults, dict) or not isinstance(limits, dict):
        wrong.append("defaults or limits is not an object")
        raise ValueError(f"{path}: {'; '.join(wrong)}")
    for section_name, section_values in (("defaults", defaults), ("limits", limits)):
        extra = sorted(set(section_values) - set(RESOURCE_FIELDS))
        if extra:
            wrong.append(f"{section_name} has keys it should not: {', '.join(extra)}")
    for field in RESOURCE_FIELDS:
        bounds = limits.get(field)
        low, high = (bounds.get("min"), bounds.get("max")) if isinstance(bounds, dict) else (None, None)
        if not (is_strict_integer(low) and is_strict_integer(high)) or low > high:
            wrong.append(f"limits.{field} is not {{min, max}} of whole numbers")
            continue
        value = defaults.get(field)
        if not is_strict_integer(value) or not low <= value <= high:
            wrong.append(f"defaults.{field} is not a whole number within limits.{field}")
    if wrong:
        raise ValueError(f"{path}: {'; '.join(wrong)}")
    return resources


def read_aiter_image(path):
    image = json.loads(Path(path).read_text(encoding="utf-8")).get("aiter_image")
    if not isinstance(image, str) or "@sha256:" not in image:
        raise ValueError("stack.json's aiter_image is not an image pinned by digest")
    return image


def resolve_resource_sizes(given_inputs, config):
    sizes = {}
    for field in RESOURCE_FIELDS:
        requested_size = given_inputs.get(field)
        if requested_size is None or requested_size == "":
            requested_size = config["defaults"][field]
        value = safe_config.parse_integer(requested_size)
        if value is None:
            raise SafeRequestError(f"{field} {requested_size!r} is not a whole number")
        low, high = config["limits"][field]["min"], config["limits"][field]["max"]
        if not low <= value <= high:
            raise SafeRequestError(f"{field} {value} is outside limits.{field}, {low} to {high}")
        sizes[field] = value
    return sizes


def build_provision_plan(given_inputs, config):
    workspace = given_inputs.get("workspace")
    if not isinstance(workspace, str) or workspace not in config["allowed_workspaces"]:
        raise SafeRequestError(f"workspace {workspace!r} is not one of allowed_workspaces")
    return {"workspace": workspace, "sizes": resolve_resource_sizes(given_inputs, config)}


def count_active_workloads(api_client, config):
    """The shepherd's pods on SaFE that have not ended, in every allowed workspace, page by page."""
    count = 0
    for workspace in config["allowed_workspaces"]:
        offset, total = 0, None
        while total is None or offset < total:
            query = urllib.parse.urlencode(
                {"limit": WORKLOAD_PAGE_SIZE, "offset": offset, "workspaceId": workspace}
            )
            _, workload_page = api_client.request_safe("GET", f"/workloads?{query}")
            workload_page = workload_page if isinstance(workload_page, dict) else {}
            total, items = workload_page.get("totalCount"), workload_page.get("items")
            items = [] if items is None and total == 0 else items
            whole_page = isinstance(items, list) and all(isinstance(item, dict) for item in items)
            if (
                not whole_page
                or not is_strict_integer(total)
                or len(items) != min(WORKLOAD_PAGE_SIZE, max(total - offset, 0))
            ):
                raise SafeRequestError("GET /api/v1/workloads: not a whole list of workloads")
            for item in items:
                workload_name, phase = item.get("displayName"), item.get("phase")
                if (
                    isinstance(workload_name, str)
                    and WORKLOAD_NAME_PATTERN.fullmatch(workload_name)
                    and phase not in TERMINAL_WORKLOAD_PHASES
                ):
                    count += 1
            offset += len(items)
    return count


def rollback_step(operation, step):
    """Undo one step; what it says of it, for the reason that is given."""
    try:
        step()
    except SafeRequestError as error:
        return f"; could not remove {operation}: {error}"
    return f"; removed {operation}"


def create_workload(api_client, image, plan, run, output):
    """Start the run attempt's idle pod and give the run its id; remove the pod if the run cannot have it."""
    workload_name, sizes = safe_config.workload_name(*run), plan["sizes"]
    entry = IDLE_ENTRYPOINT.format(seconds=sizes["timeout_minutes"] * 60)
    body = {
        "displayName": workload_name,
        "description": f"run {run[0]} attempt {run[1]} of {WORKFLOW}",
        "workspaceId": plan["workspace"],
        "groupVersionKind": {"kind": WORKLOAD_KIND, "version": "v1"},
        "images": [image],
        "useWorkspaceStorage": False,
        "entryPoints": [base64.b64encode(entry.encode()).decode("ascii")],
        "resources": [
            {
                "replica": 1,
                "gpu": "1",
                "cpu": str(sizes["cpu"]),
                "memory": f"{sizes['memory_gi']}Gi",
                "sharedMemory": f"{sizes['shared_memory_gi']}Gi",
                "ephemeralStorage": f"{sizes['ephemeral_storage_gi']}Gi",
            }
        ],
        "timeout": sizes["timeout_minutes"] * 60,
    }
    _, workload = api_client.request_safe("POST", "/workloads", body)
    workload_id = workload.get("workloadId") if isinstance(workload, dict) else None
    if not isinstance(workload_id, str) or not WORKLOAD_ID_PATTERN.fullmatch(workload_id):
        raise SafeRequestError(f"SaFE named no workload id for {workload_name}")
    try:
        with open(output, "a", encoding="utf-8") as outputs:
            outputs.write(f"workload_id={workload_id}\nattempt={run[1]}\n")
    except OSError as error:
        undone = rollback_step(
            f"workload {workload_id}", lambda: api_client.request_safe("DELETE", f"/workloads/{workload_id}")
        )
        raise SafeRequestError(f"could not write the outputs: {error.strerror}{undone}") from None
    return {
        "workload_id": workload_id,
        "workload_name": workload_name,
        "attempt": int(run[1]),
        "workspace": plan["workspace"],
        **sizes,
    }


def provision(args, environ):
    config, image = read_config(args.config), read_aiter_image(args.stack)
    legacy = environ.get("SHEPHERD_INPUTS") and not environ.get("SHEPHERD_INPUTS_JSON")
    inputs_var = "SHEPHERD_INPUTS" if legacy else "SHEPHERD_INPUTS_JSON"
    require_env_vars(environ, inputs_var, "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "GITHUB_OUTPUT")
    run = (environ["GITHUB_RUN_ID"], environ["GITHUB_RUN_ATTEMPT"])
    if not RUN_ID_PATTERN.fullmatch(run[0]) or not RUN_ATTEMPT_PATTERN.fullmatch(run[1]):
        raise ValueError("GITHUB_RUN_ID or GITHUB_RUN_ATTEMPT is not a whole number of at least 1")
    given_inputs = json.loads(environ[inputs_var])
    if not isinstance(given_inputs, dict):
        raise ValueError(f"{inputs_var} is not a JSON object")
    api_client = WorkflowApiClient(config, environ, enable_github=False)
    try:
        plan = build_provision_plan(given_inputs, config)
        try:
            running = count_active_workloads(api_client, config)
        except SafeRequestError as error:
            raise SafeRequestError(f"could not count the running pods: {error}") from None
        if running >= config["max_concurrent"]:
            raise SafeRequestError(f"{running} pods run, and max_concurrent is {config['max_concurrent']}")
        provision_result = create_workload(api_client, image, plan, run, environ["GITHUB_OUTPUT"])
    except SafeRequestError as error:
        print(redact(f"workload.py: refused: {error}"), file=sys.stderr)
        return 1
    if environ.get("GITHUB_STEP_SUMMARY"):
        line, _, _ = build_track_entry(environ, config["url"], run[0], provision_result["workload_id"])
        try:
            with open(environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
                summary.write(f"{line}\n")
        except OSError as error:
            print(
                f"workload.py: warning: could not write the step summary: {error.strerror}",
                file=sys.stderr,
            )
    print(json.dumps(provision_result))
    return 0


def fetch_verified_workload(api_client, config, workload_id, expected, missing_ok=False):
    """The workload, when it is still the pod named expected in an allowed workspace; None for one SaFE no
    longer has, when missing_ok. SafeRequestError for any other."""
    if not isinstance(workload_id, str) or not WORKLOAD_ID_PATTERN.fullmatch(workload_id):
        raise SafeRequestError(f"{workload_id!r} is not a workload's id")
    status, workload = api_client.request_safe(
        "GET", f"/workloads/{workload_id}", tolerated=(404,) if missing_ok else ()
    )
    if status == 404:
        return None
    workload = workload if isinstance(workload, dict) else {}
    workload_name, workspace = workload.get("displayName"), workload.get("workspaceId")
    if workload_name != expected:
        raise SafeRequestError(f"workload {workload_id} is {workload_name!r}, not {expected}")
    if workspace not in config["allowed_workspaces"]:
        raise SafeRequestError(f"workload {workload_id} is in {workspace!r}, not one of allowed_workspaces")
    return workload


def fetch_request_run(api_client, run_id, issue):
    """The run, when it is this repository's dispatched run of run-on-safe.yml on main for the issue."""
    _, run = api_client.request_github("GET", f"/actions/runs/{run_id}")
    run = run if isinstance(run, dict) else {}
    path = run.get("path")
    if (
        run.get("id") != int(run_id)
        or not isinstance(path, str)
        or path.split("@", 1)[0] != run_on_safe_status.WORKFLOW_PATH
    ):
        raise SafeRequestError(f"run {run_id} is not a run of {WORKFLOW}")
    head = run.get("head_repository")
    if (
        run.get("event") != "workflow_dispatch"
        or run.get("head_branch") != "main"
        or not isinstance(head, dict)
        or head.get("full_name") != api_client.repository
    ):
        raise SafeRequestError(f"run {run_id} is not a dispatched run of main in {api_client.repository}")
    if run_on_safe_status.issue_number_from_title(run) != issue:
        raise SafeRequestError(
            f"run {run_id} is not a campaign of issue {issue}: {run.get('display_title')!r}"
        )
    return run


def fetch_execute_job(api_client, run_id, attempt):
    """The attempt's one job execute, from a whole list of the attempt's jobs."""
    _, job_list = api_client.request_github(
        "GET", f"/actions/runs/{run_id}/attempts/{attempt}/jobs?per_page=100"
    )
    job_list = job_list if isinstance(job_list, dict) else {}
    jobs, total = job_list.get("jobs"), job_list.get("total_count")
    if not isinstance(jobs, list) or not is_strict_integer(total) or len(jobs) != total:
        raise SafeRequestError(f"run {run_id} attempt {attempt}: not a whole list of jobs")
    execute_jobs = run_on_safe_status.find_execute_jobs(jobs)
    if len(execute_jobs) != 1:
        raise SafeRequestError(
            f"run {run_id} attempt {attempt} has {len(execute_jobs)} jobs {EXECUTE_JOB_NAME}, not one"
        )
    return execute_jobs[0]


def resolve_campaign_state(api_client, run_id, attempt, issue):
    """What the attempt's campaign is now, as GitHub has it: `queued` while its job execute waits for its
    pod's runner, `running` once a runner took it or it started a step; or None and why, for an attempt
    that is no longer the run's latest, or a run or job that has ended, whose rows are the completed run's
    wake's to write. The run must be this repository's dispatched run-on-safe on main for the issue; a
    state GitHub does not list is refused, never taken as running."""
    run = fetch_request_run(api_client, run_id, issue)
    latest = run.get("run_attempt")
    if latest != int(attempt) or not is_strict_integer(latest):
        return None, f"run {run_id} is at attempt {latest}, not {attempt}"
    status = run.get("status")
    if status == "completed":
        return None, f"run {run_id} has completed"
    if status not in (*WAITING_JOB_STATUSES, "in_progress"):
        raise SafeRequestError(f"run {run_id} is {status!r}, a status GitHub does not list")
    job = fetch_execute_job(api_client, run_id, attempt)
    job_attempt = job.get("run_attempt")
    if job_attempt != int(attempt) or not is_strict_integer(job_attempt):
        raise SafeRequestError(
            f"run {run_id} listed its job {EXECUTE_JOB_NAME} of attempt {job_attempt}, not {attempt}"
        )
    state = run_on_safe_status.resolve_execute_state(job)
    if state is None:
        raise SafeRequestError(
            f"run {run_id} attempt {attempt}: its job {EXECUTE_JOB_NAME} is {job.get('status')!r}"
            " with steps, a state GitHub does not list"
        )
    if state == "ended":
        return None, f"{EXECUTE_JOB_NAME} has ended"
    return ("queued" if state == "waiting" else "running"), None


def cleanup(args, environ):
    config = read_config(args.config)
    require_env_vars(environ, "WORKLOAD_ID", "GITHUB_RUN_ID", "PROVISION_ATTEMPT")
    workload_id, run_id, attempt = (
        environ["WORKLOAD_ID"],
        environ["GITHUB_RUN_ID"],
        environ["PROVISION_ATTEMPT"],
    )
    if not WORKLOAD_ID_PATTERN.fullmatch(workload_id):
        raise ValueError("WORKLOAD_ID is not a workload's id")
    if not RUN_ID_PATTERN.fullmatch(run_id) or not RUN_ATTEMPT_PATTERN.fullmatch(attempt):
        raise ValueError("GITHUB_RUN_ID or PROVISION_ATTEMPT is not a whole number of at least 1")
    api_client = WorkflowApiClient(config, environ, enable_github=False)
    workload_name = safe_config.workload_name(run_id, attempt)
    result = {"workload_id": workload_id, "name": workload_name, "workload": "absent"}
    try:
        workload = fetch_verified_workload(api_client, config, workload_id, workload_name, missing_ok=True)
        if workload is not None:
            status, _ = api_client.request_safe("DELETE", f"/workloads/{workload_id}", tolerated=(404,))
            if status != 404:
                result = {**result, "workspace": workload["workspaceId"], "workload": "deleted"}
            elif (
                fetch_verified_workload(api_client, config, workload_id, workload_name, missing_ok=True)
                is not None
            ):
                raise SafeRequestError(f"SaFE found no workload {workload_id} to delete, and still has it")
    except SafeRequestError as error:
        print(redact(f"workload.py: refused: {error}"), file=sys.stderr)
        return 1
    print(json.dumps(result))
    return 0


def find_progress_comment(api_client, issue, bot_login):
    """The comment gh-aw's add-comment of the shepherd rewrites: the latest of its App's comments on the issue
    that carry the shepherd's caller marker and are no reaction."""
    marker = f"<!-- gh-aw-workflow-call-id: {api_client.repository}/{SHEPHERD_WORKFLOW_ID} -->"
    progress_comment, page = None, 1
    while True:
        _, comments = api_client.request_github(
            "GET", f"/issues/{issue}/comments?per_page={COMMENT_PAGE_SIZE}&page={page}"
        )
        if not isinstance(comments, list) or not all(isinstance(comment, dict) for comment in comments):
            raise SafeRequestError(f"GET /issues/{issue}/comments: not a list of comments")
        for comment in comments:
            body, user = comment.get("body"), comment.get("user")
            user = user if isinstance(user, dict) else {}
            if (
                isinstance(body, str)
                and marker in body
                and REACTION_MARKER not in body
                and user.get("login") == bot_login
                and user.get("type") == "Bot"
                and is_strict_integer(comment.get("id"))
            ):
                progress_comment = comment
        if len(comments) < COMMENT_PAGE_SIZE:
            return progress_comment
        page += 1


def extract_campaign_schemas(environ):
    """The slug of CAMPAIGN_PAYLOAD and the schema path of each of its targets, in order."""
    try:
        payload = json.loads(environ.get("CAMPAIGN_PAYLOAD", ""))
    except json.JSONDecodeError as error:
        raise ValueError(f"CAMPAIGN_PAYLOAD is not JSON: {error}") from None
    targets = payload.get("targets") if isinstance(payload, dict) else None
    if not isinstance(targets, list) or not targets:
        raise ValueError("CAMPAIGN_PAYLOAD has no targets")
    slug = payload.get("slug")
    if not isinstance(slug, str) or not CAMPAIGN_SLUG_PATTERN.fullmatch(slug):
        raise ValueError("CAMPAIGN_PAYLOAD has no slug")
    schemas = []
    for target in targets:
        schema = target.get("schema") if isinstance(target, dict) else None
        if not isinstance(schema, str) or not SCHEMA_PATH_PATTERN.fullmatch(schema):
            raise ValueError(f"CAMPAIGN_PAYLOAD target {target!r} has no schema path")
        schemas.append(schema)
    return slug, schemas


def parse_table_cells(line):
    """The cells of a Markdown table row between its outer pipes, or None for a line that is no row."""
    stripped = line.strip()
    if len(stripped) < 2 or not stripped.startswith("|") or not stripped.endswith("|"):
        return None
    return TABLE_CELL_SEPARATOR_PATTERN.split(line[line.index("|") + 1 : line.rindex("|")])


def find_track_rows(lines):
    """(line index, cells, Track column, Status column or None) of each body row of a table with a Track
    column."""
    rows, header, columns = [], None, None
    for index, line in enumerate(lines):
        cells = parse_table_cells(line)
        if cells is None:
            header = columns = None
        elif columns is not None:
            if columns and len(cells) == len(header):
                rows.append((index, cells, *columns))
        elif (
            header is not None
            and len(cells) == len(header)
            and all(TABLE_DELIMITER_CELL_PATTERN.fullmatch(cell) for cell in cells)
        ):
            names = [cell.strip() for cell in header]
            status = names.index("Status") if "Status" in names else None
            columns = (names.index("Track"), status) if "Track" in names else ()
        else:
            header = cells
    return rows


def insert_track_links(body, slug, schemas, links, run_url, legacy_block, live):
    """The comment's body with the links in the Track cell of each target's row, and its Status moved on to
    the live state, never back."""
    lines = body.split("\n")
    rows_by_schema = {schema: [] for schema in schemas}
    unique_schemas = list(rows_by_schema)
    for row in find_track_rows(lines):
        codes = CODE_SPAN_PATTERN.findall(row[1][0])
        path = codes[0] if codes else None
        tag = next((code for code in codes[1:] if code.startswith("run:")), None)
        named = [
            schema for schema in unique_schemas if path and (schema == path or schema.endswith(f"/{path}"))
        ]
        if len(named) > 1:
            raise SafeRequestError(f"the row of `{path}` names {len(named)} targets of the campaign")
        for schema in named:
            rows_by_schema[schema].append((row, tag))
    edits = []
    for schema, rows in rows_by_schema.items():
        if len(rows) > 1 and any(tag is None for _, tag in rows):
            raise SafeRequestError(f"{schema} begins {len(rows)} rows, some untagged by `run:<slug>`")
        own = [row for row, tag in rows if tag in (None, f"run:{slug}")]
        if len(own) != schemas.count(schema):
            raise SafeRequestError(
                f"the progress comment has {len(own) or 'no'} rows for {schema}, not {schemas.count(schema)}"
            )
        edits.extend((schema, row) for row in own)
    for schema, (index, cells, track, status) in edits:
        state = cells[status].strip() if status is not None else ""
        current = cells[track].strip()
        if not (current in EMPTY_TRACKS or f"({run_url})" in current or state in RELAUNCHED_STATUSES):
            raise SafeRequestError(f"the Track of {schema} is another run's: {current}")
        cells[track] = f" {links} "
        if state in LIVE_STATUSES and LIVE_STATUSES.index(state) < LIVE_STATUSES.index(live):
            cells[status] = cells[status].replace(state, live)
        line = lines[index]
        lines[index] = f"{line[: line.index('|')]}|{'|'.join(cells)}|{line[line.rindex('|') + 1 :]}"
    edited = "\n".join(lines)
    return edited.removesuffix(f"\n\n{legacy_block}")


def publish_track(args, environ):
    safe_origin = safe_config.read_safe_origin(args.config)
    require_env_vars(
        environ, "ISSUE", "WORKLOAD_ID", "PROVISION_ATTEMPT", "GITHUB_RUN_ID", "APP_SLUG", "CAMPAIGN_PAYLOAD"
    )
    issue, workload_id = environ["ISSUE"], environ["WORKLOAD_ID"]
    run_id, attempt, slug = environ["GITHUB_RUN_ID"], environ["PROVISION_ATTEMPT"], environ["APP_SLUG"]
    if not ISSUE_PATTERN.fullmatch(issue):
        raise ValueError("ISSUE is not an issue's number")
    if not WORKLOAD_ID_PATTERN.fullmatch(workload_id):
        raise ValueError("WORKLOAD_ID is not a workload's id")
    if not RUN_ID_PATTERN.fullmatch(run_id) or not RUN_ATTEMPT_PATTERN.fullmatch(attempt):
        raise ValueError("GITHUB_RUN_ID or PROVISION_ATTEMPT is not a whole number of at least 1")
    if not APP_SLUG_PATTERN.fullmatch(slug):
        raise ValueError("APP_SLUG is not a GitHub App's slug")
    campaign_slug, schemas = extract_campaign_schemas(environ)
    api_client = WorkflowApiClient({}, environ, enable_safe=False)
    line, run_url, pod_url = build_track_entry(environ, safe_origin, run_id, workload_id)
    legacy_block = f"<!-- aklr-shepherd-track: {run_id}-{attempt} -->\n{line}"
    try:
        comment = find_progress_comment(api_client, issue, f"{slug}[bot]")
        if comment is None:
            raise SafeRequestError(f"issue {issue} has no progress comment of {slug}[bot]")
        body = comment["body"]
        live, stale = resolve_campaign_state(api_client, run_id, attempt, issue)
        if live is None:
            skipped = {"issue": int(issue), "comment_id": comment["id"], "track": "skipped", "reason": stale}
            print(json.dumps(skipped))
            return 0
        links = format_track_links(run_id, run_url, pod_url)
        edited = insert_track_links(body, campaign_slug, schemas, links, run_url, legacy_block, live)
        result = {"issue": int(issue), "comment_id": comment["id"], "track": "present", "execute": live}
        if edited != body:
            if len(edited) > MAX_COMMENT_LENGTH:
                raise SafeRequestError(f"comment {comment['id']} would be longer than {MAX_COMMENT_LENGTH}")
            api_client.request_github("PATCH", f"/issues/comments/{comment['id']}", {"body": edited})
            result["track"] = "added"
    except SafeRequestError as error:
        print(redact(f"workload.py: refused: {error}"), file=sys.stderr)
        return 1
    print(json.dumps(result))
    return 0


def main(argv, environ=None):
    environ = os.environ if environ is None else environ
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for command_name in ("provision", "cleanup", "publish-track"):
        command = commands.add_parser(command_name)
        command.add_argument("--config", required=True)
        if command_name == "provision":
            command.add_argument("--stack", required=True)
    args = parser.parse_args(argv)
    try:
        commands_by_name = {
            "provision": provision,
            "cleanup": cleanup,
            "publish-track": publish_track,
        }
        return commands_by_name[args.command](args, environ)
    except (OSError, ValueError, KeyError, AttributeError) as error:
        print(redact(f"workload.py: {type(error).__name__}: {error}"), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
