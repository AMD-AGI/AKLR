"""Provision the one-GPU pod on Primus-SaFE that a run of run-on-safe.yml runs on, with a one-time GitHub
Actions runner, remove the secret that held its registration, or cancel such a pod and its run: the
provision and cleanup jobs of run-on-safe.yml, and what the shepherd's safe output cancel_safe_workload
does once its agent has ended.

    launcher.py provision --config safe-mcp.md --stack stack.json --runner-script start_jit_runner.sh
    launcher.py cleanup --config safe-mcp.md
    ISSUE=<n> launcher.py cancel --config safe-mcp.md [--agent-output FILE]
    launcher.py publish-track --config safe-mcp.md

provision, cancel and publish-track read GitHub at GITHUB_API_URL for GITHUB_REPOSITORY with GH_TOKEN; the other three read
Primus-SaFE with SAFE_API_KEY at the origin of the primus-safe MCP server's url in the frontmatter of
--config, harness/automations/shepherd/workflows/shared/safe-mcp.md, trusting the PEM CA chain of SHEPHERD_SAFE_CA for SaFE alone
when one is given. No key, nor a runner's registration, is ever printed, and a call
that carries a registration says only its status when it fails.

provision reads the run's inputs from SHEPHERD_INPUTS_JSON (toJSON(inputs)), or from SHEPHERD_INPUTS when
that is not set, and checks only the pod's: a workspace of `allowed_workspaces`, every size within
`limits`, `defaults` for a size the inputs leave out (missing, null or empty), and fewer than
`max_concurrent` pods of the shepherd's that have not ended.
The campaign's own inputs are scripts/campaign/manager.py check's. It registers a one-time runner labeled
shepherd-jit-<12 hex digits>, keeps its registration in a SaFE secret of that name in the pod's workspace,
starts the pod shepherd-<GITHUB_RUN_ID>-<GITHUB_RUN_ATTEMPT>, a PyTorchJob of one GPU, with the secret
mounted and only the path of its file, JIT_FILE, in the entry point, and writes runner_label, workload_id
and secret_id to GITHUB_OUTPUT. Once the pod is submitted, it dispatches shepherd-wake.yml on main with
GH_TOKEN and only the inputs run_id and run_attempt, both strings: the wake whose environment holds it 6
hours, the attempt's queue timeout. What a later step refuses undoes the steps before it. It prints one line of JSON of
what it started and exits 0, or says on stderr what it refused and exits 1.

cleanup removes the secret SECRET_ID, provision's output secret_id, which must be a runner's; one already
gone is no failure. It needs no GitHub token. It prints one line of JSON and exits 0, or says on stderr
what SaFE refused and exits 1.

cancel does every cancel_safe_workload call of the agent's output (the file GH_AW_AGENT_OUTPUT names, or
--agent-output), each naming workload_id, run_id and attempt, one by one: one refused stops no other.
More than 32 such calls, the job's max, are all refused before anything is read or done, staged or not.
Any such call needs ISSUE, the number of the issue the shepherd's run acts for, which its workflow sets and
its agent does not: without it nothing is read or done. An issue a call names is not read.
It acts only on the workload shepherd-<run_id>-<attempt> in an allowed workspace whose phase is Failed or
Evicted, or Pending, never started, for more than 6 hours; only when that attempt is the latest of this
repository's dispatched run of run-on-safe.yml on main whose title names ISSUE, read before anything is
written, and its job execute is one no runner has taken. It cancels the run unless it has ended,
then requires it ended cancelled at that same attempt with execute still not taken, reads the workload
again, still that pod in that workspace and still Failed, Evicted or stuck, and only then deletes it. A
run whose cancel GitHub has accepted but not yet done is refused, its workload kept: a later pass calls
again and deletes it. It prints one line of JSON, what it did and what it refused, and exits 1 when it
refused anything.

publish-track puts the run's and the pod's links, `[<run id>](<url>) · [pod](<url>)`, in the Track cell of
each target of CAMPAIGN_PAYLOAD (the run's input payload) in the shepherd's progress comment, and moves its
Status on to what the attempt's campaign is now. Its GH_TOKEN reads issues and actions and writes issues;
it has no SaFE key and calls SaFE for nothing: WORKLOAD_ID is the id the run's own provision job gave, of the
form SaFE gives an id. It reads the comment and, just before it writes, the run and the jobs of the attempt
PROVISION_ATTEMPT: the run must be this repository's dispatched run of run-on-safe.yml on main whose title
names ISSUE, and its one job execute must be of that attempt. Status is `queued` while execute waits for
its pod's runner, whatever steps GitHub lists `pending` or `queued`, and `running` once a runner took
it or a step runs or ran; it goes from `planned` to
`queued` or `running`, or from `queued` to `running`, never back, and no other Status changes. An attempt
that is no longer the run's latest, a run that has completed or an execute that has ended writes nothing:
it prints `"track": "skipped"` with the reason and exits 0, the completed run's wake being the one to
write. A run, job or step status GitHub does not list is never taken as running: like any other run than
this one, it edits nothing and exits 1. A target's row is the one row of a table with a Track column
whose first cell's first code span is the target's schema path, or a suffix of it after a `/`. When a path
begins more than one row, each must carry the code span `run:<payload slug>`, and only rows with this
payload's tag are its own; a payload's targets of one schema need as many rows. It writes over only a
Track that is empty, `—`, this run's, or that of a target still `planned` or `reworking`; it removes the
Track line that an earlier version appended after the table for this same attempt; every other row and
line stays as the comment has it. A target with no such row, rows that do not match its count or are
untagged, a row that names two targets, or a Track of another run edits nothing and exits 1.

Each exits 2 when its configuration or environment is wrong, having done nothing.
"""

import argparse
import base64
import datetime
import json
import math
import os
import re
import secrets
import ssl
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_on_safe  # noqa: E402
from run_on_safe import EXECUTE_JOB_NAME, WAITING_JOB_STATUSES, WORKFLOW  # noqa: E402

from safe import config as safe_config  # noqa: E402

JIT_RUNNER_LABEL_PREFIX = "shepherd-jit-"
WORKLOAD_NAME_PATTERN = re.compile(r"shepherd-[1-9][0-9]{0,19}-[1-9][0-9]{0,9}")
TERMINAL_WORKLOAD_PHASES = ("Succeeded", "Failed", "Stopped", "Evicted")
RUNNER_GROUP_ID = 1
WORKLOAD_PAGE_SIZE = 1000
WORKLOAD_KIND = "PyTorchJob"
RESOURCE_FIELDS = safe_config.RESOURCE_FIELDS
RESOURCE_CONFIG_KEYS = ("max_concurrent", "allowed_workspaces", "defaults", "limits")
BASE64_JIT_CONFIG_PATTERN = re.compile(r"[A-Za-z0-9+/=]+")
WORKLOAD_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
RUN_ID_PATTERN = re.compile(r"[1-9][0-9]{0,19}")
RUN_ATTEMPT_PATTERN = re.compile(r"[1-9][0-9]{0,9}")
ISSUE_PATTERN = re.compile(r"[1-9][0-9]{0,9}")
WAKE_WORKFLOW = "shepherd-wake.yml"
JIT_SECRET_ID_PATTERN = re.compile(r"shepherd-jit-[0-9a-f]{12}(?:-[a-z0-9]{1,16})?")
SECRET_MOUNT_DIR = "/etc/secrets"
MAX_CANCEL_CALLS = 32
PENDING_TIMEOUT = datetime.timedelta(hours=6)
SHEPHERD_WORKFLOW_ID = "shepherd"
REACTION_MARKER = "<!-- gh-aw-comment-type: reaction -->"
APP_SLUG_PATTERN = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")
COMMENT_PAGE_SIZE = 100
MAX_COMMENT_LENGTH = 65536
SCHEMA_PATH_PATTERN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._/-]*\.json")
CAMPAIGN_SLUG_PATTERN = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")
TABLE_CELL_SEPARATOR = re.compile(r"(?<!\\)\|")
TABLE_DELIMITER_CELL = re.compile(r"\s*:?-+:?\s*")
CODE_SPAN = re.compile(r"`([^`]+)`")
EMPTY_TRACKS = ("", "—", "-")
RELAUNCHED_STATUSES = ("planned", "reworking")
LIVE_STATUSES = ("planned", "queued", "running")
REPOSITORY_PATTERN = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
REDACTED_VALUES = set()


class SafeRequestError(Exception):
    """A call this script does not do, or a step of it that failed."""


class NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


OPENER = urllib.request.build_opener(NoRedirectHandler)


def trusting_opener(environ, ca_variable):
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


def hide(*values):
    """Keep these strings out of everything printed."""
    REDACTED_VALUES.update(value for value in values if isinstance(value, str) and value)


def redact(text):
    for value in sorted(REDACTED_VALUES, key=len, reverse=True):
        text = text.replace(value, "***")
    return text


def send(method, url, headers, body, opener=OPENER):
    """The one call to the network: the answer's status and body."""
    request = urllib.request.Request(url, data=body, method=method, headers=headers)
    try:
        with opener.open(request, timeout=60) as response:
            return response.status, response.read(16 << 20)
    except urllib.error.HTTPError as error:
        return error.code, error.read(16 << 20)


def call(method, url, token, body=None, accept="application/json", tolerated=(), quiet=False, opener=OPENER):
    """An API call whose answer is JSON or nothing; SafeRequestError for any status but 2xx and tolerated.
    A quiet call's refusal gives only the status: its answer may echo a credential."""
    where = f"{method} {urllib.parse.urlsplit(url).path}"
    headers = {"Authorization": f"Bearer {token}", "Accept": accept, "User-Agent": "aklr-shepherd"}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    try:
        status, text = send(method, url, headers, data, opener=opener)
    except OSError as error:
        raise SafeRequestError(redact(f"{where}: {error}")) from None
    if not 200 <= status < 300 and status not in tolerated:
        if quiet:
            raise SafeRequestError(f"{where}: {status}")
        error_preview = redact(text.decode(errors="replace"))[:300]
        raise SafeRequestError(redact(f"{where}: {status} {error_preview}"))
    if not text.strip():
        return status, None
    try:
        return status, json.loads(text)
    except ValueError:
        raise SafeRequestError(f"{where}: {status}, and the answer is not JSON") from None


class GitHubAndSafeClient:
    def __init__(self, config, environ, enable_github=True, enable_safe=True):
        require_env_vars(
            environ,
            *(("GITHUB_REPOSITORY", "GH_TOKEN") if enable_github else ()),
            *(("SAFE_API_KEY",) if enable_safe else ()),
        )
        self.safe_api_key, self.github_token = environ.get("SAFE_API_KEY"), None
        if enable_safe:
            self.safe_url = config["url"].rstrip("/") + "/api/v1"
            self.safe_opener = trusting_opener(environ, "SHEPHERD_SAFE_CA")
            hide(self.safe_api_key)
        if enable_github:
            if not REPOSITORY_PATTERN.fullmatch(environ["GITHUB_REPOSITORY"]):
                raise ValueError("GITHUB_REPOSITORY is not <owner>/<repo>")
            self.github_url = environ.get("GITHUB_API_URL", "https://api.github.com").rstrip("/")
            self.repository = environ["GITHUB_REPOSITORY"]
            self.github_token = environ["GH_TOKEN"]
            hide(self.github_token)

    def github(self, method, path, body=None, tolerated=(), quiet=False):
        url = f"{self.github_url}/repos/{self.repository}{path}"
        return call(method, url, self.github_token, body, "application/vnd.github+json", tolerated, quiet)

    def safe(self, method, path, body=None, tolerated=(), quiet=False):
        return call(
            method,
            self.safe_url + path,
            self.safe_api_key,
            body,
            tolerated=tolerated,
            quiet=quiet,
            opener=self.safe_opener,
        )


def is_int_excluding_bool(value):
    return isinstance(value, int) and not isinstance(value, bool)


def require_env_vars(environ, *names):
    missing = [name for name in names if not environ.get(name)]
    if missing:
        raise ValueError(f"needs {', '.join(missing)}")


def track_line(environ, safe_origin, run_id, workload_id):
    """The Track links of a run and its pod, as the request's comment writes them, and the two URLs."""
    server = environ.get("GITHUB_SERVER_URL", "https://github.com").rstrip("/")
    run_url = f"{server}/{environ['GITHUB_REPOSITORY']}/actions/runs/{run_id}"
    pod_url = f"{safe_origin}/training/detail?id={workload_id}"
    return f"Track: {track_links(run_id, run_url, pod_url)}", run_url, pod_url


def track_links(run_id, run_url, pod_url):
    return f"[{run_id}]({run_url}) · [pod]({pod_url})"


def parse_integral_value(value):
    """An int, or a float or a string that is one; None for anything else."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            value = float(value.strip())
        except ValueError:
            return None
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    return None


def read_config(path):
    """The page's resource configuration, whole: what a launch and a cancel are checked against."""
    resources = safe_config.read_resources(path)
    wrong = []
    extra = sorted(set(resources) - {*RESOURCE_CONFIG_KEYS, "url"})
    if extra:
        wrong.append(f"{safe_config.SECTION} has keys it should not: {', '.join(extra)}")
    max_concurrent = resources.get("max_concurrent")
    if not is_int_excluding_bool(max_concurrent) or max_concurrent < 1:
        wrong.append("max_concurrent is not a whole number of at least 1")
    workspaces = resources.get("allowed_workspaces")
    if not isinstance(workspaces, list) or not workspaces:
        wrong.append("allowed_workspaces is not a list of workspaces")
    elif not all(isinstance(name, str) and name for name in workspaces):
        wrong.append("allowed_workspaces is not a list of workspaces")
    defaults, limits = resources.get("defaults"), resources.get("limits")
    if not isinstance(defaults, dict) or not isinstance(limits, dict):
        wrong.append("defaults or limits is not an object")
        raise ValueError(f"{path}: {'; '.join(wrong)}")
    for name, given in (("defaults", defaults), ("limits", limits)):
        extra = sorted(set(given) - set(RESOURCE_FIELDS))
        if extra:
            wrong.append(f"{name} has keys it should not: {', '.join(extra)}")
    for name in RESOURCE_FIELDS:
        bounds = limits.get(name)
        low, high = (bounds.get("min"), bounds.get("max")) if isinstance(bounds, dict) else (None, None)
        if not (is_int_excluding_bool(low) and is_int_excluding_bool(high)) or low > high:
            wrong.append(f"limits.{name} is not {{min, max}} of whole numbers")
            continue
        value = defaults.get(name)
        if not is_int_excluding_bool(value) or not low <= value <= high:
            wrong.append(f"defaults.{name} is not a whole number within limits.{name}")
    if wrong:
        raise ValueError(f"{path}: {'; '.join(wrong)}")
    return resources


def read_image(path):
    image = json.loads(Path(path).read_text(encoding="utf-8")).get("aiter_image")
    if not isinstance(image, str) or "@sha256:" not in image:
        raise ValueError("stack.json's aiter_image is not an image pinned by digest")
    return image


def agent_calls(path, kind, environ):
    """The agent's calls of one safe output, in the order it made them."""
    path = path or environ.get("GH_AW_AGENT_OUTPUT")
    if not path:
        raise ValueError("no agent output: give --agent-output or GH_AW_AGENT_OUTPUT")
    items = json.loads(Path(path).read_text(encoding="utf-8")).get("items") or []
    return [
        item
        for item in items
        if isinstance(item, dict) and str(item.get("type", "")).replace("-", "_") == kind
    ]


def resolve_resource_sizes(given_inputs, config):
    sizes = {}
    for name in RESOURCE_FIELDS:
        given = given_inputs.get(name)
        given = config["defaults"][name] if given is None or given == "" else given
        value = parse_integral_value(given)
        if value is None:
            raise SafeRequestError(f"{name} {given!r} is not a whole number")
        low, high = config["limits"][name]["min"], config["limits"][name]["max"]
        if not low <= value <= high:
            raise SafeRequestError(f"{name} {value} is outside limits.{name}, {low} to {high}")
        sizes[name] = value
    return sizes


def build_provision_plan(given_inputs, config):
    workspace = given_inputs.get("workspace")
    if not isinstance(workspace, str) or workspace not in config["allowed_workspaces"]:
        raise SafeRequestError(f"workspace {workspace!r} is not one of allowed_workspaces")
    return {"workspace": workspace, "sizes": resolve_resource_sizes(given_inputs, config)}


def count_active_workloads(apis, config):
    """The shepherd's pods on SaFE that have not ended, in every allowed workspace, page by page."""
    count = 0
    for workspace in config["allowed_workspaces"]:
        offset, total = 0, None
        while total is None or offset < total:
            query = urllib.parse.urlencode(
                {"limit": WORKLOAD_PAGE_SIZE, "offset": offset, "workspaceId": workspace}
            )
            _, listed = apis.safe("GET", f"/workloads?{query}")
            listed = listed if isinstance(listed, dict) else {}
            total, items = listed.get("totalCount"), listed.get("items")
            items = [] if items is None and total == 0 else items
            whole_page = isinstance(items, list) and all(isinstance(item, dict) for item in items)
            if (
                not whole_page
                or not is_int_excluding_bool(total)
                or len(items) != min(WORKLOAD_PAGE_SIZE, max(total - offset, 0))
            ):
                raise SafeRequestError("GET /api/v1/workloads: not a whole list of workloads")
            for item in items:
                name, phase = item.get("displayName"), item.get("phase")
                if (
                    isinstance(name, str)
                    and WORKLOAD_NAME_PATTERN.fullmatch(name)
                    and phase not in TERMINAL_WORKLOAD_PHASES
                ):
                    count += 1
            offset += len(items)
    return count


def undo(what, step):
    """Undo one step; what it says of it, for the reason that is given."""
    try:
        step()
    except SafeRequestError as error:
        return f"; could not remove {what}: {error}"
    return f"; removed {what}"


def rollback_runner_registration(apis, runner_id):
    if not isinstance(runner_id, int) or isinstance(runner_id, bool):
        return "; GitHub named no runner to remove"
    return undo(f"runner {runner_id}", lambda: apis.github("DELETE", f"/actions/runners/{runner_id}"))


def rollback_workload_creation(apis, workload_id):
    path = f"/workloads/{urllib.parse.quote(workload_id, safe='')}"
    return undo(f"workload {workload_id}", lambda: apis.safe("DELETE", path))


def delete_secret_if_present(apis, secret_id):
    """Delete a runner's secret; whether it was there."""
    status, _ = apis.safe("DELETE", f"/secrets/{secret_id}", tolerated=(404,), quiet=True)
    return status != 404


def rollback_secret_creation(apis, secret_id):
    return undo(f"secret {secret_id}", lambda: delete_secret_if_present(apis, secret_id))


def provision_jit_runner_and_workload(apis, image, script, plan, run, output):
    """Register the runner, start its pod and give the run both; undo what was done when a step fails."""
    label, name = JIT_RUNNER_LABEL_PREFIX + secrets.token_hex(6), f"shepherd-{run[0]}-{run[1]}"
    _, jit_response = apis.github(
        "POST",
        "/actions/runners/generate-jitconfig",
        {"name": label, "runner_group_id": RUNNER_GROUP_ID, "labels": [label]},
        quiet=True,
    )
    jit_response = jit_response if isinstance(jit_response, dict) else {}
    runner = jit_response.get("runner")
    runner_id = runner.get("id") if isinstance(runner, dict) else None
    registration = jit_response.get("encoded_jit_config")
    if not isinstance(registration, str) or not BASE64_JIT_CONFIG_PATTERN.fullmatch(registration):
        raise SafeRequestError(
            f"GitHub's registration of {label} is not base64{rollback_runner_registration(apis, runner_id)}"
        )
    stored = base64.b64encode(registration.encode()).decode("ascii")
    hide(registration, stored)
    secret = {"name": label, "type": "general", "workspaceIds": [plan["workspace"]]}
    try:
        _, secret_response = apis.safe(
            "POST", "/secrets", {**secret, "params": [{"jitconfig": stored}]}, quiet=True
        )
        secret_id = secret_response.get("secretId") if isinstance(secret_response, dict) else None
        if (
            not isinstance(secret_id, str)
            or not JIT_SECRET_ID_PATTERN.fullmatch(secret_id)
            or not secret_id.startswith(label)
        ):
            raise SafeRequestError(f"SaFE named no secret id for {label}")
    except SafeRequestError as error:
        raise SafeRequestError(f"{error}{rollback_runner_registration(apis, runner_id)}") from None
    jit_file = f"{SECRET_MOUNT_DIR}/{secret_id}/jitconfig"
    entry = base64.b64encode(f"JIT_FILE='{jit_file}'\n{script}".encode()).decode("ascii")
    sizes = plan["sizes"]
    body = {
        "displayName": name,
        "description": f"run {run[0]} attempt {run[1]} of {WORKFLOW}, on runner {label}",
        "workspaceId": plan["workspace"],
        "groupVersionKind": {"kind": WORKLOAD_KIND, "version": "v1"},
        "images": [image],
        "secrets": [{"id": secret_id, "type": "general"}],
        "entryPoints": [entry],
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
    try:
        _, workload = apis.safe("POST", "/workloads", body)
        workload_id = workload.get("workloadId") if isinstance(workload, dict) else None
        if not isinstance(workload_id, str) or not WORKLOAD_ID_PATTERN.fullmatch(workload_id):
            raise SafeRequestError(f"SaFE named no workload id for {name}")
    except SafeRequestError as error:
        undone = rollback_secret_creation(apis, secret_id) + rollback_runner_registration(apis, runner_id)
        raise SafeRequestError(f"{error}{undone}") from None
    try:
        apis.github(
            "POST",
            f"/actions/workflows/{WAKE_WORKFLOW}/dispatches",
            {"ref": "main", "inputs": {"run_id": run[0], "run_attempt": run[1]}},
        )
    except SafeRequestError as error:
        undone = rollback_workload_creation(apis, workload_id) + rollback_secret_creation(apis, secret_id)
        undone += rollback_runner_registration(apis, runner_id)
        raise SafeRequestError(f"{error}{undone}") from None
    try:
        with open(output, "a", encoding="utf-8") as outputs:
            outputs.write(f"runner_label={label}\nworkload_id={workload_id}\nsecret_id={secret_id}\n")
    except OSError as error:
        undone = rollback_workload_creation(apis, workload_id) + rollback_secret_creation(apis, secret_id)
        undone += rollback_runner_registration(apis, runner_id)
        raise SafeRequestError(f"could not write the outputs: {error.strerror}{undone}") from None
    return {
        "runner_label": label,
        "workload_id": workload_id,
        "secret_id": secret_id,
        "workload_name": name,
        "workspace": plan["workspace"],
        **sizes,
    }


def provision(args, environ):
    config, image = read_config(args.config), read_image(args.stack)
    script = Path(args.runner_script).read_text(encoding="utf-8")
    legacy = environ.get("SHEPHERD_INPUTS") and not environ.get("SHEPHERD_INPUTS_JSON")
    inputs_var = "SHEPHERD_INPUTS" if legacy else "SHEPHERD_INPUTS_JSON"
    require_env_vars(environ, inputs_var, "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "GITHUB_OUTPUT")
    run = (environ["GITHUB_RUN_ID"], environ["GITHUB_RUN_ATTEMPT"])
    if not RUN_ID_PATTERN.fullmatch(run[0]) or not RUN_ATTEMPT_PATTERN.fullmatch(run[1]):
        raise ValueError("GITHUB_RUN_ID or GITHUB_RUN_ATTEMPT is not a whole number of at least 1")
    given_inputs = json.loads(environ[inputs_var])
    if not isinstance(given_inputs, dict):
        raise ValueError(f"{inputs_var} is not a JSON object")
    apis = GitHubAndSafeClient(config, environ)
    try:
        plan = build_provision_plan(given_inputs, config)
        try:
            running = count_active_workloads(apis, config)
        except SafeRequestError as error:
            raise SafeRequestError(f"could not count the running pods: {error}") from None
        if running >= config["max_concurrent"]:
            raise SafeRequestError(f"{running} pods run, and max_concurrent is {config['max_concurrent']}")
        provision_result = provision_jit_runner_and_workload(
            apis, image, script, plan, run, environ["GITHUB_OUTPUT"]
        )
    except SafeRequestError as error:
        print(redact(f"launcher.py: refused: {error}"), file=sys.stderr)
        return 1
    if environ.get("GITHUB_STEP_SUMMARY"):
        line, _, _ = track_line(environ, config["url"], run[0], provision_result["workload_id"])
        try:
            with open(environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
                summary.write(f"{line}\n")
        except OSError as error:
            print(
                f"launcher.py: warning: could not write the step summary: {error.strerror}",
                file=sys.stderr,
            )
    print(json.dumps(provision_result))
    return 0


def parse_creation_time(text):
    """A SaFE time, RFC 3339 with or without its zone; one without is UTC. None if it is not one."""
    if not isinstance(text, str) or not text:
        return None
    try:
        when = datetime.datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return when if when.tzinfo else when.replace(tzinfo=datetime.timezone.utc)


def fetch_verified_workload(apis, config, workload_id, expected):
    """The workload, when it is still the pod named expected in an allowed workspace."""
    _, workload = apis.safe("GET", f"/workloads/{workload_id}")
    workload = workload if isinstance(workload, dict) else {}
    name, workspace = workload.get("displayName"), workload.get("workspaceId")
    if name != expected:
        raise SafeRequestError(f"workload {workload_id} is {name!r}, not {expected}")
    if workspace not in config["allowed_workspaces"]:
        raise SafeRequestError(f"workload {workload_id} is in {workspace!r}, not one of allowed_workspaces")
    return workload


def require_cancellable_phase(workload_id, workload):
    """Raise SafeRequestError unless the pod is Failed or Evicted, or never started and is Pending for
    more than 6 hours.
    The workload's own phase decides: a Running workload's pods may include one evicted long ago."""
    phase = workload.get("phase")
    if phase in ("Failed", "Evicted"):
        return
    if phase != "Pending":
        raise SafeRequestError(f"workload {workload_id} is {phase}, not Pending, Failed or Evicted")
    if workload.get("startTime"):
        raise SafeRequestError(f"workload {workload_id} is Pending but has started")
    created = parse_creation_time(workload.get("creationTime"))
    if created is None:
        raise SafeRequestError(f"workload {workload_id} has no creationTime")
    if datetime.datetime.now(datetime.timezone.utc) - created <= PENDING_TIMEOUT:
        raise SafeRequestError(f"workload {workload_id} is Pending for less than 6 hours")


def fetch_request_run(apis, run_id, issue):
    """The run, when it is this repository's dispatched run of run-on-safe.yml on main for the issue."""
    _, run = apis.github("GET", f"/actions/runs/{run_id}")
    run = run if isinstance(run, dict) else {}
    path = run.get("path")
    if (
        run.get("id") != int(run_id)
        or not isinstance(path, str)
        or path.split("@", 1)[0] != run_on_safe.WORKFLOW_PATH
    ):
        raise SafeRequestError(f"run {run_id} is not a run of {WORKFLOW}")
    head = run.get("head_repository")
    if (
        run.get("event") != "workflow_dispatch"
        or run.get("head_branch") != "main"
        or not isinstance(head, dict)
        or head.get("full_name") != apis.repository
    ):
        raise SafeRequestError(f"run {run_id} is not a dispatched run of main in {apis.repository}")
    if run_on_safe.issue_number_from_title(run) != issue:
        raise SafeRequestError(
            f"run {run_id} is not a campaign of issue {issue}: {run.get('display_title')!r}"
        )
    return run


def fetch_verified_run(apis, run_id, attempt, issue):
    """The run, when it is the issue's campaign run whose latest attempt is this one."""
    run = fetch_request_run(apis, run_id, issue)
    latest = run.get("run_attempt")
    if latest != int(attempt) or not is_int_excluding_bool(latest):
        raise SafeRequestError(f"run {run_id} has attempt {latest!r} as its latest, not {attempt}")
    return run


def fetch_execute_job(apis, run_id, attempt):
    """The attempt's one job execute, from a whole list of the attempt's jobs."""
    _, listed = apis.github("GET", f"/actions/runs/{run_id}/attempts/{attempt}/jobs?per_page=100")
    listed = listed if isinstance(listed, dict) else {}
    jobs, total = listed.get("jobs"), listed.get("total_count")
    if not isinstance(jobs, list) or not is_int_excluding_bool(total) or len(jobs) != total:
        raise SafeRequestError(f"run {run_id} attempt {attempt}: not a whole list of jobs")
    found = run_on_safe.execute_jobs(jobs)
    if len(found) != 1:
        raise SafeRequestError(
            f"run {run_id} attempt {attempt} has {len(found)} jobs {EXECUTE_JOB_NAME}, not one"
        )
    return found[0]


def require_execute_job_unstarted(apis, run_id, attempt):
    """Raise SafeRequestError unless the attempt's one job execute is one no runner has taken."""
    job = fetch_execute_job(apis, run_id, attempt)
    status, conclusion = job.get("status"), job.get("conclusion")
    unstarted = status in WAITING_JOB_STATUSES or (
        status == "completed" and conclusion in ("cancelled", "skipped")
    )
    if (
        job.get("runner_name")
        or job.get("runner_id")
        or run_on_safe.started_steps(job) != []
        or not unstarted
    ):
        raise SafeRequestError(f"run {run_id} attempt {attempt}: its job {EXECUTE_JOB_NAME} has started")


def live_campaign_state(apis, run_id, attempt, issue):
    """What the attempt's campaign is now, as GitHub has it: `queued` while its job execute waits for its
    pod's runner, `running` once a runner took it or it started a step; or None and why, for an attempt
    that is no longer the run's latest, or a run or job that has ended, whose rows are the completed run's
    wake's to write. The run must be this repository's dispatched run-on-safe on main for the issue; a
    state GitHub does not list is refused, never taken as running."""
    run = fetch_request_run(apis, run_id, issue)
    latest = run.get("run_attempt")
    if latest != int(attempt) or not is_int_excluding_bool(latest):
        return None, f"run {run_id} is at attempt {latest}, not {attempt}"
    status = run.get("status")
    if status == "completed":
        return None, f"run {run_id} has completed"
    if status not in (*WAITING_JOB_STATUSES, "in_progress"):
        raise SafeRequestError(f"run {run_id} is {status!r}, a status GitHub does not list")
    job = fetch_execute_job(apis, run_id, attempt)
    job_attempt = job.get("run_attempt")
    if job_attempt != int(attempt) or not is_int_excluding_bool(job_attempt):
        raise SafeRequestError(
            f"run {run_id} listed its job {EXECUTE_JOB_NAME} of attempt {job_attempt}, not {attempt}"
        )
    state = run_on_safe.execute_state(job)
    if state is None:
        raise SafeRequestError(
            f"run {run_id} attempt {attempt}: its job {EXECUTE_JOB_NAME} is {job.get('status')!r}"
            " with steps, a state GitHub does not list"
        )
    if state == "ended":
        return None, f"{EXECUTE_JOB_NAME} has ended"
    return ("queued" if state == "waiting" else "running"), None


def cancel_one(apis, config, item, issue):
    workload_id, run_id, attempt = item.get("workload_id"), item.get("run_id"), item.get("attempt")
    if not isinstance(workload_id, str) or not WORKLOAD_ID_PATTERN.fullmatch(workload_id):
        raise SafeRequestError(f"workload_id {workload_id!r} is not a workload's id")
    if not isinstance(run_id, str) or not RUN_ID_PATTERN.fullmatch(run_id):
        raise SafeRequestError(f"run_id {run_id!r} is not a run's id")
    if not isinstance(attempt, str) or not RUN_ATTEMPT_PATTERN.fullmatch(attempt):
        raise SafeRequestError(f"attempt {attempt!r} is not a run's attempt")
    expected = f"shepherd-{run_id}-{attempt}"
    workload = fetch_verified_workload(apis, config, workload_id, expected)
    require_cancellable_phase(workload_id, workload)
    run = fetch_verified_run(apis, run_id, attempt, issue)
    require_execute_job_unstarted(apis, run_id, attempt)
    run_cancel_outcome = "had ended"
    if run.get("status") != "completed":
        apis.github("POST", f"/actions/runs/{run_id}/cancel", tolerated=(409,))
        run = fetch_verified_run(apis, run_id, attempt, issue)
        if run.get("status") != "completed":
            raise SafeRequestError(
                f"run {run_id} was asked to cancel and has not ended yet: call again later"
            )
        require_execute_job_unstarted(apis, run_id, attempt)
        run_cancel_outcome = "cancelled"
    if run.get("conclusion") != "cancelled":
        raise SafeRequestError(f"run {run_id} ended {run.get('conclusion')!r}, not cancelled")
    fresh = fetch_verified_workload(apis, config, workload_id, expected)
    if fresh.get("workspaceId") != workload.get("workspaceId"):
        raise SafeRequestError(f"workload {workload_id} moved to {fresh.get('workspaceId')!r}")
    require_cancellable_phase(workload_id, fresh)
    apis.safe("DELETE", f"/workloads/{workload_id}")
    return {
        "workload_id": workload_id,
        "name": expected,
        "workspace": workload["workspaceId"],
        "run_id": run_id,
        "attempt": int(attempt),
        "run": run_cancel_outcome,
    }


def cleanup(args, environ):
    config = read_config(args.config)
    secret_id = environ.get("SECRET_ID", "")
    if not JIT_SECRET_ID_PATTERN.fullmatch(secret_id):
        raise ValueError("SECRET_ID is not a runner's secret, shepherd-jit-<12 hex digits>")
    apis = GitHubAndSafeClient(config, environ, enable_github=False)
    try:
        secret_deleted = delete_secret_if_present(apis, secret_id)
    except SafeRequestError as error:
        print(redact(f"launcher.py: refused: {error}"), file=sys.stderr)
        return 1
    print(json.dumps({"secret_id": secret_id, "secret": "removed" if secret_deleted else "absent"}))
    return 0


def find_progress_comment(apis, issue, bot_login):
    """The comment gh-aw's add-comment of the shepherd rewrites: the latest of its App's comments on the issue
    that carry the shepherd's caller marker and are no reaction."""
    marker = f"<!-- gh-aw-workflow-call-id: {apis.repository}/{SHEPHERD_WORKFLOW_ID} -->"
    found, page = None, 1
    while True:
        _, comments = apis.github("GET", f"/issues/{issue}/comments?per_page={COMMENT_PAGE_SIZE}&page={page}")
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
                and is_int_excluding_bool(comment.get("id"))
            ):
                found = comment
        if len(comments) < COMMENT_PAGE_SIZE:
            return found
        page += 1


def campaign_schemas(environ):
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


def table_cells(line):
    """The cells of a Markdown table row between its outer pipes, or None for a line that is no row."""
    stripped = line.strip()
    if len(stripped) < 2 or not stripped.startswith("|") or not stripped.endswith("|"):
        return None
    return TABLE_CELL_SEPARATOR.split(line[line.index("|") + 1 : line.rindex("|")])


def track_rows(lines):
    """(line index, cells, Track column, Status column or None) of each body row of a table with a Track
    column."""
    rows, header, columns = [], None, None
    for index, line in enumerate(lines):
        cells = table_cells(line)
        if cells is None:
            header = columns = None
        elif columns is not None:
            if columns and len(cells) == len(header):
                rows.append((index, cells, *columns))
        elif (
            header is not None
            and len(cells) == len(header)
            and all(TABLE_DELIMITER_CELL.fullmatch(cell) for cell in cells)
        ):
            names = [cell.strip() for cell in header]
            status = names.index("Status") if "Status" in names else None
            columns = (names.index("Track"), status) if "Track" in names else ()
        else:
            header = cells
    return rows


def place_track_links(body, slug, schemas, links, run_url, legacy_block, live):
    """The comment's body with the links in the Track cell of each target's row, and its Status moved on to
    the live state, never back."""
    lines = body.split("\n")
    rows_by_schema = {schema: [] for schema in schemas}
    unique_schemas = list(rows_by_schema)
    for row in track_rows(lines):
        codes = CODE_SPAN.findall(row[1][0])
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
    safe_origin = safe_config.safe_origin(args.config)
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
    campaign_slug, schemas = campaign_schemas(environ)
    apis = GitHubAndSafeClient({}, environ, enable_safe=False)
    line, run_url, pod_url = track_line(environ, safe_origin, run_id, workload_id)
    legacy_block = f"<!-- aklr-shepherd-track: {run_id}-{attempt} -->\n{line}"
    try:
        comment = find_progress_comment(apis, issue, f"{slug}[bot]")
        if comment is None:
            raise SafeRequestError(f"issue {issue} has no progress comment of {slug}[bot]")
        body = comment["body"]
        live, stale = live_campaign_state(apis, run_id, attempt, issue)
        if live is None:
            skipped = {"issue": int(issue), "comment_id": comment["id"], "track": "skipped", "reason": stale}
            print(json.dumps(skipped))
            return 0
        links = track_links(run_id, run_url, pod_url)
        edited = place_track_links(body, campaign_slug, schemas, links, run_url, legacy_block, live)
        result = {"issue": int(issue), "comment_id": comment["id"], "track": "present", "execute": live}
        if edited != body:
            if len(edited) > MAX_COMMENT_LENGTH:
                raise SafeRequestError(f"comment {comment['id']} would be longer than {MAX_COMMENT_LENGTH}")
            apis.github("PATCH", f"/issues/comments/{comment['id']}", {"body": edited})
            result["track"] = "added"
    except SafeRequestError as error:
        print(redact(f"launcher.py: refused: {error}"), file=sys.stderr)
        return 1
    print(json.dumps(result))
    return 0


def cancel(args, environ):
    config = read_config(args.config)
    calls = agent_calls(args.agent_output, "cancel_safe_workload", environ)
    issue = None
    if calls:
        require_env_vars(environ, "ISSUE")
        issue = environ["ISSUE"]
        if not ISSUE_PATTERN.fullmatch(issue):
            raise ValueError("ISSUE is not an issue's number")
    if len(calls) > MAX_CANCEL_CALLS:
        reason = f"{len(calls)} cancel_safe_workload calls, more than {MAX_CANCEL_CALLS}: none is done"
        refused = [{"call": call_index, "reason": reason} for call_index in range(len(calls))]
        print(json.dumps({"cancelled": [], "refused": refused}))
        return 1
    staged = environ.get("GH_AW_SAFE_OUTPUTS_STAGED") == "true"
    apis = None if staged or not calls else GitHubAndSafeClient(config, environ)
    cancelled, refused = [], []
    for call_index, item in enumerate(calls):
        try:
            if staged:
                cancelled.append({"staged": True, "workload_id": item.get("workload_id")})
                continue
            cancelled.append(cancel_one(apis, config, item, issue))
        except SafeRequestError as error:
            refused.append({"call": call_index, "reason": redact(str(error))})
    print(json.dumps({"cancelled": cancelled, "refused": refused}))
    return 1 if refused else 0


def main(argv, environ=None):
    environ = os.environ if environ is None else environ
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("provision", "cleanup", "cancel", "publish-track"):
        command = commands.add_parser(name)
        command.add_argument("--config", required=True)
        if name == "cancel":
            command.add_argument("--agent-output")
        elif name == "provision":
            command.add_argument("--stack", required=True)
            command.add_argument("--runner-script", required=True)
    args = parser.parse_args(argv)
    try:
        commands_by_name = {
            "provision": provision,
            "cleanup": cleanup,
            "cancel": cancel,
            "publish-track": publish_track,
        }
        return commands_by_name[args.command](args, environ)
    except (OSError, ValueError, KeyError, AttributeError) as error:
        print(redact(f"launcher.py: {type(error).__name__}: {error}"), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
