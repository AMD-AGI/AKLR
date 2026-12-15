"""A request's campaigns, each run of the workflow run-on-safe one of them or the few that share its
GPU: check the campaigns a run was dispatched with, or fetch what the runs returned.

    manager.py check           --playbook PLAYBOOK.md --out DIR
    manager.py collect-results --playbook PLAYBOOK.md --out DIR
    manager.py collect-outputs --uid UID --from DIR --to DIR

The playbook's page has its limits and what a campaign runs with, as the json block of its section
"Task configuration". The pod a run's campaigns share is the launcher's, not this script's; a pod's
timeout_minutes given in the inputs must still cover the longest campaign's loop_hours and 90 minutes.
check runs on a CPU runner, not in the pod: several campaigns split the pod's CPUs, the input cpu or the
default of the Resource configuration in workflows/shared/safe-mcp.md, as MAX_JOBS in container.env.

check reads the run's inputs from SHEPHERD_INPUTS_JSON, or the legacy SHEPHERD_INPUTS (JSON: task, issue,
workspace, the pod's resource fields, which are the launcher's and not a campaign's, and payload, a JSON
object of the request's slug, the agents' model and targets, the 1 to 4 campaigns that share the pod), the
issue and the branch a campaign starts from on
GitHub (GITHUB_API_URL, GITHUB_REPOSITORY, GITHUB_RUN_ID, GH_TOKEN), and the target schema from the checkout
of main that holds --playbook, or from GitHub at the tip of the branch the campaign starts from. It writes
DIR/container.env and, for one target, its campaign's DIR/spec.json, or, for several, DIR/<n>/spec.json each;
or it prints {"refused": [reasons]} and exits 1. collect-results (alias: results) writes the artifact
`campaign-<attempt>` of each run's latest attempt, never an earlier attempt's, into DIR/<run id>/ and
DIR/index.json, whose `complete` is false, with the reason in `incomplete`, when GitHub listed fewer runs
than it counts. A run's line has the workload_id and workspace of its attempt's pod when that attempt's
artifact `safe-workload-<attempt>`, which its provision job uploads whatever the run's status, holds only a
workload.json of this run, attempt and pod in an allowed workspace; a run without one, or with any other,
has neither, and nothing is said of it.
max_campaigns_per_gpu() is the most campaigns one pod runs, from the playbook beside this script.

collect-outputs, run by root in a campaign's pod once the campaign has ended (scripts/campaign/run_in_pod.sh runs
it from the scripts copied there), copies the files the campaign
returns from --from, which its user UID owns, into --to, root's. Root opens nothing under --from:
read_output.py reads each file as UID, through setpriv, and returns it only when it is regular, no larger
than OUTPUT_MAX_BYTES and reached through no symbolic link.
"""

import argparse
import io
import json
import os
import re
import subprocess
import sys
import urllib.parse
import zipfile
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_on_safe_status  # noqa: E402
from github_api import FILTERED_PAGES, GitHubApiError, fetch_paginated_items, get_github_json  # noqa: E402
from run_on_safe_status import (  # noqa: E402
    WORKFLOW,
    campaign_count_from_title,
    issue_number_from_title,
)
from safe.config import (  # noqa: E402
    RESOURCE_FIELDS,
    WORKLOAD_ID_PATTERN,
    parse_integer,
    read_json_block,
    workload_name,
)
from safe.config import SECTION as RESOURCE_SECTION  # noqa: E402

TASK_ID = "optimize-and-deliver-kernels"
CAMPAIGN_ARTIFACT_FILES = ("result.json", "changes.patch", "log_tail.txt")
OUTPUT_MAX_BYTES = 16 << 20
WORKLOAD_RECORD_FILENAME = "workload.json"
WORKLOAD_RECORD_FIELDS = {"workload_id", "workspace", "run_id", "workload_name", "attempt"}
WORKLOAD_RECORD_MAX_BYTES = 4 << 10
WORKLOAD_ARTIFACT_MAX_BYTES = 64 << 10
WORKLOAD_RECORD_ERRORS = (RuntimeError, OSError, ValueError, KeyError, TypeError, AttributeError, EOFError,
                     NotImplementedError, zipfile.BadZipFile, zlib.error)  # fmt: skip
READ_OUTPUT_SCRIPT = Path(__file__).resolve().with_name("read_output.py")
SAFE_CONFIG_PATH = Path(__file__).resolve().parents[2] / "workflows/shared/safe-mcp.md"
PLAYBOOK_PATH = Path(__file__).resolve().parents[2] / "playbooks/optimize-and-deliver-kernels.md"
RUNNING_LABEL = "shepherd:running"
TARGET_FIELDS = ("schema", "points", "mode", "backend", "loop_hours", "start_from")
WORKFLOW_INPUT_FIELDS = ("task", "issue", "workspace", *RESOURCE_FIELDS, "payload")
PAYLOAD_FIELDS = ("model", "slug", "targets")
SLUG_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
ALLOWED_MODES = {"new", "reoptimize"}
MODEL_OR_BACKEND_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
CAMPAIGN_MARGIN_MINUTES = 90
TASK_CONFIG_SECTION = "Task configuration"


class CampaignValidationError(Exception):
    pass


def max_campaigns_per_gpu():
    """The most campaigns one pod runs: limits.campaigns_per_gpu.max of the playbook's "Task configuration",
    from the checkout this script is in."""
    max_campaigns = read_json_block(PLAYBOOK_PATH, TASK_CONFIG_SECTION)["limits"]["campaigns_per_gpu"]["max"]
    if not isinstance(max_campaigns, int) or isinstance(max_campaigns, bool) or max_campaigns < 1:
        raise ValueError(f"{PLAYBOOK_PATH}: limits.campaigns_per_gpu.max is not a whole number of at least 1")
    return max_campaigns


def list_campaign_runs(query):
    """The runs of the campaign workflow that match the query, newest first, and None when they are all
    of them, else why not. GitHub pages a filtered listing through its first 1000 only, and responds 422
    past them."""
    pages = FILTERED_PAGES if query else None
    workflow_runs, total, ended = fetch_paginated_items(
        f"/actions/workflows/{WORKFLOW}/runs", "workflow_runs", query, pages
    )
    if isinstance(total, int):
        listed_count = len(workflow_runs)
        return workflow_runs, f"GitHub listed {listed_count} of the {total}" if listed_count < total else None
    return workflow_runs, None if ended else f"GitHub listed {len(workflow_runs)} of an unknown number of"


def parse_campaign_target(item, model):
    """One campaign of the payload's `targets`: an object with a campaign's inputs as JSON has them."""
    if not isinstance(item, dict):
        return None, ["is not an object"]
    reasons = [f"has {name!r}, which is not a campaign's" for name in sorted(set(item) - set(TARGET_FIELDS))]
    text = {}
    for name in ("schema", "mode", "backend"):
        text[name] = item.get(name) if isinstance(item.get(name), str) else ""
        if not isinstance(item.get(name), str):
            reasons.append(f"{name} is not a string")
    hours, branch = item.get("loop_hours"), item.get("start_from")
    if hours is not None and (isinstance(hours, bool) or not isinstance(hours, (int, float))):
        reasons.append(f"loop_hours {hours!r} is not a number")
        hours = None
    if branch is not None and not isinstance(branch, str):
        reasons.append("start_from is not a string")
        branch = None
    campaign = {
        "target": {"schema": text["schema"], "points": item.get("points")},
        "mode": text["mode"],
        "backend": text["backend"],
        "loop_hours": hours,
        "model": model,
        "start_from": branch or None,
    }
    return campaign, reasons


def parse_campaign_inputs(inputs, campaigns_per_gpu_limits):
    """The campaigns the run's payload names, the ones of its `targets` that share the run's pod."""
    reasons = [
        f"has the input {name!r}, which is not a run's"
        for name in sorted(set(inputs) - set(WORKFLOW_INPUT_FIELDS))
    ]
    for name in WORKFLOW_INPUT_FIELDS:
        value = inputs.get(name)
        if name in RESOURCE_FIELDS:
            if value is not None and (isinstance(value, bool) or not isinstance(value, (str, int, float))):
                reasons.append(f"input {name!r} is neither a number nor a string")
            elif name == "timeout_minutes" and value not in (None, "") and parse_integer(value) is None:
                reasons.append(f"input {name!r} {value!r} is not a whole number")
            elif name == "cpu" and value not in (None, "") and parse_cpu_count(value) is None:
                reasons.append(f"input {name!r} {value!r} is not a positive whole number")
        elif not isinstance(value, str):
            reasons.append(f"input {name!r} is not a string")
    if inputs.get("task") != TASK_ID and isinstance(inputs.get("task"), str):
        reasons.append(f"task {inputs['task']!r} is not {TASK_ID}")
    try:
        payload = json.loads(inputs["payload"]) if isinstance(inputs.get("payload"), str) else None
    except ValueError:
        payload = None
    if not isinstance(payload, dict):
        return [], reasons + ["payload is not a JSON object"]
    reasons += [
        f"payload has {name!r}, which is not one of {', '.join(PAYLOAD_FIELDS)}"
        for name in sorted(set(payload) - set(PAYLOAD_FIELDS))
    ]
    slug, model = payload.get("slug"), payload.get("model")
    if not isinstance(slug, str) or not SLUG_PATTERN.fullmatch(slug):
        reasons.append(f"slug {slug!r} is not lowercase words joined by hyphens")
    if not isinstance(model, str) or not MODEL_OR_BACKEND_PATTERN.fullmatch(model):
        reasons.append(f"model {model!r} is not a name")
        model = ""
    items = payload.get("targets")
    max_campaigns = campaigns_per_gpu_limits["max"]
    if not isinstance(items, list) or not 1 <= len(items) <= max_campaigns:
        return [], reasons + [f"targets is not a JSON list of 1 to {max_campaigns} campaigns"]
    campaigns = []
    for campaign_index, item in enumerate(items):
        campaign, target_reasons = parse_campaign_target(item, model)
        reasons += [f"targets[{campaign_index}] {reason}" for reason in target_reasons]
        if campaign:
            campaigns.append(campaign)
    targets = [json.dumps(campaign["target"], sort_keys=True) for campaign in campaigns]
    if len(set(targets)) != len(targets):
        reasons.append("targets names a target twice")
    return campaigns, reasons


def parse_cpu_count(value):
    """A pod's CPUs given as a positive whole number or as its text; None for anything else."""
    number = parse_integer(value)
    return number if number is not None and number >= 1 else None


def resolve_cpu_count(inputs):
    """The CPUs the run's pod has: the input cpu, or the default of the shepherd's resource configuration."""
    requested_cpu = inputs.get("cpu")
    if requested_cpu in (None, ""):
        return read_json_block(SAFE_CONFIG_PATH, RESOURCE_SECTION)["defaults"]["cpu"]
    return parse_cpu_count(requested_cpu)


def target_branch_pattern(issue):
    return re.compile(rf"shepherd/{issue}-[a-z0-9]+(?:-[a-z0-9]+)*")


def fetch_branch_tip_sha(issue, branch):
    """The tip of a well-formed start_from branch; None for one the repository lacks."""
    if not isinstance(branch, str) or not target_branch_pattern(issue).fullmatch(branch):
        return None
    try:
        return get_github_json(f"/git/ref/heads/{urllib.parse.quote(branch, safe='/')}")["object"]["sha"]
    except GitHubApiError as error:
        if error.code != 404:
            raise
        return None


def campaign_validation_errors(item, limits, root, issue, branch_tip_sha):
    reasons = []
    target = item["target"]
    # A campaign that starts from its target's branch reads the schema there: an earlier round may have
    # replaced the one main has.
    schema = read_schema_at_revision(root, target["schema"], branch_tip_sha)
    if schema is None:
        where = "main" if branch_tip_sha is None else f"{item['start_from']} at {branch_tip_sha[:9]}"
        reasons.append(f"schema {target['schema']!r} is not a schema file on {where}")
    else:
        reasons += point_validation_errors(target["points"], schema)
    if item["mode"] not in ALLOWED_MODES:
        reasons.append(f"mode {item['mode']!r} is not one of {sorted(ALLOWED_MODES)}")
    if not MODEL_OR_BACKEND_PATTERN.fullmatch(item["backend"]):
        reasons.append(f"backend {item['backend']!r} is not a name")
    hours, allowed = item["loop_hours"], limits["loop_hours"]
    if hours is not None and not allowed["min"] <= hours <= allowed["max"]:  # NaN is outside too
        reasons.append(
            f"loop_hours {hours!r} is outside limits.loop_hours, {allowed['min']} to {allowed['max']}"
        )
    branch = item["start_from"]
    if branch is not None:
        if not target_branch_pattern(issue).fullmatch(branch):
            reasons.append(f"start_from {branch!r} is not a branch shepherd/{issue}-<slug>")
        elif branch_tip_sha is None:
            reasons.append(f"start_from {branch!r} does not exist in the repository")
    return reasons


def point_validation_errors(points, schema):
    if points is None:
        return []
    if not isinstance(points, list) or not points or not all(isinstance(point, dict) for point in points):
        return ["points is neither empty nor a JSON list of Points' axes"]
    axes = [workload.get("axes") for workload in schema.get("workloads", []) if isinstance(workload, dict)]
    reasons = [
        f"points names {point}, which is no Point of the schema" for point in points if point not in axes
    ]
    if len({json.dumps(point, sort_keys=True) for point in points}) != len(points):
        reasons.append("points names a Point twice")
    return reasons


def read_schema_at_revision(root, schema, branch_tip_sha):
    """The schema file at main's HEAD, or at the tip of the branch a campaign starts from; None when the
    path is not one there."""
    path = PurePosixPath(schema)
    if path.is_absolute() or ".." in path.parts or path.parts[:1] != ("aklr",) or "impls" not in path.parts:
        return None
    if path.suffix != ".json":
        return None
    try:
        if branch_tip_sha is None:
            process_result = subprocess.run(
                ["git", "-C", str(root), "show", f"HEAD:{path}"], capture_output=True, text=True
            )
            schema_data = json.loads(process_result.stdout) if process_result.returncode == 0 else None
        else:
            contents_path = f"/contents/{urllib.parse.quote(str(path))}?ref={branch_tip_sha}"
            schema_data = get_github_json(contents_path, accept="application/vnd.github.raw+json")
    except GitHubApiError as error:
        if error.code != 404:
            raise
        return None
    except ValueError:
        return None
    return schema_data if isinstance(schema_data, dict) else None


def run_git(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def validate_and_write_specs(config, inputs, root, output_dir):
    """Write the specs and the container's environment of the campaigns this run was dispatched with."""
    limits, run = config["limits"], os.environ["GITHUB_RUN_ID"]
    issue = inputs.get("issue") or ""
    if not isinstance(issue, str) or not re.fullmatch(r"[1-9][0-9]{0,9}", issue):
        raise CampaignValidationError([f"the issue {issue!r} is not a number"])
    campaigns, reasons = parse_campaign_inputs(inputs, limits["campaigns_per_gpu"])
    several = len(campaigns) > 1
    request = get_github_json(f"/issues/{issue}")
    if request.get("state") != "open":
        reasons.append(f"issue #{issue} is {request.get('state')}, not open")
    if RUNNING_LABEL not in [label["name"] for label in request.get("labels", [])]:
        reasons.append(f"issue #{issue} does not have the label {RUNNING_LABEL}")
    branch_tip_shas = [fetch_branch_tip_sha(issue, campaign["start_from"]) for campaign in campaigns]
    for campaign_index, (campaign, branch_tip_sha) in enumerate(zip(campaigns, branch_tip_shas)):
        campaign_errors = campaign_validation_errors(campaign, limits, root, issue, branch_tip_sha)
        reasons += [f"targets[{campaign_index}] {reason}" for reason in campaign_errors]
    # A pod's timeout left out is the resources' default, which covers the longest loop the limits allow.
    timeout = inputs.get("timeout_minutes")
    minutes = parse_integer(timeout)
    hours = [
        limits["loop_hours"]["default"] if campaign["loop_hours"] is None else campaign["loop_hours"]
        for campaign in campaigns
    ]
    if minutes is not None and hours and minutes < max(hours) * 60 + CAMPAIGN_MARGIN_MINUTES:
        reasons.append(
            f"timeout_minutes {timeout} is under the longest loop_hours, {max(hours):g},"
            f" plus {CAMPAIGN_MARGIN_MINUTES} minutes"
        )
    workflow_runs, incomplete_reason = list_campaign_runs({})
    earlier = sum(
        campaign_count_from_title(workflow_run)
        for workflow_run in workflow_runs
        if issue_number_from_title(workflow_run) == issue and str(workflow_run["id"]) != run
    )
    if incomplete_reason:
        reasons.append(
            f"{incomplete_reason} runs of the workflow: issue #{issue}'s campaigns cannot be counted"
        )
    elif earlier + max(len(campaigns), 1) > limits["campaigns_per_request"]:
        reasons.append(
            f"issue #{issue} has {earlier} campaigns"
            + (f" and this run {len(campaigns)} more" if several else "")
            + f", limits.campaigns_per_request is {limits['campaigns_per_request']}"
        )
    if reasons:
        raise CampaignValidationError(reasons)
    specs = []
    for campaign_index, (campaign, branch_tip_sha) in enumerate(zip(campaigns, branch_tip_shas)):
        spec = {
            "id": f"c{run}-{campaign_index}" if several else f"c{run}",
            "issue": issue,
            **campaign,
            "loop_hours": limits["loop_hours"]["default"]
            if campaign["loop_hours"] is None
            else campaign["loop_hours"],
            "plateau_rounds": config["runtime"]["plateau_rounds"],
        }
        if campaign["start_from"] is not None:
            spec["start_from"] = {"branch": campaign["start_from"], "sha": branch_tip_sha}
        else:
            del spec["start_from"]
        specs.append(spec)
    runtime = config["runtime"]
    env = {
        "MAIN_SHA": run_git(root, "rev-parse", "HEAD"),
        "REPOSITORY": os.environ["GITHUB_REPOSITORY"],
        "TIMEOUT_MINUTES": str(config["campaign"]["timeout_minutes"]),
        "HYPERLOOM_SHA": runtime["hyperloom_sha"],
        "CLAUDE_VERSION": runtime["claude_version"],
        "EFFORT": runtime["effort"],
    }
    # The pod's campaigns compile side by side on the pod's CPUs; this check runs elsewhere, on a CPU runner.
    if len(specs) > 1:
        env["MAX_JOBS"] = str(max(1, resolve_cpu_count(inputs) // len(specs)))
    for campaign_index, spec in enumerate(specs):
        folder = output_dir / str(campaign_index) if several else output_dir
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "spec.json").write_text(json.dumps(spec) + "\n")
    (output_dir / "container.env").write_text("".join(f"{name}={value}\n" for name, value in env.items()))
    return specs if several else specs[0]


def download_artifact(artifact, max_archive_bytes):
    """An artifact's zip, through `gh api`, which takes GH_TOKEN from the environment and drops it on
    the redirect to the storage; no more than `max_archive_bytes` bytes are read, in no more than 10
    minutes. What gh says on stderr, which may hold the storage's signed URL, is dropped."""
    path = f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/artifacts/{int(artifact)}/zip"
    with subprocess.Popen(
        ["timeout", "--kill-after=10", "600", "gh", "api", path],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ) as fetch:
        data = fetch.stdout.read(max_archive_bytes + 1)
        if len(data) > max_archive_bytes:
            fetch.terminate()  # timeout passes the signal on to gh
            raise ValueError(f"the artifact is larger than {max_archive_bytes} bytes")
        exit_code = fetch.wait()
    if exit_code:
        raise RuntimeError(
            f"gh api {path}: exit {exit_code}" + (", timed out" if exit_code in (124, 137) else "")
        )
    return data


def extract_campaign_artifacts(archive, output_dir, max_bytes_per_campaign, max_campaigns_per_gpu):
    """Write the files a run's campaigns returned, and no other member of the zip, into output_dir: the one
    campaign's there, the nth of several in output_dir/<n>/. `max_bytes_per_campaign` is what one campaign's
    files may take."""
    extracted_files = []
    try:
        with zipfile.ZipFile(io.BytesIO(archive)) as packed:
            members = {member.filename: member for member in packed.infolist() if not member.is_dir()}
            for folder in ["", *(f"{campaign_index}/" for campaign_index in range(max_campaigns_per_gpu))]:
                names = [folder + name for name in CAMPAIGN_ARTIFACT_FILES if folder + name in members]
                if sum(members[name].file_size for name in names) > max_bytes_per_campaign:
                    raise ValueError(
                        f"the artifact unpacks to more than {max_bytes_per_campaign} bytes for one campaign"
                    )
                for name in names:
                    with packed.open(members[name]) as file:
                        data = file.read(max_bytes_per_campaign + 1)
                    if len(data) > max_bytes_per_campaign:
                        raise ValueError(f"{name} is larger than {max_bytes_per_campaign} bytes")
                    (output_dir / folder).mkdir(parents=True, exist_ok=True)
                    (output_dir / name).write_bytes(data)
                    extracted_files.append(name)
    except zipfile.BadZipFile as error:
        raise ValueError(f"the artifact is not a zip: {error}") from None
    return extracted_files


def fetch_campaign_job(run, attempt):
    """The job of the run's attempt that runs the campaign. The run has others, which start and end without
    a GPU."""
    jobs = fetch_paginated_items(f"/actions/runs/{run['id']}/attempts/{attempt}/jobs", "jobs")[0]
    return next(iter(run_on_safe_status.find_execute_jobs(jobs)), None)


def collect_campaign_outputs(uid, source, artifact_dir):
    """Copy the files the campaign returns from source into artifact_dir, each read by read_output.py as
    uid, with no other group and no capability, in no more than a minute."""
    setpriv_args = ["setpriv", f"--reuid={uid}", f"--regid={uid}", "--clear-groups"]
    setpriv_args += ["--bounding-set=-all", "--inh-caps=-all", "--no-new-privs"]
    artifact_dir.mkdir(parents=True, exist_ok=True)
    returned = []
    for name in CAMPAIGN_ARTIFACT_FILES:
        with READ_OUTPUT_SCRIPT.open("rb") as script:
            try:
                process_result = subprocess.run(
                    [*setpriv_args, sys.executable, "-I", "-", f"{source}/{name}", str(OUTPUT_MAX_BYTES)],
                    stdin=script,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    env={"PATH": os.environ.get("PATH", os.defpath)},
                    timeout=60,
                )
            except subprocess.TimeoutExpired:
                continue
        if process_result.returncode == 0 and len(process_result.stdout) <= OUTPUT_MAX_BYTES:
            (artifact_dir / name).write_bytes(process_result.stdout)
            returned.append(name)
    return returned


def read_workload_record(run, attempt, artifacts, workspaces):
    """The workload_id and workspace of the attempt's pod, from the attempt's own artifact
    safe-workload-<attempt>, its one member workload.json naming this run, attempt and pod in an allowed
    workspace; {} for a run without one, as runs before it have none, or with any other."""
    try:
        (artifact,) = [item for item in artifacts if isinstance(item, dict) and not item.get("expired")
                    and item.get("name") == f"safe-workload-{attempt}"]  # fmt: skip
        size = artifact.get("size_in_bytes")
        if (
            type(artifact.get("id")) is not int
            or type(size) is not int
            or not 0 < size <= WORKLOAD_ARTIFACT_MAX_BYTES
        ):
            return {}
        with zipfile.ZipFile(
            io.BytesIO(download_artifact(artifact["id"], WORKLOAD_ARTIFACT_MAX_BYTES))
        ) as archive:
            (member,) = archive.infolist()
            if member.filename != WORKLOAD_RECORD_FILENAME or member.file_size > WORKLOAD_RECORD_MAX_BYTES:
                return {}
            with archive.open(member) as file:
                text = file.read(WORKLOAD_RECORD_MAX_BYTES + 1)
        record = json.loads(text) if len(text) <= WORKLOAD_RECORD_MAX_BYTES else None
    except WORKLOAD_RECORD_ERRORS:
        return {}
    if not isinstance(record, dict) or set(record) != WORKLOAD_RECORD_FIELDS:
        return {}
    workload_id, workspace = record["workload_id"], record["workspace"]
    if (
        record["run_id"] != str(run["id"])
        or type(record["attempt"]) is not int
        or record["attempt"] != attempt
        or record["workload_name"] != workload_name(run["id"], attempt)
        or not isinstance(workload_id, str)
        or not WORKLOAD_ID_PATTERN.fullmatch(workload_id)
        or not isinstance(workspace, str)
        or workspace not in workspaces
    ):
        return {}
    return {"workload_id": workload_id, "workspace": workspace}


def collect_run_record(run, output_dir, max_bytes_per_campaign, max_campaigns_per_gpu, workspaces):
    """One run's line of the index, with its attempt's pod when it recorded it, and its artifact unpacked
    into output_dir once the run has completed."""
    attempt = run.get("run_attempt") or 1
    record = {
        "issue": issue_number_from_title(run),
        "title": (run.get("display_title") or "")[:300],
        "status": run.get("status"),
        "conclusion": run.get("conclusion"),
        "created": run.get("created_at"),
        "updated": run.get("updated_at"),
        "url": run.get("html_url"),
        # The Primus-SaFE workload the run's provision job named for its pod, as the workload's displayName.
        "workload_name": workload_name(run["id"], attempt),
        "attempt": attempt,
        "returned": [],
        "failed": None,
    }
    # Only a run that has started can have uploaded an artifact; one listing serves both of them.
    artifacts, listing_error = [], None
    if run.get("status") in ("completed", "in_progress"):
        try:
            artifacts = fetch_paginated_items(f"/actions/runs/{run['id']}/artifacts", "artifacts")[0]
        except (RuntimeError, OSError, ValueError, KeyError, TypeError) as error:
            listing_error = error
    record.update(read_workload_record(run, attempt, artifacts, workspaces))
    if run.get("status") != "completed":
        try:
            job = fetch_campaign_job(run, attempt)
            # A campaign waits, for its runner or its pod, until its campaign step runs: what publish-track
            # writes `queued`. A state GitHub does not list leaves the run's own status.
            if job and run_on_safe_status.resolve_execute_state(job) == "waiting":
                record["status"] = "queued"
        except (RuntimeError, OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
        return record
    try:
        if listing_error:
            raise listing_error
        name = f"campaign-{attempt}"
        matching_artifacts = [item for item in artifacts if item["name"] == name and not item.get("expired")]
        if not matching_artifacts:
            record["failed"] = "the run has no artifact"
            return record
        max_archive_bytes = max_bytes_per_campaign * max_campaigns_per_gpu
        if matching_artifacts[0]["size_in_bytes"] > max_archive_bytes:
            raise ValueError(f"the artifact is larger than {max_archive_bytes} bytes")
        packed = download_artifact(matching_artifacts[0]["id"], max_archive_bytes)
        record["returned"] = extract_campaign_artifacts(
            packed, output_dir, max_bytes_per_campaign, max_campaigns_per_gpu
        )
    except (RuntimeError, OSError, ValueError, KeyError, TypeError) as error:
        record["failed"] = f"{type(error).__name__}: {error}"[:1000]
    return record


def build_campaign_index(config, output_dir):
    result_policy = config["results"]
    workspaces = read_json_block(SAFE_CONFIG_PATH, RESOURCE_SECTION)["allowed_workspaces"]
    since = datetime.now(timezone.utc) - timedelta(hours=result_policy["created_within_hours"])
    index = {"campaigns": {}, "complete": True}
    output_dir.mkdir(parents=True, exist_ok=True)
    workflow_runs, incomplete_reason = list_campaign_runs(
        {"created": f">={since.strftime('%Y-%m-%dT%H:%M:%SZ')}"}
    )
    if incomplete_reason:
        index["complete"] = False
        index["incomplete"] = (
            f"{incomplete_reason} runs created in the last {result_policy['created_within_hours']} hours"
        )
        print(f"manager.py: {index['incomplete']}", file=sys.stderr)
    for run in workflow_runs:
        run_id = str(run["id"])
        if run_id.isdigit():
            index["campaigns"][run_id] = collect_run_record(
                run,
                output_dir / run_id,
                result_policy["artifact_max_mb"] << 20,
                config["limits"]["campaigns_per_gpu"]["max"],
                workspaces,
            )
    (output_dir / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    return index


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name, aliases in (("check", []), ("collect-results", ["results"])):
        command = commands.add_parser(name, aliases=aliases)
        command.add_argument("--playbook", required=True)
        command.add_argument("--out", required=True)
    collect_outputs = commands.add_parser("collect-outputs")
    collect_outputs.add_argument("--uid", type=int, required=True)
    collect_outputs.add_argument("--from", dest="source", required=True)
    collect_outputs.add_argument("--to", required=True)
    args = parser.parse_args(argv)
    if args.command == "collect-outputs":
        if args.uid <= 0:
            parser.error("collect-outputs reads as the campaign's user, not root")
        print(json.dumps({"returned": collect_campaign_outputs(args.uid, args.source, Path(args.to))}))
        return 0
    config = read_json_block(args.playbook, TASK_CONFIG_SECTION)
    if args.command in ("collect-results", "results"):
        build_campaign_index(config, Path(args.out))
        return 0
    root = Path(run_git(Path(args.playbook).resolve().parent, "rev-parse", "--show-toplevel"))
    try:
        inputs_json = os.environ.get("SHEPHERD_INPUTS_JSON") or os.environ["SHEPHERD_INPUTS"]
        inputs = json.loads(inputs_json)
        if not isinstance(inputs, dict):
            raise CampaignValidationError(["the inputs are not a JSON object"])
        spec = validate_and_write_specs(config, inputs, root, Path(args.out))
    except CampaignValidationError as error:
        print(json.dumps({"refused": error.args[0]}))
        return 1
    print(json.dumps({"campaigns" if isinstance(spec, list) else "campaign": spec}))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"manager.py: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(2)
