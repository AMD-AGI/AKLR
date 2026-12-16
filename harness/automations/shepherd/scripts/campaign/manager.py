import argparse
import functools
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
from campaign.pod.result import CAMPAIGN_ARTIFACT_FILES
from github import run_on_safe
from github.api import FILTERED_PAGES, GitHubApiError, GitHubClient, fetch_paginated_items, get_github_json
from github.run_on_safe import (
    RUN_ID_PATTERN,
    WAITING_JOB_STATUSES,
    WORKFLOW,
    RunStateError,
    campaign_count_from_title,
    is_strict_integer,
    issue_number_from_title,
)
from safe.config import (
    POD_GPUS,
    RESOURCE_FIELDS,
    WORKLOAD_ID_PATTERN,
    parse_integer,
    read_json_block,
    workload_name,
)
from safe.config import SECTION as RESOURCE_SECTION

TASK_ID = "optimize-and-deliver-kernels"
WORKLOAD_RECORD_FILENAME = "workload.json"
WORKLOAD_RECORD_FIELDS = {"workload_id", "workspace", "run_id", "workload_name", "attempt"}
WORKLOAD_TRACK_FIELDS = {"slug", "schemas"}
WORKLOAD_SCHEMA_PATTERN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._/-]*\.json")
WORKLOAD_RECORD_MAX_BYTES = 4 << 10
WORKLOAD_ARTIFACT_MAX_BYTES = 64 << 10
WORKLOAD_RECORD_ERRORS = (
    RuntimeError,
    OSError,
    ValueError,
    KeyError,
    TypeError,
    AttributeError,
    EOFError,
    NotImplementedError,
    zipfile.BadZipFile,
    zlib.error,
)
SAFE_CONFIG_PATH = Path(__file__).resolve().parents[2] / "workflows/shared/safe-mcp.md"
PLAYBOOK_PATH = Path(__file__).resolve().parents[2] / "playbooks/optimize-and-deliver-kernels.md"
RUNNING_LABEL = "shepherd:running"
TARGET_FIELDS = ("schema", "points", "mode", "backend", "loop_hours", "start_from")
WORKFLOW_INPUT_FIELDS = ("task", "issue", "workspace", *RESOURCE_FIELDS, "payload")
PAYLOAD_FIELDS = ("model", "slug", "targets")
SLUG_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
ALLOWED_MODES = {"new", "reoptimize"}
MODEL_OR_BACKEND_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
KERNEL_BACKENDS = ("flydsl", "gluon", "triton")
CAMPAIGN_MARGIN_MINUTES = 90
POD_AFTER_CAMPAIGN_MINUTES = 30
RUNTIME_DEADLINE_MARGIN_MINUTES = 5
AFTER_LOOP_MAX_MINUTES = 75
MIN_LOOP_MINUTES = 20
RAW_ACCEPT = "application/vnd.github.raw+json"
TASK_CONFIG_SECTION = "Task configuration"
WAKE_HANDOFF_FILENAME = "shepherd-wake.json"
OUTSTANDING_RUN_STATUSES = (*WAITING_JOB_STATUSES, "in_progress")


class CampaignValidationError(Exception):
    pass


def max_campaigns_per_gpu():
    max_campaigns = read_json_block(PLAYBOOK_PATH, TASK_CONFIG_SECTION)["limits"]["campaigns_per_gpu"]["max"]
    if not isinstance(max_campaigns, int) or isinstance(max_campaigns, bool) or max_campaigns < 1:
        raise ValueError(f"{PLAYBOOK_PATH}: limits.campaigns_per_gpu.max is not a whole number of at least 1")
    return max_campaigns


def list_campaign_runs(query):
    pages = FILTERED_PAGES if query else None
    workflow_runs, total, ended = fetch_paginated_items(
        f"/actions/workflows/{WORKFLOW}/runs", "workflow_runs", query, pages
    )
    if isinstance(total, int):
        listed_count = len(workflow_runs)
        return workflow_runs, f"GitHub listed {listed_count} of the {total}" if listed_count < total else None
    return workflow_runs, None if ended else f"GitHub listed {len(workflow_runs)} of an unknown number of"


def parse_campaign_target(item, model):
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
    number = parse_integer(value)
    return number if number is not None and number >= 1 else None


def resolve_cpu_count(inputs):
    requested_cpu = inputs.get("cpu")
    if requested_cpu in (None, ""):
        return read_json_block(SAFE_CONFIG_PATH, RESOURCE_SECTION)["defaults"]["cpu"]
    return parse_cpu_count(requested_cpu)


def resolve_pod_minutes(inputs):
    requested_minutes = inputs.get("timeout_minutes")
    if requested_minutes in (None, ""):
        return read_json_block(SAFE_CONFIG_PATH, RESOURCE_SECTION)["defaults"]["timeout_minutes"]
    return parse_integer(requested_minutes)


def campaign_timeout_minutes(config, pod_minutes):
    return min(config["campaign"]["timeout_minutes"], pod_minutes - POD_AFTER_CAMPAIGN_MINUTES)


def longest_loop_minutes(slot_minutes, loop_hours):
    kept = RUNTIME_DEADLINE_MARGIN_MINUTES + min(slot_minutes // 3, AFTER_LOOP_MAX_MINUTES)
    return min(int(loop_hours * 60), slot_minutes - kept), kept


def target_branch_pattern(issue):
    return re.compile(rf"shepherd/{issue}-[a-z0-9]+(?:-[a-z0-9]+)*")


def fetch_branch_tip_sha(issue, branch):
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
    data = read_schema_at_revision(root, target["schema"], branch_tip_sha)
    if data is None:
        where = "main" if branch_tip_sha is None else f"{item['start_from']} at {branch_tip_sha[:9]}"
        reasons.append(f"schema {target['schema']!r} is not a schema file on {where}")
    else:
        reasons += schema_validation_errors(root, target["schema"], data, target["points"])
    if item["mode"] not in ALLOWED_MODES:
        reasons.append(f"mode {item['mode']!r} is not one of {sorted(ALLOWED_MODES)}")
    if not MODEL_OR_BACKEND_PATTERN.fullmatch(item["backend"]):
        reasons.append(f"backend {item['backend']!r} is not a name")
    elif item["backend"] not in KERNEL_BACKENDS:
        reasons.append(
            f"backend {item['backend']!r} is not one forge_task prepares: {', '.join(KERNEL_BACKENDS)}"
        )
    hours, allowed = item["loop_hours"], limits["loop_hours"]
    if hours is not None and not allowed["min"] <= hours <= allowed["max"]:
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


@functools.cache
def main_contracts(root):
    sys.path.insert(1, str(root))
    from aklr.core.contract.registry import ContractRegistry
    from aklr.core.validation import OpBench

    return ContractRegistry.default(), OpBench


def schema_validation_errors(root, schema_path, data, points):
    registry, op_bench = main_contracts(root)
    try:
        schema = registry.parse_schema(data, schema_path)
        ranks = op_bench.for_op(schema.op_type).ranks(schema)
    except ValueError as error:
        return [f"schema {schema_path!r} is not a schema of main's contracts: {str(error).splitlines()[0]}"]
    reasons = point_validation_errors(points, [workload.axes for workload in schema.workloads])
    if ranks > POD_GPUS:
        reasons.append(
            f"schema {schema_path!r} runs on {ranks} GPUs at once, a campaign's pod has {POD_GPUS}"
        )
    return reasons


def point_validation_errors(points, axes):
    if points is None:
        return []
    if not isinstance(points, list) or not points or not all(isinstance(point, dict) for point in points):
        return ["points is neither empty nor a JSON list of Points' axes"]
    reasons = [
        f"points names {point}, which is no Point of the schema" for point in points if point not in axes
    ]
    if len({json.dumps(point, sort_keys=True) for point in points}) != len(points):
        reasons.append("points names a Point twice")
    return reasons


def read_schema_at_revision(root, schema, branch_tip_sha):
    path = PurePosixPath(schema)
    if path.is_absolute() or ".." in path.parts or path.parts[:1] != ("aklr",) or "impls" not in path.parts:
        return None
    if path.suffix != ".json":
        return None
    try:
        if branch_tip_sha is None:
            process_result = subprocess.run(
                ["git", "-C", str(root), "show", f"HEAD:{path}"], capture_output=True
            )
            return process_result.stdout if process_result.returncode == 0 else None
        contents_path = f"/contents/{urllib.parse.quote(str(path))}?ref={branch_tip_sha}"
        return GitHubClient().request("GET", contents_path, accept=RAW_ACCEPT, decode=False)
    except GitHubApiError as error:
        if error.code != 404:
            raise
        return None


def run_git(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def validate_and_write_specs(config, inputs, root, output_dir):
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
    timeout = inputs.get("timeout_minutes")
    minutes = parse_integer(timeout)
    pod_minutes = resolve_pod_minutes(inputs)
    hours = [
        limits["loop_hours"]["default"] if campaign["loop_hours"] is None else campaign["loop_hours"]
        for campaign in campaigns
    ]
    slot = loops = None
    if several and pod_minutes is not None:
        slot = campaign_timeout_minutes(config, pod_minutes) // len(campaigns)
        loops = [longest_loop_minutes(slot, hour) for hour in hours]
        shortest, kept = min(loops)
        if shortest < MIN_LOOP_MINUTES:
            reasons.append(
                f"timeout_minutes {pod_minutes if minutes is None else timeout} leaves each of the"
                f" {len(campaigns)} campaigns run in turn at most {shortest} minutes of loop, under the"
                f" {MIN_LOOP_MINUTES} a loop needs: a slot of {slot} minutes less {kept} kept for setup and checks"
            )
    elif minutes is not None and hours and minutes < max(hours) * 60 + CAMPAIGN_MARGIN_MINUTES:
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
        "TIMEOUT_MINUTES": str(campaign_timeout_minutes(config, pod_minutes)),
        "HYPERLOOM_SHA": runtime["hyperloom_sha"],
        "CLAUDE_VERSION": runtime["claude_version"],
        "EFFORT": runtime["effort"],
    }
    if len(specs) > 1:
        env["MAX_JOBS"] = str(resolve_cpu_count(inputs))
    for campaign_index, spec in enumerate(specs):
        folder = output_dir / str(campaign_index) if several else output_dir
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "spec.json").write_text(json.dumps(spec) + "\n")
    (output_dir / "container.env").write_text("".join(f"{name}={value}\n" for name, value in env.items()))
    if not several:
        return {"campaign": specs[0]}
    schedule = [
        {"id": spec["id"], "slot_minutes": slot, "max_loop_minutes": loop}
        for spec, (loop, _) in zip(specs, loops)
    ]
    return {"campaigns": specs, "schedule": schedule}


def download_artifact(artifact, max_archive_bytes):
    path = f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/artifacts/{int(artifact)}/zip"
    with subprocess.Popen(
        ["timeout", "--kill-after=10", "600", "gh", "api", path],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ) as fetch:
        data = fetch.stdout.read(max_archive_bytes + 1)
        if len(data) > max_archive_bytes:
            fetch.terminate()
            raise ValueError(f"the artifact is larger than {max_archive_bytes} bytes")
        exit_code = fetch.wait()
    if exit_code:
        raise RuntimeError(
            f"gh api {path}: exit {exit_code}" + (", timed out" if exit_code in (124, 137) else "")
        )
    return data


def extract_campaign_artifacts(archive, output_dir, max_bytes_per_campaign, max_campaigns_per_gpu):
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
    jobs = fetch_paginated_items(f"/actions/runs/{run['id']}/attempts/{attempt}/jobs", "jobs")[0]
    return next(iter(run_on_safe.find_execute_jobs(jobs)), None)


def read_workload_record(run, attempt, artifacts, workspaces):
    try:
        (artifact,) = [
            item
            for item in artifacts
            if isinstance(item, dict)
            and not item.get("expired")
            and item.get("name") == f"safe-workload-{attempt}"
        ]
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
    if not isinstance(record, dict) or set(record) not in (
        WORKLOAD_RECORD_FIELDS,
        WORKLOAD_RECORD_FIELDS | WORKLOAD_TRACK_FIELDS,
    ):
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
    found = {"workload_id": workload_id, "workspace": workspace}
    if WORKLOAD_TRACK_FIELDS <= set(record):
        slug, schemas = record["slug"], record["schemas"]
        if (
            not isinstance(slug, str)
            or not SLUG_PATTERN.fullmatch(slug)
            or not isinstance(schemas, list)
            or not 1 <= len(schemas) <= max_campaigns_per_gpu()
            or not all(
                isinstance(schema, str) and WORKLOAD_SCHEMA_PATTERN.fullmatch(schema) for schema in schemas
            )
        ):
            return {}
        found.update(slug=slug, schemas=schemas)
    return found


def collect_run_record(
    run, output_dir, max_bytes_per_campaign, max_campaigns_per_gpu, workspaces, harvest=True
):
    attempt = run.get("run_attempt") or 1
    record = {
        "issue": issue_number_from_title(run),
        "title": (run.get("display_title") or "")[:300],
        "status": run.get("status"),
        "conclusion": run.get("conclusion"),
        "created": run.get("created_at"),
        "updated": run.get("updated_at"),
        "url": run.get("html_url"),
        "workload_name": workload_name(run["id"], attempt),
        "attempt": attempt,
        "returned": [],
        "failed": None,
    }
    if record["status"] in WAITING_JOB_STATUSES:
        record["status"] = "queued"
        return record
    if not harvest:
        return record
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
            if job and run_on_safe.resolve_execute_state(job) == "waiting":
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


def is_positive_integer(value):
    return is_strict_integer(value) and value > 0


def read_wake_handoff(path):
    if not path.exists():
        return None, None
    try:
        handoff = json.loads(path.read_text())
    except ValueError:
        handoff = None
    resume = handoff.get("resume") if isinstance(handoff, dict) else None
    running = handoff.get("running") if isinstance(handoff, dict) else None
    valid = isinstance(handoff, dict) and set(handoff) == {"resume", "running"}
    valid = valid and (resume is None or running is None)
    if resume is not None:
        valid = valid and (
            isinstance(resume, dict)
            and set(resume) == {"issue", "run_id", "attempt"}
            and is_positive_integer(resume["issue"])
            and isinstance(resume["run_id"], str)
            and RUN_ID_PATTERN.fullmatch(resume["run_id"]) is not None
            and is_positive_integer(resume["attempt"])
        )
    if running is not None:
        valid = valid and is_positive_integer(running)
    if not valid:
        raise ValueError(f"{path} is not a wake handoff: {{resume, running}}")
    return resume, running


def fetch_bound_run(resume):
    issue, run_id, attempt = str(resume["issue"]), resume["run_id"], resume["attempt"]
    try:
        run = run_on_safe.fetch_request_run(GitHubClient(), run_id, issue)
    except RunStateError as error:
        raise ValueError(f"{WAKE_HANDOFF_FILENAME}: {error}") from None
    except GitHubApiError as error:
        if error.code != 404:
            raise
        raise ValueError(f"{WAKE_HANDOFF_FILENAME}: run {run_id} does not exist") from None
    current = run.get("run_attempt")
    if not is_strict_integer(current) or current < attempt:
        raise ValueError(f"{WAKE_HANDOFF_FILENAME}: run {run_id} is at attempt {current!r}, before {attempt}")
    return run, current > attempt


def list_request_runs(hours, issue, resume):
    since = (datetime.now(timezone.utc) - timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ")
    workflow_runs, incomplete_reason = list_campaign_runs({"created": f">={since}"})
    reasons = [f"{incomplete_reason} runs created in the last {hours} hours"] if incomplete_reason else []
    if issue is None:
        return workflow_runs, reasons, set()
    for status in OUTSTANDING_RUN_STATUSES:
        outstanding, incomplete_reason = list_campaign_runs({"status": status})
        workflow_runs += outstanding
        if incomplete_reason:
            reasons.append(f"{incomplete_reason} runs {status}")
    request_runs = {str(run["id"]): run for run in workflow_runs if issue_number_from_title(run) == issue}
    stale = set()
    if resume is not None:
        request_runs[resume["run_id"]], is_stale = fetch_bound_run(resume)
        if is_stale:
            stale.add(resume["run_id"])
    return list(request_runs.values()), reasons, stale


def build_campaign_index(config, output_dir):
    result_policy = config["results"]
    workspaces = read_json_block(SAFE_CONFIG_PATH, RESOURCE_SECTION)["allowed_workspaces"]
    resume, running = read_wake_handoff(output_dir.parent / WAKE_HANDOFF_FILENAME)
    scope = resume["issue"] if resume is not None else running
    issue = None if scope is None else str(scope)
    workflow_runs, incomplete_reasons, stale = list_request_runs(
        result_policy["created_within_hours"], issue, resume
    )
    index = {"campaigns": {}, "complete": not incomplete_reasons}
    output_dir.mkdir(parents=True, exist_ok=True)
    if incomplete_reasons:
        index["incomplete"] = "; ".join(incomplete_reasons)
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
                harvest=run_id not in stale,
            )
    (output_dir / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    return index


def main(argv):
    parser = argparse.ArgumentParser(
        description="Check a run's campaigns or collect what campaign runs returned."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, aliases in (("check", []), ("collect-results", ["results"])):
        command = commands.add_parser(name, aliases=aliases)
        command.add_argument("--playbook", required=True)
        command.add_argument("--out", required=True)
    args = parser.parse_args(argv)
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
        summary = validate_and_write_specs(config, inputs, root, Path(args.out))
    except CampaignValidationError as error:
        print(json.dumps({"refused": error.args[0]}))
        return 1
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, KeyError, RuntimeError, ImportError, subprocess.CalledProcessError) as exc:
        print(f"manager.py: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(2)
