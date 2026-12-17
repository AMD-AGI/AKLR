import argparse
import functools
import io
import json
import math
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
sys.path.append(str(Path(__file__).resolve().parents[4] / "scripts"))
from campaign import checkpoint, progress
from campaign.pod.result import CAMPAIGN_ARTIFACT_FILES
from campaign.progress import POD_AFTER_CAMPAIGN_MINUTES, PREPARE_MINUTES, SHARED_INSTALL_MINUTES
from campaign.runtime.campaign_io import DEADLINE_MARGIN_MINUTES, MIN_LOOP_MINUTES, SHA_PATTERN, loop_budget
from forge_task.schema import SchemaError, Workload, scored_case_ids
from github import run_on_safe
from github.api import FILTERED_PAGES, GitHubApiError, GitHubClient, fetch_paginated_items, get_github_json
from github.run_on_safe import (
    CAMPAIGN_TITLE_PATTERN,
    RUN_ID_PATTERN,
    WAITING_JOB_STATUSES,
    WORKFLOW,
    RunStateError,
    campaign_count_from_title,
    is_strict_integer,
    issue_number_from_title,
)
from safe.config import (
    RESOURCE_FIELDS,
    WORKLOAD_ID_PATTERN,
    parse_integer,
    parse_json_block,
    read_json_block,
    workload_name,
)
from safe.config import SECTION as RESOURCE_SECTION

TASK_ID = "optimize-and-deliver-kernels"
WORKLOAD_RECORD_FILENAME = "workload.json"
WORKLOAD_RECORD_FIELDS = {"workload_id", "workspace", "run_id", "workload_name", "attempt"}
RESERVED_RECORD_FIELDS = WORKLOAD_RECORD_FIELDS | {"gpus", "timeout_minutes"}
WORKLOAD_RECORD_MAX_BYTES = 4 << 10
WORKLOAD_ARTIFACT_MAX_BYTES = 64 << 10
CHECKED_CAMPAIGN_MAX_BYTES = 1 << 20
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
PLAYBOOK_REPOSITORY_PATH = PLAYBOOK_PATH.relative_to(Path(__file__).resolve().parents[5]).as_posix()
PREVIOUS_POD_FOLDER = "previous-pod"
PREVIOUS_CHECKPOINTS_FOLDER = "previous-checkpoints"
REQUEST_FILE = "request/request.json"
RUNNING_LABEL = "shepherd:running"
TARGET_FIELDS = ("schema", "points", "mode", "backend", "gpus", "loop_hours", "start_from", "resume")
RESUME_FIELDS = {"run_id", "attempt", "index"}
WORKFLOW_INPUT_FIELDS = ("task", "issue", "workspace", *RESOURCE_FIELDS, "payload", "request_run_id")
PAYLOAD_FIELDS = (
    "model",
    "slug",
    "targets",
    "goal",
    "deadline",
    "max_rounds",
    "roofline_target",
    "gpu_minutes",
)
SLUG_PAYLOAD_FIELDS = ("targets", "resume", "gpu_minutes", "model")
DEFAULT_MODEL = "claude-opus-5-5"
ALLOWED_MODES = {"new", "reoptimize"}
MODEL_OR_BACKEND_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
KERNEL_BACKENDS = ("flydsl", "gluon", "triton")
RAW_ACCEPT = "application/vnd.github.raw+json"
TASK_CONFIG_SECTION = "Task configuration"
WAKE_HANDOFF_FILENAME = "shepherd-wake.json"
# A pod whose record has no GPU count or lifetime is counted as a full node for SaFE's longest lifetime.
UNRECORDED_POD_GPUS = 8


class CampaignValidationError(Exception):
    pass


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
    hours, branch, gpus = item.get("loop_hours"), item.get("start_from"), item.get("gpus")
    if gpus is not None and not is_positive_integer(gpus):
        reasons.append(f"gpus {gpus!r} is not a positive whole number")
        gpus = None
    if hours is not None and (isinstance(hours, bool) or not isinstance(hours, (int, float))):
        reasons.append(f"loop_hours {hours!r} is not a number")
        hours = None
    if branch is not None and not isinstance(branch, str):
        reasons.append("start_from is not a string")
        branch = None
    resume = item.get("resume")
    if resume is not None and not (
        isinstance(resume, dict)
        and set(resume) == RESUME_FIELDS
        and is_positive_integer(resume["run_id"])
        and is_positive_integer(resume["attempt"])
        and is_strict_integer(resume["index"])
        and resume["index"] >= 0
    ):
        reasons.append(f"resume {resume!r} is not {{run_id, attempt, index}} of whole numbers")
        resume = None
    if branch and resume is not None:
        reasons.append("start_from and resume cannot both be given")
    campaign = {
        "target": {"schema": text["schema"], "points": item.get("points")},
        "mode": text["mode"],
        "backend": text["backend"],
        "gpus": gpus,
        "loop_hours": hours,
        "model": model,
        "start_from": branch or None,
        "resume": resume,
    }
    return campaign, reasons


def parse_request_budget(payload):
    budget = {
        "goal": payload.get("goal"),
        "deadline": payload.get("deadline"),
        "max_rounds": payload.get("max_rounds", 0),
        "roofline_target": payload.get("roofline_target", 0),
        "gpu_minutes": payload.get("gpu_minutes"),
    }
    reasons = []
    if budget["goal"] is not None and not isinstance(budget["goal"], str):
        reasons.append("goal is not a string")
    if budget["deadline"] is not None:
        try:
            progress.parse_time(budget["deadline"], "deadline")
        except ValueError as error:
            reasons.append(str(error))
            budget["deadline"] = None
    if not is_strict_integer(budget["max_rounds"]) or budget["max_rounds"] < 0:
        reasons.append(f"max_rounds {budget['max_rounds']!r} is not a whole number of at least 0")
    roofline = budget["roofline_target"]
    if isinstance(roofline, bool) or not isinstance(roofline, (int, float)) or not 0 <= roofline <= 1:
        reasons.append(f"roofline_target {roofline!r} is not a number from 0 to 1")
    else:
        budget["roofline_target"] = float(roofline)
    if budget["gpu_minutes"] is not None and not is_positive_integer(budget["gpu_minutes"]):
        reasons.append(f"gpu_minutes {budget['gpu_minutes']!r} is not a positive whole number")
        budget["gpu_minutes"] = None
    return budget, reasons


def spell_out_slug_payload(payload, request):
    """Write a dispatch that names the request's targets by slug as those targets, goal and limits."""
    reasons = [
        f"payload has {name!r}, which is not one of {', '.join(SLUG_PAYLOAD_FIELDS)}"
        for name in sorted(set(payload) - set(SLUG_PAYLOAD_FIELDS))
    ]
    rows = {row["slug"]: row for row in request["targets"] if row["slug"] not in request.get("retired", [])}
    reasons += [
        f"targets names {slug!r}, which is not an unretired target"
        for slug in payload["targets"]
        if slug not in rows
    ]
    loop_hours = {"loop_hours": request["loop_hours"]} if "loop_hours" in request else {}
    targets = [
        {name: rows[slug][name] for name in ("schema", "points", "mode", "backend")} | loop_hours
        for slug in payload["targets"]
        if slug in rows
    ]
    if "resume" in payload and targets:
        targets[0]["resume"] = payload["resume"]
    spelled = {
        "model": payload.get("model", DEFAULT_MODEL),
        "slug": payload["targets"][0],
        "targets": targets,
    }
    for name in ("goal", "deadline", "max_rounds", "roofline_target"):
        if name in request:
            spelled[name] = request[name]
    if "gpu_minutes" in payload:
        spelled["gpu_minutes"] = payload["gpu_minutes"]
    return spelled, reasons


def parse_campaign_inputs(inputs, request=None):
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
        elif name == "request_run_id":
            if value not in (None, "") and not (isinstance(value, str) and RUN_ID_PATTERN.fullmatch(value)):
                reasons.append(f"input {name!r} {value!r} is not a run id")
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
    slugs = payload.get("targets")
    if isinstance(slugs, list) and slugs and all(isinstance(slug, str) for slug in slugs):
        if request is None:
            return [], reasons
        payload, slug_reasons = spell_out_slug_payload(payload, request)
        reasons += slug_reasons
    reasons += [
        f"payload has {name!r}, which is not one of {', '.join(PAYLOAD_FIELDS)}"
        for name in sorted(set(payload) - set(PAYLOAD_FIELDS))
    ]
    slug, model = payload.get("slug"), payload.get("model")
    if not isinstance(slug, str) or not progress.SLUG_PATTERN.fullmatch(slug):
        reasons.append(f"slug {slug!r} is not lowercase words joined by hyphens")
    if not isinstance(model, str) or not MODEL_OR_BACKEND_PATTERN.fullmatch(model):
        reasons.append(f"model {model!r} is not a name")
        model = ""
    budget, budget_reasons = parse_request_budget(payload)
    reasons += budget_reasons
    items = payload.get("targets")
    if not isinstance(items, list) or not items:
        return [], reasons + ["targets is not a non-empty JSON list of campaigns"]
    campaigns = []
    for campaign_index, item in enumerate(items):
        campaign, target_reasons = parse_campaign_target(item, model)
        reasons += [f"targets[{campaign_index}] {reason}" for reason in target_reasons]
        if campaign:
            campaigns.append(campaign | budget)
    targets = [json.dumps(campaign["target"], sort_keys=True) for campaign in campaigns]
    if len(set(targets)) != len(targets):
        reasons.append("targets names a target twice")
    return campaigns, reasons


def parse_cpu_count(value):
    number = parse_integer(value)
    return number if number is not None and number >= 1 else None


def platform_pod_minutes():
    return read_json_block(SAFE_CONFIG_PATH, RESOURCE_SECTION)["timeout_minutes"]


def resolve_pod_minutes(inputs):
    requested_minutes = inputs.get("timeout_minutes")
    if requested_minutes in (None, ""):
        return platform_pod_minutes()
    return parse_integer(requested_minutes)


def shared_slot_minutes(pod_minutes, count):
    return (pod_minutes - POD_AFTER_CAMPAIGN_MINUTES - SHARED_INSTALL_MINUTES) // count


def max_targets_per_pod(request, remaining_gpu_minutes, now):
    """How many targets may run in turn in one pod: the user's ceiling, as far as the pod fits a loop each."""
    minutes = platform_pod_minutes()
    if request.get("deadline") is not None:
        until_deadline = progress.parse_time(request["deadline"], "deadline") - now
        minutes = min(minutes, int(until_deadline.total_seconds() // 60))
    if remaining_gpu_minutes is not None:
        retired = request.get("retired", [])
        gpus = min(
            (row.get("gpus", 1) for row in request["targets"] if row["slug"] not in retired), default=1
        )
        minutes = min(minutes, remaining_gpu_minutes // gpus)
    return min(request.get("campaigns_per_gpu", 1), progress.max_campaigns_in_pod(minutes))


def target_branch_pattern(issue):
    return re.compile(rf"shepherd/{issue}-[a-z0-9]+(?:-[a-z0-9]+)*")


def read_previous_pod_record(run, attempt):
    path = Path(os.environ["RUNNER_TEMP"]) / PREVIOUS_POD_FOLDER / WORKLOAD_RECORD_FILENAME
    try:
        text = path.read_bytes()
        record = json.loads(text) if len(text) <= WORKLOAD_RECORD_MAX_BYTES else None
    except (OSError, ValueError):
        return {}
    workspaces = read_json_block(SAFE_CONFIG_PATH, RESOURCE_SECTION)["allowed_workspaces"]
    return check_workload_record(record, run, attempt, workspaces)


def read_original_hyperloom_sha(main_sha):
    contents_path = f"/contents/{urllib.parse.quote(PLAYBOOK_REPOSITORY_PATH)}?ref={main_sha}"
    page = GitHubClient().request("GET", contents_path, accept=RAW_ACCEPT, decode=False)
    hyperloom_sha = parse_json_block(page.decode(), TASK_CONFIG_SECTION)["runtime"]["hyperloom_sha"]
    if not isinstance(hyperloom_sha, str) or not SHA_PATTERN.fullmatch(hyperloom_sha):
        raise ValueError(f"runtime.hyperloom_sha {hyperloom_sha!r} is not a commit")
    return hyperloom_sha


def resume_errors(resume, issue, request_status):
    """Return the refusals of a resume and the revision of main its campaign started from."""
    try:
        client = GitHubClient()
        run = run_on_safe.fetch_request_run(client, str(resume["run_id"]), issue)
        if run.get("status") != "completed":
            return ["resume requires a completed run"], None
        if progress.parse_time(run.get("created_at"), "created") < progress.parse_time(
            request_status["started"], "the start"
        ):
            return [f"resume: run {resume['run_id']} is not of issue #{issue}'s current budget"], None
        if resume["attempt"] != run.get("run_attempt"):
            return [f"resume {resume} is not the latest attempt of run {resume['run_id']}"], None
        record = read_previous_pod_record(run, resume["attempt"])
        if not record:
            return [
                f"resume: {PREVIOUS_POD_FOLDER}/{WORKLOAD_RECORD_FILENAME} is not the pod record of"
                f" run {resume['run_id']} attempt {resume['attempt']}"
            ], None
        main_sha = record.get("main_sha", run.get("head_sha"))
        if not isinstance(main_sha, str) or not SHA_PATTERN.fullmatch(main_sha):
            return [f"resume: run {resume['run_id']} records no revision of main"], None
        if main_sha != request_status.get("baseline_sha", main_sha):
            return ["resume: the checkpoint belongs to a different baseline"], None
        listing = Path(os.environ["RUNNER_TEMP"]) / PREVIOUS_CHECKPOINTS_FOLDER / checkpoint.LISTING_FILE
        title = CAMPAIGN_TITLE_PATTERN.fullmatch(run.get("display_title") or "")
        legacy_count = int(title.group(3)) if title and title.group(3) else None
        checkpoint.check_saved(client, resume, legacy_count, listing)
    except ValueError as error:
        return [f"resume: {error}"], None
    except RunStateError as error:
        return [f"resume: {error}"], None
    except GitHubApiError as error:
        if error.code != 404:
            raise
        return [f"resume: {error}"], None
    return [], main_sha


def fetch_branch_tip_sha(issue, branch):
    if not isinstance(branch, str) or not target_branch_pattern(issue).fullmatch(branch):
        return None
    try:
        return get_github_json(f"/git/ref/heads/{urllib.parse.quote(branch, safe='/')}")["object"]["sha"]
    except GitHubApiError as error:
        if error.code != 404:
            raise
        return None


def campaign_validation_errors(item, root, issue, branch_tip_sha, moved_main_sha=None):
    reasons, ranks = [], None
    target = item["target"]
    data = read_schema_at_revision(root, target["schema"], branch_tip_sha or moved_main_sha)
    if data is None:
        where = f"main at {(branch_tip_sha or moved_main_sha or 'HEAD')[:9]}"
        if branch_tip_sha is not None:
            where = f"{item['start_from']} at {branch_tip_sha[:9]}"
        reasons.append(f"schema {target['schema']!r} is not a schema file on {where}")
    else:
        schema_errors, ranks = schema_validation_errors(root, target["schema"], data, target["points"])
        reasons += schema_errors
    if item["mode"] not in ALLOWED_MODES:
        reasons.append(f"mode {item['mode']!r} is not one of {sorted(ALLOWED_MODES)}")
    if not MODEL_OR_BACKEND_PATTERN.fullmatch(item["backend"]):
        reasons.append(f"backend {item['backend']!r} is not a name")
    elif item["backend"] not in KERNEL_BACKENDS:
        reasons.append(
            f"backend {item['backend']!r} is not one forge_task prepares: {', '.join(KERNEL_BACKENDS)}"
        )
    hours = item["loop_hours"]
    if hours is not None and hours < MIN_LOOP_MINUTES / 60:
        reasons.append(f"loop_hours {hours!r} is under KernelForge's {MIN_LOOP_MINUTES}-minute loop")
    branch = item["start_from"]
    if branch is not None:
        if not target_branch_pattern(issue).fullmatch(branch):
            reasons.append(f"start_from {branch!r} is not a branch shepherd/{issue}-<slug>")
        elif branch_tip_sha is None:
            reasons.append(f"start_from {branch!r} does not exist in the repository")
    return reasons, ranks


def bind_request_target(campaign, request_targets, ranks):
    """Refuse a target the accepted request does not name, or one off the GPU count the request declares."""
    identity = progress.target_identity(
        campaign["target"] | {"mode": campaign["mode"], "backend": campaign["backend"]}
    )
    rows = [row for row in request_targets if progress.target_identity(row) == identity]
    if len(rows) != 1:
        return [
            f"{campaign['target']} in {campaign['mode']} mode on {campaign['backend']} is not a target of the request"
        ]
    campaign["slug"] = rows[0]["slug"]
    declared = {gpus for gpus in (campaign.pop("gpus"), rows[0].get("gpus")) if gpus is not None}
    if ranks is not None and declared - {ranks}:
        return [f"runs on {ranks} GPUs, not the declared {', '.join(map(str, sorted(declared)))}"]
    return []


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
        return [
            f"schema {schema_path!r} is not a schema of main's contracts: {str(error).splitlines()[0]}"
        ], None
    reasons = []
    if points is not None:
        workloads = tuple(Workload(axes=workload["axes"]) for workload in json.loads(data)["workloads"])
        try:
            scored_case_ids(workloads, points)
        except SchemaError as error:
            reasons.append(str(error))
    if not is_strict_integer(ranks) or ranks < 1:
        reasons.append(f"schema {schema_path!r} runs on {ranks!r} GPUs, not a whole number of at least 1")
        ranks = None
    return reasons, ranks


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
    run = os.environ["GITHUB_RUN_ID"]
    issue = inputs.get("issue") or ""
    if not isinstance(issue, str) or not re.fullmatch(r"[1-9][0-9]{0,9}", issue):
        raise CampaignValidationError([f"the issue {issue!r} is not a number"])
    request_status = read_request_status(issue, datetime.now(timezone.utc))
    campaigns, reasons = parse_campaign_inputs(inputs, request_status)
    several = len(campaigns) > 1
    request = get_github_json(f"/issues/{issue}")
    if request.get("state") != "open":
        reasons.append(f"issue #{issue} is {request.get('state')}, not open")
    if RUNNING_LABEL not in [label["name"] for label in request.get("labels", [])]:
        reasons.append(f"issue #{issue} does not have the label {RUNNING_LABEL}")
    if request_status is None:
        reasons.append(
            f"issue #{issue} has no request: {REQUEST_FILE} is missing, invalid or another issue's"
        )
    elif len(campaigns) > request_status.get("campaigns_per_gpu", 1):
        reasons.append(
            f"the request's campaigns_per_gpu allows {request_status.get('campaigns_per_gpu', 1)} targets"
            f" in one pod, not {len(campaigns)}"
        )
    branch_tip_shas = [fetch_branch_tip_sha(issue, campaign["start_from"]) for campaign in campaigns]
    current_sha = run_git(root, "rev-parse", "HEAD")
    main_sha = (request_status or {}).get("baseline_sha", current_sha)
    hyperloom_sha = config["runtime"]["hyperloom_sha"]
    resumes = [campaign["resume"] for campaign in campaigns if campaign["resume"] is not None]
    if resumes and several:
        reasons.append("a resume must be the only target of its run")
    elif resumes and request_status is not None:
        resume_reasons, main_sha = resume_errors(resumes[0], issue, request_status)
        reasons += [f"targets[0] {reason}" for reason in resume_reasons]
    if main_sha is not None and main_sha != current_sha:
        try:
            compared = GitHubClient().request("GET", f"/compare/{main_sha}...{current_sha}")
            if compared.get("status") != "ahead":
                raise CampaignValidationError([f"{main_sha} is not in the history of main at {current_sha}"])
            hyperloom_sha = read_original_hyperloom_sha(main_sha)
        except (ValueError, KeyError, TypeError) as error:
            reasons.append(f"the playbook at {main_sha} names no Hyperloom commit: {error}")
        except GitHubApiError as error:
            if error.code != 404:
                raise
            reasons.append(f"the playbook at {main_sha} does not exist: {error}")
    moved_main_sha = None if main_sha == current_sha else main_sha
    target_ranks = []
    for campaign_index, (campaign, branch_tip_sha) in enumerate(zip(campaigns, branch_tip_shas)):
        campaign_errors, ranks = campaign_validation_errors(
            campaign, root, issue, branch_tip_sha, moved_main_sha
        )
        if request_status is not None:
            campaign_errors += bind_request_target(campaign, request_status["targets"], ranks)
        reasons += [f"targets[{campaign_index}] {reason}" for reason in campaign_errors]
        if ranks is not None:
            target_ranks.append(ranks)
    if len(set(target_ranks)) > 1:
        reasons.append(
            f"targets sharing a pod need different GPU counts ({', '.join(str(count) for count in target_ranks)});"
            " group targets with the same GPU count in one pod"
        )
    pod_gpus = target_ranks[0] if target_ranks else 1
    pod_minutes = resolve_pod_minutes(inputs)
    budget = campaigns[0] if campaigns else {"deadline": None, "gpu_minutes": None}
    if budget["gpu_minutes"] is not None and os.environ["GITHUB_RUN_ATTEMPT"] != "1":
        reasons.append("a run given gpu_minutes cannot be re-run: its first attempt reserved them")
    if pod_minutes is not None and budget["gpu_minutes"] is not None:
        pod_minutes = min(pod_minutes, budget["gpu_minutes"] // pod_gpus)
    if pod_minutes is not None and budget["deadline"] is not None:
        until_deadline = progress.parse_time(budget["deadline"], "deadline") - datetime.now(timezone.utc)
        pod_minutes = min(pod_minutes, int(until_deadline.total_seconds() // 60))
    default_hours = None if pod_minutes is None else pod_minutes / 60
    hours = [
        default_hours if campaign["loop_hours"] is None else campaign["loop_hours"] for campaign in campaigns
    ]
    slot = loops = None
    if several and pod_minutes is not None:
        slot = shared_slot_minutes(pod_minutes, len(campaigns))
        loops = [loop_budget(slot, PREPARE_MINUTES * 60, hour) for hour in hours]
        shortest, after_loop = min(loops)
        if shortest < MIN_LOOP_MINUTES:
            reasons.append(
                f"timeout_minutes {pod_minutes} leaves each of the"
                f" {len(campaigns)} campaigns an estimated {shortest} minutes of loop, under the"
                f" {MIN_LOOP_MINUTES} a loop needs: a slot of {slot} minutes less"
                f" {PREPARE_MINUTES + DEADLINE_MARGIN_MINUTES + after_loop} kept for setup and checks"
            )
    elif pod_minutes is not None and pod_minutes < progress.MIN_POD_MINUTES:
        reasons.append(
            f"timeout_minutes {pod_minutes}, after the gpu_minutes and deadline caps, is under a"
            f" pod's {progress.MIN_POD_MINUTES} minutes for a {MIN_LOOP_MINUTES}-minute loop"
        )
    if reasons:
        raise CampaignValidationError(reasons)
    specs = []
    for campaign_index, (campaign, branch_tip_sha, loop_hours) in enumerate(
        zip(campaigns, branch_tip_shas, hours)
    ):
        spec = {
            "id": f"c{run}-{campaign_index}" if several else f"c{run}",
            "issue": issue,
            **campaign,
            "loop_hours": loop_hours,
        }
        if campaign["start_from"] is not None:
            spec["start_from"] = {"branch": campaign["start_from"], "sha": branch_tip_sha}
        else:
            del spec["start_from"]
        specs.append(spec)
    runtime = config["runtime"]
    env = {
        "MAIN_SHA": main_sha,
        "REPOSITORY": os.environ["GITHUB_REPOSITORY"],
        "TIMEOUT_MINUTES": str(pod_minutes - POD_AFTER_CAMPAIGN_MINUTES),
        "HYPERLOOM_SHA": hyperloom_sha,
        "CLAUDE_VERSION": runtime["claude_version"],
        "EFFORT": runtime["effort"],
        "POD_GPUS": str(pod_gpus),
    }
    if several:
        defaults = read_json_block(SAFE_CONFIG_PATH, RESOURCE_SECTION)["defaults_per_gpu"]
        env["MAX_JOBS"] = str(parse_cpu_count(inputs.get("cpu")) or defaults["cpu"] * pod_gpus)
    for campaign_index, spec in enumerate(specs):
        folder = output_dir / str(campaign_index) if several else output_dir
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "spec.json").write_text(json.dumps(spec) + "\n")
    (output_dir / "container.env").write_text("".join(f"{name}={value}\n" for name, value in env.items()))
    pod = {
        "main_sha": main_sha,
        "gpus": pod_gpus,
        "timeout_minutes": pod_minutes,
        "minimum_minutes": progress.min_pod_minutes(len(campaigns)),
        "deadline": budget["deadline"],
        "gpu_minutes": pod_gpus * pod_minutes,
    }
    if not several:
        return pod | {"campaign": specs[0]}
    schedule = [
        {"id": spec["id"], "slot_minutes": slot, "max_loop_minutes": loop}
        for spec, (loop, _) in zip(specs, loops)
    ]
    return pod | {"campaigns": specs, "schedule": schedule}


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


def extract_campaign_artifacts(archive, output_dir, max_bytes_per_campaign, campaign_count):
    extracted_files = []
    try:
        with zipfile.ZipFile(io.BytesIO(archive)) as packed:
            members = {member.filename: member for member in packed.infolist() if not member.is_dir()}
            for folder in ["", *(f"{campaign_index}/" for campaign_index in range(campaign_count))]:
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


def read_artifact_files(artifacts, name, max_bytes):
    """Return the files in the run's one unexpired artifact `name`, or None when the run has none."""
    matching = [
        item
        for item in artifacts
        if isinstance(item, dict) and not item.get("expired") and item.get("name") == name
    ]
    if not matching:
        return None
    (artifact,) = matching
    size = artifact.get("size_in_bytes")
    if type(artifact.get("id")) is not int or type(size) is not int or not 0 < size <= max_bytes:
        raise ValueError(f"{name} is not an artifact of at most {max_bytes} bytes")
    files, unpacked = {}, 0
    with zipfile.ZipFile(io.BytesIO(download_artifact(artifact["id"], max_bytes))) as archive:
        for member in archive.infolist():
            unpacked += member.file_size
            if unpacked > max_bytes:
                raise ValueError(f"{name} unpacks to more than {max_bytes} bytes")
            with archive.open(member) as file:
                files[member.filename] = file.read(max_bytes + 1)
    if sum(map(len, files.values())) > max_bytes:
        raise ValueError(f"{name} unpacks to more than {max_bytes} bytes")
    return files


def read_workload_record(run, attempt, artifacts, workspaces):
    try:
        files = read_artifact_files(artifacts, f"safe-workload-{attempt}", WORKLOAD_ARTIFACT_MAX_BYTES)
        if files is None or set(files) != {WORKLOAD_RECORD_FILENAME}:
            return {}
        text = files[WORKLOAD_RECORD_FILENAME]
        record = json.loads(text) if len(text) <= WORKLOAD_RECORD_MAX_BYTES else None
    except WORKLOAD_RECORD_ERRORS:
        return {}
    return check_workload_record(record, run, attempt, workspaces)


def read_checked_campaign(attempt, artifacts, targets):
    """Return the request's slugs of an attempt's checked campaigns in order and their GPU-minute share."""
    try:
        files = read_artifact_files(artifacts, f"campaign-input-{attempt}", CHECKED_CAMPAIGN_MAX_BYTES)
        if files is None or targets is None:
            return None, None
        count = len([name for name in files if re.fullmatch(r"[0-9]+/spec\.json", name)])
        names = ["spec.json"] if "spec.json" in files else [f"{index}/spec.json" for index in range(count)]
        specs = [json.loads(files[name]) for name in names]
        slugs = []
        for spec in specs:
            identity = progress.target_identity(
                spec["target"] | {"mode": spec["mode"], "backend": spec["backend"]}
            )
            (slug,) = [target["slug"] for target in targets if progress.target_identity(target) == identity]
            slugs.append(slug)
    except (*WORKLOAD_RECORD_ERRORS, re.error) as error:
        print(f"manager.py: attempt {attempt}: no checked campaign: {error}", file=sys.stderr)
        return None, None
    if not specs or len(set(slugs)) != len(slugs):
        return None, None
    return slugs, specs[0].get("gpu_minutes")


def read_checkpoint_indices(run, attempt, artifacts, slugs):
    """The indexes of the campaigns whose sealed checkpoints the attempt kept: those its listing names
    beside them, or the only one of a run titled before listings, `x1`."""
    if checkpoint.artifact_name(attempt) not in read_artifact_names(artifacts):
        return []
    try:
        files = read_artifact_files(
            artifacts, f"campaign-checkpoints-{attempt}", checkpoint.LISTING_MAX_BYTES
        )
        if files is None:
            title = CAMPAIGN_TITLE_PATTERN.fullmatch(run.get("display_title") or "")
            return [0] if title and title.group(3) == "1" else []
        indices = checkpoint.parse_listing(files[checkpoint.LISTING_FILE])
    except WORKLOAD_RECORD_ERRORS as error:
        print(f"manager.py: attempt {attempt}: no checkpoint listing: {error}", file=sys.stderr)
        return []
    return [index for index in indices if slugs is None or index < len(slugs)]


def read_artifact_names(artifacts):
    return {item.get("name") for item in artifacts if isinstance(item, dict) and not item.get("expired")}


def check_workload_record(record, run, attempt, workspaces):
    if not isinstance(record, dict) or set(record) - {"main_sha"} not in (
        WORKLOAD_RECORD_FIELDS,
        RESERVED_RECORD_FIELDS,
    ):
        return {}
    workload_id, workspace = record["workload_id"], record["workspace"]
    main_sha = record.get("main_sha", "0" * 40)
    if (
        record["run_id"] != str(run["id"])
        or type(record["attempt"]) is not int
        or record["attempt"] != attempt
        or record["workload_name"] != workload_name(run["id"], attempt)
        or not isinstance(workload_id, str)
        or not WORKLOAD_ID_PATTERN.fullmatch(workload_id)
        or not isinstance(workspace, str)
        or workspace not in workspaces
        or not all(is_positive_integer(record.get(name, 1)) for name in ("gpus", "timeout_minutes"))
        or not isinstance(main_sha, str)
        or not SHA_PATTERN.fullmatch(main_sha)
    ):
        return {}
    return {
        name: record[name]
        for name in record
        if name in ("workload_id", "workspace", "gpus", "timeout_minutes", "main_sha")
    }


def pod_usage(run, pods):
    latest = run.get("run_attempt") or 1
    longest = platform_pod_minutes()
    now = datetime.now(timezone.utc)
    used = 0
    ready = False
    for attempt, pod in pods.items():
        gpus = pod.get("gpus", UNRECORDED_POD_GPUS)
        reserved = gpus * pod.get("timeout_minutes", longest)
        jobs = fetch_paginated_items(f"/actions/runs/{run['id']}/attempts/{attempt}/jobs", "jobs")[0]
        provision = find_job_with_step(jobs, run_on_safe.CREATE_STEP_NAME, attempt)
        if provision is None or run_on_safe.CREATE_STEP_NAME not in run_on_safe.get_started_step_names(
            provision
        ):
            continue
        start = run_on_safe.find_steps(provision, run_on_safe.CREATE_STEP_NAME)[0]["started_at"]
        wait = find_job_with_step(jobs, run_on_safe.WAIT_STEP_NAME, attempt)
        if wait is not None and run_on_safe.step_succeeded(wait, run_on_safe.WAIT_STEP_NAME):
            ready = attempt == latest
            start = run_on_safe.find_steps(wait, run_on_safe.WAIT_STEP_NAME)[0]["completed_at"]
        if attempt == latest and run.get("status") != "completed":
            end = now
        else:
            end = max(
                parse_github_time(job["completed_at"])
                for job in jobs
                if job.get("run_attempt") == attempt and job.get("completed_at")
            )
        elapsed = max(end - parse_github_time(start), timedelta())
        used += min(reserved, gpus * math.ceil(elapsed.total_seconds() / 60))
    return used, ready


def find_job_with_step(jobs, step, attempt):
    """The attempt's job listing the step: `execute`, or `provision` and `wait` in runs before it had them."""
    for name in (run_on_safe.EXECUTE_JOB_NAME, run_on_safe.PROVISION_JOB_NAME, run_on_safe.WAIT_JOB_NAME):
        job = run_on_safe.find_attempt_job(jobs, name, attempt)
        if job is not None and run_on_safe.find_steps(job, step):
            return job
    return None


def parse_github_time(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def collect_run_record(run, output_dir, max_bytes_per_campaign, workspaces, targets, harvest=True):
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
        "gpu_minutes": None,
        "reserved_gpu_minutes": None,
        "slugs": None,
        "checkpoint_indices": [],
        "main_sha": None,
    }
    artifacts, listing_error = [], None
    try:
        artifacts = fetch_paginated_items(f"/actions/runs/{run['id']}/artifacts", "artifacts")[0]
    except (RuntimeError, OSError, ValueError, KeyError, TypeError) as error:
        listing_error = error
    pods = {
        number: read_workload_record(run, number, artifacts, workspaces) for number in range(1, attempt + 1)
    }
    record["main_sha"] = pods[attempt].get("main_sha")
    record["slugs"], gpu_minute_share = read_checked_campaign(attempt, artifacts, targets)
    campaign_count = campaign_count_from_title(run) if record["slugs"] is None else len(record["slugs"])
    record["checkpoint_indices"] = read_checkpoint_indices(run, attempt, artifacts, record["slugs"])
    if "timeout_minutes" in pods[attempt]:
        record["reserved_gpu_minutes"] = pods[attempt]["gpus"] * pods[attempt]["timeout_minutes"]
    else:
        record["reserved_gpu_minutes"] = gpu_minute_share
    ready = False
    if listing_error is None:
        try:
            record["gpu_minutes"], ready = pod_usage(run, pods)
        except (RunStateError, RuntimeError, OSError, ValueError, KeyError, TypeError, IndexError) as error:
            print(f"manager.py: run {run['id']}: GPU-minutes unknown: {error}", file=sys.stderr)
    if record["status"] in WAITING_JOB_STATUSES or (record["status"] != "completed" and not ready):
        record["status"] = "queued"
    if not harvest:
        return record
    record.update(pods[attempt])
    if record["status"] != "completed":
        return record
    try:
        if listing_error:
            raise listing_error
        name = f"campaign-{attempt}"
        matching_artifacts = [item for item in artifacts if item["name"] == name and not item.get("expired")]
        if not matching_artifacts:
            record["failed"] = "the run has no artifact"
            return record
        max_archive_bytes = max_bytes_per_campaign * campaign_count
        if matching_artifacts[0]["size_in_bytes"] > max_archive_bytes:
            raise ValueError(f"the artifact is larger than {max_archive_bytes} bytes")
        packed = download_artifact(matching_artifacts[0]["id"], max_archive_bytes)
        record["returned"] = extract_campaign_artifacts(
            packed, output_dir, max_bytes_per_campaign, campaign_count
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


def parse_open_run_ids(text):
    run_ids = json.loads(text)
    if not isinstance(run_ids, list) or not all(is_positive_integer(run_id) for run_id in run_ids):
        raise ValueError(f"--open-runs is {text!r}, not a JSON list of run ids")
    return [str(run_id) for run_id in run_ids]


def list_request_runs(since, issue, resume, open_run_ids):
    workflow_runs, incomplete_reason = list_campaign_runs({"created": f">={since}"})
    reasons = [f"{incomplete_reason} runs created since {since}"] if incomplete_reason else []
    listed = {str(run["id"]) for run in workflow_runs}
    workflow_runs += [
        get_github_json(f"/actions/runs/{run_id}") for run_id in open_run_ids if run_id not in listed
    ]
    request_runs = {
        str(run["id"]): run for run in workflow_runs if issue is None or issue_number_from_title(run) == issue
    }
    stale = set()
    if resume is not None:
        request_runs[resume["run_id"]], is_stale = fetch_bound_run(resume)
        if is_stale:
            stale.add(resume["run_id"])
    return list(request_runs.values()), reasons, stale


def read_request_status(issue, now):
    try:
        request = json.loads((Path(os.environ["RUNNER_TEMP"]) / REQUEST_FILE).read_text())
        if (
            not isinstance(request, dict)
            or type(request.get("issue")) is not int
            or request["issue"] != int(issue)
        ):
            raise ValueError(f"{REQUEST_FILE} is not issue #{issue}'s request")
        return progress.read_status(request, now)
    except (OSError, ValueError) as error:
        print(f"manager.py: request #{issue} is unconfigured: {error}", file=sys.stderr)
        return None


def build_campaign_index(config, output_dir, open_run_ids):
    result_policy = config["results"]
    workspaces = read_json_block(SAFE_CONFIG_PATH, RESOURCE_SECTION)["allowed_workspaces"]
    resume, running = read_wake_handoff(output_dir.parent / WAKE_HANDOFF_FILENAME)
    scope = resume["issue"] if resume is not None else running
    issue = None if scope is None else str(scope)
    now = datetime.now(timezone.utc)
    since = (now - timedelta(hours=result_policy["created_within_hours"])).strftime(progress.TIME_FORMAT)
    request_status = None if issue is None else read_request_status(issue, now)
    if request_status is not None:
        since = request_status["started"]
    workflow_runs, incomplete_reasons, stale = list_request_runs(since, issue, resume, open_run_ids)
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
                workspaces,
                None if request_status is None else request_status["targets"],
                harvest=run_id not in stale,
            )
    (output_dir / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    if issue is not None:
        snapshot = progress.calculate(request_status, index, issue, now)
        if request_status:
            count = max_targets_per_pod(request_status, snapshot["remaining_gpu_minutes"], now)
            snapshot["max_targets_per_pod"] = count
            snapshot["min_minutes_by_count"] = [progress.min_pod_minutes(n) for n in range(1, count + 1)]
        (output_dir / "progress.json").write_text(json.dumps(snapshot, indent=2, allow_nan=False) + "\n")
    return index


def validate_dispatches(batch, request, snapshot, now):
    """Reserve every selected slug and GPU minute once across the pass."""
    active = snapshot["active_slugs"]
    if snapshot["status"] != "active" or active is None:
        raise ValueError("Dispatch requires active progress with known assignments")
    unavailable = set(active + snapshot["insufficient_slugs"] + request.get("retired", []))
    rows = {t["slug"]: t for t in request["targets"]}
    remaining = snapshot["remaining_gpu_minutes"]
    selected = set()
    for inputs in batch:
        payload = json.loads(inputs["payload"])
        slugs = payload["targets"]
        if not isinstance(slugs, list) or not 1 <= len(slugs) <= snapshot["max_targets_per_pod"]:
            raise ValueError("Invalid pod group size")
        for slug in slugs:
            if slug not in rows or slug in unavailable or slug in selected:
                raise ValueError("Unknown or unavailable target")
            selected.add(slug)
        campaigns, errors = parse_campaign_inputs(inputs, request)
        if errors or not campaigns or ("resume" in payload and len(slugs) > 1):
            raise ValueError(errors or "Resume one target at a time")
        ranks = {rows[slug].get("gpus", 1) for slug in slugs}
        if len(ranks) != 1:
            raise ValueError("Shared targets need equal GPU ranks")
        minimum = progress.min_pod_minutes(len(slugs))
        window = resolve_pod_minutes(inputs)
        if request.get("deadline"):
            available = progress.parse_time(request["deadline"], "deadline") - now
            window = min(window, available.total_seconds() // 60)
        amount = payload.get("gpu_minutes")
        if remaining is not None:
            if not is_positive_integer(amount):
                raise ValueError("Allocate GPU minutes per pod")
            remaining -= amount
            window = min(window, amount // ranks.pop())
        elif amount is not None:
            raise ValueError("No GPU budget to allocate")
        if window < minimum:
            raise ValueError(f"Pod window too short for {len(slugs)} targets")
    if (remaining is not None and remaining < 0) or len(selected) > snapshot.get(
        "legacy_slots", len(selected)
    ):
        raise ValueError("Combined dispatch exceeds the request budget")


def check_plan():
    temp = Path(os.environ["RUNNER_TEMP"])
    now = datetime.now(timezone.utc)
    request = progress.read_status(json.loads((temp / "proposed/request.json").read_text()), now)
    if request["issue"] != int(os.environ["ISSUE"]):
        raise ValueError("Wrong request")
    if not os.environ.get("CAMPAIGN"):
        if not os.environ.get("REQUEST_RUN") and (
            "experiments" in request
            or "baseline_sha" not in request
            or any("gpus" not in row for row in request["targets"])
        ):
            raise ValueError("Record baseline and ranks for all targets, with only user limits")
        return
    snapshot = json.loads((temp / "campaign-progress/progress.json").read_text())
    previous = snapshot["request"]
    prior = previous.pop("retired", [])
    fixed = {k: v for k, v in request.items() if k != "retired"}
    if previous != fixed or not set(prior).issubset(request.get("retired", [])):
        raise ValueError("Accepted parameters and retired targets are immutable")
    items = json.loads(Path(os.environ["AGENT_OUTPUT"]).read_text())["items"]
    batch = [item["inputs"] for item in items if item["type"] == "dispatch_workflow"]
    if batch:
        validate_dispatches(batch, request, snapshot, now)


def main(argv):
    parser = argparse.ArgumentParser(
        description="Check a run's campaigns or collect what campaign runs returned."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, aliases in (("check", []), ("collect-results", ["results"])):
        command = commands.add_parser(name, aliases=aliases)
        command.add_argument("--playbook", required=True)
        command.add_argument("--out", required=True)
        if name == "collect-results":
            command.add_argument("--open-runs", default="[]")
    commands.add_parser("check-plan")
    args = parser.parse_args(argv)
    if args.command == "check-plan":
        check_plan()
        return 0
    config = read_json_block(args.playbook, TASK_CONFIG_SECTION)
    if args.command in ("collect-results", "results"):
        build_campaign_index(config, Path(args.out), parse_open_run_ids(args.open_runs))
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
    except (
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
        ImportError,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"manager.py: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(2)
