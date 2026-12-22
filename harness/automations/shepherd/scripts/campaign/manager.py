import argparse
import functools
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import urllib.parse
import zipfile
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import problem_forge
from campaign import checkpoint, progress
from campaign.pod.result import CAMPAIGN_ARTIFACT_FILES, LIVE_PHASES, TIME_PAUSES
from campaign.runtime.campaign_io import SHA_PATTERN, read_target_schema
from campaign.runtime.campaign_io import read_git as run_git
from github import run_on_safe
from github.api import (
    GitHubApiError,
    GitHubClient,
    fetch_items_created,
    fetch_paginated_items,
    get_github_json,
)
from github.run_on_safe import (
    CAMPAIGN_TITLE_PATTERN,
    RUN_ID_PATTERN,
    WORKFLOW,
    RunStateError,
    campaign_count_from_title,
    is_strict_integer,
    issue_number_from_title,
)
from safe import config as safe_config
from safe.config import read_json_block, workload_name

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
RESUME_FIELDS = {"run_id", "attempt", "index"}
TEXT_INPUTS = ("task", "issue", "workspace", "payload")
WORKFLOW_INPUT_FIELDS = {*TEXT_INPUTS, *safe_config.RESOURCE_FIELDS, "request_run_id"}
SLUG_PAYLOAD_FIELDS = ("targets", "resume", "gpu_minutes", "model", "validated_candidate")
LOOP_FIELDS = ("stage", "ended", "failure", "loop_started", "loop_exit_code")
CANDIDATE_FIELDS = ("candidate", "start", "head")
DEFAULT_MODEL = "claude-opus-5-5"
MODEL_PATTERN = progress.MODEL_PATTERN
RAW_ACCEPT = "application/vnd.github.raw+json"
TASK_CONFIG_SECTION = "Task configuration"
WAKE_HANDOFF_FILENAME = "shepherd-wake.json"
# A pod whose record has no GPU count or lifetime is counted as a full node for SaFE's longest lifetime.
UNRECORDED_POD_GPUS = 8


class CampaignValidationError(ValueError):
    pass


def list_campaign_runs(query):
    try:
        runs = fetch_items_created(
            f"/actions/workflows/{WORKFLOW}/runs", "workflow_runs", parse_github_time(query["created"][2:])
        )
        repository = os.environ["GITHUB_REPOSITORY"]
        return [run for run in runs if run_on_safe.is_main_dispatch(run, repository)], None
    except RuntimeError as error:
        return [], str(error)


def parse_campaign_inputs(inputs, request):
    reasons = [
        f"has the input {name!r}, which is not a run's"
        for name in sorted(set(inputs) - WORKFLOW_INPUT_FIELDS)
    ]
    for name in TEXT_INPUTS:
        if not isinstance(inputs.get(name), str):
            reasons.append(f"input {name!r} is not a string")
    run_id = inputs.get("request_run_id")
    if run_id not in (None, "") and not progress.is_text(run_id, RUN_ID_PATTERN):
        reasons.append(f"input 'request_run_id' {run_id!r} is not a run id")
    if inputs.get("task") != TASK_ID and isinstance(inputs.get("task"), str):
        reasons.append(f"task {inputs['task']!r} is not {TASK_ID}")
    try:
        payload = json.loads(inputs["payload"]) if isinstance(inputs.get("payload"), str) else None
    except ValueError:
        payload = None
    if not isinstance(payload, dict):
        return [], reasons + ["payload is not a JSON object"]
    slugs = payload.get("targets")
    if not isinstance(slugs, list) or not slugs or not all(isinstance(slug, str) for slug in slugs):
        return [], reasons + ["targets must be a non-empty list of slugs"]
    if request is None:
        return [], reasons + ["no request for these targets"]
    for name in sorted(set(payload) - set(SLUG_PAYLOAD_FIELDS)):
        reasons.append(f"payload has {name!r}, which is not one of {', '.join(SLUG_PAYLOAD_FIELDS)}")
    if len(set(slugs)) != len(slugs):
        reasons.append("targets names a target twice")
    if "problem_set" in request and "model" not in request:  # no one wrote it, so it takes no default
        reasons.append("a problem set's request names no model")
    model = payload.get("model", request.get("model", DEFAULT_MODEL))
    if not progress.is_text(model, MODEL_PATTERN):
        reasons.append(f"model {model!r} is not a name")
    resume = payload.get("resume")
    if resume is not None:
        if len(slugs) != 1:
            reasons.append("a resume must be the only target of its run")
        if not (
            isinstance(resume, dict)
            and set(resume) == RESUME_FIELDS
            and progress.is_whole_number(resume["run_id"], 1)
            and progress.is_whole_number(resume["attempt"], 1)
            and progress.is_whole_number(resume["index"], 0)
        ):
            reasons.append("resume requires a run_id, attempt and zero-based index")
    validated = payload.get("validated_candidate")
    if validated is not None and (not resume or not progress.is_text(validated, SHA_PATTERN)):
        reasons.append("Only a resume can reuse a validated candidate")
    amount = payload.get("gpu_minutes")
    if "gpu_minutes" in request:
        if not progress.is_whole_number(amount, 1) or amount > request["gpu_minutes"]:
            reasons.append(f"gpu_minutes {amount!r} is not a positive whole number within the request budget")
    elif amount is not None:
        reasons.append("No GPU budget to allocate")
    rows = {row["slug"]: row for row in request["targets"] if row["slug"] not in request.get("retired", [])}
    for slug in slugs:
        if slug not in rows:
            reasons.append(f"targets names {slug!r}, which is not an unretired target")
    if reasons:
        return [], reasons
    campaigns = []
    for slug in slugs:
        row = rows[slug]
        campaigns.append(
            {
                "slug": slug,
                "target": {name: row[name] for name in ("schema", "points", "draft") if name in row},
                "mode": row["mode"],
                "backend": row["backend"],
                "repeat_benchmark": row.get("repeat_benchmark", False),
                "gpus": row.get("gpus"),
                "model": model,
                "resume": resume,
                **({"validated_candidate": validated} if validated else {}),
                "gpu_minutes": amount,
                "goal": request["goal"],
                "deadline": request.get("deadline"),
                "loop_hours": request.get("loop_hours"),
                "max_rounds": request.get("max_rounds", 0),
                "roofline_target": float(request.get("roofline_target", 0)),
            }
        )
    return campaigns, []


def resources():
    return read_json_block(SAFE_CONFIG_PATH, safe_config.SECTION)


def campaign_resources(inputs, ranks):
    try:
        return safe_config.resolve_resource_sizes(inputs, resources(), ranks)
    except safe_config.ResourceRequestError as error:
        raise CampaignValidationError([str(error)]) from error


def pod_window(minutes, limits, ranks, now):
    if limits.get("deadline"):
        left = progress.parse_time(limits["deadline"], "deadline") - now
        minutes = min(minutes, int(left.total_seconds() // 60))
    if limits.get("gpu_minutes") is not None:
        minutes = min(minutes, limits["gpu_minutes"] // ranks)
    return minutes


def max_targets_per_pod(request, remaining_gpu_minutes, now):
    retired = request.get("retired", [])
    ranks = min((row.get("gpus", 1) for row in request["targets"] if row["slug"] not in retired), default=1)
    limits = {"deadline": request.get("deadline"), "gpu_minutes": remaining_gpu_minutes}
    minutes = pod_window(resources()["timeout_minutes"], limits, ranks, now)
    return min(request.get("campaigns_per_gpu", 1), progress.max_campaigns_in_pod(minutes))


def read_previous_pod_record(run, attempt):
    path = Path(os.environ["RUNNER_TEMP"]) / PREVIOUS_POD_FOLDER / WORKLOAD_RECORD_FILENAME
    try:
        text = path.read_bytes()
        record = json.loads(text) if len(text) <= WORKLOAD_RECORD_MAX_BYTES else None
    except (OSError, ValueError):
        return {}
    return check_workload_record(record, run, attempt, resources()["allowed_workspaces"])


def read_original_hyperloom_sha(main_sha):
    """Only baselines predating the in-tree engine pin an external KernelForge."""
    contents_path = f"/contents/{urllib.parse.quote(PLAYBOOK_REPOSITORY_PATH)}?ref={main_sha}"
    page = GitHubClient().request("GET", contents_path, accept=RAW_ACCEPT, decode=False)
    runtime = safe_config.parse_json_block(page.decode(), TASK_CONFIG_SECTION)["runtime"]
    if isinstance(runtime, dict) and "hyperloom_sha" not in runtime:
        return None
    hyperloom_sha = runtime["hyperloom_sha"]
    if not progress.is_text(hyperloom_sha, SHA_PATTERN):
        raise ValueError(f"runtime.hyperloom_sha {hyperloom_sha!r} is not a commit")
    return hyperloom_sha


def campaign_attempt(run):
    """A rejected re-run never replaced the last attempt's results or checkpoint."""
    while run.get("status") == "completed" and run.get("run_attempt", 1) > 1:
        if run.get("conclusion") not in ("failure", "cancelled"):
            break
        attempt = run["run_attempt"]
        path = f"/actions/runs/{run['id']}/attempts"
        jobs, total, _ = fetch_paginated_items(f"{path}/{attempt}/jobs", "jobs")
        if total is not None and len(jobs) != total:
            break
        if not run_on_safe.rejected_before_launch(jobs, attempt):
            break
        previous = get_github_json(f"{path}/{attempt - 1}")
        expected = (run["id"], attempt - 1, "completed")
        if (previous["id"], previous["run_attempt"], previous["status"]) != expected:
            raise RunStateError(f"Invalid prior attempt for run {run['id']}")
        run = previous
    return run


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
        if resume["attempt"] != campaign_attempt(run)["run_attempt"]:
            return [f"resume {resume} is not the latest attempt of run {resume['run_id']}"], None
        record = read_previous_pod_record(run, resume["attempt"])
        if not record:
            return [
                f"resume: {PREVIOUS_POD_FOLDER}/{WORKLOAD_RECORD_FILENAME} is not the pod record of"
                f" run {resume['run_id']} attempt {resume['attempt']}"
            ], None
        main_sha = record.get("main_sha", run.get("head_sha"))
        if not progress.is_text(main_sha, SHA_PATTERN):
            return [f"resume: run {resume['run_id']} records no revision of main"], None
        if main_sha != request_status.get("baseline_sha", main_sha):
            return ["resume: the checkpoint belongs to a different baseline"], None
        listing = Path(os.environ["RUNNER_TEMP"]) / PREVIOUS_CHECKPOINTS_FOLDER / checkpoint.LISTING_FILE
        title = CAMPAIGN_TITLE_PATTERN.fullmatch(run.get("display_title") or "")
        legacy_count = int(title.group(3)) if title and title.group(3) else None
        checkpoint.check_saved(client, resume, legacy_count, listing)
    except (ValueError, RunStateError) as error:
        return [f"resume: {error}"], None
    except GitHubApiError as error:
        if error.code != 404:
            raise
        return [f"resume: {error}"], None
    return [], main_sha


def campaign_validation_errors(item, root, moved_main_sha):
    target = item["target"]
    if moved_main_sha:
        root = root / "shepherd-baseline"
        if run_git(root, "rev-parse", "HEAD").strip() != moved_main_sha:
            return ["the contract checkout does not match the accepted baseline"], None
    path = target["draft"]["from"] if "draft" in target else target["schema"]
    source = subprocess.run(["git", "-C", str(root), "show", f"HEAD:{path}"], capture_output=True)
    if source.returncode:
        where = f"main at {(moved_main_sha or 'HEAD')[:9]}"
        return [f"schema {path!r} is not a schema file on {where}"], None
    text = source.stdout
    if "draft" in target:
        main_contracts(root)  # the baseline's contracts, before the draft is made with them
        try:
            text = read_target_schema(target, lambda _: source.stdout.decode()).encode()
        except (ValueError, KeyError, TypeError) as error:
            return [f"the draft of {target['schema']}: {str(error).splitlines()[0]}"], None
    expected = "reoptimize" if json.loads(text)["kernel"]["sources"] else "new"
    if item["mode"] != expected:
        return [f"{target['schema']} requires mode {expected}"], None
    return schema_validation_errors(root, target["schema"], text, target["points"])


@functools.cache
def main_contracts(root):
    sys.path.insert(1, str(root))
    sys.path.insert(2, str(root / "harness/scripts"))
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
        from forge_task.schema import SchemaError, Workload, scored_case_ids

        workloads = tuple(Workload(axes=workload["axes"]) for workload in json.loads(data)["workloads"])
        try:
            scored_case_ids(workloads, points)
        except SchemaError as error:
            reasons.append(str(error))
    if not is_strict_integer(ranks) or ranks < 1:
        reasons.append(f"schema {schema_path!r} runs on {ranks!r} GPUs, not a whole number of at least 1")
        ranks = None
    return reasons, ranks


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
    if (
        request_status and "problem_set" in request_status
    ):  # its words were read once: they must still ask for it
        still = problem_forge.asked(request.get("title") or "", request.get("body") or "")
        if not still["asked"]:
            reasons.append(f"issue #{issue} no longer asks for its problems' campaigns: {still['why']}")
    if reasons:
        raise CampaignValidationError(reasons)
    if len(campaigns) > request_status.get("campaigns_per_gpu", 1):
        reasons.append(
            f"the request's campaigns_per_gpu allows {request_status.get('campaigns_per_gpu', 1)} targets"
            f" in one pod, not {len(campaigns)}"
        )
    current_sha = run_git(root, "rev-parse", "HEAD").strip()
    main_sha = request_status.get("baseline_sha", current_sha)
    hyperloom_sha = None
    if campaigns[0]["resume"] is not None:
        resume_reasons, main_sha = resume_errors(campaigns[0]["resume"], issue, request_status)
        if resume_reasons:
            raise CampaignValidationError(resume_reasons)
    if main_sha != current_sha:
        compared = GitHubClient().request("GET", f"/compare/{main_sha}...{current_sha}")
        if compared.get("status") != "ahead":
            raise CampaignValidationError([f"{main_sha} is not in the history of main at {current_sha}"])
        try:
            hyperloom_sha = read_original_hyperloom_sha(main_sha)
        except (ValueError, KeyError, TypeError) as error:
            raise CampaignValidationError([f"invalid runtime at {main_sha}: {error}"]) from error
        except GitHubApiError as error:
            if error.code != 404:
                raise
            raise CampaignValidationError([f"the playbook at {main_sha} does not exist: {error}"]) from error
    moved_main_sha = None if main_sha == current_sha else main_sha
    target_ranks = set()
    for campaign_index, campaign in enumerate(campaigns):
        campaign_errors, ranks = campaign_validation_errors(campaign, root, moved_main_sha)
        declared = campaign.pop("gpus")
        if ranks is not None and declared is not None and ranks != declared:
            campaign_errors.append(f"runs on {ranks} GPUs, not the declared {declared}")
        reasons += [f"targets[{campaign_index}] {reason}" for reason in campaign_errors]
        if ranks is not None:
            target_ranks.add(ranks)
    if len(target_ranks) > 1:
        reasons.append("targets sharing a pod need the same GPU count")
    if reasons:
        raise CampaignValidationError(reasons)
    (pod_gpus,) = target_ranks
    sizes = campaign_resources(inputs, pod_gpus)
    budget = campaigns[0]
    limited = budget["gpu_minutes"] is not None or budget["max_rounds"]
    if limited and os.environ["GITHUB_RUN_ATTEMPT"] != "1":
        reasons.append("a run with GPU or round limits cannot be re-run: resume its saved progress")
    minimum = progress.min_pod_minutes(len(campaigns))
    pod_minutes = pod_window(sizes["timeout_minutes"], budget, pod_gpus, datetime.now(timezone.utc))
    if pod_minutes < minimum:
        reasons.append(f"timeout_minutes {pod_minutes} is under the {minimum} needed for this pod")
    if reasons:
        raise CampaignValidationError(reasons)
    runtime = config["runtime"]
    env = {
        "MAIN_SHA": main_sha,
        "REPOSITORY": os.environ["GITHUB_REPOSITORY"],
        "TIMEOUT_MINUTES": str(pod_minutes - progress.POD_AFTER_CAMPAIGN_MINUTES),
        "CLAUDE_VERSION": runtime["claude_version"],
        "EFFORT": runtime["effort"],
        "POD_GPUS": str(pod_gpus),
    }
    if hyperloom_sha:
        env["HYPERLOOM_SHA"] = hyperloom_sha
    if several:
        env["MAX_JOBS"] = str(sizes["cpu"])
        env["POD_BACKENDS"] = ",".join(sorted({campaign["backend"] for campaign in campaigns}))
    for campaign_index, spec in enumerate(campaigns):
        spec["id"] = f"c{run}-{campaign_index}" if several else f"c{run}"
        spec["issue"] = issue
        spec["loop_hours"] = spec["loop_hours"] or pod_minutes / 60
        folder = output_dir / str(campaign_index) if several else output_dir
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "spec.json").write_text(json.dumps(spec) + "\n")
    (output_dir / "container.env").write_text("".join(f"{name}={value}\n" for name, value in env.items()))
    pod = {
        "main_sha": main_sha,
        "gpus": pod_gpus,
        "timeout_minutes": pod_minutes,
        "minimum_minutes": minimum,
        "deadline": budget["deadline"],
        "gpu_minutes": pod_gpus * pod_minutes,
    }
    return pod | ({"campaigns": campaigns} if several else {"campaign": campaigns[0]})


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


def campaign_files(count):
    for index in range(count):
        prefix = f"{index}/" if count > 1 else ""
        yield {name: prefix + name for name in CAMPAIGN_ARTIFACT_FILES}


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
            if member.is_dir():
                continue
            if member.filename in files:
                raise ValueError(f"{name} repeats {member.filename}")
            unpacked += member.file_size
            if unpacked > max_bytes:
                raise ValueError(f"{name} unpacks to more than {max_bytes} bytes")
            with archive.open(member) as file:
                files[member.filename] = file.read(max_bytes + 1)
    if sum(map(len, files.values())) > max_bytes:
        raise ValueError(f"{name} unpacks to more than {max_bytes} bytes")
    return files


def read_workload_record(run, attempt, artifacts, workspaces):
    pod = {}
    try:
        files = read_artifact_files(artifacts, f"safe-workload-{attempt}", WORKLOAD_ARTIFACT_MAX_BYTES)
        if files is None or set(files) != {WORKLOAD_RECORD_FILENAME}:
            return {}
        text = files[WORKLOAD_RECORD_FILENAME]
        record = json.loads(text) if len(text) <= WORKLOAD_RECORD_MAX_BYTES else None
        pod = check_workload_record(record, run, attempt, workspaces)
        allocation = read_artifact_files(artifacts, f"safe-allocation-{attempt}", WORKLOAD_ARTIFACT_MAX_BYTES)
        if pod and allocation:
            data = json.loads(allocation["allocation.json"])
            if data["workload_id"] == pod["workload_id"]:
                pod["allocated_at"] = data["start"]
    except WORKLOAD_RECORD_ERRORS:
        pass
    return pod


def read_checked_campaign(record, artifacts, targets):
    """Bind each checked spec, in pod order, to its accepted target."""
    attempt = record["attempt"]
    try:
        files = read_artifact_files(artifacts, f"campaign-input-{attempt}", CHECKED_CAMPAIGN_MAX_BYTES)
        if not files:
            return [], None
        count = sum(name.endswith("/spec.json") for name in files)
        names = ["spec.json"] if "spec.json" in files else [f"{i}/spec.json" for i in range(count)]
        specs = [json.loads(files[name]) for name in names]
        if not specs or any(str(spec["issue"]) != record["issue"] for spec in specs):
            raise ValueError("missing or mismatched campaign input")
        rows = [dict(s["target"], mode=s["mode"], backend=s["backend"]) for s in specs]
        if targets is None:
            title = CAMPAIGN_TITLE_PATTERN.fullmatch(record["title"])
            ranks = re.search(rb"^POD_GPUS=(\d+)$", files.get("container.env", b""), re.M)
            if not title or not ranks or len(rows) != int(title[3] or 0):
                return [], None
            for i, row in enumerate(rows):
                row.update(slug=title[2] if not i else f"{title[2]}-{i}", gpus=int(ranks[1]))
        else:
            accepted = {progress.target_identity(t): t for t in targets}
            rows = [accepted[progress.target_identity(row)] for row in rows]
            if any(s.get("slug", t["slug"]) != t["slug"] for s, t in zip(specs, rows)):
                raise ValueError("checked slug and target disagree")
        if len({row["slug"] for row in rows}) != len(rows):
            raise ValueError("duplicate checked campaign")
        return rows, specs[0].get("gpu_minutes")
    except WORKLOAD_RECORD_ERRORS as error:
        print(f"manager.py: attempt {attempt}: no checked campaign: {error}", file=sys.stderr)
        return [], None


def read_checkpoint_indices(run, attempt, artifacts, slugs, cached=None):
    """The indexes of the campaigns whose sealed checkpoints the attempt kept: those its listing names
    beside them, or the only one of a run titled before listings, `x1`."""
    names = read_artifact_names(artifacts)
    listing = f"campaign-checkpoints-{attempt}"
    if checkpoint.artifact_name(attempt) not in names:
        return []
    if cached and listing in names:
        return cached
    try:
        files = read_artifact_files(artifacts, listing, checkpoint.LISTING_MAX_BYTES)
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
        or not progress.is_text(workload_id, safe_config.WORKLOAD_ID_PATTERN)
        or not isinstance(workspace, str)
        or workspace not in workspaces
        or not all(progress.is_whole_number(record.get(name, 1), 1) for name in ("gpus", "timeout_minutes"))
        or not progress.is_text(main_sha, SHA_PATTERN)
    ):
        return {}
    return {
        name: record[name]
        for name in record
        if name in ("workload_id", "workspace", "gpus", "timeout_minutes", "main_sha")
    }


def pod_usage(run, pods, slugs, artifacts=()):
    """Record each attempt's resource state and return the total GPU minutes charged."""
    latest = run.get("run_attempt") or 1
    longest = resources()["timeout_minutes"]
    now = datetime.now(timezone.utc)
    used = 0
    for attempt, pod in pods.items():
        gpus = pod.get("gpus", UNRECORDED_POD_GPUS)
        reserved = gpus * pod.get("timeout_minutes", longest)
        jobs = fetch_paginated_items(f"/actions/runs/{run['id']}/attempts/{attempt}/jobs", "jobs")[0]
        steps = run_on_safe.pod_steps(jobs, attempt)
        create = steps.get(run_on_safe.CREATE_STEP_NAME, {})
        wait = steps.get(run_on_safe.WAIT_STEP_NAME, {})
        execute = steps.get(run_on_safe.EXECUTE_STEP_NAME, {})
        release = steps.get(run_on_safe.DELETE_STEP_NAME, {})
        active = attempt == latest and run.get("status") != "completed"
        ready = wait.get("conclusion") == "success"
        pods[attempt] = pod | {"release": release.get("conclusion"), "pod_ready": ready}
        if execute.get("conclusion") == "skipped" or (not execute and wait.get("conclusion") == "failure"):
            pods[attempt]["execution_skipped"] = True
        executing = execute.get("status") == "in_progress" and not release.get("conclusion")
        if active and ready and executing and slugs:
            names = read_artifact_names(artifacts)
            for index, slug in enumerate(slugs):
                for phase in LIVE_PHASES:
                    if f"campaign-phase-{attempt}-{index}-{phase}" in names:
                        pods[attempt]["active_target"] = {"slug": slug, "phase": phase}
        # A cancelled creation can have reached SaFE before Actions received the reply.
        submitted = create.get("conclusion") in ("success", "cancelled", "failure")
        if not (pod.get("workload_id") or ready or submitted):
            continue
        if "allocated_at" in pod and pod["allocated_at"] is None and not ready:
            continue
        released = release.get("conclusion") == "success"
        if not active and not released:
            used += reserved
            continue
        # Charge unknown starts conservatively from submission only on settlement.
        start = pod.get("allocated_at") or (create.get("started_at") if released else None)
        if ready:
            start = start or wait["completed_at"]
        if not start:
            used += reserved if released else 0
            continue
        end = parse_github_time(release["completed_at"]) if released else now
        elapsed = max(end - parse_github_time(start), timedelta())
        used += min(reserved, gpus * math.ceil(elapsed.total_seconds() / 60))
    return used


def parse_github_time(value):
    value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return value.replace(tzinfo=value.tzinfo or timezone.utc)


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
    }
    try:
        artifacts = fetch_paginated_items(f"/actions/runs/{run['id']}/artifacts", "artifacts")[0]
    except WORKLOAD_RECORD_ERRORS as error:
        return record | {"slugs": None, "failed": f"{type(error).__name__}: {error}"[:1000]}
    pods = {
        number: read_workload_record(run, number, artifacts, workspaces) for number in range(1, attempt + 1)
    }
    current = pods[attempt]
    record["main_sha"] = current.get("main_sha", run.get("head_sha"))
    rows, gpu_minute_share = read_checked_campaign(record, artifacts, targets)
    record["slugs"] = [row["slug"] for row in rows] or None
    if rows and targets is None:
        record["legacy_targets"] = rows
    if rows and "gpus" in rows[0]:
        ranks = current.setdefault("gpus", rows[0]["gpus"])
        if progress.is_whole_number(gpu_minute_share, 1):
            ceiling = min(resources()["timeout_minutes"], gpu_minute_share // ranks)
            current.setdefault("timeout_minutes", ceiling)
    campaign_count = len(rows) or campaign_count_from_title(run)
    record["checkpoint_indices"] = read_checkpoint_indices(run, attempt, artifacts, record["slugs"])
    record["reserved_gpu_minutes"] = (
        current["gpus"] * current["timeout_minutes"] if "timeout_minutes" in current else gpu_minute_share
    )
    try:
        record["gpu_minutes"] = pod_usage(run, pods, record["slugs"], artifacts)
    except (IndexError, *WORKLOAD_RECORD_ERRORS) as error:
        print(f"manager.py: run {run['id']}: GPU-minutes unknown: {error}", file=sys.stderr)
    current = pods.pop(attempt)
    if record["status"] != "completed":
        record["status"] = "in_progress" if current.get("pod_ready") else "queued"
        if current.get("release") == "success":
            record["reserved_gpu_minutes"] = record["gpu_minutes"]
    if not harvest:
        return record
    record.update(current)
    if pods:
        record["previous_attempts"] = pods
    if record["status"] != "completed":
        return record
    try:
        files = read_artifact_files(artifacts, f"campaign-{attempt}", max_bytes_per_campaign * campaign_count)
        if files is None:
            record["failed"] = "the run has no artifact"
            return record
        record["results"] = {}
        for index, group in enumerate(campaign_files(campaign_count)):
            names = [name for name in group.values() if name in files]
            if sum(len(files[name]) for name in names) > max_bytes_per_campaign:
                record["failed"] = f"campaign {index} exceeds {max_bytes_per_campaign} bytes"
                continue
            for name in names:
                path = output_dir / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(files[name])
                record["returned"].append(name)
            if not record["slugs"] or group["result.json"] not in files:
                continue
            try:
                data = json.loads(files[group["result.json"]])
            except ValueError:
                continue
            if not isinstance(data, dict):
                continue
            # Full measurements and logs live beside the patch. The index needs only scheduling facts.
            evidence = {key: data.get(key) for key in LOOP_FIELDS}
            if isinstance(data.get("loop"), dict):
                evidence["iteration"] = data["loop"].get("iteration")
            validation = data.get("validation")
            if files.get(group["changes.patch"]) and isinstance(validation, dict):
                evidence.update({key: data.get(key) for key in CANDIDATE_FIELDS})
                evidence["validation"] = {
                    key: validation.get(key) for key in ("base", "head", "problems", "scored")
                }
            record["results"][record["slugs"][index]] = evidence
    except WORKLOAD_RECORD_ERRORS as error:
        record["failed"] = f"{type(error).__name__}: {error}"[:1000]
    return record


def read_wake_handoff(path):
    if not path.exists():
        return None, None
    handoff = json.loads(path.read_text())
    if isinstance(handoff, dict) and set(handoff) == {"resume", "running"}:
        resume, running = handoff["resume"], handoff["running"]
        if resume is None and (running is None or progress.is_whole_number(running, 1)):
            return None, running
        if (
            running is None
            and isinstance(resume, dict)
            and set(resume) == {"issue", "run_id", "attempt"}
            and progress.is_whole_number(resume["issue"], 1)
            and progress.is_text(resume["run_id"], RUN_ID_PATTERN)
            and progress.is_whole_number(resume["attempt"], 1)
        ):
            return resume, None
    raise ValueError(f"{path} is not a wake handoff: {{resume, running}}")


def parse_open_run_ids(text):
    run_ids = json.loads(text)
    if not isinstance(run_ids, list) or not all(progress.is_whole_number(run_id, 1) for run_id in run_ids):
        raise ValueError(f"--open-runs is {text!r}, not a JSON list of run ids")
    return [str(run_id) for run_id in run_ids]


def list_request_runs(since, issue, resume, open_run_ids):
    workflow_runs, incomplete_reason = list_campaign_runs({"created": f">={since}"})
    reasons = [f"{incomplete_reason} runs created since {since}"] if incomplete_reason else []
    request_runs = {
        str(run["id"]): run for run in workflow_runs if issue is None or issue_number_from_title(run) == issue
    }
    # A wake may have queued behind a rerun. Harvest the verified current attempt once.
    if resume is not None:
        run_id = resume["run_id"]
        request_runs[run_id] = run_on_safe.fetch_request_run(
            GitHubClient(), run_id, issue, minimum_attempt=resume["attempt"]
        )
    for run_id in open_run_ids:
        if run_id not in request_runs:
            request_runs[run_id] = run_on_safe.fetch_request_run(GitHubClient(), run_id, issue)
    return request_runs.values(), reasons


def read_request_status(issue, now):
    try:
        path = Path(os.environ["RUNNER_TEMP"]) / REQUEST_FILE
        request = progress.read_status(json.loads(path.read_text()), now)
        if request["issue"] != int(issue):
            raise ValueError(f"{REQUEST_FILE} is not issue #{issue}'s request")
        return request
    except (OSError, ValueError) as error:
        print(f"manager.py: request #{issue} is unconfigured: {error}", file=sys.stderr)
        return None


def legacy_request(issue, campaigns, now):
    """Adopt the old request once, binding its ordered targets to checked dispatches."""

    def key(row):
        return row["schema"], progress.point_set(row.get("points"))

    rows = {}
    for record in campaigns.values():
        for row in record.pop("legacy_targets", []):
            if rows.setdefault(key(row), row) != row:
                raise ValueError("conflicting legacy dispatches")
    if not rows or any(not record["slugs"] for record in campaigns.values()):
        raise ValueError("missing checked legacy inputs")
    path = f"/contents/{issue}.md?ref=memory/shepherd"
    page = GitHubClient().request("GET", path, accept=RAW_ACCEPT, decode=False).decode()
    gate = safe_config.parse_json_block(page, "Gate")
    budget = gate["budget"]
    if "campaigns" in budget:
        budget["experiments"] = budget.pop("campaigns")
    goal = "\n".join(re.findall(r"^> ?(.*)$", page.partition("\n## Gate\n")[0], re.M))
    first = min(campaigns.values(), key=lambda record: record["created"])
    targets = [rows[key(t)] for t in gate["targets"]]
    if len(rows) != len(targets):
        raise ValueError("legacy request and dispatches disagree")
    request = dict(
        budget,
        issue=int(issue),
        started=first["created"],
        baseline_sha=first["main_sha"],
        goal=goal,
        targets=targets,
    )
    return progress.read_status(request, now)


def previous_campaigns(folder, request):
    # Only the collector's pre-agent artifact can supply settled usage, never the agent's notes.
    if not request or folder.is_symlink() or (folder / "index.json").is_symlink():
        return {}
    try:
        prior = json.loads((folder / "index.json").read_text())
        if any(prior.get(key) != request.get(key) for key in ("issue", "started", "baseline_sha", "targets")):
            return {}
        return prior["campaigns"]
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {}


def has_cached_files(folder, record):
    allowed = {name for group in campaign_files(len(record["slugs"])) for name in group.values()}
    if folder.is_symlink() or not set(record["returned"]) <= allowed:
        return False
    for name in record["returned"]:
        path = folder / name
        if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
            return False
    return True


def build_campaign_index(config, output_dir, open_run_ids):
    result_policy = config["results"]
    workspaces = resources()["allowed_workspaces"]
    resume, running = read_wake_handoff(output_dir.parent / WAKE_HANDOFF_FILENAME)
    scope = resume["issue"] if resume is not None else running
    issue = None if scope is None else str(scope)
    now = datetime.now(timezone.utc)
    since = (now - timedelta(hours=result_policy["created_within_hours"])).strftime(progress.TIME_FORMAT)
    runner = Path(os.environ.get("RUNNER_TEMP", output_dir.parent))
    legacy_since = os.environ.get("LEGACY_SINCE") if issue and not (runner / REQUEST_FILE).exists() else None
    request_status = None if issue is None or legacy_since else read_request_status(issue, now)
    if request_status is not None:
        since = request_status["started"]
    workflow_runs, incomplete_reasons = list_request_runs(legacy_since or since, issue, resume, open_run_ids)
    index = {"campaigns": {}, "complete": not incomplete_reasons}
    output_dir.mkdir(parents=True, exist_ok=True)
    if incomplete_reasons:
        index["incomplete"] = "; ".join(incomplete_reasons)
        print(f"manager.py: {index['incomplete']}", file=sys.stderr)
    previous = runner / "previous-progress"
    settled = previous_campaigns(previous, request_status)
    for run in workflow_runs:
        run_id = str(run["id"])
        if not run_id.isdigit():
            continue
        latest = run.get("run_attempt", 1)
        run = campaign_attempt(run)
        cached = settled.get(run_id)
        if (
            cached
            and run["status"] == cached["status"] == "completed"
            and run["run_attempt"] == cached["attempt"]
            and run["updated_at"] == cached["updated"]
            and cached["slugs"]
            and cached["gpu_minutes"] is not None
            and "release" in cached
            and (not cached.get("pod_ready") or cached.get("workload_id"))
            and not cached["failed"]
            and cached["returned"]
            and has_cached_files(previous / run_id, cached)
        ):
            saved = cached.get("checkpoint_indices")
            if saved or any(e.get("ended") in TIME_PAUSES for e in cached.get("results", {}).values()):
                # Checkpoints expire independently of the result snapshot.
                try:
                    artifacts = fetch_paginated_items(f"/actions/runs/{run_id}/artifacts", "artifacts")[0]
                    attempt = cached["attempt"]
                    cached["checkpoint_indices"] = (
                        read_checkpoint_indices(run, attempt, artifacts, cached["slugs"], saved)
                        if f"safe-workload-{attempt}" in read_artifact_names(artifacts)
                        else []
                    )
                except WORKLOAD_RECORD_ERRORS:
                    cached["checkpoint_indices"] = []
                    cached["failed"] = "could not verify checkpoint availability"
            # The last KEEP may predate the final wake. Restore the same evidence a fresh harvest supplies.
            for name in cached["returned"]:
                destination = output_dir / run_id / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(previous / run_id / name, destination)
            index["campaigns"][run_id] = cached
        else:
            index["campaigns"][run_id] = collect_run_record(
                run,
                output_dir / run_id,
                result_policy["artifact_max_mb"] << 20,
                workspaces,
                None if request_status is None else request_status["targets"],
            )
        record = index["campaigns"][run_id]
        if latest > record["attempt"]:
            record["rejected_attempts"] = list(range(record["attempt"] + 1, latest + 1))
    if legacy_since and index["complete"]:
        try:
            request_status = legacy_request(issue, index["campaigns"], now)
        except WORKLOAD_RECORD_ERRORS as error:
            index.update(complete=False, incomplete=f"Cannot restore request #{issue}: {error}")
    if request_status:
        index.update(
            {key: request_status.get(key) for key in ("issue", "started", "baseline_sha", "targets")}
        )
    (output_dir / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    if issue is not None:
        snapshot = progress.calculate(request_status, index, issue, now)
        if request_status:
            snapshot["launchable"] = progress.launchable(snapshot)
            count = max_targets_per_pod(request_status, snapshot["remaining_gpu_minutes"], now)
            snapshot["max_targets_per_pod"] = count
            snapshot["min_minutes_by_count"] = [progress.min_pod_minutes(n) for n in range(1, count + 1)]
            if "problem_set" in request_status:
                problems = request_status["problem_set"]["problems"]
                snapshot["problem_table"] = problem_forge.table(problems, request_status, index, snapshot)
        (output_dir / "progress.json").write_text(json.dumps(snapshot, indent=2, allow_nan=False) + "\n")
    return index


def validate_dispatches(batch, request, snapshot, now):
    """Reserve every selected slug and GPU minute once across the pass."""
    available = set(progress.launchable(snapshot | {"request": request}))
    remaining = snapshot["remaining_gpu_minutes"]
    selected = set()
    for inputs in batch:
        campaigns, errors = parse_campaign_inputs(inputs, request)
        if errors:
            raise ValueError(errors)
        if len(campaigns) > snapshot["max_targets_per_pod"]:
            raise ValueError("Invalid pod group size")
        slugs = {campaign["slug"] for campaign in campaigns}
        if not slugs <= available or slugs & selected:
            raise ValueError("Unknown or unavailable target")
        payload = json.loads(inputs["payload"])
        if "validated_candidate" in payload:
            raise ValueError("Candidate evidence comes from the collector")
        for slug in slugs:
            resume = snapshot.get("resume", {}).get(slug)
            if payload.get("resume") is not None and payload["resume"] != resume:
                raise ValueError("Checkpoint does not match the latest saved target")
            if resume:
                if len(slugs) != 1:
                    raise ValueError("Resume one campaign per pod")
                payload["resume"] = resume
                candidate = snapshot.get("validated", {}).get(slug)
                if candidate:
                    payload["validated_candidate"] = candidate
                inputs["payload"] = json.dumps(payload, separators=(",", ":"))
        selected.update(slugs)
        ranks = {campaign["gpus"] or 1 for campaign in campaigns}
        if len(ranks) != 1:
            raise ValueError("Shared targets need equal GPU ranks")
        if remaining is not None:
            remaining -= campaigns[0]["gpu_minutes"]
        minimum = progress.min_pod_minutes(len(slugs))
        rank = ranks.pop()
        sizes = campaign_resources(inputs, rank)
        window = pod_window(sizes["timeout_minutes"], campaigns[0], rank, now)
        if window < minimum:
            raise ValueError(f"Pod window too short for {len(slugs)} targets")
    if (remaining is not None and remaining < 0) or len(selected) > snapshot.get(
        "legacy_slots", len(selected)
    ):
        raise ValueError("Combined dispatch exceeds the request budget")


def defer_deliveries(items, capacity):
    """Withhold excess PRs, dependent outputs and completion while preserving independent dispatches."""
    deliveries = [item for item in items if item["type"] == "create_pull_request"]
    deferred = deliveries[capacity:]
    if not deferred:
        return items
    pending = [item for item in items if item not in deferred and item["type"] != "replace_label"]
    while deferred:
        ids = {item["output_id"] for item in deferred if item.get("output_id")}
        deferred = []
        for item in pending:
            dependencies = item.get("depends-on") or []
            if ids.intersection([dependencies] if isinstance(dependencies, str) else dependencies):
                deferred.append(item)
        pending = [item for item in pending if item not in deferred]
    return pending


def check_plan():
    temp = Path(os.environ["RUNNER_TEMP"])
    now = datetime.now(timezone.utc)
    proposal = temp / "proposed/request.json"
    proposed = json.loads(proposal.read_text())
    accepted = None
    if os.environ.get("CAMPAIGN"):
        accepted = json.loads((temp / "campaign-progress/progress.json").read_text()).get("request")
    records = [r for r in (proposed, accepted) if isinstance(r, dict) and r.get("playbook") == "set-problems"]
    if records:  # their own record and checks, the pass that replaces one by its campaigns' request included
        import set_problems

        set_problems.check_plan(temp, os.environ, resources()["allowed_workspaces"])
        return
    request = progress.read_status(proposed, now)
    if request["issue"] != int(os.environ["ISSUE"]):
        raise ValueError("Wrong request")
    if not os.environ.get("CAMPAIGN"):
        source = os.environ["SOURCE_SHA256"]
        accepted = None
        if os.environ.get("REQUEST_RUN"):
            accepted = json.loads((temp / "campaign-progress/request.json").read_text())
        if (
            accepted and accepted.get("playbook") != "set-problems"
        ):  # a problems' record sets no kernel limits
            previous = progress.read_status(accepted, now)
            if previous["issue"] != request["issue"]:
                raise ValueError("Wrong accepted request")
            # Older records have no fingerprint. Preserve their limits on first adoption.
            if os.environ["RELABELED"] != "true" or previous.get("source_sha256", source) == source:
                previous.setdefault("source_sha256", source)
                proposal.write_text(json.dumps(previous) + "\n")
                return
        if "problem_set" in request:
            raise ValueError("Only the hand-over of a set-problems run makes a problem set's request")
        if os.environ.get("ASKS_PROBLEMS") == "true":
            raise ValueError(
                "An issue that asks for problems gets a set-problems request; its campaigns follow its run, and only "
                f"where it has the line `{problem_forge.ASK}`"
            )
        if (
            "experiments" in request
            or "baseline_sha" not in request
            or any("gpus" not in row for row in request["targets"])
        ):
            raise ValueError("Record baseline and ranks for all targets, with only user limits")
        if any(row["mode"] not in ("new", "reoptimize") for row in request["targets"]):
            raise ValueError("Use new or reoptimize for each target")
        proposal.write_text(json.dumps(request | {"source_sha256": source}) + "\n")
        return
    snapshot = json.loads((temp / "campaign-progress/progress.json").read_text())
    previous = snapshot["request"]
    prior = previous.pop("retired", [])
    fixed = {k: v for k, v in request.items() if k != "retired"}
    if previous != fixed or not set(prior).issubset(request.get("retired", [])):
        raise ValueError("Accepted parameters and retired targets are immutable")
    output = Path(os.environ["AGENT_OUTPUT"])
    if "problem_table" in snapshot:
        problem_forge.write_table(output, request["issue"], snapshot["problem_table"])
    document = json.loads(output.read_text())
    items = defer_deliveries(document["items"], int(os.environ["DELIVERY_SLOTS"]))
    batch = [item["inputs"] for item in items if item["type"] == "dispatch_workflow"]
    if batch:
        workspaces = resources()["allowed_workspaces"]
        if any(inputs.get("workspace") not in workspaces for inputs in batch):
            raise ValueError("Select an allowed SaFE workspace")
        if any(item["type"] == "replace_label" and item["label_to_add"] != RUNNING_LABEL for item in items):
            raise ValueError("A dispatching request must stay running")
        validate_dispatches(batch, request, snapshot, now)
    if batch or len(items) != len(document["items"]):
        output.write_text(json.dumps(document | {"items": items}))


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
    root = Path(run_git(Path(args.playbook).resolve().parent, "rev-parse", "--show-toplevel").rstrip("\n"))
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
