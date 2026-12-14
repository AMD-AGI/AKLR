"""A request's campaigns, each run of the workflow run-on-safe one of them or the few that share its
GPU: check the campaigns a run was dispatched with, or fetch what the runs returned.

    manager.py check           --playbook PLAYBOOK.md --out DIR
    manager.py collect-results --playbook PLAYBOOK.md --out DIR
    manager.py take-outputs    --uid UID --from DIR --to DIR

The playbook's page has its limits and what a campaign runs with, as the json block of its section
"Task configuration". The pod a run's campaigns share is the launcher's, not this script's; a pod's
timeout_minutes given in the inputs must still cover the longest campaign's loop_hours and 90 minutes.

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
than it counts.

take-outputs, run by root in a campaign's pod once the campaign has ended, copies the files the campaign
returns from --from, which its user UID owns, into --to, root's. Root opens nothing under --from:
read_output.py reads each file as UID, through setpriv, and returns it only when it is regular, no larger
than OUTPUT_MAX_BYTES and reached through no symbolic link.
"""

import argparse
import io
import json
import math
import os
import re
import subprocess
import sys
import urllib.parse
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_on_safe  # noqa: E402
from github_api import FILTERED_PAGES, GitHubApiError, fetch_paginated_items, get_github_json  # noqa: E402
from run_on_safe import (  # noqa: E402
    WORKFLOW,
    campaign_count_from_title,
    issue_number_from_title,
)
from safe.config import RESOURCE_FIELDS, json_block  # noqa: E402

TASK = "optimize-and-deliver-kernels"
CAMPAIGN_ARTIFACT_FILES = ("result.json", "changes.patch", "log_tail.txt")
OUTPUT_MAX_BYTES = 16 << 20
READ_OUTPUT = Path(__file__).resolve().with_name("read_output.py")
RUNNING = "shepherd:running"
TARGET = ("schema", "points", "mode", "backend", "loop_hours", "start_from")
INPUTS = ("task", "issue", "workspace", *RESOURCE_FIELDS, "payload")
PAYLOAD = ("model", "slug", "targets")
SLUG = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
MODES = {"new", "reoptimize"}
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
MARGIN_MINUTES = 90
SECTION = "Task configuration"


class CampaignValidationError(Exception):
    pass


def available_cpus(cgroup="/sys/fs/cgroup", membership="/proc/self/cgroup"):
    """The CPUs this process may use: those it may run on, capped by the CPU quota of its cgroups, theirs
    and their parents', in cgroup v2 or v1."""
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = os.cpu_count() or 1
    try:
        lines = Path(membership).read_text(encoding="utf-8").splitlines()
    except OSError:
        return cpus
    for line in lines:
        _, controllers, path = (line.split(":", 2) + ["", ""])[:3]
        if controllers:
            if "cpu" not in controllers.split(","):
                continue
            base = Path(cgroup) / controllers
        else:
            base = Path(cgroup)
        parts = PurePosixPath(path or "/").parts[1:]
        for depth in range(len(parts), -1, -1):
            folder = base.joinpath(*parts[:depth])
            try:
                if controllers:
                    quota = int((folder / "cpu.cfs_quota_us").read_text())
                    period = int((folder / "cpu.cfs_period_us").read_text())
                else:
                    quota, period = (folder / "cpu.max").read_text().split()[:2]
                    if quota == "max":
                        continue
                    quota, period = int(quota), int(period)
            except (OSError, ValueError):
                continue
            if quota > 0 and period > 0:
                cpus = min(cpus, max(1, quota // period))
    return cpus


def list_campaign_runs(query):
    """The runs of the campaign workflow that match the query, newest first, and None when they are all
    of them, else why not. GitHub pages a filtered listing through its first 1000 only, and responds 422
    past them."""
    pages = FILTERED_PAGES if query else None
    found, total, ended = fetch_paginated_items(
        f"/actions/workflows/{WORKFLOW}/runs", "workflow_runs", query, pages
    )
    if isinstance(total, int):
        return found, f"GitHub listed {len(found)} of the {total}" if len(found) < total else None
    return found, None if ended else f"GitHub listed {len(found)} of an unknown number of"


def parse_campaign_target(item, model):
    """One campaign of the payload's `targets`: an object with a campaign's inputs as JSON has them."""
    if not isinstance(item, dict):
        return None, ["is not an object"]
    reasons = [f"has {name!r}, which is not a campaign's" for name in sorted(set(item) - set(TARGET))]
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


def parse_campaign_inputs(inputs, per_gpu):
    """The campaigns the run's payload names, the ones of its `targets` that share the run's pod."""
    reasons = [f"has the input {name!r}, which is not a run's" for name in sorted(set(inputs) - set(INPUTS))]
    for name in INPUTS:
        value = inputs.get(name)
        if name in RESOURCE_FIELDS:
            if value is not None and (isinstance(value, bool) or not isinstance(value, (str, int, float))):
                reasons.append(f"input {name!r} is neither a number nor a string")
            elif (
                name == "timeout_minutes" and value not in (None, "") and parse_timeout_minutes(value) is None
            ):
                reasons.append(f"input {name!r} {value!r} is not a number")
        elif not isinstance(value, str):
            reasons.append(f"input {name!r} is not a string")
    if inputs.get("task") != TASK and isinstance(inputs.get("task"), str):
        reasons.append(f"task {inputs['task']!r} is not {TASK}")
    try:
        payload = json.loads(inputs["payload"]) if isinstance(inputs.get("payload"), str) else None
    except ValueError:
        payload = None
    if not isinstance(payload, dict):
        return [], reasons + ["payload is not a JSON object"]
    reasons += [
        f"payload has {name!r}, which is not one of {', '.join(PAYLOAD)}"
        for name in sorted(set(payload) - set(PAYLOAD))
    ]
    slug, model = payload.get("slug"), payload.get("model")
    if not isinstance(slug, str) or not SLUG.fullmatch(slug):
        reasons.append(f"slug {slug!r} is not lowercase words joined by hyphens")
    if not isinstance(model, str) or not NAME.fullmatch(model):
        reasons.append(f"model {model!r} is not a name")
        model = ""
    items = payload.get("targets")
    if not isinstance(items, list) or not 1 <= len(items) <= per_gpu["max"]:
        return [], reasons + [f"targets is not a JSON list of 1 to {per_gpu['max']} campaigns"]
    campaigns = []
    for campaign_index, item in enumerate(items):
        campaign, more = parse_campaign_target(item, model)
        reasons += [f"targets[{campaign_index}] {reason}" for reason in more]
        if campaign:
            campaigns.append(campaign)
    targets = [json.dumps(campaign["target"], sort_keys=True) for campaign in campaigns]
    if len(set(targets)) != len(targets):
        reasons.append("targets names a target twice")
    return campaigns, reasons


def parse_timeout_minutes(value):
    """A timeout given as a finite number or as its text; None for one left out or not a number."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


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


def campaign_refusals(item, limits, root, issue, branch_tip_sha):
    reasons = []
    target = item["target"]
    # A campaign that starts from its target's branch reads the schema there: an earlier round may have
    # replaced the one main has.
    schema = schema_at(root, target["schema"], branch_tip_sha)
    if schema is None:
        where = "main" if branch_tip_sha is None else f"{item['start_from']} at {branch_tip_sha[:9]}"
        reasons.append(f"schema {target['schema']!r} is not a schema file on {where}")
    else:
        reasons += points_refusals(target["points"], schema)
    if item["mode"] not in MODES:
        reasons.append(f"mode {item['mode']!r} is not one of {sorted(MODES)}")
    if not NAME.fullmatch(item["backend"]):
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


def points_refusals(points, schema):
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


def schema_at(root, schema, branch_tip_sha):
    """The schema file at main's HEAD, or at the tip of the branch a campaign starts from; None when the
    path is not one there."""
    path = PurePosixPath(schema)
    if path.is_absolute() or ".." in path.parts or path.parts[:1] != ("aklr",) or "impls" not in path.parts:
        return None
    if path.suffix != ".json":
        return None
    try:
        if branch_tip_sha is None:
            shown = subprocess.run(
                ["git", "-C", str(root), "show", f"HEAD:{path}"], capture_output=True, text=True
            )
            found = json.loads(shown.stdout) if shown.returncode == 0 else None
        else:
            contents_path = f"/contents/{urllib.parse.quote(str(path))}?ref={branch_tip_sha}"
            found = get_github_json(contents_path, accept="application/vnd.github.raw+json")
    except GitHubApiError as error:
        if error.code != 404:
            raise
        return None
    except ValueError:
        return None
    return found if isinstance(found, dict) else None


def git(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def validate_and_write_specs(config, inputs, root, out):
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
    if RUNNING not in [label["name"] for label in request.get("labels", [])]:
        reasons.append(f"issue #{issue} does not have the label {RUNNING}")
    branch_tip_shas = [fetch_branch_tip_sha(issue, campaign["start_from"]) for campaign in campaigns]
    for campaign_index, (campaign, branch_tip_sha) in enumerate(zip(campaigns, branch_tip_shas)):
        found = campaign_refusals(campaign, limits, root, issue, branch_tip_sha)
        reasons += [f"targets[{campaign_index}] {reason}" for reason in found]
    # A pod's timeout left out is the resources' default, which covers the longest loop the limits allow.
    timeout = inputs.get("timeout_minutes")
    minutes = None if isinstance(timeout, bool) else parse_timeout_minutes(timeout)
    hours = [
        limits["loop_hours"]["default"] if campaign["loop_hours"] is None else campaign["loop_hours"]
        for campaign in campaigns
    ]
    if minutes is not None and hours and minutes < max(hours) * 60 + MARGIN_MINUTES:
        reasons.append(
            f"timeout_minutes {timeout} is under the longest loop_hours, {max(hours):g},"
            f" plus {MARGIN_MINUTES} minutes"
        )
    workflow_runs, incomplete_reason = list_campaign_runs({})
    earlier = sum(
        campaign_count_from_title(found)
        for found in workflow_runs
        if issue_number_from_title(found) == issue and str(found["id"]) != run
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
        "MAIN_SHA": git(root, "rev-parse", "HEAD"),
        "REPOSITORY": os.environ["GITHUB_REPOSITORY"],
        "TIMEOUT_MINUTES": str(config["campaign"]["timeout_minutes"]),
        "HYPERLOOM_SHA": runtime["hyperloom_sha"],
        "CLAUDE_VERSION": runtime["claude_version"],
        "EFFORT": runtime["effort"],
    }
    if len(specs) > 1:  # the pod's campaigns compile side by side on the pod's CPUs
        env["MAX_JOBS"] = str(max(1, available_cpus() // len(specs)))
    for campaign_index, spec in enumerate(specs):
        folder = out / str(campaign_index) if several else out
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "spec.json").write_text(json.dumps(spec) + "\n")
    (out / "container.env").write_text("".join(f"{name}={value}\n" for name, value in env.items()))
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
        code = fetch.wait()
    if code:
        raise RuntimeError(f"gh api {path}: exit {code}" + (", timed out" if code in (124, 137) else ""))
    return data


def extract_campaign_artifacts(archive, out, max_bytes_per_campaign, per_gpu):
    """Write the files a run's campaigns returned, and no other member of the zip, into out: the one
    campaign's there, the nth of several in out/<n>/. `max_bytes_per_campaign` is what one campaign's
    files may take."""
    extracted_files = []
    try:
        with zipfile.ZipFile(io.BytesIO(archive)) as packed:
            members = {member.filename: member for member in packed.infolist() if not member.is_dir()}
            for folder in ["", *(f"{campaign_index}/" for campaign_index in range(per_gpu))]:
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
                    (out / folder).mkdir(parents=True, exist_ok=True)
                    (out / name).write_bytes(data)
                    extracted_files.append(name)
    except zipfile.BadZipFile as error:
        raise ValueError(f"the artifact is not a zip: {error}") from None
    return extracted_files


def campaign_job(run, attempt):
    """The job of the run's attempt that runs the campaign. The run has others, which start and end without
    a GPU."""
    jobs = fetch_paginated_items(f"/actions/runs/{run['id']}/attempts/{attempt}/jobs", "jobs")[0]
    return next(iter(run_on_safe.execute_jobs(jobs)), None)


def take_campaign_outputs(uid, source, artifact_dir):
    """Copy the files the campaign returns from source into artifact_dir, each read by read_output.py as
    uid, with no other group and no capability, in no more than a minute."""
    drop = ["setpriv", f"--reuid={uid}", f"--regid={uid}", "--clear-groups"]
    drop += ["--bounding-set=-all", "--inh-caps=-all", "--no-new-privs"]
    artifact_dir.mkdir(parents=True, exist_ok=True)
    returned = []
    for name in CAMPAIGN_ARTIFACT_FILES:
        with READ_OUTPUT.open("rb") as script:
            try:
                read = subprocess.run(
                    [*drop, sys.executable, "-I", "-", f"{source}/{name}", str(OUTPUT_MAX_BYTES)],
                    stdin=script,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    env={"PATH": os.environ.get("PATH", os.defpath)},
                    timeout=60,
                )
            except subprocess.TimeoutExpired:
                continue
        if read.returncode == 0 and len(read.stdout) <= OUTPUT_MAX_BYTES:
            (artifact_dir / name).write_bytes(read.stdout)
            returned.append(name)
    return returned


def collect_run_record(run, out, max_bytes_per_campaign, per_gpu):
    """One run's line of the index, with its artifact unpacked into out once the run has completed."""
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
        "workload_name": f"shepherd-{run['id']}-{attempt}",
        "attempt": attempt,
        "returned": [],
        "failed": None,
    }
    if run.get("status") != "completed":
        try:
            job = campaign_job(run, attempt)
            # A campaign waits for its pod's runner while the run's provision job has already run: what
            # publish-track writes `queued`. A state GitHub does not list leaves the run's own status.
            if job and run_on_safe.execute_state(job) == "waiting":
                record["status"] = "queued"
        except (RuntimeError, OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
        return record
    try:
        artifacts = fetch_paginated_items(f"/actions/runs/{run['id']}/artifacts", "artifacts")[0]
        name = f"campaign-{attempt}"
        found = [item for item in artifacts if item["name"] == name and not item.get("expired")]
        if not found:
            record["failed"] = "the run has no artifact"
            return record
        max_archive_bytes = max_bytes_per_campaign * per_gpu
        if found[0]["size_in_bytes"] > max_archive_bytes:
            raise ValueError(f"the artifact is larger than {max_archive_bytes} bytes")
        packed = download_artifact(found[0]["id"], max_archive_bytes)
        record["returned"] = extract_campaign_artifacts(packed, out, max_bytes_per_campaign, per_gpu)
    except (RuntimeError, OSError, ValueError, KeyError, TypeError) as error:
        record["failed"] = f"{type(error).__name__}: {error}"[:1000]
    return record


def build_campaign_index(config, out):
    result_policy = config["results"]
    since = datetime.now(timezone.utc) - timedelta(hours=result_policy["created_within_hours"])
    index = {"campaigns": {}, "complete": True}
    out.mkdir(parents=True, exist_ok=True)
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
                out / run_id,
                result_policy["artifact_max_mb"] << 20,
                config["limits"]["campaigns_per_gpu"]["max"],
            )
    (out / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    return index


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name, aliases in (("check", []), ("collect-results", ["results"])):
        command = commands.add_parser(name, aliases=aliases)
        command.add_argument("--playbook", required=True)
        command.add_argument("--out", required=True)
    take = commands.add_parser("take-outputs")
    take.add_argument("--uid", type=int, required=True)
    take.add_argument("--from", dest="source", required=True)
    take.add_argument("--to", required=True)
    args = parser.parse_args(argv)
    if args.command == "take-outputs":
        if args.uid <= 0:
            parser.error("take-outputs reads as the campaign's user, not root")
        print(json.dumps({"returned": take_campaign_outputs(args.uid, args.source, Path(args.to))}))
        return 0
    config = json_block(args.playbook, SECTION)
    if args.command in ("collect-results", "results"):
        build_campaign_index(config, Path(args.out))
        return 0
    root = Path(git(Path(args.playbook).resolve().parent, "rev-parse", "--show-toplevel"))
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
