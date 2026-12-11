"""A request's campaigns, each run of the workflow shepherd-campaign one of them or the few that share its
GPU: check the campaigns a run was dispatched with, or fetch what the runs returned.

    campaign.py check   --playbook PLAYBOOK.md --runner gpu-runner.json --out DIR
    campaign.py results --playbook PLAYBOOK.md --runner gpu-runner.json --out DIR

The playbook's page has its limits and what a campaign runs with, as the json block of its section
"Task configuration"; gpu-runner.json is the runner, the pod a campaign's job runs in; the image is stack.json's
`aiter_image`, in the checkout of main that holds the playbook's page.

check reads the run's inputs from SHEPHERD_INPUTS (JSON), the issue and the branch a campaign starts from on
GitHub (GITHUB_API_URL, GITHUB_REPOSITORY, GITHUB_RUN_ID, GH_TOKEN), and the target schema from the checkout
of main that holds --playbook, or from GitHub at the tip of the branch the campaign starts from. It writes DIR/container.env and the campaign's DIR/spec.json, or, for the campaigns
the input `targets` lists, DIR/<n>/spec.json each; or it prints {"refused": [reasons]} and exits 1. results
writes each run's artifact `campaign` into DIR/<run id>/ and DIR/index.json.
"""

import argparse
import io
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath

WORKFLOW = "shepherd-campaign.yml"
ARTIFACT = "campaign"
RETURNED = ("result.json", "changes.patch", "log_tail.txt")
RUNNING = "shepherd:running"
TARGET = ("schema", "points", "mode", "backend", "loop_hours", "start_from")
INPUTS = {"issue", "model", "targets", *TARGET}
MODES = {"new", "reoptimize"}
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
TITLE = re.compile(r"campaign #([1-9][0-9]{0,9}) (\S+)(?: x([1-9]))?")
POD = re.compile(r"Pod ([a-z0-9][a-z0-9-]{0,99})")
PAGES = 10
JOB = "campaign"
CONFIG = re.compile(r"^```json\n(.*?)\n```$", re.M | re.S)
SECTION = "Task configuration"
WAITS = ("queued", "waiting", "pending", "requested")


class Refused(Exception):
    pass


class Answered(RuntimeError):
    """An HTTP call that was answered with an error code."""

    def __init__(self, message, code):
        super().__init__(message)
        self.code = code


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def json_block(path, section=None):
    """The first json block of the page, or of its section."""
    page = Path(path).read_text(encoding="utf-8")
    if section:
        page = ("\n" + page).partition(f"\n## {section}\n")[2].split("\n## ", 1)[0]
    found = CONFIG.search(page)
    if not found:
        raise ValueError(f"{path} has no json block" + (f" in {section!r}" if section else ""))
    return json.loads(found.group(1))


def read_config(playbook, runner):
    """The playbook's own configuration, with the runner every playbook's GPU work shares."""
    return {**json_block(playbook, SECTION), "runner": json.loads(Path(runner).read_text(encoding="utf-8"))}


def image_of(root):
    """The image a campaign runs in: the one AKLR's GPU CI tests in, pinned by digest."""
    image = json.loads((root / "stack.json").read_text(encoding="utf-8")).get("aiter_image")
    if not isinstance(image, str) or "@sha256:" not in image:
        raise ValueError("stack.json's aiter_image is not an image pinned by digest")
    return image


def github(path, accept="application/vnd.github+json"):
    """GET a path of this repository's API, whose answer is JSON."""
    api = os.environ.get("GITHUB_API_URL", "https://api.github.com").rstrip("/")
    url = f"{api}/repos/{os.environ['GITHUB_REPOSITORY']}{path}"
    request = urllib.request.Request(url)
    request.add_header("Authorization", f"Bearer {os.environ['GH_TOKEN']}")
    request.add_header("Accept", accept)
    try:
        with urllib.request.urlopen(request, timeout=60) as answer:
            return json.loads(answer.read().decode())
    except urllib.error.HTTPError as error:
        said = error.read().decode(errors="replace")[:500]
        raise Answered(f"GET {url.split('?')[0]}: {error.code} {said}", error.code) from None


def runs(query):
    """The runs of the campaign workflow that match the query, newest first."""
    found = []
    for page in range(1, PAGES + 1):
        asked = urllib.parse.urlencode({**query, "per_page": 100, "page": page})
        items = github(f"/actions/workflows/{WORKFLOW}/runs?{asked}")["workflow_runs"]
        found += items
        if len(items) < 100:
            break
    return found


def issue_of(run):
    found = TITLE.match(run.get("display_title") or "")
    return found.group(1) if found else None


def campaigns_of(run):
    """How many campaigns the run has: its title says so when they are several."""
    found = TITLE.match(run.get("display_title") or "")
    return int(found.group(3) or 1) if found else 0


def campaign_of(inputs):
    """The one campaign the run's inputs name, each input a string as workflow_dispatch gives it."""
    reasons = []
    value = {name: (inputs.get(name) or "").strip() for name in INPUTS}
    value["schema"] = inputs.get("schema") or ""  # as the run's title has it, which is what the limit counts
    points, hours = None, None
    if value["points"]:
        try:
            points = json.loads(value["points"])
        except ValueError:
            reasons.append("points is not JSON")
            points = "?"
    if value["loop_hours"]:
        try:
            hours = float(value["loop_hours"])
        except ValueError:
            reasons.append(f"loop_hours {value['loop_hours']!r} is not a number")
    campaign = {
        "target": {"schema": value["schema"], "points": points},
        "mode": value["mode"],
        "backend": value["backend"],
        "loop_hours": hours,
        "model": value["model"],
        "start_from": value["start_from"] or None,
    }
    return campaign, reasons


def campaign_of_item(item, model):
    """One campaign of the input `targets`: an object with a campaign's inputs as JSON has them."""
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


def campaigns_in(inputs, per_gpu):
    """The campaigns the run's inputs name: one, or the ones of `targets` that share the run's pod."""
    reasons = [f"has the input {name!r}, which is not a campaign's" for name in sorted(set(inputs) - INPUTS)]
    listed = (inputs.get("targets") or "").strip()
    if not listed:
        campaign, more = campaign_of(inputs)
        return [campaign], reasons + more
    # `mode` is a choice, which GitHub may fill in: the run's own is not read beside targets.
    given = sorted(name for name in TARGET if name != "mode" and (inputs.get(name) or "").strip())
    if given:
        reasons.append(f"has targets and {', '.join(given)}: a run with targets gives each campaign's there")
    try:
        items = json.loads(listed)
    except ValueError:
        items = None
    if not isinstance(items, list) or not 1 <= len(items) <= per_gpu["max"]:
        return [], reasons + [f"targets is not a JSON list of 1 to {per_gpu['max']} campaigns"]
    campaigns = []
    for place, item in enumerate(items):
        campaign, more = campaign_of_item(item, (inputs.get("model") or "").strip())
        reasons += [f"targets[{place}] {reason}" for reason in more]
        if campaign:
            campaigns.append(campaign)
    targets = [json.dumps(campaign["target"], sort_keys=True) for campaign in campaigns]
    if len(set(targets)) != len(targets):
        reasons.append("targets names a target twice")
    return campaigns, reasons


def target_branch(issue):
    return re.compile(rf"shepherd/{issue}-[a-z0-9]+(?:-[a-z0-9]+)*")


def branch_tip(issue, branch):
    """The tip of a well-formed start_from branch; None for one the repository lacks."""
    if not isinstance(branch, str) or not target_branch(issue).fullmatch(branch):
        return None
    try:
        return github(f"/git/ref/heads/{urllib.parse.quote(branch, safe='/')}")["object"]["sha"]
    except Answered as error:
        if error.code != 404:
            raise
        return None


def campaign_refusals(item, limits, root, issue, tip):
    reasons = []
    target = item["target"]
    # A campaign that starts from its target's branch reads the schema there: an earlier round may have
    # replaced the one main has.
    schema = schema_at(root, target["schema"], tip)
    if schema is None:
        where = "main" if tip is None else f"{item['start_from']} at {tip[:9]}"
        reasons.append(f"schema {target['schema']!r} is not a schema file on {where}")
    else:
        reasons += points_refusals(target["points"], schema)
    if item["mode"] not in MODES:
        reasons.append(f"mode {item['mode']!r} is not one of {sorted(MODES)}")
    for field in ("backend", "model"):
        if not NAME.fullmatch(item[field]):
            reasons.append(f"{field} {item[field]!r} is not a name")
    hours, allowed = item["loop_hours"], limits["loop_hours"]
    if hours is not None and not allowed["min"] <= hours <= allowed["max"]:
        reasons.append(
            f"loop_hours {hours!r} is outside limits.loop_hours, {allowed['min']} to {allowed['max']}"
        )
    branch = item["start_from"]
    if branch is not None:
        if not target_branch(issue).fullmatch(branch):
            reasons.append(f"start_from {branch!r} is not a branch shepherd/{issue}-<slug>")
        elif tip is None:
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


def schema_at(root, schema, tip):
    """The schema file at main's HEAD, or at the tip of the branch a campaign starts from; None when the
    path is not one there."""
    path = PurePosixPath(schema)
    if path.is_absolute() or ".." in path.parts or path.parts[:1] != ("aklr",) or "impls" not in path.parts:
        return None
    if path.suffix != ".json":
        return None
    try:
        if tip is None:
            shown = subprocess.run(
                ["git", "-C", str(root), "show", f"HEAD:{path}"], capture_output=True, text=True
            )
            found = json.loads(shown.stdout) if shown.returncode == 0 else None
        else:
            asked = f"/contents/{urllib.parse.quote(str(path))}?ref={tip}"
            found = github(asked, accept="application/vnd.github.raw+json")
    except Answered as error:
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


def check(config, inputs, root, out):
    """Write the specs and the container's environment of the campaigns this run was dispatched with."""
    limits, run = config["limits"], os.environ["GITHUB_RUN_ID"]
    issue = inputs.get("issue") or ""
    if not re.fullmatch(r"[1-9][0-9]{0,9}", issue):
        raise Refused([f"the issue {issue!r} is not a number"])
    campaigns, reasons = campaigns_in(inputs, limits["campaigns_per_gpu"])
    several = bool((inputs.get("targets") or "").strip())
    request = github(f"/issues/{issue}")
    if request.get("state") != "open":
        reasons.append(f"issue #{issue} is {request.get('state')}, not open")
    if RUNNING not in [label["name"] for label in request.get("labels", [])]:
        reasons.append(f"issue #{issue} does not have the label {RUNNING}")
    tips = [branch_tip(issue, campaign["start_from"]) for campaign in campaigns]
    for place, (campaign, tip) in enumerate(zip(campaigns, tips)):
        found = campaign_refusals(campaign, limits, root, issue, tip)
        reasons += [f"targets[{place}] {reason}" for reason in found] if several else found
    earlier = sum(
        campaigns_of(found) for found in runs({}) if issue_of(found) == issue and str(found["id"]) != run
    )
    if earlier + max(len(campaigns), 1) > limits["campaigns_per_request"]:
        reasons.append(
            f"issue #{issue} has {earlier} campaigns"
            + (f" and this run {len(campaigns)} more" if several else "")
            + f", limits.campaigns_per_request is {limits['campaigns_per_request']}"
        )
    if reasons:
        raise Refused(reasons)
    specs = []
    for place, (campaign, tip) in enumerate(zip(campaigns, tips)):
        spec = {
            "id": f"c{run}-{place}" if several else f"c{run}",
            "issue": issue,
            **campaign,
            "loop_hours": limits["loop_hours"]["default"]
            if campaign["loop_hours"] is None
            else campaign["loop_hours"],
            "plateau_rounds": config["runtime"]["plateau_rounds"],
        }
        if campaign["start_from"] is not None:
            spec["start_from"] = {"branch": campaign["start_from"], "sha": tip}
        else:
            del spec["start_from"]
        specs.append(spec)
    runtime = config["runtime"]
    env = {
        "SHEPHERD_IMAGE": image_of(root),
        "MAIN_SHA": git(root, "rev-parse", "HEAD"),
        "REPOSITORY": os.environ["GITHUB_REPOSITORY"],
        "TIMEOUT_MINUTES": str(config["campaign"]["timeout_minutes"]),
        "HYPERLOOM_SHA": runtime["hyperloom_sha"],
        "CLAUDE_VERSION": runtime["claude_version"],
        "EFFORT": runtime["effort"],
    }
    if len(specs) > 1:  # the pod's campaigns compile side by side on the pod's CPUs
        env["MAX_JOBS"] = str(max(1, int(config["runner"]["cpu"]) // len(specs)))
    for place, spec in enumerate(specs):
        folder = out / str(place) if several else out
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "spec.json").write_text(json.dumps(spec) + "\n")
    (out / "container.env").write_text("".join(f"{name}={value}\n" for name, value in env.items()))
    return specs if several else specs[0]


def download(path, most):
    """The bytes GitHub redirects a path to, fetched from there without the token."""
    api = os.environ.get("GITHUB_API_URL", "https://api.github.com").rstrip("/")
    url = f"{api}/repos/{os.environ['GITHUB_REPOSITORY']}{path}"
    request = urllib.request.Request(url)
    request.add_header("Authorization", f"Bearer {os.environ['GH_TOKEN']}")
    try:
        with urllib.request.build_opener(NoRedirect).open(request, timeout=60) as answer:
            raise RuntimeError(f"GET {url}: {answer.status}, and no redirect to the artifact")
    except urllib.error.HTTPError as error:
        if error.code not in (301, 302, 303, 307, 308) or not error.headers.get("Location"):
            raise Answered(f"GET {url}: {error.code}", error.code) from None
        location = urllib.parse.urljoin(url, error.headers["Location"])
    if urllib.parse.urlsplit(location).scheme not in ("http", "https"):
        raise RuntimeError(f"GET {url}: the artifact is not at an http URL")
    with urllib.request.urlopen(location, timeout=600) as answer:
        data = answer.read(most + 1)
    if len(data) > most:
        raise ValueError(f"the artifact is larger than {most} bytes")
    return data


def unpack(archive, out, most, per_gpu):
    """Write the files a run's campaigns returned, and no other member of the zip, into out: the one
    campaign's there, the nth of several in out/<n>/. `most` is what one campaign's files may take."""
    kept = []
    try:
        with zipfile.ZipFile(io.BytesIO(archive)) as packed:
            members = {member.filename: member for member in packed.infolist() if not member.is_dir()}
            for folder in ["", *(f"{place}/" for place in range(per_gpu))]:
                names = [folder + name for name in RETURNED if folder + name in members]
                if sum(members[name].file_size for name in names) > most:
                    raise ValueError(f"the artifact unpacks to more than {most} bytes for one campaign")
                for name in names:
                    with packed.open(members[name]) as file:
                        data = file.read(most + 1)
                    if len(data) > most:
                        raise ValueError(f"{name} is larger than {most} bytes")
                    (out / folder).mkdir(parents=True, exist_ok=True)
                    (out / name).write_bytes(data)
                    kept.append(name)
    except zipfile.BadZipFile as error:
        raise ValueError(f"the artifact is not a zip: {error}") from None
    return kept


def campaign_job(run):
    """The run's job that runs the campaign. The run has others, which start and end without a GPU."""
    for job in github(f"/actions/runs/{run['id']}/jobs")["jobs"]:
        if job.get("name") == JOB:
            return job
    return None


def pod_of(job, safe):
    """Where on Primus-SaFE the campaign's pod is, from the name of the job's step that tells it."""
    for step in job.get("steps") or []:
        found = POD.fullmatch(step.get("name") or "")
        if found:
            return f"{safe.rstrip('/')}/training/detail?id={found.group(1)}"
    return None


def returned(run, out, most, safe, per_gpu):
    """One run's line of the index, with its artifact unpacked into out once the run has completed."""
    record = {
        "issue": issue_of(run),
        "title": (run.get("display_title") or "")[:300],
        "status": run.get("status"),
        "conclusion": run.get("conclusion"),
        "created": run.get("created_at"),
        "updated": run.get("updated_at"),
        "url": run.get("html_url"),
        "pod": None,
        "returned": [],
        "failed": None,
    }
    try:
        job = campaign_job(run)
        if job:
            # A campaign waits for its GPU while the run's other job has already run.
            if record["status"] != "completed" and job.get("status") in WAITS:
                record["status"] = "queued"
            record["pod"] = pod_of(job, safe)
    except (RuntimeError, OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    if run.get("status") != "completed":
        return record
    try:
        artifacts = github(f"/actions/runs/{run['id']}/artifacts")["artifacts"]
        found = [item for item in artifacts if item["name"] == ARTIFACT and not item.get("expired")]
        if not found:
            record["failed"] = "the run has no artifact"
            return record
        if found[0]["size_in_bytes"] > most * per_gpu:
            raise ValueError(f"the artifact is larger than {most * per_gpu} bytes")
        packed = download(f"/actions/artifacts/{found[0]['id']}/zip", most * per_gpu)
        record["returned"] = unpack(packed, out, most, per_gpu)
    except (RuntimeError, OSError, ValueError, KeyError, TypeError) as error:
        record["failed"] = f"{type(error).__name__}: {error}"[:1000]
    return record


def results(config, out):
    kept = config["results"]
    since = datetime.now(timezone.utc) - timedelta(hours=kept["created_within_hours"])
    index = {"campaigns": {}}
    out.mkdir(parents=True, exist_ok=True)
    for run in runs({"created": f">={since.strftime('%Y-%m-%dT%H:%M:%SZ')}"}):
        name = str(run["id"])
        if name.isdigit():
            index["campaigns"][name] = returned(
                run,
                out / name,
                kept["artifact_max_mb"] << 20,
                config["runner"]["url"],
                config["limits"]["campaigns_per_gpu"]["max"],
            )
    (out / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    return index


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "results"):
        command = commands.add_parser(name)
        command.add_argument("--playbook", required=True)
        command.add_argument("--runner", required=True)
        command.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    config = read_config(args.playbook, args.runner)
    if args.command == "results":
        results(config, Path(args.out))
        return 0
    root = Path(git(Path(args.playbook).resolve().parent, "rev-parse", "--show-toplevel"))
    try:
        inputs = json.loads(os.environ["SHEPHERD_INPUTS"])
        if not isinstance(inputs, dict) or not all(isinstance(value, str) for value in inputs.values()):
            raise Refused(["the inputs are not a JSON object of strings"])
        spec = check(config, inputs, root, Path(args.out))
    except Refused as refused:
        print(json.dumps({"refused": refused.args[0]}))
        return 1
    print(json.dumps({"campaigns" if isinstance(spec, list) else "campaign": spec}))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"campaign.py: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(2)
