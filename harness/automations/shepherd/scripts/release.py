import argparse
import base64
import configparser
import hashlib
import importlib.util
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from functools import cache
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[3]
BEIJING_TZ = timezone(timedelta(hours=8))
ANCHOR_FRIDAY = date(2026, 12, 11)
AITER_FLOOR = "a6c759b1fc700cbe856ebc57770c549ac010ea3b"
UPGRADE_LABEL, UPGRADE_BRANCH_PREFIX = "upgrade-stack", "upgrade-stack/"
UPGRADE_BRANCH_PATTERN = re.compile(rf"{re.escape(UPGRADE_BRANCH_PREFIX)}.+")
CI_WORKFLOW, GPU_JOBS = "ci.yaml", ("aiter-test", "sglang-test", "vllm-test")
SHEPHERD_APP_LOGIN = "aklr-shepherd[bot]"
BOT_LOGINS = (SHEPHERD_APP_LOGIN, "github-actions[bot]")
UPGRADE_GREEN_LINE = "Stack upgrade: CI is green on {head}"
UPGRADE_OWNER_LABEL = "shepherd:needs-owner"
UPGRADE_OWNER_LINE = "Stack upgrade: needs an owner on {head}, run {run} attempt {attempt}"
VERSION_TAG_PATTERN = re.compile(r"v(\d+)\.(\d+)\.(\d+)")
UNTAGGED_PREFIX = "untagged-"
RELEASE_WORKFLOW, RELEASE_ENVIRONMENT, RELEASE_ISSUE_LABEL = (
    "fortnightly-release.lock.yml",
    "release-approval",
    "release",
)
DRAFT_NOTES_PLACEHOLDER = "The notes of {version} are not written yet."
CREDITS_MARKER = "<!-- release-credits -->"
GENERATED_AUTHOR_PATTERN = re.compile(r"^\* .* by @([\w-]+) in \S+$", re.M)
FIRST_CONTRIBUTION_PATTERN = re.compile(r"^\* @([\w-]+) made their first contribution in \S+/(\d+)$", re.M)
FULL_CHANGELOG_PATTERN = re.compile(r"^\*\*Full Changelog\*\*: .+$", re.M)
CHECKSUMS_FILE = "SHA256SUMS"
ASSET_LABELS = {"wheel": "wheel", "sdist": "source distribution", "checksums": CHECKSUMS_FILE}
ENTRY_POINT_GROUPS = ("sglang.srt.plugins", "vllm.general_plugins", "aiter.plugins")
PLUGIN_DATA_DIR, PLUGIN_DATA_SUFFIXES = "aklr/plugins", (".json", ".hip", ".cuh")
SMOKE_SCRIPT = (
    "import importlib.metadata, json, sys, aklr\n"
    "found = {\n"
    "    group: {entry.name: entry.value for entry in importlib.metadata.entry_points(group=group)}\n"
    "    for group in sys.argv[1:]\n"
    "}\n"
    "seen = {'version': importlib.metadata.version('aklr'), 'file': aklr.__file__, 'entry_points': found}\n"
    "print(json.dumps(seen))\n"
)
SITE_DATA_REF = "origin/site-data"
E2E_RUNS_DIR, KERNELS_SECTION_PATH, KERNELS_DATA_PATH = (
    "e2e/runs",
    "kernels/section.json",
    "kernels/data.json",
)
E2E_RESULTS_PATTERN = re.compile(
    rf"{E2E_RUNS_DIR}/[^/]+/models/[^/]+/targets/[^/]+/frameworks/[^/]+/results\.json"
)
E2E_UTILS_PATH = REPO_ROOT / "benchmarks/e2e_perf/utils.py"
E2E_SUMMARY_FIELDS = (
    "matched",
    "expected",
    "tput_geomean_ratio",
    "intvty_geomean_ratio",
    "disabled_tput_geomean",
    "enabled_tput_geomean",
    "disabled_intvty_geomean",
    "enabled_intvty_geomean",
    "min_ratio",
    "max_ratio",
)
SERVED_REASON = "served"
KERNEL_AREA_PARTS = 2
VALIDATION_REPORTS_GLOB = "validation-report-*/report.json"
VALIDATION_FAILED_TITLE = "Release validation failed on {branch} at {commit}"
DOCKER_HUB_TAGS_URL = "https://hub.docker.com/v2/repositories/{image}/tags?page_size=100&name={name}"
RAW_GITHUB_FILE_URL = "https://raw.githubusercontent.com/{repository}/{tag}/{path}"
AITER_REPO = "ROCm/aiter"
SGLANG_UPSTREAM = {
    "image": "lmsysorg/sglang",
    "tag_query": "rocm10-mi35x",
    "tag_pattern": re.compile(r"v(\d+)\.(\d+)\.(\d+)-rocm10-mi35x"),
    "repository": "sgl-project/sglang",
    "dockerfile_path": "docker/rocm.Dockerfile",
    "stage": "gfx950-rocm1000",
    "aiter_pin_pattern": re.compile(r'AITER_COMMIT_DEFAULT="?([^"\s]+)'),
}
VLLM_UPSTREAM = {
    "image": "vllm/vllm-openai-rocm",
    "tag_query": "rocm",
    "tag_pattern": re.compile(r"v(\d+)\.(\d+)\.(\d+)-rocm(\d+)"),
    "repository": "vllm-project/vllm",
    "dockerfile_path": "docker/Dockerfile.rocm_base",
    "stage": None,
    "aiter_pin_pattern": re.compile(r'^ARG AITER_BRANCH="?([^"\s]+)', re.M),
}


class ReleaseError(Exception):
    pass


def run_gh(*command):
    return subprocess.run(["gh", *command], capture_output=True, text=True, check=True).stdout


def http_get(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read().decode()


def run_git(root, *command):
    return subprocess.run(
        ["git", "-C", str(root), *command], capture_output=True, text=True, check=True
    ).stdout


def sanitized_environment():
    return {name: value for name, value in os.environ.items() if not name.endswith("_TOKEN")}


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_distributions(root, commit, version, out):
    out = Path(out)
    with tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp) / "aklr"
        run_git(root, "worktree", "add", "--detach", str(tree), commit)
        try:
            if not run_git(root, "tag", "--list", version).strip():
                run_git(root, "tag", version, commit)
            command = [sys.executable, "-m", "build", "--outdir", str(out), str(tree)]
            subprocess.run(command, check=True, stdout=sys.stderr, env=sanitized_environment())
        finally:
            run_git(root, "worktree", "remove", "--force", str(tree))
    built = {}
    for kind, pattern in (("wheel", "*.whl"), ("sdist", "*.tar.gz")):
        found = sorted(out.glob(pattern))
        if len(found) != 1:
            raise ReleaseError(f"the build left {len(found)} {ASSET_LABELS[kind]}s in {out}")
        built[kind] = found[0]
    built["checksums"] = out / CHECKSUMS_FILE
    listed = sorted(built[kind] for kind in ("wheel", "sdist"))
    built["checksums"].write_text("".join(f"{file_sha256(file)}  {file.name}\n" for file in listed))
    return built


def verify_wheel(root, commit, version, wheel):
    name = Path(wheel).name
    tracked = run_git(root, "ls-tree", "-r", "-z", "--name-only", commit, "--", PLUGIN_DATA_DIR).split("\0")
    data = [file for file in tracked if file.endswith(PLUGIN_DATA_SUFFIXES)]
    if not data:
        raise ReleaseError(f"{commit[:12]} tracks no data file under {PLUGIN_DATA_DIR}")
    entry_points_path = f"aklr-{version[1:]}.dist-info/entry_points.txt"
    with zipfile.ZipFile(wheel) as archive:
        packed = set(archive.namelist())
        entry_points = archive.read(entry_points_path).decode() if entry_points_path in packed else None
    missing = [file for file in data if file not in packed]
    if missing:
        raise ReleaseError(
            f"{name} lacks {len(missing)} of the {len(data)} data files {commit[:12]} tracks under "
            f"{PLUGIN_DATA_DIR}: {', '.join(missing[:3])}"
        )
    if entry_points is None:
        raise ReleaseError(f"{name} has no {entry_points_path}")
    declared = configparser.ConfigParser(delimiters=("=",))
    declared.read_string(entry_points)
    undeclared = [group for group in ENTRY_POINT_GROUPS if not declared.has_option(group, "aklr")]
    if undeclared:
        raise ReleaseError(f"{name} declares no entry point aklr in {', '.join(undeclared)}")


def smoke_install(wheel, version):
    name, environment = Path(wheel).name, sanitized_environment()
    with tempfile.TemporaryDirectory() as tmp:
        python = Path(tmp) / "venv/bin/python"
        pip = ["-m", "pip", "install", "--quiet", "--no-deps", "--no-index", "--no-cache-dir"]
        commands = (
            [sys.executable, "-m", "venv", str(python.parents[1])],
            [str(python), *pip, "--disable-pip-version-check", str(wheel)],
            [str(python), "-I", "-c", SMOKE_SCRIPT, *ENTRY_POINT_GROUPS],
        )
        for command in commands:
            done = subprocess.run(command, capture_output=True, text=True, cwd=tmp, env=environment)
            if done.returncode:
                said = (done.stderr or done.stdout).strip()[-2000:]
                raise ReleaseError(f"{name} does not install into a clean environment: {said}")
        seen = json.loads(done.stdout.splitlines()[-1])
        installed_there = Path(seen["file"]).resolve().is_relative_to(Path(tmp).resolve())
    problems = []
    if seen["version"] != version[1:]:
        problems.append(f"its version is {seen['version']}, not {version[1:]}")
    if not installed_there:
        problems.append(f"aklr was imported from {seen['file']}, not from the wheel")
    undiscovered = [group for group in ENTRY_POINT_GROUPS if "aklr" not in seen["entry_points"][group]]
    if undiscovered:
        problems.append(f"no entry point aklr is found in {', '.join(undiscovered)}")
    if problems:
        raise ReleaseError(f"{name}, installed into a clean environment: {'; '.join(problems)}")


def github_api(path):
    return json.loads(run_gh("api", path))


def github_api_call(path, *given):
    return json.loads(run_gh("api", path, *given))


def paginate_api(path, key=None):
    items, page = [], 1
    while True:
        page_items = github_api(f"{path}{'&' if '?' in path else '?'}per_page=100&page={page}")
        page_items = page_items[key] if key else page_items
        items += page_items
        if len(page_items) < 100:
            return items
        page += 1


def fetch_upstream_api(path):
    try:
        return github_api(path)
    except subprocess.CalledProcessError:
        return json.loads(http_get(f"https://api.github.com/{path}"))


def error_text(error):
    return (getattr(error, "stderr", None) or str(error)).strip()


def beijing_today(now=None):
    return (now or datetime.now(BEIJING_TZ)).astimezone(BEIJING_TZ).date()


def is_fortnightly_week(day):
    return ((day - ANCHOR_FRIDAY).days // 7) % 2 == 0


def version_numbers(version):
    return tuple(int(part) for part in VERSION_TAG_PATTERN.fullmatch(version).groups())


def distribution_names(names, version):
    number = version[1:]
    wheels = [name for name in names if name.startswith(f"aklr-{number}-") and name.endswith(".whl")]
    sdist = f"aklr-{number}.tar.gz"
    return {
        "wheel": wheels[0] if len(wheels) == 1 else None,
        "sdist": sdist if sdist in names else None,
        "checksums": CHECKSUMS_FILE if CHECKSUMS_FILE in names else None,
    }


def release_assets(release, version):
    return distribution_names([asset["name"] for asset in release["assets"]], version)


def release_version(release):
    tag = release["tag_name"]
    named = (release["name"] or "") if release["draft"] and tag.startswith(UNTAGGED_PREFIX) else tag
    return named if VERSION_TAG_PATTERN.fullmatch(named) else None


def missing_labels(names):
    return ", ".join(ASSET_LABELS[kind] for kind, name in names.items() if name is None)


def resolve_commit(root, ref):
    command = ["git", "-C", str(root), "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"]
    done = subprocess.run(command, capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else None


def is_ancestor(root, ancestor, commit):
    command = ["git", "-C", str(root), "merge-base", "--is-ancestor", ancestor, commit]
    return subprocess.run(command, capture_output=True).returncode == 0


def read_site_json(root, site_commit, path):
    return json.loads(run_git(root, "show", f"{site_commit}:{path}"))


def load_e2e_pairing():
    spec = importlib.util.spec_from_file_location("e2e_perf_utils", E2E_UTILS_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.pair


def kernel_area(contract):
    return ".".join((contract.get("group") or "").split(".")[:KERNEL_AREA_PARTS]) or None


def serving_stats(contracts):
    served = [
        (contract["contract_id"], point)
        for contract in contracts
        for point in contract["points"]
        if point["reason"] == SERVED_REASON
    ]
    speedups = [point["speedup"] for _, point in served if point.get("speedup") is not None]
    return {
        "points": sum(len(contract["points"]) for contract in contracts),
        "served": len(served),
        "kernels": len({(contract_id, point["kernel"]) for contract_id, point in served}),
        "geomean": statistics.geometric_mean(speedups) if speedups else None,
        "lowest": min(speedups, default=None),
        "highest": max(speedups, default=None),
    }


def summarize_kernels(snapshot):
    contracts = sorted(snapshot["contracts"], key=lambda contract: contract["contract_id"])
    counts, areas = {}, {}
    for contract in contracts:
        counts[contract["status"]] = counts.get(contract["status"], 0) + 1
        areas.setdefault(kernel_area(contract), []).append(contract)
    overall = serving_stats(contracts)
    return {
        "totals": {
            "commit": snapshot["commit"],
            "exact": snapshot["exact"],
            "site_data": snapshot["site_data"],
            "generated_at": snapshot.get("generated_at"),
            "run_url": snapshot["run_url"],
            "contracts": len(contracts),
            **{count: overall[count] for count in ("points", "served", "kernels")},
            "status_counts": dict(sorted(counts.items())),
        },
        "areas": [
            {"area": area, "contracts": len(areas[area]), **serving_stats(areas[area])}
            for area in sorted(areas, key=str)
        ],
        "contracts": [
            {
                "contract_id": contract["contract_id"],
                "area": kernel_area(contract),
                "group": contract.get("group"),
                "status": contract["status"],
                **serving_stats([contract]),
            }
            for contract in contracts
        ],
    }


def summarize_validation_reports(artifacts, commit):
    reports = []
    for path in sorted(Path(artifacts).glob(VALIDATION_REPORTS_GLOB)) if artifacts else []:
        report = json.loads(path.read_text())
        validators = report.get("validators") or []
        records = [
            record
            for validator in validators
            if validator["name"] == "bench"
            for record in validator.get("records") or []
        ]
        reports.append(
            {
                "artifact": path.parent.name,
                "head_sha": report.get("head_sha"),
                "matches_commit": report.get("head_sha") == commit,
                "hardware": (report.get("platform") or {}).get("hardware"),
                "validators": {validator["name"]: validator["status"] for validator in validators},
                "points": len(records),
                "passed": sum(record["verdict"] == "passed" for record in records),
                "demoted": [
                    {
                        "schema_path": record["schema_path"],
                        "workload": record["workload"],
                        "verdict": record["verdict"],
                        "speedup": (record.get("comparison") or {}).get("speedup"),
                    }
                    for record in records
                    if record.get("is_demoted")
                ],
            }
        )
    return reports


def fetch_newest_image(source):
    url, found = DOCKER_HUB_TAGS_URL.format(image=source["image"], name=source["tag_query"]), []
    while url:
        page = json.loads(http_get(url))
        for tag in page["results"]:
            match = source["tag_pattern"].fullmatch(tag["name"])
            if match:
                found.append((tuple(int(part) for part in match.groups()), tag))
        url = page.get("next")
    if not found:
        raise ReleaseError(f"{source['image']} has no release tag of {source['tag_query']}")
    numbers, tag = max(found, key=lambda pair: pair[0])
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", tag.get("digest") or ""):
        raise ReleaseError(f"{source['image']}:{tag['name']} has no digest")
    release = "v" + ".".join(str(number) for number in numbers[:3])
    return release, f"{source['image']}:{tag['name']}@{tag['digest']}"


def resolve_pinned_aiter(source, release):
    source_location = f"{source['repository']}@{release} {source['dockerfile_path']}"
    text = http_get(
        RAW_GITHUB_FILE_URL.format(
            repository=source["repository"], tag=release, path=source["dockerfile_path"]
        )
    )
    if source["stage"]:
        stages = re.split(r"^FROM\s", text, flags=re.M)
        stage = [
            part for part in stages if re.match(rf"\S+\s+AS\s+{re.escape(source['stage'])}\s*$", part, re.M)
        ]
        if len(stage) != 1:
            raise ReleaseError(f"{source_location} has no stage {source['stage']}")
        text = stage[0]
    pins = set(source["aiter_pin_pattern"].findall(text))
    if len(pins) != 1:
        raise ReleaseError(f"{source_location} pins aiter {len(pins)} times where one pin was expected")
    (pin,) = pins
    if re.fullmatch(r"[0-9a-f]{40}", pin):
        return pin
    try:
        ref = fetch_upstream_api(f"repos/{AITER_REPO}/git/ref/tags/{pin}")["object"]
        if ref["type"] == "tag":
            ref = fetch_upstream_api(f"repos/{AITER_REPO}/git/tags/{ref['sha']}")["object"]
    except Exception as error:
        raise ReleaseError(
            f"{source_location} pins aiter at {pin}, neither a commit nor a tag of {AITER_REPO}: {error_text(error)}"
        ) from error
    return ref["sha"]


def compare_aiter_commits(base, head):
    return (
        "identical"
        if base == head
        else fetch_upstream_api(f"repos/{AITER_REPO}/compare/{base}...{head}")["status"]
    )


class ReleaseManager:
    def __init__(self, repository, root=REPO_ROOT):
        self.repository, self.root = repository, Path(root)

    def list_upgrade_pulls(self):
        fields = "number,state,headRefName,headRefOid,isCrossRepository,createdAt"
        listed = run_gh(
            "pr", "list", "--repo", self.repository, "--state", "all", "--label", UPGRADE_LABEL,
            "--json", fields, "--limit", "1000",
        )  # fmt: skip
        repo_pulls = [pull for pull in json.loads(listed) if not pull["isCrossRepository"]]
        return [pull for pull in repo_pulls if UPGRADE_BRANCH_PATTERN.fullmatch(pull["headRefName"])]

    def get_bot_comment_lines(self, pr_number):
        comments = paginate_api(f"repos/{self.repository}/issues/{pr_number}/comments")
        bot_comments = [
            comment["body"] or "" for comment in comments if comment["user"]["login"] in BOT_LOGINS
        ]
        return {line.strip() for body in bot_comments for line in body.splitlines()}

    def list_version_tags(self):
        tags = paginate_api(f"repos/{self.repository}/tags")
        return {
            tag["name"]: tag["commit"]["sha"] for tag in tags if VERSION_TAG_PATTERN.fullmatch(tag["name"])
        }

    def next_version(self, day, tags):
        year, month = day.year % 100, day.month
        taken = [numbers[2] for numbers in map(version_numbers, tags) if numbers[:2] == (year, month)]
        return f"v{year:02d}.{month}.{max(taken, default=-1) + 1}"

    def should_announce_green(self, pr_number):
        status = self.status(pr_number)
        line = UPGRADE_GREEN_LINE.format(head=status["head"][:12])
        return status["green"] and line not in self.get_bot_comment_lines(pr_number)

    def summarize_ci_run(self, run):
        jobs = dict.fromkeys(GPU_JOBS)
        if not run:
            return None, jobs, False
        for job in self.list_ci_jobs(run["id"]):
            if job["name"] in jobs:
                jobs[job["name"]] = job["conclusion"]
        summary = {
            "id": run["id"],
            "url": run["html_url"],
            "status": run["status"],
            "conclusion": run["conclusion"],
        }
        green = run["conclusion"] == "success" and all(
            conclusion == "success" for conclusion in jobs.values()
        )
        return summary, jobs, green

    def list_ci_jobs(self, run_id):
        return paginate_api(f"repos/{self.repository}/actions/runs/{run_id}/jobs?filter=latest", "jobs")

    def is_repo_run(self, run):
        return (run.get("head_repository") or {}).get("full_name") == self.repository

    def release_phase(self, event, run_id=None, release_now=False, day=None):
        day = day or beijing_today()
        off = {"phase": "off", "version": None, "commit": None, "previous": None, "run": None, "jobs": None}
        branch = github_api(f"repos/{self.repository}")["default_branch"]
        if event == "workflow_run":
            run = github_api(f"repos/{self.repository}/actions/runs/{run_id}")
            started_here = (
                run["event"] == "workflow_dispatch"
                and run["head_branch"] == branch
                and self.is_repo_run(run)
                and run["actor"]["login"] == SHEPHERD_APP_LOGIN
            )
            if not started_here:
                return {
                    **off,
                    "reason": f"AKLR-CI run {run_id} is not a validation of {branch} this workflow started",
                }
            return self._after_validation(off, run, day)
        if not release_now and not is_fortnightly_week(day):
            return {**off, "reason": f"{day} is in an off week of the fortnightly schedule"}
        head = github_api(f"repos/{self.repository}/commits/{branch}")["sha"]
        runs = paginate_api(
            f"repos/{self.repository}/actions/workflows/{CI_WORKFLOW}/runs"
            f"?head_sha={head}&event=workflow_dispatch&branch={branch}",
            "workflow_runs",
        )
        run = max(
            (item for item in runs if self.is_repo_run(item) and item["conclusion"] != "cancelled"),
            key=lambda item: item["run_number"],
            default=None,
        )
        if run and run["status"] != "completed":
            return {
                **off,
                "reason": f"AKLR-CI run {run['html_url']} is validating {head[:12]}, the head of {branch}",
            }
        if run and self.summarize_ci_run(run)[2]:
            return self._after_validation(off, run, day)
        return {
            **off,
            "phase": "validate",
            "commit": head,
            "reason": f"no full AKLR-CI run is green on {head[:12]}, the head of {branch}",
        }

    def _after_validation(self, off, run, day):
        summary, jobs, green = self.summarize_ci_run(run)
        commit = run["head_sha"]
        validated = {**off, "commit": commit, "run": summary, "jobs": jobs}
        if not green:
            return {**validated, "phase": "report", "reason": f"AKLR-CI run {run['id']} is not green"}
        tags = self.list_version_tags()
        released = [name for name, tagged in tags.items() if tagged == commit]
        if released:
            return {**off, "reason": f"{commit[:12]} is released as {released[0]}"}
        previous = max(tags, key=version_numbers, default=None)
        if previous and self.release_holds(tags[previous], commit):
            return {
                **off,
                "reason": f"{previous}, the newest release, already holds {commit[:12]}: "
                "a version is never given to a commit older than a release",
            }
        return {
            **validated,
            "phase": "draft",
            "version": self.next_version(day, tags),
            "previous": previous,
            "reason": f"AKLR-CI run {run['id']} is green on {commit[:12]}",
        }

    def release_holds(self, released_commit, commit):
        compared = github_api(f"repos/{self.repository}/compare/{released_commit}...{commit}")
        return compared["status"] in ("behind", "identical")

    def upgrade_phase(self, event, branch=None, day=None):
        pulls = self.list_upgrade_pulls()
        opened = sorted((pull for pull in pulls if pull["state"] == "OPEN"), key=lambda pull: pull["number"])
        off = {
            "phase": "off",
            "pr": None,
            "superseded": [],
            "announce_green": False,
            "branch": None,
            "candidate": None,
        }
        if event == "workflow_run":
            matching_pulls = [pull for pull in opened if pull["headRefName"] == branch]
            if not matching_pulls:
                return {**off, "reason": f"{branch} is not the branch of an open upgrade pull request"}
            pr_number = matching_pulls[-1]["number"]
            update_phase = {
                **off,
                "phase": "update",
                "pr": pr_number,
                "announce_green": self.should_announce_green(pr_number),
                "branch": branch,
            }
            return {**update_phase, "reason": f"AKLR-CI finished on {branch}, the branch of #{pr_number}"}
        if event == "schedule":
            today = day or beijing_today()
            if not is_fortnightly_week(today):
                return {**off, "reason": f"{today} is in an off week of the fortnightly schedule"}
        candidate = self.stack()
        versions = candidate["versions"]
        open_phase = {
            **off,
            "phase": "open",
            "branch": f"{UPGRADE_BRANCH_PREFIX}sglang-{versions['sglang']}-vllm-{versions['vllm']}",
            "candidate": candidate,
        }
        if not opened:
            if any(candidate["changed"].values()):
                return {**open_phase, "reason": "upstream's newest stack differs from stack.json"}
            return {**off, "reason": "stack.json is upstream's newest stack"}
        pr_number = opened[-1]["number"]
        if self.fetch_pr_stack(opened[-1]) == candidate["stack"]:
            update_phase = {
                **off,
                "phase": "update",
                "pr": pr_number,
                "announce_green": self.should_announce_green(pr_number),
                "branch": opened[-1]["headRefName"],
                "candidate": candidate,
            }
            return {**update_phase, "reason": f"#{pr_number} carries upstream's newest stack"}
        return {
            **open_phase,
            "superseded": [pull["number"] for pull in opened],
            "reason": f"#{pr_number} carries another stack than upstream's newest",
        }

    def fetch_pr_stack(self, pull):
        content = github_api(f"repos/{self.repository}/contents/stack.json?ref={pull['headRefOid']}")
        return json.loads(base64.b64decode(content["content"]))

    def status(self, pr_number):
        pull = github_api(f"repos/{self.repository}/pulls/{pr_number}")
        head, base = pull["head"]["sha"], pull["base"]
        runs = paginate_api(
            f"repos/{self.repository}/actions/workflows/{CI_WORKFLOW}/runs"
            f"?head_sha={head}&event=pull_request&branch={pull['head']['ref']}",
            "workflow_runs",
        )
        matching_runs = [
            run
            for run in runs
            if (run.get("head_repository") or {}).get("full_name") == self.repository
            and run["head_branch"] == pull["head"]["ref"]
        ]
        run = max(
            matching_runs,
            key=lambda item: (item["conclusion"] != "cancelled", item["run_number"]),
            default=None,
        )
        summary, jobs, green = self.summarize_ci_run(run)
        requested_reviewers = {}
        for event in paginate_api(f"repos/{self.repository}/issues/{pr_number}/timeline"):
            reviewer = event.get("requested_reviewer")
            if not reviewer or reviewer.get("type") == "Bot" or reviewer["login"].endswith("[bot]"):
                continue
            if event["event"] == "review_requested":
                requested_reviewers[reviewer["login"]] = True
            elif event["event"] == "review_request_removed":
                requested_reviewers.pop(reviewer["login"], None)
        behind = github_api(f"repos/{self.repository}/compare/{base['ref']}...{head}")["behind_by"]
        if summary:
            summary["attempt"] = run["run_attempt"]
        handed_over = bool(summary) and UPGRADE_OWNER_LINE.format(
            head=head[:12], run=summary["id"], attempt=summary["attempt"]
        ) in self.get_bot_comment_lines(pr_number)
        return {
            "pr": pull["number"],
            "head": head,
            "draft": bool(pull["draft"]),
            "conflict": pull["mergeable"] is False,
            "behind": behind,
            "run": summary,
            "jobs": jobs,
            "green": green,
            "needs_owner": any(label["name"] == UPGRADE_OWNER_LABEL for label in pull["labels"]),
            "handed_over": handed_over,
            "reviewers": list(requested_reviewers),
        }

    def stack(self):
        sglang, sglang_image = fetch_newest_image(SGLANG_UPSTREAM)
        vllm, vllm_image = fetch_newest_image(VLLM_UPSTREAM)
        pins = {
            "sglang": resolve_pinned_aiter(SGLANG_UPSTREAM, sglang),
            "vllm": resolve_pinned_aiter(VLLM_UPSTREAM, vllm),
        }
        compare_status = compare_aiter_commits(pins["sglang"], pins["vllm"])
        if compare_status == "diverged":
            raise ReleaseError(
                f"neither aiter commit is an ancestor of the other: SGLang {sglang} has {pins['sglang']}, "
                f"vLLM {vllm} has {pins['vllm']}"
            )
        source = "sglang" if compare_status == "behind" else "vllm"
        aiter = pins[source]
        if compare_aiter_commits(AITER_FLOOR, aiter) not in ("ahead", "identical"):
            source, aiter = "floor", AITER_FLOOR
        candidate_stack = {
            "sglang_image": sglang_image,
            "vllm_image": vllm_image,
            "aiter_image": sglang_image,
            "aiter": aiter,
        }
        current_stack = json.loads((self.root / "stack.json").read_text())
        return {
            "stack": candidate_stack,
            "changed": {key: current_stack.get(key) != value for key, value in candidate_stack.items()},
            "versions": {"sglang": sglang, "vllm": vllm},
            "aiter": {**pins, "floor": AITER_FLOOR, "from": source},
        }

    def get_tag_commit(self, version):
        name = f"refs/tags/{version}"
        refs = github_api(f"repos/{self.repository}/git/matching-refs/tags/{version}")
        ref = next((entry["object"] for entry in refs if entry["ref"] == name), None)
        if ref is None:
            return None
        if ref["type"] == "tag":
            ref = github_api(f"repos/{self.repository}/git/tags/{ref['sha']}")["object"]
        return ref["sha"]

    def list_version_drafts(self):
        releases = paginate_api(f"repos/{self.repository}/releases")
        return [release for release in releases if release["draft"] and release_version(release)]

    def find_version_draft(self, commit, version):
        if not VERSION_TAG_PATTERN.fullmatch(version):
            raise ReleaseError(f"{version} is not a version like v26.12.0")
        if self.get_tag_commit(version):
            raise ReleaseError(f"the tag {version} exists: that version is released")

        def holds_this_build(release):
            made_here = release_version(release) == version and release["target_commitish"] == commit
            return made_here and all(release_assets(release, version).values())

        drafts = self.list_version_drafts()
        kept = next((release for release in drafts if holds_this_build(release)), None)
        return kept, [release for release in drafts if release is not kept]

    def build(self, commit, version):
        kept, _ = self.find_version_draft(commit, version)
        built = {"version": version, "commit": commit, "release": kept and kept["id"], "dist": None}
        if kept:
            return {**built, **release_assets(kept, version)}
        out = Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()) / f"release-{version}"
        files = build_distributions(self.root, commit, version, out)
        names = distribution_names([file.name for file in files.values()], version)
        if not all(names.values()):
            left = ", ".join(sorted(file.name for file in files.values()))
            raise ReleaseError(f"the build left {left}: no {missing_labels(names)} of version {version[1:]}")
        verify_wheel(self.root, commit, version, files["wheel"])
        smoke_install(files["wheel"], version)
        return {**built, "dist": str(out), **names}

    def built_files(self, commit, version, dist):
        if dist is None:
            raise ReleaseError(
                f"no draft release of {version} at {commit[:12]} holds its files, and no built files were given"
            )
        names = distribution_names([path.name for path in Path(dist).iterdir()], version)
        if not all(names.values()):
            raise ReleaseError(f"{dist} has no {missing_labels(names)} of version {version[1:]}")
        files = [Path(dist) / names[kind] for kind in ("wheel", "sdist", "checksums")]
        listed = dict(line.split()[::-1] for line in files[2].read_text().splitlines())
        if listed != {file.name: file_sha256(file) for file in files[:2]}:
            raise ReleaseError(
                f"{files[2]} does not list the digests of {files[0].name} and {files[1].name} as they are"
            )
        return files

    def generated_notes(self, version, commit, previous):
        given = ["-f", f"tag_name={version}", "-f", f"target_commitish={commit}"]
        if previous:
            given += ["-f", f"previous_tag_name={previous}"]
        return github_api_call(f"repos/{self.repository}/releases/generate-notes", *given)["body"]

    def draft(self, commit, version, previous=None, dist=None):
        kept, superseded = self.find_version_draft(commit, version)
        files = [] if kept else self.built_files(commit, version, dist)
        generated = self.generated_notes(version, commit, previous)
        for release in superseded:
            run_gh("api", f"repos/{self.repository}/releases/{release['id']}", "-X", "DELETE")
        if kept is None:
            run_gh(
                "release", "create", version, "--repo", self.repository, "--draft", "--target", commit,
                "--title", version, "--notes", DRAFT_NOTES_PLACEHOLDER.format(version=version),
                *(str(file) for file in files),
            )  # fmt: skip
            kept, _ = self.find_version_draft(commit, version)
            if kept is None:
                raise ReleaseError(
                    f"the draft release {version} was created and is not listed with its files"
                )
        elif kept["tag_name"] != version:
            restored = run_gh(
                "api", f"repos/{self.repository}/releases/{kept['id']}", "-X", "PATCH", "-f", f"tag_name={version}"
            )  # fmt: skip
            kept = json.loads(restored)
        return {
            "version": version,
            "commit": commit,
            "release": kept["id"],
            "url": kept["html_url"],
            **release_assets(kept, version),
            "superseded": [release_version(release) for release in superseded],
            "generated_notes": generated,
        }

    def find_release(self, release_id, commit, version):
        release = github_api(f"repos/{self.repository}/releases/{release_id}")
        if (release_version(release), release["target_commitish"]) != (version, commit):
            raise ReleaseError(
                f"release {release_id} is {release['name'] or release['tag_name']} at "
                f"{release['target_commitish']}, not the draft of {version} at {commit}"
            )
        return release

    def credits(self, release_id, commit, version, generated_notes):
        """The authors are GitHub's to name, not the agent's: gh-aw's update_release escapes every @mention."""
        release = self.find_release(release_id, commit, version)
        if not release["draft"]:
            raise ReleaseError(f"release {version} is published: its notes are not changed")
        self.require_written_notes(release, version)
        generated = Path(generated_notes).read_text()
        authors = [login for login, _ in Counter(GENERATED_AUTHOR_PATTERN.findall(generated)).most_common()]
        parts = [release["body"].split(CREDITS_MARKER)[0].rstrip(), CREDITS_MARKER]
        if authors:
            *others, last = [f"@{login}" for login in authors]
            named = f"{', '.join(others)} and {last}" if others else last
            parts += ["### Thanks", f"Thanks to {named} for their contributions."]
        if newcomers := FIRST_CONTRIBUTION_PATTERN.findall(generated):
            parts.append("### New Contributors")
            parts.append(
                "\n".join(f"- @{login} made their first contribution in #{pull}" for login, pull in newcomers)
            )
        parts += FULL_CHANGELOG_PATTERN.findall(generated)
        body = "\n\n".join(parts) + "\n"
        run_gh("api", f"repos/{self.repository}/releases/{release_id}", "-X", "PATCH", "-f", f"body={body}")
        return {"release": release_id, "authors": authors}

    def require_written_notes(self, release, version):
        if (release["body"] or "").strip() in ("", DRAFT_NOTES_PLACEHOLDER.format(version=version)):
            raise ReleaseError(f"the notes of the draft release {version} are not written")

    def publish(self, release_id, commit, version):
        environment = github_api(f"repos/{self.repository}/environments/{RELEASE_ENVIRONMENT}")
        reviewers = [
            reviewer
            for rule in environment.get("protection_rules") or []
            if rule["type"] == "required_reviewers"
            for reviewer in rule["reviewers"]
        ]
        if not reviewers:
            raise ReleaseError(
                f"the environment {RELEASE_ENVIRONMENT} has no required reviewers, so nobody approved this "
                "release; nothing is published"
            )
        release = self.find_release(release_id, commit, version)
        assets = release_assets(release, version)
        result = {
            "published": True,
            "version": version,
            "commit": commit,
            "url": release["html_url"],
            **assets,
        }
        if not release["draft"]:
            return result
        self.require_written_notes(release, version)
        if not all(assets.values()):
            raise ReleaseError(
                f"the draft release {version} has no {missing_labels(assets)} of version {version[1:]}"
            )
        if self.get_tag_commit(version):
            raise ReleaseError(f"the tag {version} exists: that version is released")
        published = run_gh(
            "api", f"repos/{self.repository}/releases/{release_id}", "-X", "PATCH",
            "-f", f"tag_name={version}", "-F", "draft=false",
        )  # fmt: skip
        return {**result, "url": json.loads(published)["html_url"]}

    def find_kernels_snapshot(self, site_commit, end, successful_run):
        published = run_git(self.root, "log", "--format=%H", site_commit, "--", KERNELS_SECTION_PATH)
        for site in published.split():
            section = read_site_json(self.root, site, KERNELS_SECTION_PATH)
            last_run = section.get("last_run") or {}
            built_from = last_run.get("commit")
            if built_from and is_ancestor(self.root, built_from, end):
                if not successful_run(last_run.get("run_url")):
                    continue
                data = read_site_json(self.root, site, KERNELS_DATA_PATH)
                if data["commit"] != built_from:
                    continue
                found = {
                    "site_data": site,
                    "exact": data["commit"] == end,
                    "run_url": last_run.get("run_url"),
                }
                return {**data, **found}
        return None

    def measured_models(self, site_commit, end, successful_run):
        listed = run_git(self.root, "ls-tree", "-r", "--name-only", site_commit, "--", E2E_RUNS_DIR)
        pair, candidates, reached = load_e2e_pairing(), [], {}
        server = os.environ.get("GITHUB_SERVER_URL") or "https://github.com"

        def reaches_end(sha):
            if sha not in reached:
                reached[sha] = is_ancestor(self.root, sha, end)
            return reached[sha]

        for path in filter(E2E_RESULTS_PATTERN.fullmatch, listed.splitlines()):
            results = read_site_json(self.root, site_commit, path)
            try:
                run, paired = results["run"], pair(results)
                group = "/".join(results[part]["id"] for part in ("model", "target", "framework"))
                if not paired["complete"] or run.get("source_dirty") or not run.get("aklr_sha"):
                    continue
                measured = {
                    "group": group,
                    "model": results["model"].get("display_name") or results["model"]["id"],
                    "target": results["target"]["id"],
                    "framework": results["framework"]["id"],
                    "run_id": str(run["id"]),
                    "run_url": f"{server}/{self.repository}/actions/runs/{run['id']}",
                    "aklr_sha": run["aklr_sha"],
                    "image": (run.get("image") or {}).get("run"),
                    "measured_at": run.get("finished_at"),
                    **{field: paired[field] for field in E2E_SUMMARY_FIELDS},
                }
            except (KeyError, TypeError, ValueError) as error:
                raise ReleaseError(f"{path} at {site_commit[:12]} is not an e2e result: {error!r}") from error
            candidates.append(measured)
        newest = {}
        for measured in sorted(candidates, key=lambda row: row["measured_at"] or "", reverse=True):
            group = measured["group"]
            if group in newest or not reaches_end(measured["aklr_sha"]):
                continue
            if successful_run(measured["run_url"]):
                newest[group] = measured
        return [newest[group] for group in sorted(newest)]

    def perf(self, commit, site_data=SITE_DATA_REF, artifacts=None):
        site_commit = resolve_commit(self.root, site_data)
        measured = {
            "commit": commit,
            "site_data": site_commit,
            "models": [],
            "kernels": None,
            "validation": summarize_validation_reports(artifacts, commit),
        }
        if site_commit is None:
            return measured
        end = resolve_commit(self.root, commit)
        if end is None:
            raise ReleaseError(f"{commit} is not a commit of this checkout")
        server = os.environ.get("GITHUB_SERVER_URL") or "https://github.com"
        prefix = f"{server}/{self.repository}/actions/runs/"

        @cache
        def successful_run(url):
            if not url or not url.startswith(prefix):
                return False
            run_id = url[len(prefix) :]
            if not re.fullmatch(r"[0-9]+", run_id):
                return False
            try:
                run = github_api(f"repos/{self.repository}/actions/runs/{run_id}")
            except subprocess.CalledProcessError as error:
                if "HTTP 404" in error_text(error):
                    return False
                raise
            return run["status"] == "completed" and run["conclusion"] == "success"

        snapshot = self.find_kernels_snapshot(site_commit, end, successful_run)
        return {
            **measured,
            "models": self.measured_models(site_commit, end, successful_run),
            "kernels": snapshot and summarize_kernels(snapshot),
        }

    def report(self, run_id):
        run = github_api(f"repos/{self.repository}/actions/runs/{run_id}")
        if self.summarize_ci_run(run)[2]:
            raise ReleaseError(f"AKLR-CI run {run_id} is green; there is nothing to report")
        issues = paginate_api(f"repos/{self.repository}/issues?state=open&labels={RELEASE_ISSUE_LABEL}")
        reported = [issue for issue in issues if run["html_url"] in (issue["body"] or "")]
        if reported:
            return {"reported": False, "issue": reported[0]["number"], "url": reported[0]["html_url"]}
        rows = [
            f"| `{job['name']}` | {job['conclusion'] or job['status']} | "
            f"{', '.join(step['name'] for step in job.get('steps') or [] if step['conclusion'] == 'failure')} |"
            for job in self.list_ci_jobs(run_id)
            if job["conclusion"] not in ("success", "skipped")
        ]
        body = "\n".join(
            [
                f"`AKLR-CI` validated `{run['head_branch']}` at {run['head_sha']} for a release and the run "
                f"is not green: {run['html_url']}",
                "",
                "| Job | Result | Failed steps |",
                "|---|---|---|",
                *rows,
                "",
                f"The failed steps' logs: `gh run view {run_id} --log-failed`.",
                "",
                f"No release is drafted. Fix `{run['head_branch']}` through a normal pull request, then start "
                f"the release again: `gh workflow run {RELEASE_WORKFLOW} -f now=true`.",
            ]
        )
        title = VALIDATION_FAILED_TITLE.format(branch=run["head_branch"], commit=run["head_sha"][:12])
        created = json.loads(
            run_gh(
                "api",
                f"repos/{self.repository}/issues",
                "-f",
                f"title={title}",
                "-f",
                f"body={body}",
                "-f",
                f"labels[]={RELEASE_ISSUE_LABEL}",
            )  # fmt: skip
        )
        return {"reported": True, "issue": created["number"], "url": created["html_url"]}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="The fortnightly release and the stack upgrade: timing, stack, status and publishing."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    release_phase_parser = subparsers.add_parser("release-phase", help="what a release run is for")
    release_phase_parser.add_argument("--now", action="store_true", help="release now, whatever the day")
    release_phase_parser.add_argument("--run", type=int, help="the AKLR-CI run that started this run")
    upgrade_phase_parser = subparsers.add_parser("upgrade-phase", help="what a stack upgrade run is for")
    upgrade_phase_parser.add_argument("--branch", help="the head branch of the AKLR-CI run that started it")
    for command in (release_phase_parser, upgrade_phase_parser):
        command.add_argument("--today", type=date.fromisoformat, help="take this day for today (a trial run)")
        command.add_argument(
            "--event", help="the event that started the run; $GITHUB_EVENT_NAME when not given"
        )
    subparsers.add_parser(
        "stack", help="the newest release images and their aiter, as stack.json would hold them"
    )
    subparsers.add_parser("status").add_argument("--pr", required=True, type=int)
    build_parser = subparsers.add_parser(
        "build", help="build and check a commit's wheel and source distribution, unless its draft holds them"
    )
    draft_parser = subparsers.add_parser("draft", help="draft a commit's release with the files built for it")
    draft_parser.add_argument("--previous", help="the newest version tag before this release")
    draft_parser.add_argument("--dist", help="the folder the build left its files in")
    credits_parser = subparsers.add_parser(
        "credits", help="end the draft's notes with the authors GitHub's generated notes name"
    )
    credits_parser.add_argument("--generated-notes", required=True, help="the notes GitHub generated")
    publish_parser = subparsers.add_parser("publish", help="publish the approved draft release")
    for command in (credits_parser, publish_parser):
        command.add_argument("--release", required=True, type=int, help="the draft release's id")
    for command in (build_parser, draft_parser, credits_parser, publish_parser):
        command.add_argument("--commit", required=True)
        command.add_argument("--version", required=True)
    perf_parser = subparsers.add_parser(
        "perf", help="what CI measured for a commit: its models end to end, its kernels, its reports"
    )
    perf_parser.add_argument("--commit", required=True)
    perf_parser.add_argument("--site-data", default=SITE_DATA_REF, help="the ref of the site-data branch")
    perf_parser.add_argument("--artifacts", help="the folder of the green run's validation reports")
    subparsers.add_parser("report", help="open the issue for a validation that is not green").add_argument(
        "--run", required=True, type=int
    )
    args = parser.parse_args(argv)
    try:
        repository = os.environ.get("GITHUB_REPOSITORY") or run_gh(
            "repo", "view", "--json", "nameWithOwner", "--jq", ".nameWithOwner"
        )
        release = ReleaseManager(repository.strip())
        event = getattr(args, "event", None) or os.environ.get("GITHUB_EVENT_NAME") or "workflow_dispatch"
        result = {
            "release-phase": lambda: release.release_phase(event, args.run, args.now, args.today),
            "upgrade-phase": lambda: release.upgrade_phase(event, args.branch, args.today),
            "stack": release.stack,
            "status": lambda: release.status(args.pr),
            "build": lambda: release.build(args.commit, args.version),
            "draft": lambda: release.draft(args.commit, args.version, args.previous, args.dist),
            "perf": lambda: release.perf(args.commit, args.site_data, args.artifacts),
            "credits": lambda: release.credits(args.release, args.commit, args.version, args.generated_notes),
            "publish": lambda: release.publish(args.release, args.commit, args.version),
            "report": lambda: release.report(args.run),
        }[args.command]()
    except (ReleaseError, subprocess.CalledProcessError) as error:
        print(f"release.py {args.command}: {error_text(error)}", file=sys.stderr)
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
