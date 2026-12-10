import argparse
import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = SCRIPT_DIR.parent / "RESOURCES.md"
REPO_ROOT = SCRIPT_DIR.parents[3]
BEIJING_TZ = timezone(timedelta(hours=8))
RELEASE_PERIOD_DAYS = 14
UPGRADE_WINDOW_DAYS = 7
AITER_FLOOR = "a6c759b1fc700cbe856ebc57770c549ac010ea3b"
UPGRADE_LABEL, UPGRADE_BRANCH_PREFIX = "upgrade-stack", "upgrade-stack/"
UPGRADE_BRANCH_PATTERN = re.compile(rf"{re.escape(UPGRADE_BRANCH_PREFIX)}.+")
CI_WORKFLOW, GPU_JOBS = "ci.yaml", ("aiter-test", "sglang-test", "vllm-test")
SHEPHERD_APP_LOGIN = "aklr-shepherd[bot]"
BOT_LOGINS = (SHEPHERD_APP_LOGIN, "github-actions[bot]")
UPGRADE_GREEN_LINE = "Stack upgrade: CI is green on {head}"
VERSION_TAG_PATTERN = re.compile(r"v(\d+)\.(\d+)\.(\d+)")
RELEASE_WORKFLOW, RELEASE_ENVIRONMENT, RELEASE_ISSUE_LABEL = (
    "fortnightly-release.lock.yml",
    "release-approval",
    "release",
)
DRAFT_NOTES_PLACEHOLDER = "The notes of {version} are not written yet."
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


def build_wheel(root, commit, version, out):
    with tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp) / "aklr"
        run_git(root, "worktree", "add", "--detach", str(tree), commit)
        try:
            if not run_git(root, "tag", "--list", version).strip():
                run_git(root, "tag", version, commit)
            sanitized_env = {name: value for name, value in os.environ.items() if not name.endswith("_TOKEN")}
            command = [sys.executable, "-m", "build", "--wheel", "--outdir", str(out), str(tree)]
            subprocess.run(command, check=True, stdout=sys.stderr, env=sanitized_env)
        finally:
            run_git(root, "worktree", "remove", "--force", str(tree))
    wheels = sorted(Path(out).glob("*.whl"))
    if len(wheels) != 1:
        raise ReleaseError(f"the build left {len(wheels)} wheels in {out}")
    return wheels[0]


def github_api(path):
    return json.loads(run_gh("api", path))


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


def load_release_anchor(config=DEFAULT_CONFIG_PATH):
    import yaml

    front = yaml.safe_load(Path(config).read_text().split("\n---\n")[0]) or {}
    value = (front.get("release") or {}).get("anchor")
    if value is None:
        raise ReleaseError(f"{config} has no release.anchor")
    value = value if isinstance(value, date) else date.fromisoformat(str(value))
    return value


def published_date(release):
    return (
        datetime.fromisoformat(release["published_at"].replace("Z", "+00:00")).astimezone(BEIJING_TZ).date()
    )


def version_numbers(version):
    return tuple(int(part) for part in VERSION_TAG_PATTERN.fullmatch(version).groups())


def find_wheel(release, version):
    names = [asset["name"] for asset in release["assets"]]
    wheels = [name for name in names if name.startswith(f"aklr-{version[1:]}-") and name.endswith(".whl")]
    return wheels[0] if wheels else None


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
    def __init__(self, repository, root=REPO_ROOT, config=DEFAULT_CONFIG_PATH):
        self.repository, self.root, self.config = repository, Path(root), config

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
        if not release_now:
            release_date = self.next_release_date(day)
            window_open_date = release_date - timedelta(days=1)
            if day < window_open_date:
                return {
                    **off,
                    "reason": f"{release_date} is the next release day; its validation starts on {window_open_date}",
                }
            published = [
                release["tag_name"]
                for release in paginate_api(f"repos/{self.repository}/releases")
                if VERSION_TAG_PATTERN.fullmatch(release["tag_name"])
                and release["published_at"]
                and published_date(release) >= window_open_date
            ]
            if published:
                return {**off, "reason": f"{published[0]} is the release of the release day {release_date}"}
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
        release_date = self.next_release_date(day)
        return {
            **validated,
            "phase": "draft",
            "version": self.next_version(release_date if (release_date - day).days <= 1 else day, tags),
            "previous": max(tags, key=version_numbers, default=None),
            "reason": f"AKLR-CI run {run['id']} is green on {commit[:12]}",
        }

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
            day = day or beijing_today()
            release_date = self.next_release_date(day)
            if (release_date - day).days >= UPGRADE_WINDOW_DAYS:
                return {
                    **off,
                    "reason": f"{release_date}, the next release day, is a week or more away; "
                    "the timer looks upstream in the week before a release day",
                }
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

    def next_release_date(self, day):
        anchor_date = load_release_anchor(self.config)
        days = (day - anchor_date).days
        return anchor_date + timedelta(days=max(0, -(-days // RELEASE_PERIOD_DAYS)) * RELEASE_PERIOD_DAYS)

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
        return {
            "pr": pull["number"],
            "head": head,
            "draft": bool(pull["draft"]),
            "conflict": pull["mergeable"] is False,
            "behind": behind,
            "run": summary,
            "jobs": jobs,
            "green": green,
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
        return [
            release
            for release in releases
            if release["draft"] and VERSION_TAG_PATTERN.fullmatch(release["tag_name"])
        ]

    def draft(self, commit, version):
        if not VERSION_TAG_PATTERN.fullmatch(version):
            raise ReleaseError(f"{version} is not a version like v26.12.0")
        if self.get_tag_commit(version):
            raise ReleaseError(f"the tag {version} exists: that version is released")

        def is_this_draft(release):
            made_here = release["tag_name"] == version and release["target_commitish"] == commit
            return made_here and find_wheel(release, version)

        drafts = self.list_version_drafts()
        kept = next((release for release in drafts if is_this_draft(release)), None)
        superseded = [release for release in drafts if release is not kept]
        if kept is None:
            out = Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()) / f"release-{version}"
            wheel = build_wheel(self.root, commit, version, out)
            if not wheel.name.startswith(f"aklr-{version[1:]}-"):
                raise ReleaseError(f"the wheel is {wheel.name}, not version {version[1:]}")
        for release in superseded:
            run_gh("api", f"repos/{self.repository}/releases/{release['id']}", "-X", "DELETE")
        if kept is None:
            run_gh(
                "release", "create", version, "--repo", self.repository, "--draft", "--target", commit,
                "--title", version, "--notes", DRAFT_NOTES_PLACEHOLDER.format(version=version), str(wheel),
            )  # fmt: skip
            kept = next((release for release in self.list_version_drafts() if is_this_draft(release)), None)
            if kept is None:
                raise ReleaseError(f"the draft release {version} was created and is not listed")
        return {
            "version": version,
            "commit": commit,
            "release": kept["id"],
            "url": kept["html_url"],
            "wheel": find_wheel(kept, version),
            "superseded": [release["tag_name"] for release in superseded],
        }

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
        release = github_api(f"repos/{self.repository}/releases/{release_id}")
        if (release["tag_name"], release["target_commitish"]) != (version, commit):
            raise ReleaseError(
                f"release {release_id} is {release['tag_name']} at {release['target_commitish']}, not the "
                f"draft of {version} at {commit}"
            )
        wheel = find_wheel(release, version)
        result = {
            "published": True,
            "version": version,
            "commit": commit,
            "url": release["html_url"],
            "wheel": wheel,
        }
        if not release["draft"]:
            return result
        if (release["body"] or "").strip() in ("", DRAFT_NOTES_PLACEHOLDER.format(version=version)):
            raise ReleaseError(f"the notes of the draft release {version} are not written")
        if not wheel:
            raise ReleaseError(f"the draft release {version} has no wheel of version {version[1:]}")
        if self.get_tag_commit(version):
            raise ReleaseError(f"the tag {version} exists: that version is released")
        published = run_gh(
            "api", f"repos/{self.repository}/releases/{release_id}", "-X", "PATCH", "-F", "draft=false"
        )
        return {**result, "url": json.loads(published)["html_url"]}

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
        description="The fortnightly release and the stack upgrade: calendar, stack, status and publishing."
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="RESOURCES.md, whose front matter holds release.anchor",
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
    draft_parser = subparsers.add_parser("draft", help="build the wheel of a commit and draft its release")
    publish_parser = subparsers.add_parser("publish", help="publish the approved draft release")
    publish_parser.add_argument("--release", required=True, type=int, help="the draft release's id")
    for command in (draft_parser, publish_parser):
        command.add_argument("--commit", required=True)
        command.add_argument("--version", required=True)
    subparsers.add_parser("report", help="open the issue for a validation that is not green").add_argument(
        "--run", required=True, type=int
    )
    args = parser.parse_args(argv)
    try:
        repository = os.environ.get("GITHUB_REPOSITORY") or run_gh(
            "repo", "view", "--json", "nameWithOwner", "--jq", ".nameWithOwner"
        )
        release = ReleaseManager(repository.strip(), config=args.config)
        event = getattr(args, "event", None) or os.environ.get("GITHUB_EVENT_NAME") or "workflow_dispatch"
        result = {
            "release-phase": lambda: release.release_phase(event, args.run, args.now, args.today),
            "upgrade-phase": lambda: release.upgrade_phase(event, args.branch, args.today),
            "stack": release.stack,
            "status": lambda: release.status(args.pr),
            "draft": lambda: release.draft(args.commit, args.version),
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
