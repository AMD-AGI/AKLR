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
RELEASE_LABEL, RELEASE_BRANCH_PREFIX, RELEASE_NOTES_FILE = "release", "release/", "RELEASE-NOTES.md"
UPGRADE_LABEL, UPGRADE_BRANCH_PREFIX = "upgrade-stack", "upgrade-stack/"
CI_WORKFLOW, GPU_JOBS = "ci.yaml", ("aiter-test", "sglang-test", "vllm-test")
HEAD_BRANCH_PATTERNS = {
    RELEASE_LABEL: re.compile(rf"{re.escape(RELEASE_BRANCH_PREFIX)}v\d+\.\d+\.\d+"),
    UPGRADE_LABEL: re.compile(rf"{re.escape(UPGRADE_BRANCH_PREFIX)}.+"),
}
BOT_LOGINS = ("aklr-shepherd[bot]", "github-actions[bot]")
RELEASE_GREEN_LINE = "Release {version}: CI is green on {head}"
UPGRADE_GREEN_LINE = "Stack upgrade: CI is green on {head}"
PUBLISH_FAILED_PREFIX = "Release {version} could not be published"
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


def pr_created_date(pull):
    return datetime.fromisoformat(pull["createdAt"].replace("Z", "+00:00")).astimezone(BEIJING_TZ).date()


def extract_notes_section(text, version):
    lines = text.splitlines()
    starts = [index for index, line in enumerate(lines) if line.startswith("## ")]
    for position, start in enumerate(starts):
        if re.fullmatch(rf"## {re.escape(version)}(\s.*)?", lines[start]):
            end = starts[position + 1] if position + 1 < len(starts) else len(lines)
            return lines[start], "\n".join(lines[start + 1 : end]).strip("\n") + "\n"
    raise ReleaseError(f"{RELEASE_NOTES_FILE} has no section for {version}")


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

    def list_pulls(self, label=RELEASE_LABEL):
        fields = "number,state,headRefName,headRefOid,isCrossRepository,createdAt"
        listed = run_gh(
            "pr", "list", "--repo", self.repository, "--state", "all", "--label", label,
            "--json", fields, "--limit", "1000",
        )  # fmt: skip
        repo_pulls = [pull for pull in json.loads(listed) if not pull["isCrossRepository"]]
        return [pull for pull in repo_pulls if HEAD_BRANCH_PATTERNS[label].fullmatch(pull["headRefName"])]

    def get_bot_comment_lines(self, pr_number):
        comments = paginate_api(f"repos/{self.repository}/issues/{pr_number}/comments")
        bot_comments = [
            comment["body"] or "" for comment in comments if comment["user"]["login"] in BOT_LOGINS
        ]
        return {line.strip() for body in bot_comments for line in body.splitlines()}

    def next_version(self, day):
        prefix = f"v{day.year % 100:02d}.{day.month}."
        names = [tag["name"] for tag in paginate_api(f"repos/{self.repository}/tags")]
        taken = [int(name[len(prefix) :]) for name in names if re.fullmatch(rf"{re.escape(prefix)}\d+", name)]
        return f"{prefix}{max(taken, default=-1) + 1}"

    def should_announce_green(self, pr_number, version=None):
        status = self.status(pr_number)
        head = status["head"][:12]
        line = (
            RELEASE_GREEN_LINE.format(version=version, head=head)
            if version
            else UPGRADE_GREEN_LINE.format(head=head)
        )
        return status["green"] and line not in self.get_bot_comment_lines(pr_number)

    def _build_release_update_result(self, pull, reason):
        version = pull["headRefName"].removeprefix(RELEASE_BRANCH_PREFIX)
        return {
            "phase": "update",
            "version": version,
            "date": None,
            "pr": pull["number"],
            "superseded": [],
            "announce_green": self.should_announce_green(pull["number"], version),
            "reason": reason,
        }

    def release_phase(self, event, branch=None, opening=False, day=None):
        day = day or beijing_today()
        pulls = self.list_pulls()
        opened = sorted((pull for pull in pulls if pull["state"] == "OPEN"), key=lambda pull: pull["number"])
        off = {
            "phase": "off",
            "version": None,
            "date": None,
            "pr": None,
            "superseded": [],
            "announce_green": False,
        }
        if event == "workflow_run":
            matching_pulls = [pull for pull in opened if pull["headRefName"] == branch]
            if not matching_pulls:
                return {**off, "reason": f"{branch} is not the branch of an open release pull request"}
            return self._build_release_update_result(
                matching_pulls[-1],
                f"AKLR-CI finished on {branch}, the branch of #{matching_pulls[-1]['number']}",
            )
        if opening:
            if opened:
                last = opened[-1]
                return {
                    **off,
                    "reason": f"#{last['number']} ({last['headRefName']}) is open; one release at a time",
                }
            open_phase = {**off, "phase": "open", "version": self.next_version(day), "date": day.isoformat()}
            return {**open_phase, "reason": "a release was asked for by hand"}
        release_date = self.next_release_date(day)
        window_open_date = release_date - timedelta(days=1)
        if day >= window_open_date and not any(pr_created_date(pull) >= window_open_date for pull in pulls):
            return {
                **off,
                "phase": "open",
                "version": self.next_version(release_date),
                "date": release_date.isoformat(),
                "superseded": [pull["number"] for pull in opened],
                "reason": f"{release_date} is a release day and no release pull request was opened since {window_open_date}",
            }
        if opened:
            return self._build_release_update_result(opened[-1], f"#{opened[-1]['number']} is open")
        if day >= window_open_date:
            return {
                **off,
                "reason": f"the release pull request of {release_date} was opened and is not open now",
            }
        return {**off, "reason": f"no release pull request is open; the next opens on {window_open_date}"}

    def upgrade_phase(self, event, branch=None, day=None):
        pulls = self.list_pulls(UPGRADE_LABEL)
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
        jobs = dict.fromkeys(GPU_JOBS)
        if run:
            for job in paginate_api(
                f"repos/{self.repository}/actions/runs/{run['id']}/jobs?filter=latest", "jobs"
            ):
                if job["name"] in jobs:
                    jobs[job["name"]] = job["conclusion"]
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
            "run": run
            and {
                "id": run["id"],
                "url": run["html_url"],
                "status": run["status"],
                "conclusion": run["conclusion"],
            },
            "jobs": jobs,
            "green": bool(run)
            and run["conclusion"] == "success"
            and all(conclusion == "success" for conclusion in jobs.values()),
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

    def post_comment(self, pr_number, body):
        run_gh("api", f"repos/{self.repository}/issues/{pr_number}/comments", "-f", f"body={body}")

    def get_tag_commit(self, version):
        name = f"refs/tags/{version}"
        refs = github_api(f"repos/{self.repository}/git/matching-refs/tags/{version}")
        ref = next((entry["object"] for entry in refs if entry["ref"] == name), None)
        if ref is None:
            return None
        if ref["type"] == "tag":
            ref = github_api(f"repos/{self.repository}/git/tags/{ref['sha']}")["object"]
        return ref["sha"]

    def publish(self, pr_number):
        pull, base_result = (
            github_api(f"repos/{self.repository}/pulls/{pr_number}"),
            {"published": False, "pr": pr_number},
        )
        ref, base = pull["head"]["ref"], pull["base"]
        is_same_repo = (pull["head"]["repo"] or {}).get("full_name") == self.repository
        labeled = RELEASE_LABEL in [label["name"] for label in pull["labels"]]
        on_default = base["ref"] == base["repo"]["default_branch"]
        if not (
            is_same_repo and labeled and on_default and HEAD_BRANCH_PATTERNS[RELEASE_LABEL].fullmatch(ref)
        ):
            return {
                **base_result,
                "reason": f"#{pr_number} is not a release pull request into the default branch",
            }
        version = ref.removeprefix(RELEASE_BRANCH_PREFIX)
        base_result["version"] = version
        if not pull["merged"]:
            return {**base_result, "reason": "the pull request is not merged"}
        commit = pull["merge_commit_sha"]
        wheel, wheel_prefix = None, f"aklr-{version[1:]}-"
        try:
            body = extract_notes_section(
                run_git(self.root, "show", f"{commit}:{RELEASE_NOTES_FILE}"), version
            )[1]
            existing_tag_sha = self.get_tag_commit(version)
            if existing_tag_sha not in (None, commit):
                raise ReleaseError(
                    f"the tag {version} exists at {existing_tag_sha}, not at the merge commit {commit}"
                )
            try:
                existing_release = json.loads(
                    run_gh("release", "view", version, "--repo", self.repository, "--json", "assets")
                )
            except subprocess.CalledProcessError:
                existing_release = None
            assets = [asset["name"] for asset in existing_release["assets"]] if existing_release else []
            if not any(asset.startswith(wheel_prefix) and asset.endswith(".whl") for asset in assets):
                out = Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()) / f"release-{version}"
                wheel = build_wheel(self.root, commit, version, out)
                if not wheel.name.startswith(wheel_prefix):
                    raise ReleaseError(f"the wheel is {wheel.name}, not version {version[1:]}")
        except (ReleaseError, subprocess.CalledProcessError) as error:
            self.post_comment(
                pr_number, f"{PUBLISH_FAILED_PREFIX.format(version=version)}: {error_text(error)}"
            )
            raise ReleaseError(error_text(error)) from error
        if existing_tag_sha is None:
            run_gh(
                "api", f"repos/{self.repository}/git/refs", "-f", f"ref=refs/tags/{version}", "-f", f"sha={commit}"
            )  # fmt: skip
        if existing_release is None:
            with tempfile.TemporaryDirectory() as tmp:
                notes = Path(tmp) / "notes.md"
                notes.write_text(body)
                run_gh(
                    "release", "create", version, "--repo", self.repository, "--verify-tag", "--title", version,
                    "--notes-file", str(notes), str(wheel),
                )  # fmt: skip
        elif wheel:
            run_gh("release", "upload", version, str(wheel), "--repo", self.repository)
        wheels = [wheel.name] if wheel else [asset for asset in assets if asset.startswith(wheel_prefix)]
        return {
            "published": True,
            "version": version,
            "pr": pr_number,
            "commit": commit,
            "wheel": wheels[0],
        }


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
    release_phase_parser.add_argument("--open", action="store_true", help="open a release pull request now")
    upgrade_phase_parser = subparsers.add_parser("upgrade-phase", help="what a stack upgrade run is for")
    for command in (release_phase_parser, upgrade_phase_parser):
        command.add_argument("--today", type=date.fromisoformat, help="take this day for today (a trial run)")
        command.add_argument(
            "--event", help="the event that started the run; $GITHUB_EVENT_NAME when not given"
        )
        command.add_argument("--branch", help="the head branch of the AKLR-CI run that started it")
    subparsers.add_parser(
        "stack", help="the newest release images and their aiter, as stack.json would hold them"
    )
    subparsers.add_parser("status").add_argument("--pr", required=True, type=int)
    subparsers.add_parser(
        "publish", help="tag, build and release a merged release pull request"
    ).add_argument("--pr", required=True, type=int)
    args = parser.parse_args(argv)
    try:
        repository = os.environ.get("GITHUB_REPOSITORY") or run_gh(
            "repo", "view", "--json", "nameWithOwner", "--jq", ".nameWithOwner"
        )
        release = ReleaseManager(repository.strip(), config=args.config)
        event = getattr(args, "event", None) or os.environ.get("GITHUB_EVENT_NAME") or "workflow_dispatch"
        result = {
            "release-phase": lambda: release.release_phase(event, args.branch, args.open, args.today),
            "upgrade-phase": lambda: release.upgrade_phase(event, args.branch, args.today),
            "stack": release.stack,
            "status": lambda: release.status(args.pr),
            "publish": lambda: release.publish(args.pr),
        }[args.command]()
    except (ReleaseError, subprocess.CalledProcessError) as error:
        print(f"release.py {args.command}: {error_text(error)}", file=sys.stderr)
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
