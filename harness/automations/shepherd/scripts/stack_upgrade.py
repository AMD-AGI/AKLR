# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import base64
import json
import os
import re
import subprocess
import sys
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[3]
BEIJING_TZ = timezone(timedelta(hours=8))
ANCHOR_FRIDAY = date(2026, 12, 11)
AITER_FLOOR = "77ba72b7061a3c76c4f726a50e8edfd2fe2a80e7"
UPGRADE_LABEL, UPGRADE_BRANCH_PREFIX = "upgrade-stack", "upgrade-stack/"
UPGRADE_BRANCH_PATTERN = re.compile(rf"{re.escape(UPGRADE_BRANCH_PREFIX)}.+")
CI_WORKFLOW, GPU_JOBS = "ci.yaml", ("aiter / speed", "sglang / speed", "vllm / speed")
LABEL_ONLY_JOB = "result (label)"  # of a run that a label other than ci:eval started: it checks nothing
SHEPHERD_APP_LOGIN = "aklr-shepherd[bot]"
BOT_LOGINS = (SHEPHERD_APP_LOGIN, "github-actions[bot]")
UPGRADE_GREEN_LINE = "Stack upgrade: CI is green on {head}"
UPGRADE_OWNER_LABEL = "shepherd:needs-owner"
UPGRADE_OWNER_LINE = "Stack upgrade: needs an owner on {head}, run {run} attempt {attempt}"
DOCKER_HUB_TAGS_URL = "https://hub.docker.com/v2/repositories/{image}/tags?page_size=100&name={name}"
RAW_GITHUB_FILE_URL = "https://raw.githubusercontent.com/{repository}/{tag}/{path}"
AITER_REPO = "ROCm/aiter"
SGLANG_UPSTREAMS = {
    arch: {
        "image": "lmsysorg/sglang",
        "tag_query": f"rocm10-{machine}",
        "tag_pattern": re.compile(rf"v(\d+)\.(\d+)\.(\d+)-rocm10-{machine}"),
        "repository": "sgl-project/sglang",
        "dockerfile_path": "docker/rocm.Dockerfile",
        "stage": f"{arch}-rocm1000",
        "aiter_pin_pattern": re.compile(r'AITER_COMMIT_DEFAULT="?([^"\s]+)'),
    }
    for arch, machine in (("gfx942", "mi30x"), ("gfx950", "mi35x"))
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


class UpgradeError(Exception):
    pass


def run_gh(*command):
    return subprocess.run(["gh", *command], capture_output=True, text=True, check=True).stdout


def http_get(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read().decode()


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


def is_fortnightly_week(day):
    return ((day - ANCHOR_FRIDAY).days // 7) % 2 == 0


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
        raise UpgradeError(f"{source['image']} has no release tag of {source['tag_query']}")
    numbers, tag = max(found, key=lambda pair: pair[0])
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", tag.get("digest") or ""):
        raise UpgradeError(f"{source['image']}:{tag['name']} has no digest")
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
            raise UpgradeError(f"{source_location} has no stage {source['stage']}")
        text = stage[0]
    pins = set(source["aiter_pin_pattern"].findall(text))
    if len(pins) != 1:
        raise UpgradeError(f"{source_location} pins aiter {len(pins)} times where one pin was expected")
    (pin,) = pins
    if re.fullmatch(r"[0-9a-f]{40}", pin):
        return pin
    try:
        ref = fetch_upstream_api(f"repos/{AITER_REPO}/git/ref/tags/{pin}")["object"]
        if ref["type"] == "tag":
            ref = fetch_upstream_api(f"repos/{AITER_REPO}/git/tags/{ref['sha']}")["object"]
    except Exception as error:
        raise UpgradeError(
            f"{source_location} pins aiter at {pin}, neither a commit nor a tag of {AITER_REPO}: {error_text(error)}"
        ) from error
    return ref["sha"]


def compare_aiter_commits(base, head):
    return (
        "identical"
        if base == head
        else fetch_upstream_api(f"repos/{AITER_REPO}/compare/{base}...{head}")["status"]
    )


class StackUpgrade:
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
        # a plugin that the new stack does not change is not evaluated, and without ci:eval none is
        green = (
            run["conclusion"] == "success"
            and "success" in jobs.values()
            and set(jobs.values()) <= {"success", "skipped", None}
        )
        return summary, jobs, green

    def list_ci_jobs(self, run_id):
        return paginate_api(f"repos/{self.repository}/actions/runs/{run_id}/jobs?filter=latest", "jobs")

    def is_label_only(self, run):
        return any(job["name"] == LABEL_ONLY_JOB for job in self.list_ci_jobs(run["id"]))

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
            return {**update_phase, "reason": f"ci finished on {branch}, the branch of #{pr_number}"}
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
        matching_runs.sort(key=lambda item: (item["conclusion"] == "cancelled", -item["run_number"]))
        run = next((item for item in matching_runs if not self.is_label_only(item)), None)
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
        found = {arch: fetch_newest_image(source) for arch, source in SGLANG_UPSTREAMS.items()}
        sglang_releases = {release for release, _ in found.values()}
        if len(sglang_releases) != 1:
            raise UpgradeError(f"SGLang's newest images are of different releases: {sorted(sglang_releases)}")
        (sglang,) = sglang_releases
        sglang_image = {arch: image for arch, (_, image) in found.items()}
        sglang_pins = {resolve_pinned_aiter(source, sglang) for source in SGLANG_UPSTREAMS.values()}
        if len(sglang_pins) != 1:
            raise UpgradeError(f"the images of SGLang {sglang} pin different aiters: {sorted(sglang_pins)}")
        vllm, vllm_image = fetch_newest_image(VLLM_UPSTREAM)
        pins = {
            "sglang": sglang_pins.pop(),
            "vllm": resolve_pinned_aiter(VLLM_UPSTREAM, vllm),
        }
        compare_status = compare_aiter_commits(pins["sglang"], pins["vllm"])
        if compare_status == "diverged":
            raise UpgradeError(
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


def main(argv=None):
    parser = argparse.ArgumentParser(description="The stack upgrade: timing, stack and status.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    upgrade_phase_parser = subparsers.add_parser("upgrade-phase", help="what a stack upgrade run is for")
    upgrade_phase_parser.add_argument("--branch", help="the head branch of the CI run that started it")
    upgrade_phase_parser.add_argument(
        "--today", type=date.fromisoformat, help="take this day for today (a trial run)"
    )
    upgrade_phase_parser.add_argument(
        "--event", help="the event that started the run; $GITHUB_EVENT_NAME when not given"
    )
    subparsers.add_parser(
        "stack", help="the newest release images and their aiter, as stack.json would hold them"
    )
    subparsers.add_parser("status").add_argument("--pr", required=True, type=int)
    args = parser.parse_args(argv)
    try:
        repository = os.environ.get("GITHUB_REPOSITORY") or run_gh(
            "repo", "view", "--json", "nameWithOwner", "--jq", ".nameWithOwner"
        )
        upgrade = StackUpgrade(repository.strip())
        event = getattr(args, "event", None) or os.environ.get("GITHUB_EVENT_NAME") or "workflow_dispatch"
        result = {
            "upgrade-phase": lambda: upgrade.upgrade_phase(event, args.branch, args.today),
            "stack": upgrade.stack,
            "status": lambda: upgrade.status(args.pr),
        }[args.command]()
    except (UpgradeError, subprocess.CalledProcessError) as error:
        print(f"stack_upgrade.py {args.command}: {error_text(error)}", file=sys.stderr)
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
