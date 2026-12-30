"""Decide and check the fortnightly release (.github/workflows/fortnightly-release.yml).

plan          which main commit to release and as which version, or why nothing is released
check-dist    check the built wheel and source distribution and write SHA256SUMS
publish-check check, after approval, that the draft still holds what was built and validated
"""

import argparse
import configparser
import hashlib
import json
import re
import subprocess
import sys
import zipfile
from email.parser import Parser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from common.fortnight import beijing_today, off_week_reason
from common.github import Repository

CI_JOBS = ("code-lint", "aiter-test", "sglang-test", "vllm-test")
VERSION = re.compile(r"v(\d+)\.(\d+)\.(\d+)")
SHA = re.compile(r"[0-9a-f]{40}")
ENTRY_POINT_GROUPS = ("sglang.srt.plugins", "vllm.general_plugins", "aiter.plugins")
PLUGIN_DATA_SUFFIXES = (".json", ".hip", ".cuh")
CHECKSUMS = "SHA256SUMS"
RELEASE_ENVIRONMENT = "release-approval"


class ReleaseError(Exception):
    pass


def is_full_ci(github, run):
    return (
        run["event"] == "workflow_dispatch"
        and run["head_branch"] == "main"
        and run["head_repository"]["full_name"] == github.name
    )


def full_ci_runs(github, sha):
    """The full AKLR-CI runs on sha (dispatches on main of this repository), newest first."""
    runs = github.list(
        f"actions/workflows/ci.yaml/runs?head_sha={sha}&event=workflow_dispatch",
        "workflow_runs",
    )
    return sorted((run for run in runs if is_full_ci(github, run)), key=lambda run: run["id"], reverse=True)


def green_ci_run(github, sha):
    """The newest full AKLR-CI run on sha in which every required job ran and succeeded."""
    for run in full_ci_runs(github, sha):
        if run["conclusion"] != "success":
            continue
        jobs = github.list(f"actions/runs/{run['id']}/jobs?filter=latest", "jobs")
        succeeded = {job["name"] for job in jobs if job["conclusion"] == "success"}
        if succeeded.issuperset(CI_JOBS):
            return run
    return None


def version_numbers(version):
    return tuple(int(number) for number in VERSION.fullmatch(version).groups())


def next_version(today, tags):
    year, month = today.year % 100, today.month
    taken = [numbers[2] for numbers in map(version_numbers, tags) if numbers[:2] == (year, month)]
    return f"v{year:02d}.{month}.{max(taken, default=-1) + 1}"


def version_tags(github):
    """Each version tag and the commit it points at."""
    tags = {}
    for ref in github.list("git/matching-refs/tags/v"):
        name = ref["ref"].removeprefix("refs/tags/")
        pointed = ref["object"]
        if not VERSION.fullmatch(name):
            continue
        if pointed["type"] == "tag":
            pointed = github.get(f"git/tags/{pointed['sha']}")["object"]
        tags[name] = pointed["sha"]
    return tags


def version_drafts(github):
    releases = github.list("releases")
    return [release for release in releases if release["draft"] and VERSION.fullmatch(release["tag_name"])]


def main_head(github):
    return github.get("commits/main")["sha"]


def check_on_main(github, sha, head):
    if not SHA.fullmatch(sha):
        raise ReleaseError(f"{sha} is not a full commit SHA")
    compared = github.get(f"compare/{sha}...{head}")
    if compared["status"] not in ("ahead", "identical"):
        raise ReleaseError(f"{sha} is not a commit of main")


def plan(github, sha=None, now=False):
    today = beijing_today()
    off_week = off_week_reason(today)
    if off_week and not now:
        return {"action": "skip", "reason": off_week}
    head = main_head(github)
    sha = sha or head
    check_on_main(github, sha, head)
    tags = version_tags(github)
    released = [name for name, tagged in tags.items() if tagged == sha]
    if released:
        return {"action": "skip", "reason": f"{sha[:12]} is released as {released[0]}"}
    previous = max(tags, key=version_numbers, default=None)
    if previous:
        compared = github.get(f"compare/{tags[previous]}...{sha}")
        if compared["status"] != "ahead":
            return {"action": "skip", "reason": f"{previous}, the newest release, already holds {sha[:12]}"}
    run = green_ci_run(github, sha)
    if run is None:
        running = [run for run in full_ci_runs(github, sha) if run["status"] != "completed"]
        if running:
            raise ReleaseError(
                f"AKLR-CI run {running[0]['html_url']} is still validating {sha[:12]}; release when it is green"
            )
        raise ReleaseError(
            f"no full AKLR-CI run is green on {sha[:12]}: run `gh workflow run ci.yaml --ref main` and "
            "release when it is green"
        )
    drafts = version_drafts(github)
    same_commit = [release["tag_name"] for release in drafts if release["target_commitish"] == sha]
    version = same_commit[0] if same_commit else next_version(today, tags)
    clashing = [
        release["target_commitish"]
        for release in drafts
        if release["tag_name"] == version and release["target_commitish"] != sha
    ]
    if version in tags:
        raise ReleaseError(f"{version} is already tagged at {tags[version][:12]}; a maintainer decides")
    if clashing:
        raise ReleaseError(
            f"the draft of {version} targets {clashing[0][:12]}, not {sha[:12]}; a maintainer decides"
        )
    return {
        "action": "draft",
        "reason": f"AKLR-CI run {run['id']} is green on {sha[:12]}",
        "sha": sha,
        "version": version,
        "previous": previous,
        "ci_run": run["html_url"],
    }


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_dist(version, source, dist):
    """Check the wheel and the source distribution are the release's, then write SHA256SUMS."""
    number = version.removeprefix("v")
    wheels = sorted(dist.glob(f"aklr-{number}-*.whl"))
    sdist = dist / f"aklr-{number}.tar.gz"
    if len(wheels) != 1 or not sdist.is_file() or len(list(dist.iterdir())) != 2:
        raise ReleaseError(f"{dist} does not hold exactly one wheel and one source distribution of {version}")
    with zipfile.ZipFile(wheels[0]) as wheel:
        packed = set(wheel.namelist())
        metadata = Parser().parsestr(wheel.read(f"aklr-{number}.dist-info/METADATA").decode())
        entry_points = configparser.ConfigParser(delimiters=("=",))
        entry_points.read_string(wheel.read(f"aklr-{number}.dist-info/entry_points.txt").decode())
    if metadata["Version"] != number:
        raise ReleaseError(f"{wheels[0].name} is version {metadata['Version']}, not {version}")
    tracked = subprocess.run(
        ["git", "-C", str(source), "ls-files", "-z", "aklr/plugins"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split("\0")
    missing = [name for name in tracked if name.endswith(PLUGIN_DATA_SUFFIXES) and name not in packed]
    if missing:
        raise ReleaseError(f"{wheels[0].name} lacks {len(missing)} plugin data files, like {missing[0]}")
    undeclared = [group for group in ENTRY_POINT_GROUPS if not entry_points.has_option(group, "aklr")]
    if undeclared:
        raise ReleaseError(f"{wheels[0].name} declares no entry point aklr in {', '.join(undeclared)}")
    files = sorted([wheels[0], sdist])
    (dist / CHECKSUMS).write_text("".join(f"{file_sha256(path)}  {path.name}\n" for path in files))


def publish_check(github, sha, version, dist):
    """After approval: the draft still targets the validated commit and holds the files this run built."""
    environment = github.get(f"environments/{RELEASE_ENVIRONMENT}")
    rules = [rule["type"] for rule in environment.get("protection_rules") or []]
    if "required_reviewers" not in rules:
        raise ReleaseError(f"the environment {RELEASE_ENVIRONMENT} has no required reviewers")
    check_on_main(github, sha, main_head(github))
    if green_ci_run(github, sha) is None:
        raise ReleaseError(f"no full AKLR-CI run is green on {sha[:12]}")
    if version in version_tags(github):
        raise ReleaseError(f"{version} is already tagged")
    drafts = [
        release
        for release in version_drafts(github)
        if release["tag_name"] == version and release["target_commitish"] == sha
    ]
    built = {path.name: f"sha256:{file_sha256(path)}" for path in dist.iterdir()}
    held = [{asset["name"]: asset["digest"] for asset in release["assets"]} for release in drafts]
    if held != [built]:
        raise ReleaseError(f"the draft of {version} at {sha[:12]} does not hold the files this run built")
    return {"release": drafts[0]["id"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan_parser = commands.add_parser("plan")
    plan_parser.add_argument("--repository", required=True)
    plan_parser.add_argument("--sha", help="a commit of main to release; main's head when not given")
    plan_parser.add_argument(
        "--now", action="store_true", help="release on any day, not only on release Fridays"
    )
    dist_parser = commands.add_parser("check-dist")
    dist_parser.add_argument("--version", required=True)
    dist_parser.add_argument(
        "--source", required=True, type=Path, help="the checkout the files were built from"
    )
    dist_parser.add_argument("--dist", required=True, type=Path)
    publish_parser = commands.add_parser("publish-check")
    publish_parser.add_argument("--repository", required=True)
    publish_parser.add_argument("--sha", required=True)
    publish_parser.add_argument("--version", required=True)
    publish_parser.add_argument("--dist", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "plan":
            print(json.dumps(plan(Repository(args.repository), args.sha, args.now)))
        elif args.command == "check-dist":
            check_dist(args.version, args.source, args.dist)
        else:
            print(json.dumps(publish_check(Repository(args.repository), args.sha, args.version, args.dist)))
    except ReleaseError as error:
        print(f"release_gate.py {args.command}: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
