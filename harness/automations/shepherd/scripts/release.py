# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import configparser
import hashlib
import io
import json
import os
import re
import statistics
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from collections import Counter
from datetime import date
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))  # python3 -I leaves it out

from stack_upgrade import (  # noqa: E402 - the path is set first
    CI_WORKFLOW,
    GPU_JOBS,
    REPO_ROOT,
    SHEPHERD_APP_LOGIN,
    beijing_today,
    error_text,
    github_api,
    is_fortnightly_week,
    paginate_api,
    run_gh,
)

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
PACKAGE_DIR, PLUGINS_DIR = "aklr", "aklr/plugins"
RESULTS_FILE_PATTERN = re.compile(rf"{PLUGINS_DIR}/.+/results/[^/]+/[^/]+/[^/]+\.results\.json")
VALIDATION_FAILED_TITLE = "Release validation failed on {branch} at {commit}"
SMOKE_SCRIPT = (
    "import importlib.metadata, json, sys, aklr\n"
    "found = {\n"
    "    group: {entry.name: entry.value for entry in importlib.metadata.entry_points(group=group)}\n"
    "    for group in sys.argv[1:]\n"
    "}\n"
    "seen = {'version': importlib.metadata.version('aklr'), 'file': aklr.__file__, 'entry_points': found}\n"
    "print(json.dumps(seen))\n"
)


class ReleaseError(Exception):
    pass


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
    tracked = run_git(root, "ls-tree", "-r", "-z", "--name-only", commit, "--", PACKAGE_DIR)
    files = [file for file in tracked.split("\0") if file]
    if not files:
        raise ReleaseError(f"{commit[:12]} tracks no file under {PACKAGE_DIR}")
    entry_points_path = f"aklr-{version[1:]}.dist-info/entry_points.txt"
    with zipfile.ZipFile(wheel) as archive:
        packed = set(archive.namelist())
        entry_points = archive.read(entry_points_path).decode() if entry_points_path in packed else None
    missing = [file for file in files if file not in packed]
    if missing:
        raise ReleaseError(
            f"{name} lacks {len(missing)} of the {len(files)} files {commit[:12]} tracks under "
            f"{PACKAGE_DIR}: {', '.join(missing[:3])}"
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


def github_api_call(path, *given):
    return json.loads(run_gh("api", path, *given))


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


def read_plugins(root, commit):
    """The kernels' files and their results at a commit, by path."""
    archive = subprocess.run(
        ["git", "-C", str(root), "archive", commit, "--", PLUGINS_DIR], capture_output=True, check=True
    ).stdout
    kernels, results = {}, {}
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for member in tar:
            path = Path(member.name)
            if RESULTS_FILE_PATTERN.fullmatch(member.name):
                results[path] = json.load(tar.extractfile(member))
            elif path.suffix == ".json" and path.parent.parent.name == "impls":
                kernels[path] = json.load(tar.extractfile(member))
    return kernels, results


def area_of(operator):
    plugin, module = operator.relative_to(PLUGINS_DIR).parts[:2]
    return plugin if plugin == "aiter" else f"{plugin}/{module}"


def summarize_speedups(speedups):
    return {
        "geomean": statistics.geometric_mean(speedups) if speedups else None,
        "lowest": min(speedups, default=None),
        "highest": max(speedups, default=None),
    }


def measure(root, commit):
    """What the results files of a commit say, by the rule the runtime chooses kernels with."""
    from aklr.core.kernel import Kernel
    from aklr.core.kernel.result import TaskResult, WorkloadResult, qualified, speedup

    def code_hash(data):
        fields = {key: data[key] for key in ("operator", "arch", "language", "requires", "entry", "sources")}
        fields["compile_flags"] = tuple(data.get("compile_flags", ()))
        return Kernel(id="", description="", authors=(), workloads=(), **fields).code_hash()

    kernels, results = read_plugins(root, commit)
    rows, areas = [], {}
    for path, measured in sorted(results.items()):
        operator = path.parents[3]
        kernel = operator / "impls" / measured["arch"] / f"{measured['kernel']}.json"
        if kernel not in kernels or measured["hashes"]["kernel"] != code_hash(kernels[kernel]):
            continue
        area = areas.setdefault(
            (area_of(operator), measured["machine"]), {"measured": set(), "best": {}, "kernels": 0}
        )
        speedups = []
        for result in measured["results"]:
            workload = WorkloadResult(
                workload=result["workload"], tasks=tuple(map(TaskResult.from_json, result["tasks"]))
            )
            key = (str(operator), json.dumps(result["workload"], sort_keys=True))
            area["measured"].add(key)
            if qualified(workload):
                speedups.append(speedup(workload))
                area["best"][key] = max(speedups[-1], area["best"].get(key, 0))
        area["kernels"] += bool(speedups)
        rows.append(
            {
                "kernel": str(kernel),
                "machine": measured["machine"],
                "workloads": len(measured["results"]),
                "served": len(speedups),
                **summarize_speedups(speedups),
            }
        )
    return {
        "areas": [
            {
                "area": area,
                "machine": machine,
                "kernels": found["kernels"],
                "workloads": len(found["measured"]),
                "served": len(found["best"]),
                **summarize_speedups(list(found["best"].values())),
            }
            for (area, machine), found in sorted(areas.items())
        ],
        "kernels": rows,
    }


class ReleaseManager:
    def __init__(self, repository, root=REPO_ROOT):
        self.repository, self.root = repository, Path(root)

    def list_version_tags(self):
        tags = paginate_api(f"repos/{self.repository}/tags")
        return {
            tag["name"]: tag["commit"]["sha"] for tag in tags if VERSION_TAG_PATTERN.fullmatch(tag["name"])
        }

    def next_version(self, day, tags):
        year, month = day.year % 100, day.month
        taken = [numbers[2] for numbers in map(version_numbers, tags) if numbers[:2] == (year, month)]
        return f"v{year:02d}.{month}.{max(taken, default=-1) + 1}"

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
        # a plugin whose kernels all have results of their code of now is not evaluated
        green = run["conclusion"] == "success" and set(jobs.values()) <= {"success", "skipped", None}
        return summary, jobs, green

    def list_ci_jobs(self, run_id):
        return paginate_api(f"repos/{self.repository}/actions/runs/{run_id}/jobs?filter=latest", "jobs")

    def started_here(self, run):
        """Whether this workflow started the run. A person's may name a few kernels, and tells nothing of the others."""
        return (
            run["event"] == "workflow_dispatch"
            and (run.get("head_repository") or {}).get("full_name") == self.repository
            and run["actor"]["login"] == SHEPHERD_APP_LOGIN
        )

    def holds_only_results(self, commit):
        changed = run_git(self.root, "diff-tree", "-r", "--no-commit-id", "--name-only", commit).splitlines()
        return bool(changed) and all(map(RESULTS_FILE_PATTERN.fullmatch, changed))

    def before_results(self, commit):
        """The commit the results at the end of its history were measured at, or itself."""
        while self.holds_only_results(commit):
            commit = run_git(self.root, "rev-parse", f"{commit}^").strip()
        return commit

    def with_results(self, commit, branch):
        """The commit with the results ci wrote back after it, up to the first other change."""
        later = run_git(self.root, "rev-list", "--reverse", "--first-parent", f"{commit}..origin/{branch}")
        for following in later.split():
            if not self.holds_only_results(following):
                break
            commit = following
        return commit

    def release_phase(self, event, run_id=None, release_now=False, day=None):
        day = day or beijing_today()
        off = {"phase": "off", "version": None, "commit": None, "previous": None, "run": None, "jobs": None}
        branch = github_api(f"repos/{self.repository}")["default_branch"]
        if event == "workflow_run":
            run = github_api(f"repos/{self.repository}/actions/runs/{run_id}")
            if run["head_branch"] != branch or not self.started_here(run):
                return {
                    **off,
                    "reason": f"ci run {run_id} is not a validation of {branch} this workflow started",
                }
            return self._after_validation(off, run, day, branch)
        if not release_now and not is_fortnightly_week(day):
            return {**off, "reason": f"{day} is in an off week of the fortnightly schedule"}
        head = run_git(self.root, "rev-parse", f"origin/{branch}").strip()
        validated = self.before_results(head)
        runs = paginate_api(
            f"repos/{self.repository}/actions/workflows/{CI_WORKFLOW}/runs"
            f"?head_sha={validated}&event=workflow_dispatch&branch={branch}",
            "workflow_runs",
        )
        run = max(
            (item for item in runs if self.started_here(item) and item["conclusion"] != "cancelled"),
            key=lambda item: item["run_number"],
            default=None,
        )
        if run and run["status"] != "completed":
            return {
                **off,
                "reason": f"ci run {run['html_url']} is validating {validated[:12]}, the head of {branch}",
            }
        if run and self.summarize_ci_run(run)[2]:
            return self._after_validation(off, run, day, branch)
        return {
            **off,
            "phase": "validate",
            "commit": head,
            "reason": f"no full ci run is green on {head[:12]}, the head of {branch}",
        }

    def _after_validation(self, off, run, day, branch):
        summary, jobs, green = self.summarize_ci_run(run)
        commit = run["head_sha"]
        validated = {**off, "commit": commit, "run": summary, "jobs": jobs}
        if not green:
            return {**validated, "phase": "report", "reason": f"ci run {run['id']} is not green"}
        commit = self.with_results(commit, branch)
        validated["commit"] = commit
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
            "reason": f"ci run {run['id']} is green on {run['head_sha'][:12]}",
        }

    def release_holds(self, released_commit, commit):
        compared = github_api(f"repos/{self.repository}/compare/{released_commit}...{commit}")
        return compared["status"] in ("behind", "identical")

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

    def perf(self, commit, previous=None):
        found = {
            "commit": commit,
            "previous": previous,
            **measure(self.root, commit),
            "added": [],
            "withdrawn": [],
        }
        if previous:
            changed = run_git(
                self.root, "diff", "--name-status", "--no-renames", previous, commit, "--", PLUGINS_DIR
            )
            for line in changed.splitlines():
                status, path = line.split("\t")
                if Path(path).parent.parent.name == "impls" and status in ("A", "D"):
                    found["added" if status == "A" else "withdrawn"].append(path)
        return found

    def report(self, run_id):
        run = github_api(f"repos/{self.repository}/actions/runs/{run_id}")
        if self.summarize_ci_run(run)[2]:
            raise ReleaseError(f"ci run {run_id} is green; there is nothing to report")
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
                f"`ci` validated `{run['head_branch']}` at {run['head_sha']} for a release and the run "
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
        description="The fortnightly release: timing, building, drafting and publishing."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    release_phase_parser = subparsers.add_parser("release-phase", help="what a release run is for")
    release_phase_parser.add_argument("--now", action="store_true", help="release now, whatever the day")
    release_phase_parser.add_argument("--run", type=int, help="the ci run that started this run")
    release_phase_parser.add_argument(
        "--today", type=date.fromisoformat, help="take this day for today (a trial run)"
    )
    release_phase_parser.add_argument(
        "--event", help="the event that started the run; $GITHUB_EVENT_NAME when not given"
    )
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
    perf_parser = subparsers.add_parser("perf", help="what ci measured of a commit's kernels; needs aklr")
    perf_parser.add_argument("--commit", required=True)
    perf_parser.add_argument("--previous", help="the newest version tag before this release")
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
            "build": lambda: release.build(args.commit, args.version),
            "draft": lambda: release.draft(args.commit, args.version, args.previous, args.dist),
            "perf": lambda: release.perf(args.commit, args.previous),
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
