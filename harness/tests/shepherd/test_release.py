# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import hashlib
import importlib.util
import itertools
import json
import re
import subprocess
import zipfile
from datetime import date, datetime, timezone
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2] / "automations/shepherd"
TEST_REPO = "o/r"
APP_BOT = "aklr-shepherd[bot]"
MONDAY, THURSDAY, FRIDAY = date(2027, 1, 11), date(2027, 1, 14), date(2027, 1, 15)
VERSION = "v27.1.0"
WHEEL = "aklr-27.1.0-py3-none-any.whl"
SDIST = "aklr-27.1.0.tar.gz"
CHECKSUMS = "SHA256SUMS"
ASSETS = (WHEEL, SDIST, CHECKSUMS)
ENTRY_POINT_GROUPS = ("sglang.srt.plugins", "vllm.general_plugins", "aiter.plugins")
GREEN_SHA, MAIN_SHA, RELEASED_SHA = "b" * 40, "c" * 40, "9" * 40
GPU_JOBS = ("aiter / speed", "sglang / speed", "vllm / speed")
ONE_RED = {**dict.fromkeys(GPU_JOBS, "success"), "vllm / speed": "failure"}
OFF = {"phase": "off", "version": None, "commit": None, "previous": None, "run": None, "jobs": None}
RESULTS = "aklr/plugins/aiter/gemm/results/gfx950/MI355X/{}.results.json"


class FakeGhError(subprocess.CalledProcessError):
    def __init__(self, said):
        super().__init__(1, ["gh"], stderr=said)


class FakeGitHub:
    def __init__(self):
        self.runs, self.jobs, self.tags, self.releases = {}, {}, {}, {}
        self.calls, self.compared, self.issues, self.reviewers = [], {}, [], ["ann"]
        self.head, self.later, self.changed = MAIN_SHA, {}, {}
        self.release_ids = itertools.count(501)

    def add_ci_run(self, head, conclusion="success", number=1, jobs=None, event="pull_request", **where):
        status = "completed" if conclusion else "in_progress"
        run = {"id": 100 + number, "run_number": number, "status": status, "conclusion": conclusion}
        run.update(event=event, html_url=f"https://github.com/{TEST_REPO}/actions/runs/{100 + number}")
        run["head_repository"] = where.get("repository", TEST_REPO) and {
            "full_name": where.get("repository", TEST_REPO)
        }
        run["head_sha"], run["head_branch"] = head, where.get("branch", "main")
        run["actor"] = {"login": where.get("actor", "somebody")}
        self.runs.setdefault(head, []).append(run)
        self.jobs[run["id"]] = dict.fromkeys(GPU_JOBS, "success") if jobs is None else jobs
        return run["id"]

    def add_validation(self, head=MAIN_SHA, conclusion="success", number=1, jobs=None, **where):
        where = {"branch": "main", "actor": APP_BOT, **where}
        return self.add_ci_run(head, conclusion, number, jobs, "workflow_dispatch", **where)

    def add_release(self, version=VERSION, commit=GREEN_SHA, draft=True, assets=ASSETS, **more):
        number = next(self.release_ids)
        self.releases[number] = {
            "id": number,
            "tag_name": version,
            "target_commitish": commit,
            "name": version,
            "draft": draft,
            "body": None,
            "assets": [{"name": name} for name in assets],
            "html_url": f"https://github.com/{TEST_REPO}/releases/{number}",
            "published_at": None,
            **more,
        }
        return number

    def write_notes(self, number, body="Notes.\n"):
        self.release_by_id(number, "PATCH", {"body": body})

    def write_calls(self):
        return [
            call
            for call in self.calls
            if not call[1].endswith("/releases/generate-notes")
            and ("-f" in call or "-X" in call or call[0] == "release" and call[1] != "view")
        ]

    @staticmethod
    def page(items, path):
        size = int(re.search(r"per_page=(\d+)", path).group(1))
        page = int((re.search(r"[?&]page=(\d+)", path) or [0, 1])[1])
        return items[(page - 1) * size : page * size]

    def create_release(self, command):
        version, flags = command[2], command[3:]
        assert "--draft" in flags and "--verify-tag" not in flags, command
        assert flags[flags.index("--title") + 1] == version, command
        files = flags[flags.index("--notes") + 2 :]
        assert files and all(Path(file).is_file() for file in files), command
        self.add_release(
            version,
            flags[flags.index("--target") + 1],
            assets=[Path(file).name for file in files],
            body=flags[flags.index("--notes") + 1],
        )
        return ""

    def release_by_id(self, number, method, given):
        if number not in self.releases:
            raise FakeGhError("gh: Not Found (HTTP 404)")
        if method == "DELETE":
            del self.releases[number]
            return ""
        made = self.releases[number]
        if method == "PATCH":
            assert given and set(given) <= {"tag_name", "body", "draft"}, given
            assert given.get("draft", "false") == "false", given
            if made["draft"]:
                made["tag_name"] = given.get("tag_name", f"untagged-{number}")
            if "body" in given:
                made["body"] = given["body"]
            if "draft" in given:
                made.update(draft=False, published_at="2027-01-15T03:00:00Z")
                self.tags[made["tag_name"]] = made["target_commitish"]
        return json.dumps(made)

    def environment(self):
        rules = [{"type": "branch_policy"}]
        if self.reviewers is not None:
            reviewers = [{"type": "User", "reviewer": {"login": login}} for login in self.reviewers]
            rules.append({"type": "required_reviewers", "reviewers": reviewers})
        return json.dumps({"name": "release-approval", "protection_rules": rules})

    def create_issue(self, given):
        number = 900 + len(self.issues)
        issue = {"number": number, "title": given["title"], "body": given["body"]}
        issue.update(labels=[given["labels[]"]], html_url=f"https://github.com/{TEST_REPO}/issues/{number}")
        self.issues.append(issue)
        return json.dumps(issue)

    def gh(self, *command):
        self.calls.append(command)
        if command[:2] == ("release", "create"):
            return self.create_release(command)
        assert command[0] == "api", command
        path, given = command[1], dict(pair.split("=", 1) for pair in command[2:] if "=" in pair)
        method = command[command.index("-X") + 1] if "-X" in command else "GET"
        if path == f"repos/{TEST_REPO}":
            return json.dumps({"default_branch": "main"})
        assert path.startswith(f"repos/{TEST_REPO}/"), path
        path = path.removeprefix(f"repos/{TEST_REPO}/")
        if re.fullmatch(r"releases\?.*", path):
            return json.dumps(self.page(list(self.releases.values()), path))
        if path == "releases/generate-notes":
            since = given.get("previous_tag_name", "the first commit")
            body = f"## What's Changed\n* a change by @ann in #1\n\nSince {since} at {given['target_commitish']}\n"
            return json.dumps({"name": given["tag_name"], "body": body})
        if match := re.fullmatch(r"releases/(\d+)", path):
            return self.release_by_id(int(match[1]), method, given)
        if path == "environments/release-approval":
            return self.environment()
        if re.fullmatch(r"issues\?state=open&labels=release&.*", path):
            return json.dumps(self.page(self.issues, path))
        if path == "issues":
            return self.create_issue(given)
        if match := re.fullmatch(r"actions/runs/(\d+)", path):
            (run,) = [run for runs in self.runs.values() for run in runs if run["id"] == int(match[1])]
            return json.dumps(run)
        if match := re.fullmatch(
            r"actions/workflows/ci\.yaml/runs\?head_sha=([0-9a-f]+)&event=(\w+)&.*", path
        ):
            runs = [run for run in self.runs.get(match[1], []) if run["event"] == match[2]]
            if branch := re.search(r"&branch=([^&]+)", path):
                runs = [run for run in runs if run["head_branch"] == branch[1]]
            runs.sort(key=lambda run: -run["run_number"])
            return json.dumps({"workflow_runs": self.page(runs, path)})
        if match := re.fullmatch(r"actions/runs/(\d+)/jobs\?filter=latest&.*", path):
            jobs = [
                {
                    "name": name,
                    "conclusion": conclusion,
                    "status": "completed" if conclusion else "queued",
                    "html_url": f"https://github.com/{TEST_REPO}/actions/runs/{match[1]}/job/{name}",
                    "steps": [{"name": "Set up", "conclusion": "success"}]
                    + [{"name": f"Run {name}", "conclusion": conclusion}],
                }
                for name, conclusion in self.jobs[int(match[1])].items()
            ]
            return json.dumps({"jobs": self.page(jobs, path)})
        if match := re.fullmatch(r"compare/([\w/-]+)\.\.\.([0-9a-f]+)", path):
            status = self.compared.get((match[1], match[2]), "ahead")
            return json.dumps({"status": status})
        if re.fullmatch(r"tags\?.*", path):
            listed = [{"name": name, "commit": {"sha": commit}} for name, commit in self.tags.items()]
            return json.dumps(self.page(listed, path))
        if match := re.fullmatch(r"git/matching-refs/tags/(.+)", path):
            found = [
                {"ref": f"refs/tags/{name}", "object": {"type": "commit", "sha": commit}}
                for name, commit in self.tags.items()
                if name.startswith(match[1])
            ]
            return json.dumps(found)
        raise AssertionError(command)

    def git(self, root, *command):
        """The checkout: main's head, the commits after a commit, and the files a commit changes."""
        self.calls.append(("git", *command))
        if command == ("rev-parse", "origin/main"):
            return f"{self.head}\n"
        if command[0] == "rev-parse":
            (before,) = [commit for commit, later in self.later.items() if later[0] == command[1].rstrip("^")]
            return f"{before}\n"
        if command[0] == "rev-list":
            return "\n".join(self.later.get(command[-1].removesuffix("..origin/main"), []))
        assert command[0] == "diff-tree", command
        return "\n".join(self.changed.get(command[-1], ["aklr/core/a.py"]))


@pytest.fixture
def release(monkeypatch):
    spec = importlib.util.spec_from_file_location("release", ROOT / "scripts/release.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    hub = FakeGitHub()
    monkeypatch.setattr(module, "run_gh", hub.gh)
    monkeypatch.setitem(module.github_api.__globals__, "run_gh", hub.gh)
    module.run_real_git = module.run_git
    monkeypatch.setattr(module, "run_git", hub.git)
    module.hub = hub
    return module


def make_manager(release, root=None):
    return release.ReleaseManager(TEST_REPO, root or ROOT.parents[2])


def phase(release, today, event="schedule", run=None, now=False):
    return make_manager(release).release_phase(event, run, now, today)


@pytest.mark.parametrize(
    "tags, day, version",
    [
        ([], date(2026, 12, 18), "v26.12.0"),
        (["v26.12.0"], date(2026, 12, 18), "v26.12.1"),
        (["v26.12.1"], date(2026, 12, 18), "v26.12.2"),
        (["v26.12.0", "v26.12.3", "v26.12.10"], date(2026, 12, 30), "v26.12.11"),
        (
            ["v26.11.4", "v26.1.3", "v25.12.7", "v26.120.0", "v26.12.0rc1", "v27.12.0"],
            date(2026, 12, 18),
            "v26.12.0",
        ),
        (["v26.12.0"], date(2026, 12, 31), "v26.12.1"),
        (["v26.12.0"], date(2027, 1, 1), "v27.1.0"),
        (["v27.1.0"], date(2027, 1, 15), "v27.1.1"),
    ],
    ids=["none", "next", "after-a-gap", "numeric", "other-months", "last-day", "january", "january-next"],
)
def test_a_version_is_the_year_the_month_and_the_next_free_number_of_the_day_it_is_drafted(
    release, tags, day, version
):
    release.hub.tags = dict.fromkeys(tags, RELEASED_SHA)
    release.hub.add_validation()
    result = phase(release, day, "workflow_dispatch", now=True)
    assert (result["phase"], result["version"], result["commit"]) == ("draft", version, MAIN_SHA)


def test_the_day_is_beijings(release):
    assert release.beijing_today(datetime(2027, 1, 14, 16, 30, tzinfo=timezone.utc)) == FRIDAY
    assert release.beijing_today(datetime(2027, 1, 14, 15, 30, tzinfo=timezone.utc)) == THURSDAY
    assert release.beijing_today(datetime(2026, 12, 10, 16, 0, tzinfo=timezone.utc)) == date(2026, 12, 11)
    assert release.beijing_today(datetime(2026, 12, 12, 16, 0, tzinfo=timezone.utc)) == date(2026, 12, 13)


def test_the_release_timer_acts_on_active_weeks_and_skips_off_weeks(release):
    hub = release.hub
    active_days = (date(2026, 12, 11), date(2026, 12, 13), date(2026, 12, 17), date(2026, 12, 25))
    off_days = (date(2026, 12, 10), date(2026, 12, 18), date(2026, 12, 20), FRIDAY)
    hub.add_release(draft=False, published_at="2026-12-11T03:00:00Z")
    for day in active_days:
        result = phase(release, day)
        assert result == {**OFF, "phase": "validate", "commit": MAIN_SHA, "reason": result["reason"]}, day
        assert result["reason"]
        assert phase(release, day, "workflow_dispatch")["phase"] == "validate", day
        assert phase(release, day, "workflow_dispatch", now=True)["phase"] == "validate", day
    for day in off_days:
        result = phase(release, day)
        assert result == {**OFF, "reason": result["reason"]}, day
        assert str(day) in result["reason"]
        assert phase(release, day, "workflow_dispatch")["phase"] == "off", day
        assert phase(release, day, "workflow_dispatch", now=True)["phase"] == "validate", day
    assert not hub.write_calls()


def test_the_head_of_main_is_validated_unless_a_full_run_of_it_is_green_or_still_running(release):
    hub = release.hub
    result = phase(release, MONDAY, "workflow_dispatch", now=True)
    assert result == {**OFF, "phase": "validate", "commit": MAIN_SHA, "reason": result["reason"]}
    hub.add_validation(conclusion=None, jobs=dict.fromkeys(GPU_JOBS))
    result = phase(release, MONDAY, "workflow_dispatch", now=True)
    assert result == {**OFF, "reason": result["reason"]}
    assert f"https://github.com/{TEST_REPO}/actions/runs/101" in result["reason"]
    hub.runs.clear()
    hub.add_validation(conclusion="failure", jobs=ONE_RED)
    assert phase(release, MONDAY, "workflow_dispatch", now=True)["phase"] == "validate"
    hub.add_validation(number=2)
    for day, given in ((MONDAY, {"now": True}), (date(2027, 1, 8), {})):
        result = phase(release, day, "workflow_dispatch", **given)
        assert result == {
            "phase": "draft",
            "version": VERSION,
            "commit": MAIN_SHA,
            "previous": None,
            "run": {
                "id": 102,
                "url": f"https://github.com/{TEST_REPO}/actions/runs/102",
                "status": "completed",
                "conclusion": "success",
            },
            "jobs": dict.fromkeys(GPU_JOBS, "success"),
            "reason": result["reason"],
        }, day
    hub.runs.clear()
    hub.add_ci_run(MAIN_SHA, event="push", branch="main")
    hub.add_ci_run(MAIN_SHA, number=2, event="workflow_dispatch", branch="side")
    hub.add_validation(number=3, repository="fork/r")
    hub.add_validation("d" * 40, number=4)
    hub.add_validation(number=6, actor="ann")
    hub.add_validation(conclusion="cancelled", number=5, jobs={})
    assert phase(release, MONDAY, "workflow_dispatch", now=True)["phase"] == "validate"
    assert not hub.write_calls()


def test_a_finished_validation_this_workflow_started_is_drafted_when_green_and_reported_when_red(release):
    hub = release.hub
    hub.tags = {"v26.12.0": RELEASED_SHA, "v26.12.10": "d" * 40, "v26.12.9": "e" * 40, "v25.12.30": "f" * 40}
    green = hub.add_validation(GREEN_SHA)
    result = phase(release, MONDAY, "workflow_run", green)
    assert result == {
        "phase": "draft",
        "version": VERSION,
        "commit": GREEN_SHA,
        "previous": "v26.12.10",
        "run": {
            "id": green,
            "url": f"https://github.com/{TEST_REPO}/actions/runs/{green}",
            "status": "completed",
            "conclusion": "success",
        },
        "jobs": dict.fromkeys(GPU_JOBS, "success"),
        "reason": result["reason"],
    }
    red = hub.add_validation(GREEN_SHA, "failure", 2, ONE_RED)
    result = phase(release, MONDAY, "workflow_run", red)
    assert (result["phase"], result["version"], result["commit"]) == ("report", None, GREEN_SHA)
    assert (result["run"]["id"], result["jobs"]) == (red, ONE_RED)
    skipped = hub.add_validation(GREEN_SHA, "success", 3, {**ONE_RED, "vllm / speed": "skipped"})
    assert phase(release, MONDAY, "workflow_run", skipped)["phase"] == "draft"
    for number, where in enumerate(({"actor": "ann"}, {"branch": "side"}, {"repository": "fork/r"}), 4):
        other = hub.add_validation(GREEN_SHA, number=number, **where)
        result = phase(release, MONDAY, "workflow_run", other)
        assert result == {**OFF, "reason": result["reason"]}, where
    pushed = hub.add_ci_run(GREEN_SHA, number=9, event="push", branch="main", actor=APP_BOT)
    assert phase(release, MONDAY, "workflow_run", pushed)["phase"] == "off"
    hub.tags[VERSION] = GREEN_SHA
    result = phase(release, MONDAY, "workflow_run", green)
    assert result == {**OFF, "reason": result["reason"]} and VERSION in result["reason"]
    assert not hub.write_calls()


def test_the_results_ci_wrote_back_after_the_validated_commit_are_released_with_it(release):
    hub = release.hub
    first, second, other, last = (digit * 40 for digit in "1234")
    hub.later = {GREEN_SHA: [first, second, other, last], first: [second], second: [other], other: [last]}
    hub.changed = {commit: [RESULTS.format("0a"), RESULTS.format("0b")] for commit in (first, second, last)}
    hub.changed[other] = [RESULTS.format("0a"), "aklr/core/a.py"]
    green = hub.add_validation(GREEN_SHA)
    result = phase(release, MONDAY, "workflow_run", green)
    assert (result["phase"], result["commit"], result["run"]["id"]) == ("draft", second, green)
    hub.head = second
    result = phase(release, MONDAY, "workflow_dispatch", now=True)
    assert (result["phase"], result["commit"]) == ("draft", second)
    hub.head = other
    result = phase(release, MONDAY, "workflow_dispatch", now=True)
    assert (result["phase"], result["commit"]) == ("validate", other)


def test_a_patch_takes_the_next_number_of_its_month_and_the_regular_release_shifts(release):
    hub = release.hub

    def released(day, number):
        run = hub.add_validation(f"{number}" * 40, number=number)
        result = phase(release, day, "workflow_run", run)
        assert result["phase"] == "draft", day
        hub.tags[result["version"]] = result["commit"]
        return result["version"], result["previous"]

    assert released(date(2026, 12, 17), 1) == ("v26.12.0", None)
    assert released(date(2026, 12, 31), 2) == ("v26.12.1", "v26.12.0")
    assert released(date(2027, 1, 6), 3) == ("v27.1.0", "v26.12.1")
    assert released(THURSDAY, 4) == ("v27.1.1", "v27.1.0")


def test_a_validated_commit_the_newest_release_already_holds_is_not_drafted(release):
    hub = release.hub
    hub.tags = {"v26.12.0": "e" * 40, "v26.12.1": RELEASED_SHA}
    older = hub.add_validation(GREEN_SHA)
    hub.compared[RELEASED_SHA, GREEN_SHA] = "behind"
    result = phase(release, MONDAY, "workflow_run", older)
    assert result == {**OFF, "reason": result["reason"]}
    assert "v26.12.1" in result["reason"] and GREEN_SHA[:12] in result["reason"]
    hub.head = GREEN_SHA
    result = phase(release, MONDAY, "workflow_dispatch", now=True)
    assert result == {**OFF, "reason": result["reason"]} and "v26.12.1" in result["reason"]
    for status in ("ahead", "diverged"):
        hub.compared[RELEASED_SHA, GREEN_SHA] = status
        result = phase(release, MONDAY, "workflow_run", older)
        assert (result["phase"], result["version"]) == ("draft", VERSION), status
        assert result["previous"] == "v26.12.1"
    assert not hub.write_calls()


def sha256_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_distributions(out, version="27.1.0"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    wheel, sdist = out / f"aklr-{version}-py3-none-any.whl", out / f"aklr-{version}.tar.gz"
    wheel.write_text("wheel")
    sdist.write_text("sdist")
    checksums = out / CHECKSUMS
    checksums.write_text("".join(f"{sha256_of(file)}  {file.name}\n" for file in (wheel, sdist)))
    return {"wheel": wheel, "sdist": sdist, "checksums": checksums}


@pytest.fixture
def drafting(release, monkeypatch, tmp_path):
    built, checked = [], []

    def build(root, commit, version, out):
        built.append((commit, version))
        return write_distributions(out, release.wheel_version)

    def verify(root, commit, version, wheel):
        checked.append(("contents", commit, version, Path(wheel).name))

    def install(wheel, version):
        checked.append(("install", version, Path(wheel).name))

    release.wheel_version, release.built, release.checked = "27.1.0", built, checked
    monkeypatch.setattr(release, "build_distributions", build)
    monkeypatch.setattr(release, "verify_wheel", verify)
    monkeypatch.setattr(release, "smoke_install", install)
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    return release


def test_a_green_commit_is_built_checked_and_drafted_with_its_three_files_and_no_tag(drafting, tmp_path):
    hub = drafting.hub
    manager = make_manager(drafting)
    built = manager.build(GREEN_SHA, VERSION)
    names = {"wheel": WHEEL, "sdist": SDIST, "checksums": CHECKSUMS}
    assert built == {
        "version": VERSION,
        "commit": GREEN_SHA,
        "release": None,
        "dist": str(tmp_path / f"release-{VERSION}"),
        **names,
    }
    assert drafting.built == [(GREEN_SHA, VERSION)]
    assert drafting.checked == [("contents", GREEN_SHA, VERSION, WHEEL), ("install", VERSION, WHEEL)]
    assert not hub.releases and not hub.write_calls()
    result = manager.draft(GREEN_SHA, VERSION, "v26.12.1", built["dist"])
    ((number, made),) = hub.releases.items()
    assert result == {
        "version": VERSION,
        "commit": GREEN_SHA,
        "release": number,
        "url": made["html_url"],
        **names,
        "superseded": [],
        "generated_notes": f"## What's Changed\n* a change by @ann in #1\n\nSince v26.12.1 at {GREEN_SHA}\n",
    }
    assert (made["draft"], made["tag_name"], made["target_commitish"], made["name"]) == (
        True,
        VERSION,
        GREEN_SHA,
        VERSION,
    )
    assert made["assets"] == [{"name": name} for name in ASSETS]
    assert made["body"] == drafting.DRAFT_NOTES_PLACEHOLDER.format(version=VERSION)
    assert not hub.tags
    hub.calls.clear()
    assert manager.build(GREEN_SHA, VERSION) == {**built, "release": number, "dist": None}
    assert manager.draft(GREEN_SHA, VERSION, "v26.12.1") == result
    assert not hub.write_calls() and len(drafting.built) == 1


def test_the_first_release_asks_github_for_its_notes_without_a_previous_tag(drafting):
    hub = drafting.hub
    manager = make_manager(drafting)
    result = manager.draft(GREEN_SHA, VERSION, None, manager.build(GREEN_SHA, VERSION)["dist"])
    assert result["generated_notes"].endswith(f"Since the first commit at {GREEN_SHA}\n")
    (asked,) = [call for call in hub.calls if call[1].endswith("/releases/generate-notes")]
    assert asked[2:] == ("-f", f"tag_name={VERSION}", "-f", f"target_commitish={GREEN_SHA}")


def test_a_draft_replaces_the_drafts_before_it_and_nothing_else(drafting):
    hub = drafting.hub
    manager = make_manager(drafting)
    hub.add_release(VERSION, "d" * 40)
    hub.add_release("v26.12.3", "e" * 40)
    for missing in ASSETS:
        hub.add_release(VERSION, GREEN_SHA, assets=[name for name in ASSETS if name != missing])
    published = hub.add_release("v26.12.0", RELEASED_SHA, draft=False, published_at="2026-12-18T03:00:00Z")
    by_hand = hub.add_release("nightly", "f" * 40)
    built = manager.build(GREEN_SHA, VERSION)
    assert built["release"] is None and built["dist"]
    result = manager.draft(GREEN_SHA, VERSION, None, built["dist"])
    assert set(hub.releases) == {published, by_hand, result["release"]}
    assert result["superseded"] == [VERSION, "v26.12.3", VERSION, VERSION, VERSION]
    assert hub.releases[result["release"]]["assets"] == [{"name": name} for name in ASSETS]


def test_a_draft_whose_notes_were_written_is_still_its_versions_draft(drafting):
    hub = drafting.hub
    manager = make_manager(drafting)
    built = manager.build(GREEN_SHA, VERSION)
    drafted = manager.draft(GREEN_SHA, VERSION, None, built["dist"])
    number = drafted["release"]
    hub.write_notes(number)
    assert hub.releases[number]["tag_name"] == f"untagged-{number}"
    hub.calls.clear()
    assert manager.build(GREEN_SHA, VERSION) == {**built, "release": number, "dist": None}
    assert not hub.write_calls()
    assert manager.draft(GREEN_SHA, VERSION) == drafted
    assert set(hub.releases) == {number} and hub.releases[number]["tag_name"] == VERSION
    assert hub.releases[number]["body"] == "Notes.\n" and not hub.tags
    assert hub.write_calls() == [
        ("api", f"repos/{TEST_REPO}/releases/{number}", "-X", "PATCH", "-f", f"tag_name={VERSION}")
    ]
    hub.write_notes(number)
    by_hand = hub.add_release("untagged-7", "f" * 40, name="nightly")
    drafting.wheel_version = "27.1.1"
    newer = manager.draft(MAIN_SHA, "v27.1.1", None, manager.build(MAIN_SHA, "v27.1.1")["dist"])
    assert newer["superseded"] == [VERSION]
    assert set(hub.releases) == {by_hand, newer["release"]}


def test_what_cannot_be_drafted_changes_nothing(drafting, tmp_path):
    hub = drafting.hub
    manager = make_manager(drafting)
    stale = hub.add_release(VERSION, "d" * 40)
    drafting.wheel_version = "27.1.1.dev3"
    with pytest.raises(drafting.ReleaseError, match="27.1.0"):
        manager.build(GREEN_SHA, VERSION)
    with pytest.raises(drafting.ReleaseError, match="27.1.0"):
        manager.draft(GREEN_SHA, VERSION, None, str(tmp_path / f"release-{VERSION}"))
    drafting.wheel_version = "27.1.0"
    with pytest.raises(drafting.ReleaseError, match="built"):
        manager.draft(GREEN_SHA, VERSION)
    for name, said in ((WHEEL, "wheel"), (SDIST, "source distribution"), (CHECKSUMS, CHECKSUMS)):
        files = write_distributions(tmp_path / f"without-{name}")
        (files["wheel"].parent / name).unlink()
        with pytest.raises(drafting.ReleaseError, match=said):
            manager.draft(GREEN_SHA, VERSION, None, str(files["wheel"].parent))
    files = write_distributions(tmp_path / "rebuilt")
    files["sdist"].write_text("another sdist")
    with pytest.raises(drafting.ReleaseError, match="digests"):
        manager.draft(GREEN_SHA, VERSION, None, str(files["wheel"].parent))
    files = write_distributions(tmp_path / "good")
    hub.tags[VERSION] = RELEASED_SHA
    for refused in (
        lambda: manager.build(GREEN_SHA, VERSION),
        lambda: manager.draft(GREEN_SHA, VERSION, None, str(files["wheel"].parent)),
    ):
        with pytest.raises(drafting.ReleaseError, match="tag"):
            refused()
    for refused in (lambda: manager.build(GREEN_SHA, "27.1"), lambda: manager.draft(GREEN_SHA, "27.1")):
        with pytest.raises(drafting.ReleaseError, match="version"):
            refused()
    assert set(hub.releases) == {stale} and not hub.write_calls()


def test_both_distributions_are_built_from_the_commit_with_no_token_and_their_digests_are_listed(
    release, tmp_path, capfd, monkeypatch
):
    fake = tmp_path / "path/build"
    fake.mkdir(parents=True)
    (fake / "__init__.py").write_text("")
    (fake / "__main__.py").write_text(
        "import os, sys\n"
        "from pathlib import Path\n"
        "print('adding a file', sorted(name for name in os.environ if name.endswith('_TOKEN')))\n"
        "print('flags', [flag for flag in sys.argv[1:] if flag.startswith('--')])\n"
        "out = Path(sys.argv[sys.argv.index('--outdir') + 1])\n"
        "(out / 'aklr-27.1.0-py3-none-any.whl').write_text(sys.argv[-1])\n"
        "if not os.environ.get('WHEEL_ONLY'):\n"
        "    (out / 'aklr-27.1.0.tar.gz').write_text('sdist of ' + sys.argv[-1])\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(fake.parent))
    monkeypatch.setenv("GH_TOKEN", "writes")
    monkeypatch.setenv("GITHUB_TOKEN", "writes")
    calls = []
    monkeypatch.setattr(release, "run_git", lambda root, *command: calls.append(command) or "")
    out = tmp_path / "out"
    out.mkdir()
    built = release.build_distributions(tmp_path, GREEN_SHA, VERSION, out)
    result = capfd.readouterr()
    assert built == {"wheel": out / WHEEL, "sdist": out / SDIST, "checksums": out / CHECKSUMS}
    assert Path(built["wheel"].read_text()).name == "aklr"
    assert result.out == "" and "adding a file []" in result.err and "flags ['--outdir']" in result.err
    assert built["checksums"].read_text() == "".join(
        f"{sha256_of(out / name)}  {name}\n" for name in (WHEEL, SDIST)
    )
    assert [call[:2] for call in calls] == [("worktree", "add"), ("tag", "--list"), ("tag", VERSION)] + [
        ("worktree", "remove")
    ]
    assert calls[0][-1] == GREEN_SHA and calls[2] == ("tag", VERSION, GREEN_SHA)
    (out / SDIST).unlink()
    monkeypatch.setenv("WHEEL_ONLY", "1")
    with pytest.raises(release.ReleaseError, match="source distribution"):
        release.build_distributions(tmp_path, GREEN_SHA, VERSION, out)


def git(root, *command):
    quiet = ("-c", "user.name=test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false")
    done = subprocess.run(["git", "-C", str(root), *quiet, *command], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def commit_files(root, files, message="change"):
    for name, text in files.items():
        path = Path(root) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    git(root, "add", "-A")
    git(root, "commit", "-q", "--allow-empty", "-m", message)
    return git(root, "rev-parse", "HEAD")


def make_repo(root):
    root.mkdir(parents=True)
    git(root, "init", "-q", "-b", "main")
    return root, commit_files(root, {"README.md": "aklr\n"}, "start")


def make_wheel(path, version="27.1.0", files=(), groups=ENTRY_POINT_GROUPS):
    path.parent.mkdir(parents=True, exist_ok=True)
    info = f"aklr-{version}.dist-info"
    with zipfile.ZipFile(path, "w") as wheel:
        wheel.writestr("aklr/__init__.py", "")
        for name in files:
            wheel.writestr(name, "{}")
        wheel.writestr(f"{info}/METADATA", f"Metadata-Version: 2.1\nName: aklr\nVersion: {version}\n")
        wheel.writestr(f"{info}/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        if groups is not None:
            entry_points = "".join(f"[{group}]\naklr = aklr:register\n\n" for group in groups)
            wheel.writestr(f"{info}/entry_points.txt", entry_points)
        wheel.writestr(f"{info}/RECORD", "")
    return path


def test_a_wheel_holds_every_file_its_commit_tracks_and_the_three_entry_points(
    release, tmp_path, monkeypatch
):
    monkeypatch.setattr(release, "run_git", release.run_real_git)
    root, start = make_repo(tmp_path / "repo")
    data = [
        "aklr/plugins/aiter/gemm/impls/gfx950/1.json",
        "aklr/plugins/sglang/README.md",
        "aklr/core/kernel/result.py",
    ]
    others = ["README.md", "tests/data.json"]
    commit = commit_files(root, dict.fromkeys([*data, *others], "{}"))
    release.verify_wheel(root, commit, VERSION, make_wheel(tmp_path / "whole" / WHEEL, files=data))
    with pytest.raises(release.ReleaseError, match=re.escape(data[1])):
        release.verify_wheel(root, commit, VERSION, make_wheel(tmp_path / "short" / WHEEL, files=data[:1]))
    with pytest.raises(release.ReleaseError, match=r"aiter\.plugins"):
        wheel = make_wheel(tmp_path / "two" / WHEEL, files=data, groups=ENTRY_POINT_GROUPS[:2])
        release.verify_wheel(root, commit, VERSION, wheel)
    with pytest.raises(release.ReleaseError, match=r"entry_points\.txt"):
        release.verify_wheel(
            root, commit, VERSION, make_wheel(tmp_path / "none" / WHEEL, files=data, groups=None)
        )
    with pytest.raises(release.ReleaseError, match="tracks no"):
        release.verify_wheel(root, start, VERSION, make_wheel(tmp_path / "start" / WHEEL))
    pyproject = (ROOT.parents[2] / "pyproject.toml").read_text()
    declared = re.findall(r'^\[project\.entry-points\."([^"]+)"\]$', pyproject, re.M)
    assert sorted(release.ENTRY_POINT_GROUPS) == sorted(declared) == sorted(ENTRY_POINT_GROUPS)


def test_the_wheel_installs_into_a_clean_environment_with_its_version_and_its_entry_points(
    release, tmp_path, monkeypatch
):
    monkeypatch.setenv("GH_TOKEN", "writes")
    release.smoke_install(make_wheel(tmp_path / WHEEL), VERSION)
    other = make_wheel(
        tmp_path / "other" / "aklr-27.1.1-py3-none-any.whl", "27.1.1", groups=ENTRY_POINT_GROUPS[:1]
    )
    with pytest.raises(release.ReleaseError) as refused:
        release.smoke_install(other, VERSION)
    said = str(refused.value)
    assert "27.1.1" in said and all(group in said for group in ENTRY_POINT_GROUPS[1:])
    assert ENTRY_POINT_GROUPS[0] not in said
    with pytest.raises(release.ReleaseError, match="install"):
        release.smoke_install(tmp_path / "missing" / WHEEL, VERSION)


GENERATED_NOTES = """## What's Changed
* feat: route `@property` by @ann-amd in https://github.com/amd/aklr/pull/1
* fix: keep @torch.compile out by @bob_amd in https://github.com/amd/aklr/pull/2
* chore: bump by @dependabot[bot] in https://github.com/amd/aklr/pull/3
* fix: a mask by @bob_amd in https://github.com/amd/aklr/pull/4

## New Contributors
* @bob_amd made their first contribution in https://github.com/amd/aklr/pull/2
* @dependabot[bot] made their first contribution in https://github.com/amd/aklr/pull/3

**Full Changelog**: https://github.com/amd/aklr/compare/v27.0.0...v27.1.0
"""


def test_the_authors_come_from_githubs_notes_after_what_was_written(release, tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("GITHUB_REPOSITORY", TEST_REPO)
    hub = release.hub
    generated = tmp_path / "generated-notes.md"
    generated.write_text(GENERATED_NOTES)
    number = hub.add_release()
    hub.write_notes(number, "Notes on `linear@1.0`.\n")
    given = ["--release", str(number), "--commit", GREEN_SHA, "--version", VERSION]
    given += ["--generated-notes", str(generated)]
    assert release.main(["credits", *given]) == 0
    assert json.loads(capsys.readouterr().out) == {"release": number, "authors": ["bob_amd", "ann-amd"]}
    written = hub.releases[number]["body"]
    assert written == (
        "Notes on `linear@1.0`.\n\n<!-- release-credits -->\n\n"
        "### Thanks\n\nThanks to @bob_amd and @ann-amd for their contributions.\n\n"
        "### New Contributors\n\n- @bob_amd made their first contribution in #2\n\n"
        "**Full Changelog**: https://github.com/amd/aklr/compare/v27.0.0...v27.1.0\n"
    )
    assert hub.releases[number]["draft"] is True and not hub.tags
    assert release.main(["credits", *given]) == 0
    assert hub.releases[number]["body"] == written


@pytest.mark.parametrize(
    ("line", "added"),
    [
        ("* fix: a mask by @bob_amd in https://x/pull/4", "### Thanks\n\nThanks to @bob_amd for their contributions.\n"),
        ("* chore: bump by @dependabot[bot] in https://x/pull/3", ""),
    ],
)  # fmt: skip
def test_a_release_with_one_author_or_none_is_credited_as_such(release, tmp_path, line, added):
    generated = tmp_path / "generated-notes.md"
    generated.write_text(f"{line}\n")
    number = release.hub.add_release(body="Notes.\n")
    make_manager(release).credits(number, GREEN_SHA, VERSION, generated)
    written = release.hub.releases[number]["body"]
    assert written.split("<!-- release-credits -->")[1].strip() == added.strip()


def test_authors_are_added_only_to_the_written_notes_of_the_draft_this_run_made(release, tmp_path):
    hub = release.hub
    generated = tmp_path / "generated-notes.md"
    generated.write_text(GENERATED_NOTES)
    manager = make_manager(release)
    number = hub.add_release(body="Notes.\n")
    with pytest.raises(release.ReleaseError, match="not the draft"):
        manager.credits(number, MAIN_SHA, VERSION, generated)
    hub.releases[number]["body"] = release.DRAFT_NOTES_PLACEHOLDER.format(version=VERSION)
    with pytest.raises(release.ReleaseError, match="not written"):
        manager.credits(number, GREEN_SHA, VERSION, generated)
    hub.releases[number].update(body="Notes.\n", draft=False)
    with pytest.raises(release.ReleaseError, match="published"):
        manager.credits(number, GREEN_SHA, VERSION, generated)
    assert not hub.write_calls()


def test_approval_and_publishing_run_although_the_jobs_of_the_other_phases_were_skipped():
    """A job whose `if` names no status function is skipped when any job before it was, at any distance, and the
    agent's job comes after `validate` and `report`, which a draft run skips."""
    lock = ROOT.parents[2] / ".github/workflows/fortnightly-release.lock.yml"
    jobs = yaml.safe_load(lock.read_text())["jobs"]
    for name, before in (
        ("credits", "agent"), ("credits", "safe_outputs"), ("approve", "credits"), ("publish", "approve"),
    ):  # fmt: skip
        assert before in jobs[name]["needs"], name
        assert "!cancelled()" in jobs[name]["if"], name
        assert f"needs.{before}.result == 'success'" in jobs[name]["if"], name
    assert "inputs.trial != true" in jobs["approve"]["if"]
    assert jobs["approve"]["environment"] == "release-approval"


def test_an_approved_draft_is_published_and_github_tags_its_commit(release):
    hub = release.hub
    number = hub.add_release()
    hub.write_notes(number, "The first release.\n")
    assert hub.releases[number]["tag_name"] == f"untagged-{number}"
    result = make_manager(release).publish(number, GREEN_SHA, VERSION)
    assert result == {
        "published": True,
        "version": VERSION,
        "commit": GREEN_SHA,
        "url": hub.releases[number]["html_url"],
        "wheel": WHEEL,
        "sdist": SDIST,
        "checksums": CHECKSUMS,
    }
    assert hub.releases[number]["draft"] is False and hub.tags == {VERSION: GREEN_SHA}
    assert hub.releases[number]["tag_name"] == VERSION
    assert hub.write_calls() == [
        (
            "api",
            f"repos/{TEST_REPO}/releases/{number}",
            "-X",
            "PATCH",
            "-f",
            f"tag_name={VERSION}",
            "-F",
            "draft=false",
        )  # fmt: skip
    ]
    hub.calls.clear()
    assert make_manager(release).publish(number, GREEN_SHA, VERSION) == result
    assert not hub.write_calls()


def test_nothing_is_published_that_nobody_must_approve_or_that_is_not_the_draft_this_run_made(release):
    hub = release.hub
    manager = make_manager(release)
    number = hub.add_release(body="Notes.\n")
    for reviewers in ([], None):
        hub.reviewers = reviewers
        with pytest.raises(release.ReleaseError, match="required reviewers"):
            manager.publish(number, GREEN_SHA, VERSION)
    hub.reviewers = ["ann"]
    with pytest.raises(subprocess.CalledProcessError):
        manager.publish(number + 1, GREEN_SHA, VERSION)
    for commit, version in ((MAIN_SHA, VERSION), (GREEN_SHA, "v27.1.1")):
        with pytest.raises(release.ReleaseError, match="draft"):
            manager.publish(number, commit, version)
    hub.write_notes(number)
    hub.releases[number]["name"] = "v27.1.1"
    with pytest.raises(release.ReleaseError, match="draft"):
        manager.publish(number, GREEN_SHA, VERSION)
    hub.releases[number]["name"] = VERSION
    for body in (release.DRAFT_NOTES_PLACEHOLDER.format(version=VERSION), "", None):
        hub.releases[number]["body"] = body
        with pytest.raises(release.ReleaseError, match="notes"):
            manager.publish(number, GREEN_SHA, VERSION)
    hub.releases[number]["body"] = "Notes.\n"
    for missing, said in ((WHEEL, "wheel"), (SDIST, "source distribution"), (CHECKSUMS, CHECKSUMS)):
        hub.releases[number]["assets"] = [{"name": name} for name in ASSETS if name != missing]
        with pytest.raises(release.ReleaseError, match=said):
            manager.publish(number, GREEN_SHA, VERSION)
    hub.releases[number]["assets"] = [
        {"name": "aklr-27.1.1-py3-none-any.whl"},
        {"name": SDIST},
        {"name": CHECKSUMS},
    ]
    with pytest.raises(release.ReleaseError, match="wheel"):
        manager.publish(number, GREEN_SHA, VERSION)
    hub.releases[number]["assets"] = [{"name": name} for name in ASSETS]
    hub.tags[VERSION] = MAIN_SHA
    with pytest.raises(release.ReleaseError, match="tag"):
        manager.publish(number, GREEN_SHA, VERSION)
    assert hub.releases[number]["draft"] is True and not hub.write_calls()


def test_a_red_validation_is_reported_once_in_an_issue(release):
    hub = release.hub
    run = hub.add_validation(GREEN_SHA, "failure", jobs={"lint": "success", **ONE_RED})
    result = make_manager(release).report(run)
    (issue,) = hub.issues
    assert result == {"reported": True, "issue": issue["number"], "url": issue["html_url"]}
    assert issue["title"] == f"Release validation failed on main at {GREEN_SHA[:12]}"
    assert issue["labels"] == ["release"]
    for said in (
        f"https://github.com/{TEST_REPO}/actions/runs/{run}",
        GREEN_SHA,
        "| `vllm / speed` | failure | Run vllm / speed |",
        f"gh run view {run} --log-failed",
        "gh workflow run fortnightly-release.lock.yml -f now=true",
    ):
        assert said in issue["body"], said
    assert "aiter / speed" not in issue["body"] and "`lint`" not in issue["body"]
    hub.calls.clear()
    assert make_manager(release).report(run) == {**result, "reported": False}
    assert not hub.write_calls()
    green = hub.add_validation(GREEN_SHA, number=2)
    with pytest.raises(release.ReleaseError, match="green"):
        make_manager(release).report(green)
    assert len(hub.issues) == 1


def test_the_kernels_are_measured_by_their_results_of_their_code_of_now(release, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from aklr.core.kernel import Kernel

    monkeypatch.setattr(release, "run_git", release.run_real_git)
    root, previous = make_repo(tmp_path / "repo")
    fields = {
        "operator": "aiter.gemm@1",
        "arch": "gfx950",
        "language": "hip",
        "requires": {},
        "entry": "a.py:run",
    }

    def kernel(source):
        return {**fields, "sources": {"a.py": source}}

    def results(name, data, *times):
        code = Kernel(id="", description="", authors=(), workloads=(), compile_flags=(), **data).code_hash()
        passed = [
            {"task": task, "passed": True, "metrics": {}}
            for task in ("static_check", "correctness", "cudagraph")
        ]
        passed.append({"task": "torch_compile", "passed": True, "metrics": {}})
        rows = [
            {
                "workload": {"axes": {"n": {"fixed": n}}},
                "tasks": [
                    *passed,
                    {"task": "performance", "passed": None, "metrics": {"kernel_ms": 1, "baseline_ms": ms}},
                ],
            }
            for n, ms in enumerate(times)
        ]
        return {
            "kernel": name,
            "arch": "gfx950",
            "machine": "MI355X",
            "hashes": {"kernel": code},
            "results": rows,
        }

    impls = "aklr/plugins/aiter/gemm/impls/gfx950/{}.json"
    files = {impls.format(name): kernel(name) for name in ("0a", "0b", "0c")}
    files[RESULTS.format("0a")] = results("0a", kernel("0a"), 2.0, 1.01)
    files[RESULTS.format("0b")] = results("0b", kernel("0b"), 4.0, 1.0, 2.0)
    files[RESULTS.format("0c")] = results("0c", kernel("an older source"), 9.0)
    commit = commit_files(root, {name: json.dumps(data) for name, data in files.items()})
    found = make_manager(release, root).perf(commit, previous)
    assert found["areas"] == [
        {"area": "aiter", "machine": "MI355X", "kernels": 2, "workloads": 3, "served": 2}
        | {"geomean": pytest.approx(8**0.5), "lowest": 2.0, "highest": 4.0}
    ]
    assert [(row["kernel"], row["served"]) for row in found["kernels"]] == [
        (impls.format("0a"), 1),
        (impls.format("0b"), 2),
    ]
    assert (found["added"], found["withdrawn"]) == ([impls.format(name) for name in ("0a", "0b", "0c")], [])


def test_the_command_line_prints_one_object_and_takes_each_commands_flags(drafting, capsys, monkeypatch):
    monkeypatch.setenv("GITHUB_REPOSITORY", TEST_REPO)
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_run")
    hub = drafting.hub
    hub.add_release("v26.12.0", RELEASED_SHA, draft=False, published_at="2027-01-06T03:00:00Z")
    green = hub.add_validation(GREEN_SHA)
    red = hub.add_validation(GREEN_SHA, "failure", 2, ONE_RED)

    def run(*argv):
        assert drafting.main(list(argv)) == 0
        return json.loads(capsys.readouterr().out)

    result = run("release-phase", "--today", "2027-01-11", "--run", str(green))
    assert (result["phase"], result["version"]) == ("draft", VERSION)
    assert run("release-phase", "--today", "2027-01-11", "--run", str(red))["phase"] == "report"
    assert run("release-phase", "--today", "2027-01-15", "--event", "schedule")["phase"] == "off"
    result = run("release-phase", "--today", "2027-01-15", "--event", "workflow_dispatch", "--now")
    assert (result["phase"], result["commit"]) == ("validate", MAIN_SHA)
    monkeypatch.setattr(drafting, "beijing_today", lambda now=None: date(2027, 1, 8))
    assert run("release-phase", "--event", "schedule")["phase"] == "validate"
    built = run("build", "--commit", GREEN_SHA, "--version", VERSION)
    assert (built["wheel"], built["sdist"], built["checksums"]) == ASSETS
    drafted = run(
        "draft",
        "--commit",
        GREEN_SHA,
        "--version",
        VERSION,
        "--previous",
        "v26.12.0",
        "--dist",
        built["dist"],
    )
    assert (drafted["version"], drafted["wheel"], drafted["sdist"]) == (VERSION, WHEEL, SDIST)
    assert "Since v26.12.0" in drafted["generated_notes"]
    assert run("report", "--run", str(red))["reported"] is True
    given = ("--release", str(drafted["release"]), "--commit", GREEN_SHA, "--version", VERSION)
    assert drafting.main(["publish", *given]) == 1
    result = capsys.readouterr()
    assert result.out == "" and result.err.startswith("release.py publish: ") and "notes" in result.err
    hub.releases[drafted["release"]]["body"] = "Notes.\n"
    assert run("publish", *given)["published"] is True
    for argv in (
        ["publish"],
        ["publish", "--pr", "7"],
        ["publish", "--release", "501", "--commit", GREEN_SHA],
        ["draft", "--commit", GREEN_SHA],
        ["build", "--commit", GREEN_SHA],
        ["build", "--commit", GREEN_SHA, "--version", VERSION, "--dist", "dist"],
        ["perf"],
        ["perf", "--commit", GREEN_SHA, "--version", VERSION],
        ["report"],
        ["release-phase", "--open"],
        ["release-phase", "--branch", "main"],
        ["notes", "--version", VERSION],
        ["phase"],
        ["upgrade"],
    ):
        with pytest.raises(SystemExit):
            drafting.main(argv)
