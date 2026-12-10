import base64
import hashlib
import importlib.util
import itertools
import json
import math
import re
import subprocess
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "automations/shepherd"
TEST_REPO = "o/r"
APP_BOT, ACTIONS_BOT = "aklr-shepherd[bot]", "github-actions[bot]"
MONDAY, TUESDAY, WEDNESDAY, THURSDAY, FRIDAY = (date(2027, 1, day) for day in (11, 12, 13, 14, 15))
VERSION = "v27.1.0"
WHEEL = "aklr-27.1.0-py3-none-any.whl"
SDIST = "aklr-27.1.0.tar.gz"
CHECKSUMS = "SHA256SUMS"
ASSETS = (WHEEL, SDIST, CHECKSUMS)
ENTRY_POINT_GROUPS = ("sglang.srt.plugins", "vllm.general_plugins", "aiter.plugins")
CREATED = "2027-01-14T02:00:00Z"
HEAD_SHA, GREEN_SHA, MAIN_SHA, RELEASED_SHA = "a" * 40, "b" * 40, "c" * 40, "9" * 40
FLOOR = "a6c759b1fc700cbe856ebc57770c549ac010ea3b"
SGLANG_AITER, VLLM_AITER = "5" * 40, "1" * 40
GPU_JOBS = ("aiter-test", "sglang-test", "vllm-test")
ONE_RED = {**dict.fromkeys(GPU_JOBS, "success"), "vllm-test": "failure"}
OFF = {"phase": "off", "version": None, "commit": None, "previous": None, "run": None, "jobs": None}


class FakeGhError(subprocess.CalledProcessError):
    def __init__(self, said):
        super().__init__(1, ["gh"], stderr=said)


class FakeGitHub:
    def __init__(self):
        self.pulls, self.comments, self.runs, self.jobs = {}, {}, {}, {}
        self.timeline, self.behind, self.files = {}, {}, {}
        self.tags, self.releases, self.calls, self.web = {}, {}, [], {}
        self.commits, self.compared, self.saml = {}, {}, False
        self.head, self.issues, self.reviewers = MAIN_SHA, [], ["ann"]
        self.release_ids = itertools.count(501)

    def add_pull(self, number=7, state="OPEN", head=HEAD_SHA, created=CREATED, **more):
        self.pulls[number] = {
            "number": number,
            "state": state,
            "headRefName": UPGRADE_BRANCH,
            "isCrossRepository": False,
            "labels": ["upgrade-stack", "ci:gpu"],
            "createdAt": created,
            "head": head,
            "mergeable": True,
            "draft": False,
            "base": "main",
            **more,
        }
        return number

    def add_ci_run(
        self, head=HEAD_SHA, conclusion="success", number=1, jobs=None, event="pull_request", **where
    ):
        status = "completed" if conclusion else "in_progress"
        run = {"id": 100 + number, "run_number": number, "status": status, "conclusion": conclusion}
        run.update(event=event, html_url=f"https://github.com/{TEST_REPO}/actions/runs/{100 + number}")
        run["head_repository"] = where.get("repository", TEST_REPO) and {
            "full_name": where.get("repository", TEST_REPO)
        }
        run["head_sha"], run["head_branch"] = head, where.get("branch", UPGRADE_BRANCH)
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

    def add_comment(self, number, body, login=APP_BOT):
        self.comments.setdefault(number, []).append({"user": {"login": login}, "body": body})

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

    def list_pulls(self, command):
        label, fields = command[command.index("--label") + 1], command[command.index("--json") + 1]
        rows = [
            {
                "number": pull["number"],
                "state": pull["state"],
                "headRefName": pull["headRefName"],
                "headRefOid": pull["head"],
                "isCrossRepository": pull["isCrossRepository"],
                "createdAt": pull["createdAt"],
            }
            for pull in self.pulls.values()
            if label in pull["labels"]
        ]
        assert set(fields.split(",")) <= set(rows[0] if rows else fields.split(",")), fields
        return json.dumps([{key: row[key] for key in fields.split(",")} for row in rows])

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
        if command[:2] == ("pr", "list"):
            return self.list_pulls(command)
        if command[:2] == ("release", "create"):
            return self.create_release(command)
        assert command[0] == "api", command
        path, given = command[1], dict(pair.split("=", 1) for pair in command[2:] if "=" in pair)
        method = command[command.index("-X") + 1] if "-X" in command else "GET"
        if path.startswith("repos/ROCm/aiter/"):
            if self.saml:
                raise FakeGhError("Resource protected by organization SAML enforcement")
            return self.aiter(path.removeprefix("repos/ROCm/aiter/"))
        if path == f"repos/{TEST_REPO}":
            return json.dumps({"default_branch": "main"})
        assert path.startswith(f"repos/{TEST_REPO}/"), path
        path = path.removeprefix(f"repos/{TEST_REPO}/")
        if path == "commits/main":
            return json.dumps({"sha": self.head})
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
        if match := re.fullmatch(r"issues/(\d+)/comments(\?.*)?", path):
            return json.dumps(self.page(self.comments.get(int(match[1]), []), path))
        if match := re.fullmatch(r"pulls/(\d+)", path):
            pull = self.pulls[int(match[1])]
            return json.dumps(
                {
                    "number": pull["number"],
                    "state": "open" if pull["state"] == "OPEN" else "closed",
                    "mergeable": pull["mergeable"],
                    "draft": pull["draft"],
                    "labels": [{"name": label} for label in pull["labels"]],
                    "head": {
                        "sha": pull["head"],
                        "ref": pull["headRefName"],
                        "repo": {"full_name": "fork/r" if pull["isCrossRepository"] else TEST_REPO},
                    },
                    "base": {"ref": pull["base"], "repo": {"default_branch": "main"}},
                }
            )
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
        if match := re.fullmatch(r"issues/(\d+)/timeline\?.*", path):
            return json.dumps(self.page(self.timeline.get(int(match[1]), []), path))
        if match := re.fullmatch(r"compare/[\w/-]+\.\.\.([0-9a-f]+)", path):
            return json.dumps({"behind_by": self.behind.get(match[1], 0)})
        if match := re.fullmatch(r"contents/stack\.json\?ref=([0-9a-f]+)", path):
            text = self.files[match[1]].encode()
            return json.dumps({"encoding": "base64", "content": base64.encodebytes(text).decode()})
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

    def aiter(self, path):
        if match := re.fullmatch(r"git/ref/tags/(.+)", path):
            if match[1] not in self.commits:
                raise FakeGhError("gh: Not Found (HTTP 404)")
            kind, _, commit = self.commits[match[1]].rpartition(":")
            return json.dumps({"object": {"type": kind or "commit", "sha": commit}})
        if match := re.fullmatch(r"git/tags/([0-9a-f]+)", path):
            return json.dumps({"object": {"type": "commit", "sha": self.commits[match[1]]}})
        base, head = re.fullmatch(r"compare/([0-9a-f]+)\.\.\.([0-9a-f]+)", path).groups()
        return json.dumps({"status": self.compared[base, head]})

    def fetch(self, url):
        self.calls.append(("fetch", url))
        if url.startswith("https://api.github.com/repos/ROCm/aiter/"):
            return self.aiter(url.removeprefix("https://api.github.com/repos/ROCm/aiter/"))
        return self.web[url]


@pytest.fixture
def release(monkeypatch):
    spec = importlib.util.spec_from_file_location("release", ROOT / "scripts/release.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    hub = FakeGitHub()
    monkeypatch.setattr(module, "run_gh", hub.gh)
    monkeypatch.setattr(module, "http_get", hub.fetch)
    module.hub = hub
    return module


def make_manager(release, root=None):
    return release.ReleaseManager(TEST_REPO, root or ROOT.parents[2])


def phase(release, today, event="schedule", run=None, now=False):
    return make_manager(release).release_phase(event, run, now, today)


def test_the_floor_is_what_the_owner_fixed(release):
    assert release.AITER_FLOOR == FLOOR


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


def test_the_timer_validates_main_unless_a_version_was_released_in_the_seven_days_before(release):
    hub = release.hub
    for day in (MONDAY, THURSDAY, FRIDAY):
        result = phase(release, day)
        assert result == {**OFF, "phase": "validate", "commit": MAIN_SHA, "reason": result["reason"]}, day
        assert result["reason"]
    hub.add_release(draft=False, published_at="2027-01-15T03:00:00Z")
    for days in (0, 3, 6, 7):
        day = FRIDAY + timedelta(days=days)
        result = phase(release, day)
        assert result == {**OFF, "reason": result["reason"]}, day
        assert VERSION in result["reason"] and "2027-01-15" in result["reason"]
        assert phase(release, day, "workflow_dispatch")["phase"] == "off", day
        assert phase(release, day, "workflow_dispatch", now=True)["phase"] == "validate", day
    for days in (-1, 8, 13, 20):
        day = FRIDAY + timedelta(days=days)
        assert phase(release, day)["phase"] == "validate", day
    assert not hub.write_calls()


def test_only_a_published_version_holds_the_timer_back_and_its_day_is_beijings(release):
    hub = release.hub
    hub.add_release("v27.1.1")
    hub.add_release("nightly", draft=False, published_at="2027-01-14T03:00:00Z")
    assert phase(release, THURSDAY)["phase"] == "validate"
    hub.add_release("v26.12.0", draft=False, published_at="2027-01-06T15:30:00Z")
    assert phase(release, THURSDAY)["phase"] == "validate"
    hub.add_release(draft=False, published_at="2027-01-06T16:30:00Z")
    result = phase(release, THURSDAY)
    assert result["phase"] == "off" and VERSION in result["reason"] and "2027-01-07" in result["reason"]


@pytest.mark.parametrize("days_to_publish", range(4))
def test_weekly_timers_act_once_a_fortnight_while_each_release_is_published_by_sunday(
    release, tmp_path, days_to_publish
):
    hub = release.hub
    upstreams(hub)
    (tmp_path / "stack.json").write_text("{}")
    monday, acted = date(2026, 12, 14), []
    for week in range(6):
        thursday = monday + timedelta(days=3)
        acted.append((upgrade(release, tmp_path, today=monday)["phase"], phase(release, thursday)["phase"]))
        if acted[-1][1] == "validate":
            published = thursday + timedelta(days=days_to_publish)
            hub.add_release(f"v0.0.{week}", draft=False, published_at=f"{published}T03:00:00Z")
        monday += timedelta(days=7)
    assert acted == [("open", "validate"), ("off", "off")] * 3


def test_a_week_that_released_nothing_is_tried_again_the_next_week(release, tmp_path):
    hub = release.hub
    upstreams(hub)
    (tmp_path / "stack.json").write_text("{}")
    assert phase(release, THURSDAY)["phase"] == "validate"
    week = timedelta(days=7)
    assert upgrade(release, tmp_path, today=MONDAY + week)["phase"] == "open"
    assert phase(release, THURSDAY + week)["phase"] == "validate"
    hub.add_release(draft=False, published_at=f"{FRIDAY + week}T03:00:00Z")
    assert upgrade(release, tmp_path, today=MONDAY + 2 * week)["phase"] == "off"
    assert phase(release, THURSDAY + 2 * week)["phase"] == "off"
    assert upgrade(release, tmp_path, today=MONDAY + 3 * week)["phase"] == "open"
    assert phase(release, THURSDAY + 3 * week)["phase"] == "validate"


def test_the_head_of_main_is_validated_unless_a_full_run_of_it_is_green_or_still_running(release):
    hub = release.hub
    result = phase(release, MONDAY, "workflow_dispatch", now=True)
    assert result == {**OFF, "phase": "validate", "commit": MAIN_SHA, "reason": result["reason"]}
    hub.add_validation(conclusion=None, jobs=dict.fromkeys(GPU_JOBS), actor="ann")
    result = phase(release, MONDAY, "workflow_dispatch", now=True)
    assert result == {**OFF, "reason": result["reason"]}
    assert f"https://github.com/{TEST_REPO}/actions/runs/101" in result["reason"]
    hub.runs.clear()
    hub.add_validation(conclusion="failure", jobs=ONE_RED)
    assert phase(release, MONDAY, "workflow_dispatch", now=True)["phase"] == "validate"
    hub.add_validation(number=2, actor="ann")
    for day, given in ((MONDAY, {"now": True}), (THURSDAY, {})):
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
    skipped = hub.add_validation(GREEN_SHA, "success", 3, {**ONE_RED, "vllm-test": "skipped"})
    assert phase(release, MONDAY, "workflow_run", skipped)["phase"] == "report"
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


def test_a_head_whose_ci_turned_green_is_announced_once(release, tmp_path):
    hub = release.hub
    line = "Stack upgrade: CI is green on {}"

    def announce():
        return upgrade(release, tmp_path, "workflow_run", UPGRADE_BRANCH)["announce_green"]

    hub.add_pull()
    hub.add_ci_run(conclusion=None, jobs=dict.fromkeys(GPU_JOBS))
    assert announce() is False
    hub.runs.clear()
    hub.add_ci_run()
    assert announce() is True
    hub.add_comment(7, line.format("9" * 12) + "\n\nAn earlier head.")
    hub.add_comment(7, line.format(HEAD_SHA[:12]) + "\n\nSomebody else.", "somebody")
    assert announce() is True
    hub.add_comment(7, "@a @b please approve and merge.\n" + line.format(HEAD_SHA[:12]))
    assert announce() is False
    hub.add_pull(head="d" * 40)
    hub.add_ci_run("d" * 40, "failure", jobs=ONE_RED)
    assert announce() is False
    hub.add_ci_run("d" * 40, number=2)
    assert announce() is True
    hub.add_comment(7, line.format("d" * 12), ACTIONS_BOT)
    assert announce() is False


def test_every_page_of_a_list_is_read(release, tmp_path):
    hub = release.hub
    hub.add_pull()
    hub.add_ci_run()
    for index in range(250):
        hub.add_comment(7, f"comment {index}", "somebody")
    hub.add_comment(7, f"Stack upgrade: CI is green on {HEAD_SHA[:12]}")
    assert upgrade(release, tmp_path, "workflow_run", UPGRADE_BRANCH)["announce_green"] is False
    hub.tags = {f"v27.1.{number}": RELEASED_SHA for number in range(250)}
    hub.add_validation()
    assert phase(release, MONDAY, "workflow_dispatch", now=True)["version"] == "v27.1.250"


def test_green_is_a_successful_run_on_the_head_whose_three_gpu_jobs_ran_and_passed(release):
    hub = release.hub
    hub.add_pull()
    assert (
        make_manager(release).status(7)["run"] is None and make_manager(release).status(7)["green"] is False
    )
    hub.add_ci_run(conclusion="failure", number=1)
    hub.add_ci_run(conclusion="success", number=3)
    hub.add_ci_run(conclusion="failure", number=2)
    hub.add_ci_run(conclusion="failure", number=9, event="push")
    hub.add_ci_run("e" * 40, "failure", number=8)
    result = make_manager(release).status(7)
    assert result["run"] == {
        "id": 103, "url": f"https://github.com/{TEST_REPO}/actions/runs/103", "status": "completed",
        "conclusion": "success",
    }  # fmt: skip
    assert result["jobs"] == dict.fromkeys(GPU_JOBS, "success") and result["green"] is True
    assert (result["pr"], result["head"]) == (7, HEAD_SHA)
    assert set(result) == {"pr", "head", "draft", "conflict", "behind", "run", "jobs", "green", "reviewers"}
    hub.add_ci_run(conclusion="success", number=4, jobs={"aiter-test": "success", "sglang-test": "success"})
    result = make_manager(release).status(7)
    assert result["jobs"]["vllm-test"] is None and result["green"] is False
    hub.add_ci_run(
        conclusion="success", number=5, jobs={**dict.fromkeys(GPU_JOBS, "success"), "vllm-test": "skipped"}
    )
    assert make_manager(release).status(7)["green"] is False
    hub.add_ci_run(conclusion=None, number=6, jobs=dict.fromkeys(GPU_JOBS))
    result = make_manager(release).status(7)
    assert (result["run"]["status"], result["run"]["conclusion"], result["green"]) == (
        "in_progress",
        None,
        False,
    )
    hub.add_ci_run(conclusion="failure", number=7)
    result = make_manager(release).status(7)
    assert result["jobs"] == dict.fromkeys(GPU_JOBS, "success") and result["green"] is False


def test_a_newer_run_that_was_cancelled_does_not_hide_the_run_that_ran(release):
    hub = release.hub
    hub.add_pull()
    hub.add_ci_run(conclusion="cancelled", number=1, jobs={})
    hub.add_ci_run(number=2)
    hub.add_ci_run(conclusion="cancelled", number=3, jobs={})
    result = make_manager(release).status(7)
    assert (result["run"]["id"], result["jobs"], result["green"]) == (
        102,
        dict.fromkeys(GPU_JOBS, "success"),
        True,
    )
    hub.add_ci_run(
        conclusion="failure", number=4, jobs={**dict.fromkeys(GPU_JOBS, "success"), "vllm-test": "failure"}
    )
    assert (
        make_manager(release).status(7)["run"]["id"] == 104
        and make_manager(release).status(7)["green"] is False
    )
    hub.runs[HEAD_SHA] = [run for run in hub.runs[HEAD_SHA] if run["conclusion"] == "cancelled"]
    result = make_manager(release).status(7)
    assert (result["run"]["id"], result["run"]["conclusion"], result["green"]) == (103, "cancelled", False)


def test_a_run_of_another_pull_request_on_the_same_commit_is_not_the_heads(release):
    hub = release.hub
    hub.add_pull()
    hub.add_ci_run(number=1)
    hub.add_ci_run(conclusion="action_required", number=2, jobs={}, repository="fork/r")
    hub.add_ci_run(conclusion="success", number=3, jobs=dict.fromkeys(GPU_JOBS, "skipped"), branch="copy")
    hub.add_ci_run(conclusion="action_required", number=4, jobs={}, repository=None)
    result = make_manager(release).status(7)
    assert (result["run"]["id"], result["green"]) == (101, True)
    hub.runs[HEAD_SHA] = hub.runs[HEAD_SHA][1:]
    result = make_manager(release).status(7)
    assert result["run"] is None and result["green"] is False


def test_the_heads_run_is_found_behind_any_number_of_other_pull_requests_runs(release):
    hub = release.hub
    hub.add_pull()
    hub.add_ci_run(number=1)
    for number in range(2, 252):
        hub.add_ci_run(conclusion="action_required", number=number, jobs={}, repository="fork/r")
    result = make_manager(release).status(7)
    assert (result["run"]["id"], result["green"]) == (101, True)


def test_the_reviewers_are_who_github_asked_and_still_asks(release):
    def asked(event, login, kind="User"):
        return {"event": event, "requested_reviewer": {"login": login, "type": kind}}

    hub = release.hub
    hub.add_pull(mergeable=False)
    hub.timeline[7] = [
        {"event": "labeled"},
        asked("review_requested", "ann"),
        asked("review_requested", "bob"),
        asked("review_requested", "Copilot", "Bot"),
        asked("review_requested", "cat"),
        {"event": "review_requested", "requested_team": {"slug": "team"}},
        asked("review_request_removed", "bob"),
    ]
    result = make_manager(release).status(7)
    assert result["reviewers"] == ["ann", "cat"]
    assert result["conflict"] is True


def test_the_status_says_whether_the_pull_request_is_still_a_draft(release):
    hub = release.hub
    hub.add_pull(draft=True)
    hub.add_pull(8)
    assert make_manager(release).status(7)["draft"] is True
    assert make_manager(release).status(8)["draft"] is False
    assert not hub.write_calls()


def test_the_status_says_how_far_the_head_is_behind_its_base(release):
    hub = release.hub
    hub.add_pull()
    assert make_manager(release).status(7)["behind"] == 0
    hub.behind[HEAD_SHA] = 3
    assert make_manager(release).status(7)["behind"] == 3
    assert not hub.write_calls()


HUB = "https://hub.docker.com/v2/repositories"
RAW = "https://raw.githubusercontent.com"
SGLANG_FILE = (
    'FROM $BASE AS gfx950\nENV AITER_COMMIT_DEFAULT="{old}"\n\n'
    'FROM $BASE_IMAGE_950_ROCM1000 AS gfx950-rocm1000\nENV BUILD_AITER_ALL="1"\n'
    'ENV AITER_COMMIT_DEFAULT="{pin}"\n\nFROM $BASE AS gfx1250-rocm1000\nENV AITER_COMMIT_DEFAULT="{old}"\n'
)


def tag(name, digest="d"):
    return {"name": name, "digest": digest and "sha256:" + digest * 64}


def upstreams(hub, sglang="v1.0.0", vllm="v0.35.0", pin="v0.1.30.post2"):
    hub.web[f"{HUB}/lmsysorg/sglang/tags?page_size=100&name=rocm10-mi35x"] = json.dumps(
        {
            "next": f"{HUB}/lmsysorg/sglang/tags?page=2",
            "results": [
                tag("v1.1.0rc1-rocm10-mi35x"),
                tag("nightly-rocm10-mi35x"),
                tag("v0.5.23-rocm10-mi35x", "c"),
            ],
        }
    )
    hub.web[f"{HUB}/lmsysorg/sglang/tags?page=2"] = json.dumps(
        {"next": None, "results": [tag("v0.9.12-rocm10-mi35x"), tag("v1.0.0-rocm10-mi35x", "a")]}
    )
    hub.web[f"{HUB}/vllm/vllm-openai-rocm/tags?page_size=100&name=rocm"] = json.dumps(
        {
            "next": None,
            "results": [
                tag("v0.35.0-rocm101-base"),
                tag("latest-rocm101"),
                tag("v0.35.0-rocm101", "b"),
                tag("v0.35.0-rocm100"),
                tag("v0.34.0-rocm100", "3"),
                tag("v0.36.0.dev1-rocm101"),
                tag("nightly-rocm101-" + "8" * 40),
            ],
        }  # fmt: skip
    )
    hub.web[f"{RAW}/sgl-project/sglang/{sglang}/docker/rocm.Dockerfile"] = SGLANG_FILE.format(
        old="0" * 40, pin=SGLANG_AITER
    )
    hub.web[f"{RAW}/vllm-project/vllm/{vllm}/docker/Dockerfile.rocm_base"] = (
        f'ARG BASE_IMAGE=rocm/dev\nARG AITER_BRANCH="{pin}"\nARG AITER_REPO="https://github.com/ROCm/aiter.git"\n'
    )
    hub.commits = {"v0.1.30.post2": VLLM_AITER}
    hub.compared = {(SGLANG_AITER, VLLM_AITER): "ahead", (FLOOR, VLLM_AITER): "ahead"}


def test_the_stack_is_the_newest_stable_images_by_digest_and_the_newer_of_their_aiters(release, tmp_path):
    upstreams(release.hub)
    image = "lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:" + "c" * 64
    now = {"sglang_image": image, "vllm_image": "vllm/vllm-openai-rocm:v0.34.0-rocm100@sha256:" + "3" * 64}
    (tmp_path / "stack.json").write_text(json.dumps({**now, "aiter_image": image, "aiter": VLLM_AITER}))
    sglang = "lmsysorg/sglang:v1.0.0-rocm10-mi35x@sha256:" + "a" * 64
    assert make_manager(release, tmp_path).stack() == {
        "stack": {
            "sglang_image": sglang,
            "vllm_image": "vllm/vllm-openai-rocm:v0.35.0-rocm101@sha256:" + "b" * 64,
            "aiter_image": sglang,
            "aiter": VLLM_AITER,
        },
        "changed": {"sglang_image": True, "vllm_image": True, "aiter_image": True, "aiter": False},
        "versions": {"sglang": "v1.0.0", "vllm": "v0.35.0"},
        "aiter": {"sglang": SGLANG_AITER, "vllm": VLLM_AITER, "floor": FLOOR, "from": "vllm"},
    }
    assert not release.hub.write_calls()


def test_the_aiter_is_never_below_the_floor_and_two_that_diverged_are_not_guessed(release, tmp_path):
    hub = release.hub
    (tmp_path / "stack.json").write_text("{}")
    upstreams(hub)
    hub.compared = {(SGLANG_AITER, VLLM_AITER): "behind", (FLOOR, SGLANG_AITER): "ahead"}
    result = make_manager(release, tmp_path).stack()
    assert (result["stack"]["aiter"], result["aiter"]["from"]) == (SGLANG_AITER, "sglang")
    for status in ("behind", "diverged"):
        hub.compared = {(SGLANG_AITER, VLLM_AITER): "ahead", (FLOOR, VLLM_AITER): status}
        result = make_manager(release, tmp_path).stack()
        assert (result["stack"]["aiter"], result["aiter"]["from"]) == (FLOOR, "floor")
    hub.compared = {(SGLANG_AITER, VLLM_AITER): "identical", (FLOOR, VLLM_AITER): "identical"}
    assert make_manager(release, tmp_path).stack()["stack"]["aiter"] == VLLM_AITER
    hub.compared = {(SGLANG_AITER, VLLM_AITER): "diverged"}
    with pytest.raises(release.ReleaseError, match="neither .* is an ancestor"):
        make_manager(release, tmp_path).stack()


def test_a_stack_that_cannot_be_read_fails(release, tmp_path):
    hub = release.hub
    (tmp_path / "stack.json").write_text("{}")
    upstreams(hub, pin="main")
    with pytest.raises(release.ReleaseError, match="main"):
        make_manager(release, tmp_path).stack()
    upstreams(hub)
    path = f"{RAW}/sgl-project/sglang/v1.0.0/docker/rocm.Dockerfile"
    hub.web[path] = hub.web[path].replace("gfx950-rocm1000", "gfx950-rocm1010")
    with pytest.raises(release.ReleaseError, match="gfx950-rocm1000"):
        make_manager(release, tmp_path).stack()
    upstreams(hub)
    hub.web[f"{HUB}/vllm/vllm-openai-rocm/tags?page_size=100&name=rocm"] = json.dumps(
        {"next": None, "results": [tag("v0.35.0-rocm101", None)]}
    )
    with pytest.raises(release.ReleaseError, match="digest"):
        make_manager(release, tmp_path).stack()


def test_aiter_is_read_without_a_token_when_its_organization_refuses_ours(release, tmp_path):
    (tmp_path / "stack.json").write_text("{}")
    upstreams(release.hub)
    release.hub.saml = True
    assert make_manager(release, tmp_path).stack()["stack"]["aiter"] == VLLM_AITER
    assert (
        "fetch",
        "https://api.github.com/repos/ROCm/aiter/git/ref/tags/v0.1.30.post2",
    ) in release.hub.calls


def test_an_annotated_tag_of_aiter_is_the_commit_it_points_at(release, tmp_path):
    (tmp_path / "stack.json").write_text("{}")
    upstreams(release.hub)
    release.hub.commits = {"v0.1.30.post2": "tag:" + "7" * 40, "7" * 40: VLLM_AITER}
    assert make_manager(release, tmp_path).stack()["aiter"]["vllm"] == VLLM_AITER


CANDIDATE = {
    "sglang_image": "lmsysorg/sglang:v1.0.0-rocm10-mi35x@sha256:" + "a" * 64,
    "vllm_image": "vllm/vllm-openai-rocm:v0.35.0-rocm101@sha256:" + "b" * 64,
    "aiter_image": "lmsysorg/sglang:v1.0.0-rocm10-mi35x@sha256:" + "a" * 64,
    "aiter": VLLM_AITER,
}
UPGRADE_BRANCH = "upgrade-stack/sglang-v1.0.0-vllm-v0.35.0"


def upgrade(release, root, event="schedule", branch=None, today=MONDAY):
    return make_manager(release, root).upgrade_phase(event, branch, today)


def add_upgrade_pr(hub, number, head, stack, **more):
    hub.add_pull(number, head=head, **more)
    hub.files[head] = json.dumps(stack, indent=2) + "\n"
    return number


def test_a_newer_upstream_stack_opens_an_upgrade_pull_request(release, tmp_path):
    upstreams(release.hub)
    (tmp_path / "stack.json").write_text("{}")
    result = upgrade(release, tmp_path)
    assert result == {
        "phase": "open", "pr": None, "superseded": [], "announce_green": False, "branch": UPGRADE_BRANCH,
        "candidate": make_manager(release, tmp_path).stack(), "reason": result["reason"],
    }  # fmt: skip
    assert result["candidate"]["stack"] == CANDIDATE and result["reason"]
    (tmp_path / "stack.json").write_text(json.dumps(CANDIDATE))
    result = upgrade(release, tmp_path)
    assert (result["phase"], result["pr"], result["branch"], result["candidate"]) == ("off", None, None, None)
    assert not release.hub.write_calls()


def test_the_timer_does_not_look_upstream_in_the_seven_days_after_a_release(release, tmp_path):
    hub = release.hub
    upstreams(hub)
    (tmp_path / "stack.json").write_text("{}")
    add_upgrade_pr(hub, 20, "e" * 40, {})
    hub.add_release(draft=False, published_at="2027-01-15T03:00:00Z")
    idle = (FRIDAY, date(2027, 1, 18), date(2027, 1, 22))
    for day in idle:
        result = upgrade(release, tmp_path, today=day)
        assert result == {
            "phase": "off", "pr": None, "superseded": [], "announce_green": False, "branch": None, "candidate": None,
            "reason": result["reason"],
        }, day  # fmt: skip
        assert VERSION in result["reason"] and "2027-01-15" in result["reason"]
    assert not [call for call in hub.calls if call[0] == "fetch"]
    for day in (MONDAY, THURSDAY, date(2027, 1, 23), date(2027, 1, 25)):
        result = upgrade(release, tmp_path, today=day)
        assert (result["phase"], result["superseded"]) == ("open", [20]), day
    for day in idle:
        assert upgrade(release, tmp_path, "workflow_dispatch", today=day)["phase"] == "open", day
        assert upgrade(release, tmp_path, "workflow_run", UPGRADE_BRANCH, day)["pr"] == 20, day


def test_an_open_upgrade_is_updated_while_it_carries_upstreams_newest_stack_and_replaced_when_not(
    release, tmp_path
):
    hub = release.hub
    upstreams(hub)
    (tmp_path / "stack.json").write_text(json.dumps(CANDIDATE))
    add_upgrade_pr(hub, 20, "e" * 40, CANDIDATE, headRefName="upgrade-stack/opened-earlier")
    result = upgrade(release, tmp_path)
    assert (result["phase"], result["pr"], result["superseded"]) == ("update", 20, [])
    assert result["branch"] == "upgrade-stack/opened-earlier"
    assert result["candidate"]["stack"] == CANDIDATE
    add_upgrade_pr(
        hub,
        21,
        "f" * 40,
        {**CANDIDATE, "vllm_image": "vllm/vllm-openai-rocm:v0.35.0-rocm101@sha256:" + "9" * 64},
    )
    result = upgrade(release, tmp_path)
    assert (result["phase"], result["pr"], result["superseded"], result["branch"]) == (
        "open",
        None,
        [20, 21],
        UPGRADE_BRANCH,
    )
    assert result["candidate"]["stack"] == CANDIDATE
    add_upgrade_pr(hub, 21, "f" * 40, CANDIDATE, state="CLOSED")
    assert (upgrade(release, tmp_path)["phase"], upgrade(release, tmp_path)["pr"]) == ("update", 20)
    assert not hub.write_calls()


def test_an_upgrade_pull_request_is_this_repositorys_labeled_one_on_an_upgrade_branch(release, tmp_path):
    hub = release.hub
    upstreams(hub)
    (tmp_path / "stack.json").write_text("{}")
    add_upgrade_pr(hub, 20, "e" * 40, {}, isCrossRepository=True)
    add_upgrade_pr(hub, 21, "e" * 40, {}, labels=["ci:gpu"])
    add_upgrade_pr(hub, 22, "e" * 40, {}, headRefName="stack/sglang-v1.0.0")
    add_upgrade_pr(hub, 23, "e" * 40, {}, labels=["release", "ci:gpu"])
    result = upgrade(release, tmp_path)
    assert (result["phase"], result["superseded"]) == ("open", [])
    for number in (20, 21, 22, 23):
        assert upgrade(release, tmp_path, "workflow_run", hub.pulls[number]["headRefName"])["phase"] == "off"


def test_a_finished_ci_run_tends_its_upgrade_without_looking_upstream_and_announces_green_once(
    release, tmp_path
):
    hub = release.hub
    assert upgrade(release, tmp_path, "workflow_run", UPGRADE_BRANCH)["phase"] == "off"
    add_upgrade_pr(hub, 20, "e" * 40, {})
    result = upgrade(release, tmp_path, "workflow_run", UPGRADE_BRANCH)
    assert result == {
        "phase": "update", "pr": 20, "superseded": [], "announce_green": False, "branch": UPGRADE_BRANCH,
        "candidate": None, "reason": result["reason"],
    }  # fmt: skip
    assert upgrade(release, tmp_path, "workflow_run", "upgrade-stack/other")["phase"] == "off"
    hub.add_ci_run("e" * 40, branch=UPGRADE_BRANCH)
    assert upgrade(release, tmp_path, "workflow_run", UPGRADE_BRANCH)["announce_green"] is True
    hub.add_comment(20, f"Another pull request: CI is green on {'e' * 12}")
    assert upgrade(release, tmp_path, "workflow_run", UPGRADE_BRANCH)["announce_green"] is True
    hub.add_comment(20, f"@a please approve.\nStack upgrade: CI is green on {'e' * 12}")
    assert upgrade(release, tmp_path, "workflow_run", UPGRADE_BRANCH)["announce_green"] is False
    assert not [call for call in hub.calls if call[0] == "fetch"] and not hub.write_calls()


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


def test_a_wheel_holds_every_plugin_data_file_its_commit_tracks_and_the_three_entry_points(release, tmp_path):
    root, start = make_repo(tmp_path / "repo")
    data = [
        "aklr/plugins/aiter/provider/gemm/impls/flydsl/kernel/1.json",
        "aklr/plugins/vllm/models/model/op/impls/flydsl/kernel/2.json",
        "aklr/plugins/sglang/monokernels/model/gfx950/kernel.hip",
        "aklr/plugins/sglang/monokernels/model/gfx950/kernel.cuh",
    ]
    others = ["aklr/plugins/README.md", "tests/data.json", "aklr/core/data.json"]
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
    package_data = pyproject.split("[tool.setuptools.package-data]")[1].split("\n\n")[0]
    assert set(release.PLUGIN_DATA_SUFFIXES) == set(re.findall(r'\*(\.\w+)"', package_data))
    assert '"aklr.plugins" = [' in package_data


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
    run = hub.add_validation(GREEN_SHA, "failure", jobs={"code-lint": "success", **ONE_RED})
    result = make_manager(release).report(run)
    (issue,) = hub.issues
    assert result == {"reported": True, "issue": issue["number"], "url": issue["html_url"]}
    assert issue["title"] == f"Release validation failed on main at {GREEN_SHA[:12]}"
    assert issue["labels"] == ["release"]
    for said in (
        f"https://github.com/{TEST_REPO}/actions/runs/{run}",
        GREEN_SHA,
        "| `vllm-test` | failure | Run vllm-test |",
        f"gh run view {run} --log-failed",
        "gh workflow run fortnightly-release.lock.yml -f now=true",
    ):
        assert said in issue["body"], said
    assert "aiter-test" not in issue["body"] and "code-lint" not in issue["body"]
    hub.calls.clear()
    assert make_manager(release).report(run) == {**result, "reported": False}
    assert not hub.write_calls()
    green = hub.add_validation(GREEN_SHA, number=2)
    with pytest.raises(release.ReleaseError, match="green"):
        make_manager(release).report(green)
    assert len(hub.issues) == 1


def geomean(values):
    return math.exp(sum(map(math.log, values)) / len(values))


def publish_site_data(root, files, message="publish"):
    branch = git(root, "rev-parse", "--abbrev-ref", "HEAD")
    known = subprocess.run(["git", "-C", str(root), "rev-parse", "--verify", "--quiet", "site-data"])
    if known.returncode:
        git(root, "checkout", "-q", "--orphan", "site-data")
        git(root, "rm", "-rfq", ".")
    else:
        git(root, "checkout", "-q", "site-data")
    commit = commit_files(root, {name: json.dumps(value) for name, value in files.items()}, message)
    git(root, "checkout", "-q", branch)
    return commit


E2E_OFF, E2E_ON = ((100.0, 10.0), (200.0, 20.0)), ((120.0, 11.0), (260.0, 24.0))


def e2e_run(model, run_id, commit, finished, image="sglang:v1", on=E2E_ON, **run):
    def points(values):
        return [
            {"workload": "chat", "conc": conc, "status": "ok", "tput_per_gpu": tput}
            | {"p90_full_response_intvty": intvty}
            for conc, (tput, intvty) in zip((1, 32), values)
        ]

    path = f"e2e/runs/{run_id}/models/{model}/targets/mi355x/frameworks/sglang/results.json"
    results = {
        "schema": 1,
        "model": {"id": model, "display_name": model.upper()},
        "target": {"id": "mi355x"},
        "framework": {"id": "sglang"},
        "run": {
            "id": str(run_id),
            "aklr_sha": commit,
            "finished_at": finished,
            "completed": True,
            "source_dirty": False,
            "image": {"run": image},
            "workloads": [{"id": "chat", "concurrency": [1, 32]}],
            **run,
        },
        "modes": {"disabled": {"points": points(E2E_OFF)}, "enabled": {"points": points(on)}},
    }
    return {path: results}


def e2e_summary(run_id, commit, finished, image="sglang:v1", on=E2E_ON):
    ratios = [after[0] / before[0] for before, after in zip(E2E_OFF, on)]
    return {
        "run_id": str(run_id),
        "run_url": f"https://github.com/{TEST_REPO}/actions/runs/{run_id}",
        "aklr_sha": commit,
        "image": image,
        "measured_at": finished,
        "matched": 2,
        "expected": 2,
        "tput_geomean_ratio": pytest.approx(geomean(ratios)),
        "intvty_geomean_ratio": pytest.approx(geomean([b[1] / a[1] for a, b in zip(E2E_OFF, on)])),
        "disabled_tput_geomean": pytest.approx(geomean([point[0] for point in E2E_OFF])),
        "enabled_tput_geomean": pytest.approx(geomean([point[0] for point in on])),
        "disabled_intvty_geomean": pytest.approx(geomean([point[1] for point in E2E_OFF])),
        "enabled_intvty_geomean": pytest.approx(geomean([point[1] for point in on])),
        "min_ratio": pytest.approx(min(ratios)),
        "max_ratio": pytest.approx(max(ratios)),
    }


def kernel_point(dims, kernel=None, speedup=None, reason=None):
    served = {"reason": "served", "kernel": kernel, "language": "flydsl", "speedup": speedup}
    return {"dims": dims, **(served if kernel else {"reason": reason or "not_qualified", "kernel": None})}


def kernel_contract(contract_id, points):
    speedups = [point["speedup"] for point in points if point["reason"] == "served"]
    status = "ok" if len(speedups) == len(points) else "partial" if speedups else "not-served"
    return {
        "contract_id": contract_id,
        "op_type": contract_id.split("@")[0],
        "group": "aiter." + contract_id.split("@")[0],
        "status": status,
        "served": len(speedups),
        "geomean": geomean(speedups) if speedups else None,
        "points": points,
    }


def kernels_section(commit, contracts):
    return {
        "kernels/section.json": {"schema": 1, "id": "kernels", "last_run": {"commit": commit}},
        "kernels/data.json": {"schema": 1, "commit": commit, "generated_at": "2027-01-01T00:00:00Z"}
        | {"contracts": contracts},
    }


@pytest.fixture
def history(tmp_path):
    root, start = make_repo(tmp_path / "repo")
    previous = commit_files(root, {"a": "1"})
    git(root, "tag", "v26.12.1", previous)
    git(root, "checkout", "-q", "-b", "pull-request")
    aside = commit_files(root, {"b": "1"})
    git(root, "checkout", "-q", "main")
    between = commit_files(root, {"a": "2"})
    commit = commit_files(root, {"a": "3"})
    later = commit_files(root, {"a": "4"})
    return root, {"start": start, "previous": previous, "aside": aside, "between": between} | {
        "commit": commit,
        "later": later,
    }


def perf_diff(release, root, commit, previous="v26.12.1", artifacts=None):
    return make_manager(release, root).perf_diff(commit, previous, "site-data", artifacts)


def test_a_models_gain_is_its_newest_complete_run_on_the_release_against_the_one_on_the_release_before(
    release, history
):
    root, at = history
    slower, faster = ((110.0, 10.5), (230.0, 22.0)), ((150.0, 12.0), (300.0, 27.0))
    site = publish_site_data(
        root,
        e2e_run("glm", 10, at["start"], "2027-01-01T00:00:00Z", on=slower)
        | e2e_run("glm", 11, at["previous"], "2027-01-02T00:00:00Z")
        | e2e_run("glm", 12, at["between"], "2027-01-03T00:00:00Z", "sglang:v2", completed=False)
        | e2e_run("glm", 13, at["commit"], "2027-01-04T00:00:00Z", "sglang:v2", faster)
        | e2e_run("glm", 14, at["later"], "2027-01-05T00:00:00Z", "sglang:v2")
        | e2e_run("glm", 15, at["aside"], "2027-01-06T00:00:00Z")
        | e2e_run("glm", 16, at["commit"], "2027-01-07T00:00:00Z", source_dirty=True)
        | e2e_run("kimi", 11, at["previous"], "2027-01-02T00:00:00Z")
        | e2e_run("muse", 13, at["commit"], "2027-01-04T00:00:00Z")
        | e2e_run("qwen", 14, at["later"], "2027-01-05T00:00:00Z"),
    )
    result = perf_diff(release, root, at["commit"])
    assert (result["commit"], result["previous"], result["site_data"]) == (at["commit"], "v26.12.1", site)
    assert result["kernels"] == {"before": None, "after": None, "added": [], "withdrawn": []} | {
        "changed": [],
        "contracts": [],
    }
    assert result["validation"] == []
    glm, kimi, muse = result["models"]
    before = e2e_summary(11, at["previous"], "2027-01-02T00:00:00Z")
    after = e2e_summary(13, at["commit"], "2027-01-04T00:00:00Z", "sglang:v2", faster)
    assert glm == {
        "group": "glm/mi355x/sglang",
        "model": "GLM",
        "target": "mi355x",
        "framework": "sglang",
        "before": before,
        "after": after,
        "same_run": False,
        "image_changed": True,
        "enabled_tput_change": pytest.approx(geomean([150.0, 300.0]) / geomean([120.0, 260.0])),
        "enabled_intvty_change": pytest.approx(geomean([12.0, 27.0]) / geomean([11.0, 24.0])),
    }
    assert (kimi["group"], kimi["before"], kimi["after"]) == ("kimi/mi355x/sglang", before, before)
    assert (kimi["same_run"], kimi["image_changed"]) == (True, False)
    assert (kimi["enabled_tput_change"], kimi["enabled_intvty_change"]) == (None, None)
    assert (muse["group"], muse["before"]) == ("muse/mi355x/sglang", None)
    assert muse["after"] == e2e_summary(13, at["commit"], "2027-01-04T00:00:00Z")
    assert (muse["same_run"], muse["image_changed"], muse["enabled_tput_change"]) == (False, None, None)

    first = perf_diff(release, root, at["commit"], None)
    assert first["previous"] is None
    assert [(model["group"], model["before"]) for model in first["models"]] == [
        ("glm/mi355x/sglang", None),
        ("kimi/mi355x/sglang", None),
        ("muse/mi355x/sglang", None),
    ]
    assert first["models"][0]["after"] == after and first["models"][1]["after"] == before


def test_runs_that_measured_other_workloads_give_ratios_and_no_change_of_absolute_throughput(
    release, history
):
    root, at = history
    other = [{"id": "chat", "concurrency": [1, 64]}]
    files = e2e_run("glm", 11, at["previous"], "2027-01-02T00:00:00Z") | e2e_run(
        "glm", 13, at["commit"], "2027-01-04T00:00:00Z", workloads=other
    )
    (results,) = [value for name, value in files.items() if "/13/" in name]
    for mode in results["modes"].values():
        mode["points"][1]["conc"] = 64
    publish_site_data(root, files)
    (glm,) = perf_diff(release, root, at["commit"])["models"]
    assert glm["before"]["run_id"] == "11" and glm["after"]["run_id"] == "13"
    assert (glm["same_run"], glm["image_changed"]) == (False, False)
    assert (glm["enabled_tput_change"], glm["enabled_intvty_change"]) == (None, None)


def test_the_kernels_are_compared_between_what_was_published_for_each_release(release, history):
    root, at = history
    gemm, attn, topk = "gemm@1.0", "attn@1.0", "topk@1.0"
    old = [
        kernel_contract(
            gemm,
            [
                kernel_point({"n": "1"}, "gemm_a", 2.0),
                kernel_point({"n": "2"}, "gemm_a", 1.5),
                kernel_point({"n": "3"}),
            ],
        ),
        kernel_contract(attn, [kernel_point({"t": "1"}, "attn_old", 1.2)]),
    ]
    new = [
        kernel_contract(
            gemm,
            [
                kernel_point({"n": "1"}, "gemm_a", 2.2),
                kernel_point({"n": "2"}, "gemm_b", 1.8),
                kernel_point({"n": "3"}, "gemm_b", 1.1),
            ],
        ),
        kernel_contract(attn, [kernel_point({"t": "1"}, reason="not_measured")]),
        kernel_contract(topk, [kernel_point({"k": "1"}, "topk_new", 3.0)]),
    ]
    publish_site_data(root, kernels_section(at["start"], []))
    before_site = publish_site_data(root, kernels_section(at["previous"], old))
    publish_site_data(root, kernels_section(at["between"], old))
    after_site = publish_site_data(root, kernels_section(at["commit"], new))
    publish_site_data(root, kernels_section(at["later"], []))
    result = perf_diff(release, root, at["commit"])
    kernels = result["kernels"]
    assert result["models"] == []
    assert kernels["before"] == {
        "commit": at["previous"],
        "exact": True,
        "site_data": before_site,
        "generated_at": "2027-01-01T00:00:00Z",
        "contracts": 2,
        "points": 4,
        "served": 3,
        "kernels": 2,
        "status_counts": {"ok": 1, "partial": 1},
    }
    assert kernels["after"] == {
        "commit": at["commit"],
        "exact": True,
        "site_data": after_site,
        "generated_at": "2027-01-01T00:00:00Z",
        "contracts": 3,
        "points": 5,
        "served": 4,
        "kernels": 3,
        "status_counts": {"not-served": 1, "ok": 2},
    }
    assert kernels["added"] == [
        {"contract_id": gemm, "kernel": "gemm_b", "language": "flydsl", "served": 2}
        | {"geomean": pytest.approx(geomean([1.8, 1.1])), "lowest": 1.1, "highest": 1.8},
        {"contract_id": topk, "kernel": "topk_new", "language": "flydsl", "served": 1}
        | {"geomean": pytest.approx(3.0), "lowest": 3.0, "highest": 3.0},
    ]
    assert kernels["withdrawn"] == [
        {"contract_id": attn, "kernel": "attn_old", "language": "flydsl", "served": 1}
        | {"geomean": pytest.approx(1.2), "lowest": 1.2, "highest": 1.2},
    ]
    assert kernels["changed"] == [
        {"contract_id": gemm, "kernel": "gemm_a", "points": 1}
        | {"before_geomean": pytest.approx(2.0), "after_geomean": pytest.approx(2.2)},
    ]
    assert kernels["contracts"] == [
        {
            "contract_id": attn,
            "group": "aiter.attn",
            "before": {"status": "ok", "points": 1, "served": 1, "geomean": pytest.approx(1.2)},
            "after": {"status": "not-served", "points": 1, "served": 0, "geomean": None},
            "matched": {"points": 0, "before_geomean": None, "after_geomean": None},
        },
        {
            "contract_id": gemm,
            "group": "aiter.gemm",
            "before": {"status": "partial", "points": 3, "served": 2}
            | {"geomean": pytest.approx(geomean([2.0, 1.5]))},
            "after": {"status": "ok", "points": 3, "served": 3}
            | {"geomean": pytest.approx(geomean([2.2, 1.8, 1.1]))},
            "matched": {"points": 2, "before_geomean": pytest.approx(geomean([2.0, 1.5]))}
            | {"after_geomean": pytest.approx(geomean([2.2, 1.8]))},
        },
        {
            "contract_id": topk,
            "group": "aiter.topk",
            "before": None,
            "after": {"status": "ok", "points": 1, "served": 1, "geomean": pytest.approx(3.0)},
            "matched": None,
        },
    ]

    first = perf_diff(release, root, at["commit"], None)["kernels"]
    assert first["before"] is None and first["after"] == kernels["after"]
    assert (first["added"], first["withdrawn"], first["changed"]) == ([], [], [])
    assert [contract["before"] for contract in first["contracts"]] == [None, None, None]
    aside = perf_diff(release, root, at["commit"], at["aside"])["kernels"]["before"]
    assert (aside["commit"], aside["exact"], aside["site_data"]) == (at["previous"], False, before_site)
    unpublished = perf_diff(release, root, at["start"], None)["kernels"]
    assert (unpublished["after"]["commit"], unpublished["after"]["contracts"]) == (at["start"], 0)


def test_the_green_runs_reports_are_counted_and_where_nothing_is_published_nothing_is_compared(
    release, history, tmp_path
):
    root, at = history
    artifacts = tmp_path / "artifacts"

    def record(axes, verdict="passed", speedup=1.5):
        return {
            "schema_path": "aklr/plugins/aiter/provider/gemm/impls/flydsl/kernel/1.json",
            "workload": {"axes": axes},
            "verdict": verdict,
            "is_demoted": verdict != "passed",
            "versus": "baseline",
            "comparison": {"speedup": speedup},
        }

    report = {
        "head_sha": at["commit"],
        "platform": {"hardware": "MI355X"},
        "validators": [
            {"name": "audit", "status": "passed"},
            {"name": "bench", "status": "passed", "records": [record({"n": 1}), record({"n": 2})]}
            | {"demotions": [{}]},
        ],
    }
    report["validators"][1]["records"].append(record({"n": 3}, "regressed", 0.9))
    for name, head in (
        ("validation-report-aiter-test-1", at["commit"]),
        ("validation-report-vllm-test-1", "f" * 40),
    ):
        (artifacts / name).mkdir(parents=True)
        (artifacts / name / "report.json").write_text(json.dumps({**report, "head_sha": head}))
    (artifacts / "validation-check-vllm-test-1").mkdir()
    (artifacts / "validation-check-vllm-test-1/report.json").write_text(json.dumps({"validators": []}))
    (artifacts / "validation-report-sglang-test-1").mkdir()
    result = perf_diff(release, root, at["commit"], artifacts=artifacts)
    assert (result["site_data"], result["models"], result["kernels"]) == (None, [], None)
    aiter, vllm = result["validation"]
    assert aiter == {
        "artifact": "validation-report-aiter-test-1",
        "head_sha": at["commit"],
        "matches_commit": True,
        "hardware": "MI355X",
        "validators": {"audit": "passed", "bench": "passed"},
        "points": 3,
        "passed": 2,
        "demoted": [
            {
                "schema_path": "aklr/plugins/aiter/provider/gemm/impls/flydsl/kernel/1.json",
                "workload": {"axes": {"n": 3}},
                "verdict": "regressed",
                "speedup": 0.9,
            }
        ],
    }
    assert (vllm["artifact"], vllm["matches_commit"]) == ("validation-report-vllm-test-1", False)
    publish_site_data(root, {"agentx/section.json": {"schema": 1}})
    empty = perf_diff(release, root, at["commit"])
    assert empty["site_data"] and empty["models"] == [] and empty["validation"] == []
    assert empty["kernels"] == {"before": None, "after": None, "added": [], "withdrawn": []} | {
        "changed": [],
        "contracts": [],
    }


def test_the_command_line_prints_one_object_and_takes_each_commands_flags(drafting, capsys, monkeypatch):
    monkeypatch.setenv("GITHUB_REPOSITORY", TEST_REPO)
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_run")
    hub = drafting.hub
    hub.add_pull()
    hub.add_release("v26.12.0", RELEASED_SHA, draft=False, published_at="2027-01-06T03:00:00Z")
    green = hub.add_validation(GREEN_SHA)
    red = hub.add_validation(GREEN_SHA, "failure", 2, ONE_RED)

    def run(*argv):
        assert drafting.main(list(argv)) == 0
        return json.loads(capsys.readouterr().out)

    result = run("release-phase", "--today", "2027-01-11", "--run", str(green))
    assert (result["phase"], result["version"]) == ("draft", VERSION)
    assert run("release-phase", "--today", "2027-01-11", "--run", str(red))["phase"] == "report"
    assert run("release-phase", "--today", "2027-01-11", "--event", "schedule")["phase"] == "off"
    result = run("release-phase", "--today", "2027-01-11", "--event", "workflow_dispatch", "--now")
    assert (result["phase"], result["commit"]) == ("validate", MAIN_SHA)
    monkeypatch.setattr(drafting, "beijing_today", lambda now=None: THURSDAY)
    assert run("release-phase", "--event", "schedule")["phase"] == "validate"
    assert run("upgrade-phase", "--branch", "upgrade-stack/other")["phase"] == "off"
    assert run("upgrade-phase", "--branch", UPGRADE_BRANCH)["pr"] == 7
    result = run("upgrade-phase", "--event", "schedule", "--today", "2027-01-11")
    assert (result["phase"], result["pr"]) == ("off", None) and "2027-01-06" in result["reason"]
    result = run("status", "--pr", "7")
    assert (result["pr"], result["behind"]) == (7, 0)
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
    compared = run("perf-diff", "--commit", GREEN_SHA, "--site-data", "refs/heads/no-such-branch")
    assert compared == {"commit": GREEN_SHA, "previous": None, "site_data": None, "models": []} | {
        "kernels": None,
        "validation": [],
    }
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
        ["perf-diff"],
        ["perf-diff", "--commit", GREEN_SHA, "--version", VERSION],
        ["report"],
        ["status"],
        ["status", "--pr", "7", "--today", "2027-01-15"],
        ["stack", "--today", "2027-01-15"],
        ["release-phase", "--open"],
        ["release-phase", "--branch", "main"],
        ["upgrade-phase", "--now"],
        ["upgrade-phase", "--run", "101"],
        ["notes", "--version", VERSION],
        ["phase"],
        ["upgrade"],
    ):
        with pytest.raises(SystemExit):
            drafting.main(argv)
