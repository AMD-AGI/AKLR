import base64
import importlib.util
import json
import re
import subprocess
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "automations/shepherd"
TEST_REPO = "o/r"
APP_BOT, ACTIONS_BOT = "aklr-shepherd[bot]", "github-actions[bot]"
ANCHOR = date(2026, 12, 18)
MONDAY, TUESDAY, WEDNESDAY, THURSDAY, FRIDAY = (date(2027, 1, day) for day in (11, 12, 13, 14, 15))
VERSION = "v27.1.0"
CREATED = "2027-01-14T02:00:00Z"
HEAD_SHA, MERGE_SHA, MAIN_SHA = "a" * 40, "b" * 40, "c" * 40
FLOOR = "a6c759b1fc700cbe856ebc57770c549ac010ea3b"
SGLANG_AITER, VLLM_AITER = "5" * 40, "1" * 40
GPU_JOBS = ("aiter-test", "sglang-test", "vllm-test")
NOTES = (
    "# Release notes\n\n## v27.10.0 (2027-10-08)\n\nLater.\n\n"
    "## v27.1.0 (2027-01-15)\n\nThe first release.\n\n### Highlights\n\n- One.\n\n"
    "## v26.12.0 (2026-12-18)\n\nEarlier.\n"
)


class FakeGhError(subprocess.CalledProcessError):
    def __init__(self, said):
        super().__init__(1, ["gh"], stderr=said)


class FakeGitHub:
    def __init__(self):
        self.pulls, self.comments, self.runs, self.jobs = {}, {}, {}, {}
        self.timeline, self.behind, self.files = {}, {}, {}
        self.tags, self.releases, self.calls, self.web = {}, {}, [], {}
        self.commits, self.compared, self.saml = {}, {}, False

    def add_pull(self, number=7, version=VERSION, state="OPEN", head=HEAD_SHA, created=CREATED, **more):
        self.pulls[number] = {
            "number": number,
            "state": state,
            "headRefName": f"release/{version}",
            "isCrossRepository": False,
            "labels": ["release", "ci:gpu"],
            "createdAt": created,
            "head": head,
            "merge_commit": MERGE_SHA if state == "MERGED" else None,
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
        run["head_branch"] = where.get("branch", f"release/{VERSION}")
        self.runs.setdefault(head, []).append(run)
        self.jobs[run["id"]] = dict.fromkeys(GPU_JOBS, "success") if jobs is None else jobs
        return run["id"]

    def add_comment(self, number, body, login=APP_BOT):
        self.comments.setdefault(number, []).append({"user": {"login": login}, "body": body})

    def write_calls(self):
        return [call for call in self.calls if "-f" in call or call[0] == "release" and call[1] != "view"]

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

    def gh(self, *command):
        self.calls.append(command)
        if command[:2] == ("pr", "list"):
            return self.list_pulls(command)
        if command[:2] == ("release", "view"):
            if command[2] not in self.releases:
                raise FakeGhError("release not found")
            return json.dumps(self.releases[command[2]])
        if command[:2] == ("release", "create"):
            assert self.tags[command[2]] and "--verify-tag" in command
            notes = Path(command[command.index("--notes-file") + 1]).read_text()
            self.releases[command[2]] = {"assets": [{"name": Path(command[-1]).name}], "notes": notes}
            return ""
        if command[:2] == ("release", "upload"):
            self.releases[command[2]]["assets"].append({"name": Path(command[3]).name})
            return ""
        assert command[0] == "api", command
        path, given = command[1], dict(pair.split("=", 1) for pair in command[2:] if "=" in pair)
        if path.startswith("repos/ROCm/aiter/"):
            if self.saml:
                raise FakeGhError("Resource protected by organization SAML enforcement")
            return self.aiter(path.removeprefix("repos/ROCm/aiter/"))
        assert path.startswith(f"repos/{TEST_REPO}/"), path
        path = path.removeprefix(f"repos/{TEST_REPO}/")
        if match := re.fullmatch(r"issues/(\d+)/comments(\?.*)?", path):
            number = int(match[1])
            if given:
                self.add_comment(number, given["body"], ACTIONS_BOT)
                return "{}"
            return json.dumps(self.page(self.comments.get(number, []), path))
        if match := re.fullmatch(r"pulls/(\d+)", path):
            pull = self.pulls[int(match[1])]
            merged = pull["state"] == "MERGED"
            return json.dumps(
                {
                    "number": pull["number"],
                    "state": "open" if pull["state"] == "OPEN" else "closed",
                    "merged": merged,
                    "merge_commit_sha": pull["merge_commit"],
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
                {"name": name, "conclusion": conclusion, "status": "completed" if conclusion else "queued"}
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
        if path == "git/refs":
            self.tags[given["ref"].removeprefix("refs/tags/")] = given["sha"]
            return "{}"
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


def make_manager(release, root=None, config=None):
    return release.ReleaseManager(TEST_REPO, root or ROOT.parents[2], config or ROOT / "RESOURCES.md")


def phase(release, today, event="schedule", branch=None, opening=False):
    return make_manager(release).release_phase(event, branch, opening, today)


def test_the_anchor_and_the_floor_are_what_the_owner_fixed(release):
    assert release.load_release_anchor(ROOT / "RESOURCES.md") == ANCHOR
    assert release.AITER_FLOOR == FLOOR


def test_only_the_calendar_needs_the_anchor(release, tmp_path):
    config = tmp_path / "RESOURCES.md"
    config.write_text("---\nmode: run\n---\n")
    release.hub.add_pull(created="2027-01-01T02:00:00Z")
    with pytest.raises(release.ReleaseError, match="release.anchor"):
        make_manager(release, config=config).release_phase("schedule", day=MONDAY)
    result = make_manager(release, config=config).release_phase(
        "workflow_run", f"release/{VERSION}", day=MONDAY
    )
    assert (result["phase"], result["pr"]) == ("update", 7)
    assert (
        make_manager(release, config=config).release_phase("workflow_dispatch", opening=True, day=MONDAY)[
            "phase"
        ]
        == "off"
    )
    with pytest.raises(release.ReleaseError, match="release.anchor"):
        make_manager(release, config=config).upgrade_phase("schedule", day=MONDAY)
    assert (
        make_manager(release, config=config).upgrade_phase("workflow_run", "upgrade-stack/x", MONDAY)["phase"]
        == "off"
    )


@pytest.mark.parametrize(
    "anchor",
    [date(2026, 12, 16), date(2026, 12, 17), date(2026, 12, 20), date(2026, 12, 21)],
    ids=["wednesday", "thursday", "sunday", "monday"],
)
def test_the_release_day_takes_its_weekday_from_the_anchor(release, tmp_path, anchor):
    config = tmp_path / "RESOURCES.md"
    config.write_text(f"---\nrelease: {{anchor: {anchor}}}\n---\n")
    calendar, eve, period = (
        make_manager(release, config=config),
        anchor - timedelta(days=1),
        timedelta(days=14),
    )
    for day in (eve - timedelta(days=1), anchor + timedelta(days=1), eve + period - timedelta(days=1)):
        assert calendar.release_phase("schedule", day=day)["phase"] == "off", day
    for day, due in ((eve, anchor), (anchor, anchor), (eve + period, anchor + period)):
        result = calendar.release_phase("schedule", day=day)
        assert (result["phase"], result["date"]) == ("open", due.isoformat()), day
        assert not re.search("day\\b", result["reason"].replace("release day", "")), result["reason"]


@pytest.mark.parametrize(
    "tags, day, version",
    [
        ([], date(2026, 12, 18), "v26.12.0"),
        (["v26.12.0"], date(2026, 12, 18), "v26.12.1"),
        (["v26.12.1"], date(2026, 12, 18), "v26.12.2"),
        (["v26.12.0", "v26.12.3", "v26.12.10"], date(2026, 12, 31), "v26.12.11"),
        (
            ["v26.11.4", "v26.1.3", "v25.12.7", "v26.120.0", "v26.12.0rc1", "v27.12.0"],
            date(2026, 12, 18),
            "v26.12.0",
        ),
        (["v26.12.0"], date(2027, 1, 1), "v27.1.0"),
        (["v27.1.0"], date(2027, 1, 15), "v27.1.1"),
    ],
    ids=["none", "next", "after-a-gap", "numeric", "other-months", "january", "january-next"],
)
def test_a_version_is_the_year_the_month_and_the_next_free_number_of_its_day(release, tags, day, version):
    release.hub.tags = dict.fromkeys(tags, MERGE_SHA)
    result = phase(release, day, "workflow_dispatch", opening=True)
    assert (result["phase"], result["version"], result["date"]) == ("open", version, day.isoformat())


def test_the_day_is_beijings(release):
    assert release.beijing_today(datetime(2027, 1, 14, 16, 30, tzinfo=timezone.utc)) == FRIDAY
    assert release.beijing_today(datetime(2027, 1, 14, 15, 30, tzinfo=timezone.utc)) == THURSDAY


def test_a_release_day_is_the_anchor_or_a_whole_number_of_fortnights_after_it(release):
    for day in (
        date(2026, 12, 10),
        date(2026, 12, 16),
        MONDAY,
        WEDNESDAY,
        date(2027, 1, 7),
        date(2027, 1, 16),
    ):
        assert phase(release, day)["phase"] == "off", day
    windows = {
        date(2026, 12, 17): ("v26.12.0", "2026-12-18"),
        date(2026, 12, 18): ("v26.12.0", "2026-12-18"),
        date(2026, 12, 31): ("v27.1.0", "2027-01-01"),
        THURSDAY: (VERSION, "2027-01-15"),
        FRIDAY: (VERSION, "2027-01-15"),
        date(2027, 1, 28): (VERSION, "2027-01-29"),
    }
    for day, (version, due) in windows.items():
        result = phase(release, day)
        assert result == {
            "phase": "open", "version": version, "date": due, "pr": None, "superseded": [],
            "announce_green": False, "reason": result["reason"],
        }, day  # fmt: skip
        assert result["reason"]


@pytest.mark.parametrize("state", ["OPEN", "MERGED", "CLOSED"])
def test_a_window_opens_once_whatever_became_of_the_pull_request_opened_in_it(release, state):
    release.hub.add_pull(state=state, created="2027-01-13T16:30:00Z")
    for day in (THURSDAY, FRIDAY):
        result = phase(release, day)
        assert (result["phase"], result["pr"]) == (("update", 7) if state == "OPEN" else ("off", None)), day
    release.hub.add_pull(state=state, created="2027-01-13T15:30:00Z")
    result = phase(release, THURSDAY)
    assert (result["phase"], result["superseded"]) == ("open", [7] if state == "OPEN" else [])


def test_an_open_pull_request_is_updated_outside_the_window_and_closed_for_the_next_one(release):
    hub = release.hub
    hub.add_pull(5, version="v26.12.0", created="2026-12-17T02:00:00Z")
    result = phase(release, MONDAY)
    assert (result["phase"], result["pr"], result["version"], result["superseded"]) == (
        "update",
        5,
        "v26.12.0",
        [],
    )
    hub.add_pull(6, version="v27.1.0", created="2026-12-31T02:00:00Z")
    assert (phase(release, MONDAY)["pr"], phase(release, MONDAY)["version"]) == (6, "v27.1.0")
    result = phase(release, THURSDAY)
    assert (result["phase"], result["pr"], result["version"], result["superseded"]) == (
        "open",
        None,
        VERSION,
        [5, 6],
    )


def test_a_release_pull_request_is_this_repositorys_labeled_one_on_a_version_branch(release):
    hub = release.hub
    hub.add_pull(3, isCrossRepository=True)
    hub.add_pull(4, labels=["ci:gpu"])
    hub.add_pull(5, version="notes")
    hub.add_pull(6, version="v27.1.0-rc")
    for day in (MONDAY, THURSDAY):
        result = phase(release, day)
        assert (result["phase"], result["pr"], result["superseded"]) == (
            "off" if day == MONDAY else "open",
            None,
            [],
        )
    assert phase(release, MONDAY, "workflow_run", f"release/{VERSION}")["phase"] == "off"
    assert phase(release, MONDAY, "workflow_dispatch", opening=True)["phase"] == "open"


def test_a_finished_ci_run_tends_only_the_open_release_pull_request_of_its_branch(release):
    hub = release.hub
    assert phase(release, THURSDAY, "workflow_run", f"release/{VERSION}")["phase"] == "off"
    hub.add_pull(created="2027-01-01T02:00:00Z")
    result = phase(release, MONDAY, "workflow_run", f"release/{VERSION}")
    assert (result["phase"], result["pr"], result["version"], result["superseded"]) == (
        "update",
        7,
        VERSION,
        [],
    )
    result = phase(release, THURSDAY, "workflow_run", f"release/{VERSION}")
    assert (result["phase"], result["pr"], result["superseded"]) == ("update", 7, [])
    for branch in ("release/v26.12.0", None):
        result = phase(release, MONDAY, "workflow_run", branch)
        assert (result["phase"], result["pr"], result["version"]) == ("off", None, None)
    hub.add_pull(state="MERGED")
    assert phase(release, MONDAY, "workflow_run", f"release/{VERSION}")["phase"] == "off"


def test_a_release_asked_for_by_hand_opens_now_unless_one_is_open(release):
    hub = release.hub
    result = phase(release, MONDAY, "workflow_dispatch", opening=True)
    assert result == {
        "phase": "open", "version": VERSION, "date": "2027-01-11", "pr": None, "superseded": [], "announce_green": False,
        "reason": result["reason"],
    }  # fmt: skip
    hub.add_pull(5, version="v26.12.0", created="2026-12-17T02:00:00Z")
    for day in (MONDAY, THURSDAY):
        result = phase(release, day, "workflow_dispatch", opening=True)
        assert (result["phase"], result["version"], result["pr"], result["superseded"]) == (
            "off",
            None,
            None,
            [],
        )
        assert "#5" in result["reason"]
    hub.add_pull(5, version="v26.12.0", state="MERGED", created="2026-12-17T02:00:00Z")
    assert phase(release, MONDAY, "workflow_dispatch", opening=True)["phase"] == "open"


def test_a_patch_takes_the_next_number_of_its_month_and_the_regular_release_shifts(release):
    hub = release.hub

    def released(number, day, created):
        result = phase(release, day, "workflow_dispatch", opening=day.weekday() != 3)
        assert result["phase"] == "open", day
        hub.add_pull(number, version=result["version"], state="MERGED", created=created)
        hub.tags[result["version"]] = MERGE_SHA
        return result["version"]

    assert released(1, date(2026, 12, 17), "2026-12-17T02:00:00Z") == "v26.12.0"
    assert released(2, date(2026, 12, 31), "2026-12-31T02:00:00Z") == "v27.1.0"
    assert phase(release, THURSDAY)["version"] == "v27.1.1"
    assert released(3, date(2027, 1, 6), "2027-01-06T02:00:00Z") == "v27.1.1"
    assert released(4, THURSDAY, CREATED) == "v27.1.2"


def test_a_head_whose_ci_turned_green_is_announced_once(release):
    hub = release.hub
    hub.add_pull(created="2027-01-01T02:00:00Z")
    hub.add_ci_run(conclusion=None, jobs=dict.fromkeys(GPU_JOBS))
    assert phase(release, MONDAY, "workflow_run", f"release/{VERSION}")["announce_green"] is False
    hub.runs.clear()
    hub.add_ci_run()
    assert phase(release, MONDAY, "workflow_run", f"release/{VERSION}")["announce_green"] is True
    assert phase(release, MONDAY)["announce_green"] is True
    hub.add_comment(7, f"Release {VERSION}: CI is green on {'9' * 12}\n\nAn earlier head.")
    hub.add_comment(7, f"Release {VERSION}: CI is green on {HEAD_SHA[:12]}\n\nSomebody else.", "somebody")
    assert phase(release, MONDAY)["announce_green"] is True
    hub.add_comment(7, f"@a @b please approve and merge.\nRelease {VERSION}: CI is green on {HEAD_SHA[:12]}")
    assert phase(release, MONDAY, "workflow_run", f"release/{VERSION}")["announce_green"] is False
    hub.add_pull(head="d" * 40, created="2027-01-01T02:00:00Z")
    hub.add_ci_run("d" * 40, "failure", jobs={**dict.fromkeys(GPU_JOBS, "success"), "vllm-test": "failure"})
    assert phase(release, MONDAY)["announce_green"] is False
    hub.add_ci_run("d" * 40, number=2)
    assert phase(release, MONDAY)["announce_green"] is True
    hub.add_comment(7, f"Release {VERSION}: CI is green on {'d' * 12}", ACTIONS_BOT)
    assert phase(release, MONDAY)["announce_green"] is False


def test_every_page_of_a_list_is_read(release):
    release.hub.add_pull(created="2027-01-01T02:00:00Z")
    release.hub.add_ci_run()
    for index in range(250):
        release.hub.add_comment(7, f"comment {index}", "somebody")
    release.hub.add_comment(7, f"Release {VERSION}: CI is green on {HEAD_SHA[:12]}")
    assert phase(release, MONDAY)["announce_green"] is False
    release.hub.tags = {f"v27.1.{number}": MERGE_SHA for number in range(250)}
    release.hub.pulls.clear()
    assert phase(release, MONDAY, "workflow_dispatch", opening=True)["version"] == "v27.1.250"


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
    assert phase(release, MONDAY, "workflow_run", f"release/{VERSION}")["announce_green"] is True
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


def test_the_notes_of_a_version_are_its_section_as_written(release):
    heading, body = release.extract_notes_section(NOTES, VERSION)
    assert heading == "## v27.1.0 (2027-01-15)"
    assert body == "The first release.\n\n### Highlights\n\n- One.\n"
    assert release.extract_notes_section(NOTES, "v26.12.0")[1] == "Earlier.\n"
    with pytest.raises(release.ReleaseError, match="v27.2.0"):
        release.extract_notes_section(NOTES, "v27.2.0")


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
    given = {"headRefName": UPGRADE_BRANCH, "labels": ["upgrade-stack", "ci:gpu"]}
    hub.add_pull(number, head=head, **{**given, **more})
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


def test_the_timer_looks_upstream_only_in_the_week_before_a_release_day(release, tmp_path):
    hub = release.hub
    upstreams(hub)
    (tmp_path / "stack.json").write_text("{}")
    add_upgrade_pr(hub, 20, "e" * 40, {})
    idle = (
        date(2026, 11, 30),
        date(2026, 12, 7),
        date(2027, 1, 4),
        date(2027, 1, 8),
        date(2027, 1, 16),
        date(2027, 1, 18),
    )
    for day in idle:
        result = upgrade(release, tmp_path, today=day)
        assert result == {
            "phase": "off", "pr": None, "superseded": [], "announce_green": False, "branch": None, "candidate": None,
            "reason": result["reason"],
        }, day  # fmt: skip
        assert "release day" in result["reason"]
    assert not [call for call in hub.calls if call[0] == "fetch"]
    for day in (date(2026, 12, 14), date(2027, 1, 9), MONDAY, FRIDAY, date(2027, 1, 25)):
        result = upgrade(release, tmp_path, today=day)
        assert (result["phase"], result["superseded"]) == ("open", [20]), day
    for day in idle:
        assert upgrade(release, tmp_path, "workflow_dispatch", today=day)["phase"] == "open", day
        assert upgrade(release, tmp_path, "workflow_run", UPGRADE_BRANCH, day)["pr"] == 20, day


@pytest.mark.parametrize("weekday", range(7))
def test_a_weekly_timer_looks_upstream_once_a_fortnight_whatever_its_weekday(release, tmp_path, weekday):
    upstreams(release.hub)
    (tmp_path / "stack.json").write_text("{}")
    first = date(2026, 12, 14) + timedelta(days=weekday)
    looked = [
        upgrade(release, tmp_path, today=first + timedelta(days=7 * week))["phase"] for week in range(8)
    ]
    assert looked == (["open", "off"] if weekday <= 4 else ["off", "open"]) * 4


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
    hub.add_pull(23)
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
    hub.add_comment(20, f"Release {VERSION}: CI is green on {'e' * 12}")
    assert upgrade(release, tmp_path, "workflow_run", UPGRADE_BRANCH)["announce_green"] is True
    hub.add_comment(20, f"@a please approve.\nStack upgrade: CI is green on {'e' * 12}")
    assert upgrade(release, tmp_path, "workflow_run", UPGRADE_BRANCH)["announce_green"] is False
    assert not [call for call in hub.calls if call[0] == "fetch"] and not hub.write_calls()


@pytest.fixture
def publishing(release, monkeypatch, tmp_path):
    built = []

    def git(root, *command):
        assert command == ("show", f"{MERGE_SHA}:RELEASE-NOTES.md"), command
        return release.notes_text

    def build(root, commit, version, out):
        built.append((commit, version, version in release.hub.tags))
        wheel = Path(out) / f"aklr-{release.wheel_version}-py3-none-any.whl"
        wheel.parent.mkdir(parents=True, exist_ok=True)
        wheel.write_text("wheel")
        return wheel

    release.notes_text, release.wheel_version, release.built = NOTES, "27.1.0", built
    monkeypatch.setattr(release, "run_git", git)
    monkeypatch.setattr(release, "build_wheel", build)
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    return release


def test_a_merged_release_is_published_whenever_it_runs(publishing, monkeypatch, tmp_path):
    hub = publishing.hub
    hub.add_pull(state="MERGED")
    hub.tags[VERSION + "0"] = MAIN_SHA
    monkeypatch.setattr(publishing, "beijing_today", lambda now=None: TUESDAY)
    missing_config = tmp_path / "RESOURCES.md"
    result = make_manager(publishing, config=missing_config).publish(7)
    assert result == {
        "published": True, "version": VERSION, "pr": 7, "commit": MERGE_SHA,
        "wheel": "aklr-27.1.0-py3-none-any.whl",
    }  # fmt: skip
    assert hub.tags == {VERSION + "0": MAIN_SHA, VERSION: MERGE_SHA} and publishing.built == [
        (MERGE_SHA, VERSION, False)
    ]
    assert hub.releases[VERSION]["assets"] == [{"name": "aklr-27.1.0-py3-none-any.whl"}]
    assert hub.releases[VERSION]["notes"] == "The first release.\n\n### Highlights\n\n- One.\n"
    create = next(call for call in hub.calls if call[:2] == ("release", "create"))
    assert create[create.index("--title") + 1] == VERSION and not hub.comments
    hub.calls.clear()
    assert make_manager(publishing, config=missing_config).publish(7)["published"] is True
    assert not hub.write_calls()
    hub.releases[VERSION]["assets"] = []
    make_manager(publishing).publish(7)
    assert [call[:2] for call in hub.write_calls()] == [("release", "upload")]
    hub.calls.clear()
    hub.releases.clear()
    assert make_manager(publishing).publish(7)["published"] is True
    assert [call[:2] for call in hub.write_calls()] == [("release", "create")] and hub.tags[
        VERSION
    ] == MERGE_SHA


def test_what_main_let_be_merged_is_published_and_no_ci_run_is_read(publishing):
    hub = publishing.hub
    hub.add_pull(state="MERGED")
    hub.add_ci_run(conclusion="failure", jobs={**dict.fromkeys(GPU_JOBS, "success"), "vllm-test": "failure"})
    assert make_manager(publishing).publish(7)["published"] is True and hub.tags == {VERSION: MERGE_SHA}
    assert not [call for call in hub.calls if call[0] == "api" and "/actions/" in call[1]]
    assert not hub.comments


def test_the_version_published_is_the_one_in_the_release_branch(publishing):
    hub = publishing.hub
    publishing.wheel_version = "27.10.0"
    hub.add_pull(8, version="v27.10.0", state="MERGED")
    result = make_manager(publishing).publish(8)
    assert (result["published"], result["version"], result["pr"]) == (True, "v27.10.0", 8)
    assert hub.tags == {"v27.10.0": MERGE_SHA} and hub.releases["v27.10.0"]["notes"] == "Later.\n"


def test_the_wheel_is_built_from_the_commit_with_no_token_and_its_log_is_not_the_answer(
    release, tmp_path, capfd, monkeypatch
):
    fake = tmp_path / "path/build"
    fake.mkdir(parents=True)
    (fake / "__init__.py").write_text("")
    (fake / "__main__.py").write_text(
        "import os, sys\n"
        "from pathlib import Path\n"
        "print('adding a file', sorted(name for name in os.environ if name.endswith('_TOKEN')))\n"
        "Path(sys.argv[sys.argv.index('--outdir') + 1], 'aklr-27.1.0-py3-none-any.whl').write_text(sys.argv[-1])\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(fake.parent))
    monkeypatch.setenv("GH_TOKEN", "writes")
    monkeypatch.setenv("GITHUB_TOKEN", "writes")
    calls = []
    monkeypatch.setattr(release, "run_git", lambda root, *command: calls.append(command) or "")
    out = tmp_path / "out"
    out.mkdir()
    wheel = release.build_wheel(tmp_path, MERGE_SHA, VERSION, out)
    result = capfd.readouterr()
    assert wheel == out / "aklr-27.1.0-py3-none-any.whl" and Path(wheel.read_text()).name == "aklr"
    assert result.out == "" and "adding a file []" in result.err
    assert [call[:2] for call in calls] == [("worktree", "add"), ("tag", "--list"), ("tag", VERSION)] + [
        ("worktree", "remove")
    ]
    assert calls[0][-1] == MERGE_SHA and calls[2] == ("tag", VERSION, MERGE_SHA)


@pytest.mark.parametrize(
    "more",
    [
        {"isCrossRepository": True},
        {"labels": ["ci:gpu"]},
        {"headRefName": "release/notes"},
        {"headRefName": "upgrade-stack/sglang-v1.0.0-vllm-v0.35.0", "labels": ["upgrade-stack", "release"]},
        {"base": "side"},
        {"state": "OPEN"},
        {"state": "CLOSED"},
    ],
    ids=["fork", "unlabeled", "not-a-version", "upgrade", "another-base", "open", "closed"],
)
def test_a_pull_request_that_is_not_a_merged_release_is_not_published_and_nothing_is_written(
    publishing, more
):
    hub = publishing.hub
    hub.add_pull(**{"state": "MERGED", **more})
    result = make_manager(publishing).publish(7)
    assert (result["published"], result["pr"]) == (False, 7) and result["reason"]
    assert not hub.write_calls() and not hub.comments and not hub.tags and not publishing.built


def test_what_cannot_be_made_stops_the_release_before_its_tag(publishing):
    hub = publishing.hub
    hub.add_pull(state="MERGED")
    publishing.notes_text = "# Release notes\n\n## v26.12.0 (2026-12-18)\n\nEarlier.\n"
    with pytest.raises(publishing.ReleaseError, match="RELEASE-NOTES.md"):
        make_manager(publishing).publish(7)
    publishing.notes_text = NOTES
    publishing.wheel_version = "27.1.1.dev3"
    with pytest.raises(publishing.ReleaseError, match="27.1.0"):
        make_manager(publishing).publish(7)
    publishing.wheel_version = "27.1.0"
    hub.tags[VERSION] = MAIN_SHA
    with pytest.raises(publishing.ReleaseError, match="tag"):
        make_manager(publishing).publish(7)
    assert hub.tags == {VERSION: MAIN_SHA} and not hub.releases
    bodies = [comment["body"] for comment in hub.comments[7]]
    assert len(bodies) == 3 and all(
        body.startswith(f"Release {VERSION} could not be published: ") for body in bodies
    )


def test_the_command_line_prints_one_object_and_takes_each_commands_flags(
    publishing, capsys, monkeypatch, tmp_path
):
    monkeypatch.setenv("GITHUB_REPOSITORY", TEST_REPO)
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_run")
    hub = publishing.hub
    hub.add_pull(created="2027-01-01T02:00:00Z")

    def run(*argv):
        assert publishing.main(list(argv)) == 0
        return json.loads(capsys.readouterr().out)

    assert run("release-phase", "--today", "2027-01-11")["phase"] == "off"
    assert run("release-phase", "--today", "2027-01-11", "--branch", f"release/{VERSION}")["pr"] == 7
    assert run("release-phase", "--today", "2027-01-11", "--event", "schedule")["phase"] == "update"
    assert (
        "#7"
        in run("release-phase", "--today", "2027-01-11", "--event", "workflow_dispatch", "--open")["reason"]
    )
    monkeypatch.setattr(publishing, "beijing_today", lambda now=None: THURSDAY)
    assert run("release-phase", "--event", "schedule")["superseded"] == [7]
    assert run("upgrade-phase", "--branch", UPGRADE_BRANCH)["phase"] == "off"
    result = run("upgrade-phase", "--event", "schedule", "--today", "2027-01-04")
    assert (result["phase"], result["pr"]) == ("off", None) and "2027-01-15" in result["reason"]
    missing_config = str(tmp_path / "RESOURCES.md")
    result = run("--config", missing_config, "status", "--pr", "7")
    assert (result["pr"], result["behind"]) == (7, 0)
    assert run("--config", missing_config, "publish", "--pr", "7") == {
        "published": False, "pr": 7, "version": VERSION, "reason": "the pull request is not merged",
    }  # fmt: skip
    hub.add_pull(state="MERGED")
    hub.tags[VERSION] = MAIN_SHA
    assert publishing.main(["publish", "--pr", "7"]) == 1
    result = capsys.readouterr()
    assert result.out == "" and result.err.startswith("release.py publish: ")
    for argv in (
        ["publish"],
        ["status"],
        ["publish", "--pr", "7", "--today", "2027-01-15"],
        ["status", "--pr", "7", "--today", "2027-01-15"],
        ["stack", "--today", "2027-01-15"],
        ["notes", "--version", VERSION],
        ["upgrade-phase", "--open"],
        ["phase"],
        ["upgrade"],
        ["update-branch", "--pr", "7"],
    ):
        with pytest.raises(SystemExit):
            publishing.main(argv)
