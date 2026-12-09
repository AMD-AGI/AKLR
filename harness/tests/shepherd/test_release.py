import base64
import importlib.util
import json
import re
import subprocess
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "automations/shepherd"
REPO = "o/r"
APP, ACTIONS = "aklr-shepherd[bot]", "github-actions[bot]"
ANCHOR = date(2026, 12, 18)
MONDAY, TUESDAY, WEDNESDAY, THURSDAY, FRIDAY = (date(2027, 1, day) for day in (11, 12, 13, 14, 15))
VERSION = "v27.1.0"
CREATED = "2027-01-14T02:00:00Z"
HEAD, MERGE, MAIN = "a" * 40, "b" * 40, "c" * 40
FLOOR = "a6c759b1fc700cbe856ebc57770c549ac010ea3b"
SGLANG_AITER, VLLM_AITER = "5" * 40, "1" * 40
GPU = ("aiter-test", "sglang-test", "vllm-test")
NOTES = (
    "# Release notes\n\n## v27.10.0 (2027-10-08)\n\nLater.\n\n"
    "## v27.1.0 (2027-01-15)\n\nThe first release.\n\n### Highlights\n\n- One.\n\n"
    "## v26.12.0 (2026-12-18)\n\nEarlier.\n"
)


class Refused(subprocess.CalledProcessError):
    def __init__(self, said):
        super().__init__(1, ["gh"], stderr=said)


class Hub:
    def __init__(self):
        self.pulls, self.comments, self.runs, self.jobs = {}, {}, {}, {}
        self.reviews, self.timeline, self.behind, self.files = {}, {}, {}, {}
        self.tags, self.releases, self.calls, self.web = {}, {}, [], {}
        self.commits, self.compared, self.saml = {}, {}, False

    def pull(self, number=7, version=VERSION, state="OPEN", head=HEAD, created=CREATED, **more):
        self.pulls[number] = {
            "number": number,
            "state": state,
            "headRefName": f"release/{version}",
            "isCrossRepository": False,
            "labels": ["release", "ci:gpu"],
            "createdAt": created,
            "head": head,
            "merge_commit": MERGE if state == "MERGED" else None,
            "mergeable": True,
            "base": "main",
            "files": ["RELEASE-NOTES.md"],
            **more,
        }
        return number

    def ci(self, head=HEAD, conclusion="success", number=1, jobs=None, event="pull_request", **where):
        status = "completed" if conclusion else "in_progress"
        run = {"id": 100 + number, "run_number": number, "status": status, "conclusion": conclusion}
        run.update(event=event, html_url=f"https://github.com/{REPO}/actions/runs/{100 + number}")
        run["created_at"] = where.get("created", "2027-01-14T03:00:00Z")
        run["updated_at"] = where.get("updated", run["created_at"])
        run["head_repository"] = where.get("repository", REPO) and {
            "full_name": where.get("repository", REPO)
        }
        run["head_branch"] = where.get("branch", f"release/{VERSION}")
        self.runs.setdefault(head, []).append(run)
        self.jobs[run["id"]] = dict.fromkeys(GPU, "success") if jobs is None else jobs
        return run["id"]

    def say(self, number, body, login=APP):
        self.comments.setdefault(number, []).append({"user": {"login": login}, "body": body})

    def written(self):
        return [call for call in self.calls if "-f" in call or call[0] == "release" and call[1] != "view"]

    @staticmethod
    def page(items, path):
        size = int(re.search(r"per_page=(\d+)", path).group(1))
        page = int((re.search(r"[?&]page=(\d+)", path) or [0, 1])[1])
        return items[(page - 1) * size : page * size]

    def listed(self, command):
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
            return self.listed(command)
        if command[:2] == ("release", "view"):
            if command[2] not in self.releases:
                raise Refused("release not found")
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
                raise Refused("Resource protected by organization SAML enforcement")
            return self.aiter(path.removeprefix("repos/ROCm/aiter/"))
        assert path.startswith(f"repos/{REPO}/"), path
        path = path.removeprefix(f"repos/{REPO}/")
        if match := re.fullmatch(r"issues/(\d+)/comments(\?.*)?", path):
            number = int(match[1])
            if given:
                self.say(number, given["body"], ACTIONS)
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
                    "merged_at": "2027-01-14T08:00:00Z" if merged else None,
                    "mergeable": pull["mergeable"],
                    "labels": [{"name": label} for label in pull["labels"]],
                    "head": {
                        "sha": pull["head"],
                        "ref": pull["headRefName"],
                        "repo": {"full_name": "fork/r" if pull["isCrossRepository"] else REPO},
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
        if match := re.fullmatch(r"pulls/(\d+)/reviews\?.*", path):
            return json.dumps(self.page(self.reviews.get(int(match[1]), []), path))
        if match := re.fullmatch(r"pulls/(\d+)/files\?.*", path):
            listed = [
                {"filename": name.split(" <- ")[0], "status": "modified"}
                | ({"previous_filename": name.split(" <- ")[1]} if " <- " in name else {})
                for name in self.pulls[int(match[1])]["files"]
            ]
            return json.dumps(self.page(listed, path))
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
        if match := re.fullmatch(r"git/ref/tags/(.+)", path):
            if match[1] not in self.tags:
                raise Refused("gh: Not Found (HTTP 404)")
            return json.dumps({"object": {"type": "commit", "sha": self.tags[match[1]]}})
        if path == "git/refs":
            self.tags[given["ref"].removeprefix("refs/tags/")] = given["sha"]
            return "{}"
        raise AssertionError(command)

    def aiter(self, path):
        if match := re.fullmatch(r"git/ref/tags/(.+)", path):
            if match[1] not in self.commits:
                raise Refused("gh: Not Found (HTTP 404)")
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
    hub = Hub()
    monkeypatch.setattr(module, "gh", hub.gh)
    monkeypatch.setattr(module, "fetch", hub.fetch)
    module.hub = hub
    return module


def at(release, root=None, config=None):
    return release.Release(REPO, root or ROOT.parents[2], config or ROOT / "RESOURCES.md")


def phase(release, today, event="schedule", branch=None, opening=False):
    return at(release).phase(event, branch, opening, today)


def test_the_anchor_and_the_floor_are_what_the_owner_fixed(release):
    assert release.anchor(ROOT / "RESOURCES.md") == ANCHOR
    assert release.FLOOR == FLOOR


def test_only_the_calendar_needs_the_anchor(release, tmp_path):
    config = tmp_path / "RESOURCES.md"
    config.write_text("---\nmode: run\n---\n")
    release.hub.pull(created="2027-01-01T02:00:00Z")
    with pytest.raises(release.Failed, match="release.anchor"):
        at(release, config=config).phase("schedule", day=MONDAY)
    said = at(release, config=config).phase("workflow_run", f"release/{VERSION}", day=MONDAY)
    assert (said["phase"], said["pr"]) == ("tend", 7)
    assert at(release, config=config).phase("workflow_dispatch", opening=True, day=MONDAY)["phase"] == "off"
    with pytest.raises(release.Failed, match="release.anchor"):
        at(release, config=config).upgrade("schedule", day=MONDAY)
    assert at(release, config=config).upgrade("workflow_run", "upgrade-stack/x", MONDAY)["phase"] == "off"


@pytest.mark.parametrize(
    "anchor",
    [date(2026, 12, 16), date(2026, 12, 17), date(2026, 12, 20), date(2026, 12, 21)],
    ids=["wednesday", "thursday", "sunday", "monday"],
)
def test_the_release_day_takes_its_weekday_from_the_anchor(release, tmp_path, anchor):
    config = tmp_path / "RESOURCES.md"
    config.write_text(f"---\nrelease: {{anchor: {anchor}}}\n---\n")
    calendar, eve, period = at(release, config=config), anchor - timedelta(days=1), timedelta(days=14)
    for day in (eve - timedelta(days=1), anchor + timedelta(days=1), eve + period - timedelta(days=1)):
        assert calendar.phase("schedule", day=day)["phase"] == "off", day
    for day, due in ((eve, anchor), (anchor, anchor), (eve + period, anchor + period)):
        said = calendar.phase("schedule", day=day)
        assert (said["phase"], said["date"]) == ("prepare", due.isoformat()), day
        assert not re.search("day\\b", said["reason"].replace("release day", "")), said["reason"]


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
    release.hub.tags = dict.fromkeys(tags, MERGE)
    said = phase(release, day, "workflow_dispatch", opening=True)
    assert (said["phase"], said["version"], said["date"]) == ("prepare", version, day.isoformat())


def test_the_day_is_beijings(release):
    assert release.today(datetime(2027, 1, 14, 16, 30, tzinfo=timezone.utc)) == FRIDAY
    assert release.today(datetime(2027, 1, 14, 15, 30, tzinfo=timezone.utc)) == THURSDAY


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
        said = phase(release, day)
        assert said == {
            "phase": "prepare", "version": version, "date": due, "pr": None, "older": [],
            "remind": "", "reason": said["reason"],
        }, day  # fmt: skip
        assert said["reason"]


@pytest.mark.parametrize("state", ["OPEN", "MERGED", "CLOSED"])
def test_a_window_prepares_once_whatever_became_of_the_pull_request_opened_in_it(release, state):
    release.hub.pull(state=state, created="2027-01-13T16:30:00Z")
    for day in (THURSDAY, FRIDAY):
        said = phase(release, day)
        assert (said["phase"], said["pr"]) == (("tend", 7) if state == "OPEN" else ("off", None)), day
    release.hub.pull(state=state, created="2027-01-13T15:30:00Z")
    said = phase(release, THURSDAY)
    assert (said["phase"], said["older"]) == ("prepare", [7] if state == "OPEN" else [])


def test_an_open_pull_request_is_tended_outside_the_window_and_closed_for_the_next_one(release):
    hub = release.hub
    hub.pull(5, version="v26.12.0", created="2026-12-17T02:00:00Z")
    said = phase(release, MONDAY)
    assert (said["phase"], said["pr"], said["version"], said["older"]) == ("tend", 5, "v26.12.0", [])
    hub.pull(6, version="v27.1.0", created="2026-12-31T02:00:00Z")
    assert (phase(release, MONDAY)["pr"], phase(release, MONDAY)["version"]) == (6, "v27.1.0")
    said = phase(release, THURSDAY)
    assert (said["phase"], said["pr"], said["version"], said["older"]) == ("prepare", None, VERSION, [5, 6])


def test_a_release_pull_request_is_this_repositorys_labeled_one_on_a_version_branch(release):
    hub = release.hub
    hub.pull(3, isCrossRepository=True)
    hub.pull(4, labels=["ci:gpu"])
    hub.pull(5, version="notes")
    hub.pull(6, version="v27.1.0-rc")
    for day in (MONDAY, THURSDAY):
        said = phase(release, day)
        assert (said["phase"], said["pr"], said["older"]) == ("off" if day == MONDAY else "prepare", None, [])
    assert phase(release, MONDAY, "workflow_run", f"release/{VERSION}")["phase"] == "off"
    assert phase(release, MONDAY, "workflow_dispatch", opening=True)["phase"] == "prepare"


def test_a_finished_ci_run_tends_only_the_open_release_pull_request_of_its_branch(release):
    hub = release.hub
    assert phase(release, THURSDAY, "workflow_run", f"release/{VERSION}")["phase"] == "off"
    hub.pull(created="2027-01-01T02:00:00Z")
    said = phase(release, MONDAY, "workflow_run", f"release/{VERSION}")
    assert (said["phase"], said["pr"], said["version"], said["older"]) == ("tend", 7, VERSION, [])
    said = phase(release, THURSDAY, "workflow_run", f"release/{VERSION}")
    assert (said["phase"], said["pr"], said["older"]) == ("tend", 7, [])
    for branch in ("release/v26.12.0", None):
        said = phase(release, MONDAY, "workflow_run", branch)
        assert (said["phase"], said["pr"], said["version"]) == ("off", None, None)
    hub.pull(state="MERGED")
    assert phase(release, MONDAY, "workflow_run", f"release/{VERSION}")["phase"] == "off"


def test_a_release_asked_for_by_hand_opens_now_unless_one_is_open(release):
    hub = release.hub
    said = phase(release, MONDAY, "workflow_dispatch", opening=True)
    assert said == {
        "phase": "prepare", "version": VERSION, "date": "2027-01-11", "pr": None, "older": [], "remind": "",
        "reason": said["reason"],
    }  # fmt: skip
    hub.pull(5, version="v26.12.0", created="2026-12-17T02:00:00Z")
    for day in (MONDAY, THURSDAY):
        said = phase(release, day, "workflow_dispatch", opening=True)
        assert (said["phase"], said["version"], said["pr"], said["older"]) == ("off", None, None, [])
        assert "#5" in said["reason"]
    hub.pull(5, version="v26.12.0", state="MERGED", created="2026-12-17T02:00:00Z")
    assert phase(release, MONDAY, "workflow_dispatch", opening=True)["phase"] == "prepare"


def test_a_patch_takes_the_next_number_of_its_month_and_the_regular_release_shifts(release):
    hub = release.hub

    def released(number, day, created):
        said = phase(release, day, "workflow_dispatch", opening=day.weekday() != 3)
        assert said["phase"] == "prepare", day
        hub.pull(number, version=said["version"], state="MERGED", created=created)
        hub.tags[said["version"]] = MERGE
        return said["version"]

    assert released(1, date(2026, 12, 17), "2026-12-17T02:00:00Z") == "v26.12.0"
    assert released(2, date(2026, 12, 31), "2026-12-31T02:00:00Z") == "v27.1.0"
    assert phase(release, THURSDAY)["version"] == "v27.1.1"
    assert released(3, date(2027, 1, 6), "2027-01-06T02:00:00Z") == "v27.1.1"
    assert released(4, THURSDAY, CREATED) == "v27.1.2"


def test_a_head_whose_ci_turned_green_is_announced_once(release):
    hub = release.hub
    hub.pull(created="2027-01-01T02:00:00Z")
    hub.ci(conclusion=None, jobs=dict.fromkeys(GPU))
    assert phase(release, MONDAY, "workflow_run", f"release/{VERSION}")["remind"] == ""
    hub.runs.clear()
    hub.ci()
    assert phase(release, MONDAY, "workflow_run", f"release/{VERSION}")["remind"] == "green"
    assert phase(release, MONDAY)["remind"] == "green"
    hub.say(7, f"Release {VERSION}: CI is green on {'9' * 12}\n\nAn earlier head.")
    hub.say(7, f"Release {VERSION}: CI is green on {HEAD[:12]}\n\nSomebody else.", "somebody")
    assert phase(release, MONDAY)["remind"] == "green"
    hub.say(7, f"@a @b please approve and merge.\nRelease {VERSION}: CI is green on {HEAD[:12]}")
    assert phase(release, MONDAY, "workflow_run", f"release/{VERSION}")["remind"] == ""
    hub.pull(head="d" * 40, created="2027-01-01T02:00:00Z")
    hub.ci("d" * 40, "failure", jobs={**dict.fromkeys(GPU, "success"), "vllm-test": "failure"})
    assert phase(release, MONDAY)["remind"] == ""
    hub.ci("d" * 40, number=2)
    assert phase(release, MONDAY)["remind"] == "green"
    hub.say(7, f"Release {VERSION}: CI is green on {'d' * 12}", ACTIONS)
    assert phase(release, MONDAY)["remind"] == ""


def test_every_page_of_a_list_is_read(release):
    release.hub.pull(created="2027-01-01T02:00:00Z")
    release.hub.ci()
    for index in range(250):
        release.hub.say(7, f"comment {index}", "somebody")
    release.hub.say(7, f"Release {VERSION}: CI is green on {HEAD[:12]}")
    assert phase(release, MONDAY)["remind"] == ""
    release.hub.tags = {f"v27.1.{number}": MERGE for number in range(250)}
    release.hub.pulls.clear()
    assert phase(release, MONDAY, "workflow_dispatch", opening=True)["version"] == "v27.1.250"


def test_green_is_a_successful_run_on_the_head_whose_three_gpu_jobs_ran_and_passed(release):
    hub = release.hub
    hub.pull()
    assert at(release).status(7)["run"] is None and at(release).status(7)["green"] is False
    hub.ci(conclusion="failure", number=1)
    hub.ci(conclusion="success", number=3)
    hub.ci(conclusion="failure", number=2)
    hub.ci(conclusion="failure", number=9, event="push")
    hub.ci("e" * 40, "failure", number=8)
    said = at(release).status(7)
    assert said["run"] == {
        "id": 103, "url": f"https://github.com/{REPO}/actions/runs/103", "status": "completed",
        "conclusion": "success",
    }  # fmt: skip
    assert said["jobs"] == dict.fromkeys(GPU, "success") and said["green"] is True
    assert (said["pr"], said["state"], said["merged"], said["head"]) == (7, "open", False, HEAD)
    hub.ci(conclusion="success", number=4, jobs={"aiter-test": "success", "sglang-test": "success"})
    said = at(release).status(7)
    assert said["jobs"]["vllm-test"] is None and said["green"] is False
    hub.ci(conclusion="success", number=5, jobs={**dict.fromkeys(GPU, "success"), "vllm-test": "skipped"})
    assert at(release).status(7)["green"] is False
    hub.ci(conclusion=None, number=6, jobs=dict.fromkeys(GPU))
    said = at(release).status(7)
    assert (said["run"]["status"], said["run"]["conclusion"], said["green"]) == ("in_progress", None, False)
    hub.ci(conclusion="failure", number=7)
    said = at(release).status(7)
    assert said["jobs"] == dict.fromkeys(GPU, "success") and said["green"] is False


def test_a_newer_run_that_was_cancelled_does_not_hide_the_run_that_ran(release):
    hub = release.hub
    hub.pull()
    hub.ci(conclusion="cancelled", number=1, jobs={})
    hub.ci(number=2)
    hub.ci(conclusion="cancelled", number=3, jobs={})
    said = at(release).status(7)
    assert (said["run"]["id"], said["jobs"], said["green"]) == (102, dict.fromkeys(GPU, "success"), True)
    assert phase(release, MONDAY, "workflow_run", f"release/{VERSION}")["remind"] == "green"
    hub.ci(conclusion="failure", number=4, jobs={**dict.fromkeys(GPU, "success"), "vllm-test": "failure"})
    assert at(release).status(7)["run"]["id"] == 104 and at(release).status(7)["green"] is False
    hub.runs[HEAD] = [run for run in hub.runs[HEAD] if run["conclusion"] == "cancelled"]
    said = at(release).status(7)
    assert (said["run"]["id"], said["run"]["conclusion"], said["green"]) == (103, "cancelled", False)


def test_a_release_that_holds_more_than_its_notes_is_not_announced_and_not_published(publishing):
    hub = publishing.hub
    extra = ["RELEASE-NOTES.md", ".github/workflows/ci.yaml", *(f"aklr/{index}.py" for index in range(150))]
    hub.pull(created="2027-01-01T02:00:00Z", files=extra)
    hub.ci()
    said = at(publishing).status(7)
    assert said["green"] is True and said["files"] == extra
    assert phase(publishing, MONDAY)["remind"] == ""
    hub.pull(created="2027-01-01T02:00:00Z")
    assert at(publishing).status(7)["files"] == ["RELEASE-NOTES.md"]
    assert phase(publishing, MONDAY)["remind"] == "green"
    hub.pull(created="2027-01-01T02:00:00Z", files=["RELEASE-NOTES.md <- aklr/__init__.py"])
    assert at(publishing).status(7)["files"] == ["RELEASE-NOTES.md", "aklr/__init__.py"]
    assert phase(publishing, MONDAY)["remind"] == ""
    hub.pull(state="MERGED", files=["RELEASE-NOTES.md", ".github/workflows/ci.yaml"])
    said = at(publishing).publish(7)
    assert said["published"] is False and ".github/workflows/ci.yaml" in said["reason"]
    (comment,) = hub.comments[7]
    assert comment["body"].splitlines()[0] == f"Release {VERSION} is not published."
    assert ".github/workflows/ci.yaml" in comment["body"]
    assert not hub.tags and not publishing.built


def test_a_release_that_was_not_published_stays_so_whatever_its_runs_become(publishing):
    hub = publishing.hub
    hub.pull(state="MERGED")
    hub.ci(number=1)
    hub.ci(conclusion=None, number=2, jobs=dict.fromkeys(GPU))
    assert at(publishing).publish(7)["published"] is False
    hub.runs[HEAD][1].update(status="completed", conclusion="cancelled")
    assert at(publishing).status(7)["green"] is True
    said = at(publishing).publish(7)
    assert said == {"published": False, "pr": 7, "version": VERSION, "reason": said["reason"]}
    assert "new release pull request" in said["reason"]
    assert len(hub.comments[7]) == 1 and not hub.tags and not publishing.built


def test_a_run_of_another_pull_request_on_the_same_commit_is_not_the_heads(release):
    hub = release.hub
    hub.pull()
    hub.ci(number=1)
    hub.ci(conclusion="action_required", number=2, jobs={}, repository="fork/r")
    hub.ci(conclusion="success", number=3, jobs=dict.fromkeys(GPU, "skipped"), branch="copy")
    hub.ci(conclusion="action_required", number=4, jobs={}, repository=None)
    said = at(release).status(7)
    assert (said["run"]["id"], said["green"], said["foreign"]) == (101, True, 2)
    hub.runs[HEAD] = hub.runs[HEAD][1:]
    said = at(release).status(7)
    assert said["run"] is None and said["green"] is False and said["foreign"] == 2


def test_the_heads_run_is_found_behind_any_number_of_other_pull_requests_runs(release):
    hub = release.hub
    hub.pull()
    hub.ci(number=1)
    for number in range(2, 252):
        hub.ci(conclusion="action_required", number=number, jobs={}, repository="fork/r")
    said = at(release).status(7)
    assert (said["run"]["id"], said["green"], said["foreign"]) == (101, True, 250)


def test_the_status_of_a_merged_pull_request_is_of_the_head_it_was_merged_at(release):
    release.hub.pull(state="MERGED")
    release.hub.ci()
    said = at(release).status(7)
    assert (said["state"], said["merged"], said["merge_commit"], said["green"]) == (
        "closed",
        True,
        MERGE,
        True,
    )
    assert (said["base"], said["on_default"]) == ("main", True)
    release.hub.pull(state="MERGED", base="side")
    said = at(release).status(7)
    assert (said["base"], said["on_default"]) == ("side", False)


def test_the_reviewers_are_who_github_asked_and_an_approval_says_whether_it_is_on_the_head(release):
    def asked(event, login, kind="User"):
        return {"event": event, "requested_reviewer": {"login": login, "type": kind}}

    hub = release.hub
    hub.pull(mergeable=False)
    hub.timeline[7] = [
        {"event": "labeled"},
        asked("review_requested", "ann"),
        asked("review_requested", "bob"),
        asked("review_requested", "Copilot", "Bot"),
        asked("review_requested", "cat"),
        {"event": "review_requested", "requested_team": {"slug": "team"}},
        asked("review_request_removed", "bob"),
    ]
    hub.reviews[7] = [
        {"user": {"login": "ann"}, "state": "CHANGES_REQUESTED", "commit_id": "9" * 40},
        {"user": {"login": "ann"}, "state": "APPROVED", "commit_id": "9" * 40},
        {"user": {"login": "ann"}, "state": "COMMENTED", "commit_id": HEAD},
        {"user": {"login": "dan"}, "state": "APPROVED", "commit_id": HEAD},
        {"user": {"login": "eve"}, "state": "APPROVED", "commit_id": HEAD},
        {"user": {"login": "eve"}, "state": "DISMISSED", "commit_id": HEAD},
    ]
    said = at(release).status(7)
    assert said["reviewers"] == [{"login": "ann", "reviewed": True}, {"login": "cat", "reviewed": False}]
    assert said["approvals"] == [{"login": "ann", "on_head": False}, {"login": "dan", "on_head": True}]
    assert said["conflict"] is True


def test_the_status_says_how_far_the_head_is_behind_its_base_and_what_labels_it_carries(release):
    hub = release.hub
    hub.pull()
    said = at(release).status(7)
    assert (said["behind"], said["labels"]) == (0, ["release", "ci:gpu"])
    hub.behind[HEAD] = 3
    hub.pull(labels=["upgrade-stack", "ci:gpu"])
    said = at(release).status(7)
    assert (said["behind"], said["labels"]) == (3, ["upgrade-stack", "ci:gpu"])
    assert not hub.written()


def test_the_notes_of_a_version_are_its_section_as_written(release):
    heading, body = release.section(NOTES, VERSION)
    assert heading == "## v27.1.0 (2027-01-15)"
    assert body == "The first release.\n\n### Highlights\n\n- One.\n"
    assert release.section(NOTES, "v26.12.0")[1] == "Earlier.\n"
    with pytest.raises(release.Failed, match="v27.2.0"):
        release.section(NOTES, "v27.2.0")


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
    assert at(release, tmp_path).stack() == {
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
    assert not release.hub.written()


def test_the_aiter_is_never_below_the_floor_and_two_that_diverged_are_not_guessed(release, tmp_path):
    hub = release.hub
    (tmp_path / "stack.json").write_text("{}")
    upstreams(hub)
    hub.compared = {(SGLANG_AITER, VLLM_AITER): "behind", (FLOOR, SGLANG_AITER): "ahead"}
    said = at(release, tmp_path).stack()
    assert (said["stack"]["aiter"], said["aiter"]["from"]) == (SGLANG_AITER, "sglang")
    for status in ("behind", "diverged"):
        hub.compared = {(SGLANG_AITER, VLLM_AITER): "ahead", (FLOOR, VLLM_AITER): status}
        said = at(release, tmp_path).stack()
        assert (said["stack"]["aiter"], said["aiter"]["from"]) == (FLOOR, "floor")
    hub.compared = {(SGLANG_AITER, VLLM_AITER): "identical", (FLOOR, VLLM_AITER): "identical"}
    assert at(release, tmp_path).stack()["stack"]["aiter"] == VLLM_AITER
    hub.compared = {(SGLANG_AITER, VLLM_AITER): "diverged"}
    with pytest.raises(release.Failed, match="neither .* is an ancestor"):
        at(release, tmp_path).stack()


def test_a_stack_that_cannot_be_read_fails(release, tmp_path):
    hub = release.hub
    (tmp_path / "stack.json").write_text("{}")
    upstreams(hub, pin="main")
    with pytest.raises(release.Failed, match="main"):
        at(release, tmp_path).stack()
    upstreams(hub)
    path = f"{RAW}/sgl-project/sglang/v1.0.0/docker/rocm.Dockerfile"
    hub.web[path] = hub.web[path].replace("gfx950-rocm1000", "gfx950-rocm1010")
    with pytest.raises(release.Failed, match="gfx950-rocm1000"):
        at(release, tmp_path).stack()
    upstreams(hub)
    hub.web[f"{HUB}/vllm/vllm-openai-rocm/tags?page_size=100&name=rocm"] = json.dumps(
        {"next": None, "results": [tag("v0.35.0-rocm101", None)]}
    )
    with pytest.raises(release.Failed, match="digest"):
        at(release, tmp_path).stack()


def test_aiter_is_read_without_a_token_when_its_organization_refuses_ours(release, tmp_path):
    (tmp_path / "stack.json").write_text("{}")
    upstreams(release.hub)
    release.hub.saml = True
    assert at(release, tmp_path).stack()["stack"]["aiter"] == VLLM_AITER
    assert (
        "fetch",
        "https://api.github.com/repos/ROCm/aiter/git/ref/tags/v0.1.30.post2",
    ) in release.hub.calls


def test_an_annotated_tag_of_aiter_is_the_commit_it_points_at(release, tmp_path):
    (tmp_path / "stack.json").write_text("{}")
    upstreams(release.hub)
    release.hub.commits = {"v0.1.30.post2": "tag:" + "7" * 40, "7" * 40: VLLM_AITER}
    assert at(release, tmp_path).stack()["aiter"]["vllm"] == VLLM_AITER


CANDIDATE = {
    "sglang_image": "lmsysorg/sglang:v1.0.0-rocm10-mi35x@sha256:" + "a" * 64,
    "vllm_image": "vllm/vllm-openai-rocm:v0.35.0-rocm101@sha256:" + "b" * 64,
    "aiter_image": "lmsysorg/sglang:v1.0.0-rocm10-mi35x@sha256:" + "a" * 64,
    "aiter": VLLM_AITER,
}
UPGRADE = "upgrade-stack/sglang-v1.0.0-vllm-v0.35.0"


def upgrade(release, root, event="schedule", branch=None, today=MONDAY):
    return at(release, root).upgrade(event, branch, today)


def offer(hub, number, head, stack, **more):
    given = {"headRefName": UPGRADE, "labels": ["upgrade-stack", "ci:gpu"]}
    given["files"] = ["stack.json", "aklr/plugins/sglang/routes.py", ".github/workflows/ci.yaml"]
    hub.pull(number, head=head, **{**given, **more})
    hub.files[head] = json.dumps(stack, indent=2) + "\n"
    return number


def test_a_newer_upstream_stack_prepares_an_upgrade_pull_request(release, tmp_path):
    upstreams(release.hub)
    (tmp_path / "stack.json").write_text("{}")
    said = upgrade(release, tmp_path)
    assert said == {
        "phase": "prepare", "pr": None, "older": [], "remind": "", "branch": UPGRADE,
        "stack": at(release, tmp_path).stack(), "reason": said["reason"],
    }  # fmt: skip
    assert said["stack"]["stack"] == CANDIDATE and said["reason"]
    (tmp_path / "stack.json").write_text(json.dumps(CANDIDATE))
    said = upgrade(release, tmp_path)
    assert (said["phase"], said["pr"], said["branch"], said["stack"]) == ("off", None, None, None)
    assert not release.hub.written()


def test_the_timer_looks_upstream_only_in_the_week_before_a_release_day(release, tmp_path):
    hub = release.hub
    upstreams(hub)
    (tmp_path / "stack.json").write_text("{}")
    offer(hub, 20, "e" * 40, {})
    idle = (
        date(2026, 11, 30),
        date(2026, 12, 7),
        date(2027, 1, 4),
        date(2027, 1, 8),
        date(2027, 1, 16),
        date(2027, 1, 18),
    )
    for day in idle:
        said = upgrade(release, tmp_path, today=day)
        assert said == {
            "phase": "off", "pr": None, "older": [], "remind": "", "branch": None, "stack": None,
            "reason": said["reason"],
        }, day  # fmt: skip
        assert "release day" in said["reason"]
    assert not [call for call in hub.calls if call[0] == "fetch"]
    for day in (date(2026, 12, 14), date(2027, 1, 9), MONDAY, FRIDAY, date(2027, 1, 25)):
        said = upgrade(release, tmp_path, today=day)
        assert (said["phase"], said["older"]) == ("prepare", [20]), day
    for day in idle:
        assert upgrade(release, tmp_path, "workflow_dispatch", today=day)["phase"] == "prepare", day
        assert upgrade(release, tmp_path, "workflow_run", UPGRADE, day)["pr"] == 20, day


@pytest.mark.parametrize("weekday", range(7))
def test_a_weekly_timer_looks_upstream_once_a_fortnight_whatever_its_weekday(release, tmp_path, weekday):
    upstreams(release.hub)
    (tmp_path / "stack.json").write_text("{}")
    first = date(2026, 12, 14) + timedelta(days=weekday)
    looked = [
        upgrade(release, tmp_path, today=first + timedelta(days=7 * week))["phase"] for week in range(8)
    ]
    assert looked == (["prepare", "off"] if weekday <= 4 else ["off", "prepare"]) * 4


def test_an_open_upgrade_is_tended_while_it_carries_upstreams_newest_stack_and_replaced_when_not(
    release, tmp_path
):
    hub = release.hub
    upstreams(hub)
    (tmp_path / "stack.json").write_text(json.dumps(CANDIDATE))
    offer(hub, 20, "e" * 40, CANDIDATE)
    said = upgrade(release, tmp_path)
    assert (said["phase"], said["pr"], said["older"], said["branch"]) == ("tend", 20, [], None)
    assert said["stack"]["stack"] == CANDIDATE
    offer(
        hub,
        21,
        "f" * 40,
        {**CANDIDATE, "vllm_image": "vllm/vllm-openai-rocm:v0.35.0-rocm101@sha256:" + "9" * 64},
    )
    said = upgrade(release, tmp_path)
    assert (said["phase"], said["pr"], said["older"], said["branch"]) == ("prepare", None, [20, 21], UPGRADE)
    assert said["stack"]["stack"] == CANDIDATE
    offer(hub, 21, "f" * 40, CANDIDATE, state="CLOSED")
    assert (upgrade(release, tmp_path)["phase"], upgrade(release, tmp_path)["pr"]) == ("tend", 20)
    assert not hub.written()


def test_an_upgrade_pull_request_is_this_repositorys_labeled_one_on_an_upgrade_branch(release, tmp_path):
    hub = release.hub
    upstreams(hub)
    (tmp_path / "stack.json").write_text("{}")
    offer(hub, 20, "e" * 40, {}, isCrossRepository=True)
    offer(hub, 21, "e" * 40, {}, labels=["ci:gpu"])
    offer(hub, 22, "e" * 40, {}, headRefName="stack/sglang-v1.0.0")
    hub.pull(23)
    said = upgrade(release, tmp_path)
    assert (said["phase"], said["older"]) == ("prepare", [])
    for number in (20, 21, 22, 23):
        assert upgrade(release, tmp_path, "workflow_run", hub.pulls[number]["headRefName"])["phase"] == "off"


def test_a_finished_ci_run_tends_its_upgrade_without_looking_upstream_and_announces_green_once(
    release, tmp_path
):
    hub = release.hub
    assert upgrade(release, tmp_path, "workflow_run", UPGRADE)["phase"] == "off"
    offer(hub, 20, "e" * 40, {})
    said = upgrade(release, tmp_path, "workflow_run", UPGRADE)
    assert said == {
        "phase": "tend", "pr": 20, "older": [], "remind": "", "branch": None, "stack": None,
        "reason": said["reason"],
    }  # fmt: skip
    assert upgrade(release, tmp_path, "workflow_run", "upgrade-stack/other")["phase"] == "off"
    hub.ci("e" * 40, branch=UPGRADE)
    assert upgrade(release, tmp_path, "workflow_run", UPGRADE)["remind"] == "green"
    hub.say(20, f"Release {VERSION}: CI is green on {'e' * 12}")
    assert upgrade(release, tmp_path, "workflow_run", UPGRADE)["remind"] == "green"
    hub.say(20, f"@a please approve.\nStack upgrade: CI is green on {'e' * 12}")
    assert upgrade(release, tmp_path, "workflow_run", UPGRADE)["remind"] == ""
    assert not [call for call in hub.calls if call[0] == "fetch"] and not hub.written()


@pytest.fixture
def publishing(release, monkeypatch, tmp_path):
    built = []

    def git(root, *command):
        assert command == ("show", f"{MERGE}:RELEASE-NOTES.md"), command
        return release.notes_text

    def build(root, commit, version, out):
        built.append((commit, version, bool(release.hub.tags)))
        wheel = Path(out) / f"aklr-{release.wheel_version}-py3-none-any.whl"
        wheel.parent.mkdir(parents=True, exist_ok=True)
        wheel.write_text("wheel")
        return wheel

    release.notes_text, release.wheel_version, release.built = NOTES, "27.1.0", built
    monkeypatch.setattr(release, "git", git)
    monkeypatch.setattr(release, "build", build)
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    return release


def test_a_merged_release_whose_head_was_green_is_published_whenever_it_runs(
    publishing, monkeypatch, tmp_path
):
    hub = publishing.hub
    hub.pull(state="MERGED")
    hub.ci()
    monkeypatch.setattr(publishing, "clock", lambda: datetime(2027, 1, 12, 3, 0, tzinfo=publishing.BEIJING))
    monkeypatch.setattr(publishing, "today", lambda now=None: TUESDAY)
    absent = tmp_path / "RESOURCES.md"
    said = at(publishing, config=absent).publish(7)
    assert said == {
        "published": True, "version": VERSION, "pr": 7, "commit": MERGE,
        "wheel": "aklr-27.1.0-py3-none-any.whl", "pypi": said["pypi"],
    }  # fmt: skip
    assert "not" in said["pypi"]
    assert hub.tags == {VERSION: MERGE} and publishing.built == [(MERGE, VERSION, False)]
    assert hub.releases[VERSION]["assets"] == [{"name": "aklr-27.1.0-py3-none-any.whl"}]
    assert hub.releases[VERSION]["notes"] == "The first release.\n\n### Highlights\n\n- One.\n"
    create = next(call for call in hub.calls if call[:2] == ("release", "create"))
    assert create[create.index("--title") + 1] == VERSION and not hub.comments
    hub.calls.clear()
    assert at(publishing, config=absent).publish(7)["published"] is True
    assert not hub.written()
    hub.releases[VERSION]["assets"] = []
    at(publishing).publish(7)
    assert [call[:2] for call in hub.written()] == [("release", "upload")]
    hub.calls.clear()
    hub.releases.clear()
    assert at(publishing).publish(7)["published"] is True
    assert [call[:2] for call in hub.written()] == [("release", "create")] and hub.tags == {VERSION: MERGE}


def test_the_version_published_is_the_one_in_the_release_branch(publishing):
    hub = publishing.hub
    publishing.wheel_version = "27.10.0"
    hub.pull(8, version="v27.10.0", state="MERGED")
    hub.ci(branch="release/v27.10.0")
    said = at(publishing).publish(8)
    assert (said["published"], said["version"], said["pr"]) == (True, "v27.10.0", 8)
    assert hub.tags == {"v27.10.0": MERGE} and hub.releases["v27.10.0"]["notes"] == "Later.\n"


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
    monkeypatch.setattr(release, "git", lambda root, *command: calls.append(command) or "")
    out = tmp_path / "out"
    out.mkdir()
    wheel = release.build(tmp_path, MERGE, VERSION, out)
    said = capfd.readouterr()
    assert wheel == out / "aklr-27.1.0-py3-none-any.whl" and Path(wheel.read_text()).name == "aklr"
    assert said.out == "" and "adding a file []" in said.err
    assert [call[:2] for call in calls] == [("worktree", "add"), ("tag", "--list"), ("tag", VERSION)] + [
        ("worktree", "remove")
    ]
    assert calls[0][-1] == MERGE and calls[2] == ("tag", VERSION, MERGE)


@pytest.mark.parametrize(
    "more",
    [
        {"isCrossRepository": True},
        {"labels": ["ci:gpu"]},
        {"headRefName": "release/notes"},
        {"headRefName": "upgrade-stack/sglang-v1.0.0-vllm-v0.35.0", "labels": ["upgrade-stack", "release"]},
        {"state": "OPEN"},
        {"state": "CLOSED"},
    ],
    ids=["fork", "unlabeled", "not-a-version", "upgrade", "open", "closed"],
)
def test_a_pull_request_that_is_not_a_merged_release_is_not_published_and_nothing_is_written(
    publishing, more
):
    hub = publishing.hub
    hub.pull(**{"state": "MERGED", **more})
    hub.ci()
    said = at(publishing).publish(7)
    assert (said["published"], said["pr"]) == (False, 7) and said["reason"]
    assert not hub.written() and not hub.comments and not hub.tags and not publishing.built


def test_a_release_merged_into_another_branch_is_not_published_and_says_so_once(publishing):
    hub = publishing.hub
    hub.pull(state="MERGED", base="side")
    hub.ci()
    said = at(publishing).publish(7)
    assert said == {"published": False, "pr": 7, "version": VERSION, "reason": said["reason"]}
    assert "side" in said["reason"]
    (comment,) = hub.comments[7]
    assert comment["body"].splitlines()[0] == f"Release {VERSION} is not published."
    assert "side" in comment["body"] and comment["user"]["login"] == ACTIONS
    assert at(publishing).publish(7)["published"] is False
    assert len(hub.comments[7]) == 1 and not hub.tags and not publishing.built


def test_nothing_is_published_while_only_other_pull_requests_runs_are_seen_on_the_head(publishing):
    hub = publishing.hub
    hub.pull(state="MERGED")
    hub.ci(conclusion="action_required", number=2, jobs={}, repository="fork/r")
    with pytest.raises(publishing.Failed, match="other pull requests"):
        at(publishing).publish(7)
    assert not hub.written() and not hub.tags
    hub.ci(number=3)
    assert at(publishing).publish(7)["published"] is True


def test_a_run_started_after_the_merge_is_not_what_the_pull_request_was_merged_on(publishing):
    hub = publishing.hub
    hub.pull()
    hub.ci(number=1)
    hub.ci(number=2, jobs=dict.fromkeys(GPU, "skipped"), created="2027-01-14T08:00:01Z")
    assert at(publishing).status(7)["run"]["id"] == 102
    hub.pull(state="MERGED")
    said = at(publishing).status(7)
    assert (said["run"]["id"], said["green"], said["foreign"]) == (101, True, 0)
    hub.ci(number=3, jobs=dict.fromkeys(GPU, "skipped"), created="2027-01-14T08:00:00Z")
    assert at(publishing).status(7)["run"]["id"] == 103
    hub.runs[HEAD].pop()
    assert at(publishing).publish(7)["published"] is True


def test_a_run_that_turned_green_only_after_the_merge_does_not_publish(publishing):
    hub = publishing.hub
    hub.pull(state="MERGED")
    hub.ci(conclusion="failure", number=1, jobs={**dict.fromkeys(GPU, "success"), "vllm-test": "failure"})
    hub.ci(number=2, created="2027-01-14T09:00:00Z")
    said = at(publishing).publish(7)
    assert said["published"] is False and "vllm-test" in said["reason"]
    assert not hub.tags and not publishing.built


def test_a_run_that_finished_or_was_run_again_after_the_merge_does_not_publish(publishing):
    hub = publishing.hub
    hub.pull()
    hub.ci(updated="2027-01-14T09:30:00Z")
    assert at(publishing).status(7)["green"] is True
    hub.pull(state="MERGED")
    assert at(publishing).status(7)["green"] is False
    said = at(publishing).publish(7)
    assert said["published"] is False and "after the merge" in said["reason"]
    assert "after the merge" in hub.comments[7][0]["body"]
    assert not hub.tags and not publishing.built
    hub.runs[HEAD][0]["updated_at"] = "2027-01-14T08:00:00Z"
    assert at(publishing).publish(7)["published"] is False
    hub.comments.clear()
    assert at(publishing).publish(7)["published"] is True


def test_a_red_run_of_its_own_stops_the_release_whatever_other_pull_requests_ran(publishing):
    hub = publishing.hub
    hub.pull(state="MERGED")
    hub.ci(conclusion="failure", number=1, jobs={**dict.fromkeys(GPU, "success"), "aiter-test": "failure"})
    hub.ci(conclusion="action_required", number=2, jobs={}, repository="fork/r")
    said = at(publishing).publish(7)
    assert said["published"] is False and "aiter-test" in said["reason"]
    assert hub.comments[7][0]["body"].startswith(f"Release {VERSION} is not published.\n")


def test_a_release_merged_on_a_red_or_missing_run_says_why_once_and_succeeds(publishing):
    hub = publishing.hub
    hub.pull(state="MERGED")
    hub.ci(conclusion="failure", jobs={**dict.fromkeys(GPU, "success"), "sglang-test": "failure"})
    hub.say(7, f"Release {VERSION} is not published.\n\nForged.", APP)
    said = at(publishing).publish(7)
    assert said == {"published": False, "pr": 7, "version": VERSION, "reason": said["reason"]}
    assert "sglang-test" in said["reason"]
    comment = hub.comments[7][-1]
    assert comment["user"]["login"] == ACTIONS and comment["body"].splitlines()[0] == (
        f"Release {VERSION} is not published."
    )
    assert "sglang-test" in comment["body"] and HEAD[:12] in comment["body"]
    assert at(publishing).publish(7)["published"] is False
    assert len(hub.comments[7]) == 2 and not hub.tags and not publishing.built
    hub.comments.clear()
    hub.runs.clear()
    said = at(publishing).publish(7)
    assert "no AKLR-CI run" in said["reason"] and "no AKLR-CI run" in hub.comments[7][0]["body"]
    assert not hub.tags


def test_what_cannot_be_made_stops_the_release_before_its_tag(publishing):
    hub = publishing.hub
    hub.pull(state="MERGED")
    hub.ci()
    publishing.notes_text = "# Release notes\n\n## v26.12.0 (2026-12-18)\n\nEarlier.\n"
    with pytest.raises(publishing.Failed, match="RELEASE-NOTES.md"):
        at(publishing).publish(7)
    publishing.notes_text = NOTES
    publishing.wheel_version = "27.1.1.dev3"
    with pytest.raises(publishing.Failed, match="27.1.0"):
        at(publishing).publish(7)
    publishing.wheel_version = "27.1.0"
    hub.tags[VERSION] = MAIN
    with pytest.raises(publishing.Failed, match="tag"):
        at(publishing).publish(7)
    assert hub.tags == {VERSION: MAIN} and not hub.releases
    bodies = [comment["body"] for comment in hub.comments[7]]
    assert len(bodies) == 3 and all(
        body.startswith(f"Release {VERSION} could not be published: ") for body in bodies
    )


def test_the_command_line_prints_one_object_and_takes_each_commands_flags(
    publishing, capsys, monkeypatch, tmp_path
):
    monkeypatch.setenv("GITHUB_REPOSITORY", REPO)
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_run")
    hub = publishing.hub
    hub.pull(created="2027-01-01T02:00:00Z")

    def run(*argv):
        assert publishing.main(list(argv)) == 0
        return json.loads(capsys.readouterr().out)

    assert run("phase", "--today", "2027-01-11")["phase"] == "off"
    assert run("phase", "--today", "2027-01-11", "--branch", f"release/{VERSION}")["pr"] == 7
    assert run("phase", "--today", "2027-01-11", "--event", "schedule")["phase"] == "tend"
    assert "#7" in run("phase", "--today", "2027-01-11", "--event", "workflow_dispatch", "--open")["reason"]
    monkeypatch.setattr(publishing, "today", lambda now=None: THURSDAY)
    assert run("phase", "--event", "schedule")["older"] == [7]
    assert run("upgrade", "--branch", UPGRADE)["phase"] == "off"
    said = run("upgrade", "--event", "schedule", "--today", "2027-01-04")
    assert (said["phase"], said["pr"]) == ("off", None) and "2027-01-15" in said["reason"]
    absent = str(tmp_path / "RESOURCES.md")
    said = run("--config", absent, "status", "--pr", "7")
    assert (said["pr"], said["behind"], said["labels"]) == (7, 0, ["release", "ci:gpu"])
    assert run("--config", absent, "publish", "--pr", "7") == {
        "published": False, "pr": 7, "version": VERSION, "reason": "the pull request is not merged",
    }  # fmt: skip
    hub.pull(state="MERGED")
    hub.ci(conclusion="action_required", jobs={}, repository="fork/r")
    assert publishing.main(["publish", "--pr", "7"]) == 1
    said = capsys.readouterr()
    assert said.out == "" and said.err.startswith("release.py publish: ")
    for argv in (
        ["publish"],
        ["status"],
        ["publish", "--pr", "7", "--today", "2027-01-15"],
        ["status", "--pr", "7", "--today", "2027-01-15"],
        ["stack", "--today", "2027-01-15"],
        ["notes", "--version", VERSION, "--today", "2027-01-15"],
        ["upgrade", "--open"],
        ["update-branch", "--pr", "7"],
    ):
        with pytest.raises(SystemExit):
            publishing.main(argv)
