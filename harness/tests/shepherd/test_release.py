import importlib.util
import json
import re
import subprocess
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "automations/shepherd"
REPO = "o/r"
APP, ACTIONS = "aklr-shepherd[bot]", "github-actions[bot]"
ANCHOR = date(2026, 12, 25)
MONDAY, TUESDAY, WEDNESDAY, THURSDAY, FRIDAY = (date(2027, 1, day) for day in (4, 5, 6, 7, 8))
VERSION = "v27.1.0"
HEAD, MERGE, MAIN = "a" * 40, "b" * 40, "c" * 40
FLOOR = "a6c759b1fc700cbe856ebc57770c549ac010ea3b"
SGLANG_AITER, VLLM_AITER = "5" * 40, "1" * 40
GPU = ("aiter-test", "sglang-test", "vllm-test")
NOTES = (
    "# Release notes\n\n## v27.10.0 (2027-03-12)\n\nLater.\n\n"
    "## v27.1.0 (2027-01-08)\n\nThe first release.\n\n### Highlights\n\n- One.\n\n"
    "## v26.50.0 (2026-12-11)\n\nEarlier.\n"
)


class Refused(subprocess.CalledProcessError):
    def __init__(self, said):
        super().__init__(1, ["gh"], stderr=said)


class Hub:
    def __init__(self):
        self.pulls, self.comments, self.runs, self.jobs = {}, {}, {}, {}
        self.reviews, self.timeline, self.behind = {}, {}, {}
        self.tags, self.releases, self.calls, self.web = {}, {}, [], {}
        self.commits, self.compared, self.saml, self.conflicts = {}, {}, False, False

    def pull(self, number=7, version=VERSION, state="OPEN", head=HEAD, **more):
        self.pulls[number] = {
            "number": number,
            "state": state,
            "headRefName": f"release/{version}",
            "isCrossRepository": False,
            "labels": ["release", "ci:gpu"],
            "head": head,
            "merge_commit": MERGE if state == "MERGED" else None,
            "mergeable": True,
            "base": "main",
            **more,
        }
        return number

    def ci(self, head=HEAD, conclusion="success", number=1, jobs=None, event="pull_request", **where):
        status = "completed" if conclusion else "in_progress"
        run = {"id": 100 + number, "run_number": number, "status": status, "conclusion": conclusion}
        run.update(event=event, html_url=f"https://github.com/{REPO}/actions/runs/{100 + number}")
        run["created_at"] = where.get("created", "2027-01-05T02:00:00Z")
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

    def gh(self, *command):
        self.calls.append(command)
        if command[:2] == ("pr", "list"):
            assert command[command.index("--label") + 1] == "release"
            keys = ("number", "state", "headRefName", "isCrossRepository")
            listed = [pull for pull in self.pulls.values() if "release" in pull["labels"]]
            return json.dumps([{key: pull[key] for key in keys} for pull in listed])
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
        if path == "graphql":
            if self.conflicts:
                raise Refused("merge conflict between base and head")
            return json.dumps({"data": {"updatePullRequestBranch": {"pullRequest": {"number": 7}}}})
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
                    "node_id": f"PR_{pull['number']}",
                    "state": "open" if pull["state"] == "OPEN" else "closed",
                    "merged": merged,
                    "merge_commit_sha": pull["merge_commit"],
                    "merged_at": "2027-01-07T08:00:00Z" if merged else None,
                    "mergeable": pull["mergeable"],
                    "head": {"sha": pull["head"], "ref": pull["headRefName"]},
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
        if match := re.fullmatch(r"issues/(\d+)/timeline\?.*", path):
            return json.dumps(self.page(self.timeline.get(int(match[1]), []), path))
        if match := re.fullmatch(r"compare/main\.\.\.([0-9a-f]+)", path):
            return json.dumps({"behind_by": self.behind.get(match[1], 0)})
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


def at(release, today, root=None):
    return release.Release(ANCHOR, REPO, today, root or ROOT.parents[2])


def phase(release, today, event="schedule", trial=False):
    return at(release, today).phase(event, trial)


def test_the_anchor_and_the_floor_are_what_the_owner_fixed(release):
    assert release.anchor(ROOT / "RESOURCES.md") == ANCHOR
    assert release.FLOOR == FLOOR


def test_a_release_friday_is_the_anchor_or_a_whole_number_of_fortnights_after_it(release):
    before = phase(release, date(2026, 12, 8))
    assert (before["phase"], before["version"], before["friday"]) == ("off", "v26.52.0", "2026-12-25")
    first = phase(release, date(2026, 12, 21))
    assert (first["phase"], first["version"], first["friday"]) == ("prepare", "v26.52.0", "2026-12-25")
    after = phase(release, date(2026, 12, 28))
    assert (after["phase"], after["version"], after["friday"]) == ("off", VERSION, "2027-01-08")
    assert phase(release, MONDAY)["phase"] == "prepare"
    between = phase(release, date(2027, 1, 11))
    assert (between["phase"], between["version"], between["friday"]) == ("off", "v27.3.0", "2027-01-22")
    assert phase(release, date(2027, 1, 18))["phase"] == "prepare"
    weekend = phase(release, date(2027, 1, 9))
    assert (weekend["phase"], weekend["friday"]) == ("off", "2027-01-22")


@pytest.mark.parametrize(
    "friday, version",
    [(date(2026, 12, 11), "v26.50.0"), (date(2027, 1, 1), "v26.53.0"), (date(2027, 1, 8), "v27.1.0")],
)
def test_a_version_is_the_iso_year_and_week_of_its_friday(release, friday, version):
    assert release.version_of(friday) == version


def test_the_day_is_beijings(release):
    assert release.today(datetime(2027, 1, 7, 16, 30, tzinfo=timezone.utc)) == FRIDAY
    assert release.today(datetime(2027, 1, 7, 15, 30, tzinfo=timezone.utc)) == THURSDAY


def test_a_scheduled_run_prepares_until_the_pull_request_exists_then_tends_it_and_publishes_on_friday(
    release,
):
    for day in (MONDAY, TUESDAY, THURSDAY):
        assert phase(release, day) == {
            "phase": "prepare", "version": VERSION, "friday": "2027-01-08", "pr": None,
            "older": [], "remind": "", "rebase": False,
        }  # fmt: skip
    release.hub.pull()
    said = phase(release, TUESDAY, "workflow_dispatch")
    assert (said["phase"], said["pr"]) == ("tend", 7)
    assert phase(release, FRIDAY)["phase"] == "publish"
    for state in ("MERGED", "CLOSED"):
        release.hub.pull(state=state)
        assert (phase(release, TUESDAY)["phase"], phase(release, TUESDAY)["pr"]) == ("off", 7)
        assert phase(release, FRIDAY)["phase"] == "publish"


def test_only_the_five_days_to_a_release_friday_are_its_week(release):
    for day in (date(2027, 1, 2), date(2027, 1, 3), date(2027, 1, 9), date(2027, 1, 10), date(2027, 1, 11)):
        assert phase(release, day)["phase"] == "off", day
    assert [phase(release, day)["phase"] for day in (MONDAY, FRIDAY)] == ["prepare", "publish"]
    assert phase(release, date(2027, 1, 18))["version"] == "v27.3.0"


def test_the_pull_request_is_this_repositorys_labeled_one_of_the_versions_branch(release):
    release.hub.pull(3, isCrossRepository=True)
    release.hub.pull(4, labels=["ci:gpu"])
    release.hub.pull(5, version="v26.53.0")
    release.hub.pull(6, version="v26.51.0", state="CLOSED")
    said = phase(release, MONDAY)
    assert (said["phase"], said["pr"], said["older"]) == ("prepare", None, [5])
    release.hub.pull(8, state="CLOSED")
    release.hub.pull(9)
    assert phase(release, MONDAY)["pr"] == 9
    release.hub.pull(10, state="CLOSED")
    assert phase(release, MONDAY)["pr"] == 9
    release.hub.pull(9, state="MERGED")
    assert (phase(release, MONDAY)["pr"], phase(release, MONDAY)["phase"]) == (9, "off")
    release.hub.pull(11)
    assert (phase(release, MONDAY)["pr"], phase(release, MONDAY)["phase"]) == (11, "tend")
    release.hub.pull(12)
    assert phase(release, MONDAY)["pr"] == 12


def test_a_release_supersedes_the_open_pull_requests_of_earlier_versions_and_a_trial_none(release):
    release.hub.pull(5, version="v26.53.0")
    release.hub.pull(6, version="v27.3.0")
    release.hub.pull(7, version="v30.3.0")
    release.hub.pull(8, version="notes")
    assert phase(release, MONDAY)["older"] == [5]
    assert phase(release, date(2027, 1, 18))["older"] == [5]
    said = phase(release, MONDAY, "workflow_dispatch", trial=True)
    assert (said["phase"], said["older"]) == ("prepare", [])


def test_a_finished_ci_run_tends_an_open_pull_request_until_the_period_is_declined(release):
    assert phase(release, TUESDAY, "workflow_run")["phase"] == "off"
    release.hub.pull()
    for day in (MONDAY, FRIDAY):
        assert phase(release, day, "workflow_run")["phase"] == "tend"
    assert phase(release, date(2027, 1, 11), "workflow_run")["phase"] == "off"
    for login in ("somebody", APP):
        release.hub.say(7, f"Release {VERSION} is not published this period.\n\nNot merged.", login)
        assert phase(release, FRIDAY, "workflow_run")["phase"] == "tend"
    release.hub.say(7, f"Release {VERSION} is not published this period.\n\nNot merged.", ACTIONS)
    assert phase(release, FRIDAY, "workflow_run")["phase"] == "off"
    release.hub.pull(state="MERGED")
    assert phase(release, THURSDAY, "workflow_run")["phase"] == "off"


def test_the_daily_reminder_is_wednesdays_and_thursdays_once_a_day(release):
    release.hub.pull()
    assert [phase(release, day)["remind"] for day in (TUESDAY, WEDNESDAY, THURSDAY)] == ["", "daily", "daily"]
    assert phase(release, WEDNESDAY, "workflow_run")["remind"] == ""
    release.hub.say(7, f"Release {VERSION}: review reminder 2027-01-06\n\n@a please look.", "somebody")
    assert phase(release, WEDNESDAY)["remind"] == "daily"
    release.hub.say(7, f"Release {VERSION}: review reminder 2027-01-06\n\n@a please look.")
    assert phase(release, WEDNESDAY, "workflow_dispatch")["remind"] == ""
    assert phase(release, THURSDAY)["remind"] == "daily"


def test_a_head_whose_ci_turned_green_is_announced_once_from_thursday(release):
    release.hub.pull()
    release.hub.ci()
    assert phase(release, WEDNESDAY, "workflow_run")["remind"] == ""
    assert phase(release, THURSDAY, "workflow_run")["remind"] == "green"
    assert phase(release, FRIDAY, "workflow_run")["remind"] == "green"
    release.hub.say(7, f"Release {VERSION}: CI is green on {'9' * 12}\n\nAn earlier head.")
    assert phase(release, THURSDAY, "workflow_run")["remind"] == "green"
    release.hub.say(7, f"Release {VERSION}: CI is green on {HEAD[:12]}\n\n@a approve and merge.")
    assert phase(release, THURSDAY, "workflow_run")["remind"] == ""
    release.hub.pull(head="d" * 40)
    release.hub.ci("d" * 40, "failure", jobs={**dict.fromkeys(GPU, "success"), "vllm-test": "failure"})
    assert phase(release, THURSDAY, "workflow_run")["remind"] == ""


def test_the_branch_is_rebased_by_thursdays_scheduled_run(release):
    release.hub.pull()
    assert phase(release, THURSDAY)["rebase"] is True
    assert phase(release, THURSDAY, "workflow_run")["rebase"] is False
    assert phase(release, WEDNESDAY)["rebase"] is False
    assert phase(release, THURSDAY, "workflow_dispatch", trial=True)["rebase"] is False


def test_green_is_a_successful_run_on_the_head_whose_three_gpu_jobs_ran_and_passed(release):
    hub = release.hub
    hub.pull()
    assert at(release, TUESDAY).status(7)["run"] is None and at(release, TUESDAY).status(7)["green"] is False
    hub.ci(conclusion="failure", number=1)
    hub.ci(conclusion="success", number=3)
    hub.ci(conclusion="failure", number=2)
    hub.ci(conclusion="failure", number=9, event="push")
    hub.ci("e" * 40, "failure", number=8)
    said = at(release, TUESDAY).status(7)
    assert said["run"] == {
        "id": 103, "url": f"https://github.com/{REPO}/actions/runs/103", "status": "completed",
        "conclusion": "success",
    }  # fmt: skip
    assert said["jobs"] == dict.fromkeys(GPU, "success") and said["green"] is True
    assert (said["pr"], said["state"], said["merged"], said["head"]) == (7, "open", False, HEAD)
    hub.ci(conclusion="success", number=4, jobs={"aiter-test": "success", "sglang-test": "success"})
    said = at(release, TUESDAY).status(7)
    assert said["jobs"]["vllm-test"] is None and said["green"] is False
    hub.ci(conclusion="success", number=5, jobs={**dict.fromkeys(GPU, "success"), "vllm-test": "skipped"})
    assert at(release, TUESDAY).status(7)["green"] is False
    hub.ci(conclusion=None, number=6, jobs=dict.fromkeys(GPU))
    said = at(release, TUESDAY).status(7)
    assert (said["run"]["status"], said["run"]["conclusion"], said["green"]) == ("in_progress", None, False)
    hub.ci(conclusion="failure", number=7)
    said = at(release, TUESDAY).status(7)
    assert said["jobs"] == dict.fromkeys(GPU, "success") and said["green"] is False


def test_a_run_of_another_pull_request_on_the_same_commit_is_not_the_heads(release):
    hub = release.hub
    hub.pull()
    hub.ci(number=1)
    hub.ci(conclusion="action_required", number=2, jobs={}, repository="fork/r")
    hub.ci(conclusion="success", number=3, jobs=dict.fromkeys(GPU, "skipped"), branch="copy")
    hub.ci(conclusion="action_required", number=4, jobs={}, repository=None)
    said = at(release, FRIDAY).status(7)
    assert (said["run"]["id"], said["green"], said["foreign"]) == (101, True, 2)
    hub.runs[HEAD] = hub.runs[HEAD][1:]
    said = at(release, FRIDAY).status(7)
    assert said["run"] is None and said["green"] is False and said["foreign"] == 2


def test_the_heads_run_is_found_behind_any_number_of_other_pull_requests_runs(release):
    hub = release.hub
    hub.pull()
    hub.ci(number=1)
    for number in range(2, 252):
        hub.ci(conclusion="action_required", number=number, jobs={}, repository="fork/r")
    said = at(release, FRIDAY).status(7)
    assert (said["run"]["id"], said["green"], said["foreign"]) == (101, True, 250)


def test_the_status_of_a_merged_pull_request_is_of_the_head_it_was_merged_at(release):
    release.hub.pull(state="MERGED")
    release.hub.ci()
    said = at(release, FRIDAY).status(7)
    assert (said["state"], said["merged"], said["merge_commit"], said["green"]) == (
        "closed",
        True,
        MERGE,
        True,
    )
    assert (said["base"], said["on_default"]) == ("main", True)
    release.hub.pull(state="MERGED", base="side")
    said = at(release, FRIDAY).status(7)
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
    said = at(release, TUESDAY).status(7)
    assert said["reviewers"] == [{"login": "ann", "reviewed": True}, {"login": "cat", "reviewed": False}]
    assert said["approvals"] == [{"login": "ann", "on_head": False}, {"login": "dan", "on_head": True}]
    assert said["conflict"] is True


def test_every_page_of_a_list_is_read(release):
    release.hub.pull()
    for index in range(250):
        release.hub.say(7, f"comment {index}", "somebody")
    release.hub.say(7, f"Release {VERSION}: review reminder 2027-01-06")
    assert phase(release, WEDNESDAY)["remind"] == ""


def test_the_branch_is_rebased_on_main_once_and_a_conflict_is_left_to_a_person(release):
    hub = release.hub
    hub.pull()
    assert at(release, THURSDAY).update_branch(7) == {"updated": False, "conflict": False}
    assert not hub.written()
    hub.behind[HEAD] = 3
    assert at(release, THURSDAY).update_branch(7) == {"updated": True, "conflict": False}
    (call,) = hub.written()
    assert call[:2] == ("api", "graphql") and "id=PR_7" in call and f"oid={HEAD}" in call
    assert "updatePullRequestBranch" in call[3] and "REBASE" in call[3]
    hub.calls.clear()
    hub.timeline[7] = [{"event": "head_ref_force_pushed"}]
    assert at(release, THURSDAY).update_branch(7) == {"updated": False, "conflict": False}
    hub.timeline[7] = []
    hub.pull(mergeable=False)
    assert at(release, THURSDAY).update_branch(7) == {"updated": False, "conflict": True}
    hub.pull()
    hub.conflicts = True
    assert at(release, THURSDAY).update_branch(7) == {"updated": False, "conflict": True}
    hub.pull(state="CLOSED")
    hub.calls.clear()
    assert at(release, THURSDAY).update_branch(7) == {"updated": False, "conflict": False}
    assert not hub.written()


def test_the_notes_of_a_version_are_its_section_as_written(release):
    heading, body = release.section(NOTES, VERSION)
    assert heading == "## v27.1.0 (2027-01-08)"
    assert body == "The first release.\n\n### Highlights\n\n- One.\n"
    assert release.section(NOTES, "v26.50.0")[1] == "Earlier.\n"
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
    assert at(release, MONDAY, tmp_path).stack() == {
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
    said = at(release, MONDAY, tmp_path).stack()
    assert (said["stack"]["aiter"], said["aiter"]["from"]) == (SGLANG_AITER, "sglang")
    for status in ("behind", "diverged"):
        hub.compared = {(SGLANG_AITER, VLLM_AITER): "ahead", (FLOOR, VLLM_AITER): status}
        said = at(release, MONDAY, tmp_path).stack()
        assert (said["stack"]["aiter"], said["aiter"]["from"]) == (FLOOR, "floor")
    hub.compared = {(SGLANG_AITER, VLLM_AITER): "identical", (FLOOR, VLLM_AITER): "identical"}
    assert at(release, MONDAY, tmp_path).stack()["stack"]["aiter"] == VLLM_AITER
    hub.compared = {(SGLANG_AITER, VLLM_AITER): "diverged"}
    with pytest.raises(release.Failed, match="neither .* is an ancestor"):
        at(release, MONDAY, tmp_path).stack()


def test_a_stack_that_cannot_be_read_fails(release, tmp_path):
    hub = release.hub
    (tmp_path / "stack.json").write_text("{}")
    upstreams(hub, pin="main")
    with pytest.raises(release.Failed, match="main"):
        at(release, MONDAY, tmp_path).stack()
    upstreams(hub)
    path = f"{RAW}/sgl-project/sglang/v1.0.0/docker/rocm.Dockerfile"
    hub.web[path] = hub.web[path].replace("gfx950-rocm1000", "gfx950-rocm1010")
    with pytest.raises(release.Failed, match="gfx950-rocm1000"):
        at(release, MONDAY, tmp_path).stack()
    upstreams(hub)
    hub.web[f"{HUB}/vllm/vllm-openai-rocm/tags?page_size=100&name=rocm"] = json.dumps(
        {"next": None, "results": [tag("v0.35.0-rocm101", None)]}
    )
    with pytest.raises(release.Failed, match="digest"):
        at(release, MONDAY, tmp_path).stack()


def test_aiter_is_read_without_a_token_when_its_organization_refuses_ours(release, tmp_path):
    (tmp_path / "stack.json").write_text("{}")
    upstreams(release.hub)
    release.hub.saml = True
    assert at(release, MONDAY, tmp_path).stack()["stack"]["aiter"] == VLLM_AITER
    assert (
        "fetch",
        "https://api.github.com/repos/ROCm/aiter/git/ref/tags/v0.1.30.post2",
    ) in release.hub.calls


def test_an_annotated_tag_of_aiter_is_the_commit_it_points_at(release, tmp_path):
    (tmp_path / "stack.json").write_text("{}")
    upstreams(release.hub)
    release.hub.commits = {"v0.1.30.post2": "tag:" + "7" * 40, "7" * 40: VLLM_AITER}
    assert at(release, MONDAY, tmp_path).stack()["aiter"]["vllm"] == VLLM_AITER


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
    release.hour = 10
    monkeypatch.setattr(
        release, "clock", lambda: datetime(2027, 1, 8, release.hour, 0, tzinfo=release.BEIJING)
    )
    monkeypatch.setattr(release, "git", git)
    monkeypatch.setattr(release, "build", build)
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    return release


def test_a_merged_pull_request_whose_head_is_green_is_published_on_its_friday(publishing):
    hub = publishing.hub
    hub.pull(state="MERGED")
    hub.ci()
    said = at(publishing, FRIDAY).publish()
    assert (said["published"], said["version"], said["commit"]) == (True, VERSION, MERGE)
    assert said["wheel"] == "aklr-27.1.0-py3-none-any.whl" and "not" in said["pypi"]
    assert hub.tags == {VERSION: MERGE} and publishing.built == [(MERGE, VERSION, False)]
    assert hub.releases[VERSION]["assets"] == [{"name": "aklr-27.1.0-py3-none-any.whl"}]
    assert hub.releases[VERSION]["notes"] == "The first release.\n\n### Highlights\n\n- One.\n"
    create = next(call for call in hub.calls if call[:2] == ("release", "create"))
    assert create[create.index("--title") + 1] == VERSION and not hub.comments
    hub.calls.clear()
    assert at(publishing, FRIDAY).publish()["published"] is True
    assert not hub.written()
    hub.releases[VERSION]["assets"] = []
    at(publishing, FRIDAY).publish()
    assert [call[:2] for call in hub.written()] == [("release", "upload")]
    hub.calls.clear()
    hub.releases.clear()
    assert at(publishing, FRIDAY).publish()["published"] is True
    assert [call[:2] for call in hub.written()] == [("release", "create")] and hub.tags == {VERSION: MERGE}


def test_the_wheel_is_built_from_the_commit_with_no_token_and_its_log_is_not_the_answer(
    release, tmp_path, capfd, monkeypatch
):
    fake = tmp_path / "path/build"
    fake.mkdir(parents=True)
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


def test_nothing_is_published_on_another_day_or_without_a_pull_request(publishing):
    hub = publishing.hub
    hub.pull(state="MERGED")
    hub.ci()
    for day in (THURSDAY, date(2027, 1, 15)):
        assert at(publishing, day).publish()["published"] is False
    hub.pulls.clear()
    said = at(publishing, FRIDAY).publish()
    assert said["published"] is False and "no release pull request" in said["reason"]
    assert not hub.written() and not hub.tags


def test_nothing_is_published_or_declined_before_ten_on_the_friday(publishing):
    hub = publishing.hub
    hub.pull()
    publishing.hour = 9
    said = at(publishing, FRIDAY).publish()
    assert said["published"] is False and "10:00" in said["reason"]
    hub.pull(state="MERGED")
    hub.ci()
    assert at(publishing, FRIDAY).publish()["published"] is False
    assert not hub.written() and not hub.tags and not hub.comments
    publishing.hour = 10
    assert at(publishing, FRIDAY).publish()["published"] is True


def test_a_pull_request_merged_into_another_branch_is_not_a_release(publishing):
    hub = publishing.hub
    hub.pull(state="MERGED", base="side")
    hub.ci()
    said = at(publishing, FRIDAY).publish()
    assert said["published"] is False and "side" in said["reason"]
    assert not hub.tags and not publishing.built
    assert hub.comments[7][0]["body"].startswith(f"Release {VERSION} is not published this period.")


def test_a_period_is_not_declined_while_only_other_pull_requests_runs_are_seen_on_the_head(publishing):
    hub = publishing.hub
    hub.pull(state="MERGED")
    hub.ci(conclusion="action_required", number=2, jobs={}, repository="fork/r")
    with pytest.raises(publishing.Failed, match="other pull requests"):
        at(publishing, FRIDAY).publish()
    assert not hub.written() and not hub.tags
    hub.ci(number=3)
    assert at(publishing, FRIDAY).publish()["published"] is True


def test_a_run_started_after_the_merge_is_not_what_the_pull_request_was_merged_on(publishing):
    hub = publishing.hub
    hub.pull()
    hub.ci(number=1)
    hub.ci(number=2, jobs=dict.fromkeys(GPU, "skipped"), created="2027-01-07T08:00:01Z")
    assert at(publishing, FRIDAY).status(7)["run"]["id"] == 102
    hub.pull(state="MERGED")
    said = at(publishing, FRIDAY).status(7)
    assert (said["run"]["id"], said["green"], said["foreign"]) == (101, True, 0)
    hub.ci(number=3, jobs=dict.fromkeys(GPU, "skipped"), created="2027-01-07T08:00:00Z")
    assert at(publishing, FRIDAY).status(7)["run"]["id"] == 103
    hub.runs[HEAD].pop()
    assert at(publishing, FRIDAY).publish()["published"] is True


def test_a_run_that_turned_green_only_after_the_merge_does_not_publish(publishing):
    hub = publishing.hub
    hub.pull(state="MERGED")
    hub.ci(conclusion="failure", number=1, jobs={**dict.fromkeys(GPU, "success"), "vllm-test": "failure"})
    hub.ci(number=2, created="2027-01-07T09:00:00Z")
    said = at(publishing, FRIDAY).publish()
    assert said["published"] is False and "vllm-test" in said["reason"]
    assert not hub.tags and not publishing.built


def test_a_red_run_of_its_own_declines_the_period_whatever_other_pull_requests_ran(publishing):
    hub = publishing.hub
    hub.pull(state="MERGED")
    hub.ci(conclusion="failure", number=1, jobs={**dict.fromkeys(GPU, "success"), "aiter-test": "failure"})
    hub.ci(conclusion="action_required", number=2, jobs={}, repository="fork/r")
    said = at(publishing, FRIDAY).publish()
    assert said["published"] is False and "aiter-test" in said["reason"]
    assert hub.comments[7][0]["body"].startswith(f"Release {VERSION} is not published this period.")


def test_only_the_publishing_job_can_decline_a_period(publishing):
    hub = publishing.hub
    hub.pull(state="MERGED")
    hub.ci()
    hub.say(7, f"Release {VERSION} is not published this period.\n\nForged.", APP)
    assert at(publishing, FRIDAY).publish()["published"] is True


def test_a_period_whose_pull_request_is_not_merged_or_not_green_is_declined_once(publishing):
    hub = publishing.hub
    hub.pull()
    hub.ci()
    said = at(publishing, FRIDAY).publish()
    assert said["published"] is False and "not merged" in said["reason"]
    (comment,) = hub.comments[7]
    assert comment["body"].splitlines()[0] == f"Release {VERSION} is not published this period."
    assert "not merged" in comment["body"] and comment["user"]["login"] == ACTIONS
    hub.pull(state="MERGED")
    assert at(publishing, FRIDAY).publish()["published"] is False
    assert len(hub.comments[7]) == 1 and not hub.tags and not publishing.built

    hub.comments.clear()
    hub.runs.clear()
    hub.ci(conclusion="failure", jobs={**dict.fromkeys(GPU, "success"), "sglang-test": "failure"})
    said = at(publishing, FRIDAY).publish()
    assert said["published"] is False and "sglang-test" in said["reason"]
    assert "sglang-test" in hub.comments[7][0]["body"] and HEAD[:12] in hub.comments[7][0]["body"]
    hub.comments.clear()
    hub.runs.clear()
    said = at(publishing, FRIDAY).publish()
    assert "no AKLR-CI run" in said["reason"] and not hub.tags


def test_what_cannot_be_made_stops_the_release_before_its_tag(publishing):
    hub = publishing.hub
    hub.pull(state="MERGED")
    hub.ci()
    publishing.notes_text = "# Release notes\n\n## v26.50.0 (2026-12-11)\n\nEarlier.\n"
    with pytest.raises(publishing.Failed, match="RELEASE-NOTES.md"):
        at(publishing, FRIDAY).publish()
    publishing.notes_text = NOTES
    publishing.wheel_version = "27.1.1.dev3"
    with pytest.raises(publishing.Failed, match="27.1.0"):
        at(publishing, FRIDAY).publish()
    publishing.wheel_version = "27.1.0"
    hub.tags[VERSION] = MAIN
    with pytest.raises(publishing.Failed, match="tag"):
        at(publishing, FRIDAY).publish()
    assert hub.tags == {VERSION: MAIN} and not hub.releases
    bodies = [comment["body"] for comment in hub.comments[7]]
    assert len(bodies) == 3 and all(f"Release {VERSION} could not be published" in body for body in bodies)
    assert phase(publishing, FRIDAY)["phase"] == "publish"


def test_the_command_line_prints_one_object_and_only_phase_takes_a_day(release, capsys, monkeypatch):
    monkeypatch.setenv("GITHUB_REPOSITORY", REPO)
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_run")
    release.hub.pull()
    assert release.main(["phase", "--today", "2027-01-05"]) == 0
    assert json.loads(capsys.readouterr().out)["phase"] == "tend"
    assert release.main(["phase", "--today", "2027-01-05", "--event", "schedule"]) == 0
    assert json.loads(capsys.readouterr().out)["phase"] == "tend"
    release.hub.pull(5, version="v26.53.0")
    monkeypatch.setattr(release, "today", lambda: TUESDAY)
    assert release.main(["phase"]) == 0
    assert json.loads(capsys.readouterr().out)["older"] == [5]
    assert release.main(["phase", "--today", "2027-01-05"]) == 0
    assert json.loads(capsys.readouterr().out)["older"] == []
    assert release.main(["status", "--pr", "7"]) == 0
    assert json.loads(capsys.readouterr().out)["pr"] == 7
    for command in ("publish", "status", "stack", "update-branch", "notes"):
        with pytest.raises(SystemExit):
            release.main([command, "--today", "2027-01-08"])
