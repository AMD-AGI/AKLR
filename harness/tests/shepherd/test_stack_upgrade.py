# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import base64
import importlib.util
import json
import re
import subprocess
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "automations/shepherd"
TEST_REPO = "o/r"
APP_BOT, ACTIONS_BOT = "aklr-shepherd[bot]", "github-actions[bot]"
CREATED = "2027-01-14T02:00:00Z"
HEAD_SHA, GREEN_SHA, MAIN_SHA, RELEASED_SHA = "a" * 40, "b" * 40, "c" * 40, "9" * 40
FLOOR = "77ba72b7061a3c76c4f726a50e8edfd2fe2a80e7"
SGLANG_AITER, VLLM_AITER = "5" * 40, "1" * 40
GPU_JOBS = ("aiter / speed", "sglang / speed", "vllm / speed")
ONE_RED = {**dict.fromkeys(GPU_JOBS, "success"), "vllm / speed": "failure"}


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

    def add_pull(self, number=7, state="OPEN", head=HEAD_SHA, created=CREATED, **more):
        self.pulls[number] = {
            "number": number,
            "state": state,
            "headRefName": UPGRADE_BRANCH,
            "isCrossRepository": False,
            "labels": ["upgrade-stack", "ci:eval"],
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
        run["run_attempt"] = where.get("attempt", 1)
        self.runs.setdefault(head, []).append(run)
        self.jobs[run["id"]] = dict.fromkeys(GPU_JOBS, "success") if jobs is None else jobs
        return run["id"]

    def add_comment(self, number, body, login=APP_BOT):
        self.comments.setdefault(number, []).append({"user": {"login": login}, "body": body})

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
        if match := re.fullmatch(r"compare/([\w/-]+)\.\.\.([0-9a-f]+)", path):
            status = self.compared.get((match[1], match[2]), "ahead")
            return json.dumps({"behind_by": self.behind.get(match[2], 0), "status": status})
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
    spec = importlib.util.spec_from_file_location("stack_upgrade", ROOT / "scripts/stack_upgrade.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    hub = FakeGitHub()
    monkeypatch.setattr(module, "run_gh", hub.gh)
    monkeypatch.setattr(module, "http_get", hub.fetch)
    module.hub = hub
    return module


def make_manager(release, root=None):
    return release.StackUpgrade(TEST_REPO, root or ROOT.parents[2])


def test_the_floor_is_what_the_owner_fixed(release):
    assert release.AITER_FLOOR == FLOOR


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


def test_green_is_a_successful_run_on_the_head_that_evaluated_a_plugin(release):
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
        "conclusion": "success", "attempt": 1,
    }  # fmt: skip
    assert result["jobs"] == dict.fromkeys(GPU_JOBS, "success") and result["green"] is True
    assert (result["pr"], result["head"]) == (7, HEAD_SHA)
    assert set(result) == {
        "pr", "head", "draft", "conflict", "behind", "run", "jobs", "green", "needs_owner", "handed_over",
        "reviewers",
    }  # fmt: skip
    hub.add_ci_run(
        conclusion="success", number=4, jobs={"aiter / speed": "success", "sglang / speed": "success"}
    )
    result = make_manager(release).status(7)
    assert result["jobs"]["vllm / speed"] is None and result["green"] is True
    hub.add_ci_run(
        conclusion="success", number=5, jobs={**dict.fromkeys(GPU_JOBS, "success"), "vllm / speed": "skipped"}
    )
    assert make_manager(release).status(7)["green"] is True
    hub.add_ci_run(conclusion="success", number=5, jobs=dict.fromkeys(GPU_JOBS, "skipped"))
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
        conclusion="failure", number=4, jobs={**dict.fromkeys(GPU_JOBS, "success"), "vllm / speed": "failure"}
    )
    assert (
        make_manager(release).status(7)["run"]["id"] == 104
        and make_manager(release).status(7)["green"] is False
    )
    hub.runs[HEAD_SHA] = [run for run in hub.runs[HEAD_SHA] if run["conclusion"] == "cancelled"]
    result = make_manager(release).status(7)
    assert (result["run"]["id"], result["run"]["conclusion"], result["green"]) == (103, "cancelled", False)


def test_the_run_of_another_label_does_not_hide_the_run_that_ran(release):
    hub = release.hub
    hub.add_pull()
    hub.add_ci_run(number=1)
    hub.add_ci_run(number=2, jobs={"lint": "skipped", "result (label)": "success"})
    result = make_manager(release).status(7)
    assert (result["run"]["id"], result["green"]) == (101, True)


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


def test_a_red_run_is_handed_to_the_owners_once_for_each_attempt(release):
    hub = release.hub
    line = "Stack upgrade: needs an owner on {}, run {} attempt {}"

    def handed():
        result = make_manager(release).status(7)
        return result["needs_owner"], result["handed_over"]

    hub.add_pull()
    assert handed() == (False, False)
    run = hub.add_ci_run(conclusion="failure", jobs=ONE_RED)
    assert make_manager(release).status(7)["run"]["attempt"] == 1
    assert handed() == (False, False)
    hub.add_comment(7, line.format(HEAD_SHA[:12], run, 1) + "\n\nSomebody else.", "somebody")
    hub.add_comment(7, line.format("9" * 12, run, 1) + "\n\nAn earlier head.")
    assert handed() == (False, False)
    hub.add_comment(7, line.format(HEAD_SHA[:12], run, 1) + "\n\n@a @b the node crashed.")
    hub.pulls[7]["labels"].append("shepherd:needs-owner")
    assert handed() == (True, True)
    hub.runs[HEAD_SHA][0]["run_attempt"] = 2
    assert handed() == (True, False)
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
    'FROM $BASE_IMAGE_942_ROCM1000 AS gfx942-rocm1000\nENV AITER_COMMIT_DEFAULT="{pin}"\n\n'
    'FROM $BASE_IMAGE_950_ROCM1000 AS gfx950-rocm1000\nENV BUILD_AITER_ALL="1"\n'
    'ENV AITER_COMMIT_DEFAULT="{pin}"\n\nFROM $BASE AS gfx1250-rocm1000\nENV AITER_COMMIT_DEFAULT="{old}"\n'
)


def tag(name, digest="d"):
    return {"name": name, "digest": digest and "sha256:" + digest * 64}


def upstreams(hub, sglang="v1.0.0", vllm="v0.35.0", pin="v0.1.30.post2"):
    for machine, digest in (("mi30x", "4"), ("mi35x", "a")):
        hub.web[f"{HUB}/lmsysorg/sglang/tags?page_size=100&name=rocm10-{machine}"] = json.dumps(
            {
                "next": f"{HUB}/lmsysorg/sglang/tags?page=2&name={machine}",
                "results": [
                    tag(f"v1.1.0rc1-rocm10-{machine}"),
                    tag(f"nightly-rocm10-{machine}"),
                    tag(f"v0.5.23-rocm10-{machine}", "c"),
                ],
            }
        )
        hub.web[f"{HUB}/lmsysorg/sglang/tags?page=2&name={machine}"] = json.dumps(
            {
                "next": None,
                "results": [tag(f"v0.9.12-rocm10-{machine}"), tag(f"v1.0.0-rocm10-{machine}", digest)],
            }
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
    sglang = CANDIDATE["sglang_image"]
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
    with pytest.raises(release.UpgradeError, match="neither .* is an ancestor"):
        make_manager(release, tmp_path).stack()


def test_images_of_different_releases_or_aiters_are_not_guessed(release, tmp_path):
    hub = release.hub
    (tmp_path / "stack.json").write_text("{}")
    upstreams(hub)
    path = f"{RAW}/sgl-project/sglang/v1.0.0/docker/rocm.Dockerfile"
    hub.web[path] = hub.web[path].replace(SGLANG_AITER, "8" * 40, 1)
    with pytest.raises(release.UpgradeError, match="different aiters"):
        make_manager(release, tmp_path).stack()
    upstreams(hub)
    page = f"{HUB}/lmsysorg/sglang/tags?page=2&name=mi30x"
    hub.web[page] = json.dumps({"next": None, "results": []})
    with pytest.raises(release.UpgradeError, match="different releases"):
        make_manager(release, tmp_path).stack()


def test_a_stack_that_cannot_be_read_fails(release, tmp_path):
    hub = release.hub
    (tmp_path / "stack.json").write_text("{}")
    upstreams(hub, pin="main")
    with pytest.raises(release.UpgradeError, match="main"):
        make_manager(release, tmp_path).stack()
    upstreams(hub)
    path = f"{RAW}/sgl-project/sglang/v1.0.0/docker/rocm.Dockerfile"
    hub.web[path] = hub.web[path].replace("gfx950-rocm1000", "gfx950-rocm1010")
    with pytest.raises(release.UpgradeError, match="gfx950-rocm1000"):
        make_manager(release, tmp_path).stack()
    upstreams(hub)
    hub.web[f"{HUB}/vllm/vllm-openai-rocm/tags?page_size=100&name=rocm"] = json.dumps(
        {"next": None, "results": [tag("v0.35.0-rocm101", None)]}
    )
    with pytest.raises(release.UpgradeError, match="digest"):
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


SGLANG_IMAGES = {
    "gfx942": "lmsysorg/sglang:v1.0.0-rocm10-mi30x@sha256:" + "4" * 64,
    "gfx950": "lmsysorg/sglang:v1.0.0-rocm10-mi35x@sha256:" + "a" * 64,
}
CANDIDATE = {
    "sglang_image": SGLANG_IMAGES,
    "vllm_image": "vllm/vllm-openai-rocm:v0.35.0-rocm101@sha256:" + "b" * 64,
    "aiter_image": SGLANG_IMAGES,
    "aiter": VLLM_AITER,
}
UPGRADE_BRANCH = "upgrade-stack/sglang-v1.0.0-vllm-v0.35.0"


def upgrade(release, root, event="schedule", branch=None, today=date(2027, 1, 10)):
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


def test_the_upgrade_timer_skips_off_weeks_without_looking_upstream(release, tmp_path):
    hub = release.hub
    upstreams(hub)
    (tmp_path / "stack.json").write_text("{}")
    add_upgrade_pr(hub, 20, "e" * 40, {})
    idle = (date(2026, 12, 18), date(2026, 12, 20), date(2026, 12, 24), date(2027, 1, 3), date(2027, 1, 17))
    for day in idle:
        result = upgrade(release, tmp_path, today=day)
        assert result == {
            "phase": "off", "pr": None, "superseded": [], "announce_green": False, "branch": None, "candidate": None,
            "reason": result["reason"],
        }, day  # fmt: skip
        assert str(day) in result["reason"]
    assert not [call for call in hub.calls if call[0] == "fetch"]
    active = (
        date(2026, 12, 11),
        date(2026, 12, 13),
        date(2026, 12, 27),
        date(2027, 1, 10),
        date(2027, 1, 24),
    )
    for day in active:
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
    add_upgrade_pr(hub, 21, "e" * 40, {}, labels=["ci:eval"])
    add_upgrade_pr(hub, 22, "e" * 40, {}, headRefName="stack/sglang-v1.0.0")
    add_upgrade_pr(hub, 23, "e" * 40, {}, labels=["release", "ci:eval"])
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
