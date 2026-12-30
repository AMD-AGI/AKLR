import importlib
import json
import subprocess
import sys
import zipfile
from datetime import date
from hashlib import sha256
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd"))
sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scenarios/release/acceptance")
)
Repository = importlib.import_module("common.github").Repository
release_gate = importlib.import_module("release_gate")

REPOSITORY = "AMD-AGI/AKLR"
RELEASE_FRIDAY = date(2026, 12, 25)
OFF_FRIDAY = date(2026, 12, 18)
HEAD = "a" * 40
OLDER = "b" * 40
CI_JOBS = ("code-lint", "aiter-test", "sglang-test", "vllm-test")


@pytest.fixture
def github(monkeypatch):
    routes = {}

    def read(path):
        if path not in routes:
            raise AssertionError(f"unexpected GitHub API call {path}")
        return routes[path]

    monkeypatch.setattr(Repository, "get", lambda self, path: read(f"repos/{self.name}/{path}"))
    monkeypatch.setattr(Repository, "list", lambda self, path, key=None: self.get(path))
    monkeypatch.setattr(release_gate, "beijing_today", lambda: RELEASE_FRIDAY)
    routes[f"repos/{REPOSITORY}/commits/main"] = {"sha": HEAD}
    routes[f"repos/{REPOSITORY}/git/matching-refs/tags/v"] = []
    routes[f"repos/{REPOSITORY}/releases"] = []
    for sha in (HEAD, OLDER):
        routes[f"repos/{REPOSITORY}/compare/{sha}...{HEAD}"] = {
            "status": "identical" if sha == HEAD else "ahead"
        }
        routes[ci_runs_path(sha)] = []
    return routes


def ci_runs_path(sha):
    return f"repos/{REPOSITORY}/actions/workflows/ci.yaml/runs?head_sha={sha}&event=workflow_dispatch"


def full_ci(github, sha, run_id=11, status="completed", conclusion="success", **jobs):
    run = {
        "id": run_id,
        "head_sha": sha,
        "head_branch": "main",
        "event": "workflow_dispatch",
        "status": status,
        "conclusion": conclusion,
        "head_repository": {"full_name": REPOSITORY},
        "html_url": f"https://github.com/{REPOSITORY}/actions/runs/{run_id}",
    }
    github[ci_runs_path(sha)] = [*github[ci_runs_path(sha)], run]
    conclusions = {name: conclusion for name in CI_JOBS} | jobs
    github[f"repos/{REPOSITORY}/actions/runs/{run_id}/jobs?filter=latest"] = [
        {"name": name, "conclusion": job_conclusion} for name, job_conclusion in conclusions.items()
    ]
    return run


def plan(capsys, *args):
    release_gate.main(["plan", "--repository", REPOSITORY, *args])
    return json.loads(capsys.readouterr().out)


def refused(capsys, *args):
    with pytest.raises(SystemExit) as stopped:
        release_gate.main([*args])
    assert stopped.value.code == 1
    return capsys.readouterr().err


def test_an_off_week_releases_nothing_unless_a_person_asks_for_now(github, monkeypatch, capsys):
    monkeypatch.setattr(release_gate, "beijing_today", lambda: OFF_FRIDAY)
    full_ci(github, HEAD)

    skipped = plan(capsys)
    assert (skipped["action"], "2026-12-18" in skipped["reason"]) == ("skip", True)
    assert plan(capsys, "--now")["action"] == "draft"


def test_a_green_full_ci_on_main_drafts_the_months_first_version(github, capsys):
    full_ci(github, HEAD)

    decided = plan(capsys)

    assert decided == {
        "action": "draft",
        "reason": f"AKLR-CI run 11 is green on {HEAD[:12]}",
        "sha": HEAD,
        "version": "v26.12.0",
        "previous": None,
        "ci_run": f"https://github.com/{REPOSITORY}/actions/runs/11",
    }


def test_a_skipped_gpu_job_does_not_validate_main_and_is_reported(github, capsys):
    full_ci(github, HEAD, **{"vllm-test": "skipped"})

    said = refused(capsys, "plan", "--repository", REPOSITORY)

    assert f"no full AKLR-CI run is green on {HEAD[:12]}" in said


def test_a_full_ci_still_running_is_reported(github, capsys):
    full_ci(github, HEAD, status="in_progress", conclusion=None)

    said = refused(capsys, "plan", "--repository", REPOSITORY)

    assert "runs/11 is still validating" in said


def test_a_given_commit_of_main_with_a_green_full_ci_is_released(github, capsys):
    full_ci(github, OLDER)

    decided = plan(capsys, "--sha", OLDER)

    assert (decided["action"], decided["sha"]) == ("draft", OLDER)


def test_a_given_commit_outside_main_is_refused(github, capsys):
    github[f"repos/{REPOSITORY}/compare/{OLDER}...{HEAD}"] = {"status": "diverged"}
    full_ci(github, OLDER)

    said = refused(capsys, "plan", "--repository", REPOSITORY, "--sha", OLDER)

    assert "not a commit of main" in said


def test_a_given_older_commit_without_a_green_full_ci_is_refused(github, capsys):
    said = refused(capsys, "plan", "--repository", REPOSITORY, "--sha", OLDER)

    assert "no full AKLR-CI run is green" in said


def tag(github, name, sha, annotated=False):
    pointed = {"sha": "c" * 40, "type": "tag"} if annotated else {"sha": sha, "type": "commit"}
    github[f"repos/{REPOSITORY}/git/matching-refs/tags/v"].append(
        {"ref": f"refs/tags/{name}", "object": pointed}
    )
    github[f"repos/{REPOSITORY}/git/tags/{'c' * 40}"] = {"object": {"sha": sha, "type": "commit"}}


def draft(github, name, sha):
    github[f"repos/{REPOSITORY}/releases"].append(
        {"id": 7, "tag_name": name, "draft": True, "target_commitish": sha}
    )


def test_a_released_commit_is_not_released_again(github, capsys):
    full_ci(github, HEAD)
    tag(github, "v26.12.0", HEAD)

    decided = plan(capsys)

    assert decided["action"] == "skip"
    assert "v26.12.0" in decided["reason"]


def test_a_commit_older_than_the_newest_release_is_not_released(github, capsys):
    full_ci(github, OLDER)
    tag(github, "v26.12.0", HEAD)
    github[f"repos/{REPOSITORY}/compare/{HEAD}...{OLDER}"] = {"status": "behind"}

    assert plan(capsys, "--sha", OLDER)["action"] == "skip"


def test_a_release_after_another_this_month_takes_the_next_number(github, capsys):
    full_ci(github, HEAD)
    tag(github, "v26.11.4", "d" * 40)
    tag(github, "v26.12.0", OLDER, annotated=True)

    decided = plan(capsys)

    assert (decided["version"], decided["previous"]) == ("v26.12.1", "v26.12.0")


def test_the_draft_of_the_same_commit_is_reused(github, capsys):
    full_ci(github, HEAD)
    draft(github, "v26.11.3", HEAD)

    decided = plan(capsys)

    assert (decided["action"], decided["version"]) == ("draft", "v26.11.3")


def test_a_draft_of_the_same_version_on_another_commit_stops_for_a_maintainer(github, capsys):
    full_ci(github, HEAD)
    draft(github, "v26.12.0", OLDER)

    said = refused(capsys, "plan", "--repository", REPOSITORY)

    assert "v26.12.0" in said and OLDER[:12] in said


ENTRY_POINTS = (
    "[aiter.plugins]\naklr = aklr.plugins.aiter.provider:provider\n"
    "[sglang.srt.plugins]\naklr = aklr.plugins.sglang:register\n"
    "[vllm.general_plugins]\naklr = aklr.plugins.vllm:register\n"
)
DATA_FILE = "aklr/plugins/vllm/models/m/op/impls/triton/k/a.json"


@pytest.fixture
def source(tmp_path):
    checkout = tmp_path / "source"
    (checkout / DATA_FILE).parent.mkdir(parents=True)
    (checkout / DATA_FILE).write_text("{}")
    subprocess.run(["git", "init", "-q", str(checkout)], check=True)
    subprocess.run(["git", "-C", str(checkout), "add", "."], check=True)
    return checkout


def built(tmp_path, number="26.12.0", packed=(DATA_FILE,), entry_points=ENTRY_POINTS):
    dist = tmp_path / "dist"
    dist.mkdir()
    with zipfile.ZipFile(dist / f"aklr-{number}-py3-none-any.whl", "w") as wheel:
        wheel.writestr(
            f"aklr-{number}.dist-info/METADATA", f"Metadata-Version: 2.4\nName: aklr\nVersion: {number}\n"
        )
        wheel.writestr(f"aklr-{number}.dist-info/entry_points.txt", entry_points)
        for name in packed:
            wheel.writestr(name, "{}")
    (dist / f"aklr-{number}.tar.gz").write_bytes(b"sdist")
    return dist


def check_dist(source, dist):
    return ["check-dist", "--version", "v26.12.0", "--source", str(source), "--dist", str(dist)]


def test_a_checked_build_lists_the_digests_of_its_files(source, tmp_path):
    dist = built(tmp_path)

    release_gate.main(check_dist(source, dist))

    listed = (dist / "SHA256SUMS").read_text().splitlines()
    files = sorted(path for path in dist.iterdir() if path.name != "SHA256SUMS")
    assert listed == [f"{sha256(path.read_bytes()).hexdigest()}  {path.name}" for path in files]


@pytest.mark.parametrize(
    "broken, said",
    [
        ({"number": "26.12.1"}, "v26.12.0"),
        ({"packed": ()}, DATA_FILE),
        (
            {"entry_points": "[aiter.plugins]\naklr = aklr.plugins.aiter.provider:provider\n"},
            "vllm.general_plugins",
        ),
    ],
)
def test_a_build_that_is_not_the_release_is_refused(source, tmp_path, capsys, broken, said):
    dist = built(tmp_path, **broken)

    assert said in refused(capsys, *check_dist(source, dist))
    assert not (dist / "SHA256SUMS").exists()


@pytest.fixture
def approved(github, source, tmp_path):
    full_ci(github, HEAD)
    dist = built(tmp_path)
    release_gate.main(check_dist(source, dist))
    github[f"repos/{REPOSITORY}/environments/release-approval"] = {
        "protection_rules": [{"type": "required_reviewers", "reviewers": [{"type": "Team"}]}]
    }
    assets = [
        {"name": path.name, "digest": f"sha256:{sha256(path.read_bytes()).hexdigest()}"}
        for path in dist.iterdir()
    ]
    github[f"repos/{REPOSITORY}/releases"] = [
        {"id": 7, "tag_name": "v26.12.0", "draft": True, "target_commitish": HEAD, "assets": assets}
    ]
    return dist


def publish_check(dist):
    return [
        "publish-check",
        "--repository",
        REPOSITORY,
        "--sha",
        HEAD,
        "--version",
        "v26.12.0",
        "--dist",
        str(dist),
    ]


def test_an_approved_draft_holding_the_build_can_be_published(approved, capsys):
    release_gate.main(publish_check(approved))

    assert json.loads(capsys.readouterr().out) == {"release": 7}


def test_a_release_environment_without_required_reviewers_publishes_nothing(approved, github, capsys):
    github[f"repos/{REPOSITORY}/environments/release-approval"] = {"protection_rules": []}

    assert "required reviewers" in refused(capsys, *publish_check(approved))


def test_a_draft_whose_files_changed_after_the_build_publishes_nothing(approved, github, capsys):
    github[f"repos/{REPOSITORY}/releases"][0]["assets"][0]["digest"] = "sha256:" + "0" * 64

    assert "does not hold the files this run built" in refused(capsys, *publish_check(approved))


def test_a_version_tagged_meanwhile_publishes_nothing(approved, github, capsys):
    tag(github, "v26.12.0", OLDER)

    assert "v26.12.0" in refused(capsys, *publish_check(approved))
