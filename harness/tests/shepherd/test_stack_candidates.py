import importlib
import json
import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "skills/upgrade-stack/scripts"))
Repository = importlib.import_module("common.github").Repository
stack_candidates = importlib.import_module("stack_candidates")

REPOSITORY = "AMD-AGI/AKLR"
DIGEST = "sha256:" + "1" * 64
SGLANG_PIN = "2" * 40
VLLM_PIN = "3" * 40
BRANCH = "upgrade-stack/sglang-v1.1.0-vllm-v0.36.0"
CANDIDATE = {
    "sglang_image": f"lmsysorg/sglang:v1.1.0-rocm10-mi35x@{DIGEST}",
    "vllm_image": f"vllm/vllm-openai-rocm:v0.36.0-rocm101@{DIGEST}",
    "aiter_image": f"lmsysorg/sglang:v1.1.0-rocm10-mi35x@{DIGEST}",
    "aiter": VLLM_PIN,
}


def tags_page(*names):
    return json.dumps({"results": [{"name": name, "digest": DIGEST} for name in names], "next": None})


@pytest.fixture
def upstream(monkeypatch, tmp_path):
    pages = {
        "https://hub.docker.com/v2/repositories/lmsysorg/sglang/tags?page_size=100&name=rocm10-mi35x": tags_page(
            "v1.0.0-rocm10-mi35x", "v1.1.0-rocm10-mi35x", "latest-rocm10-mi35x"
        ),
        "https://hub.docker.com/v2/repositories/vllm/vllm-openai-rocm/tags?page_size=100&name=rocm": tags_page(
            "v0.35.0-rocm101", "v0.36.0-rocm101", "nightly-rocm"
        ),
        "https://raw.githubusercontent.com/sgl-project/sglang/v1.1.0/docker/rocm.Dockerfile": (
            f'FROM base AS gfx942-rocm1000\nENV AITER_COMMIT_DEFAULT="{"9" * 40}"\n'
            f'FROM base AS gfx950-rocm1000\nENV AITER_COMMIT_DEFAULT="{SGLANG_PIN}"\n'
        ),
        "https://raw.githubusercontent.com/vllm-project/vllm/v0.36.0/docker/Dockerfile.rocm_base": (
            'ARG AITER_BRANCH="v0.1.30"\n'
        ),
    }
    github = {
        "repos/ROCm/aiter/git/ref/tags/v0.1.30": {"object": {"type": "commit", "sha": VLLM_PIN}},
        f"repos/ROCm/aiter/compare/{SGLANG_PIN}...{VLLM_PIN}": {"status": "ahead"},
        f"repos/ROCm/aiter/compare/{stack_candidates.AITER_FLOOR}...{VLLM_PIN}": {"status": "ahead"},
        f"repos/{REPOSITORY}/pulls?state=open": [],
        f"repos/{REPOSITORY}/git/matching-refs/heads/{BRANCH}": [],
    }

    def read(routes, key):
        if key not in routes:
            raise AssertionError(f"unexpected request {key}")
        return routes[key]

    monkeypatch.setattr(stack_candidates, "http_get", lambda url: read(pages, url))
    monkeypatch.setattr(Repository, "get", lambda self, path: read(github, f"repos/{self.name}/{path}"))
    monkeypatch.setattr(Repository, "list", lambda self, path, key=None: self.get(path))
    monkeypatch.setattr(stack_candidates, "beijing_today", lambda: date(2026, 12, 27))
    stack_file = tmp_path / "stack.json"
    stack_file.write_text(
        json.dumps({**CANDIDATE, "vllm_image": "vllm/vllm-openai-rocm:v0.35.0-rocm101@" + DIGEST})
    )
    return {"github": github, "stack_file": stack_file}


def plan(capsys, upstream, event="workflow_dispatch"):
    stack_candidates.main(
        ["plan", "--repository", REPOSITORY, "--event", event, "--stack-file", str(upstream["stack_file"])]
    )
    return json.loads(capsys.readouterr().out)


def upgrade_pull(number, branch, repository=REPOSITORY):
    return {
        "number": number,
        "head": {"ref": branch, "repo": {"full_name": repository}},
        "labels": [{"name": "upgrade-stack"}],
    }


def test_a_newer_upstream_opens_an_upgrade_and_leaves_older_upgrades_to_people(upstream, capsys):
    upstream["github"][f"repos/{REPOSITORY}/pulls?state=open"] = [
        upgrade_pull(40, "upgrade-stack/sglang-v1.0.0-vllm-v0.35.0"),
        upgrade_pull(41, BRANCH, repository="someone/AKLR"),
        # The fork of this one was deleted.
        {**upgrade_pull(43, BRANCH), "head": {"ref": BRANCH, "repo": None}},
    ]

    decided = plan(capsys, upstream)

    assert (decided["action"], decided["branch"], decided["stack"]) == ("open", BRANCH, CANDIDATE)
    assert decided["superseded"] == [40]
    assert decided["title"] == f"chore(stack): sglang v1.1.0, vLLM v0.36.0, aiter {VLLM_PIN[:12]}"


def test_a_current_stack_needs_no_upgrade(upstream, capsys):
    upstream["stack_file"].write_text(json.dumps(CANDIDATE))

    assert plan(capsys, upstream)["action"] == "none"


def test_the_open_upgrade_of_the_newest_stack_is_reused_as_it_is(upstream, capsys):
    upstream["github"][f"repos/{REPOSITORY}/pulls?state=open"] = [upgrade_pull(42, BRANCH)]

    decided = plan(capsys, upstream)

    assert (decided["action"], decided["pr"]) == ("current", 42)


def test_a_branch_of_the_newest_stack_without_an_open_pull_request_is_left_to_people(upstream, capsys):
    upstream["github"][f"repos/{REPOSITORY}/git/matching-refs/heads/{BRANCH}"] = [
        {"ref": f"refs/heads/{BRANCH}"}
    ]

    assert plan(capsys, upstream)["action"] == "human"


def test_a_schedule_in_an_off_week_checks_nothing(upstream, monkeypatch, capsys):
    monkeypatch.setattr(stack_candidates, "beijing_today", lambda: date(2026, 12, 20))

    assert plan(capsys, upstream, event="schedule")["action"] == "skip"


def test_an_aiter_older_than_the_floor_gives_the_floor(upstream, capsys):
    upstream["github"][f"repos/ROCm/aiter/compare/{stack_candidates.AITER_FLOOR}...{VLLM_PIN}"] = {
        "status": "behind"
    }

    assert plan(capsys, upstream)["stack"]["aiter"] == stack_candidates.AITER_FLOOR
