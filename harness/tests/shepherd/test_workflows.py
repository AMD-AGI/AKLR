"""The workflows' sources are under the shepherd; .github/workflows holds only what gh-aw compiled from them."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

REPOSITORY = Path(__file__).resolve().parents[3]
SHEPHERD = REPOSITORY / "harness/automations/shepherd"
SOURCES = sorted((SHEPHERD / "workflows").glob("*.md"))
LOCKS = REPOSITORY / ".github/workflows"


def test_every_source_has_its_lock_and_nothing_else_is_beside_either():
    assert SOURCES
    assert not list(LOCKS.glob("*.md")) and not list((SHEPHERD / "workflows").glob("*.lock.yml"))
    assert sorted(path.name for path in LOCKS.glob("*.lock.yml")) == [
        f"{path.stem}.lock.yml" for path in SOURCES
    ]


@pytest.mark.parametrize("source", SOURCES, ids=lambda path: path.stem)
def test_a_lock_needs_no_source_in_dot_github(source):
    front = yaml.safe_load(source.read_text().split("---")[1])
    # A run reads neither the source to check the lock against, nor the prompt: YAML reads the key `on` as True.
    assert front[True]["stale-check"] is False and front["inlined-imports"] is True
    assert f"name: {source.stem}\n" in source.read_text()
    assert ".github/workflows/" + source.name not in (LOCKS / f"{source.stem}.lock.yml").read_text()


def test_the_request_workflows_agent_holds_nothing_that_spends_and_answers_through_a_safe_output():
    front = yaml.safe_load(
        (SHEPHERD / "workflows/optimize-and-deliver-kernels.md").read_text().split("---")[1]
    )
    allowed = front["safe-outputs"]["create-pull-request"]["allowed-files"]
    assert sorted(allowed) == ["aklr/plugins/aiter/provider/**", "harness/skills/kb/**"]
    # The agent reaches neither SaFE nor the request records.
    assert not any("primus-safe" in host for host in front["network"]["allowed"])
    assert "sandbox" not in front
    # It answers through a safe output: the job that holds the keys runs after gh-aw's threat detection.
    answer = front["safe-outputs"]["jobs"]["answer-request"]
    assert {name for name, field in answer["inputs"].items() if field.get("required")} == {
        "issue",
        "rev",
        "message",
    }
    # gh-aw keeps one call of a custom job a run unless told, and its detection job succeeds whatever it found.
    assert answer["max"] >= 8 and "detection_success == 'true'" in answer["if"]
    assert "needs.agent.result == 'success'" in answer["if"]
    lock = yaml.safe_load((LOCKS / "optimize-and-deliver-kernels.lock.yml").read_text())["jobs"]
    submit = lock["answer_request"]
    assert {"agent", "detection"} <= set(submit["needs"]) and answer["if"] in submit["if"]
    assert submit["steps"][-1]["timeout-minutes"] <= 15
    assert "SHEPHERD_SAFE_API_KEY" not in json.dumps(lock["agent"])
    # The inbox reaches the agent on the runner: the repository's artifacts are public.
    assert "shepherd-inbox" not in json.dumps(lock)
    work = yaml.safe_load((SHEPHERD / "policy.yaml").read_text())["execution"]["work_dir"]
    assert f'cp -r "{work}/inbox/$GITHUB_RUN_ID" /tmp/gh-aw/agent/shepherd' in front["steps"][0]["run"]
    # No job on the runner runs what an agent left in its checkout: each empties it before it checks out.
    doctor = yaml.safe_load((LOCKS / "diagnose-shepherd-stops.lock.yml").read_text())["jobs"]
    jobs = [lock[name] for name in ("gate", "agent", "detection", "answer_request", "progress")]
    for job in [*jobs, doctor["agent"], doctor["detection"]]:
        names = [step.get("name") for step in job["steps"]]
        assert names.index("Start from an empty workspace") < min(
            index for index, step in enumerate(job["steps"]) if "actions/checkout" in step.get("uses", "")
        )
    # The owner is told where the request stands whatever the detection found, after an agent that ran.
    assert lock["progress"]["if"] == "always() && needs.agent.result != 'skipped'"


@pytest.mark.skipif(
    not shutil.which("gh") or subprocess.run(["gh", "aw", "version"], capture_output=True).returncode != 0,
    reason="gh-aw is not installed",
)
def test_the_locks_are_what_the_sources_compile_to():
    check = subprocess.run(
        [SHEPHERD / "scripts/compile_workflows.sh", "--check"], capture_output=True, text=True
    )
    assert check.returncode == 0, check.stderr[-2000:]
