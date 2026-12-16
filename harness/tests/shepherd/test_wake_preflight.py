import importlib.util
from pathlib import Path

import pytest
import yaml

SCRIPT = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts/wake_preflight.py"

spec = importlib.util.spec_from_file_location("wake_preflight", SCRIPT)
wake_preflight = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wake_preflight)

WAKE = {"run_id": "456", "attempt": 1}


def fake_shepherd_runs(monkeypatch, runs, jobs, attempts):
    def list_runs(path, key, start):
        assert (path, key) == ("/actions/workflows/shepherd.lock.yml/runs", "workflow_runs")
        return runs

    monkeypatch.setattr(wake_preflight.github_api, "fetch_items_created", list_runs)
    monkeypatch.setattr(
        wake_preflight.github_api,
        "fetch_paginated_items",
        lambda path, key, query: (jobs[path], None, True),
    )
    monkeypatch.setattr(wake_preflight.github_api, "get_github_json", lambda path: attempts[path])


def test_a_pass_already_started_for_the_wake_is_not_started_again(monkeypatch):
    runs = [{"id": 9, "display_title": "shepherd 123 wake 456-1", "status": "queued"}]
    fake_shepherd_runs(monkeypatch, runs, {}, {})
    with pytest.raises(wake_preflight.StaleWakeError, match="run 9 .* is resuming"):
        wake_preflight.check_not_resumed("123", WAKE)


def test_a_successful_agent_of_a_successful_attempt_resumed_the_wake(monkeypatch):
    runs = [{"id": 9, "display_title": "shepherd 123 wake 456-1", "status": "completed"}]
    jobs = {"/actions/runs/9/jobs": [{"name": "agent", "conclusion": "success", "run_attempt": 2}]}
    attempts = {"/actions/runs/9/attempts/2": {"conclusion": "success"}}
    fake_shepherd_runs(monkeypatch, runs, jobs, attempts)
    with pytest.raises(wake_preflight.StaleWakeError, match="attempt 2 .* already resumed"):
        wake_preflight.check_not_resumed("123", WAKE)


def test_failed_and_other_passes_leave_the_wake_to_resume(monkeypatch):
    runs = [
        {"id": 8, "display_title": "shepherd 123 wake 456-2", "status": "queued"},
        {"id": 9, "display_title": "shepherd 123 wake 456-1", "status": "completed"},
        {"id": 10, "display_title": "shepherd 123", "status": "queued"},
    ]
    jobs = {"/actions/runs/9/jobs": [{"name": "agent", "conclusion": "success", "run_attempt": 1}]}
    attempts = {"/actions/runs/9/attempts/1": {"conclusion": "failure"}}
    fake_shepherd_runs(monkeypatch, runs, jobs, attempts)
    wake_preflight.check_not_resumed("123", WAKE)


def test_wake_dispatch_restores_the_same_issue_cache_as_routing():
    workflows = SCRIPT.parents[4] / ".github/workflows"
    wake = yaml.safe_load((workflows / "shepherd-wake.yml").read_text())
    shepherd = yaml.safe_load((workflows / "shepherd.lock.yml").read_text())
    start = wake["jobs"]["resume"]["steps"][-1]["run"]
    assert "gh workflow run shepherd.lock.yml" in start
    inputs = shepherd[True]["workflow_dispatch"]["inputs"]
    for name in ("running_issue", "resume_run_id", "resume_attempt"):
        assert name in inputs and f"-f {name}=" in start
    jobs = shepherd["jobs"]
    writer = jobs["update_cache_memory"]
    assert "github.event_name == 'workflow_dispatch'" in writer["if"]

    def memory(job):
        return next(
            step["with"]
            for step in job["steps"]
            if step.get("with", {}).get("path") == "/tmp/gh-aw/cache-memory" and "key" in step["with"]
        )

    restore = memory(jobs["agent"])
    assert restore["key"] == memory(writer)["key"]
    assert "inputs.item_number || inputs.running_issue" in restore["restore-keys"]
