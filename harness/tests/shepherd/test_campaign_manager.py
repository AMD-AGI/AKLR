import importlib.util
import io
import json
import zipfile
from datetime import datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "automations/shepherd"
MANAGER = ROOT / "scripts/campaign/manager.py"
PLAYBOOK = ROOT / "playbooks/optimize-and-deliver-kernels.md"
STARTED = "2026-12-14T00:00:00Z"
BUDGET = f"Budget: {STARTED} to 2027-01-09T00:00:00Z, 3 experiments, 1 per pod, 2 h each"
TABLE = "| Target | Status | Track |\n|---|---|---|\n| `aklr/a/impls/a.json` `target:a` | planned | — |"


spec = importlib.util.spec_from_file_location("campaign_manager", MANAGER)
manager = importlib.util.module_from_spec(spec)
spec.loader.exec_module(manager)


class FrozenTime(datetime):
    @classmethod
    def now(cls, tz=None):
        return datetime(2026, 12, 16, tzinfo=tz)


@pytest.mark.parametrize(
    ("body", "since", "status", "remaining"),
    [
        (f"{TABLE}\n\nGoal: faster\n{BUDGET}", STARTED, "active", 3),
        (f"Goal: faster\n{BUDGET}", STARTED, "unconfigured", 0),
        (f"{TABLE}\n{TABLE}\nGoal: faster\n{BUDGET}", STARTED, "unconfigured", 0),
        (f"{TABLE}\n\n{BUDGET}", "2026-12-13T00:00:00Z", "unconfigured", 0),
        (
            f"{TABLE}\n\nGoal: faster\n{BUDGET.replace('12-14', '12-17')}",
            "2026-12-13T00:00:00Z",
            "unconfigured",
            0,
        ),
        (None, "2026-12-13T00:00:00Z", "unconfigured", 0),
    ],
)
def test_collect_reads_the_request_status_comment(tmp_path, monkeypatch, body, since, status, remaining):
    (tmp_path / "shepherd-wake.json").write_text('{"running":5,"resume":null}')
    out = tmp_path / "results"
    client, queries = object(), []

    def find_progress_comment(github, issue, bot_login):
        assert (github, issue, bot_login) == (client, "5", "aklr-shepherd[bot]")
        return None if body is None else {"id": 1, "body": body}

    def list_campaign_runs(query):
        queries.append(query)
        return [], None

    monkeypatch.setattr(manager, "datetime", FrozenTime)
    monkeypatch.setattr(manager, "GitHubClient", lambda: client)
    monkeypatch.setattr(manager.track, "find_progress_comment", find_progress_comment)
    monkeypatch.setattr(manager, "list_campaign_runs", list_campaign_runs)
    assert manager.main(["collect-results", "--playbook", str(PLAYBOOK), "--out", str(out)]) == 0
    result = json.loads((out / "progress.json").read_text())
    assert (result["status"], result["remaining"]) == (status, remaining)
    if since == STARTED:
        assert result["budget_line"] == BUDGET
        assert result["goal_line"] == "Goal: faster"
    assert queries == [{"created": f">={since}"}]


def test_unscoped_collect_writes_no_progress(tmp_path, monkeypatch):
    monkeypatch.setattr(manager, "list_campaign_runs", lambda query: ([], None))
    out = tmp_path / "results"
    assert manager.main(["collect-results", "--playbook", str(PLAYBOOK), "--out", str(out)]) == 0
    assert json.loads((out / "index.json").read_text()) == {"campaigns": {}, "complete": True}
    assert not (out / "progress.json").exists()


def test_shared_pod_must_fit_setup_and_a_full_loop_per_target(tmp_path, monkeypatch):
    config = manager.read_json_block(PLAYBOOK, "Task configuration")
    monkeypatch.setenv("GITHUB_RUN_ID", "77")
    monkeypatch.setenv("GITHUB_REPOSITORY", "org/repo")
    issue = {"state": "open", "labels": [{"name": "shepherd:running"}]}
    monkeypatch.setattr(manager, "get_github_json", lambda path: issue)
    monkeypatch.setattr(manager, "list_campaign_runs", lambda query: ([], None))
    monkeypatch.setattr(manager, "campaign_validation_errors", lambda *args: ([], 1))
    inputs = {"issue": "5", "workspace": "test", "task": "optimize-and-deliver-kernels"}
    targets = [
        {"schema": f"aklr/a/impls/flydsl/a/{n}.json", "mode": "new", "backend": "flydsl"} for n in range(3)
    ]
    payload = {"model": "claude-opus-5-5", "slug": "gemm", "targets": targets}
    inputs["payload"] = json.dumps(payload)
    with pytest.raises(manager.CampaignValidationError, match="42 minutes"):
        manager.validate_and_write_specs(config, inputs, ROOT, tmp_path)
    assert not (tmp_path / "0/spec.json").exists()
    inputs["payload"] = json.dumps(payload | {"targets": targets[:2]})
    summary = manager.validate_and_write_specs(config, inputs, ROOT, tmp_path)
    assert [s["max_loop_minutes"] for s in summary["schedule"]] == [70, 70]


def check_inputs(monkeypatch, targets, attempt="1", ranks=2, **budget):
    monkeypatch.setenv("GITHUB_SHA", "a" * 40)
    monkeypatch.setenv("GITHUB_RUN_ID", "77")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", attempt)
    monkeypatch.setenv("GITHUB_REPOSITORY", "org/repo")
    issue = {"state": "open", "labels": [{"name": "shepherd:running"}]}
    monkeypatch.setattr(manager, "datetime", FrozenTime)
    monkeypatch.setattr(manager, "get_github_json", lambda path: issue)
    monkeypatch.setattr(manager, "list_campaign_runs", lambda query: ([], None))
    monkeypatch.setattr(manager, "campaign_validation_errors", lambda *args: ([], ranks))
    monkeypatch.setattr(manager, "GitHubClient", lambda: None)
    monkeypatch.setattr(
        manager.run_on_safe,
        "fetch_request_run",
        lambda client, run_id, issue: {
            "run_attempt": 2,
            "display_title": "campaign #5 a x2",
            "status": "completed",
            "head_sha": "a" * 40,
        },
    )
    monkeypatch.setattr(manager.checkpoint, "find_artifact", lambda *args: {"id": 123})
    payload = {"model": "claude-opus-5-5", "slug": "a", "targets": targets, **budget}
    return {
        "issue": "5",
        "workspace": "test",
        "task": "optimize-and-deliver-kernels",
        "payload": json.dumps(payload),
    }


TARGET = {"schema": "aklr/a/impls/flydsl/a/a.json", "mode": "new", "backend": "flydsl"}


def test_budget_fields_reach_each_spec_and_cap_the_pod(tmp_path, monkeypatch):
    config = manager.read_json_block(PLAYBOOK, "Task configuration")
    resume = {"run_id": 70, "attempt": 2, "index": 1}
    budget = {"goal": "1.2x", "deadline": "2026-12-16T04:00:00Z", "max_rounds": 6, "roofline_target": 1}
    inputs = check_inputs(monkeypatch, [TARGET | {"resume": resume}], gpu_minutes=401, **budget)

    summary = manager.validate_and_write_specs(config, inputs, ROOT, tmp_path)

    assert (summary["gpus"], summary["timeout_minutes"], summary["gpu_minutes"]) == (2, 200, 400)
    spec = json.loads((tmp_path / "spec.json").read_text())
    assert spec == summary["campaign"]
    assert spec["issue"] == "5" and spec["resume"] == resume and spec["loop_hours"] == 4
    assert {name: spec[name] for name in budget} == budget | {"roofline_target": 1.0}
    assert spec["gpu_minutes"] == 401
    assert "TIMEOUT_MINUTES=170\n" in (tmp_path / "container.env").read_text()


def test_the_deadline_caps_the_pod_and_defaults_apply(tmp_path, monkeypatch):
    config = manager.read_json_block(PLAYBOOK, "Task configuration")
    inputs = check_inputs(monkeypatch, [TARGET], ranks=1, deadline="2026-12-16T03:00:00Z")

    summary = manager.validate_and_write_specs(config, inputs, ROOT, tmp_path)

    assert (summary["timeout_minutes"], summary["gpu_minutes"]) == (180, 180)
    defaults = {"goal": None, "max_rounds": 0, "roofline_target": 0.0, "gpu_minutes": None, "resume": None}
    assert {name: summary["campaign"][name] for name in defaults} == defaults


@pytest.mark.parametrize(
    ("budget", "attempt", "match"),
    [
        ({"gpu_minutes": 600}, "2", "cannot be re-run"),
        ({"gpu_minutes": 600.0}, "1", "not a positive whole number"),
        ({"roofline_target": 1.01}, "1", "not a number from 0 to 1"),
        ({"gpu_minutes": 298}, "1", "timeout_minutes 149"),
        ({"deadline": "2026-12-16T02:29:00Z"}, "1", "timeout_minutes 149"),
        ({"deadline": "2026-12-15T23:00:00Z"}, "1", "timeout_minutes -60"),
    ],
)
def test_a_budget_too_small_for_a_pod_is_refused(tmp_path, monkeypatch, budget, attempt, match):
    config = manager.read_json_block(PLAYBOOK, "Task configuration")
    inputs = check_inputs(monkeypatch, [TARGET], attempt=attempt, **budget)
    with pytest.raises(manager.CampaignValidationError, match=match):
        manager.validate_and_write_specs(config, inputs, ROOT, tmp_path)
    assert not (tmp_path / "spec.json").exists()


def test_malformed_budget_and_resume_are_refused():
    targets = [
        TARGET | {"resume": {"run_id": 7, "attempt": 1, "index": -1}},
        TARGET
        | {"schema": "b", "start_from": "shepherd/5-a", "resume": {"run_id": 7, "attempt": 1, "index": 0}},
    ]
    payload = {
        "model": "m",
        "slug": "a",
        "targets": targets,
        "goal": 5,
        "deadline": "2026-12-16 04:00",
        "max_rounds": -1,
        "roofline_target": "high",
        "gpu_minutes": 0,
    }
    inputs = {
        "issue": "5",
        "workspace": "w",
        "task": "optimize-and-deliver-kernels",
        "payload": json.dumps(payload),
    }

    _, reasons = manager.parse_campaign_inputs(inputs, {"max": 4})

    assert len(reasons) == 7
    assert "targets[1] start_from and resume cannot both be given" in reasons


def job(name, attempt, completed_at, steps=(), conclusion="success"):
    return {
        "name": name,
        "run_attempt": attempt,
        "status": "completed",
        "conclusion": conclusion,
        "completed_at": completed_at,
        "steps": [
            {
                "name": step,
                "status": "completed",
                "conclusion": result,
                "started_at": start,
                "completed_at": end,
            }
            for step, result, start, end in steps
        ],
    }


def test_gpu_minutes_count_each_attempts_pod_after_it_is_ready(monkeypatch):
    create = ("Create SaFE workload", "success", "2026-12-16T00:00:00Z", "2026-12-16T00:01:00Z")
    jobs = {
        1: [
            job("provision", 1, "2026-12-16T00:01:00Z", [create]),
            job("wait", 1, "2026-12-16T00:10:00Z", conclusion="failure"),
        ],
        2: [
            job("provision", 2, "2026-12-16T01:01:00Z", [create]),
            job(
                "wait",
                2,
                "2026-12-16T01:30:00Z",
                [("Wait for SaFE pod", "success", "x", "2026-12-15T17:30:00.000-08:00")],
            ),
            job("execute", 2, "2026-12-16T02:40:00Z"),
        ],
        3: [job("check", 3, "2026-12-16T03:00:00Z", conclusion="failure")],
    }
    monkeypatch.setattr(
        manager,
        "fetch_paginated_items",
        lambda path, key: (jobs[int(path.split("/")[-2])], len(jobs), True),
    )
    run = {"id": 9, "run_attempt": 3, "status": "completed"}
    pods = {1: {}, 2: {"workload_id": "w", "workspace": "s", "gpus": 2, "timeout_minutes": 300}, 3: {}}

    assert manager.count_gpu_minutes(run, pods) == 8 * 10 + 2 * 70
    assert manager.count_gpu_minutes(run | {"run_attempt": 2, "status": "in_progress"}, {2: pods[2]}) == 600
    assert manager.count_gpu_minutes(run | {"status": "queued"}, {3: {}}) == 8 * 360


def zipped(record):
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as packed:
        packed.writestr("workload.json", json.dumps(record))
    return archive.getvalue()


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        ({}, {"workload_id": "w-1", "workspace": "test"}),
        (
            {"gpus": 2, "timeout_minutes": 200},
            {"workload_id": "w-1", "workspace": "test", "gpus": 2, "timeout_minutes": 200},
        ),
        ({"gpus": 0, "timeout_minutes": 200}, {}),
        ({"gpus": 2}, {}),
    ],
)
def test_workload_records_old_and_new_are_read(monkeypatch, extra, expected):
    record = {"workload_id": "w-1", "workspace": "test", "run_id": "9", "attempt": 1}
    record |= {"workload_name": manager.workload_name(9, 1), **extra}
    monkeypatch.setattr(manager, "download_artifact", lambda artifact, size: zipped(record))
    artifacts = [{"id": 1, "name": "safe-workload-1", "size_in_bytes": 100}]

    assert manager.read_workload_record({"id": 9}, 1, artifacts, ["test"]) == expected
