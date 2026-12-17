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
TARGET = {"schema": "aklr/a/impls/flydsl/a/a.json", "mode": "new", "backend": "flydsl"}
REQUEST = {
    "issue": 5,
    "started": STARTED,
    "goal": "faster",
    "targets": [TARGET | {"slug": "a", "points": None}],
}


spec = importlib.util.spec_from_file_location("campaign_manager", MANAGER)
manager = importlib.util.module_from_spec(spec)
spec.loader.exec_module(manager)


class FrozenTime(datetime):
    @classmethod
    def now(cls, tz=None):
        return datetime(2026, 12, 16, tzinfo=tz)


class LaterTime(datetime):
    @classmethod
    def now(cls, tz=None):
        return datetime(2026, 12, 16, 2, tzinfo=tz)


def write_request(runner, request):
    (runner / "request").mkdir(parents=True, exist_ok=True)
    (runner / "request/request.json").write_text(json.dumps(request))


@pytest.mark.parametrize(
    ("request_file", "since"),
    [
        (REQUEST, STARTED),
        (REQUEST | {"campaigns_per_gpu": 4}, STARTED),
        (REQUEST | {"issue": 6}, "2026-12-13T00:00:00Z"),
        (REQUEST | {"issue": "5"}, "2026-12-13T00:00:00Z"),
        ("not json", "2026-12-13T00:00:00Z"),
        (None, "2026-12-13T00:00:00Z"),
    ],
)
def test_collect_reads_only_the_request_artifact(tmp_path, monkeypatch, request_file, since):
    (tmp_path / "shepherd-wake.json").write_text('{"running":5,"resume":null}')
    out = tmp_path / "results"
    queries = []
    if isinstance(request_file, dict):
        write_request(tmp_path, request_file)
    elif request_file is not None:
        (tmp_path / "request").mkdir()
        (tmp_path / "request/request.json").write_text(request_file)

    def list_campaign_runs(query):
        queries.append(query)
        return [], None

    monkeypatch.setattr(manager, "datetime", FrozenTime)
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    monkeypatch.setattr(manager, "fetch_paginated_items", lambda *args: pytest.fail("read GitHub"))
    monkeypatch.setattr(manager, "list_campaign_runs", list_campaign_runs)
    assert manager.main(["collect-results", "--playbook", str(PLAYBOOK), "--out", str(out)]) == 0
    snapshot = json.loads((out / "progress.json").read_text())
    assert snapshot["request"] == (request_file if since == STARTED else None)
    if since == STARTED:
        assert snapshot["max_targets_per_pod"] == (2 if "campaigns_per_gpu" in request_file else 1)
    assert queries == [{"created": f">={since}"}]


def test_unscoped_collect_writes_no_progress(tmp_path, monkeypatch):
    monkeypatch.setattr(manager, "list_campaign_runs", lambda query: ([], None))
    out = tmp_path / "results"
    assert manager.main(["collect-results", "--playbook", str(PLAYBOOK), "--out", str(out)]) == 0
    assert json.loads((out / "index.json").read_text()) == {"campaigns": {}, "complete": True}
    assert not (out / "progress.json").exists()


def test_shared_pod_must_fit_setup_and_a_full_loop_per_target(tmp_path, monkeypatch):
    config = manager.read_json_block(PLAYBOOK, "Task configuration")
    targets = [TARGET | {"schema": f"aklr/a/impls/flydsl/a/{n}.json"} for n in range(3)]
    inputs = check_inputs(monkeypatch, tmp_path, targets, ranks=1)
    with pytest.raises(manager.CampaignValidationError, match="40 minutes"):
        manager.validate_and_write_specs(config, inputs, ROOT, tmp_path)
    assert not (tmp_path / "0/spec.json").exists()
    inputs["payload"] = json.dumps(json.loads(inputs["payload"]) | {"targets": targets[:2]})
    summary = manager.validate_and_write_specs(config, inputs, ROOT, tmp_path)
    assert [s["max_loop_minutes"] for s in summary["schedule"]] == [87, 87]


class FakeClient:
    def __init__(self, compare_status="ahead", playbook=None):
        self.compare_status, self.playbook, self.paths = compare_status, playbook, []

    def request(self, method, path, accept=None, decode=True):
        self.paths.append(path)
        if path.startswith("/compare/"):
            return {"status": self.compare_status}
        return self.playbook


def check_inputs(monkeypatch, tmp_path, targets, attempt="1", ranks=2, record=None, client=None, **budget):
    monkeypatch.setenv("GITHUB_RUN_ID", "77")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", attempt)
    monkeypatch.setenv("GITHUB_REPOSITORY", "org/repo")
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path / "runner"))
    issue = {"state": "open", "labels": [{"name": "shepherd:running"}]}
    monkeypatch.setattr(manager, "datetime", FrozenTime)
    monkeypatch.setattr(manager, "get_github_json", lambda path: issue)
    monkeypatch.setattr(manager, "run_git", lambda root, *args: "a" * 40)
    monkeypatch.setattr(manager, "campaign_validation_errors", lambda *args: ([], ranks))
    monkeypatch.setattr(manager, "GitHubClient", lambda: client or FakeClient())
    write_request(tmp_path / "runner", REQUEST)
    run = {
        "id": 70,
        "run_attempt": 2,
        "display_title": "campaign #5 a x2",
        "status": "completed",
        "head_sha": "a" * 40,
        "created_at": "2026-12-15T00:00:00Z",
    }
    monkeypatch.setattr(manager.run_on_safe, "fetch_request_run", lambda client, run_id, issue: run)
    monkeypatch.setattr(manager.checkpoint, "find_artifact", lambda *args: {"id": 123})
    pod = {"workload_id": "w-1", "workspace": "test", "run_id": "70", "attempt": 2}
    pod |= {"workload_name": manager.workload_name(70, 2)} | (record or {})
    (tmp_path / "runner/previous-pod").mkdir(parents=True)
    (tmp_path / "runner/previous-pod/workload.json").write_text(json.dumps(pod))
    monkeypatch.setattr(manager, "read_json_block", lambda path, section=None: workspaces(path, section))
    payload = {"model": "claude-opus-5-5", "slug": "a", "targets": targets, **budget}
    return {
        "issue": "5",
        "workspace": "test",
        "task": "optimize-and-deliver-kernels",
        "payload": json.dumps(payload),
    }


READ_JSON_BLOCK = manager.read_json_block


def workspaces(path, section):
    block = READ_JSON_BLOCK(path, section)
    if path == manager.SAFE_CONFIG_PATH:
        block["allowed_workspaces"] = ["test"]
    return block


def test_budget_fields_reach_each_spec_and_cap_the_pod(tmp_path, monkeypatch):
    config = manager.read_json_block(PLAYBOOK, "Task configuration")
    resume = {"run_id": 70, "attempt": 2, "index": 1}
    budget = {"goal": "1.2x", "deadline": "2026-12-16T04:00:00Z", "max_rounds": 6, "roofline_target": 1}
    inputs = check_inputs(monkeypatch, tmp_path, [TARGET | {"resume": resume}], gpu_minutes=401, **budget)

    summary = manager.validate_and_write_specs(config, inputs, ROOT, tmp_path)

    assert (summary["gpus"], summary["timeout_minutes"], summary["gpu_minutes"]) == (2, 200, 400)
    spec = json.loads((tmp_path / "spec.json").read_text())
    assert spec == summary["campaign"]
    assert spec["issue"] == "5" and spec["resume"] == resume and spec["loop_hours"] == 200 / 60
    assert spec["slug"] == "a"
    assert summary["main_sha"] == "a" * 40
    assert {name: spec[name] for name in budget} == budget | {"roofline_target": 1.0}
    assert spec["gpu_minutes"] == 401
    assert "TIMEOUT_MINUTES=170\n" in (tmp_path / "container.env").read_text()


def test_the_deadline_caps_the_pod_and_defaults_apply(tmp_path, monkeypatch):
    config = manager.read_json_block(PLAYBOOK, "Task configuration")
    inputs = check_inputs(monkeypatch, tmp_path, [TARGET], ranks=1, deadline="2026-12-16T03:00:00Z")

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
    inputs = check_inputs(monkeypatch, tmp_path, [TARGET], attempt=attempt, **budget)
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
            job(
                "provision",
                2,
                "2026-12-16T01:01:00Z",
                [create, ("Upload SaFE workload metadata", *create[1:])],
            ),
            job(
                "wait",
                2,
                "2026-12-16T01:30:00Z",
                [("Wait for SaFE pod", "success", "x", "2026-12-15T17:30:00.000-08:00")],
            ),
            job("execute", 2, "2026-12-16T02:40:00Z", [("Run campaigns as UID 65534", *create[1:])]),
        ],
        3: [job("check", 3, "2026-12-16T03:00:00Z", conclusion="failure")],
    }
    run = {"id": 9, "run_attempt": 3, "status": "completed", "display_title": "campaign #5 a"}
    pods = {1: {}, 2: {"workload_id": "w", "workspace": "s", "gpus": 2, "timeout_minutes": 300}, 3: {}}
    requests = []

    def fetch(path, key):
        if key == "artifacts":
            return [], 0, True
        attempt = int(path.split("/")[-2])
        requests.append(attempt)
        return jobs[attempt], len(jobs[attempt]), True

    monkeypatch.setattr(manager, "fetch_paginated_items", fetch)
    monkeypatch.setattr(manager, "read_workload_record", lambda run, attempt, *args: pods[attempt])
    monkeypatch.setattr(manager, "datetime", LaterTime)
    record = manager.collect_run_record(run, None, 1, 1, ["s"])
    assert record["gpu_minutes"] == 8 * 10 + 2 * 70
    requests.clear()
    run.update(run_attempt=2, status="in_progress")
    record = manager.collect_run_record(run, None, 1, 1, ["s"])
    assert record["gpu_minutes"] == 8 * 10 + 2 * 30
    assert record["status"] == "in_progress"
    assert requests == [1, 2]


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
        (
            {"gpus": 2, "timeout_minutes": 200, "main_sha": "b" * 40},
            {
                "workload_id": "w-1",
                "workspace": "test",
                "gpus": 2,
                "timeout_minutes": 200,
                "main_sha": "b" * 40,
            },
        ),
        ({"gpus": 2, "timeout_minutes": 200, "main_sha": "main"}, {}),
    ],
)
def test_workload_records_old_and_new_are_read(monkeypatch, extra, expected):
    record = {"workload_id": "w-1", "workspace": "test", "run_id": "9", "attempt": 1}
    record |= {"workload_name": manager.workload_name(9, 1), **extra}
    monkeypatch.setattr(manager, "download_artifact", lambda artifact, size: zipped(record))
    artifacts = [{"id": 1, "name": "safe-workload-1", "size_in_bytes": 100}]

    assert manager.read_workload_record({"id": 9}, 1, artifacts, ["test"]) == expected


@pytest.mark.parametrize("resuming", [False, True])
def test_every_pod_pins_the_dashboard_baseline_and_hyperloom(tmp_path, monkeypatch, resuming):
    config = manager.read_json_block(PLAYBOOK, "Task configuration")
    resume = {"run_id": 70, "attempt": 2, "index": 1}
    original = PLAYBOOK.read_text().replace(config["runtime"]["hyperloom_sha"], "c" * 40).encode()
    client = FakeClient(playbook=original)
    target = TARGET | {"resume": resume} if resuming else TARGET
    inputs = check_inputs(monkeypatch, tmp_path, [target], record={"main_sha": "b" * 40}, client=client)
    write_request(tmp_path / "runner", REQUEST | {"baseline_sha": "b" * 40})
    checked = []
    monkeypatch.setattr(
        manager, "campaign_validation_errors", lambda *args: checked.append(args[-1]) or ([], 1)
    )

    summary = manager.validate_and_write_specs(config, inputs, ROOT, tmp_path)

    assert summary["main_sha"] == "b" * 40 and checked == ["b" * 40]
    assert client.paths[0] == f"/compare/{'b' * 40}...{'a' * 40}"
    env = (tmp_path / "container.env").read_text()
    assert f"MAIN_SHA={'b' * 40}\n" in env and f"HYPERLOOM_SHA={'c' * 40}\n" in env


@pytest.mark.parametrize(
    ("targets", "record", "client", "match"),
    [
        (2, {}, FakeClient(), "only target"),
        (1, {"main_sha": "b" * 40}, FakeClient("diverged"), "not in the history of main"),
        (1, {"main_sha": "b" * 40}, FakeClient(playbook=b"# no config"), "names no Hyperloom commit"),
        (1, {"run_id": "71"}, FakeClient(), "is not the pod record"),
    ],
)
def test_unsafe_resumes_are_refused(tmp_path, monkeypatch, targets, record, client, match):
    config = manager.read_json_block(PLAYBOOK, "Task configuration")
    resume = {"run_id": 70, "attempt": 2, "index": 0}
    items = [TARGET | {"resume": resume}, TARGET | {"schema": "aklr/b/impls/b.json"}][:targets]
    inputs = check_inputs(monkeypatch, tmp_path, items, record=record, client=client)
    with pytest.raises(manager.CampaignValidationError, match=match):
        manager.validate_and_write_specs(config, inputs, ROOT, tmp_path)


def test_resume_must_be_of_the_current_budget(tmp_path, monkeypatch):
    config = manager.read_json_block(PLAYBOOK, "Task configuration")
    inputs = check_inputs(
        monkeypatch, tmp_path, [TARGET | {"resume": {"run_id": 70, "attempt": 2, "index": 0}}]
    )
    write_request(tmp_path / "runner", REQUEST | {"started": "2026-12-15T00:00:01Z"})
    with pytest.raises(manager.CampaignValidationError, match="current budget"):
        manager.validate_and_write_specs(config, inputs, ROOT, tmp_path)


@pytest.mark.parametrize("request_file", [None, REQUEST | {"issue": 6}])
def test_a_dispatch_needs_its_issues_request(tmp_path, monkeypatch, request_file):
    config = manager.read_json_block(PLAYBOOK, "Task configuration")
    inputs = check_inputs(monkeypatch, tmp_path, [TARGET], ranks=1)
    (tmp_path / "runner/request/request.json").unlink()
    if request_file is not None:
        write_request(tmp_path / "runner", request_file)
    with pytest.raises(manager.CampaignValidationError, match="no request"):
        manager.validate_and_write_specs(config, inputs, ROOT, tmp_path)
    assert not (tmp_path / "spec.json").exists()


@pytest.mark.parametrize(
    ("run_id", "refused"), [(None, False), ("", False), ("123", False), ("x1", True), (1, True)]
)
def test_request_run_id_is_an_optional_run_id(run_id, refused):
    payload = {"model": "m", "slug": "a", "targets": [TARGET]}
    inputs = {
        "issue": "5",
        "workspace": "w",
        "task": "optimize-and-deliver-kernels",
        "payload": json.dumps(payload),
    }
    if run_id is not None:
        inputs["request_run_id"] = run_id

    _, reasons = manager.parse_campaign_inputs(inputs, {"max": 4})

    assert bool(reasons) == refused


@pytest.mark.parametrize("expired", [False, True])
def test_run_records_report_checkpoint_and_main(tmp_path, monkeypatch, expired):
    artifacts = [{"id": 1, "name": "campaign-checkpoint-1", "expired": expired}]
    monkeypatch.setattr(manager, "fetch_paginated_items", lambda path, key: (artifacts, 1, True))
    monkeypatch.setattr(manager, "read_workload_record", lambda *args: {"main_sha": "b" * 40})
    run = {"id": 9, "run_attempt": 1, "status": "completed", "display_title": "campaign #5 a"}

    record = manager.collect_run_record(run, tmp_path, 1, 1, ["test"], harvest=False)

    assert (record["checkpoint"], record["main_sha"]) == (not expired, "b" * 40)
