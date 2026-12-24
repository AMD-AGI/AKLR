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
        expected = [150, 265] if "campaigns_per_gpu" in request_file else [150]
        assert snapshot["min_minutes_by_count"] == expected
        assert snapshot["max_targets_per_pod"] == len(expected)
    assert queries == [{"created": f">={since}"}]


@pytest.mark.parametrize(
    ("request_fields", "remaining_gpu_minutes", "expected"),
    [
        ({}, None, 1),
        ({"campaigns_per_gpu": 12}, None, 2),
        ({"campaigns_per_gpu": 12, "deadline": "2026-12-16T04:24:00Z"}, None, 1),
        ({"campaigns_per_gpu": 12, "deadline": "2026-12-16T04:25:00Z"}, None, 2),
        ({"campaigns_per_gpu": 12}, 8 * 264, 1),
        ({"campaigns_per_gpu": 12}, 8 * 265, 2),
        (
            {
                "campaigns_per_gpu": 12,
                "targets": [REQUEST["targets"][0] | {"gpus": 8}, TARGET | {"slug": "b"}],
            },
            265,
            2,
        ),
        ({"campaigns_per_gpu": 10**9}, None, 2),
    ],
)
def test_targets_share_a_pod_only_when_allowed_and_each_gets_a_loop(
    monkeypatch, request_fields, remaining_gpu_minutes, expected
):
    monkeypatch.setattr(manager, "read_json_block", lambda path, section=None: workspaces(path, section))
    request = REQUEST | {"targets": [REQUEST["targets"][0] | {"gpus": 8}]} | request_fields

    count = manager.max_targets_per_pod(request, remaining_gpu_minutes, FrozenTime.now(manager.timezone.utc))

    assert count == expected


def test_collect_reuses_only_complete_unchanged_attempts(tmp_path, monkeypatch):
    write_request(tmp_path, REQUEST)
    (tmp_path / "shepherd-wake.json").write_text('{"running":5,"resume":null}')
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    run = {
        "id": 77,
        "display_title": "campaign #5 a",
        "created_at": STARTED,
        "updated_at": STARTED,
        "status": "completed",
        "conclusion": "success",
        "run_attempt": 1,
    }
    monkeypatch.setattr(manager, "list_campaign_runs", lambda query: ([run], None))
    reads = []

    def fetch(path, key):
        if key == "jobs":
            return [], 0, True
        reads.append(run["run_attempt"])
        artifacts = [
            {"id": i, "name": f"campaign{suffix}-{run['run_attempt']}", "size_in_bytes": 500}
            for i, suffix in enumerate(("-input", ""), 1)
        ]
        return artifacts, 2, True

    def download(artifact, size):
        if artifact == 1:
            return zipped_files({"spec.json": spec(TARGET["schema"])})
        return zipped_files({"result.json": str(run["run_attempt"])})

    monkeypatch.setattr(manager, "fetch_paginated_items", fetch)
    monkeypatch.setattr(manager, "download_artifact", download)
    out = tmp_path / "results"
    for step, attempt in enumerate((1, 1, 2)):
        run["run_attempt"] = attempt
        assert manager.main(["collect-results", "--playbook", str(PLAYBOOK), "--out", str(out)]) == 0
        assert (out / "77/result.json").read_text() == str(attempt)
        previous = tmp_path / "previous-progress"
        if previous.exists():
            previous.rename(tmp_path / f"used-{step}")
        out.rename(previous)

    assert reads == [1, 2]


@pytest.mark.parametrize("expired", [False, True])
def test_collect_adopts_legacy_limits_and_order_from_checked_inputs(tmp_path, monkeypatch, expired):
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    monkeypatch.setenv("LEGACY_SINCE", STARTED)
    (tmp_path / "shepherd-wake.json").write_text('{"running":5,"resume":null}')
    gate = {
        "targets": [{"schema": TARGET["schema"], "points": [{"m": m}]} for m in (8, 64)],
        "budget": {"campaigns": 2, "loop_hours": 4, "campaigns_per_gpu": 1},
    }
    page = f"# Request #5\n\n> Gain 10%\n\n## Gate\n\n```json\n{json.dumps(gate)}\n```\n"
    monkeypatch.setattr(manager, "GitHubClient", lambda: FakeClient(playbook=page.encode()))
    runs = [
        {
            "id": n,
            "display_title": f"campaign #5 {slug} x1",
            "head_sha": "a" * 40,
            "run_attempt": 1,
            "created_at": STARTED,
            "status": "completed",
            "conclusion": "failure",
        }
        for n, slug in [(64, "large"), (8, "small")]
    ]
    monkeypatch.setattr(manager, "list_campaign_runs", lambda query: (runs, None))

    checked = []

    def fetch(path, key):
        if key == "jobs":
            return [], 0, True
        run = int(path.split("/")[3])
        checked.append(run)
        if expired and run == 8:
            return [], 0, True
        return [{"id": run, "name": "campaign-input-1", "size_in_bytes": 100}], 1, True

    monkeypatch.setattr(manager, "fetch_paginated_items", fetch)
    monkeypatch.setattr(
        manager,
        "download_artifact",
        lambda n, size: zipped_files(
            {"spec.json": spec(TARGET["schema"], [{"m": n}]), "container.env": "POD_GPUS=1\n"}
        ),
    )
    out = tmp_path / "results"
    manager.main(["collect-results", "--playbook", str(PLAYBOOK), "--out", str(out)])
    snapshot = json.loads((out / "progress.json").read_text())
    accepted = snapshot["request"]
    assert sorted(checked) == [8, 64]
    if expired:
        assert accepted is None and not manager.progress.launchable(snapshot)
        assert not json.loads((out / "index.json").read_text())["complete"]
        return
    assert accepted["started"] == STARTED and accepted["baseline_sha"] == "a" * 40
    assert accepted["goal"] == "Gain 10%" and accepted["loop_hours"] == 4
    assert accepted["targets"] == [row | {"gpus": 1} for row in SAME_SCHEMA]
    assert snapshot["legacy_slots"] == 0 and snapshot["launchable"] == []


def test_unscoped_collect_writes_no_progress(tmp_path, monkeypatch):
    monkeypatch.setattr(manager, "list_campaign_runs", lambda query: ([], None))
    out = tmp_path / "results"
    assert manager.main(["collect-results", "--playbook", str(PLAYBOOK), "--out", str(out)]) == 0
    assert json.loads((out / "index.json").read_text()) == {"campaigns": {}, "complete": True}
    assert not (out / "progress.json").exists()


def test_shared_pod_must_fit_setup_and_a_full_loop_per_target(tmp_path, monkeypatch):
    config = manager.read_json_block(PLAYBOOK, "Task configuration")
    targets = [TARGET | {"schema": f"aklr/a/impls/flydsl/a/{n}.json"} for n in range(3)]
    inputs = check_inputs(monkeypatch, tmp_path, targets, ranks=1, campaigns_per_gpu=3)
    with pytest.raises(manager.CampaignValidationError, match="360.*380"):
        manager.validate_and_write_specs(config, inputs, ROOT, tmp_path)
    assert not (tmp_path / "0/spec.json").exists()
    inputs["payload"] = json.dumps(json.loads(inputs["payload"]) | {"targets": ["t0", "t1"]})
    summary = manager.validate_and_write_specs(config, inputs, ROOT, tmp_path)
    assert summary["minimum_minutes"] == 265
    assert [item["slug"] for item in summary["campaigns"]] == ["t0", "t1"]


class FakeClient:
    def __init__(self, compare_status="ahead", playbook=None):
        self.compare_status, self.playbook, self.paths = compare_status, playbook, []

    def request(self, method, path, accept=None, decode=True):
        self.paths.append(path)
        if path.startswith("/compare/"):
            return {"status": self.compare_status}
        return self.playbook


def accepted_request(targets, **fields):
    rows = [
        {"slug": f"t{n}", "schema": target["schema"], "points": target.get("points"), "mode": target["mode"]}
        | {"backend": target["backend"]}
        for n, target in enumerate(targets)
    ]
    return REQUEST | {"targets": rows} | fields


def check_inputs(
    monkeypatch,
    tmp_path,
    targets,
    attempt="1",
    ranks=2,
    record=None,
    client=None,
    campaigns_per_gpu=1,
    **budget,
):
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
    gpu_minutes = budget.pop("gpu_minutes", None)
    request = accepted_request(targets, campaigns_per_gpu=campaigns_per_gpu, **budget)
    if gpu_minutes is not None:
        request["gpu_minutes"] = 10000
    write_request(tmp_path / "runner", request)
    run = {
        "id": 70,
        "run_attempt": 2,
        "display_title": "campaign #5 a x2",
        "status": "completed",
        "head_sha": "a" * 40,
        "created_at": "2026-12-15T00:00:00Z",
    }
    monkeypatch.setattr(manager.run_on_safe, "fetch_request_run", lambda client, run_id, issue: run)
    monkeypatch.setattr(manager.checkpoint, "check_saved", lambda *args: None)
    pod = {"workload_id": "w-1", "workspace": "test", "run_id": "70", "attempt": 2}
    pod |= {"workload_name": manager.workload_name(70, 2)} | (record or {})
    (tmp_path / "runner/previous-pod").mkdir(parents=True)
    (tmp_path / "runner/previous-pod/workload.json").write_text(json.dumps(pod))
    monkeypatch.setattr(manager, "read_json_block", lambda path, section=None: workspaces(path, section))
    payload = {"targets": [row["slug"] for row in request["targets"]]}
    if "resume" in targets[0]:
        payload["resume"] = targets[0]["resume"]
    if gpu_minutes is not None:
        payload["gpu_minutes"] = gpu_minutes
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
    assert spec["slug"] == "t0"
    assert summary["main_sha"] == "a" * 40
    assert {name: spec[name] for name in budget} == budget | {"roofline_target": 1.0}
    assert spec["gpu_minutes"] == 401
    assert "TIMEOUT_MINUTES=170\n" in (tmp_path / "container.env").read_text()


def test_the_deadline_caps_the_pod_and_defaults_apply(tmp_path, monkeypatch):
    config = manager.read_json_block(PLAYBOOK, "Task configuration")
    inputs = check_inputs(monkeypatch, tmp_path, [TARGET], ranks=1, deadline="2026-12-16T03:00:00Z")

    summary = manager.validate_and_write_specs(config, inputs, ROOT, tmp_path)

    assert (summary["timeout_minutes"], summary["gpu_minutes"]) == (180, 180)
    defaults = {
        "goal": REQUEST["goal"],
        "max_rounds": 0,
        "roofline_target": 0.0,
        "gpu_minutes": None,
        "resume": None,
    }
    assert {name: summary["campaign"][name] for name in defaults} == defaults


@pytest.mark.parametrize(
    ("budget", "attempt", "match"),
    [
        ({"gpu_minutes": 600}, "2", "cannot be re-run"),
        ({"gpu_minutes": 600.0}, "1", "not a positive whole number"),
        ({"gpu_minutes": 288}, "1", "timeout_minutes 144"),
        ({"deadline": "2026-12-16T02:24:00Z"}, "1", "timeout_minutes 144"),
        ({"deadline": "2026-12-15T23:00:00Z"}, "1", "timeout_minutes -60"),
    ],
)
def test_a_budget_too_small_for_a_pod_is_refused(tmp_path, monkeypatch, budget, attempt, match):
    config = manager.read_json_block(PLAYBOOK, "Task configuration")
    inputs = check_inputs(monkeypatch, tmp_path, [TARGET], attempt=attempt, **budget)
    with pytest.raises(manager.CampaignValidationError, match=match):
        manager.validate_and_write_specs(config, inputs, ROOT, tmp_path)
    assert not (tmp_path / "spec.json").exists()


@pytest.mark.parametrize(
    "payload",
    [
        {"targets": [TARGET], "slug": "a", "model": "m"},
        {"targets": ["a"], "resume": {"run_id": 7, "attempt": 1, "index": -1}},
        {"targets": ["a"], "start_from": "shepherd/5-a"},
        {"targets": ["a"], "max_rounds": 5},
    ],
)
def test_dispatch_cannot_override_accepted_parameters(payload):
    inputs = {"issue": "5", "workspace": "w", "task": manager.TASK_ID, "payload": json.dumps(payload)}
    _, reasons = manager.parse_campaign_inputs(inputs, REQUEST)
    assert reasons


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


@pytest.mark.parametrize(
    ("name", "steps", "expected"),
    [
        ("check", [], 1),
        ("execute", [("Check the attempt's campaign", "failure")], 1),
        ("execute", [("Create SaFE workload", "skipped")], 1),
        ("execute", [("Create SaFE workload", "success")], 2),
        ("execute", [("Create SaFE workload", "failure")], 2),
        ("execute", [], 2),
    ],
)
def test_only_a_proven_pre_launch_rejection_preserves_the_previous_attempt(
    monkeypatch, name, steps, expected
):
    run = {"id": 77, "status": "completed", "run_attempt": 2, "conclusion": "failure"}
    jobs = [job(name, 2, STARTED, [(step, result, STARTED, STARTED) for step, result in steps], "failure")]
    jobs.append(job("cleanup", 2, STARTED))
    monkeypatch.setattr(manager, "fetch_paginated_items", lambda path, key: (jobs, len(jobs), True))
    monkeypatch.setattr(manager, "get_github_json", lambda path: run | {"run_attempt": 1})

    assert manager.campaign_attempt(run)["run_attempt"] == expected


def test_gpu_minutes_count_each_attempts_pod_after_it_is_ready(monkeypatch):
    create = ("Create SaFE workload", "success", "2026-12-16T00:00:00Z", "2026-12-16T00:01:00Z")
    jobs = {
        1: [
            job("provision", 1, "2026-12-16T00:01:00Z", [create]),
            job("wait", 1, "2026-12-16T00:10:00Z", conclusion="failure"),
            job(
                "cleanup", 1, STARTED, [("Delete SaFE workload", "success", STARTED, "2026-12-16T00:10:00Z")]
            ),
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
            job(
                "cleanup", 2, STARTED, [("Delete SaFE workload", "success", STARTED, "2026-12-16T02:40:00Z")]
            ),
        ],
        3: [job("check", 3, "2026-12-16T03:00:00Z", conclusion="failure")],
    }
    run = {"id": 9, "run_attempt": 3, "status": "completed", "display_title": "campaign #5 a"}
    pods = {
        1: {},
        2: {
            "workload_id": "w",
            "workspace": "s",
            "gpus": 2,
            "timeout_minutes": 300,
            "allocated_at": "2026-12-15T17:30:00.000-08:00",
        },
        3: {},
    }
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
    record = manager.collect_run_record(run, None, 1, ["s"], None)
    assert record["gpu_minutes"] == 8 * 10 + 2 * 70
    requests.clear()
    jobs[2].pop()
    run.update(run_attempt=2, status="in_progress")
    record = manager.collect_run_record(run, None, 1, ["s"], None)
    assert record["gpu_minutes"] == 8 * 10 + 2 * 30
    assert record["status"] == "in_progress"
    assert requests == [1, 2]


def test_gpu_minutes_count_a_pod_created_and_awaited_in_the_execute_job(monkeypatch):
    steps = [
        ("Create SaFE workload", "success", "2026-12-16T00:00:00Z", "2026-12-16T00:01:00Z"),
        ("Wait for SaFE pod", "success", "2026-12-16T00:01:00Z", "2026-12-16T00:30:00Z"),
    ]
    jobs = [job("check", 1, "2026-12-16T00:00:00Z"), job("execute", 1, "2026-12-16T01:30:00Z", steps)]
    jobs[1] |= {"status": "in_progress", "conclusion": None}
    run = {"id": 9, "run_attempt": 1, "status": "in_progress", "display_title": "campaign #5 a"}
    pod = {"workload_id": "w", "workspace": "s", "gpus": 8, "timeout_minutes": 300}
    monkeypatch.setattr(
        manager,
        "fetch_paginated_items",
        lambda path, key: ([], 0, True) if key == "artifacts" else (jobs, 2, True),
    )
    monkeypatch.setattr(manager, "read_workload_record", lambda *args: pod)
    monkeypatch.setattr(manager, "datetime", LaterTime)

    record = manager.collect_run_record(run, None, 1, ["s"], None)

    assert (record["status"], record["gpu_minutes"], record["reserved_gpu_minutes"]) == (
        "in_progress",
        8 * 90,
        2400,
    )


@pytest.mark.parametrize(
    ("phases", "active"),
    [
        ([], None),
        (["1-0-running"], {"slug": "a", "phase": "running"}),
        (["1-0-validating", "1-0-running"], {"slug": "a", "phase": "validating"}),
        (["1-0-validating", "1-1-preparing"], {"slug": "b", "phase": "preparing"}),
        (["2-1-validating", "1-2-running", "1-1-running"], {"slug": "b", "phase": "running"}),
    ],
)
def test_only_the_current_campaign_has_a_live_phase(monkeypatch, phases, active):
    ready = ("Wait for SaFE pod", "success", STARTED, STARTED)
    running = job("execute", 1, None, [ready])
    running["steps"].append({"name": "Run campaigns as UID 65534", "status": "in_progress"})
    monkeypatch.setattr(manager, "fetch_paginated_items", lambda path, key: ([running], 1, True))
    artifacts = [{"name": "campaign-phase-" + phase} for phase in phases]
    pods = {1: {"workload_id": "w"}}
    manager.pod_usage({"id": 9, "status": "in_progress"}, pods, ["a", "b"], artifacts)
    assert pods[1].get("active_target") == active


@pytest.mark.parametrize(
    ("primary", "fallback", "minutes", "release"),
    [
        ("failure", "success", 65, "success"),
        ("success", "success", 60, "success"),
        ("success", "failure", 60, "success"),
        ("failure", "failure", 300, "failure"),
    ],
)
def test_cleanup_retry_uses_the_first_confirmed_release(monkeypatch, primary, fallback, minutes, release):
    ready = "2026-12-16T00:30:00Z"
    first, retry = "2026-12-16T01:30:00Z", "2026-12-16T01:35:00Z"
    steps = [("Wait for SaFE pod", "success", ready, ready), ("Delete SaFE workload", primary, first, first)]
    jobs = [
        job("cleanup", 1, retry, [("Delete SaFE workload", fallback, retry, retry)]),
        job("execute", 1, first, steps),
    ]
    monkeypatch.setattr(manager, "fetch_paginated_items", lambda path, key: (jobs, 2, True))
    pods = {1: {"gpus": 2, "timeout_minutes": 300}}
    assert manager.pod_usage({"id": 9, "status": "completed"}, pods, ["a"]) == 2 * minutes
    assert pods[1]["release"] == release


@pytest.mark.parametrize("wait", ["failure", "success"])
def test_metering_starts_at_safe_allocation_even_before_ssh(tmp_path, monkeypatch, wait):
    ready, end = "2026-12-16T00:30:00Z", "2026-12-16T01:30:00Z"
    jobs = [
        job(
            "execute",
            1,
            end,
            [
                ("Create SaFE workload", "success", STARTED, STARTED),
                ("Wait for SaFE pod", wait, STARTED, ready),
                ("Delete SaFE workload", "success", end, end),
            ],
        )
    ]
    pod = dict(
        workload_id="w",
        workspace="test",
        run_id="9",
        attempt=1,
        workload_name="shepherd-9-1",
        gpus=2,
        timeout_minutes=300,
    )
    archives = {
        1: zipped(pod),
        2: zipped_files(
            {"allocation.json": json.dumps({"workload_id": "w", "start": "2026-12-16T00:20:00"})}
        ),
    }
    artifacts = [
        {"id": i, "name": f"safe-{kind}-1", "size_in_bytes": len(archives[i])}
        for i, kind in enumerate(("workload", "allocation"), 1)
    ]
    monkeypatch.setattr(
        manager,
        "fetch_paginated_items",
        lambda path, key: (artifacts, 2, True) if key == "artifacts" else (jobs, 1, True),
    )
    monkeypatch.setattr(manager, "download_artifact", lambda n, size: archives[n])
    run = {"id": 9, "status": "completed", "display_title": "campaign #5 a"}
    assert manager.collect_run_record(run, tmp_path, 1, ["test"], None)["gpu_minutes"] == 2 * 70


@pytest.mark.parametrize(
    ("created", "recorded", "cleanup", "charged"),
    [
        ("success", True, "failure", 1200),
        ("success", True, None, 1200),
        ("success", False, "failure", 8 * 360),
        ("cancelled", False, None, 8 * 360),
        ("success", True, "success", 0),
        ("skipped", False, "failure", 0),
    ],
)
def test_wait_failure_keeps_unreleased_gpu_reservations(monkeypatch, created, recorded, cleanup, charged):
    steps = [
        ("Create SaFE workload", created, STARTED, STARTED),
        ("Wait for SaFE pod", "failure", STARTED, STARTED),
    ]
    jobs = [job("execute", 1, STARTED, steps, "failure")]
    if cleanup:
        jobs.append(job("cleanup", 1, STARTED, [("Delete SaFE workload", cleanup, STARTED, STARTED)]))
    monkeypatch.setattr(manager, "fetch_paginated_items", lambda path, key: (jobs, len(jobs), True))
    pod = {"workload_id": "w", "gpus": 8, "timeout_minutes": 150} if recorded else {}
    used = manager.pod_usage({"id": 9, "status": "completed"}, {1: pod}, ["a"])
    assert used == charged
    record = {"issue": "5", "created": STARTED, "slugs": ["a"], "status": "completed", "gpu_minutes": used}
    index = {"complete": True, "campaigns": {"9": record | {"failed": "wait"}}}
    snapshot = manager.progress.calculate(REQUEST | {"gpu_minutes": 1200}, index, "5", FrozenTime.now())
    assert snapshot["remaining_gpu_minutes"] == (0 if charged else 1200)


def test_charged_pod_with_skipped_execution_preserves_checkpoint(monkeypatch):
    steps = [
        ("Wait for SaFE pod", "failure", STARTED, STARTED),
        ("Run campaigns as UID 65534", "skipped", STARTED, STARTED),
    ]
    jobs = [job("execute", 1, STARTED, steps, "failure")]
    monkeypatch.setattr(manager, "fetch_paginated_items", lambda *args: (jobs, 1, True))
    pods = {1: {"workload_id": "w", "gpus": 1, "timeout_minutes": 150}}
    used = manager.pod_usage({"id": 2, "status": "completed"}, pods, ["a"])
    assert used == 150
    common = dict(issue="5", created=STARTED, slugs=["a"], status="completed", attempt=1)
    runs = {
        "1": dict(common, workload_id="old", checkpoint_indices=[0], gpu_minutes=10),
        "2": dict(common, **pods[1], conclusion="failure", gpu_minutes=used, failed="wait"),
    }
    snapshot = manager.progress.calculate(REQUEST, dict(complete=True, campaigns=runs), "5", FrozenTime.now())
    assert snapshot["resume"]["a"]["run_id"] == 1 and manager.progress.launchable(snapshot) == ["a"]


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
@pytest.mark.parametrize("legacy", [False, True])
def test_every_pod_uses_the_engine_from_the_pinned_baseline(tmp_path, monkeypatch, resuming, legacy):
    config = manager.read_json_block(PLAYBOOK, "Task configuration")
    resume = {"run_id": 70, "attempt": 2, "index": 1}
    runtime = {"hyperloom_sha": "c" * 40} if legacy else {}
    original = "## Task configuration\n\n```json\n" + json.dumps({"runtime": runtime}) + "\n```\n"
    client = FakeClient(playbook=original.encode())
    target = TARGET | {"resume": resume} if resuming else TARGET
    inputs = check_inputs(monkeypatch, tmp_path, [target], record={"main_sha": "b" * 40}, client=client)
    write_request(tmp_path / "runner", accepted_request([target], baseline_sha="b" * 40))
    checked = []
    monkeypatch.setattr(
        manager, "campaign_validation_errors", lambda *args: checked.append(args[-1]) or ([], 1)
    )

    summary = manager.validate_and_write_specs(config, inputs, ROOT, tmp_path)

    assert summary["main_sha"] == "b" * 40 and checked == ["b" * 40]
    assert client.paths[0] == f"/compare/{'b' * 40}...{'a' * 40}"
    env = (tmp_path / "container.env").read_text()
    assert f"MAIN_SHA={'b' * 40}\n" in env
    assert dict(line.split("=", 1) for line in env.splitlines()).get("HYPERLOOM_SHA") == runtime.get(
        "hyperloom_sha"
    )


@pytest.mark.parametrize(
    ("targets", "record", "client", "match"),
    [
        (2, {}, FakeClient(), "only target"),
        (1, {"main_sha": "b" * 40}, FakeClient("diverged"), "not in the history of main"),
        (1, {"main_sha": "b" * 40}, FakeClient(playbook=b"# no config"), "invalid runtime"),
        (1, {"run_id": "71"}, FakeClient(), "is not the pod record"),
    ],
)
def test_unsafe_resumes_are_refused(tmp_path, monkeypatch, targets, record, client, match):
    config = manager.read_json_block(PLAYBOOK, "Task configuration")
    resume = {"run_id": 70, "attempt": 2, "index": 0}
    items = [TARGET | {"resume": resume}, TARGET | {"schema": "aklr/b/impls/b.json"}][:targets]
    inputs = check_inputs(monkeypatch, tmp_path, items, record=record, client=client, campaigns_per_gpu=2)
    with pytest.raises(manager.CampaignValidationError, match=match):
        manager.validate_and_write_specs(config, inputs, ROOT, tmp_path)


@pytest.mark.parametrize(
    ("targets", "request_fields", "ranks", "match"),
    [
        ([TARGET], {"gpus": 8}, 2, "runs on 2 GPUs, not the declared 8"),
        ([TARGET, TARGET | {"schema": "aklr/b/impls/b.json"}], {}, 2, "campaigns_per_gpu allows 1"),
    ],
)
def test_a_target_must_be_the_accepted_requests_on_its_declared_gpus(
    tmp_path, monkeypatch, targets, request_fields, ranks, match
):
    config = manager.read_json_block(PLAYBOOK, "Task configuration")
    inputs = check_inputs(monkeypatch, tmp_path, targets, ranks=ranks)
    request = accepted_request([TARGET, TARGET | {"schema": "aklr/b/impls/b.json"}][: len(targets)])
    request["targets"][0] |= request_fields
    write_request(tmp_path / "runner", request)
    with pytest.raises(manager.CampaignValidationError, match=match):
        manager.validate_and_write_specs(config, inputs, ROOT, tmp_path)


def test_a_target_on_its_declared_gpus_is_checked(tmp_path, monkeypatch):
    config = manager.read_json_block(PLAYBOOK, "Task configuration")
    inputs = check_inputs(monkeypatch, tmp_path, [TARGET | {"gpus": 2}], ranks=2)
    request = accepted_request([TARGET])
    request["targets"][0]["gpus"] = 2
    write_request(tmp_path / "runner", request)

    assert manager.validate_and_write_specs(config, inputs, ROOT, tmp_path)["gpus"] == 2


def test_resume_must_be_of_the_current_budget(tmp_path, monkeypatch):
    config = manager.read_json_block(PLAYBOOK, "Task configuration")
    inputs = check_inputs(
        monkeypatch, tmp_path, [TARGET | {"resume": {"run_id": 70, "attempt": 2, "index": 0}}]
    )
    write_request(tmp_path / "runner", accepted_request([TARGET], started="2026-12-15T00:00:01Z"))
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
    payload = {"model": "m", "targets": ["a"]}
    inputs = {
        "issue": "5",
        "workspace": "w",
        "task": "optimize-and-deliver-kernels",
        "payload": json.dumps(payload),
    }
    if run_id is not None:
        inputs["request_run_id"] = run_id

    _, reasons = manager.parse_campaign_inputs(inputs, REQUEST)

    assert bool(reasons) == refused


def zipped_files(files):
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as packed:
        for name, data in files.items():
            packed.writestr(name, data)
    return archive.getvalue()


def spec(schema, points=None, gpu_minutes=None):
    return json.dumps(
        {"issue": "5", "target": {"schema": schema, "points": points}, "gpu_minutes": gpu_minutes} | MODE
    )


MODE = {"mode": "new", "backend": "flydsl"}
SAME_SCHEMA = [
    {"slug": "small", "schema": TARGET["schema"], "points": [{"m": 8}], **MODE},
    {"slug": "large", "schema": TARGET["schema"], "points": [{"m": 64}], **MODE},
]


@pytest.mark.parametrize(
    ("inputs", "listing", "expected"),
    [
        (
            {
                "0/spec.json": spec(TARGET["schema"], [{"m": 64}], 900),
                "1/spec.json": spec(TARGET["schema"], [{"m": 8}], 900),
            }
            | {"container.env": "POD_GPUS=1\n"},
            "[1]",
            (["large", "small"], [1], 900),
        ),
        ({"spec.json": spec(TARGET["schema"], [{"m": 8}])}, None, (["small"], [], None)),
        ({"spec.json": spec(TARGET["schema"], [{"m": 8}])}, "[1]", (["small"], [], None)),
        ({"spec.json": spec(TARGET["schema"], [{"m": 16}])}, "[0]", (None, [0], None)),
        (
            {
                "0/spec.json": spec(TARGET["schema"], [{"m": 8}]),
                "1/spec.json": spec(TARGET["schema"], [{"m": 8}]),
            },
            "[0]",
            (None, [0], None),
        ),
        (None, "[0, 3]", (None, [0, 3], None)),
        (None, "[3, 0]", (None, [], None)),
    ],
)
def test_run_records_recover_ordered_slugs_and_saved_checkpoints(
    tmp_path, monkeypatch, inputs, listing, expected
):
    """A listing counts only beside the sealed checkpoints it lists."""
    artifacts = [{"id": 1, "name": "campaign-checkpoint-1", "size_in_bytes": 10}]
    archives = {}
    if inputs is not None:
        artifacts.append({"id": 2, "name": "campaign-input-1", "size_in_bytes": 100})
        archives[2] = zipped_files(inputs)
    if listing is not None:
        artifacts.append({"id": 3, "name": "campaign-checkpoints-1", "size_in_bytes": 100})
        archives[3] = zipped_files({"checkpoints.json": listing})
    monkeypatch.setattr(manager, "fetch_paginated_items", lambda path, key: (artifacts, len(artifacts), True))
    monkeypatch.setattr(manager, "download_artifact", lambda artifact, size: archives[artifact])
    monkeypatch.setattr(manager, "read_workload_record", lambda *args: {})
    run = {"id": 9, "run_attempt": 1, "status": "completed", "display_title": "campaign #5 small"}

    record = manager.collect_run_record(run, tmp_path, 1, ["test"], SAME_SCHEMA, harvest=False)

    assert (record["slugs"], record["checkpoint_indices"], record["reserved_gpu_minutes"]) == expected


@pytest.mark.parametrize(
    ("title", "sealed", "expected"),
    [
        ("campaign #5 a x1", True, [0]),
        ("campaign #5 a x1", False, []),
        ("campaign #5 a x2", True, []),
        ("campaign #5 a", True, []),
    ],
)
def test_a_legacy_checkpoint_counts_only_for_a_single_target_run(
    tmp_path, monkeypatch, title, sealed, expected
):
    artifacts = [{"id": 1, "name": "campaign-checkpoint-1", "expired": not sealed}]
    monkeypatch.setattr(manager, "fetch_paginated_items", lambda path, key: (artifacts, 1, True))
    monkeypatch.setattr(manager, "read_workload_record", lambda *args: {"main_sha": "b" * 40})
    run = {"id": 9, "run_attempt": 1, "status": "completed", "display_title": title}

    record = manager.collect_run_record(run, tmp_path, 1, ["test"], None, harvest=False)

    assert (record["slugs"], record["checkpoint_indices"], record["main_sha"]) == (None, expected, "b" * 40)


def test_a_listing_without_its_sealed_checkpoints_reports_none(tmp_path, monkeypatch):
    artifacts = [{"id": 3, "name": "campaign-checkpoints-1", "size_in_bytes": 100}]
    monkeypatch.setattr(manager, "fetch_paginated_items", lambda path, key: (artifacts, 1, True))
    monkeypatch.setattr(
        manager, "download_artifact", lambda artifact, size: zipped_files({"checkpoints.json": "[0]"})
    )
    monkeypatch.setattr(manager, "read_workload_record", lambda *args: {})
    run = {"id": 9, "run_attempt": 1, "status": "completed", "display_title": "campaign #5 small"}

    record = manager.collect_run_record(run, tmp_path, 1, ["test"], SAME_SCHEMA, harvest=False)

    assert record["checkpoint_indices"] == []


SCORED = [TARGET | {"points": [{"m": 8}]}, TARGET | {"points": [{"m": 64}]}]
LIMITS = {"goal": "1.2x", "deadline": "2026-12-16T04:00:00Z", "max_rounds": 6, "roofline_target": 0.5}


def slug_inputs(monkeypatch, tmp_path, payload, **request_fields):
    inputs = check_inputs(monkeypatch, tmp_path, [TARGET], ranks=1, campaigns_per_gpu=2)
    write_request(tmp_path / "runner", accepted_request(SCORED, campaigns_per_gpu=2, **request_fields))
    inputs["payload"] = json.dumps(payload)
    return inputs


def test_a_dispatch_by_slug_runs_the_accepted_target_goal_and_limits(tmp_path, monkeypatch):
    config = manager.read_json_block(PLAYBOOK, "Task configuration")
    resume = {"run_id": 70, "attempt": 2, "index": 1}
    payload = {"targets": ["t1"], "resume": resume, "gpu_minutes": 400}
    inputs = slug_inputs(monkeypatch, tmp_path, payload, gpu_minutes=800, loop_hours=2, **LIMITS)

    campaign = manager.validate_and_write_specs(config, inputs, ROOT, tmp_path)["campaign"]

    assert campaign["target"] == {"schema": TARGET["schema"], "points": [{"m": 64}]}
    assert (campaign["slug"], campaign["model"], campaign["resume"], campaign["loop_hours"]) == (
        "t1",
        "claude-opus-5-5",
        resume,
        2,
    )
    assert {name: campaign[name] for name in LIMITS} == LIMITS
    assert campaign["gpu_minutes"] == 400


@pytest.mark.parametrize(
    ("payload", "request_fields", "match"),
    [
        ({"targets": ["t9"]}, {}, "'t9', which is not an unretired target"),
        ({"targets": ["t0"]}, {"retired": ["t0"]}, "'t0', which is not an unretired target"),
        ({"targets": ["t0", "t0"]}, {}, "names a target twice"),
        ({"targets": ["t0", "t1"], "resume": {"run_id": 70, "attempt": 2, "index": 0}}, {}, "only target"),
        ({"targets": ["t0"], "goal": "2x"}, {}, "'goal', which is not one of targets"),
    ],
)
def test_a_dispatch_by_slug_names_distinct_unretired_targets(
    tmp_path, monkeypatch, payload, request_fields, match
):
    config = manager.read_json_block(PLAYBOOK, "Task configuration")
    inputs = slug_inputs(monkeypatch, tmp_path, payload, **request_fields)
    with pytest.raises(manager.CampaignValidationError, match=match):
        manager.validate_and_write_specs(config, inputs, ROOT, tmp_path)


@pytest.mark.parametrize(
    ("batch", "error"),
    [
        ([["a"], ["b"]], None),
        ([["a"], ["a"]], "unavailable"),
        ([["a", "b"]], "window"),
        ([["a"], ["b"], ["c"]], "budget"),
    ],
)
def test_dispatch_reserves_the_whole_batch_once(batch, error):
    request = REQUEST | {
        "gpu_minutes": 2400,
        "targets": [
            REQUEST["targets"][0] | {"slug": slug, "gpus": 8, "schema": f"aklr/{slug}.json"} for slug in "abc"
        ],
    }
    snapshot = {
        "status": "active",
        "active_slugs": [],
        "remaining_gpu_minutes": 2400,
        "insufficient_slugs": [],
        "max_targets_per_pod": 2,
    }
    items = [
        {
            "task": manager.TASK_ID,
            "issue": "5",
            "workspace": "test",
            "payload": json.dumps({"targets": group, "gpu_minutes": 1200}),
        }
        for group in batch
    ]
    if error:
        with pytest.raises(ValueError, match=error):
            manager.validate_dispatches(items, request, snapshot, FrozenTime.now(manager.timezone.utc))
    else:
        manager.validate_dispatches(items, request, snapshot, FrozenTime.now(manager.timezone.utc))


ASK = "KernelForge: start"
PROBLEM_SET = {
    "model": "m-1",
    "problem_set": {
        "run": 9,
        "attempt": 1,
        "sha256": "0" * 64,
        "problems": [{"problem": 1, "state": "executable", "slug": "t0"}],
    },
}


@pytest.mark.parametrize(
    "fields, body, refused",
    [
        (PROBLEM_SET, ASK, False),
        (PROBLEM_SET, "the line is gone", True),
        (PROBLEM_SET, f"{ASK}\nproblems only", True),
        ({}, "make it faster", False),  # a request a member wrote for kernels needs no line
    ],
)
def test_a_problem_sets_campaign_runs_only_while_the_issue_asks_for_it(
    tmp_path, monkeypatch, fields, body, refused
):
    config = manager.read_json_block(PLAYBOOK, "Task configuration")
    inputs = check_inputs(monkeypatch, tmp_path, [TARGET], ranks=1, **fields)
    issue = manager.get_github_json("/issues/5")
    monkeypatch.setattr(manager, "get_github_json", lambda path: issue | {"title": "t", "body": body})
    if refused:
        with pytest.raises(manager.CampaignValidationError, match="no longer asks"):
            manager.validate_and_write_specs(config, inputs, ROOT, tmp_path)
        assert not (tmp_path / "spec.json").exists()
    else:
        manager.validate_and_write_specs(config, inputs, ROOT, tmp_path)


KERNELS = REQUEST | {"baseline_sha": "a" * 40, "targets": [TARGET | {"slug": "a", "points": None, "gpus": 1}]}
RECORD = {"playbook": "set-problems", "schema": "set-problems-request/1", "issue": 5}
SET = KERNELS | PROBLEM_SET
SET["problem_set"] = SET["problem_set"] | {"problems": [{"problem": 1, "state": "executable", "slug": "a"}]}


@pytest.mark.parametrize(
    "proposed, asks, before, match",
    [
        (KERNELS, "false", None, None),
        (KERNELS, "true", None, "asks for problems"),  # the agent took a problems issue for a kernels one
        (SET, "false", None, "Only the hand-over"),  # or wrote a hand-over's request itself
        (SET, "true", RECORD, "Only the hand-over"),
        (KERNELS, "false", RECORD, None),  # the owner rewrote a problems issue into one for kernels
        (KERNELS, "true", RECORD, "asks for problems"),
        (SET, "true", SET, None),  # one handed over before, its words unchanged
    ],
)
def test_a_routing_pass_starts_no_campaign_for_an_issue_that_asks_for_problems(
    tmp_path, monkeypatch, proposed, asks, before, match
):
    monkeypatch.setattr(manager, "datetime", FrozenTime)
    (tmp_path / "proposed").mkdir()
    (tmp_path / "proposed/request.json").write_text(json.dumps(proposed))
    if before:
        (tmp_path / "campaign-progress").mkdir()
        (tmp_path / "campaign-progress/request.json").write_text(json.dumps(before | {"source_sha256": "s"}))
    env = {
        "RUNNER_TEMP": str(tmp_path),
        "ISSUE": "5",
        "CAMPAIGN": "",
        "SOURCE_SHA256": "s",
        "RELABELED": "true",
    }
    env |= {"ASKS_PROBLEMS": asks, "REQUEST_RUN": "77" if before else ""}
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    if match:
        with pytest.raises(ValueError, match=match):
            manager.check_plan()
    else:
        manager.check_plan()
        kept = json.loads((tmp_path / "proposed/request.json").read_text())
        assert kept == proposed | {"source_sha256": "s"}
