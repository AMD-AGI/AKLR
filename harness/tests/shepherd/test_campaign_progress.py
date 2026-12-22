import copy
import importlib.util
from datetime import datetime, timezone
from pathlib import Path

import pytest

PROGRESS = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts/campaign/progress.py"
SCHEMA = "aklr/plugins/aiter/provider/gemm/impls/flydsl/a/a.json"
OTHER = "aklr/plugins/aiter/provider/gemm/impls/flydsl/b/b.json"
NOW = datetime(2026, 12, 16, 12, tzinfo=timezone.utc)
REQUEST = {
    "issue": 5,
    "started": "2026-12-16T00:00:00Z",
    "goal": "Make a 20% faster than aiter on every Point; keep b as is.",
    "targets": [
        {"slug": "a", "schema": SCHEMA, "points": [{"m": 8}], "mode": "optimize", "backend": "flydsl"},
        {"slug": "b", "schema": OTHER, "points": None, "mode": "reoptimize", "backend": "triton", "gpus": 8},
    ],
    "retired": ["b"],
    "deadline": "2027-01-15T00:00:00Z",
}

module_spec = importlib.util.spec_from_file_location("campaign_progress", PROGRESS)
progress = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(progress)


def request(**changes):
    return {name: value for name, value in (copy.deepcopy(REQUEST) | changes).items() if value is not None}


def run_record(slugs=("a",), status="completed", **fields):
    record = {"issue": "5", "title": "campaign #5 a", "status": status, "created": "2026-12-16T01:00:00Z"}
    return record | {"failed": None, "slugs": None if slugs is None else list(slugs)} | fields


def calculate(campaigns, request_fields=None, complete=True):
    status = progress.read_status(request(**(request_fields or {})), NOW)
    index = {"campaigns": campaigns, "complete": complete}
    return progress.calculate(status, index, "5", NOW)


def test_read_status_returns_the_trusted_request_unchanged():
    trusted = request(
        gpu_minutes=720,
        campaigns_per_gpu=12,
        loop_hours=10,
        max_rounds=0,
        roofline_target=0.85,
        experiments=3,
    )
    trusted["targets"][0]["name"] = "MLA front, blocks 1"

    assert progress.read_status(trusted, NOW) == trusted


def change_target(**fields):
    return [REQUEST["targets"][0] | fields]


@pytest.mark.parametrize(
    "changes",
    [
        {"issue": "5"},
        {"issue": True},
        {"started": "2026-12-16 00:00:00"},
        {"started": "2026-12-17T00:00:00Z"},
        {"goal": " "},
        {"targets": []},
        {"targets": [REQUEST["targets"][0], REQUEST["targets"][0] | {"slug": "c"}]},
        {"targets": [REQUEST["targets"][0], REQUEST["targets"][0]]},
        {"targets": change_target(slug="A")},
        {"targets": change_target(schema="a.json")},
        {"targets": change_target(points={})},
        {"targets": change_target(points=[{"m": float("nan")}])},
        {"targets": change_target(mode="")},
        {"targets": change_target(gpus=0)},
        {"targets": change_target(gpus=True)},
        {"targets": change_target(name=" ")},
        {"targets": change_target(name=1)},
        {"targets": [{"slug": "a", "schema": SCHEMA}]},
        {"retired": ["c"]},
        {"retired": ["b", "b"]},
        {"deadline": "2026-12-15T00:00:00Z"},
        {"gpu_minutes": 0},
        {"experiments": 1.0},
        {"campaigns_per_gpu": 0},
        {"loop_hours": float("nan")},
        {"loop_hours": 0.5},
        {"max_rounds": -1},
        {"roofline_target": float("inf")},
        {"roofline_target": 1.01},
        {"unknown": 1},
        {"attempts": 0},
        {"model": "a model"},
        {"targets": change_target(draft={"from": OTHER, "rows": [{"axes": {"m": 8}}]})},  # another variant's
        {"targets": change_target(draft={"from": SCHEMA, "rows": [{"axes": {"m": 4}}]})},  # without its Point
        {"targets": change_target(draft={"from": SCHEMA, "rows": [{"m": 8}]})},
        {"targets": change_target(draft={"from": SCHEMA, "rows": [{"axes": {"m": 8}}], "kernel": {}})},
        {"targets": change_target(points=None, draft={"from": SCHEMA, "rows": [{"axes": {"m": 8}}]})},
    ],
)
def test_read_status_refuses_a_malformed_request(changes):
    with pytest.raises(ValueError):
        progress.read_status(request(**changes), NOW)


def test_the_same_schema_may_be_two_targets_with_different_points():
    targets = [REQUEST["targets"][0], REQUEST["targets"][0] | {"slug": "a-large", "points": [{"m": 64}]}]

    assert progress.read_status(request(targets=targets, retired=None), NOW)["targets"] == targets


def test_progress_lists_every_open_target():
    campaigns = {
        "100": run_record(),
        "101": run_record(["a", "b"], status="queued"),
        "102": run_record(["c"], status="in_progress", issue="6"),
        "103": run_record(["d"], status="queued", created="2026-12-15T23:59:59Z"),
        "104": run_record(conclusion="failure", failed="the run has no artifact"),
    }

    assert calculate(campaigns, {"retired": None}) == {
        "request": request(retired=None),
        "status": "active",
        "gpu_minutes_used": 0,
        "remaining_gpu_minutes": None,
        "active_slugs": ["a", "b"],
        "insufficient_slugs": [],
    }


def test_an_unconfigured_request_launches_nothing():
    index = {"campaigns": {"100": run_record()}, "complete": True}

    assert progress.calculate(None, index, "5", NOW) == {
        "request": None,
        "status": "unconfigured",
        "gpu_minutes_used": 0,
        "remaining_gpu_minutes": None,
        "active_slugs": [],
        "insufficient_slugs": [],
    }


def test_lost_results_block_only_the_affected_targets():
    lost = run_record(conclusion="success", failed="the run has no artifact")
    snapshot = calculate({"100": lost}, {"retired": None})
    assert snapshot["status"] == "active"
    assert snapshot["blocked_slugs"] == ["a"]
    assert (
        calculate({"100": lost, "101": run_record(conclusion="success", returned=["result.json"])}).get(
            "blocked_slugs", []
        )
        == []
    )
    assert calculate({"100": lost}, {"gpu_minutes": 2000})["status"] == "incomplete"


@pytest.mark.parametrize(
    ("latest", "resumable", "blocked"),
    [
        ({"conclusion": "failure", "pod_ready": True}, False, True),
        ({"conclusion": "cancelled", "gpu_minutes": 18}, False, True),
        ({"conclusion": "failure", "results": {"a": {"loop_started": True}}}, False, True),
        ({"conclusion": "failure", "results": {"a": {"loop_started": False}}}, True, False),
        ({"conclusion": "success", "results": {"a": {"ended": "gate_met"}}}, False, False),
    ],
)
def test_resume_cannot_rewind_later_work(latest, resumable, blocked):
    saved = run_record(workload_id="w", checkpoint_indices=[0], attempt=1)
    snapshot = calculate({"100": saved, "101": run_record(**latest)}, {"retired": None})
    assert ("a" in snapshot.get("resume", {})) == resumable
    assert ("a" in snapshot.get("blocked_slugs", [])) == blocked
    assert "b" in progress.launchable(snapshot)


def test_time_pause_at_the_round_limit_needs_no_new_pod():
    run = run_record(
        workload_id="w",
        checkpoint_indices=[0],
        attempt=1,
        results={"a": {"ended": "budget_exhausted", "iteration": 3}},
    )
    assert calculate({"100": run}, {"max_rounds": 4})["resume"]["a"]["run_id"] == 100
    exhausted = calculate({"100": run}, {"max_rounds": 3})
    assert exhausted["finished_slugs"] == ["a"] and not progress.launchable(exhausted)


@pytest.mark.parametrize(
    ("slugs", "fields", "active"),
    [
        (None, {}, None),
        (["a"], {"reserved_gpu_minutes": None}, None),
        (["a"], {"reserved_gpu_minutes": 300}, ["a"]),
    ],
)
def test_an_open_run_without_identity_or_reservation_blocks_dispatch(slugs, fields, active):
    records = {"100": run_record(slugs, status="queued", gpu_minutes=0, **fields)}

    assert calculate(records, {"gpu_minutes": 1000})["active_slugs"] == active
    assert calculate(records, {})["active_slugs"] == (None if slugs is None else ["a"])


@pytest.mark.parametrize(
    ("request_fields", "campaigns", "options", "expected"),
    [
        ({"experiments": 2}, {"100": {}, "101": {"status": "queued"}}, {}, ("budget", 0)),
        ({"experiments": 3}, {"100": {"slugs": None, "title": "campaign #5 a x2"}}, {}, ("active", 1)),
        ({"experiments": 3}, {"100": {"slugs": ["a", "b"]}}, {}, ("active", 1)),
        ({}, {"100": {}, "101": {"status": "queued"}, "102": {}}, {}, ("active", None)),
        ({}, {"100": {}}, {"complete": False}, ("incomplete", None)),
        ({"deadline": "2026-12-16T14:29:59Z"}, {}, {}, ("deadline", None)),
        ({"deadline": "2026-12-16T14:30:00Z"}, {}, {}, ("active", None)),
    ],
)
def test_time_and_legacy_experiment_limits_apply(request_fields, campaigns, options, expected):
    records = {run_id: run_record(**fields) for run_id, fields in campaigns.items()}

    snapshot = calculate(records, {"retired": None} | request_fields, **options)

    assert (snapshot["status"], snapshot.get("legacy_slots")) == expected


@pytest.mark.parametrize(
    ("gpu_minutes", "runs", "expected"),
    [
        (2000, [("completed", 100, None), ("queued", 200, None)], ("active", 300, 1700, [])),
        (1500, [("in_progress", 100, 1200)], ("active", 100, 300, ["b"])),
        (1500, [("in_progress", 100, 1400)], ("active", 100, 100, ["a", "b"])),
        (249, [("completed", 100, None)], ("budget", 100, 149, ["a", "b", "c"])),
        (250, [("completed", 100, None)], ("active", 100, 150, ["b"])),
        (300, [("completed", 400, None)], ("budget", 400, 0, ["a", "b", "c"])),
        (300, [("queued", None, 300)], ("incomplete", 0, 0, ["a", "b"])),
    ],
)
def test_gpu_minutes_count_use_and_open_reservations(gpu_minutes, runs, expected):
    records = {
        str(100 + number): run_record(["c"], status=status, gpu_minutes=used, reserved_gpu_minutes=reserved)
        for number, (status, used, reserved) in enumerate(runs)
    }
    records["900"] = run_record(["c"], issue="6", status="queued", gpu_minutes=10_000)
    targets = [*REQUEST["targets"], REQUEST["targets"][0] | {"slug": "c", "points": [{"m": 16}]}]

    snapshot = calculate(records, {"gpu_minutes": gpu_minutes, "retired": None, "targets": targets})

    fields = ("status", "gpu_minutes_used", "remaining_gpu_minutes", "insufficient_slugs")
    assert tuple(snapshot[name] for name in fields) == expected


def test_a_target_that_cannot_finish_before_the_deadline_is_insufficient():
    snapshot = calculate({}, {"retired": None, "deadline": "2026-12-16T14:00:00Z"})

    assert (snapshot["status"], snapshot["insufficient_slugs"]) == ("deadline", ["a", "b"])


@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_the_shortest_pod_leaves_each_campaign_the_shortest_loop(count):
    from campaign.runtime.campaign_io import format_budget

    def fits(pod_minutes):
        install = progress.INSTALL_MINUTES
        slot = (pod_minutes - progress.POD_AFTER_CAMPAIGN_MINUTES - install) // count
        return format_budget(slot, progress.PREPARE_MINUTES * 60, pod_minutes / 60, 0, 0) != "no-time"

    shortest = progress.min_pod_minutes(count)

    assert fits(shortest) and not fits(shortest - 1)
    if count > 1:
        assert progress.max_campaigns_in_pod(shortest) == count > progress.max_campaigns_in_pod(shortest - 1)


DRAFT = {"from": SCHEMA.replace("a.json", "0.json"), "rows": [{"axes": {"m": 8}, "scalars": {"s": 2.5}}]}
PROBLEMS = {"run": 9, "attempt": 1, "sha256": "0" * 64} | {
    "problems": [{"problem": 1, "state": "executable", "slug": "a"}, {"problem": 2, "state": "draft"}]
}


def test_a_problem_sets_request_accounts_for_its_targets_and_names_its_model():
    fields = {"targets": change_target(draft=DRAFT), "retired": None, "problem_set": PROBLEMS, "model": "m-1"}
    assert progress.read_status(request(**fields), NOW)["targets"][0]["draft"] == DRAFT
    unnamed = PROBLEMS | {"problems": PROBLEMS["problems"][1:]}  # its target is no problem's
    for wrong in ({"model": None}, {"problem_set": unnamed}, {"problem_set": PROBLEMS | {"sha256": "0"}}):
        with pytest.raises(ValueError):
            progress.read_status(request(**(fields | wrong)), NOW)


@pytest.mark.parametrize(
    "records, blocked, launchable",
    [
        ([{}], [], ["a"]),  # a pod lost before the loop is tried again
        ([{}, {"execution_skipped": True}], ["a"], []),
        ([{}, {}, {"status": "in_progress"}], [], []),  # one more is out already
        ([{}, {}, {"checkpoint_indices": [0], "workload_id": "w", "attempt": 1}], [], ["a"]),  # resumed
        (
            [{"results": {"a": {"loop_started": True}}, "conclusion": "success"}] * 3,
            [],
            ["a"],
        ),  # none was lost
    ],
)
def test_a_target_whose_pods_are_lost_before_the_loop_waits_after_its_attempts(records, blocked, launchable):
    lost = {"conclusion": "failure", "gpu_minutes": 0, "reserved_gpu_minutes": 60}
    campaigns = {str(100 + i): run_record(**(lost | r)) for i, r in enumerate(records)}
    snapshot = calculate(campaigns, {"targets": change_target(), "retired": None, "attempts": 2})
    assert snapshot.get("blocked_slugs", []) == blocked
    assert progress.launchable(snapshot) == launchable
    unlimited = calculate(campaigns, {"targets": change_target(), "retired": None})
    assert "blocked_slugs" not in unlimited
