import copy
import importlib.util
from datetime import datetime, timezone
from pathlib import Path

import pytest

PROGRESS = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts/campaign/progress.py"
SCHEMA = "aklr/plugins/aiter/provider/gemm/impls/flydsl/a/a.json"
OTHER = "aklr/plugins/aiter/provider/gemm/impls/flydsl/b/b.json"
LIMITS = {"campaigns_per_gpu": {"default": 1, "max": 4}, "loop_hours": {"min": 1, "max": 6}}
NOW = datetime(2026, 12, 16, 12, tzinfo=timezone.utc)
REQUEST = {
    "issue": 5,
    "started": "2026-12-16T00:00:00Z",
    "goal": "Make a 20% faster than aiter on every Point; keep b as is.",
    "targets": [
        {"slug": "a", "schema": SCHEMA, "points": [{"m": 8}], "mode": "optimize", "backend": "flydsl"},
        {"slug": "b", "schema": OTHER, "points": None, "mode": "reoptimize", "backend": "triton"},
    ],
    "retired": ["b"],
    "deadline": "2027-01-15T00:00:00Z",
    "experiments": 3,
}

module_spec = importlib.util.spec_from_file_location("campaign_progress", PROGRESS)
progress = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(progress)


def request(**changes):
    return {name: value for name, value in (copy.deepcopy(REQUEST) | changes).items() if value is not None}


def run_record(title="campaign #5 a", status="completed", **fields):
    record = {"issue": "5", "title": title, "status": status, "created": "2026-12-16T01:00:00Z"}
    return record | {"failed": None} | fields


def calculate(campaigns, request_fields=None, complete=True):
    status = progress.read_status(request(**(request_fields or {})), LIMITS, NOW)
    index = {"campaigns": campaigns, "complete": complete}
    return progress.calculate(status, index, "5", NOW)


def test_read_status_returns_the_trusted_request_unchanged():
    trusted = request(
        gpu_minutes=720,
        campaigns_per_gpu=4,
        loop_hours=2.5,
        max_rounds=0,
        roofline_target=0.85,
    )

    assert progress.read_status(trusted, LIMITS, NOW) == trusted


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
        {"targets": [REQUEST["targets"][0], REQUEST["targets"][0]]},
        {"targets": change_target(slug="A")},
        {"targets": change_target(schema="a.json")},
        {"targets": change_target(points={})},
        {"targets": change_target(points=[{"m": float("nan")}])},
        {"targets": change_target(mode="")},
        {"targets": [{"slug": "a", "schema": SCHEMA}]},
        {"retired": ["c"]},
        {"retired": ["b", "b"]},
        {"deadline": "2026-12-15T00:00:00Z"},
        {"gpu_minutes": 0},
        {"experiments": 1.0},
        {"campaigns_per_gpu": 5},
        {"loop_hours": float("nan")},
        {"loop_hours": 7},
        {"max_rounds": -1},
        {"roofline_target": float("inf")},
        {"roofline_target": 1.1},
        {"unknown": 1},
    ],
)
def test_read_status_refuses_a_malformed_request(changes):
    with pytest.raises(ValueError):
        progress.read_status(request(**changes), LIMITS, NOW)


def test_progress_keeps_the_raw_request_and_counts_its_experiments():
    campaigns = {
        "100": run_record(),
        "101": run_record("campaign #5 a x3", attempt=2),
        "102": run_record("campaign #5 b"),
        "103": run_record("campaign #5 b", status="in_progress"),
        "104": run_record(conclusion="failure", failed="the run has no artifact"),
    }

    assert calculate(campaigns) == {
        "request": request(),
        "status": "budget",
        "remaining": 0,
        "gpu_minutes_used": 0,
        "remaining_gpu_minutes": None,
        "experiments_running": 1,
        "experiments_completed": 6,
        "active_slugs": ["b"],
    }


def test_an_unconfigured_request_launches_nothing():
    index = {"campaigns": {"100": run_record()}, "complete": True}

    assert progress.calculate(None, index, "5", NOW) == {
        "request": None,
        "status": "unconfigured",
        "remaining": 0,
        "gpu_minutes_used": 0,
        "remaining_gpu_minutes": None,
        "experiments_running": 0,
        "experiments_completed": 0,
        "active_slugs": [],
    }


@pytest.mark.parametrize(
    ("conclusion", "expected"), [("success", ("incomplete", 0)), ("failure", ("active", 2))]
)
def test_a_successful_run_with_lost_evidence_makes_the_request_incomplete(conclusion, expected):
    record = run_record(conclusion=conclusion, failed="the run has no artifact")
    snapshot = calculate({"100": record})
    assert (snapshot["status"], snapshot["remaining"], snapshot["experiments_completed"]) == (*expected, 1)


@pytest.mark.parametrize(
    ("request_fields", "campaigns", "options", "expected"),
    [
        ({"experiments": 2}, {"100": {}, "101": {"status": "queued"}}, {}, ("budget", 1, 1, 0)),
        ({}, {"100": {}, "101": {"status": "queued"}, "102": {}}, {}, ("budget", 1, 2, 0)),
        ({}, {"100": {}}, {"complete": False}, ("incomplete", 0, 1, 0)),
        ({"deadline": "2026-12-16T14:29:59Z"}, {}, {}, ("deadline", 0, 0, 0)),
        ({"deadline": "2026-12-16T14:30:00Z"}, {}, {}, ("active", 0, 0, 3)),
        ({}, {"100": {"status": "in_progress", "attempt": 2}}, {}, ("active", 1, 0, 2)),
        ({}, {"100": {"created": "2026-12-15T23:59:59Z"}}, {}, ("active", 0, 0, 3)),
        ({}, {"100": {"issue": "6"}}, {}, ("active", 0, 0, 3)),
        ({}, {"100": {"title": "campaign #5 a x2", "status": "queued"}}, {}, ("active", 2, 0, 1)),
        ({"deadline": None, "experiments": None}, {"100": {}}, {}, ("active", 0, 1, None)),
    ],
)
def test_time_and_experiment_limits_apply(request_fields, campaigns, options, expected):
    records = {run_id: run_record(**fields) for run_id, fields in campaigns.items()}

    snapshot = calculate(records, request_fields, **options)

    fields = ("status", "experiments_running", "experiments_completed", "remaining")
    assert tuple(snapshot[name] for name in fields) == expected


@pytest.mark.parametrize(
    ("gpu_minutes", "used", "expected"),
    [
        (720, [100, 200], ("active", 300, 420)),
        (249, [99], ("active", 99, 150)),
        (249, [100], ("budget", 100, 149)),
        (300, [400], ("budget", 400, 0)),
        (300, [None], ("incomplete", 0, 300)),
    ],
)
def test_gpu_minutes_cap_the_request(gpu_minutes, used, expected):
    records = {
        str(100 + number): run_record(status="queued", gpu_minutes=minutes)
        for number, minutes in enumerate(used)
    }
    records["900"] = run_record(issue="6", status="queued", gpu_minutes=10_000)

    snapshot = calculate(records, {"gpu_minutes": gpu_minutes, "experiments": None})

    fields = ("status", "gpu_minutes_used", "remaining_gpu_minutes")
    assert tuple(snapshot[name] for name in fields) == expected


def test_active_slugs_list_open_single_target_runs_of_this_request():
    campaigns = {
        "100": run_record("campaign #5 a", status="queued"),
        "101": run_record("campaign #5 b x1", status="in_progress"),
        "102": run_record("campaign #5 c"),
        "103": run_record("campaign #5 d", status="queued", issue="6"),
        "104": run_record("campaign #5 e", status="queued", created="2026-12-15T23:59:59Z"),
    }

    assert calculate(campaigns)["active_slugs"] == ["a", "b"]


@pytest.mark.parametrize("title", ["campaign #5 a x2", "campaign #5", "campaign #6 a", "campaign #5 A"])
def test_active_slugs_wait_for_unknown_or_shared_open_runs(title):
    campaigns = {
        "100": run_record("campaign #5 a", status="queued"),
        "101": run_record(title, status="queued"),
    }

    assert calculate(campaigns)["active_slugs"] is None
