import importlib.util
from datetime import datetime, timezone
from pathlib import Path

import pytest

PROGRESS = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts/campaign/progress.py"
SCHEMA = "aklr/plugins/aiter/provider/gemm/impls/flydsl/a/a.json"
OTHER = "aklr/plugins/aiter/provider/gemm/impls/flydsl/b/b.json"
BUDGET = "Budget: 2026-12-16T00:00:00Z to 2027-01-15T00:00:00Z, 3 experiments, 1 per pod, 2 h each"
GOAL = "Goal: make `target:a` 20% faster than aiter on every Point | keep b as is"
LIMITS = {"campaigns_per_gpu": {"max": 4}, "loop_hours": {"min": 1, "max": 6}}
NOW = datetime(2026, 12, 16, 12, tzinfo=timezone.utc)
TARGETS = [
    {"slug": "a", "schema": SCHEMA, "status": "planned"},
    {"slug": "b", "schema": OTHER, "status": "passed"},
]

module_spec = importlib.util.spec_from_file_location("campaign_progress", PROGRESS)
progress = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(progress)


def status_body(budget=BUDGET, rows=None, goal=GOAL):
    rows = rows or [
        f"| `{SCHEMA}` `target:a` | 1.2x | planned | — |",
        f"| `{OTHER}` `target:b` | 1.1x | passed | — |",
    ]
    table = "\n".join(["| Target | Gate | Status | Track |", "|---|---|---|---|", *rows])
    return (
        f"<!-- gh-aw-workflow-call-id: org/repo/shepherd -->\nTwo kernels.\n\n{table}\n\n{goal}\n{budget}\n"
    )


def read_status(body=None):
    return progress.read_status(status_body() if body is None else body, LIMITS, NOW)


def run_record(title="campaign #5 a", status="completed", **fields):
    record = {"issue": "5", "title": title, "status": status, "created": "2026-12-16T01:00:00Z"}
    return record | {"failed": None} | fields


def calculate(campaigns, status=None, complete=True):
    index = {"campaigns": campaigns, "complete": complete}
    return progress.calculate(read_status() if status is None else status, index, "5", NOW)


def test_read_status_takes_the_budget_line_and_target_rows():
    assert read_status() == {
        "goal_line": GOAL,
        "budget_line": BUDGET,
        "started": "2026-12-16T00:00:00Z",
        "deadline": "2027-01-15T00:00:00Z",
        "experiments": 3,
        "campaigns_per_gpu": 1,
        "loop_hours": 2,
        "gpu_minutes": None,
        "targets": TARGETS,
    }


def test_shared_schemas_keep_their_run_tags():
    rows = [
        f"| `{SCHEMA}` `run:gemm` `target:small-m` | 1.2x | running | [7](u) |",
        f"| `{SCHEMA}` `target:large-m` `run:gemm` | 1.2x | reworking | — |",
    ]
    targets = read_status(status_body(rows=rows))["targets"]
    assert [(target["slug"], target["schema"]) for target in targets] == [
        ("small-m", SCHEMA),
        ("large-m", SCHEMA),
    ]


@pytest.mark.parametrize(
    "body",
    [
        status_body(goal=""),
        status_body(goal="Goal: "),
        status_body(goal=f"{GOAL}\nGoal: another"),
        status_body(budget=""),
        status_body(budget=f"{BUDGET}\n{BUDGET}"),
        status_body(budget=BUDGET.replace("2 h", "2 hours")),
        status_body(budget=BUDGET.replace("2026-12-16T00:00:00Z", "2026-12-16 00:00:00")),
        status_body(budget=BUDGET.replace("2026-12-16T00:00:00Z", "2026-12-17T00:00:00Z")),
        status_body(budget=BUDGET.replace("2027-01-15", "2026-12-15")),
        status_body(budget=BUDGET.replace("1 per pod", "5 per pod")),
        status_body(budget=BUDGET.replace("2 h", "9 h")),
        status_body(budget=BUDGET.replace("3 experiments", "0 experiments")),
        status_body(budget=BUDGET + ", 12 GPU-hour"),
        status_body(budget=BUDGET + ", 1.2.3 GPU-hours"),
        status_body(budget=BUDGET + ", -1 GPU-hours"),
        status_body(budget=BUDGET + " 12 GPU-hours"),
        status_body(budget="Budget: 2026-12-16T00:00:00Z, 5 per pod"),
        status_body(budget="Budget: 2026-12-16T00:00:00Z, 0 per pod"),
        status_body(budget="Budget: 2026-12-16T00:00:00Z, 2 experiments, 12 GPU-hours"),
        status_body(budget="Budget: 2026-12-16T00:00:00Z, 1 per pod, 2 experiments"),
    ],
)
def test_read_status_refuses_an_unconfigured_comment(body):
    with pytest.raises(ValueError):
        read_status(body)


@pytest.mark.parametrize(
    "body",
    [
        status_body(rows=["| `a.json` `target:a` | 1.2x | planned | — |"]),
        status_body(rows=[f"| `{SCHEMA}` | 1.2x | planned | — |"]),
        status_body(rows=[f"| `{SCHEMA}` `target:A` | 1.2x | planned | — |"]),
        status_body(rows=[f"| `{SCHEMA}` `target:a` `target:b` | 1.2x | planned | — |"]),
        status_body(rows=[f"| `{SCHEMA}` `target:a` | 1.2x | below gate | — |"]),
        status_body(
            rows=[
                f"| `{SCHEMA}` `target:a` | 1.2x | planned | — |",
                f"| `{OTHER}` `target:a` | 1.2x | planned | — |",
            ]
        ),
        f"No table.\n\n{GOAL}\n{BUDGET}\n",
        f"| Target | Track |\n|---|---|\n| `{SCHEMA}` `target:a` | — |\n\n{GOAL}\n{BUDGET}\n",
    ],
)
def test_damaged_table_keeps_the_original_goal_and_limits(body):
    status = read_status(body)
    assert (status["targets"], status["goal_line"], status["budget_line"]) == ([], GOAL, BUDGET)


def test_progress_counts_the_experiments_of_this_budget():
    campaigns = {
        "100": run_record(),
        "101": run_record("campaign #5 a x3", attempt=2),
        "102": run_record("campaign #5 b"),
        "103": run_record("campaign #5 b", status="in_progress"),
        "104": run_record(conclusion="failure", failed="the run has no artifact"),
    }

    assert calculate(campaigns) == {
        "status": "budget",
        "goal_line": GOAL,
        "budget_line": BUDGET,
        "deadline": "2027-01-15T00:00:00Z",
        "remaining": 0,
        "campaigns_per_gpu": 1,
        "loop_hours": 2,
        "gpu_minutes": None,
        "gpu_minutes_used": 0,
        "remaining_gpu_minutes": None,
        "experiments_running": 1,
        "experiments_completed": 6,
        "active_slugs": ["b"],
        "targets": TARGETS,
    }


def test_an_unconfigured_request_launches_nothing():
    index = {"campaigns": {"100": run_record()}, "complete": True}

    assert progress.calculate(None, index, "5", NOW) == {
        "status": "unconfigured",
        "goal_line": None,
        "budget_line": None,
        "deadline": None,
        "remaining": 0,
        "campaigns_per_gpu": None,
        "loop_hours": None,
        "gpu_minutes": None,
        "gpu_minutes_used": 0,
        "remaining_gpu_minutes": None,
        "experiments_running": 0,
        "experiments_completed": 0,
        "active_slugs": [],
        "targets": [],
    }


@pytest.mark.parametrize(
    ("conclusion", "expected"), [("success", ("incomplete", 0)), ("failure", ("active", 2))]
)
def test_a_successful_run_with_lost_evidence_makes_the_request_incomplete(conclusion, expected):
    record = run_record(conclusion=conclusion, failed="the run has no artifact")
    snapshot = calculate({"100": record})
    assert (snapshot["status"], snapshot["remaining"], snapshot["experiments_completed"]) == (*expected, 1)


@pytest.mark.parametrize(
    ("budget", "campaigns", "options", "expected"),
    [
        (
            BUDGET.replace("3 experiments", "2 experiments"),
            {"100": {}, "101": {"status": "queued"}},
            {},
            ("budget", 1, 1, 0),
        ),
        (BUDGET, {"100": {}, "101": {"status": "queued"}, "102": {}}, {}, ("budget", 1, 2, 0)),
        (BUDGET, {"100": {}}, {"complete": False}, ("incomplete", 0, 1, 0)),
        (BUDGET.replace("2027-01-15T00:00:00", "2026-12-16T14:29:59"), {}, {}, ("deadline", 0, 0, 0)),
        (BUDGET.replace("2027-01-15T00:00:00", "2026-12-16T14:30:00"), {}, {}, ("active", 0, 0, 3)),
        (BUDGET, {"100": {"status": "in_progress", "attempt": 2}}, {}, ("active", 1, 0, 2)),
        (BUDGET, {"100": {"created": "2026-12-15T23:59:59Z"}}, {}, ("active", 0, 0, 3)),
        (BUDGET, {"100": {"issue": "6"}}, {}, ("active", 0, 0, 3)),
        (BUDGET, {"100": {"title": "campaign #5 a x2", "status": "queued"}}, {}, ("active", 2, 0, 1)),
    ],
)
def test_time_and_budget_limits_apply(budget, campaigns, options, expected):
    records = {run_id: run_record(**fields) for run_id, fields in campaigns.items()}

    snapshot = calculate(records, read_status(status_body(budget=budget)), **options)

    fields = ("status", "experiments_running", "experiments_completed", "remaining")
    assert tuple(snapshot[name] for name in fields) == expected


@pytest.mark.parametrize(
    ("hours", "used", "expected"),
    [
        ("12", [100, 200], ("active", 720, 300, 420)),
        ("12.5", [450], ("active", 750, 450, 300)),
        ("4.15", [99], ("active", 249, 99, 150)),
        ("4.1666", [100], ("budget", 249, 100, 149)),
        ("5", [151], ("budget", 300, 151, 149)),
        ("5", [400], ("budget", 300, 400, 0)),
        ("5", [None], ("incomplete", 300, 0, 300)),
    ],
)
def test_gpu_hours_cap_the_request(hours, used, expected):
    status = read_status(status_body(budget=f"{BUDGET}, {hours} GPU-hours"))
    records = {
        str(100 + number): run_record(status="queued", gpu_minutes=minutes)
        for number, minutes in enumerate(used)
    }
    records["900"] = run_record(issue="6", status="queued", gpu_minutes=10_000)

    snapshot = calculate(records, status)

    fields = ("status", "gpu_minutes", "gpu_minutes_used", "remaining_gpu_minutes")
    assert tuple(snapshot[name] for name in fields) == expected


@pytest.mark.parametrize(
    ("budget", "limits", "used", "expected"),
    [
        (BUDGET, ("2027-01-15T00:00:00Z", 3, 1, 2, None), None, ("active", 2, 0, None)),
        (
            "Budget: 2026-12-16T00:00:00Z to 2027-01-15T00:00:00Z, 12 GPU-hours",
            ("2027-01-15T00:00:00Z", None, 1, None, 720),
            60,
            ("active", None, 60, 660),
        ),
        (
            "Budget: 2026-12-16T00:00:00Z to 2027-01-15T00:00:00Z, 12 GPU-hours, 2 experiments",
            ("2027-01-15T00:00:00Z", 2, 1, None, 720),
            60,
            ("active", 1, 60, 660),
        ),
        ("Budget: 2026-12-16T00:00:00Z", (None, None, 1, None, None), 10_000, ("active", None, 10_000, None)),
        (
            "Budget: 2026-12-16T00:00:00Z to 2026-12-16T14:30:00Z, 12 GPU-hours, 2 experiments, 4 per pod",
            ("2026-12-16T14:30:00Z", 2, 4, None, 720),
            60,
            ("active", 1, 60, 660),
        ),
    ],
)
def test_budget_lines_set_only_the_limits_they_name(budget, limits, used, expected):
    status = read_status(status_body(budget=budget))
    names = ("deadline", "experiments", "campaigns_per_gpu", "loop_hours", "gpu_minutes")
    assert tuple(status[name] for name in names) == limits

    snapshot = calculate({"100": run_record(status="queued", gpu_minutes=used)}, status)

    fields = ("status", "remaining", "gpu_minutes_used", "remaining_gpu_minutes")
    assert tuple(snapshot[name] for name in fields) == expected


def test_active_slugs_list_open_single_target_runs_of_this_budget():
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
