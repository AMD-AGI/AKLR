import importlib.util
import json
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
HEAD, BASE, TIP = "1" * 40, "2" * 40, "3" * 40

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


def run_record(title="campaign #5 a", status="completed", attempt=1, returned=("result.json",), **fields):
    record = {"issue": "5", "title": title, "status": status, "created": "2026-12-16T01:00:00Z"}
    return record | {"attempt": attempt, "returned": list(returned), "failed": None} | fields


def result(experiment_id, speedups, schema=SCHEMA, points=None, opponent="baseline", start_from=None):
    measured = [
        {"axes": {"m": m}, "accuracy": "passed", "opponent": opponent, "direct_speedup": speedup}
        for m, speedup in speedups.items()
    ]
    return {
        "id": experiment_id,
        "issue": "5",
        "target": {"schema": schema, "points": points},
        "start": start_from["sha"] if start_from else BASE,
        "start_from": start_from,
        "stage": "validated",
        "head": HEAD,
        "validation": {"head": HEAD, "base": BASE, "problems": [], "missing_points": [], "points": measured},
    }


def write(output_dir, name, value):
    path = output_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value if isinstance(value, str) else json.dumps(value))


def calculate(output_dir, campaigns, status=None, complete=True):
    index = {"campaigns": campaigns, "complete": complete}
    request_status = read_status() if status is None else status
    return progress.calculate(request_status, index, output_dir, "5", NOW)


def test_reoptimization_measures_the_original_kernel_separately(tmp_path):
    value = result("c70", {256: 1.038, 512: 1.222, 1024: 1.15}, points=[{"m": 256}, {"m": 512}])
    for point, old, new in zip(value["validation"]["points"], [12, 14, 25], [10, 10, 26]):
        point["original_ms"] = old / 1000
        point["delivered_ms"] = new / 1000
    write(tmp_path, "70/result.json", value)
    record = run_record(returned=["result.json"])
    measured = calculate(tmp_path, {"70": record})["measurements"][0]
    assert measured["opponent"] == "baseline"
    assert measured["incumbent"]["geomean_speedup"] == pytest.approx((1.2 * 1.4) ** 0.5)
    assert measured["incumbent"]["all_points_min"] == pytest.approx(25 / 26)
    value["validation"]["points"][0]["opponent"] = "incumbent"
    write(tmp_path, "70/result.json", value)
    mixed = calculate(tmp_path, {"70": record})["measurements"][0]
    assert mixed["incumbent"] == measured["incumbent"]
    assert "geomean_speedup" not in mixed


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
        "targets": [
            {"slug": "a", "schema": SCHEMA, "status": "planned"},
            {"slug": "b", "schema": OTHER, "status": "passed"},
        ],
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


def test_each_verified_experiment_is_measured(tmp_path):
    delivered = SCHEMA.replace("a.json", "0123456789abcdef.json")
    continued = {"branch": "shepherd/5-b", "sha": TIP}
    write(tmp_path, "100/result.json", result("c100", {1: 1.25, 2: 1.3}))
    write(tmp_path, "101/0/result.json", result("c101-0", {1: 1.1, 2: 2.5}))
    write(tmp_path, "101/1/result.json", "{")
    write(tmp_path, "101/2/result.json", result("c101-2", {1: 1.5}, schema="aklr/x/impls/x.json"))
    write(
        tmp_path,
        "102/result.json",
        result("c102", {1: 0.5, 2: 1.6}, delivered, [{"m": 2}], "incumbent", continued),
    )
    shared = run_record(
        "campaign #5 a x3", attempt=2, returned=("0/result.json", "1/result.json", "2/result.json")
    )
    campaigns = {
        "100": run_record(),
        "101": shared,
        "102": run_record("campaign #5 b"),
        "103": run_record("campaign #5 b", status="in_progress", returned=()),
        "104": run_record(returned=(), conclusion="failure", failed="the run has no artifact"),
    }

    snapshot = calculate(tmp_path, campaigns)

    def measured(experiment_id, run_id, attempt, schema, points, opponent, low, mean, count, start_from=None):
        return {
            "id": experiment_id,
            "run_id": run_id,
            "attempt": attempt,
            "start_from": start_from,
            "target": {"schema": schema, "points": points},
            "opponent": opponent,
            "min_speedup": low,
            "geomean_speedup": pytest.approx(mean),
            "count": count,
        }

    assert snapshot == {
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
        "targets": [
            {"slug": "a", "schema": SCHEMA, "status": "planned"},
            {"slug": "b", "schema": OTHER, "status": "passed"},
        ],
        "measurements": [
            measured("c100", "100", 1, SCHEMA, None, "baseline", 1.25, 1.2747549, 2),
            measured("c101-0", "101", 2, SCHEMA, None, "baseline", 1.1, 1.6583124, 2),
            measured("c102", "102", 1, delivered, [{"m": 2}], "incumbent", 1.6, 1.6, 1, continued),
        ],
    }


def test_an_unconfigured_request_launches_nothing(tmp_path):
    write(tmp_path, "100/result.json", result("c100", {1: 1.3}))
    index = {"campaigns": {"100": run_record()}, "complete": True}

    snapshot = progress.calculate(None, index, tmp_path, "5", NOW)

    assert snapshot == {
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
        "measurements": [],
    }


def test_expired_evidence_makes_the_request_incomplete(tmp_path):
    record = run_record(conclusion="success", returned=(), failed="the run has no artifact")
    snapshot = calculate(tmp_path, {"100": record})
    assert (snapshot["status"], snapshot["remaining"], snapshot["experiments_completed"]) == (
        "incomplete",
        0,
        1,
    )


def first_point(value):
    return value["validation"]["points"][0]


@pytest.mark.parametrize(
    "change",
    [
        lambda value, record: value.update(stage="finalize"),
        lambda value, record: value.update(id="c101"),
        lambda value, record: value.update(issue="6"),
        lambda value, record: value.pop("start_from"),
        lambda value, record: value.update(target={"schema": "aklr/x/impls/x.json", "points": None}),
        lambda value, record: value.update(target={"schema": SCHEMA, "points": [{"m": 3}]}),
        lambda value, record: value.update(start_from={"branch": "shepherd/5-c", "sha": BASE}),
        lambda value, record: value.update(start_from={"branch": "shepherd/5-a", "sha": TIP}),
        lambda value, record: value["validation"].update(head="4" * 40),
        lambda value, record: value["validation"].update(base="main"),
        lambda value, record: value["validation"].update(problems=["the report is not of HEAD"]),
        lambda value, record: value["validation"].update(missing_points=[{"m": 3}]),
        lambda value, record: first_point(value).update(accuracy="failed"),
        lambda value, record: first_point(value).update(opponent="incumbent"),
        lambda value, record: first_point(value).update(opponent="aiter"),
        lambda value, record: first_point(value).update(opponent=["baseline"]),
        lambda value, record: first_point(value).update(direct_speedup="1.5"),
        lambda value, record: first_point(value).update(direct_speedup=float("inf")),
        lambda value, record: first_point(value).update(axes={"m": 2}),
        lambda value, record: first_point(value).update(axes=5),
        lambda value, record: record.update(returned=[]),
        lambda value, record: record.update(failed="ValueError: the artifact is not a zip"),
    ],
)
def test_an_unverified_result_has_no_measurement(tmp_path, change):
    value, record = result("c100", {1: 1.5, 2: 1.6}), run_record()
    change(value, record)
    write(tmp_path, "100/result.json", value)

    snapshot = calculate(tmp_path, {"100": record})

    assert (snapshot["status"], snapshot["experiments_completed"], snapshot["remaining"]) == ("active", 1, 2)
    assert snapshot["measurements"] == []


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
def test_time_and_budget_limits_apply(tmp_path, budget, campaigns, options, expected):
    records = {run_id: run_record(**{"returned": []} | fields) for run_id, fields in campaigns.items()}

    snapshot = calculate(tmp_path, records, read_status(status_body(budget=budget)), **options)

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
def test_gpu_hours_cap_the_request(tmp_path, hours, used, expected):
    status = read_status(status_body(budget=f"{BUDGET}, {hours} GPU-hours"))
    records = {
        str(100 + number): run_record(status="queued", returned=(), gpu_minutes=minutes)
        for number, minutes in enumerate(used)
    }
    records["900"] = run_record(issue="6", status="queued", returned=(), gpu_minutes=10_000)

    snapshot = calculate(tmp_path, records, status)

    fields = ("status", "gpu_minutes", "gpu_minutes_used", "remaining_gpu_minutes")
    assert tuple(snapshot[name] for name in fields) == expected


def test_legacy_budget_lines_ignore_gpu_minutes(tmp_path):
    snapshot = calculate(tmp_path, {"100": run_record(status="queued", returned=())})
    assert (snapshot["status"], snapshot["gpu_minutes_used"], snapshot["remaining_gpu_minutes"]) == (
        "active",
        0,
        None,
    )


@pytest.mark.parametrize("suffix", [", 12 GPU-hour", ", 1.2.3 GPU-hours", ", -1 GPU-hours", " 12 GPU-hours"])
def test_malformed_gpu_hours_are_refused(suffix):
    with pytest.raises(ValueError):
        read_status(status_body(budget=BUDGET + suffix))


@pytest.mark.parametrize(
    ("suffix", "experiments", "remaining"),
    [("", None, None), (", 2 experiments", 2, 1)],
)
def test_gpu_hour_budget_lines_have_no_default_experiment_cap(tmp_path, suffix, experiments, remaining):
    budget = f"Budget: 2026-12-16T00:00:00Z to 2027-01-15T00:00:00Z, 12 GPU-hours{suffix}"
    status = read_status(status_body(budget=budget))
    assert (
        status["experiments"],
        status["campaigns_per_gpu"],
        status["loop_hours"],
        status["gpu_minutes"],
    ) == (
        experiments,
        1,
        None,
        720,
    )

    snapshot = calculate(tmp_path, {"100": run_record(returned=(), gpu_minutes=60)}, status)

    assert (snapshot["status"], snapshot["remaining"], snapshot["loop_hours"]) == ("active", remaining, None)


def test_a_start_only_budget_has_no_time_gpu_or_experiment_limit(tmp_path):
    budget = "Budget: 2026-12-16T00:00:00Z"
    status = read_status(status_body(budget=budget))
    assert (
        status["deadline"],
        status["experiments"],
        status["campaigns_per_gpu"],
        status["loop_hours"],
        status["gpu_minutes"],
    ) == (None, None, 1, None, None)

    snapshot = calculate(tmp_path, {"100": run_record(returned=(), gpu_minutes=10_000)}, status)

    assert (
        snapshot["status"],
        snapshot["deadline"],
        snapshot["remaining"],
        snapshot["gpu_minutes_used"],
        snapshot["remaining_gpu_minutes"],
    ) == ("active", None, None, 10_000, None)


def test_an_explicit_budget_sets_every_limit(tmp_path):
    budget = "Budget: 2026-12-16T00:00:00Z to 2026-12-16T14:30:00Z, 12 GPU-hours, 2 experiments, 4 per pod"
    status = read_status(status_body(budget=budget))
    assert (
        status["deadline"],
        status["experiments"],
        status["campaigns_per_gpu"],
        status["loop_hours"],
        status["gpu_minutes"],
    ) == ("2026-12-16T14:30:00Z", 2, 4, None, 720)

    snapshot = calculate(tmp_path, {"100": run_record(returned=(), gpu_minutes=60)}, status)

    assert (snapshot["status"], snapshot["remaining"], snapshot["remaining_gpu_minutes"]) == (
        "active",
        1,
        660,
    )


@pytest.mark.parametrize(
    "budget",
    [
        "Budget: 2026-12-16T00:00:00Z, 5 per pod",
        "Budget: 2026-12-16T00:00:00Z, 0 per pod",
        "Budget: 2026-12-16T00:00:00Z, 2 experiments, 12 GPU-hours",
        "Budget: 2026-12-16T00:00:00Z, 1 per pod, 2 experiments",
    ],
)
def test_malformed_optional_budget_parts_are_refused(budget):
    with pytest.raises(ValueError):
        read_status(status_body(budget=budget))


def test_active_slugs_list_open_single_target_runs_of_this_budget(tmp_path):
    campaigns = {
        "100": run_record("campaign #5 a", status="queued", returned=()),
        "101": run_record("campaign #5 b x1", status="in_progress", returned=()),
        "102": run_record("campaign #5 c"),
        "103": run_record("campaign #5 d", status="queued", issue="6", returned=()),
        "104": run_record("campaign #5 e", status="queued", created="2026-12-15T23:59:59Z", returned=()),
    }

    assert calculate(tmp_path, campaigns)["active_slugs"] == ["a", "b"]


@pytest.mark.parametrize("title", ["campaign #5 a x2", "campaign #5", "campaign #6 a", "campaign #5 A"])
def test_active_slugs_wait_for_unknown_or_shared_open_runs(tmp_path, title):
    campaigns = {
        "100": run_record("campaign #5 a", status="queued", returned=()),
        "101": run_record(title, status="queued", returned=()),
    }

    assert calculate(tmp_path, campaigns)["active_slugs"] is None
