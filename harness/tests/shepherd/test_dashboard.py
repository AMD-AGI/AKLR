import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))
import publish_dashboard as publisher
from campaign import dashboard

REQUEST = {
    "issue": 6,
    "goal": "Reach 1.05×",
    "baseline_sha": "a" * 40,
    "targets": [
        {"slug": slug, "mode": "reoptimize", "schema": "aklr/op.json", "points": [{"m": m}], "gpus": 8}
        for slug, m in (("small", 1), ("large", 100), ("other", 200))
    ],
}


def test_shared_pod_updates_only_the_active_target_and_ignores_old_signals():
    runs = {
        42: {
            "slugs": ["small", "large"],
            "attempt": 2,
            "status": "in_progress",
            "workload_id": "pod-42",
            "gpus": 8,
        }
    }
    signals = [(42, 1, 1, "running"), (42, 2, 0, "validating"), (42, 2, 0, "running")]
    body = dashboard.render(REQUEST, {}, runs, signals, "org/project")
    assert body == dashboard.render(REQUEST, {}, runs, signals[::-1], "org/project")
    assert body.count("/blob/" + "a" * 40 + "/aklr/op.json") == 3
    assert "https://github.com/org/project/actions/runs/42" in body
    assert "training/detail?id=pod-42" in body and "8 GPU" in body
    assert body.count("| Validating |") == 1
    assert body.count("| Assigned |") == 1
    assert body.count("| Pending |") == 1
    assert "| Running |" not in body and "0 Running · 1 Validating" in body
    signals.append((42, 2, 1, "running"))
    next_body = dashboard.render(REQUEST, {}, runs, signals, "org/project")
    assert "1 Pending · 0 Assigned · 1 Running · 0 Validating · 1 Awaiting review" in next_body
    assert "| Validating |" not in next_body and next_body.count("| Running |") == 1


def test_publication_skips_identical_snapshot_and_ignores_other_authors():
    writes = []

    class Client:
        def request(self, method, path, data=None):
            if method == "GET":
                return [
                    {"id": 1, "user": {"login": "owner"}, "body": publisher.MARKER},
                    {"id": 2, "user": {"login": "github-actions[bot]"}, "body": publisher.MARKER + "old"},
                ]
            writes.append((method, path, data))

    publisher.publish(Client(), 6, publisher.MARKER + "old")
    assert writes == []
    publisher.publish(Client(), 6, publisher.MARKER + "new")
    assert writes == [("PATCH", "/issues/comments/2", {"body": publisher.MARKER + "new"})]


def test_measurements_require_the_same_baseline_and_target(monkeypatch):
    import json

    validation = {
        "base": REQUEST["baseline_sha"],
        "head": "b" * 40,
        "points": [{"axes": {"m": 1}, "accuracy": "passed", "original_ms": 0.022, "delivered_ms": 0.020}],
        "scored": {"original": {"geomean": 1.1}},
    }
    result = {
        "issue": "6",
        "stage": "validated",
        "head": validation["head"],
        "validation": validation,
        "target": {"schema": "aklr/op.json", "points": [{"m": 1}]},
    }
    monkeypatch.setattr(dashboard, "artifacts", lambda _: [])
    monkeypatch.setattr(
        dashboard.manager, "read_artifact_files", lambda *_: {"result.json": json.dumps(result)}
    )
    runs = {42: {"slugs": ["small"], "attempt": 1, "status": "completed"}}
    report = {
        "results": {
            "small": {
                "status": "Goal met",
                "comparison": "original",
                "best": {"run_id": 42, "attempt": 1, "index": 0},
            }
        }
    }
    body = dashboard.render(REQUEST, report, runs, [], "org/project")
    assert "| Goal met | 1.100× |" in body and "22.000 → 20.000" in body
    validation["base"] = "c" * 40
    body = dashboard.render(REQUEST, report, runs, [], "org/project")
    assert "| Goal met |" not in body and "1.100×" not in body


def test_refresh_keeps_the_first_plan_visible_during_a_later_dispatch(monkeypatch):
    records = [
        {"created_at": time, "workflow_run": {"id": run}, "expired": False}
        for time, run in [("2026-12-17T06:21:33Z", 1), ("2026-12-17T06:30:50Z", 2)]
    ]

    def fetch(path, field, query):
        if field == "artifacts":
            return (records,)
        assert query["created"] == ">=2026-12-17T06:21:33Z"
        return ([],)

    monkeypatch.setattr(dashboard, "fetch_paginated_items", fetch)
    monkeypatch.setattr(publisher, "fetch_paginated_items", fetch)
    dashboard.snapshot(None, 6, lambda since: publisher.events(6, publisher.KERNEL, since))
    records.reverse()
    dashboard.snapshot(None, 6, lambda since: publisher.events(6, publisher.KERNEL, since))


def test_playbooks_receive_only_their_events_including_legacy_kernel_runs(monkeypatch):
    history = [
        {"display_title": f"dashboard #6 42-1 0 {phase}", "actor": {"login": "github-actions[bot]"}}
        for phase in ("ready", "running optimize-and-deliver-kernels", "review book-verify")
    ]
    monkeypatch.setattr(publisher, "fetch_paginated_items", lambda *_: (history,))
    assert list(publisher.events(6, "book-verify", "start")) == [(42, 1, 0, "review")]
    assert list(publisher.events(6, publisher.KERNEL, "start")) == [
        (42, 1, 0, "ready"),
        (42, 1, 0, "running"),
    ]
