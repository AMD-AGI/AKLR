# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""References, thresholds and verdicts; report pages, and publishing them into site-data with the reference
and score history."""

from __future__ import annotations

import json

import pytest
from accuracy import judge, publish, report
from accuracy.model_config import DEFAULT_CONFIG, group_path
from accuracy_results import GROUP, REFERENCE, make_plan, make_results, results_with
from utils.files import read_json, write_json
from utils.gh import ConfigError

PASSING = (96.0, [99.0, 97.0, 93.0])
KEY = "/".join(GROUP)
RELATIVE = group_path(*GROUP)


MAIN_RUN = {"event": "schedule", "ref": "refs/heads/main"}


def run(
    tmp_path,
    name,
    *,
    day=2,
    latest=None,
    reference=REFERENCE,
    daily=PASSING,
    commit=None,
    mode="auto",
    trigger=MAIN_RUN,
    revision=None,
):
    """Plan, evaluate (fake) and report one run of glm52-fp8; returns its site directory."""
    root = tmp_path / name
    manifest = make_plan(
        root / "plan",
        latest=latest,
        run_id=name,
        commit=commit or f"{day:040x}",
        force=True,
        mode=mode,
    )
    phases = len(manifest["groups"][0]["phases"])
    make_results(
        root / "plan",
        root / "results",
        reference=reference if phases == 2 else None,
        daily=daily,
        finished_at=f"2026-11-{day:02d}T08:00:00Z",
        revision=revision,
    )
    report.build(
        root / "plan/manifest.json",
        root / "results",
        root / "site",
        "https://run/" + name,
        DEFAULT_CONFIG,
        trigger,
    )
    return root / "site"


def publish_run(tmp_path, section, name, *, day, descends=lambda commit, ancestor: False, **kwargs):
    latest = section / "latest.json"
    site = run(tmp_path, name, day=day, latest=latest if latest.is_file() else None, **kwargs)
    source = {
        "run_id": name,
        "run_url": "https://run/" + name,
        "commit": kwargs.get("commit") or f"{day:040x}",
        **MAIN_RUN,
    }
    return publish.merge(site, section, source, descends=descends)


@pytest.fixture
def planned(tmp_path):
    make_plan(tmp_path / "plan")
    return tmp_path


def test_the_threshold_is_mean_less_three_sigma_or_the_minimum_tolerance(planned):
    reference = judge.build_reference(results_with(planned, reference=REFERENCE), "https://run")
    assert reference["complete"] and reference["repeats"] == 3 and reference["run_url"] == "https://run"
    gsm8k = reference["gsm8k"]
    assert gsm8k["mean"] == pytest.approx(96.2) and gsm8k["sd"] == pytest.approx(0.2)
    assert gsm8k["tolerance"] == 1.0 and gsm8k["threshold"] == pytest.approx(95.2)
    long = reference["niah"]["131072"]
    assert long["sd"] == pytest.approx(0.4) and long["tolerance"] == pytest.approx(2.0)
    noisy = judge.reference_metric([{"status": "ok", "score": s} for s in (90.0, 92.0, 94.0)], 1.0, 3)
    assert noisy["tolerance"] == pytest.approx(6.0) and noisy["threshold"] == pytest.approx(86.0)


def test_a_reference_with_a_failed_repeat_is_incomplete(planned):
    runs = [*REFERENCE[:2], (None, [99.0, 97.0, 93.0])]
    reference = judge.build_reference(results_with(planned, reference=runs))
    assert not reference["complete"] and reference["gsm8k"]["status"] == "failed"
    assert reference["niah"]["8192"]["status"] == "ok"
    assert judge.verdict(results_with(planned, reference=runs), reference)["status"] == "pending"


def test_daily_scores_pass_at_or_above_their_threshold(planned):
    results = results_with(planned, reference=REFERENCE, daily=(95.2, [99.0, 94.0, 91.0]))
    decided = judge.verdict(results, judge.build_reference(results))
    assert decided["gsm8k"]["status"] == "pass" and decided["gsm8k"]["threshold"] == pytest.approx(95.2)
    assert decided["niah"]["32768"]["status"] == "fail" and decided["niah"]["131072"]["status"] == "pass"
    assert decided["niah_status"] == "fail" and decided["status"] == "fail"


def test_no_reference_is_pending_and_a_failed_evaluation_is_an_error(planned):
    results = results_with(planned, daily=(96.0, [None, 97.0, 93.0]))
    decided = judge.verdict(results, None)
    assert decided["gsm8k"] == {
        "score": 96.0,
        "conc": 48,
        "other": {"flexible-extract": 96.0},
        "status": "pending",
    }
    assert (
        decided["niah"]["8192"]["status"] == "error" and "lm-eval exited" in decided["niah"]["8192"]["error"]
    )
    assert decided["status"] == "error"
    assert judge.verdict(results_with(planned, daily=None), None)["status"] == "error"


def test_lengths_beyond_the_context_are_not_applicable(planned):
    results = results_with(planned, reference=REFERENCE, daily=(96.0, [99.0, 97.0, 93.0]))
    results["run"]["max_model_len"] = 65536
    reference = judge.build_reference(results)
    assert reference["niah"]["131072"] == {"status": "n/a"} and reference["complete"]
    decided = judge.verdict(results, reference)
    assert decided["niah"]["131072"] == {"status": "n/a"} and decided["status"] == "pass"


def test_worst_status_order():
    assert judge.worst(["pass", "n/a", "pending"]) == "pending"
    assert judge.worst(["fail", "error"]) == "error"
    assert judge.worst(["n/a"]) == "n/a" and judge.worst([]) == "n/a"


def test_the_report_judges_daily_against_the_reference_it_built(tmp_path):
    site = run(tmp_path, "1")
    (row,) = read_json(site / "manifest.json")["groups"]
    assert row["key"] == KEY and row["status"] == "pass" and row["complete"]
    assert row["reference"]["complete"] and row["reference"] == row["new_reference"]
    assert row["gsm8k"]["threshold"] == pytest.approx(95.2)
    page = (site / RELATIVE / "index.html").read_text()
    assert "GSM8K" in page and "NIAH" in page and "glm52-fp8" in page
    assert len(read_json(site / RELATIVE / "history.json")) == 1
    index = (site / "index.html").read_text()
    assert "AKLR" in index and RELATIVE.as_posix() in index


def test_without_a_reference_the_verdict_is_pending(tmp_path):
    site = run(tmp_path, "1", mode="daily")
    (row,) = read_json(site / "manifest.json")["groups"]
    assert row["status"] == "pending" and row["reference"] is None


def test_a_reference_judges_only_runs_on_the_weights_revision_it_served(tmp_path):
    section = tmp_path / "section"
    first = publish_run(tmp_path, section, "1", day=1, revision="a" * 40)
    assert first["groups"][KEY]["reference"]["weights"]["revision"] == "a" * 40
    same = run(tmp_path, "2", day=2, latest=section / "latest.json", revision="a" * 40)
    (row,) = read_json(same / "manifest.json")["groups"]
    assert row["status"] == "pass" and row["reference"]["run_id"] == "1"
    other = run(tmp_path, "3", day=3, latest=section / "latest.json", mode="daily", revision="b" * 40)
    (row,) = read_json(other / "manifest.json")["groups"]
    assert row["status"] == "pending" and row["reference"] is None


def test_results_from_another_run_are_an_error(tmp_path):
    root = tmp_path / "1"
    make_plan(root / "plan", run_id="1", force=True)
    make_results(root / "plan", root / "results", reference=REFERENCE, daily=PASSING)
    manifest = root / "plan/manifest.json"
    data = read_json(manifest)
    data["run_id"] = "2"
    manifest.write_text(json.dumps(data))
    report.build(manifest, root / "results", root / "site", None, DEFAULT_CONFIG, MAIN_RUN)
    (row,) = read_json(root / "site/manifest.json")["groups"]
    assert row["status"] == "error" and "not '2'" in row["error"] and not row["report"]


def test_publish_keeps_the_reference_and_reuses_it_on_later_days(tmp_path):
    section = tmp_path / "section"
    first = publish_run(tmp_path, section, "1", day=1)
    reference = first["groups"][KEY]["reference"]
    assert reference["complete"] and reference["run_id"] == "1"
    second = publish_run(tmp_path, section, "2", day=2, daily=(94.0, [99.0, 97.0, 93.0]))
    row = second["groups"][KEY]
    assert row["new_reference"] is None and row["reference"] == reference
    assert row["status"] == "fail" and row["gsm8k"]["status"] == "fail"
    assert (section / "runs/1" / RELATIVE / "results.json").is_file()
    assert (section / "runs/2" / RELATIVE / "results.json").is_file()
    history = read_json(section / RELATIVE / "history.json")
    assert [(p["date"], p["status"], p["reference_run"]) for p in history] == [
        ("2026-11-01", "pass", "1"),
        ("2026-11-02", "fail", "1"),
    ]
    summary = read_json(section / "section.json")
    assert summary["id"] == "accuracy" and summary["status_counts"] == {"fail": 1}
    assert summary["last_run"]["run_id"] == "2"
    assert summary["machines"]["mi355x"]["status_counts"] == {"fail": 1}
    assert summary["machines"]["mi355x"]["last_run"]["run_id"] == "2"


def test_a_later_run_of_the_same_date_wins_and_history_keeps_thirty_days(tmp_path):
    history = [{"date": f"2026-10-{day:02d}", "at": f"2026-10-{day:02d}T08:00:00Z"} for day in range(1, 32)]
    point = {"date": "2026-10-31", "at": "2026-10-31T09:00:00Z", "run_id": "late"}
    merged = report.merge_history(history, point)
    assert len(merged) == 30 and merged[0]["date"] == "2026-10-02" and merged[-1]["run_id"] == "late"
    earlier = {"date": "2026-10-31", "at": "2026-10-31T07:00:00Z", "run_id": "early"}
    assert report.merge_history(merged, earlier)[-1]["run_id"] == "late"


def test_a_group_published_from_a_newer_commit_is_kept(tmp_path):
    section = tmp_path / "section"
    publish_run(tmp_path, section, "1", day=1, commit="b" * 40)
    latest = publish_run(
        tmp_path, section, "2", day=2, commit="a" * 40, descends=lambda commit, ancestor: True
    )
    assert latest["groups"][KEY]["source"]["run_id"] == "1"


@pytest.mark.parametrize(
    ("trigger", "source", "reason"),
    [
        ({"event": "pull_request", "ref": "refs/pull/7/merge"}, MAIN_RUN, "PR runs"),
        ({"event": "pull_request_target", "ref": "refs/heads/main"}, MAIN_RUN, "PR runs"),
        ({"event": None, "ref": None}, MAIN_RUN, "unknown trigger"),
        ({"event": "workflow_dispatch", "ref": "refs/heads/feature"}, MAIN_RUN, "only refs/heads/main"),
        (MAIN_RUN, {"event": "pull_request", "ref": "refs/heads/main"}, "PR runs"),
    ],
    ids=["pr", "pr-target", "unknown", "branch", "pr-source"],
)
def test_only_mains_non_pr_runs_are_published(tmp_path, trigger, source, reason):
    site = run(tmp_path, "1", trigger=trigger)
    assert read_json(site / "manifest.json")["trigger"] == trigger
    full = {"run_id": "1", "run_url": "u", "commit": "c" * 40, **source}
    with pytest.raises(ConfigError, match=reason):
        publish.merge(site, tmp_path / "section", full)
    assert not (tmp_path / "section").exists()


def test_a_site_is_published_only_as_its_own_run(tmp_path):
    site = run(tmp_path, "1")
    source = {"run_id": "2", "run_url": "u", "commit": "c" * 40, **MAIN_RUN}
    with pytest.raises(ConfigError, match="the site is of run '1', not '2'"):
        publish.merge(site, tmp_path / "section", source)


def test_the_report_records_the_trigger_from_the_actions_environment(tmp_path, monkeypatch):
    root = tmp_path / "1"
    make_plan(root / "plan", run_id="1", force=True)
    make_results(root / "plan", root / "results", reference=REFERENCE, daily=PASSING)
    monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
    monkeypatch.setenv("GITHUB_REF", "refs/pull/7/merge")
    argv = [
        "--plan",
        str(root / "plan/manifest.json"),
        "--results",
        str(root / "results"),
        "--out",
        str(root / "site"),
    ]
    assert report.main(argv) == 0
    assert read_json(root / "site/manifest.json")["trigger"] == {
        "event": "pull_request",
        "ref": "refs/pull/7/merge",
    }


def test_an_unsafe_run_id_is_refused(tmp_path):
    site = run(tmp_path, "1")
    source = {"run_id": "../x", "run_url": "u", "commit": "c" * 40, **MAIN_RUN}
    with pytest.raises(ConfigError, match="invalid run id"):
        publish.merge(site, tmp_path / "section", source)


def test_rerender_rebuilds_pages_from_the_published_results(tmp_path):
    section = tmp_path / "section"
    publish_run(tmp_path, section, "1", day=1)
    page = section / RELATIVE / "index.html"
    page.write_text("stale")
    (section / "index.html").write_text("stale")
    latest = publish.rerender(section)
    assert latest["groups"][KEY]["status"] == "pass" and latest["groups"][KEY]["reference"]["run_id"] == "1"
    assert page.read_text() != "stale" and (section / "index.html").read_text() != "stale"
    assert read_json(section / "section.json")["status_counts"] == {"pass": 1}


def test_rerender_judges_only_against_a_reference_of_the_runs_key(tmp_path):
    """A failed rebuild leaves the previous key's reference published; it must not judge the new key's run."""
    section = tmp_path / "section"
    publish_run(tmp_path, section, "1", day=1)
    path = section / RELATIVE / "results.json"
    results = read_json(path)
    results["run"]["reference_key"] = "f" * 64
    results["phases"].pop("reference")
    write_json(path, results)
    row = publish.rerender(section)["groups"][KEY]
    assert row["status"] == "pending" and row["gsm8k"]["status"] == "pending"
    assert row["reference"]["run_id"] == "1"


def test_publish_keeps_the_previous_state_in_history_without_the_run_archive(tmp_path):
    section = tmp_path / "section"
    publish_run(tmp_path, section, "1", day=1)
    publish_run(tmp_path, section, "2", day=2, daily=(94.0, [99.0, 97.0, 93.0]))
    snapshot = section / "history/1"
    assert read_json(snapshot / "section.json")["last_run"]["run_id"] == "1"
    assert read_json(snapshot / "latest.json")["groups"][KEY]["status"] == "pass"
    assert [p["run_id"] for p in read_json(snapshot / RELATIVE / "history.json")] == ["1"]
    assert (snapshot / RELATIVE / "index.html").is_file() and not (snapshot / "runs").exists()
    assert not (snapshot / "history").exists()
    assert 'href="../../../index.html?lang=en"' in (snapshot / "index.html").read_text()
    (snapshot / "index.html").write_text("stale")
    assert publish.rerender_main([str(section)]) == 0
    assert 'href="../../../index.html?lang=en"' in (snapshot / "index.html").read_text()
    assert read_json(section / "latest.json")["groups"][KEY]["status"] == "fail"


def test_a_past_state_this_code_cannot_read_keeps_its_pages(tmp_path, capsys):
    section = tmp_path / "section"
    publish_run(tmp_path, section, "1", day=1)
    publish_run(tmp_path, section, "2", day=2)
    (section / "history/1/latest.json").write_text(json.dumps({"schema": 0}))
    (section / "history/1/index.html").write_text("old")
    assert publish.rerender_main([str(section)]) == 0
    assert (section / "history/1/index.html").read_text() == "old"
    assert "kept the pages of history/1" in capsys.readouterr().err
