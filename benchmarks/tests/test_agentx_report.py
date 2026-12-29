# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Report failures reach the actual workflow check without GPU or network access; publishing a run replaces only
its targets in site-data/agentx, and only main publishes."""

from __future__ import annotations

import copy
import inspect
import json
import os
import re
import shutil
import subprocess
from html import escape
from pathlib import Path

import pytest
import yaml
from agentx import pipeline, publish, report_all, serving_config, utils
from agentx.model_config import ConfigError
from agentx_results import REPO, formal_results
from utils import history
from utils.files import read_json, write_json


def workflow(name: str) -> dict:
    return yaml.safe_load((REPO / ".github/workflows" / name).read_text())


class ReportOutcomeCase:
    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.root = root
        self.results_dir = self.root / "results"
        self.relative = utils.target_path("fixture", "fixture-gpu", "sglang")
        selection = serving_config.seal_selection(
            {
                "points": ["tp8:1", "tp8:2"],
                "policy": serving_config.POLICY,
                "duration": None,
                "points_requested": None,
            }
        )
        self.results_path = self.results_dir / self.relative / "results.json"
        self.results = {
            "schema": 4,
            "model": {"id": "fixture", "display_name": "Fixture"},
            "target": {"id": "fixture-gpu"},
            "framework": {"id": "sglang"},
            "run": {
                "id": "fixture-run",
                "mode": "live",
                "aklr_mode": "enabled",
                "completed": True,
                "points_expected": 2,
                "serving_sha256": "a" * 64,
                "attempt_id": "fixture-attempt",
                "finished_at": "2026-01-01T00:00:00Z",
                "point_policy": serving_config.POLICY,
                "selection": selection,
            },
            "points": [
                {
                    "arm": "tp8",
                    "conc": conc,
                    "status": "ok",
                    "tput_per_gpu": 100,
                    "p90_full_response_intvty": 20,
                    "raw_data": {
                        "request_metrics": {
                            "latency": {"full_response_itl": {"p90": 0.05}},
                        }
                    },
                }
                for conc in (1, 2)
            ],
        }
        self.results["control"] = copy.deepcopy(self.results)
        self.results["control"]["run"]["aklr_mode"] = "disabled"
        write_json(self.results_path, self.results)
        self.plan = {
            "schema": 4,
            "run_id": "fixture-run",
            "targets": [
                {
                    "model": self.results["model"],
                    "target": self.results["target"],
                    "framework": self.results["framework"],
                    "status": "resolved",
                    "serving_sha256": "a" * 64,
                    "point_ids": ["tp8:1", "tp8:2"],
                    "point_policy": serving_config.POLICY,
                    "selection_manifest_sha256": selection["manifest_sha256"],
                }
            ],
        }
        self.workflow = workflow("agentx-ci.yaml")
        self.check_step = self.workflow["jobs"]["report"]["steps"][-1]
        self.site_count = 0
        # Rendering the target page is independent of plan/result validation and CI outcomes.
        monkeypatch.setattr(report_all, "write_report", lambda *_args, **_kwargs: None)

    def render(self, previous=None):
        self.site_count += 1
        site = self.root / f"run-{self.site_count}" / "site"
        manifest = report_all.collect(
            self.plan,
            self.results_dir,
            site,
            previous or report_all.PreviousSite(None),
            "https://example.invalid/repo",
            REPO,
        )
        assert (site / "index.html").is_file()
        assert read_json(site / "manifest.json") == manifest
        return site, manifest["targets"][0]

    def check(self, site, *, download_outcome="success"):
        if not shutil.which("bash") or not shutil.which("jq"):
            pytest.skip("the workflow outcome check requires bash and jq")
        return subprocess.run(
            ["bash", "-e", "-o", "pipefail", "-c", self.check_step["run"]],
            env={
                **os.environ,
                "RUNNER_TEMP": str(site.parent),
                "RESULTS_DOWNLOAD_OUTCOME": download_outcome,
            },
            capture_output=True,
            text=True,
        ).returncode

    def previous_site(self):
        previous = self.root / "previous"
        manifest = copy.deepcopy(self.plan)
        manifest["targets"][0].update(status="failed", failure_stage="report")
        write_json(previous / "manifest.json", manifest)
        write_json(previous / self.relative / "results.json", self.results)
        return report_all.PreviousSite(previous)


@pytest.fixture
def case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ReportOutcomeCase:
    return ReportOutcomeCase(tmp_path, monkeypatch)


@pytest.mark.parametrize(
    ("statuses", "status", "ok"),
    [
        (["ok"] * 4, "ok", 4),
        (["ok", "failed", "failed", "failed"], "partial", 1),
        (["failed"] * 4, "failed", 0),
    ],
    ids=["ok", "partial", "failed"],
)
def test_measurement_outcomes_do_not_fail_the_report_check(case, statuses, status, ok):
    current = copy.deepcopy(case.results)
    points = current["control"]["points"] + current["points"]
    for point, outcome in zip(points, statuses):
        point.update(status=outcome, error="measurement failed" if outcome == "failed" else None)
    write_json(case.results_path, current)
    site, target = case.render()
    assert target["status"] == status
    assert (target["points_ok"], target["points_total"]) == (ok, 4)
    assert target["failure_stage"] is None
    assert case.check(site) == 0


def test_resolution_failure_fails_after_saving_the_report(case):
    error = "upstream <duration> changed & no recipe was selected"
    case.plan["targets"][0].update(status="resolve-failed", error=error)
    site, target = case.render()
    assert target["status"] == "resolve-failed"
    assert target["failure_stage"] == "plan"
    assert not target["report"]
    assert target["error"] == error
    html = (site / "index.html").read_text()
    assert escape(error) not in html
    assert error not in html
    assert "../index.html" not in html
    assert case.check(site, download_outcome="skipped") == 1


def test_missing_results_fail_after_saving_the_report(case):
    case.results_path.unlink()
    site, target = case.render()
    assert target["failure_stage"] == "report"
    assert case.check(site) == 1


@pytest.mark.parametrize("is_json", [False, True], ids=["invalid-json", "another-run"])
def test_invalid_results_fail_after_saving_the_report(case, is_json):
    invalid = copy.deepcopy(case.results)
    invalid["run"]["id"] = "another-run"
    case.results_path.write_text(json.dumps(invalid) if is_json else "{invalid JSON")
    site, target = case.render()
    assert target["failure_stage"] == "report"
    assert case.check(site) == 1


@pytest.mark.parametrize(
    "invalid", ["missing-control", "empty-control", "enabled-label", "disabled-label", "mode"]
)
def test_missing_or_invalid_modes_fail_the_report_check(case, invalid):
    current = copy.deepcopy(case.results)
    if invalid == "missing-control":
        current.pop("control")
    elif invalid == "empty-control":
        current["control"] = None
    elif invalid == "enabled-label":
        current["run"]["aklr_mode"] = "disabled"
    elif invalid == "disabled-label":
        current["control"]["run"]["aklr_mode"] = "enabled"
    else:
        current["control"]["run"]["mode"] = "mock"
    write_json(case.results_path, current)
    site, target = case.render()
    assert target["status"] == "failed"
    assert target["failure_stage"] == "report"
    assert case.check(site) == 1


@pytest.mark.parametrize("kept", [0, 1])
def test_an_empty_or_partial_mode_keeps_successful_measurements(case, kept):
    current = copy.deepcopy(case.results)
    current["control"]["points"] = current["control"]["points"][:kept]
    current["control"]["run"]["completed"] = False
    write_json(case.results_path, current)
    site, target = case.render()
    assert target["status"] == "partial"
    assert (target["points_ok"], target["points_total"]) == (2 + kept, 4)
    assert target["failure_stage"] is None
    assert case.check(site) == 0


def unreadable(_path):
    raise PermissionError("cannot read results")


def test_unreadable_results_are_saved_as_a_report_failure(case):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(report_all, "read_json", unreadable)
        site, target = case.render()
    assert target["error"] == "cannot read results"
    assert target["failure_stage"] == "report"
    assert case.check(site) == 1


def test_failed_download_is_not_hidden_by_usable_results(case):
    site, target = case.render()
    assert target["status"] == "ok"
    assert case.check(site, download_outcome="failure") == 1
    download = next(
        step for step in case.workflow["jobs"]["report"]["steps"] if step.get("id") == "download_results"
    )
    assert download["continue-on-error"]
    assert case.check_step["env"]["RESULTS_DOWNLOAD_OUTCOME"] == "${{ steps.download_results.outcome }}"


@pytest.mark.parametrize(("status", "stage"), [("resolve-failed", "plan"), ("resolved", "report")])
def test_historical_results_do_not_hide_current_plan_or_report_errors(case, status, stage):
    previous = case.previous_site()
    case.results_path.unlink()
    case.plan["targets"][0]["status"] = status
    site, target = case.render(previous)
    assert target["report"]
    assert target["points_ok"] == 4
    assert target["failure_stage"] == stage
    assert case.check(site) == 1


def test_unselected_history_does_not_repeat_an_old_failure(case):
    previous = case.previous_site()
    case.plan["targets"] = []
    site, target = case.render(previous)
    assert target["status"] == "not-run"
    assert target["failure_stage"] is None
    assert case.check(site, download_outcome="skipped") == 0


def test_outcome_check_follows_the_upload_and_publish_accepts_a_failed_report_job(case):
    steps = case.workflow["jobs"]["report"]["steps"]
    upload = next(i for i, step in enumerate(steps) if step.get("id") == "site_artifact")
    assert upload < len(steps) - 1
    publish_condition = case.workflow["jobs"]["publish"]["if"]
    assert "!cancelled()" in publish_condition
    assert "needs.report.outputs.site_ready == 'true'" in publish_condition
    assert "success()" not in publish_condition
    assert "needs.report.result" not in publish_condition


def test_the_local_pipeline_passes_the_report_builder_only_what_it_takes():
    """pipeline's report step calls report_all.build by keyword: one it does not take fails every local pipeline run
    after its sweep (it passed config after the builder dropped it)."""
    source = inspect.getsource(pipeline)
    call = source[source.index("report_all.build(") :]
    call = call[: call.index("\n        )\n")]
    passed = re.findall(r"^\s+(\w+)=", call, re.M)
    assert passed and set(passed) <= set(inspect.signature(report_all.build).parameters)


@pytest.mark.parametrize(
    ("framework", "switch"), [("sglang", "AKLR_PLUGIN_SGLANG"), ("vllm", "AKLR_PLUGIN_VLLM")]
)
@pytest.mark.parametrize(
    ("enabled", "disabled", "paired"), [("1", "0", True), ("1", "1", False), (None, None, True)]
)
def test_the_aiter_provider_switch_is_one_of_the_mode_switches(framework, switch, enabled, disabled, paired):
    """AKLR_PLUGIN_AITER is set with the framework's plugin switch: the off/on pairing removes it with the other
    mode switches, so the modes still pair, and rejects a value the plugin switch does not have. Results recorded
    before AgentX set it (no such variable) pair as before."""
    from agentx import performance_analysis
    from agentx_results import legacy_results

    results = legacy_results("fixture-run")
    for mode, value, on in ((results, enabled, "1"), (results["control"], disabled, "0")):
        measurement = mode["points"][0]["measurement"]
        measurement["client_env"] = {"FRAMEWORK": framework}
        measurement["launch"]["env"] = {switch: on, "AKLR_PLUGIN": on}
        if value is not None:
            measurement["launch"]["env"]["AKLR_PLUGIN_AITER"] = value
    error = performance_analysis.aklr_pairing_error(results)
    assert error == (None if paired else "AKLR mode switches do not match their labels.")


@pytest.mark.parametrize(("disabled", "paired"), [("1", True), ("0", False)])
def test_results_recorded_on_main_pair_by_the_switch_names_there(disabled, paired):
    """Results recorded on main carry AKLR_DISABLE (on at 1) and AKLR_<FRAMEWORK>_PLUGIN: they pair as before."""
    from agentx import performance_analysis
    from agentx_results import legacy_results

    results = legacy_results("fixture-run")
    for mode, on, off in ((results, "1", "0"), (results["control"], "0", disabled)):
        measurement = mode["points"][0]["measurement"]
        measurement["client_env"] = {"FRAMEWORK": "sglang"}
        measurement["launch"]["env"] = {
            "AKLR_SGLANG_PLUGIN": on,
            "AKLR_AITER_PLUGIN": on,
            "AKLR_DISABLE": off,
        }
    error = performance_analysis.aklr_pairing_error(results)
    assert error == (None if paired else "AKLR mode switches do not match their labels.")


RUNS = [("alpha", "mi355x", "sglang"), ("alpha", "mi355x", "vllm"), ("beta", "mi355x", "sglang")]


def write_config(path: Path, runs: list[tuple[str, str, str]]) -> Path:
    models: dict = {}
    for model_id, target_id, framework_id in runs:
        targets = models.setdefault(model_id, {"targets": {}})["targets"]
        targets.setdefault(target_id, {"frameworks": {}})["frameworks"][framework_id] = {}
    path.write_text(yaml.safe_dump({"models": models}))
    return path


def entry(key: tuple[str, str, str], status: str = "ok") -> dict:
    model_id, target_id, framework_id = key
    return {
        "model": {"id": model_id, "display_name": model_id.title()},
        "target": {"id": target_id},
        "framework": {"id": framework_id},
        "status": status,
        "report": status == "ok",
    }


def write_site(root: Path, run_id: str, items: list[dict]) -> Path:
    for item in items:
        if item["report"]:
            key = (item["model"]["id"], item["target"]["id"], item["framework"]["id"])
            page = root / utils.target_path(*key) / "index.html"
            page.parent.mkdir(parents=True)
            page.write_text(run_id)
    write_json(
        root / "manifest.json",
        {"schema": utils.SCHEMA, "run_id": run_id, "generated_at": "now", "targets": items},
    )
    return root


def source(run_id: str) -> dict:
    return {
        "run_id": run_id,
        "run_url": f"https://github.com/o/r/actions/runs/{run_id}",
        "commit": run_id * 8,
        "ref": "refs/heads/main",
        "event": "schedule",
    }


def page(section: Path, key: tuple[str, str, str]) -> str | None:
    path = section / utils.target_path(*key) / "index.html"
    return path.read_text() if path.is_file() else None


@pytest.fixture
def published(tmp_path: Path) -> tuple[Path, Path]:
    """A section that a full run "1" published, and the config enabling RUNS."""
    config = write_config(tmp_path / "agentx.yaml", RUNS)
    section = tmp_path / "site-data" / "agentx"
    site = write_site(tmp_path / "run-1", "1", [entry(key) for key in RUNS])
    publish.merge(site, section, source("1"), config=config)
    return section, config


def test_a_run_replaces_only_its_targets(tmp_path, published):
    section, config = published
    site = write_site(tmp_path / "run-2", "2", [entry(RUNS[1])])
    manifest = publish.merge(site, section, source("2"), config=config)
    assert [page(section, key) for key in RUNS] == ["1", "2", "1"]
    assert [item["source"]["run_id"] for item in manifest["targets"]] == ["1", "2", "1"]
    assert read_json(section / "manifest.json") == manifest
    summary = read_json(section / "section.json")
    assert (summary["id"], summary["path"], summary["last_run"]) == ("agentx", "index.html", source("2"))
    assert (summary["targets"], summary["status_counts"]) == (3, {"ok": 3})
    # the dashboard's machine switch: the machine's targets, and the newest run that wrote one
    mi355x = summary["machines"]["mi355x"]
    assert (mi355x["targets"], mi355x["status_counts"]) == (3, {"ok": 3})
    assert mi355x["last_run"] == {key: source("2")[key] for key in ("run_id", "run_url", "commit")}
    assert list(summary["machines"]) == ["mi355x"]
    index = (section / "index.html").read_text()
    assert 'href="https://github.com/o/r/commit/22222222"><code>22222222</code>' in index
    assert index.count('href="../index.html"') == 2


def test_section_lists_the_main_commits_of_its_targets(tmp_path, published):
    section, config = published
    assert read_json(section / "section.json")["commits"] == ["11111111"]
    site = write_site(tmp_path / "run-2", "2", [entry(RUNS[1])])
    publish.merge(site, section, source("2"), config=config)
    assert read_json(section / "section.json")["commits"] == ["11111111", "22222222"]


def test_a_failed_target_replaces_its_previous_report(tmp_path, published):
    section, config = published
    site = write_site(tmp_path / "run-2", "2", [{**entry(RUNS[0], status="failed"), "error": "boom"}])
    manifest = publish.merge(site, section, source("2"), config=config)
    assert page(section, RUNS[0]) is None
    assert [item["status"] for item in manifest["targets"]] == ["failed", "ok", "ok"]
    assert read_json(section / "section.json")["status_counts"] == {"failed": 1, "ok": 2}
    index = (section / "index.html").read_text()
    assert '<a href="https://github.com/o/r/actions/runs/2" title="boom">Failed</a>' in index


def test_targets_no_longer_enabled_are_removed(tmp_path, published):
    section, _ = published
    config = write_config(tmp_path / "fewer.yaml", RUNS[:2])
    site = write_site(tmp_path / "run-2", "2", [entry(RUNS[0])])
    manifest = publish.merge(site, section, source("2"), config=config)
    keys = [(i["model"]["id"], i["target"]["id"], i["framework"]["id"]) for i in manifest["targets"]]
    assert keys == RUNS[:2]
    assert not (section / "models" / "beta").exists()


def test_a_previous_schema_starts_a_fresh_section(tmp_path, published):
    section, config = published
    stale = read_json(section / "manifest.json") | {"schema": utils.SCHEMA - 1}
    write_json(section / "manifest.json", stale)
    site = write_site(tmp_path / "run-2", "2", [entry(RUNS[2])])
    manifest = publish.merge(site, section, source("2"), config=config)
    assert len(manifest["targets"]) == 1
    assert [page(section, key) for key in RUNS] == [None, None, "2"]


def test_a_target_outside_the_config_is_refused(tmp_path, published):
    section, config = published
    before = (section / "manifest.json").read_text()
    site = write_site(tmp_path / "run-2", "2", [entry(("gamma", "mi355x", "sglang"))])
    with pytest.raises(ConfigError, match="gamma/mi355x/sglang"):
        publish.merge(site, section, source("2"), config=config)
    assert (section / "manifest.json").read_text() == before


def test_cli_records_the_run_source(tmp_path, published, capsys):
    section, config = published
    site = write_site(tmp_path / "run-2", "2", [entry(RUNS[0])])
    argv = ["--site", str(site), "--config", str(config), "--run-id", "2"]
    argv += ["--run-url", source("2")["run_url"], "--commit", "2" * 8, "--ref", "refs/heads/main"]
    argv += ["--event", "schedule", "--section", str(section)]
    assert publish.main(argv) == 0
    assert "alpha/mi355x/sglang: ok from run 2" in capsys.readouterr().out
    assert json.loads((section / "section.json").read_text())["last_run"] == source("2")


def test_only_main_schedules_and_manual_runs_publish():
    jobs = workflow("agentx-ci.yaml")["jobs"]
    assert "pages" not in jobs
    assert all("pages" not in job.get("permissions", {}) for job in jobs.values())
    rendered = next(step for step in jobs["report"]["steps"] if "agentx report" in step.get("run", ""))
    assert "--baseline" not in rendered["run"]
    job = jobs["publish"]
    assert "github.ref == 'refs/heads/main'" in job["if"]
    assert "pull_request" not in job["if"]
    assert job["environment"] == "agentx-bot"
    token = next(
        step for step in job["steps"] if step.get("uses", "").startswith("actions/create-github-app-token")
    )
    assert token["with"]["app-id"] == "${{ secrets.AKLR_AGENTX_BOT_APP_ID }}"
    assert token["with"]["private-key"] == "${{ secrets.AKLR_AGENTX_BOT_PRIVATE_KEY }}"
    publish = next(step for step in job["steps"] if "commit_site_data.sh agentx" in step.get("run", ""))
    assert publish["env"]["BOT_LOGIN"] == "${{ vars.AKLR_AGENTX_BOT_LOGIN }}"
    assert "concurrency" not in job
    runs = [step.get("run", "") for step in job["steps"]]
    checkout = next(step for step in job["steps"] if step.get("uses", "").startswith("actions/checkout"))
    assert checkout["with"]["ref"] == "${{ github.sha }}"
    check = runs.index('git merge-base --is-ancestor "$GITHUB_SHA" origin/main')
    assert check < next(i for i, run in enumerate(runs) if "commit_site_data.sh agentx" in run)


def test_the_site_workflow_deploys_only_after_main_runs():
    site = workflow("site.yaml")
    run = site[True]["workflow_run"]
    assert (run["workflows"], run["types"], run["branches"]) == (
        [
            "AKLR-agentx-ci",
            "AKLR-e2e-perf-ci",
            "AKLR-mono-ci",
            "AKLR-accuracy-ci",
            "AKLR-site-render",
            "AKLR-crystal-site-data",
        ],
        ["completed"],
        ["main"],
    )
    assert workflow("agentx-ci.yaml")["name"] == "AKLR-agentx-ci"
    assert workflow("e2e-perf-ci.yaml")["name"] == "AKLR-e2e-perf-ci"
    assert workflow("mono-ci.yaml")["name"] == "AKLR-mono-ci"
    assert workflow("accuracy-ci.yaml")["name"] == "AKLR-accuracy-ci"
    assert workflow("site-render.yaml")["name"] == "AKLR-site-render"
    build, deploy = site["jobs"]["build"], site["jobs"]["deploy"]
    assert "github.event.workflow_run.event" in build["if"]
    assert build["permissions"] == {"contents": "read"}
    data = next(step for step in build["steps"] if step.get("id") == "data")
    assert "[[ $status == 2 ]]" in data["run"]
    assert 'exit "$status"' in data["run"]
    # deploy-pages in its own job: right after the upload, the run's artifact list can still miss it.
    assert any(step.get("uses", "").startswith("actions/upload-pages-artifact") for step in build["steps"])
    assert deploy["needs"] == "build" and deploy["if"] == "needs.build.outputs.exists == 'true'"
    assert deploy["permissions"] == {"pages": "write", "id-token": "write"}
    assert [step.get("uses", "").split("@")[0] for step in deploy["steps"]] == ["actions/deploy-pages"]


def stored_target(section: Path, results: dict, files: dict[str, dict], **fields) -> dict:
    """A section holding one target that shows results, with its stored baselines and report."""
    key = report_all.target_key(results)
    folder = section / utils.target_path(*key)
    for name, data in {"results.json": results, **files}.items():
        write_json(folder / name, data)
    item = {**entry(key), "failure_stage": None, "error": None, "source": source("2"), **fields}
    write_json(
        section / "manifest.json",
        {"schema": utils.SCHEMA, "run_id": "2", "generated_at": "now", "targets": [item]},
    )
    return item


@pytest.fixture
def rendered(monkeypatch) -> list[tuple]:
    calls = []

    def record(shown, baseline, _out, *_args, notice=None):
        calls.append((shown["run"]["id"], baseline and baseline["run"]["id"], notice))

    monkeypatch.setattr(publish, "write_report", record)
    return calls


@pytest.mark.parametrize(
    ("promoted", "compared"),
    [("2", "1"), ("1", None)],
    ids=["run-promoted-to-baseline", "baseline-kept"],
)
def test_rerender_compares_with_the_baseline_the_page_was_published_against(
    tmp_path, rendered, promoted, compared
):
    files = {"baseline-pareto.json": formal_results(promoted)}
    if compared:
        files["compared-baseline.json"] = formal_results(compared)
    stored_target(tmp_path, formal_results("2"), files)
    publish.rerender(tmp_path)
    assert rendered == [("2", "1", None)]


def test_rerender_keeps_a_page_whose_comparison_baseline_was_replaced(tmp_path, rendered):
    files = {"baseline-pareto.json": formal_results("2"), "report.json": {"history": {"commits": []}}}
    stored_target(tmp_path, formal_results("2"), files)
    publish.rerender(tmp_path)
    assert rendered == []


def test_rerender_shows_history_without_a_baseline_when_the_run_left_no_results(tmp_path, rendered):
    files = {"compared-baseline.json": formal_results("0")}
    stored_target(tmp_path, formal_results("2"), files, status="failed", failure_stage="report", error="boom")
    manifest = publish.rerender(tmp_path)
    [(shown, baseline, notice)] = rendered
    assert (shown, baseline) == ("2", None) and "boom" in notice["en"]
    assert manifest["targets"][0]["error"] == "boom"


def test_rerender_refreshes_the_error_of_an_incomplete_run(tmp_path, rendered):
    results = formal_results("2")
    results["points"] = results["points"][:2]
    stored_target(tmp_path, results, {}, status="partial", error="old generic error")
    manifest = publish.rerender(tmp_path)
    assert "tp1 c3" in manifest["targets"][0]["error"]
    assert manifest["targets"][0]["points_ok"] == 5


def past_states(section: Path) -> list[str]:
    return sorted(path.name for path in (section / "history").iterdir())


def test_a_new_run_keeps_the_previous_state_in_history(tmp_path, published):
    section, config = published
    publish.merge(write_site(tmp_path / "run-2", "2", [entry(RUNS[1])]), section, source("2"), config=config)
    past = section / "history" / "1"
    assert json.loads((past / "section.json").read_text())["last_run"] == source("1")
    assert (page(past, RUNS[1]), page(section, RUNS[1])) == ("1", "2")
    assert 'href="../../../index.html"' in (past / "index.html").read_text()
    assert not (past / "history").exists()
    publish.merge(write_site(tmp_path / "run-2b", "2", [entry(RUNS[0])]), section, source("2"), config=config)
    assert past_states(section) == ["1"]


def test_history_keeps_the_newest_past_states(tmp_path, published, monkeypatch):
    monkeypatch.setattr(history, "KEEP", 2)
    section, config = published
    for run_id in "234":
        site = write_site(tmp_path / f"run-{run_id}", run_id, [entry(RUNS[0])])
        publish.merge(site, section, source(run_id), config=config)
    assert past_states(section) == ["2", "3"]


def test_rerender_rebuilds_the_past_states_too(tmp_path, published, capsys):
    section, config = published
    publish.merge(write_site(tmp_path / "run-2", "2", [entry(RUNS[1])]), section, source("2"), config=config)
    (section / "history/1/index.html").write_text("stale")
    assert publish.rerender_main([str(section)]) == 0
    assert 'href="../../../index.html"' in (section / "history/1/index.html").read_text()
    assert "history/1: re-rendered" in capsys.readouterr().out


def test_a_past_state_this_code_cannot_read_keeps_its_pages(tmp_path, published, capsys):
    section, config = published
    publish.merge(write_site(tmp_path / "run-2", "2", [entry(RUNS[1])]), section, source("2"), config=config)
    write_json(section / "history/1/manifest.json", {"schema": 0})
    (section / "history/1/index.html").write_text("old")
    assert publish.rerender_main([str(section)]) == 0
    assert (section / "history/1/index.html").read_text() == "old"
    assert "kept the pages of history/1" in capsys.readouterr().err
