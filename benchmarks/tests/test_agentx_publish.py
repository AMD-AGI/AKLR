# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Publishing a run replaces only its targets in site-data/agentx, and only main publishes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from agentx import publish, report_all, utils
from agentx.model_config import ConfigError
from agentx_results import REPO, formal_results
from utils import history
from utils.files import read_json, write_json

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


def workflow(name: str) -> dict:
    return yaml.safe_load((REPO / ".github/workflows" / name).read_text())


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
