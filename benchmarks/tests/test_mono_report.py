# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The report sets AKLR's mono kernel against the framework's; publishing keeps good results over worse ones."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml
from mono import plan, publish, report, runtime, sweep
from mono.config import DEFAULT_CONFIG

PRO, ONLY, MUSE = "dsv4pro-fp4/mi355x/sglang", "dsv41flash-fp4/mi355x/sglang", "musespark-fp4/mi355x/vllm"
GLM = "glm53-fp8/mi355x/sglang"


def group_dir(key: str) -> Path:
    model, target, framework = key.split("/")
    return Path("models") / model / "targets" / target / "frameworks" / framework


@pytest.fixture
def planned(tmp_path):
    """A plan of DeepSeek-V4-Pro and Muse Spark (both sides), GLM-5.3 FP8 (its framework side a known failure),
    and V4.1 Flash without its framework side (AKLR's side only)."""
    config = tmp_path / "config"
    shutil.copytree(Path(DEFAULT_CONFIG).parent / "recipes", config / "recipes")
    data = yaml.safe_load(Path(DEFAULT_CONFIG).read_text())
    data["models"]["glm53-fp8"]["targets"]["mi355x"]["frameworks"]["sglang"]["known_failing"] = {
        "side": "baseline",
        "reason": "power-of-two draft widths only",
    }
    (config / "mono.yaml").write_text(yaml.safe_dump(data))
    recipe = config / "recipes/DeepSeek/mi355x/sglang/serving.dsv41flash-fp4.json"
    data = json.loads(recipe.read_text())
    del data["sides"]["baseline"]
    recipe.write_text(json.dumps(data))
    argv = ["--commit", "c" * 40, "--out", str(tmp_path / "plan"), "--run-id", "1"]
    models = "dsv4pro-fp4,dsv41flash-fp4,musespark-fp4,glm53-fp8"
    assert plan.main([*argv, "--config", str(config / "mono.yaml"), "--models", models]) == 0
    return tmp_path / "plan"


def measure(planned: Path, out: Path, tput: dict[str, dict[str, float | None]], completed=True, run_id="1"):
    """The results a sweep saves: each group's sides measured at the given total tok/s/GPU, None for a failure."""
    for key, sides in tput.items():
        group = json.loads((planned / group_dir(key) / "plan.json").read_text())
        results = runtime.pending_results(group, {"id": run_id, "aklr_sha": "c" * 40})
        for side, value in sides.items():
            point = {"status": "failed", "error": "server not ready"}
            if value is not None:
                point = {
                    "status": "ok",
                    "error": None,
                    "tput_per_gpu": value,
                    "p90_full_response_intvty": value / 2,
                }
            if value is None:
                point["server_log_tail"] = [
                    "Traceback (most recent call last):",
                    "ValueError: no mono kernel",
                ]
            point["measurement"] = {"launch": runtime.side_point(group, side)["launch"]}
            results["sides"][side]["point"] = point
        results["run"]["completed"] = completed
        (out / group_dir(key)).mkdir(parents=True, exist_ok=True)
        (out / group_dir(key) / "results.json").write_text(json.dumps(results))
    manifest = json.loads((planned / "manifest.json").read_text())
    manifest["run_id"] = run_id
    (planned / "manifest.json").write_text(json.dumps(manifest))


def site(tmp_path, planned, tput, name="site", **kwargs):
    measure(planned, tmp_path / f"{name}-results", tput, **kwargs)
    return report.build(
        planned / "manifest.json", tmp_path / f"{name}-results", tmp_path / name, "https://run"
    )


def rows(built):
    return {row["key"]: row for row in built["groups"]}


def test_report_sets_aklrs_mono_kernel_against_the_frameworks(tmp_path, planned):
    built = rows(
        site(
            tmp_path,
            planned,
            {
                PRO: {"baseline": 100.0, "aklr": 120.0},
                ONLY: {"aklr": 80.0},
                MUSE: {"baseline": None, "aklr": 90.0},
                GLM: {"baseline": None, "aklr": 70.0},
            },
        )
    )
    assert (built[PRO]["status"], built[PRO]["tput_ratio"], built[PRO]["intvty_ratio"]) == ("ok", 1.2, 1.2)
    # an AKLR-only group compares nothing: partial, as one whose framework side failed, yet its run is complete
    assert (built[ONLY]["status"], built[ONLY]["complete"], built[ONLY]["aklr_tput_per_gpu"]) == (
        "partial",
        True,
        80.0,
    )
    assert (built[MUSE]["status"], built[MUSE]["complete"], built[MUSE]["tput_ratio"]) == (
        "partial",
        False,
        None,
    )
    # a known failure leaves the group complete: the PR check passes and an unchanged group is skipped
    assert (built[GLM]["status"], built[GLM]["complete"], built[GLM]["aklr_tput_per_gpu"]) == (
        "partial",
        True,
        70.0,
    )
    # the index says why a group compares nothing
    index = (tmp_path / "site/index.html").read_text().split("</tr>")
    assert "framework side: server not ready" in next(row for row in index if "Muse Spark" in row)
    assert "AKLR side only" in next(row for row in index if "DeepSeek-V4.1-Flash" in row)
    assert "framework side, known: power-of-two" in next(row for row in index if "GLM-5.3 FP8" in row)
    page = (tmp_path / "site" / group_dir(PRO) / "index.html").read_text()
    assert "Throughput, AKLR / framework: " in page and "Interactivity, AKLR / framework: " in page
    assert "1.200×" in page
    # the page shows how the sides' servers differ: their plugins, and nothing they share
    assert "- SGLANG_PLUGINS=sgl_amd_mono" in page and "+ SGLANG_PLUGINS=aklr" in page
    assert "  --tensor-parallel-size 8" in page and "+ --tensor-parallel-size 8" not in page
    # a failed side's page shows its server log's last lines, where the cause is
    muse = (tmp_path / "site" / group_dir(MUSE) / "index.html").read_text()
    assert "Framework's mono kernel: server.log, its last 2 lines" in muse
    assert "ValueError: no mono kernel" in muse and "server.log, its last" not in page
    # a page copies each side's launch, a button a side
    assert page.count('class="copy" data-copy=') == 2 * len(report.LANGS)


def test_a_copied_launch_fills_the_recipes_placeholders():
    launch = {
        "env": {"B": "x y", "A": "1"},
        "command": [
            "python3",
            "-m",
            "sglang.launch_server",
            "--model-path",
            "${AGENTX_MODEL_PATH}",
            "--port",
            "${AGENTX_PORT}",
        ],
    }
    assert report.launch_shell(launch, "org/model").split(" \\\n") == [
        "A=1",
        "B='x y'",
        "python3",
        "-m sglang.launch_server",
        "--model-path org/model",
        "--port 8000",
    ]


def publish_run(tmp_path, built: str, run_id: str, commit: str):
    source = {
        "run_id": run_id,
        "run_url": f"https://run/{run_id}",
        "commit": commit,
        "ref": "main",
        "event": "x",
    }
    return publish.merge(
        tmp_path / built,
        tmp_path / "section",
        source,
        descends=lambda later, earlier: False,
    )


def test_an_incomplete_attempt_keeps_the_measured_results_under_its_own_status(tmp_path, planned):
    site(tmp_path, planned, {PRO: {"baseline": 100.0, "aklr": 120.0}}, name="good")
    publish_run(tmp_path, "good", "1", "a" * 40)
    site(tmp_path, planned, {PRO: {"baseline": None, "aklr": None}}, name="bad", completed=False, run_id="2")
    latest = publish_run(tmp_path, "bad", "2", "b" * 40)
    assert (
        latest["groups"][PRO]["tput_ratio"] == 1.2 and latest["groups"][PRO]["last_attempt"]["run_id"] == "2"
    )
    html = (tmp_path / "section/index.html").read_text()
    cells = next(row for row in html.split("</tr>") if "DeepSeek-V4-Pro" in row).split("<td")
    assert "Failed" in cells[2] and "the numbers are still from" in cells[2]
    assert all(cell.startswith(' class="muted">') for cell in cells[3:9])
    # the four groups count as this run's: none measured
    summary = json.loads((tmp_path / "section/section.json").read_text())
    assert summary["id"] == "mono" and summary["status_counts"] == {"failed": 4}


def test_a_group_whose_framework_side_fails_shows_each_runs_aklr_side(tmp_path, planned):
    for run_id, sides in (("1", (None, 80.0)), ("2", (None, 90.0)), ("3", (100.0, None))):
        tput = {PRO: dict(zip(("baseline", "aklr"), sides))}
        site(tmp_path, planned, tput, name=run_id, completed=True, run_id=run_id)
        latest = publish_run(tmp_path, run_id, run_id, run_id * 40)
        if run_id == "2":
            assert latest["groups"][PRO]["aklr_tput_per_gpu"] == 90.0
            assert "last_attempt" not in latest["groups"][PRO]
    # a run without the AKLR side does not replace the one that has it
    row = latest["groups"][PRO]
    assert (row["aklr_tput_per_gpu"], row["last_attempt"]["run_id"]) == (90.0, "3")


def test_publish_keeps_the_previous_state_in_history(tmp_path, planned):
    site(tmp_path, planned, {PRO: {"baseline": 100.0, "aklr": 120.0}}, name="a")
    publish_run(tmp_path, "a", "1", "a" * 40)
    site(tmp_path, planned, {PRO: {"baseline": 100.0, "aklr": 110.0}}, name="b", run_id="2")
    publish_run(tmp_path, "b", "2", "b" * 40)
    past = tmp_path / "section/history/1"
    assert json.loads((past / "latest.json").read_text())["groups"][PRO]["tput_ratio"] == 1.2
    assert (past / group_dir(PRO) / "index.html").is_file()
    assert 'href="../../../index.html?lang=en"' in (past / "index.html").read_text()
    (past / "index.html").write_text("stale")
    assert publish.rerender_main([str(tmp_path / "section")]) == 0
    assert 'href="../../../index.html?lang=en"' in (past / "index.html").read_text()


def test_a_group_without_results_fails_its_summary_and_shows_none_saved(tmp_path, planned):
    results = tmp_path / "results"
    measure(planned, results, {PRO: {"baseline": 100.0, "aklr": 120.0}})
    assert sweep.summarize(results / group_dir(MUSE), 0) == 1
    built = rows(report.build(planned / "manifest.json", results, tmp_path / "site", "https://run"))
    assert (built[MUSE]["status"], built[MUSE]["error"]) == ("failed", "the sweep saved no results")
    assert built[GLM]["error"] == "the sweep saved no results"
