# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""pipeline plans one group, sweeps it, reports, and removes the default work and cache."""

from __future__ import annotations

from e2e_perf import pipeline
from e2e_perf.utils import read_json

COMMIT = "c" * 40


def test_pipeline_rejects_a_target_with_several_frameworks(tmp_path, capsys):
    hub = tmp_path / "hub"
    hub.mkdir()
    out = tmp_path / "run"
    code = pipeline.main(["--model", "kimik3-fp4", "--commit", COMMIT, "--hub", str(hub), "--out", str(out)])
    assert code == 1
    assert "select exactly one framework" in capsys.readouterr().err
    assert not out.exists()


def test_pipeline_runs_the_only_framework_and_cleans_up(tmp_path, monkeypatch):
    hub = tmp_path / "hub"
    hub.mkdir()
    out = tmp_path / "run"
    seen = {}

    def fake_sweep(argv):
        seen["sweep"] = argv
        return 0

    def fake_report(plan, results, site, run_url, config):
        seen["report"] = (plan, results, site, run_url)
        return {"groups": [{"status": "ok"}]}

    monkeypatch.setattr(pipeline.sweep, "main", fake_sweep)
    monkeypatch.setattr(pipeline.report, "build", fake_report)
    code = pipeline.main(
        [
            "--model",
            "glm52-fp4",
            "--commit",
            COMMIT,
            "--hub",
            str(hub),
            "--out",
            str(out),
            "--run-id",
            "local-001",
        ]
    )
    assert code == 0
    manifest = read_json(out / "plan/manifest.json")
    (group,) = manifest["groups"]
    assert group["status"] == "planned"
    assert group["model"]["id"] == "glm52-fp4"
    assert group["target"]["id"] == "mi355x"
    assert group["framework"]["id"] == "sglang"
    plan_json = out / "plan/models/glm52-fp4/targets/mi355x/frameworks/sglang/plan.json"
    assert seen["sweep"][seen["sweep"].index("--plan") + 1] == str(plan_json)
    assert seen["sweep"][seen["sweep"].index("--run-id") + 1] == "local-001"
    assert seen["report"][0] == out / "plan/manifest.json"
    assert seen["report"][1] == out / "results"
    assert seen["report"][2] == out / "site"
    assert not (out / "work").exists()
    assert not (out / "cache").exists()
