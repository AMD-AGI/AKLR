# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The daily e2e sweep in its container, on a fake server and client."""

from __future__ import annotations

import json

from e2e_perf import plan, runtime

from tests.benchmarks import fake_serving

MODEL = "dsv41flash-fp4-tp4"
GROUP = f"models/{MODEL}/targets/mi355x/frameworks/sglang"


def sweep(tmp_path, server_env=None):
    """Run the group's sweep at two concurrencies: (exit code, results)."""
    assert plan.main(["--models", MODEL, "--commit", "a" * 40, "--out", str(tmp_path / "plan")]) == 0
    path = tmp_path / "plan" / GROUP / "plan.json"
    group = json.loads(path.read_text())
    group["workloads"][0]["concurrency"] = [1, 2]
    group["recipe"]["runtime"].update(ready_timeout_s=30, poll_s=0.05)
    group["recipe"]["launch"]["env"].update(server_env or {})
    path.write_text(json.dumps(group))
    out = tmp_path / "out"
    code = runtime.main(["--plan", str(path), "--out", str(out), "--work", str(tmp_path / "work")])
    return code, json.loads((out / "results.json").read_text())


def test_a_sweep_serves_each_mode_once_and_measures_every_point(tmp_path, monkeypatch):
    host = fake_serving.install(tmp_path / "host", monkeypatch)
    code, results = sweep(tmp_path)
    assert code == 0
    assert results["run"]["completed"] is True and results["run"]["error"] is None
    assert results["run"]["weights"]["revision"] == "abc123"
    assert results["run"]["execution"] == {"image_id": "sha256:1"}
    off, on = host.servers
    assert off["argv"][:2] == ["sglang", "serve"]
    assert off["argv"][off["argv"].index("--model-path") + 1].endswith("snapshots/abc123")
    assert (off["env"]["AKLR_DISABLE"], on["env"]["AKLR_DISABLE"]) == ("1", "0")
    assert (off["env"]["AKLR_SGLANG_PLUGIN"], on["env"]["AKLR_SGLANG_PLUGIN"]) == ("0", "1")
    assert on["env"]["FROM_IMAGE"] == "1" and on["env"]["SGLANG_PLUGINS"] == "aklr"
    for mode in ("disabled", "enabled"):
        record = results["modes"][mode]
        assert record["error"] is None and record["finished_at"]
        assert [(p["workload"], p["conc"], p["status"]) for p in record["points"]] == [
            ("8k1k", 1, "ok"),
            ("8k1k", 2, "ok"),
        ]
        point = record["points"][0]
        assert point["tput_per_gpu"] == 1000.0 and point["p90_full_response_intvty"] == 50.0
        assert point["raw"]["p90_ttft_ms"] == 500.0 and "itls" not in point["raw"]
        assert point["dry_run_s"] >= 0 and point["elapsed_s"] >= point["dry_run_s"]
    # each mode: a dry run then the point, per concurrency
    assert [call[call.index("--num-prompts") + 1] for call in host.client_calls] == [
        "10",
        "100",
        "20",
        "100",
    ] * 2


def test_a_server_that_exits_leaves_its_points_not_completed(tmp_path, monkeypatch):
    fake_serving.install(tmp_path / "host", monkeypatch)
    code, results = sweep(tmp_path, {"FAKE_SERVER": json.dumps({"exit": 7})})
    assert code == 1
    down = "server not ready: server exited with code 7 before ready"
    for mode in ("disabled", "enabled"):
        assert results["modes"][mode]["error"] == down
        assert {(p["status"], p["error"]) for p in results["modes"][mode]["points"]} == {
            ("not-completed", down)
        }
    assert results["run"]["completed"] is True


def test_a_point_that_loses_requests_fails_and_the_next_one_still_runs(tmp_path, monkeypatch):
    host = fake_serving.install(tmp_path / "host", monkeypatch)
    host.set_client({"total_token_throughput": 4000.0, "completed": 99}, {"total_token_throughput": 4000.0})
    code, results = sweep(tmp_path)
    assert code == 0
    first, second = results["modes"]["disabled"]["points"]
    assert (first["status"], second["status"]) == ("failed", "ok")
    assert "requests completed" in first["error"]
