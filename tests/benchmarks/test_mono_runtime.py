# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""A group's measurement runs each side's own point once, the baseline with AKLR off, then AKLR's with AKLR on."""

from __future__ import annotations

import json
import os

from mono import plan, runtime

REVISION = "72e1d3230f6c080a530b0a1d46f8eb4602340597"


def test_each_side_runs_its_own_point_in_its_aklr_mode(tmp_path, monkeypatch, capsys):
    assert plan.main(["--commit", "c" * 40, "--out", str(tmp_path / "plan"), "--models", "dsv4pro-fp4"]) == 0
    hub = tmp_path / "hub"
    snapshot = hub / "models--deepseek-ai--DeepSeek-V4-Pro-0813/snapshots" / REVISION
    snapshot.mkdir(parents=True)
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    hosts, served, hubs = [], [], []

    def host_settings(args, serving):
        hosts.append(args.model_path)
        return {"client_env_overrides": {}}

    def run_point(point, out, host):
        served.append((out.name, point["launch"]["env"]))
        hubs.append(os.environ["HF_HUB_CACHE"])
        if (
            out.name == "baseline"
        ):  # its server dies loading, as SGLang's launcher ends itself when a rank fails
            out.mkdir(parents=True)
            (out / "server.log").write_text("loading\nValueError: a rank failed\nReceived sigquit\n")
            return {"status": "failed", "error": "RuntimeError: server exited with code -9 before ready"}
        return {"status": "ok", "error": None, "tput_per_gpu": 100.0, "p90_full_response_intvty": 50.0}

    # The image, the GPUs, the network (the client's checkout and the traces) and the servers are the system's.
    monkeypatch.setattr(
        runtime, "execution_identity", lambda serving: ({"server_environment": {"defaults_sha256": "d"}}, {})
    )
    monkeypatch.setattr(runtime, "observed_hardware", lambda: {"devices": []})
    monkeypatch.setattr(runtime, "validate_hardware", lambda observed, expected: None)
    monkeypatch.setattr(runtime, "host_settings", host_settings)
    monkeypatch.setattr(runtime, "check_draft_models", lambda points, hub: None)
    monkeypatch.setattr(runtime, "prepare_traces", lambda host, points, log, labels: None)
    monkeypatch.setattr(runtime, "client_packages", lambda host: {})
    monkeypatch.setattr(runtime, "server_packages", lambda framework: {})
    monkeypatch.setattr(runtime, "read_into_page_cache", lambda path, budget_s: (0, 0.0, []))
    monkeypatch.setattr(runtime, "run_point", run_point)
    group = tmp_path / "plan/models/dsv4pro-fp4/targets/mi355x/frameworks/sglang/plan.json"
    out = tmp_path / "out"
    argv = ["--plan", str(group), "--out", str(out), "--work", str(tmp_path / "work"), "--hub", str(hub)]
    assert runtime.main(argv) == 0

    # the client tokenizes with the snapshot the server loads, the hub's only one, and the results record it
    assert hosts == [str(snapshot)]
    # the servers read the hub through a view in the work directory whose refs/main names that snapshot
    view = (tmp_path / "work").resolve() / "hf-hub"
    assert hubs == [str(view)] * 2
    assert (view / "models--deepseek-ai--DeepSeek-V4-Pro-0813/refs/main").read_text() == REVISION
    assert [side for side, _ in served] == ["baseline", "aklr"]
    (_, off), (_, on) = served
    assert (off["AKLR_DISABLE"], off["AKLR_SGLANG_PLUGIN"], off["SGLANG_PLUGINS"]) == (
        "1",
        "0",
        "sgl_amd_mono",
    )
    assert (on["AKLR_DISABLE"], on["AKLR_SGLANG_PLUGIN"], on["SGLANG_PLUGINS"]) == ("0", "1", "aklr")
    results = json.loads((out / "results.json").read_text())
    assert results["run"]["completed"] is True
    assert results["run"]["weights"] == {"repo": "deepseek-ai/DeepSeek-V4-Pro-0813", "revision": REVISION}
    assert {side: record["point"]["status"] for side, record in results["sides"].items()} == {
        "baseline": "failed",
        "aklr": "ok",
    }
    # a server that died keeps its log's end in the results and the job's log, whatever shortens the log files
    assert results["sides"]["baseline"]["point"]["server_log_tail"][-2:] == [
        "ValueError: a rank failed",
        "Received sigquit",
    ]
    assert "ValueError: a rank failed" in capsys.readouterr().out
