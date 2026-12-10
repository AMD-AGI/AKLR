# SPDX-License-Identifier: MIT
"""A group's measurement runs each side's own point once, the baseline with AKLR off, then AKLR's with AKLR on."""

from __future__ import annotations

import json

from mono import plan, runtime

REVISION = "f33c6dc501ee5a2c7e35155653b1b1abbc320951"


def test_each_side_runs_its_own_point_in_its_aklr_mode(tmp_path, monkeypatch):
    assert plan.main(["--commit", "c" * 40, "--out", str(tmp_path / "plan"), "--models", "glm52-fp8"]) == 0
    hub = tmp_path / "hub"
    snapshot = hub / "models--zai-org--GLM-5.2-FP8/snapshots" / REVISION
    snapshot.mkdir(parents=True)
    hosts, served = [], []

    def host_settings(args, serving):
        hosts.append(args.model_path)
        return {"client_env_overrides": {}}

    def run_point(point, out, host):
        served.append((out.name, point["launch"]["env"]))
        return {"status": "ok", "error": None, "tput_per_gpu": 100.0, "p90_full_response_intvty": 50.0}

    # The image, the GPUs, the network (the client's checkout and the traces) and the servers are the system's.
    monkeypatch.setattr(
        runtime, "execution_identity", lambda serving: ({"server_environment": {"defaults_sha256": "d"}}, {})
    )
    monkeypatch.setattr(runtime, "observed_hardware", lambda: {"devices": []})
    monkeypatch.setattr(runtime, "validate_hardware", lambda observed, expected: None)
    monkeypatch.setattr(runtime, "host_settings", host_settings)
    monkeypatch.setattr(runtime, "check_draft_models", lambda points, hub: None)
    monkeypatch.setattr(runtime, "prepare_traces", lambda host, points, log: None)
    monkeypatch.setattr(runtime, "client_packages", lambda host: {})
    monkeypatch.setattr(runtime, "server_packages", lambda framework: {})
    monkeypatch.setattr(runtime, "read_into_page_cache", lambda path, budget_s: (0, 0.0, []))
    monkeypatch.setattr(runtime, "run_point", run_point)
    group = tmp_path / "plan/models/glm52-fp8/targets/mi355x/frameworks/sglang/plan.json"
    out = tmp_path / "out"
    argv = ["--plan", str(group), "--out", str(out), "--work", str(tmp_path / "work"), "--hub", str(hub)]
    assert runtime.main(argv) == 0

    # the client tokenizes with the pinned snapshot the server loads
    assert hosts == [str(snapshot)]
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
    assert {side: record["point"]["status"] for side, record in results["sides"].items()} == {
        "baseline": "ok",
        "aklr": "ok",
    }
