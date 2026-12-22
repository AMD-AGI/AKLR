# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A capture's two passes against a stand-in server and client (stub_server.py, stub_client.py), CPU only: what it
asks the server for, what it writes, and how a refused window ends its pass."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
sys.path.insert(0, str(HERE))

import test_weights  # noqa: E402
from e2e_perf import client, utils  # noqa: E402
from op_census import problems  # noqa: E402
from problem_setting import capture  # noqa: E402
from utils import identity, image, inferencex  # noqa: E402

KEYS = ("--port", "${E2E_PORT}", "--model-path", "${E2E_MODEL_PATH}", "--tensor-parallel-size", "2")


def run(
    tmp_path: Path, monkeypatch, refuse: str = "", tamper: str = "", passes=capture.PASSES
) -> tuple[dict, list[dict]]:
    log = tmp_path / "stub.jsonl"
    recipe = {
        "gpus": 2,
        "served_model_name": "toy",
        "launch": {
            "command": [sys.executable, str(HERE / "stub_server.py"), *KEYS],
            "env": {"STUB_LOG": str(log), "STUB_REFUSE": refuse},
        },
        "runtime": {"ready_timeout_s": 30, "poll_s": 0.1, "point_timeout_s": 60},
    }
    (tmp_path / "recipe.json").write_text(json.dumps(recipe))
    workload = {
        "id": "w",
        "isl": 16,
        "osl": 8,
        "random_range_ratio": 1.0,
        "num_prompts_per_conc": 3,
        "min_num_prompts": 1,
        "warmups_per_conc": 1,
        "dry_run_prompts_per_conc": 1,
        "seed": 0,
    }
    plan = {
        "status": "ready",
        "point": {
            "key": "toy/t/sglang",
            "model": {"id": "toy", "display_name": "Toy"},
            "target": {"id": "t"},
            "framework": {"id": "sglang"},
            "weights": {"repo": "org/toy", "revision": test_weights.REVISION},
            "hardware": {},
            "recipe": "recipe.json",
            "recipe_sha256": hashlib.sha256((tmp_path / "recipe.json").read_bytes()).hexdigest(),
            "gpus": 2,
            "aiter": "image",
        },
        "workload": workload,
        "concurrency": 2,
        "mode": "disabled",
        "client": {"repo": "client", "sha": "c"},
    }
    test_weights.local_dir(tmp_path / "models", "toy")
    (tmp_path / "infx" / "inferencex-e2e").mkdir(parents=True)
    real = client.client_argv
    monkeypatch.setattr(
        client,
        "client_argv",
        lambda *a, **k: [sys.executable, str(HERE / "stub_client.py"), *real(*a, **k)[3:]],
    )
    monkeypatch.setattr(identity, "observed_hardware", lambda: {"devices": []})
    monkeypatch.setattr(identity, "server_packages", lambda framework: {})
    monkeypatch.setattr(image, "validate_hardware", lambda observed, expected: None)
    monkeypatch.setattr(image, "run_image", lambda framework: "toy@sha256:" + "0" * 64)
    monkeypatch.setattr(inferencex, "fetch", lambda *a, **k: tmp_path / "infx")
    monkeypatch.setattr(utils, "read_into_page_cache", lambda path, budget_s=None: (0, 0.0, []))
    monkeypatch.setattr(capture, "wait_gpus_idle", lambda: 0.0)
    monkeypatch.setitem(capture.FRAMEWORKS["sglang"], "eager", lambda: ["--disable-cuda-graph"])
    for name, value in {
        "STEPS": 4,
        "SETTLE_S": 0,
        "POLL_S": 0.05,
        "STEADY_S": 20,
        "WINDOW_S": 20,
        "EXPORT_S": 5,
    }.items():
        monkeypatch.setattr(capture, name, value)
    m = test_weights.manifest()
    if tamper == "recipe":
        plan["point"]["recipe_sha256"] = "0" * 64
    elif tamper == "manifest":
        m["revision"] = test_weights.OTHER
    roots = [f"dir:{tmp_path / 'models'}"]
    record = capture.capture(
        plan, tmp_path / "run", tmp_path / "work", roots, m, "content", repo=tmp_path, passes=passes
    )
    return record, [json.loads(line) for line in log.read_text().splitlines()] if log.is_file() else []


def test_both_passes_capture_what_the_census_needs(tmp_path, monkeypatch):
    """timing: the recipe as it serves, the daily point measured, two windows with neither shapes nor stacks; shape:
    without graphs, the router's calls recorded, two windows with shapes, stacks in w1. Each window has a trace a rank;
    every profiler call carries the run's admin key."""
    record, log = run(tmp_path, monkeypatch)
    out = tmp_path / "run"
    assert {k: v["complete"] for k, v in record["passes"].items()} == {"timing": True, "shape": True}
    assert record["verified"] == {
        "recipe": record["verified"]["recipe"],
        "weights": "content",
    }  # no registry inspection named the image
    assert record["weights"]["path"] == str(tmp_path / "models" / "toy")
    starts = [e for e in log if e["kind"] == "start"]
    assert len(starts) == 2
    timing_argv, shape_argv = (s["argv"] for s in starts)
    assert "--disable-cuda-graph" not in timing_argv and "--disable-cuda-graph" in shape_argv
    assert all(a.count("--admin-api-key") == 1 and "--enable-metrics" in a for a in (timing_argv, shape_argv))
    assert starts[0]["env"]["PS_CALLS"] is None and starts[0]["env"]["AKLR_DISABLE"] == "1"
    wrapped = {f.rsplit(":", 1)[1] for f in starts[1]["env"]["PS_CALLS"].split("|")}
    assert wrapped == {
        "select_experts",
        problems.ROUTER_GEMM,
        problems.EXPERTS,
    }  # each a name op_census reads
    assert starts[1]["env"]["PYTHONPATH"] == str(capture.RECORDER)
    windows = [
        (e["body"]["profile_prefix"], e["body"]["record_shapes"], e["body"]["with_stack"])
        for e in log
        if e["kind"] == "start_profile"
    ]
    assert windows == [("w0", False, False), ("w1", False, False), ("w0", True, False), ("w1", True, True)]
    assert all(e["admin"] for e in log if e["kind"] != "start")
    for pass_, n in (("timing", 2), ("shape", 2)):
        traced = out / pass_ / "traces"
        assert sorted(w.name for w in traced.iterdir()) == [f"w{i}" for i in range(n)]
        assert all(len(list(w.iterdir())) == 2 for w in traced.iterdir())
        assert len(record["passes"][pass_]["traces"]) == 2 * n
    assert json.loads((out / "timing" / "client.json").read_text())["completed"] == 6
    assert json.loads((out / "timing" / "point.json").read_text())["gpus"] == 2
    assert json.loads((out / "capture.json").read_text())["passes"]["shape"]["complete"]


def test_a_refused_window_ends_its_pass_and_leaves_the_other(tmp_path, monkeypatch):
    """The shape pass's w1 refused: that pass ends there, incomplete with the server's answer, its server stopped;
    the timing pass stands."""
    record, log = run(tmp_path, monkeypatch, refuse="shape/w1")
    assert record["passes"]["timing"]["complete"]
    assert not record["passes"]["shape"]["complete"]
    assert "/start_profile answered 400: refused" in record["passes"]["shape"]["error"]
    assert [e["body"]["profile_prefix"] for e in log if e["kind"] == "start_profile"][-1] == "w1"
    events = [
        json.loads(x)["event"] for x in (tmp_path / "run" / "shape" / "events.jsonl").read_text().splitlines()
    ]
    assert events[-2:] == ["server_stopped", "pass_failed"]


@pytest.mark.parametrize("tamper", ["recipe", "manifest"])
def test_a_plan_whose_recipe_or_weights_do_not_match_starts_no_server(tmp_path, monkeypatch, tamper):
    record, log = run(tmp_path, monkeypatch, tamper=tamper)
    assert log == [] and "passes" not in record
    assert ("is not the recipe the plan names" if tamper == "recipe" else "the manifest is of") in record[
        "error"
    ]


def test_the_capture_records_which_providers_the_served_python_imports(tmp_path):
    """A library with its plugin, one without, one absent, one that fails to import (unknown, never absent)."""
    site = tmp_path / "site"
    for lib, files in {
        "has": ["__init__.py", "plugin.py"],
        "lacks": ["__init__.py"],
        "broken": ["__init__.py"],
    }.items():
        (site / lib).mkdir(parents=True)
        for f in files:
            (site / lib / f).write_text("raise RuntimeError('no device')\n" if lib == "broken" else "")
    for lib in ("has", "lacks", "absent", "broken"):
        (tmp_path / "aklr/plugins" / lib / "provider").mkdir(parents=True)
    env = {"PYTHONPATH": str(site), "PATH": "/usr/bin:/bin"}
    assert capture.providers(tmp_path, env) == {
        "absent.plugin": False,
        "broken.plugin": None,
        "has.plugin": True,
        "lacks.plugin": False,
    }


def test_one_pass_completes_an_earlier_capture_of_the_point(tmp_path, monkeypatch):
    record, log = run(tmp_path, monkeypatch, passes=("shape",))
    assert {k: v["complete"] for k, v in record["passes"].items()} == {"shape": True}
    (start,) = [e for e in log if e["kind"] == "start"]
    assert "--disable-cuda-graph" in start["argv"] and not (tmp_path / "run/timing").exists()
