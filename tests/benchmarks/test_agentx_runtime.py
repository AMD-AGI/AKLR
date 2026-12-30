# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The AgentX runtime against the pinned InferenceX client: its harness release and its checks of each point's
environment, with a stand-in checkout instead of the network."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from agentx import runtime

POLICY = {"default": "~=1.1.3", "legacy": {"glm5.2": "~=1.0.15", "musespark": "~=1.0.14"}}
# Stands in for the pinned client's checks: Plan.from_env requires KV_OFFLOAD_DRAM_SIZE on a DRAM point and the
# result counts GPU_COUNT GPUs, as InferenceX's do.
FAKE_CLIENT = {
    "infx/__init__.py": "",
    "infx/bench/__init__.py": "",
    "infx/bench/agentic/__init__.py": "",
    "infx/bench/agentic/run.py": """
class Plan:
    @classmethod
    def from_env(cls, env):
        if env["KV_OFFLOADING"] == "dram" and not env.get("KV_OFFLOAD_DRAM_SIZE"):
            raise ValueError("KV_OFFLOAD_DRAM_SIZE is required when KV_OFFLOADING=dram")
""",
    "infx/results/__init__.py": "",
    "infx/results/agentic/__init__.py": """
def build_result(records, aggregate, env):
    if not env.get("GPU_COUNT"):
        raise SystemExit("Missing required environment variable: GPU_COUNT")
    return {"num_gpus": int(env["GPU_COUNT"])}
""",
}


def checkout(root: Path, policy: dict = POLICY) -> Path:
    """An InferenceX checkout with this harness policy and the stand-in client."""
    inferencex = root / "inferencex-e2e"
    for name, text in {**FAKE_CLIENT, runtime.HARNESS_VERSIONS: yaml.safe_dump(policy)}.items():
        (inferencex / name).parent.mkdir(parents=True, exist_ok=True)
        (inferencex / name).write_text(text)
    return inferencex


@pytest.mark.parametrize(
    ("prefix", "version"),
    [
        ("glm5.2", "~=1.0.15"),
        ("musespark", "~=1.0.14"),
        ("minimaxm3", "~=1.1.3"),
        ("kimik3", "~=1.0.15"),
        ("dsv4", "~=1.0.15"),
        # the lookup is exact: kimik3's pin does not reach kimik3.1
        ("kimik3.1", "~=1.1.3"),
    ],
)
def test_harness_follows_the_checkout_and_keeps_retired_prefixes_on_1_0(tmp_path, prefix, version):
    assert runtime.harness_version(checkout(tmp_path), prefix) == version


def test_a_retired_prefix_the_checkout_pins_again_fails(tmp_path):
    root = checkout(tmp_path, {"default": "~=1.1.3", "legacy": {"kimik3": "~=1.0.16"}})
    with pytest.raises(RuntimeError, match=r"pins \['kimik3'\] now"):
        runtime.harness_version(root, "glm5.2")


def host(root: Path) -> dict:
    return {
        "inferencex_e2e": checkout(root),
        "tokenizer": "example/model",
        "agentx_runtime_dir": root / "agentx-runtime",
        "datasets_cache": root / "hf-datasets",
        "trace_hub": root / "hf-traces-hub",
        "client_env_overrides": {},
    }


def point(conc: int, **env: str) -> dict:
    return {
        "exp_name": f"model-tp8-c{conc}",
        "gpus": 8,
        "served_model_name": "example/model",
        "client_env": {"CONC": str(conc), "GPU_COUNT": "8", "KV_OFFLOADING": "none", **env},
        "runtime": {"point_timeout_s": 60},
        "trace": {"repo": "example/traces", "revision": "c" * 40},
    }


def test_a_point_the_client_rejects_fails_before_any_runs(tmp_path):
    points = [point(1), point(2, KV_OFFLOADING="dram"), point(4, GPU_COUNT=""), point(8, GPU_COUNT="4")]
    with pytest.raises(RuntimeError) as failure:
        runtime.verify_client_env(host(tmp_path), points, tmp_path / "check")
    message = str(failure.value)
    assert "model-tp8-c1" not in message
    assert "model-tp8-c2: ValueError: KV_OFFLOAD_DRAM_SIZE is required" in message
    assert "model-tp8-c4: SystemExit: Missing required environment variable: GPU_COUNT" in message
    assert "model-tp8-c8: the client counts 4 GPUs, the point uses 8" in message


def test_a_live_point_runs_with_the_environment_that_was_checked():
    for checked in (runtime.run_live, runtime.verify_client_env):
        assert "client_environment" in checked.__code__.co_names


def test_traces_are_prepared_with_the_harness_of_the_points_model(tmp_path, monkeypatch):
    harness = []
    monkeypatch.setattr(runtime, "verify_trace_loaders", lambda host, points: None)
    monkeypatch.setattr(
        runtime, "run_client", lambda argv, env, **kwargs: harness.append(env["AGENTX_HARNESS_VERSION"])
    )
    points = [point(1, MODEL_PREFIX="kimik3"), point(2, MODEL_PREFIX="kimik3")]
    runtime.prepare_traces(host(tmp_path), points, tmp_path / "out/prepare_traces.log")
    assert harness == ["~=1.0.15"]
    points[1]["client_env"]["MODEL_PREFIX"] = "glm5.2"
    with pytest.raises(RuntimeError, match="name model prefixes"):
        runtime.prepare_traces(host(tmp_path), points, tmp_path / "out/prepare_traces.log")
