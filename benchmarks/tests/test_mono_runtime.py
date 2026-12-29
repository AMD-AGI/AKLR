# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""A group's measurement runs each side's own point once, the baseline with AKLR off, then AKLR's with AKLR on;
the servers read the weights through a view of the hub (shared by every runtime). A point runs the pinned
InferenceX client: its harness release and its checks of each point's environment, with a stand-in checkout instead
of the network."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import yaml
from mono import plan, point, runtime
from utils.files import hub_view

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
    assert (off["AKLR_PLUGIN"], off["AKLR_PLUGIN_SGLANG"], off["SGLANG_PLUGINS"]) == (
        "0",
        "0",
        "sgl_amd_mono",
    )
    assert (on["AKLR_PLUGIN"], on["AKLR_PLUGIN_SGLANG"], on["SGLANG_PLUGINS"]) == ("1", "1", "aklr")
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


# The servers' view of a hub that writes no refs: a repository's only snapshot is its main.
ONLY = "d0d8bc2e" + "0" * 32
PINNED = "f831ab66" + "0" * 32


def repository(hub, name, revisions, refs=None):
    """A hub repository as huggingface_hub writes it: each snapshot's config.json links into the blobs."""
    repo = hub / f"models--{name.replace('/', '--')}"
    (repo / "blobs").mkdir(parents=True)
    for revision in revisions:
        (repo / "blobs" / revision).write_text(f'{{"revision": "{revision}"}}')
        (repo / "snapshots" / revision).mkdir(parents=True)
        (repo / "snapshots" / revision / "config.json").symlink_to(f"../../blobs/{revision}")
    for ref, revision in (refs or {}).items():
        (repo / "refs" / ref).parent.mkdir(parents=True, exist_ok=True)
        (repo / "refs" / ref).write_text(revision)
    return repo


def test_a_repository_without_refs_gets_its_only_snapshot_as_main(tmp_path):
    hub, view = tmp_path / "hub", tmp_path / "work/hf-hub"
    draft = repository(hub, "Inferact/Kimi-K3-DSpark", [ONLY], {"pr/1": ONLY})
    pinned = repository(hub, "moonshotai/Kimi-K3", [PINNED], {"main": PINNED})
    ambiguous = repository(hub, "RadixArk/Kimi-K3-DSpark", [ONLY, PINNED])
    (hub / "datasets--org--traces").mkdir()
    (hub / ".locks").mkdir()
    (view / "stale").mkdir(parents=True)

    assert hub_view(hub, view) == view
    assert sorted(path.name for path in view.iterdir()) == sorted(path.name for path in hub.iterdir())
    seen = view / draft.name
    assert (seen / "refs/main").read_text() == ONLY and (seen / "refs/pr/1").read_text() == ONLY
    assert (seen / "snapshots" / ONLY / "config.json").read_text() == f'{{"revision": "{ONLY}"}}'
    assert not (draft / "refs/main").exists()
    # a repository with its own main, one with no single snapshot, and every other entry are the hub's own
    for entry in (pinned, ambiguous, hub / "datasets--org--traces", hub / ".locks"):
        assert (view / entry.name).resolve() == entry.resolve()
    assert not (view / ambiguous.name / "refs").exists()


def test_huggingface_hub_resolves_a_draft_named_without_a_revision_through_the_view(tmp_path):
    """Offline, as the frameworks load a draft model they name by repository."""
    huggingface_hub = pytest.importorskip("huggingface_hub")
    errors = pytest.importorskip("huggingface_hub.errors")
    hub = tmp_path / "hub"
    repository(hub, "Inferact/Kimi-K3-DSpark", [ONLY])
    load = {"repo_id": "Inferact/Kimi-K3-DSpark", "filename": "config.json", "local_files_only": True}
    with pytest.raises(errors.LocalEntryNotFoundError, match="disk cache"):
        huggingface_hub.hf_hub_download(cache_dir=hub, **load)
    path = huggingface_hub.hf_hub_download(cache_dir=hub_view(hub, tmp_path / "hf-hub"), **load)
    assert open(path).read() == f'{{"revision": "{ONLY}"}}'


POLICY = {"default": "~=1.1.3", "legacy": {"glm5.3": "~=1.0.15", "musespark": "~=1.0.14"}}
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
    for name, text in {**FAKE_CLIENT, point.HARNESS_VERSIONS: yaml.safe_dump(policy)}.items():
        (inferencex / name).parent.mkdir(parents=True, exist_ok=True)
        (inferencex / name).write_text(text)
    return inferencex


@pytest.mark.parametrize(
    ("prefix", "version"),
    [
        ("glm5.3", "~=1.0.15"),
        ("musespark", "~=1.0.14"),
        ("minimaxm3", "~=1.1.3"),
        ("kimik3", "~=1.0.15"),
        ("dsv4", "~=1.0.15"),
        # the lookup is exact: kimik3's pin does not reach kimik3.1
        ("kimik3.1", "~=1.1.3"),
    ],
)
def test_harness_follows_the_checkout_and_keeps_retired_prefixes_on_1_0(tmp_path, prefix, version):
    assert point.harness_version(checkout(tmp_path), prefix) == version


def test_a_retired_prefix_the_checkout_pins_again_fails(tmp_path):
    root = checkout(tmp_path, {"default": "~=1.1.3", "legacy": {"kimik3": "~=1.0.16"}})
    with pytest.raises(RuntimeError, match=r"pins \['kimik3'\] now"):
        point.harness_version(root, "glm5.3")


def host(root: Path) -> dict:
    return {
        "inferencex_e2e": checkout(root),
        "tokenizer": "example/model",
        "agentx_runtime_dir": root / "agentx-runtime",
        "datasets_cache": root / "hf-datasets",
        "trace_hub": root / "hf-traces-hub",
        "client_env_overrides": {},
    }


def client_point(conc: int, **env: str) -> dict:
    return {
        "exp_name": f"model-tp8-c{conc}",
        "gpus": 8,
        "served_model_name": "example/model",
        "client_env": {"CONC": str(conc), "GPU_COUNT": "8", "KV_OFFLOADING": "none", **env},
        "runtime": {"point_timeout_s": 60},
        "trace": {"repo": "example/traces", "revision": "c" * 40},
    }


def test_a_point_the_client_rejects_fails_before_any_runs(tmp_path):
    points = [
        client_point(1),
        client_point(2, KV_OFFLOADING="dram"),
        client_point(4, GPU_COUNT=""),
        client_point(8, GPU_COUNT="4"),
    ]
    with pytest.raises(RuntimeError) as failure:
        point.verify_client_env(host(tmp_path), points, tmp_path / "check")
    message = str(failure.value)
    assert "model-tp8-c1" not in message
    assert "model-tp8-c2: ValueError: KV_OFFLOAD_DRAM_SIZE is required" in message
    assert "model-tp8-c4: SystemExit: Missing required environment variable: GPU_COUNT" in message
    assert "model-tp8-c8: the client counts 4 GPUs, the point uses 8" in message


def test_a_live_point_runs_with_the_environment_that_was_checked():
    for checked in (point.run_live, point.verify_client_env):
        assert "client_environment" in checked.__code__.co_names


def test_traces_are_prepared_with_the_harness_of_the_points_model(tmp_path, monkeypatch):
    harness = []
    monkeypatch.setattr(point, "verify_trace_loaders", lambda host, points: None)
    monkeypatch.setattr(
        point, "run_client", lambda argv, env, **kwargs: harness.append(env["AGENTX_HARNESS_VERSION"])
    )
    points = [client_point(1, MODEL_PREFIX="kimik3"), client_point(2, MODEL_PREFIX="kimik3")]
    point.prepare_traces(host(tmp_path), points, tmp_path / "out/prepare_traces.log")
    assert harness == ["~=1.0.15"]
    points[1]["client_env"]["MODEL_PREFIX"] = "glm5.3"
    with pytest.raises(RuntimeError, match="name model prefixes"):
        point.prepare_traces(host(tmp_path), points, tmp_path / "out/prepare_traces.log")
