# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for workspace model, worktree manager, and coordinator."""

import json
import tempfile
from pathlib import Path

from kernel_agents.workspace.coordinator import FellowCoordinator, MessageType
from kernel_agents.workspace.repo import BackendMapping, RepoWorkspace

# ─── RepoWorkspace tests ───

MAPPINGS = {
    "hip": BackendMapping(
        name="hip",
        source_dirs=["csrc/hip/"],
        build_dir="build/",
        submodule_path="3rdparty/HipKittens",
        submodule_url="https://github.com/HazyResearch/HipKittens.git",
        depended_by=["triton"],
    ),
    "flydsl": BackendMapping(name="flydsl", source_dirs=["ops/flydsl/"], depended_by=["triton"]),
    "triton": BackendMapping(
        name="triton",
        source_dirs=["ops/triton/"],
        test_dir="tests/triton/",
        depends_on=["hip", "flydsl"],
    ),
}


def test_workspace_from_path_has_no_builtin_mappings():
    ws = RepoWorkspace.from_path("/work/repo")
    assert ws.root == Path("/work/repo")
    assert ws.backend_mappings == {}
    assert ws.context_for_fellow("triton") == ""


def test_workspace_from_path_with_mappings():
    ws = RepoWorkspace.from_path("/work/repo", MAPPINGS)
    assert set(ws.backend_mappings) == {"hip", "flydsl", "triton"}
    assert ws.get_backend("hip").submodule_path == "3rdparty/HipKittens"


def test_workspace_from_yaml(tmp_path):
    config = tmp_path / "workspace.yaml"
    config.write_text(
        "root: /work/repo\n"
        "backends:\n"
        "  triton:\n"
        "    source_dirs: [ops/triton/]\n"
        "    depends_on: [hip]\n"
    )
    ws = RepoWorkspace.from_yaml(config)
    assert ws.root == Path("/work/repo")
    assert ws.upstream_of("triton") == ["hip"]


def test_backend_for_path():
    ws = RepoWorkspace.from_path("/work/repo", MAPPINGS)
    assert ws.backend_for_path("csrc/hip/foo.cpp") == "hip"
    assert ws.backend_for_path("ops/triton/gemm/bar.py") == "triton"
    assert ws.backend_for_path("ops/flydsl/moe.py") == "flydsl"
    assert ws.backend_for_path("random/unknown/file.py") is None


def test_dependency_graph():
    ws = RepoWorkspace.from_path("/work/repo", MAPPINGS)
    assert ws.downstream_of("hip") == ["triton"]
    assert ws.upstream_of("hip") == []
    assert set(ws.upstream_of("triton")) == {"hip", "flydsl"}


def test_impact_analysis():
    ws = RepoWorkspace.from_path("/work/repo", MAPPINGS)
    impact = ws.impact_analysis(["csrc/hip/kernel.cpp"])
    assert impact == {"hip": ["csrc/hip/kernel.cpp"], "triton": []}


def test_context_for_fellow():
    ws = RepoWorkspace.from_path("/work/repo", MAPPINGS)
    ctx = ws.context_for_fellow("hip")
    assert "Source Directories" in ctx
    assert "HipKittens" in ctx
    assert "Depended by" in ctx


# ─── FellowCoordinator tests ───

def test_post_and_read_messages():
    with tempfile.TemporaryDirectory() as tmpdir:
        coord = FellowCoordinator(tmpdir)

        # HIP Fellow posts a message
        coord.post(MessageType.ARTIFACT_READY, sender="hip-fellow",
                   data={"path": "build/module.so", "wall_ms": 1.5})

        # FlyDSL Fellow reads it
        msgs = coord.get_messages("flydsl-fellow", unread_only=True)
        assert len(msgs) == 1
        assert msgs[0].type == MessageType.ARTIFACT_READY
        assert msgs[0].data["wall_ms"] == 1.5

        # Reading again should be empty (already read)
        msgs2 = coord.get_messages("flydsl-fellow", unread_only=True)
        assert len(msgs2) == 0


def test_broadcast_message():
    with tempfile.TemporaryDirectory() as tmpdir:
        coord = FellowCoordinator(tmpdir)

        # Broadcast to all
        coord.post(MessageType.GATE_MET, sender="hip-fellow",
                   data={"wall_ms": 0.9, "target": 1.0})

        # All other fellows can read it
        assert len(coord.get_messages("flydsl-fellow")) == 1
        assert len(coord.get_messages("triton-fellow")) == 1
        assert len(coord.get_messages("reviewer")) == 1
        # Sender doesn't see own messages
        assert len(coord.get_messages("hip-fellow")) == 0


def test_targeted_message():
    with tempfile.TemporaryDirectory() as tmpdir:
        coord = FellowCoordinator(tmpdir)

        # Send only to flydsl-fellow
        coord.post(MessageType.UPSTREAM_CHANGED, sender="hip-fellow",
                   recipients=["flydsl-fellow"],
                   data={"upstream_backend": "hip"})

        # flydsl-fellow sees it, triton-fellow doesn't
        assert len(coord.get_messages("flydsl-fellow")) == 1
        assert len(coord.get_messages("triton-fellow")) == 0


def test_artifact_registry():
    with tempfile.TemporaryDirectory() as tmpdir:
        coord = FellowCoordinator(tmpdir)

        coord.register_artifact(
            path="build/module_sla_bwd.so",
            backend="hip",
            fellow="hip-fellow",
            artifact_type="so",
            metadata={"wall_ms": 80.0, "snr_db": 35.0},
        )

        artifacts = coord.get_artifacts(backend="hip", artifact_type="so")
        assert len(artifacts) == 1
        assert artifacts[0].metadata["wall_ms"] == 80.0


def test_file_locking():
    with tempfile.TemporaryDirectory() as tmpdir:
        coord = FellowCoordinator(tmpdir)

        # HIP Fellow locks a file
        assert coord.lock_file("hip-fellow", "csrc/hk_sla/kernel.cpp")

        # Triton Fellow can't lock it
        assert not coord.lock_file("triton-fellow", "csrc/hk_sla/kernel.cpp")

        # Conflict detection
        conflicts = coord.check_conflicts("triton-fellow", ["csrc/hk_sla/kernel.cpp"])
        assert len(conflicts) == 1

        # HIP Fellow unlocks
        coord.unlock_file("hip-fellow", "csrc/hk_sla/kernel.cpp")

        # Now Triton Fellow can lock
        assert coord.lock_file("triton-fellow", "csrc/hk_sla/kernel.cpp")


def test_coordinator_context():
    with tempfile.TemporaryDirectory() as tmpdir:
        coord = FellowCoordinator(tmpdir)

        coord.post(MessageType.BENCHMARK_RESULT, sender="triton-fellow",
                   data={"wall_ms": 1.2})
        coord.register_artifact("test.so", "triton", "triton-fellow", "so")

        ctx = coord.context_for_fellow("hip-fellow")
        assert "Inter-Agent Coordination" in ctx
        assert "Unread Messages" in ctx


# ─── Atomicity tests (Track 1.1) ───

def test_atomic_save_survives_concurrent_writers():
    """Concurrent post() from many threads must not lose or corrupt messages.

    Each writer posts a unique message; the final board must contain exactly
    one entry per writer. Pre-flock this test would either lose updates
    (last-write-wins on the JSON file) or corrupt it (partial write
    interleaving). The fcntl.flock + atomic-rename combo guarantees both.
    """
    import threading
    with tempfile.TemporaryDirectory() as tmpdir:
        coord = FellowCoordinator(tmpdir)
        N = 32
        senders = [f"fellow-{i}" for i in range(N)]

        def post_one(sender: str):
            coord.post(MessageType.BENCHMARK_RESULT, sender=sender,
                       data={"wall_ms": 1.0})

        threads = [threading.Thread(target=post_one, args=(s,)) for s in senders]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # Reload from disk (not memory) to confirm persistence is correct.
        coord2 = FellowCoordinator(tmpdir)
        board = coord2._load_board()
        recorded = {m["sender"] for m in board}
        assert recorded == set(senders), \
            f"Lost {set(senders) - recorded}; spurious {recorded - set(senders)}"
        assert len(board) == N, f"Expected {N} messages, got {len(board)}"


def test_atomic_save_no_partial_file_on_reader():
    """A reader interleaving with a writer must see either old or new
    complete JSON — never an empty file or syntactically partial JSON.
    The atomic-rename pattern guarantees this.
    """
    import threading
    with tempfile.TemporaryDirectory() as tmpdir:
        coord = FellowCoordinator(tmpdir)
        # Seed a known-good board
        for i in range(10):
            coord.post(MessageType.BENCHMARK_RESULT, sender=f"seed-{i}", data={})

        readers_succeeded = []
        readers_observed_partial = []

        def reader():
            for _ in range(200):
                try:
                    msgs = coord._load_board()
                    # Must always be a list; pre-fix could see empty mid-write
                    assert isinstance(msgs, list)
                    readers_succeeded.append(len(msgs))
                except (json.JSONDecodeError, ValueError) as e:
                    readers_observed_partial.append(str(e))

        def writer():
            for i in range(200):
                coord.post(MessageType.BENCHMARK_RESULT,
                           sender=f"w-{i}", data={})

        rt = threading.Thread(target=reader)
        wt = threading.Thread(target=writer)
        rt.start(); wt.start()
        rt.join(); wt.join()

        assert not readers_observed_partial, \
            f"Reader saw partial JSON {len(readers_observed_partial)} times: " \
            f"{readers_observed_partial[:3]}"
        # Sanity: reader actually ran
        assert len(readers_succeeded) > 10


def test_concurrent_artifact_register_and_post():
    """register_artifact() and post() must not deadlock when both run
    concurrently. Earlier draft used nested flock which would have
    deadlocked here; the _post_unlocked split fixes it.
    """
    import threading
    with tempfile.TemporaryDirectory() as tmpdir:
        coord = FellowCoordinator(tmpdir)

        def do_register():
            for i in range(20):
                coord.register_artifact(
                    f"k_{i}.so", "hip", "hip-fellow", "so",
                    metadata={"wall_ms": 1.0 + i},
                )

        def do_post():
            for i in range(20):
                coord.post(MessageType.BENCHMARK_RESULT,
                           sender="triton-fellow", data={"i": i})

        threads = [threading.Thread(target=do_register),
                   threading.Thread(target=do_post)]
        for t in threads: t.start()
        for t in threads:
            t.join(timeout=5.0)
            assert not t.is_alive(), "Thread deadlocked — flock reentrancy bug"

        artifacts = coord._load_artifacts()
        board = coord._load_board()
        assert len(artifacts) == 20
        # 20 register_artifact posts ARTIFACT_READY each + 20 explicit posts = 40
        assert len(board) == 40, f"Expected 40 messages, got {len(board)}"


# ─── SDK MCP server (Track 1.3) ───

def test_sdk_gpu_server_builds():
    """The SDK MCP server must instantiate without error so the
    mcp__gpu__* tools listed in fellow allowed_tools resolve.
    """
    from kernel_agents.mcp_server.sdk_server import build_gpu_mcp_server
    from kernel_agents.mcp_server.server import TOOL_DEFINITIONS
    srv = build_gpu_mcp_server()
    # SDK returns an McpSdkServerConfig dict {type, name, instance}
    assert srv["type"] == "sdk"
    assert srv["name"] == "gpu"
    assert srv["instance"] is not None
    # Sanity: all GPU tools were wrapped (5 core + the `sweep` accelerator + the
    # `oracle` component-bypass falsifier)
    assert len(TOOL_DEFINITIONS) == 7
    expected_names = {td["name"] for td in TOOL_DEFINITIONS}
    assert expected_names == {"build", "test", "bench", "oracle", "sweep", "pmc", "registers"}


def test_orchestrator_options_accepts_gpu_server():
    """ClaudeAgentOptions must accept mcp_servers={'gpu': server} without
    type errors — this is what makes mcp__gpu__build callable from fellows.
    """
    from claude_agent_sdk import ClaudeAgentOptions

    from kernel_agents.mcp_server.sdk_server import build_gpu_mcp_server
    gpu_server = build_gpu_mcp_server()
    opts = ClaudeAgentOptions(
        mcp_servers={"gpu": gpu_server},
        allowed_tools=["mcp__gpu__build", "mcp__gpu__bench"],
    )
    assert opts.mcp_servers == {"gpu": gpu_server}
