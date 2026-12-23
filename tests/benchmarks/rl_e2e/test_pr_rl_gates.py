# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gates/run_pr_rl_gates.py: which gates a diff starts and that any of them fails the job; and what the weight-reload and routing-replay gates fail on."""

import json
import subprocess

import pytest
from rl_e2e.gates import gate_common, gate_routing_replay, gate_weight_reload, run_pr_rl_gates

RL = ["ci:rl", "ci:gpu"]
SGLANG, PROVIDER = "aklr/plugins/sglang", "aklr/plugins/aiter/provider"
BF16_SCHEMA = f"{PROVIDER}/fused_moe_bf16/impls/flydsl/shuffled/k.json"
AXES = {name: {"type": "const", "value": value} for name, value in run_pr_rl_gates.MOE_CHECK_SHAPE.items()}


@pytest.mark.parametrize(
    ("path", "text", "labels", "runs"),
    [
        (f"{SGLANG}/weight_epoch.py", "", RL, {"weight_reload"}),
        (f"{SGLANG}/hook.py", "", RL, {"weight_reload", "routing_replay"}),
        (
            f"{SGLANG}/layers/new/api.py",
            "on_weight_epoch_change(f)",
            RL,
            {"weight_reload"},
        ),  # by what the file says
        (f"{SGLANG}/models/new/api.py", "select_experts", RL, {"routing_replay"}),
        (f"{SGLANG}/models/moe_blocks.py", "", RL, {"routing_replay"}),
        (
            BF16_SCHEMA,
            json.dumps({"contract_id": "fused_moe_bf16@1.0", "axes": AXES}),
            RL,
            {"routing_replay", "moe_routing_check"},
        ),
        (f"{PROVIDER}/gemm/selector.py", "", RL, set()),
        ("docs/env.md", "weight_epoch", RL, set()),
        (f"{SGLANG}/weight_epoch.py", "", ["ci:gpu"], set()),
        (f"{SGLANG}/weight_epoch.py", "", ["ci:rl"], set()),
    ],
)
def test_a_change_starts_the_gates_of_what_it_touches(tmp_path, path, text, labels, runs):
    (tmp_path / path).parent.mkdir(parents=True)
    (tmp_path / path).write_text(text)
    gates = run_pr_rl_gates.build_plan(tmp_path, [path], labels)["gates"]
    assert {name for name, gate in gates.items() if gate["run"]} == runs


@pytest.mark.parametrize(("failing", "code"), [("none", 0), ("weight_reload", 1), ("routing_replay", 1)])
def test_a_gate_that_fails_fails_the_job_and_stops_no_other(tmp_path, monkeypatch, failing, code):
    repo, scripts = tmp_path / "aklr", {name: tmp_path / f"{name}.py" for name in run_pr_rl_gates.SCRIPTS}
    for name, script in scripts.items():
        script.write_text(f"import sys\nsys.exit({int(name == failing)})\n")
    monkeypatch.setattr(run_pr_rl_gates, "SCRIPTS", scripts)

    def commit(text: str) -> None:
        (repo / SGLANG).mkdir(parents=True, exist_ok=True)
        (repo / SGLANG / "hook.py").write_text(text)
        for args in (["init", "-q", "-b", "main"], ["add", "-A"], ["commit", "-q", "-m", "commit"]):
            subprocess.run(
                ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                check=True,
            )

    commit("a")
    subprocess.run(["git", "-C", str(repo), "branch", "base"], check=True)
    commit("b")
    argv = ["run", "--base", "base", "--aklr-root", str(repo), "--labels", json.dumps(RL), "--out", str(tmp_path / "out"),
            "--model-path", "/m", "--data", "/d", "--gpus", "0,1", "--work-dir", "/w", "--aiter-mode", "stack"]  # fmt: skip
    assert run_pr_rl_gates.main(argv) == code
    ended = json.loads((tmp_path / "out" / "pr_rl_gates.json").read_text())["gates"]
    assert [gate["rc"] for gate in ended] == [
        int(name == failing) for name in ("weight_reload", "routing_replay")
    ]


def reload_arm(offset: float = 0.0) -> dict:
    """An arm of the weight-reload gate: its scores move with the scaled weights and come back, `offset` nats off."""
    shifts = {"startup": 0.0, "update0": 0.0, "update1": 0.5, "update2": 1.0, "update3": 0.0}
    rounds = [{"round": name, "amplitude": shift, "scores": [[-1.0 - shift + offset, -2.0 - shift + offset]],
               **({} if name == "startup" else {"update": {"failed_calls": []}})} for name, shift in shifts.items()]  # fmt: skip
    return {
        "rounds": rounds, "noise": {"mean": 0.02},
        "inflight": {"error": None, "tokens": 384, "wanted": 384, "tokens_at_pause": 64,
                     "reported_vs_rescored": {"before_pause": {"mean": 0.01}, "after_pause": {"mean": 0.01}}},
        "evidence": {"hooks": 9, "failure_lines": 0,
                     "weight_epochs": [{"epoch": n, "with_weight_loader": 700} for n in (1, 2, 3, 4)]},
    }  # fmt: skip


@pytest.mark.parametrize(
    ("on", "change", "failed"),
    [
        (0.007, lambda on: None, []),
        (0.02, lambda on: None, ["3"]),  # further off than two AKLR-off servers are from each other
        (0.0, lambda on: on["evidence"]["weight_epochs"].pop(), ["1"]),
        (
            0.0,
            lambda on: on["rounds"][2].update(scores=on["rounds"][0]["scores"]),
            ["2", "3"],
        ),  # stale weights
        (0.0, lambda on: on["inflight"].update(tokens=100), ["4"]),
    ],
)
def test_the_weight_reload_gate_fails_where_an_update_an_epoch_or_the_paused_request_is_lost(
    on, change, failed
):
    arms = {"off": reload_arm(), "off2": reload_arm(0.001), "on": reload_arm(on)}
    change(arms["on"])
    assert [
        name[0] for name, check in gate_weight_reload.verdict(arms).items() if not check["pass"]
    ] == failed


@pytest.mark.parametrize(
    ("moved", "evidence", "failed"),
    [
        (8, {}, []),
        (12, {}, ["2"]),  # more than two AKLR-off servers differ in
        (0, {"hooks": 0}, ["3"]),
        (0, {"routes_served": [gate_common.MOE_BLOCK_ROUTES[0]]}, ["3"]),
        (0, {"plugin_trace": {gate_common.SELECT_EXPERTS: {}}}, ["3"]),
    ],
)
def test_the_routing_replay_gate_fails_where_the_replay_would_record_other_experts(moved, evidence, failed):
    np = pytest.importorskip("numpy")

    def arm(cells: int, **seen) -> dict:
        """Of the 40 cells, `cells` route elsewhere."""
        rows = np.arange(80, dtype=np.int32).reshape(20, 2, 2) % 16
        rows.reshape(-1, 2)[:cells] = [14, 3]
        clean = {"hooks": 9, "routes_served": [], "plugin_trace": {}, "ops_served": [], "failure_lines": 0}
        return {"rows": [rows], "same_server_twice": {}, "evidence": clean | seen}

    arms = {"off": arm(0), "off2": arm(8), "on": arm(moved, **evidence)}
    checks = gate_routing_replay.verdict(arms, {"layers": 2, "experts": 16, "topk": 2})
    assert [name[0] for name, check in checks.items() if not check["pass"]] == failed
