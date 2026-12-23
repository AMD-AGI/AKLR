# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gates/run_pr_rl_gates.py: which gates a diff starts, and that any of them fails the job; and what the weight-reload
and routing-replay gates fail on."""

import json

import pytest
from rl_e2e.gates import gate_common, gate_routing_replay, gate_weight_reload, run_pr_rl_gates

from tests.benchmarks.rl_e2e.git_repo import commit, git

SGLANG, PROVIDER = "aklr/plugins/sglang", "aklr/plugins/aiter/provider"
BF16_SCHEMA = f"{PROVIDER}/fused_moe_bf16/impls/flydsl/shuffled/k.json"
AXES = {name: {"type": "const", "value": value} for name, value in run_pr_rl_gates.MOE_CHECK_SHAPE.items()}


@pytest.mark.parametrize(
    ("path", "text", "runs"),
    [
        (f"{SGLANG}/weight_epoch.py", "", {"weight_reload"}),
        (f"{SGLANG}/hook.py", "", {"weight_reload", "routing_replay"}),
        (f"{SGLANG}/layers/new/api.py", "on_weight_epoch_change(f)", {"weight_reload"}),  # by what it says
        (f"{SGLANG}/models/new/api.py", "select_experts", {"routing_replay"}),
        (f"{SGLANG}/models/moe_blocks.py", "", {"routing_replay"}),
        (BF16_SCHEMA, json.dumps({"axes": AXES}), {"routing_replay", "moe_routing_check"}),
        (f"{PROVIDER}/gemm/selector.py", "", set()),
        ("docs/env.md", "weight_epoch", set()),
    ],
)
def test_a_change_starts_the_gates_of_what_it_touches(tmp_path, path, text, runs):
    (tmp_path / path).parent.mkdir(parents=True)
    (tmp_path / path).write_text(text)
    gates = run_pr_rl_gates.gates_for(tmp_path, [path])
    gates["moe_routing_check"] = run_pr_rl_gates.moe_schemas(tmp_path, [path])
    assert {name for name, why in gates.items() if why} == runs


@pytest.fixture
def repo(tmp_path):
    """A checkout whose head changes a file that selects two gates, against the branch `base`."""
    for text, branch in (("a", "base"), ("b", "head")):
        commit(tmp_path / "aklr", {f"{SGLANG}/hook.py": text})
        git(tmp_path / "aklr", "branch", branch)
    return tmp_path / "aklr"


@pytest.mark.parametrize(("failing", "codes"), [("none", [0, 0]), ("weight_reload", [1, 0])])
def test_a_gate_that_fails_fails_the_job_and_stops_no_other(tmp_path, monkeypatch, repo, failing, codes):
    scripts = {name: tmp_path / f"{name}.py" for name in run_pr_rl_gates.SCRIPTS}
    for name, script in scripts.items():
        script.write_text(f"import sys\nsys.exit({int(name == failing)})\n")
    monkeypatch.setattr(run_pr_rl_gates, "SCRIPTS", scripts)
    argv = ["run", "--base", "base", "--aklr-root", str(repo), "--out", str(tmp_path / "out")]
    argv += ["--model-path", "/m", "--data", "/d", "--gpus", "0,1", "--work-dir", "/w"]
    assert run_pr_rl_gates.main(argv) == int(failing != "none")
    ended = json.loads((tmp_path / "out" / "pr_rl_gates.json").read_text())["gates"]
    assert [(gate["name"], gate["rc"]) for gate in ended] == list(zip(run_pr_rl_gates.PATHS, codes))


def test_the_plan_says_whether_a_gpu_is_needed(tmp_path, monkeypatch, repo):
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))
    for base in ("base", "head"):
        assert run_pr_rl_gates.main(["plan", "--base", base, "--aklr-root", str(repo)]) == 0
    assert (tmp_path / "output").read_text() == "run_gates=true\nrun_gates=false\n"


def reload_arm(offset: float = 0.0) -> dict:
    """An arm of the weight-reload gate: its scores move with the scaled weights and come back, `offset` nats off."""
    shifts = {"startup": 0.0, "update0": 0.0, "update1": 0.5, "update2": 1.0, "update3": 0.0}
    rounds = [
        {
            "round": name,
            "amplitude": shift,
            "scores": [[-1.0 - shift + offset, -2.0 - shift + offset]],
            **({} if name == "startup" else {"update": {"failed_calls": []}}),
        }
        for name, shift in shifts.items()
    ]
    epochs = [{"epoch": n, "with_weight_loader": 700} for n in (1, 2, 3, 4)]
    kept = {"before_pause": {"mean": 0.01}, "after_pause": {"mean": 0.01}}
    flight = {"error": None, "tokens": 384, "wanted": 384, "tokens_at_pause": 64}
    flight["reported_vs_rescored"] = kept
    evidence = {"hooks": 9, "failure_lines": 0, "weight_epochs": epochs}
    return {"rounds": rounds, "noise": {"mean": 0.02}, "inflight": flight, "evidence": evidence}


@pytest.mark.parametrize(
    ("offset", "change", "failed"),
    [
        (0.007, lambda on: None, []),
        (0.02, lambda on: None, ["3"]),
        (0.0, lambda on: on["evidence"]["weight_epochs"].pop(), ["1"]),
        (0.0, lambda on: on["rounds"][2].update(scores=on["rounds"][0]["scores"]), ["2", "3"]),
        (0.0, lambda on: on["inflight"].update(tokens=100), ["4"]),
    ],
    ids=[
        "as off",
        "further off than two off servers",
        "an epoch lost",
        "stale weights",
        "a request cut short",
    ],
)
def test_each_way_the_weight_reload_gate_fails(offset, change, failed):
    arms = {"off": reload_arm(), "off2": reload_arm(0.001), "on": reload_arm(offset)}
    change(arms["on"])
    checks = gate_weight_reload.verdict(arms)
    assert [name[0] for name, check in checks.items() if not check["pass"]] == failed


@pytest.mark.parametrize(
    ("moved", "evidence", "failed"),
    [
        (8, {}, []),
        (12, {}, ["2"]),
        (0, {"hooks": None}, ["3"]),
        (0, {"routes_served": [gate_common.MOE_BLOCK_ROUTES[0]]}, ["3"]),
        (0, {"plugin_trace": {gate_common.SELECT_EXPERTS: {}}}, ["3"]),
    ],
    ids=["as off", "further off than two off servers", "no hooks", "a block served", "the router hooked"],
)
def test_each_way_the_routing_replay_gate_fails(moved, evidence, failed):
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
