# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gates/run_pr_rl_gates.py: what a diff selects, and the run with stand-ins for the gates' scripts; and the verdicts
of G1 and G2 on made-up measurements."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest
from rl_e2e.gates import gate_common, gate_g1_weight_reload, gate_g2_routing_replay
from rl_e2e.gates import run_pr_rl_gates as cli

AKLR = Path(__file__).resolve().parents[3]  # the rules are held to this checkout's own files
RL = ["ci:rl", "ci:gpu"]
SGLANG, PROVIDER = "aklr/plugins/sglang", "aklr/plugins/aiter/provider"
EPOCH, HOOK = f"{SGLANG}/weight_epoch.py", f"{SGLANG}/hook.py"
SELECTOR, MOE_BLOCKS = f"{PROVIDER}/fused_moe/selector.py", f"{SGLANG}/models/moe_blocks.py"
BF16_DIR = f"{PROVIDER}/fused_moe_bf16/impls/flydsl/fused_moe_bf16_shuffled_16x16_model_dim2048_n_experts256_topk8_inter_dim512"
BF16_SCHEMA = f"{BF16_DIR}/41be42dc37ea79fe.json"
NOT_RL = ["docs/env.md", "aklr/plugins/README.md", "tests/plugins/sglang/test_weight_epoch.py",
          f"{SGLANG}/models/qwen3_5/api.py", f"{PROVIDER}/gemm/impls/flydsl/gemm_n2048_k512/399c89562d648773.json"]  # fmt: skip


def selected(plan: dict) -> tuple[bool, bool, list[str]]:
    gates = plan["gates"]
    return gates["g1"]["run"], gates["g2"]["run"], gates["moe_routing_check"]["schemas"]


def tree(root: Path, files: dict[str, str]) -> Path:
    for path, text in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text)
    return root


def schema(contract: str = "fused_moe_bf16@1.0", **shape: int) -> str:
    axes = {name: {"type": "const", "value": n} for name, n in {**cli.MOE_CHECK_SHAPE, **shape}.items()}
    return json.dumps({"contract_id": contract, "axes": {"n_tokens": {"type": "var"}, **axes}})


# ------------------------------------------------------------------ the plan


@pytest.mark.parametrize(
    ("path", "g1", "g2"),
    [
        (EPOCH, "weight_epoch", None),
        (HOOK, "sglang_hook", "sglang_hook"),
        (f"{SGLANG}/__init__.py", "sglang_plugin_init", None),
        (f"{SGLANG}/layers/k3_fp8_linear/api.py", "derived_weight_copy", None),
        (SELECTOR, None, "fused_moe_provider"),
        (BF16_SCHEMA, None, "fused_moe_provider"),
        (f"{PROVIDER}/topk/selector.py", None, "aiter_topk_provider"),
        (MOE_BLOCKS, None, "moe_blocks"),
        (f"{SGLANG}/models/qwen2_moe/api.py", None, "qwen2_moe_block"),
        (f"{SGLANG}/layers/moe_topk/api.py", None, "moe_topk"),
        # a router outside the MoE packages, by what the file says
        (f"{SGLANG}/monokernels/deepseek_v4_pro/glue/gate.py", None, "routing_replay_api (content)"),
        *((path, None, None) for path in NOT_RL),
    ],
)
def test_the_rules_on_aklrs_own_files(path, g1, g2):
    assert (AKLR / path).is_file()
    gates = cli.build_plan(AKLR, [path], RL)["gates"]
    for gate, rule in (("g1", g1), ("g2", g2)):
        assert gates[gate] == {"run": rule is not None, "why": [f"{rule}: {path}"] if rule else []}


def test_a_module_that_names_the_weight_epoch_api_is_g1s_wherever_it_is(tmp_path):
    files = {
        f"{SGLANG}/layers/packed_proj/api.py": "from aklr.plugins.sglang.weight_epoch import on_weight_epoch_change\n",
        f"{SGLANG}/layers/other/api.py": "# the weight epoch, in words only\n",
        "tests/test_packed_proj.py": "import aklr.plugins.sglang.weight_epoch\n",
    }
    made = cli.build_plan(tree(tmp_path, files), [*files, "aklr/deleted.py"], RL)
    assert made["gates"]["g1"]["why"] == [f"weight_epoch_api (content): {SGLANG}/layers/packed_proj/api.py"]
    assert selected(made) == (True, False, [])


@pytest.mark.parametrize(
    ("labels", "runs"),
    [
        (RL, True),
        (["ci:rl", "ci:gpu-direct"], True),
        (["ci:gpu"], False),
        (["ci:rl", "bug"], False),
        ([], False),
    ],
)
def test_the_gates_need_the_rl_label_and_a_gpu_label(labels, runs):
    made = cli.build_plan(AKLR, [EPOCH, BF16_SCHEMA], labels)
    assert selected(made) == ((True, True, [BF16_SCHEMA]) if runs else (False, False, []))
    assert (made["skipped"] is None) is runs and made["gates"]["g1"]["why"] == [f"weight_epoch: {EPOCH}"]


def test_the_routing_check_runs_on_the_bf16_schemas_a_change_reaches(tmp_path):
    changed, committed, wide = (f"{BF16_DIR}/{name}.json" for name in ("a", "b", "c"))
    fp4 = f"{PROVIDER}/fused_moe/impls/flydsl/fused_moe_x/d.json"
    root = tree(tmp_path, {changed: schema(), committed: schema(), wide: schema(model_dim=4096),
                           fp4: schema("fused_moe@1.0"), SELECTOR: "", MOE_BLOCKS: ""})  # fmt: skip

    def check(*files: str) -> dict:
        return cli.build_plan(root, list(files), RL)["gates"]["moe_routing_check"]

    assert check(changed, fp4, f"{BF16_DIR}/deleted.json")["schemas"] == [changed]
    assert check(SELECTOR)["schemas"] == [changed, committed]
    assert check(MOE_BLOCKS)["schemas"] == []
    only_wide = check(wide)
    assert only_wide["run"] is False and only_wide["why"][0].startswith("not checked")


def git(repo: Path, *args: str) -> str:
    cmd = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com", *args]
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


@pytest.fixture
def pull_request(tmp_path) -> Path:
    """A checkout at a branch that renames weight_epoch.py and adds a BF16 schema, while its base `main` moved on."""
    repo = tree(tmp_path / "aklr", {EPOCH: "EPOCH = 0\n" * 20, MOE_BLOCKS: "ROUTES = 1\n"})
    git(repo, "init", "-q", "-b", "main")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "base")
    git(repo, "checkout", "-q", "-b", "pr")
    git(repo, "mv", EPOCH, f"{SGLANG}/epochs.py")
    tree(repo, {BF16_SCHEMA: schema()})
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "the pull request")
    git(repo, "checkout", "-q", "main")
    tree(repo, {MOE_BLOCKS: "ROUTES = 2\n"})
    git(repo, "commit", "-q", "-a", "-m", "the base moves on")
    git(repo, "checkout", "-q", "pr")
    return repo


def test_the_plan_is_of_the_pull_requests_own_commits_with_a_rename_as_both_paths(
    pull_request, tmp_path, monkeypatch
):
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))
    out = tmp_path / "plan.json"
    assert cli.main(["plan", "--base", "main", "--aklr-root", str(pull_request), "--labels", json.dumps(RL), "--out", str(out)]) == 0  # fmt: skip
    gates = json.loads(out.read_text())["gates"]
    assert gates["g1"]["why"] == [f"weight_epoch: {EPOCH}"]
    assert gates["g2"]["why"] == [f"fused_moe_provider: {BF16_SCHEMA}"]
    assert (tmp_path / "output").read_text() == "run_g1=true\nrun_g2_moe=true\n"


# ------------------------------------------------------------------ the run

STAND_IN = """import json, os, sys
with open(os.environ["STAND_IN_LOG"], "a") as log:
    log.write(json.dumps({"argv": sys.argv, "gpu": os.environ.get("CUDA_VISIBLE_DEVICES")}) + "\\n")
sys.exit(3 if os.environ["STAND_IN_FAIL"] in sys.argv[0] else 0)
"""


@pytest.mark.parametrize("failing", ["none", "g1", "g2", "moe_routing_check"])
def test_the_run_starts_every_selected_gate_and_fails_with_any(pull_request, tmp_path, monkeypatch, failing):
    scripts = {name: tmp_path / "stand_ins" / f"{name}.py" for name in cli.SCRIPTS}
    tree(tmp_path / "stand_ins", {f"{name}.py": STAND_IN for name in scripts})
    monkeypatch.setattr(cli, "SCRIPTS", scripts)
    monkeypatch.setenv("STAND_IN_LOG", str(tmp_path / "calls"))
    monkeypatch.setenv("STAND_IN_FAIL", f"/{failing}.py")
    recipe = {"runtime": {"engine_args": ["--max-mamba-cache-size", "1119"]}}
    model = tree(tmp_path / "pruned", {"pruned_model.json": json.dumps({"recipe": recipe})})
    out, work = tmp_path / "out", tmp_path / "work"
    code = cli.main(["run", "--base", "main", "--aklr-root", str(pull_request), "--labels", json.dumps(RL), "--out", str(out),
                     "--model-path", str(model), "--data", "/d.jsonl", "--gpus", "2,5", "--work-dir", str(work),
                     "--aiter-mode", "stack"])  # fmt: skip
    record = json.loads((out / "pr_rl_gates.json").read_text())
    assert (code, record["pass"]) == ((0, True) if failing == "none" else (1, False))
    ended = {gate["name"].split(":")[0]: gate["rc"] for gate in record["gates"]}
    assert ended == {name: 3 if name == failing else 0 for name in ("g1", "g2", "moe_routing_check")}

    g1, g2, moe = (json.loads(line) for line in (tmp_path / "calls").read_text().splitlines())
    # the commands, through the gates' own parsers
    for call, gate, name in ((g1, gate_g1_weight_reload, "g1"), (g2, gate_g2_routing_replay, "g2")):
        monkeypatch.setattr(sys, "argv", call["argv"])
        args = gate.parse_args()
        assert (args.model_path, args.data, args.work_dir) == (str(model), "/d.jsonl", str(work / name))
        assert (args.server_gpu, args.aiter_mode, args.out_json) == (
            "2",
            "stack",
            str(out / cli.RESULTS[name]),
        )
        assert args.server_arg == ["--max-mamba-cache-size", "1119"]
    assert g1["argv"][g1["argv"].index("--sender-gpu") + 1] == "5"
    assert moe["gpu"] == "2" and moe["argv"][1] == str(pull_request / BF16_SCHEMA)


def test_a_run_with_nothing_selected_passes(pull_request, tmp_path):
    model = tree(tmp_path / "m", {"pruned_model.json": '{"recipe": {"runtime": {"engine_args": []}}}'})
    argv = ["run", "--base", "main", "--aklr-root", str(pull_request), "--labels", "[]", "--out", str(tmp_path / "out"),
            "--model-path", str(model), "--data", "/d", "--gpus", "0,1", "--work-dir", "/w", "--aiter-mode", "stack"]  # fmt: skip
    assert cli.main(argv) == 0
    assert json.loads((tmp_path / "out" / "pr_rl_gates.json").read_text())["gates"] == []


# ------------------------------------------------------------------ the verdicts of G1 and G2


def reload_arm(offset: float = 0.0) -> dict:
    """An arm of G1: its scores move with the scaled weights and come back, `offset` nats off."""
    shifts = {"startup": 0.0, "update0": 0.0, "update1": 0.5, "update2": 1.0, "update3": 0.0}
    rounds = [
        {"round": name, "amplitude": shift, "scores": [[-1.0 - shift + offset, -2.0 - shift + offset]],
         "update": {"failed_calls": []}}
        for name, shift in shifts.items()
    ]  # fmt: skip
    del rounds[0]["update"]
    epochs = [{"epoch": n, "with_weight_loader": 700} for n in (1, 2, 3, 4)]
    kept = {"before_pause": {"mean": 0.01}, "after_pause": {"mean": 0.01}}
    return {
        "rounds": rounds,
        "noise": {"mean": 0.02},
        "inflight": {
            "error": None,
            "tokens": 384,
            "wanted": 384,
            "tokens_at_pause": 64,
            "reported_vs_rescored": kept,
        },
        "evidence": {"hooks": 9, "failure_lines": 0, "weight_epochs": epochs},
    }


@pytest.mark.parametrize(
    ("change", "failed"),
    [
        (lambda on: None, []),
        (lambda on: on["evidence"].update(hooks=0), ["1_no_error_hooks_and_weight_loader"]),
        (lambda on: on["evidence"]["weight_epochs"].pop(), ["1_no_error_hooks_and_weight_loader"]),
        (lambda on: on["evidence"]["weight_epochs"][2].update(with_weight_loader=699), ["1_no_error_hooks_and_weight_loader"]),
        (lambda on: on["rounds"][2]["update"]["failed_calls"].append("x"), ["1_no_error_hooks_and_weight_loader"]),
        # stale weights: the scaled update did not reach the scores, or the restored one did not
        (lambda on: on["rounds"][2].update(scores=on["rounds"][0]["scores"]),
         ["2_scores_follow_the_weights", "3_same_scores_as_aklr_off"]),
        (lambda on: on["rounds"][4].update(scores=on["rounds"][3]["scores"]),
         ["2_scores_follow_the_weights", "3_same_scores_as_aklr_off"]),
        (lambda on: on["inflight"].update(tokens=100), ["4_inflight_state_kept"]),
        (lambda on: on["inflight"]["reported_vs_rescored"]["after_pause"].update(mean=0.1), ["4_inflight_state_kept"]),
    ],
)  # fmt: skip
def test_g1_fails_where_an_update_an_epoch_or_the_paused_request_is_lost(change, failed):
    arms = {"off": reload_arm(), "off2": reload_arm(0.001), "on": reload_arm()}
    change(arms["on"])
    checks = gate_g1_weight_reload.verdict(arms)
    assert [name for name, check in checks.items() if not check["pass"]] == failed


def test_g1_holds_the_scores_to_what_two_aklr_off_servers_differ_by():
    def passes(second_off: float, on: float) -> bool:
        arms = {"off": reload_arm(), "off2": reload_arm(second_off), "on": reload_arm(on)}
        return gate_g1_weight_reload.verdict(arms)["3_same_scores_as_aklr_off"]["pass"]

    assert passes(0.001, 0.007) and not passes(0.001, 0.02)


def test_g2_holds_the_routing_to_what_two_aklr_off_servers_agree_on():
    np = pytest.importorskip("numpy")
    shape = {"layers": 2, "experts": 16, "topk": 2}
    rows = np.arange(80, dtype=np.int32).reshape(20, 2, 2) % 16

    def arm(moved: int, **evidence) -> dict:
        """`moved`: how many of the 40 cells route elsewhere."""
        own = rows.copy()
        own.reshape(-1, 2)[:moved] = [14, 3]
        seen = {
            "hooks": 9,
            "routes_served": [],
            "plugin_trace": {},
            "ops_served": [],
            "failure_lines": 0,
            **evidence,
        }
        return {"rows": [own], "same_server_twice": {}, "evidence": seen}

    def failed(on: dict) -> list[str]:
        checks = gate_g2_routing_replay.verdict({"off": arm(0), "off2": arm(8), "on": on}, shape)
        return [name[0] for name, check in checks.items() if not check["pass"]]

    assert failed(arm(8)) == [] and failed(arm(12)) == ["2"]
    assert failed(arm(0, hooks=0)) == ["3"]
    assert failed(arm(0, routes_served=[gate_common.MOE_BLOCK_ROUTES[0]])) == ["3"]
    assert failed(arm(0, plugin_trace={gate_common.SELECT_EXPERTS: {}})) == ["3"]
    repeated = copy.deepcopy(arm(0))
    repeated["rows"][0][0, 0] = [5, 5]
    assert failed(repeated) == ["1"]
