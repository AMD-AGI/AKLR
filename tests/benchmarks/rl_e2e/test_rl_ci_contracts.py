# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gates/verify_bench_contract.py on throwaway repositories, and gates/verify_target_served.py on made-up logs."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from rl_e2e.gates import gate_common
from rl_e2e.gates import verify_bench_contract as bench_gate
from rl_e2e.gates import verify_target_served as served_gate

# ------------------------------------------------------------------ the bench contract

GEMM = "aklr/plugins/aiter/provider/gemm/impls/triton/gemm_n16_k2048"
OLD, NEW = f"{GEMM}/{1:016x}.json", f"{GEMM}/{2:016x}.json"
ELSEWHERE = f"aklr/plugins/sglang/models/qwen3_5/impls/triton/gdn_decode/{3:016x}.json"


def schema(source: str, *workloads: dict, **kernel) -> dict:
    return {
        "name": "gemm_n16_k2048",
        "contract_id": "gemm@1.0",
        "axes": {"m": {"type": "var"}, "k": {"type": "const", "value": 2048}},
        "workloads": list(workloads) or [{"axes": {"m": 1}}],
        "kernel": {
            "language": "triton",
            "targets": [{"arch": "gfx950", "hardware": "MI355X"}],
            "author": "",
            "entry_point": "kernel.py::run",
            "sources": [{"path": "kernel.py", "content": source}],
            **kernel,
        },
    }


BASE_TREE = {OLD: schema("old")}


class Change:
    """A repository with the schema files of the base and of the commit tested, and the validation run of it."""

    def __init__(self, root: Path, base: dict[str, dict], tested: dict[str, dict]) -> None:
        self.root, self.tree = root, tested
        root.mkdir(exist_ok=True)
        self.git("init", "-q")
        self.base = self.commit(base)
        self.tested = self.commit(tested)
        self.bench: dict = {"name": "bench", "records": [], "skipped_schemas": {}}
        self.report = {
            "head_sha": self.tested,
            "base_sha": self.base,
            "bench_paths": [],
            "validators": [self.bench],
        }

    def git(self, *args: str) -> str:
        argv = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-C", str(self.root), *args]
        return subprocess.run(argv, check=True, capture_output=True, text=True).stdout.strip()

    def commit(self, tree: dict[str, dict]) -> str:
        for path in self.git("ls-files").splitlines():
            (self.root / path).unlink()
        for path, content in tree.items():
            (self.root / path).parent.mkdir(parents=True, exist_ok=True)
            (self.root / path).write_text(json.dumps(content))
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", "commit")
        return self.git("rev-parse", "HEAD")

    def measure(self, path: str, m: int, ratio: float | None, **fields) -> None:
        record = {
            "schema_path": path,
            "workload": {"axes": {"m": m}},
            "verdict": "passed",
            "is_demoted": False,
            "versus": "baseline",
            "threshold": "hard_entry",
            "comparison": None if ratio is None else {"ratio": ratio},
            "kernel_hash": bench_gate.kernel_hash(self.tree[path]["kernel"]),
            "holds": False,
        }
        self.bench["records"].append({**record, **fields})
        self.report["bench_paths"] = sorted({*self.report["bench_paths"], path})

    def verify(self, **options) -> dict:
        asked = {
            "tested": self.tested,
            "base": self.base,
            "pr_head": self.tested,
            "under": "aklr/plugins/aiter",
        }
        return bench_gate.verify(bench_gate.GitRepo(self.root), self.report, **{**asked, **options})


def new_kernel(root: Path, ratio: float | None, **fields) -> Change:
    change = Change(root, BASE_TREE, {**BASE_TREE, NEW: schema("new")})
    change.measure(NEW, 1, ratio, **fields)
    return change


@pytest.mark.parametrize(
    ("ratio", "fields", "said"),
    [
        (1.0500001, {}, None),
        (1.07, {"versus": "incumbent"}, None),
        (1.08, {"threshold": "retain"}, None),
        (1.05, {}, "ratio 1.0500 is not above 1.05"),
        (1.04, {"versus": "incumbent", "verdict": "not_faster", "is_demoted": True}, "demoted"),
        (1.08, {"verdict": "not_repeatable"}, "verdict 'not_repeatable'"),
        (1.08, {"versus": "unopposed"}, "timed against 'unopposed'"),
        (None, {}, "the point was not timed"),
        (1.08, {"kernel_hash": "0" * 64}, "another kernel than the commit's"),
    ],
)
def test_a_new_point_is_more_than_five_percent_faster_whatever_validate_admitted(
    tmp_path, ratio, fields, said
):
    result = new_kernel(tmp_path, ratio, **fields).verify()
    assert result["verdict"] == ("FAIL" if said else "PASS")
    assert (said or "") in "\n".join(result["errors"]) and len(result["points"]) == 1


def test_two_records_of_one_point_prove_nothing(tmp_path):
    change = new_kernel(tmp_path, 1.02)
    change.measure(NEW, 1, 1.2)
    with pytest.raises(ValueError, match="two records of one point"):
        change.verify()


def test_a_new_point_the_run_did_not_bench_fails(tmp_path):
    change = new_kernel(tmp_path, 1.08)
    change.bench["records"] = []
    assert "no record of the point" in change.verify()["errors"][0]
    change.bench["skipped_schemas"] = {NEW: "requires triton>=3.8"}
    assert "the bench skipped its schema: requires triton>=3.8" in change.verify()["errors"][0]


@pytest.mark.parametrize("stale", ["head_sha", "base_sha"])
def test_a_report_of_another_commit_or_base_fails(tmp_path, stale):
    change = new_kernel(tmp_path, 1.08)
    change.report[stale] = "d" * 40
    result = change.verify()
    assert result["verdict"] == "FAIL" and f"report.json's {stale} is dddd" in result["errors"][0]


@pytest.mark.parametrize("option", ["base", "pr_head"])
def test_the_commit_tested_descends_from_the_base_and_the_pull_requests_head(tmp_path, option):
    change = new_kernel(tmp_path, 1.08)
    unrelated = change.git("commit-tree", "-m", "unrelated", change.git("write-tree"))
    if option == "base":
        change.report["base_sha"] = unrelated
    result = change.verify(**{option: unrelated})
    assert result["verdict"] == "FAIL" and f"{unrelated} is not a commit" in result["errors"][-1]


CARRIED = {"holds": True, "threshold": "retain"}


def test_a_point_the_base_holds_is_carried_over_and_does_not_stand_in_for_a_new_one(tmp_path):
    change = Change(tmp_path, BASE_TREE, {OLD: schema("old", {"axes": {"m": 1}}, {"axes": {"m": 2}})})
    change.measure(OLD, 1, 1.01, **CARRIED)
    change.measure(OLD, 2, 1.2)
    result = change.verify()
    assert (result["verdict"], result["carried_over"], len(result["points"])) == ("PASS", 1, 1)
    change.bench["records"][1]["comparison"]["ratio"] = 1.03
    assert [p["workload_key"] for p in change.verify()["points"] if p["failures"]] == ["m=2"]


def test_a_point_the_run_does_not_hold_is_judged_as_new_though_the_base_has_it(tmp_path):
    change = Change(tmp_path, BASE_TREE, BASE_TREE)
    change.measure(OLD, 1, 1.01, holds=False)
    assert "ratio 1.0100" in change.verify()["errors"][0]
    change.bench["records"] = []  # benched, and nothing said of it
    assert change.verify()["verdict"] == "FAIL"


@pytest.mark.parametrize(
    "tested",
    [
        schema("old", {"axes": {"m": 1}, "scalars": {"epsilon": 1e-4}}),
        schema("old", language="hip"),
        schema("old", targets=[{"arch": "gfx942", "hardware": "MI300X"}]),
        schema("old", requires={"triton": ">=9"}),
    ],
    ids=["scalars", "language", "targets", "requires"],
)
def test_other_scalars_or_another_kernel_spec_make_a_new_point(tmp_path, tested):
    change = Change(tmp_path, BASE_TREE, {OLD: tested})
    change.measure(OLD, 1, 1.02, **CARRIED)
    assert change.verify()["verdict"] == "FAIL"


def test_a_schema_edited_around_its_kernel_and_a_deleted_one_need_no_measurement(tmp_path):
    reworded = schema("old", author="someone") | {"description": "reworded"}
    change = Change(tmp_path, {**BASE_TREE, NEW: schema("new")}, {OLD: reworded})
    result = change.verify()
    assert (result["verdict"], result["points"], result["carried_over"]) == ("PASS", [], 1)


def test_the_same_kernel_in_a_new_file_needs_a_measurement(tmp_path):
    change = Change(tmp_path, BASE_TREE, {**BASE_TREE, NEW: schema("old")})
    assert "no record of the point" in change.verify()["errors"][0]


def test_a_report_answers_for_the_directory_it_validated(tmp_path):
    change = Change(tmp_path, BASE_TREE, {**BASE_TREE, NEW: schema("new"), ELSEWHERE: schema("gdn")})
    change.measure(NEW, 1, 1.10)
    assert change.verify()["verdict"] == "PASS"
    assert [p["schema_path"] for p in change.verify(under="aklr/plugins")["points"] if p["failures"]] == [
        ELSEWHERE
    ]


def test_the_command_line_writes_the_result_and_fails_without_a_report(tmp_path, capsys):
    change = new_kernel(tmp_path / "aklr", 1.08)
    out = tmp_path / "out" / "aiter.json"
    argv = ["--repo", str(change.root), "--report", str(tmp_path), "--under", "aklr/plugins/aiter", "--out-json", str(out),
            "--expect-tested", change.tested, "--expect-base", change.base, "--pr-head", change.tested]  # fmt: skip
    assert bench_gate.main(argv) == 1 and "FAIL no report.json" in capsys.readouterr().out
    (tmp_path / "report.json").write_text(json.dumps(change.report))
    assert bench_gate.main(argv) == 0 and json.loads(out.read_text())["verdict"] == "PASS"


def test_the_kernel_hash_is_aklrs():
    """Pinned against KernelSpec.content_hash."""
    kernel = {
        "author": "someone",
        "entry_point": "kernel.py::run",
        "sources": [
            {"path": "helper.py", "content": "X = 1\n"},
            {
                "path": "kernel.py",
                "content": "def run(*, a, b, out, **_):\n    out.copy_(a @ b.mT)\n# café\n",
            },
        ],
    }
    assert (
        bench_gate.kernel_hash(kernel) == "38f52330ea103b0349dc346b261581c491ad1b545c8208096b9d5c8da9e33a55"
    )


# ------------------------------------------------------------------ the startup guard

ROUTES = served_gate.REQUIRED_ROUTES
PIDS = (4101, 4111, 4121, 4131)
ACTOR = "\x1b[36m(CommandActor pid=8000)\x1b[0m "


def applied(pid: int, role: str = "scheduler", *, routes=ROUTES, count: str | None = None) -> str:
    return (
        f"{ACTOR}[2026-12-17 10:00:00] WARNING aklr applied {count or f'{len(routes)}/{len(routes)}'} sglang hooks on "
        f"sglang 1.0.1.dev99; role={role} pid={pid} targets={','.join(routes)}"
    )


def provider(pid: int, role: str = "scheduler", **fields) -> str:
    said = {
        "aiter_plugin": "1",
        "enabled": "aklr",
        "asks_aklr": "true",
        "kill_switch": "false",
        "config_source": "api",
    }
    values = " ".join(f"{name}={value}" for name, value in {**said, **fields}.items())
    return f"aklr aiter_provider status; role={role} pid={pid} {values} eligible_ops=gemm_a16w16:1"


def epoch(pid: int, n: int) -> str:
    # behind a progress bar Ray's actor prefix is missing
    return (
        f"Capturing batches:   0%|          | 0/20 [00:00<?, ?it/s][2026-12-17 10:05:00 PID{pid}] aklr weight epoch {n} "
        "(end_weight_update): 0 callbacks, weight_loader on 784 of 966 parameters"
    )


def run_log(*more: str, schedulers: tuple[int, ...] = PIDS) -> str:
    lines = [ACTOR + "INFO router listening on :3000"]
    for pid in schedulers:
        lines += [applied(pid - 1, "engine"), applied(pid), applied(pid + 1, "detokenizer")]
    return "\n".join([*lines, *more])


def guard(log: str, **options) -> dict:
    asked = {"aklr_enabled": True, "expected_engines": 4, "aiter_mode": "image"}
    return served_gate.verify(log, **{**asked, **options})


def test_a_run_whose_engines_all_hooked_passes():
    result = guard(run_log())
    assert (result["verdict"], result["errors"]) == ("PASS", [])


@pytest.mark.parametrize(
    ("log", "said"),
    [
        (run_log(schedulers=PIDS[:3]), "[MISSING ENGINES] 3 schedulers"),
        (run_log(schedulers=(*PIDS, 4141)), "[UNEXPECTED ENGINES] 5 schedulers"),
        (run_log(applied(4140, "engine"), applied(4142, "detokenizer"), schedulers=PIDS[:3]), "3 schedulers"),
        (run_log("ERROR Failed to load plugin aklr from group sglang.srt.plugins"), "Failed to load plugin"),
        (run_log("aklr: sglang applied 7 of the 8 hooks AKLR registered"), "sglang applied 7 of the 8"),
        (run_log("WARNING aklr applied 8/8 sglang hooks on sglang 1.0"), "without role and pid"),
        (run_log(applied(PIDS[0], "detokenizer")), "one process has one role"),
        (run_log(applied(50, "engine", routes=ROUTES[:-1])), f"without ['{ROUTES[-1]}']"),
        (run_log(applied(50, "engine", count="7/8")), "[engine pid=50] applied 7/8 hooks and names 8"),
        (run_log(applied(50, "engine", routes=(*ROUTES, ROUTES[0]))), "applied 9/9 hooks and names 8"),
    ],
)
def test_an_engine_that_is_missing_or_did_not_hook_everything_fails(log, said):
    result = guard(log)
    assert result["verdict"] == "FAIL" and said in "\n".join(result["errors"])


@pytest.mark.parametrize(
    "fields",
    [
        {"asks_aklr": "false", "kill_switch": "true"},
        {"enabled": "none", "asks_aklr": "false", "config_source": "default-deny"},
        {"enabled": "none", "asks_aklr": "false", "kill_switch": "-", "config_source": "absent"},
        {"aiter_plugin": "capture"},
        {"role": "detokenizer"},
        None,
    ],
    ids=["kill_switch", "default_deny", "no_plugin_interface", "capture", "another_role", "no_line"],
)
def test_on_the_stack_aiter_every_scheduler_says_aiter_asks_aklr(fields):
    asking = [provider(pid) for pid in PIDS[1:]]
    assert guard(run_log(provider(PIDS[0]), *asking), aiter_mode="stack")["verdict"] == "PASS"
    first = [] if fields is None else [provider(PIDS[0], **fields)]
    (error,) = guard(run_log(*first, *asking), aiter_mode="stack")["errors"]
    assert error.startswith(f"[scheduler pid={PIDS[0]}] [AITER PROVIDER UNCONFIRMED]")


def test_on_the_images_aiter_no_process_was_started_as_a_provider():
    assert "[AITER PROVIDER UNEXPECTED]" in guard(run_log(provider(PIDS[0])))["errors"][0]
    with pytest.raises(ValueError, match="aiter_mode"):
        guard(run_log(), aiter_mode="capture")


@pytest.mark.parametrize(
    ("logged", "said"),
    [([1, 2, 3], None), ([1, 2], "[1, 2], expected 1..3"), ([1, 2, 2, 3], "not strictly increasing"),
     ([1, 3, 2], "not strictly increasing")],
)  # fmt: skip
def test_every_scheduler_counted_each_weight_update_once(logged, said):
    others = [epoch(pid, n) for pid in PIDS[1:] for n in (1, 2, 3)]
    stray = [epoch(999, 3)]  # of a process that confirmed nothing
    result = guard(run_log(*stray, *others, *(epoch(PIDS[0], n) for n in logged)), expect_weight_epochs=3)
    assert (said or "") in "\n".join(result["errors"]) and (result["verdict"] == "FAIL") is (said is not None)
    assert result["weight_epochs"]["schedulers"][f"scheduler pid={PIDS[0]}"]["logged"] == len(logged)


def test_a_run_without_aklr_has_no_line_of_it():
    assert guard(ACTOR + "INFO Loaded plugin sgl_amd_mono", aklr_enabled=False)["verdict"] == "PASS"
    result = guard(run_log(op(PIDS[0])), aklr_enabled=False)
    assert result["errors"] == [
        "AKLR is off and the log has 12 aklr applied lines",
        "AKLR is off and the log has 1 [aklr op] lines",
    ]


# ------------------------------------------------------------------ the routing replay's guard


def plugin(target: str, result: str) -> str:
    return f"[aklr plugin] pid={PIDS[0]} framework=sglang target={target} route=aklr.x.y result={result} reason=replay"


BLOCK = gate_common.MOE_BLOCK_ROUTES[0]
NOT_BLOCK = tuple(route for route in ROUTES if route not in gate_common.MOE_BLOCK_ROUTES)


@pytest.mark.parametrize(
    ("log", "judged_on", "said"),
    [
        (run_log(plugin(BLOCK, "fallback")), "route", None),
        (run_log("[aklr op] pid=4101 contract=gemm@1.0 scenario=- point=- result=fallback kernel=- reason=x"), "op", None),
        (run_log(plugin(BLOCK, "served")), "route", "the block's router is skipped"),
        (run_log("[aklr op] pid=4101 contract=qwen2_moe_router_experts@1.0 scenario=s point=n=1 result=served "
                 "kernel=triton:s:0 reason=-"), "op", "a whole MoE block was served"),
        (run_log(plugin(BLOCK, "fallback"), applied(50, routes=(*ROUTES, gate_common.SELECT_EXPERTS))), "route",
         "select_experts is hooked in pid 50 (scheduler)"),
        (run_log(plugin(BLOCK, "fallback"), plugin(gate_common.SELECT_EXPERTS, "fallback")), "route",
         "routes select_experts"),
        (run_log(), None, "no [aklr op] line of a scheduler"),
        (run_log(applied(4101, routes=NOT_BLOCK), schedulers=()), None, "name no block route"),
    ],
    ids=["route_trace", "op_trace", "block_route_served", "block_op_served", "hooked", "routed", "untraced", "not_hooked"],
)  # fmt: skip
def test_the_replay_guard_needs_a_log_that_would_show_a_served_block(log, judged_on, said):
    result = served_gate.r3_guard(log)
    assert (result["judged_on"], result["pass"]) == (judged_on, said is None)
    assert (said or "") in "\n".join(result["problems"])
    checked = guard(log, expect_r3_guard=True)
    assert checked["r3_guard"] == result
    assert any(error.startswith("[R3 GUARD]") for error in checked["errors"]) is (said is not None)


# ------------------------------------------------------------------ one target in a scheduler's lines

# as AKLR's fused_moe writes both: the schema also states gate_up_rows, which its contract derives, and leaves out
# global_experts, which the contract fills with a default
TARGET = {
    "workload_key": "n_tokens=8",
    "contract_id": "fused_moe@1.0",
    "scenario": "fused_moe_model_dim4096",
    "point": "n_tokens=8,model_dim=4096,gate_up_rows=512",
    "kernel_refs": ["flydsl:fused_moe_model_dim4096:dddddddddddd", "flydsl:its_twin:dddddddddddd"],
}
POINT = "n_tokens=8,model_dim=4096,global_experts=1"


def op(pid: int = 7, *, scenario=TARGET["scenario"], point=POINT, result="served", kernel=TARGET["kernel_refs"][0],
       reason="-") -> str:  # fmt: skip
    return (f"[aklr op] pid={pid} contract=fused_moe@1.0 scenario={scenario} point={point} result={result} "
            f"kernel={kernel} reason={reason}")  # fmt: skip


FALLBACK = {"result": "fallback", "kernel": "-"}


@pytest.mark.parametrize(
    ("line", "state"),
    [
        (op(), "served"),
        (op(kernel=TARGET["kernel_refs"][1]), "served"),
        (op(kernel="hip:fused_moe_model_dim4096:dddddddddddd"), "other_kernel"),
        (op(reason="not_qualified", **FALLBACK), "fallback"),
        (op(point="n_tokens=16,model_dim=4096,global_experts=1"), "other_point_only"),
        (op(point="model_dim=4096,global_experts=1"), "other_point_only"),
        (op(scenario="fused_moe_model_dim4096_global_experts257"), "other_point_only"),
        (op(scenario="-", point="-", reason="out_of_contract", **FALLBACK), "unkeyed_only"),
        (op().replace("fused_moe@1.0", "gemm@1.0"), "absent"),
    ],
)
def test_a_target_is_served_by_its_kernel_at_its_point_and_nothing_else_stands_in(line, state):
    process = served_gate.read_processes(f"{applied(7)}\n{line}")["processes"][7]
    assert served_gate.judge_target(TARGET, process["ops"])["state"] == state


def test_a_line_from_before_its_process_confirmed_its_hooks_is_not_read():
    assert served_gate.read_processes(f"{op()}\n{applied(7)}")["processes"][7]["ops"] == []
