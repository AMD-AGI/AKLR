import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd"))

from common.worker.result import Outcome, Result
from scenarios.kernel.workers.kernel import plan_check, schema_file
from scenarios.kernel.workers.kernel.aiter_source import aiter_source
from scenarios.kernel.workers.kernel.target import KernelTarget
from scenarios.kernel.workers.kernel.worker import KernelWorker, read_gpu_use


def plan(monkeypatch, tmp_path, targets, **inputs):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("INPUTS", json.dumps({"issue": "12", "targets": json.dumps(targets), **inputs}))
    monkeypatch.setenv("GITHUB_SHA", "0" * 40)
    monkeypatch.setenv("GITHUB_WORKFLOW", "kernel-worker")
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))
    KernelWorker().main(["plan"])
    matrix = json.loads((tmp_path / "output").read_text().splitlines()[-1].removeprefix("matrix="))
    return [[target["id"] for target in job["targets"]] for job in matrix["include"]]


def test_plan_gives_a_machine_as_many_targets_as_it_says_in_their_order(monkeypatch, tmp_path):
    names = [f"t{number}" for number in range(30)]
    targets = [{"id": name, "ranks": 2, "simulate": "success"} for name in names]
    assert plan(monkeypatch, tmp_path, targets) == [names[:24], names[24:]]
    assert plan(monkeypatch, tmp_path, targets, machine_targets="") == [names[:24], names[24:]]
    assert plan(monkeypatch, tmp_path, targets, machine_targets="12") == [
        names[:12],
        names[12:24],
        names[24:],
    ]
    assert plan(monkeypatch, tmp_path, targets, machine_targets="40") == [names]
    for refused in ("0", "many", "-3"):
        with pytest.raises(SystemExit, match="machine_targets"):
            plan(monkeypatch, tmp_path, targets, machine_targets=refused)


def write_recipe(root, framework, recipe):
    path = root / f"benchmarks/e2e_perf/recipes/Org/mi355x/{framework}/serving.model.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(recipe))


def test_the_kernels_of_a_request_are_written_on_the_aiter_of_its_workload(tmp_path):
    write_recipe(tmp_path, "sglang", {})
    write_recipe(tmp_path, "vllm", {"aiter": "stack"})
    branch = "shepherd/inference-1"
    assert aiter_source(tmp_path, branch, "model/mi355x/sglang/8k1k") == "image"
    assert aiter_source(tmp_path, branch, "model/mi355x/vllm/8k1k") == "stack"
    assert aiter_source(tmp_path, "", "") == "stack"
    for workload in ("", "other/mi355x/vllm/8k1k", "model"):
        with pytest.raises(ValueError, match="workload"):
            aiter_source(tmp_path, branch, workload)


def test_a_plan_on_a_branch_without_a_workload_is_refused_with_the_reason(monkeypatch, tmp_path):
    targets = json.dumps([{"id": "a", "simulate": "success"}])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("INPUTS", json.dumps({"targets": targets, "branch": "shepherd/inference-1"}))
    monkeypatch.setenv("GITHUB_SHA", "0" * 40)
    monkeypatch.setenv("GITHUB_WORKFLOW", "kernel-worker")
    with pytest.raises(SystemExit):
        KernelWorker().main(["plan"])
    assert "needs `workload`" in json.loads((tmp_path / "plan.json").read_text())["refused"]


def write_schema(
    root, op_type, name, points, sources=(), inputs=("a", "b"), language="flydsl", entry="kernel.py::run"
):
    path = root / f"aklr/plugins/aiter/{op_type}/impls/{language}/{name}/{len(points)}{len(sources)}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    workloads = [{"axes": {"m": point}} for point in points]
    schema = {
        "contract_id": f"{op_type}@1.0",
        "attrs": {"tp_size": 4},
        "op_type": op_type,
        "inputs": dict.fromkeys(inputs),
        "workloads": workloads,
        "kernel": {"language": language, "entry_point": entry, "targets": [], "sources": sources},
    }
    path.write_text(json.dumps(schema))
    contract = root / f"aklr/plugins/aiter/{op_type}/contract.py"
    if not contract.exists():
        contract.write_text(f'import torch\nOpContract(contract_id="{op_type}@1.0")\n')


def test_plan_refuses_a_schema_that_cannot_start(monkeypatch, tmp_path):
    for module in (plan_check, schema_file):
        monkeypatch.setattr(module, "CODE", tmp_path)
    write_schema(tmp_path, "gemm", "plain", [1, 8])
    write_schema(tmp_path, "gemm", "plain", [1], sources=["kernel.py"])
    write_schema(tmp_path, "gemm", "tuned", [1], sources=["kernel.py"], language="triton")
    write_schema(tmp_path, "gemm", "tuned", [1], ["kernel.hip"], language="hip", entry="kernel.hip::run")
    write_schema(tmp_path, "gemm", "odd", [1], sources=["kernel.py"], entry="kernel.py::run_head")
    write_schema(tmp_path, "gemm", "wide", [1, 512])
    split = KernelTarget(id="a", schema="wide", points=[{"m": 1}])
    assert KernelWorker().report_columns(split, None)["Points"] == 1
    write_schema(tmp_path, "gemm", "scaled", [1], inputs=("a", "b", "a_scale"))
    write_schema(tmp_path, "moe", "moe", [1])
    (tmp_path / "start").mkdir()
    (tmp_path / "start/kernel.py").touch()

    def plan_one(**fields):
        return plan(monkeypatch, tmp_path, [{"id": "a", **fields}])

    assert plan_one(schema="plain") == [["a"]]
    assert plan_one(schema="aklr/plugins/aiter/gemm/impls/flydsl/wide/20.json") == [["a"]]
    regimes = [{"id": f"m{m}", "schema": "wide", "points": [{"m": m}]} for m in (1, 512)]
    assert plan(monkeypatch, tmp_path, regimes) == [["m1", "m512"]]
    served = "aklr/plugins/aiter/gemm/impls/flydsl/plain/11.json"
    triton, hip = (
        f"aklr/plugins/aiter/gemm/impls/{language}/tuned/11.json" for language in ("triton", "hip")
    )
    odd = "aklr/plugins/aiter/gemm/impls/flydsl/odd/11.json"
    assert plan_one(schema=served) == [["a"]]
    for backend in ("triton", "tlx"):
        assert plan_one(schema=triton, backend=backend) == [["a"]]
    assert plan_one(schema=hip, starting_kernel="start") == [["a"]]
    assert plan_one(measure=[served, hip]) == [["a"]]
    outside = tmp_path.parent / "outside.json"
    outside.write_text((tmp_path / served).read_text())
    link = tmp_path / "aklr/plugins/aiter/gemm/impls/flydsl/plain/link.json"
    link.symlink_to(outside)
    for start in ("start", "start/kernel.py"):
        assert plan_one(schema="moe", starting_kernel=start) == [["a"]]
    # The agent writes the first one.
    for name in ("moe", "scaled"):
        assert plan_one(schema=name) == [["a"]]
    write_schema(tmp_path, "moe", "small", [1], sources=["kernel.py"], language="triton")
    small = "aklr/plugins/aiter/moe/impls/triton/small/11.json"
    empty = "aklr/plugins/aiter/moe/impls/flydsl/moe/10.json"
    assert plan_one(schema=empty, starting_kernel=small, backend="triton") == [["a"]]
    for fields, reason in (
        ({"schema": "unknown"}, "0 files without a kernel"),
        ({"schema": "aklr/plugins/aiter/gemm/impls/flydsl/plain/none.json"}, "not a schema file"),
        ({"schema": str(link.relative_to(tmp_path))}, "not a schema file"),
        ({"schema": triton}, "cannot start from the kernel"),
        ({"schema": hip}, "cannot start from the kernel"),
        ({"schema": odd}, "cannot start from the kernel"),
        ({"measure": ["aklr/plugins/aiter/gemm/impls/flydsl/wide/20.json"]}, "has no kernel to measure"),
        ({"schema": "plain", "points": [{"m": 2}]}, "has no Point"),
        ({"schema": "moe", "starting_kernel": "none"}, "not in AKLR"),
        ({"schema": "moe", "starting_kernel": small}, "cannot start from the kernel"),
        ({"schema": "moe", "starting_kernel": empty}, "has no kernel"),
        ({"schema": "moe", "starting_kernel": "/etc/passwd"}, "not in AKLR"),
    ):
        with pytest.raises(SystemExit, match=reason):
            plan_one(**fields)


def test_plan_refuses_fewer_gpus_than_the_contract_of_a_kernel_names(monkeypatch, tmp_path):
    for module in (plan_check, schema_file):
        monkeypatch.setattr(module, "CODE", tmp_path)
    write_schema(tmp_path, "gemm", "plain", [1], sources=["kernel.py"])
    write_schema(tmp_path, "shard", "shard", [1], sources=["kernel.py"])
    contract = tmp_path / "aklr/plugins/aiter/shard/contract.py"
    contract.write_text('import torch\nOpContract(contract_id="shard@1.0", ranks="tp_size")\n')
    plain, shard = (f"aklr/plugins/aiter/{op}/impls/flydsl/{op}/11.json" for op in ("gemm", "shard"))
    plain = plain.replace("gemm/11", "plain/11")
    for fields in ({"schema": shard}, {"measure": [plain, shard]}):
        with pytest.raises(SystemExit, match="runs on 4 GPUs, ranks is 1"):
            plan(monkeypatch, tmp_path, [{"id": "a", **fields}])
        assert plan(monkeypatch, tmp_path, [{"id": "a", "ranks": 4, **fields}]) == [["a"]]


@pytest.mark.parametrize(
    "fields",
    [
        {"schema": ""},
        {"schema": "../x"},
        {"schema": "aklr/plugins/../x.json"},
        {"measure": []},
        {"measure": ["gemm"]},
        {"measure": ["aklr/plugins/a.json"]},
        {"measure": ["aklr/plugins/a.json", "aklr/plugins/a.json"], "schema": ""},
        {"backend": "hip"},
        {"starting_kernel": 1},
        {"points": []},
        {"points": [1]},
        {"points": [{"m": 1}, {"m": 1}]},
        {"served": [{"m": 1}]},
        {"served": [{"axes": {"m": 1}, "microseconds": 0}]},
        {"ranks": 0},
        {"ranks": 9},
        {"ranks": True},
        {"hours": 0.5},
        {"hours": True},
        {"measure": ["aklr/plugins/a.json"], "schema": "", "hours": 13},
        {"speedup": 0.9},
        {"speedup": "2"},
        {"simulate": "skip"},
        {"devices": [0]},
    ],
)
def test_a_target_outside_the_interface_is_refused(fields):
    with pytest.raises(ValueError, match=list(fields)[-1] if "hours" in fields else next(iter(fields))):
        KernelTarget.from_dict({"id": "a", "schema": "gemm", **fields})


def test_the_report_shows_the_slowest_point_and_every_point_as_evidence():
    target = KernelTarget(id="a", schema="gemm", speedup=1.1)
    points = [
        {"kernel": "k.json", "axes": {"m": 1}, "accuracy": "passed", "speedup": 1.05, "over_served": None},
        {"kernel": "k.json", "axes": {"m": 8}, "accuracy": "passed", "speedup": 1.4, "over_served": 1.2},
    ]
    result = Result(target=target, outcome=Outcome.UNMET, reason="time", details={"points": points})
    columns = KernelWorker().report_columns(target, result)
    assert columns["Slowest / fastest Point"] == "1.050x / 1.400x"
    assert columns["Points"] == "all"
    assert columns["Goal"] == "every Point 1.1x"
    rows = KernelWorker().report_details(target, result)
    assert [row["Over the baseline"] for row in rows] == ["1.050x", "1.400x"]
    assert [row["Over the served kernel"] for row in rows] == ["-", "1.200x"]
    assert KernelWorker().report_details(target, None) == []


def test_the_report_of_a_measurement_shows_why_a_kernel_was_rejected():
    target = KernelTarget(id="a", measure=["aklr/plugins/a.json", "aklr/plugins/b.json"])
    point = {"kernel": "aklr/plugins/a.json", "axes": {"m": 1}, "accuracy": "passed", "speedup": 1.1}
    details = {
        "points": [{**point, "over_served": None}],
        "rejections": {"aklr/plugins/b.json": "wrong"},
    }
    result = Result(target=target, outcome=Outcome.SUCCESS, reason="", details=details)
    columns = KernelWorker().report_columns(target, result)
    assert (columns["Schema"], columns["Goal"]) == ("2 kernel files", "measured")
    rows = KernelWorker().report_details(target, result)
    assert [row["Verdict"] for row in rows] == ["passed", "`wrong`"]


def test_the_report_names_the_branch_that_was_worked_on(monkeypatch):
    target = KernelTarget(id="a", simulate="success")
    assert "Code" not in KernelWorker().report_columns(target, None)
    monkeypatch.setenv("CODE_BRANCH", "shepherd/inference-1")
    monkeypatch.setenv("CODE_COMMIT", "abc")
    columns = KernelWorker().report_columns(target, None)
    assert columns["Code"] == "`shepherd/inference-1 at abc`"


def test_the_report_shows_how_well_the_gpus_were_used():
    target = KernelTarget(id="a", schema="s")
    use = {"gpus": 8, "gpu_hours": 12.34, "share_held": 0.612}
    result = Result(target=target, outcome="success", reason="", details={"gpu_use": use})
    column = "GPU use of the machine"
    shown = "61% of 8 GPUs held, 12.3 GPU hours"
    assert KernelWorker().report_columns(target, result)[column] == shown
    assert KernelWorker().report_columns(target, None)[column] == "-"


def test_the_use_of_the_gpus_is_read_from_the_history_of_gpulock(tmp_path):
    history = tmp_path / "history.jsonl"
    assert read_gpu_use(history) is None
    events = [
        {"event": "start", "id": "a", "locked": 100, "gpus": [0, 1]},
        {"event": "end", "id": "a", "ran": 100},
        {"event": "start", "id": "b", "locked": 200, "gpus": [3]},
        {"event": "end", "id": "b", "ran": 200},
        # It still ran when the machine stopped.
        {"event": "start", "id": "c", "locked": 300, "gpus": [4]},
    ]
    history.write_text("".join(json.dumps(event) + "\n" for event in events))
    assert read_gpu_use(history) == {"gpus": 8, "gpu_hours": 400 / 3600, "share_held": 400 / (8 * 300)}
