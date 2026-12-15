import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).resolve().parents[3]
SCRIPT = REPOSITORY / ".github/scripts/validation_shards.py"


def write_schema(root, plugin, uuid, workloads, *, kernel=True):
    path = f"aklr/plugins/{plugin}/ops/gemm/impls/flydsl/gemm_n{workloads}/{uuid:016x}.json"
    schema = {"name": f"gemm_n{workloads}", "workloads": [{"axes": {"m": m}} for m in range(workloads)]}
    if kernel:
        schema["kernel"] = {"language": "flydsl", "sources": [{"path": "kernel.py", "content": ""}]}
    (root / path).parent.mkdir(parents=True, exist_ok=True)
    (root / path).write_text(json.dumps(schema))
    return path


def write_audit(root, schema_paths, bench_paths):
    report = {
        "head_sha": "a" * 40,
        "base_sha": "b" * 40,
        "schema_paths": sorted(schema_paths),
        "bench_paths": sorted(bench_paths),
        "validators": [{"name": "audit", "status": "passed"}],
    }
    path = root / "audit/report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report))
    return path


def shards(root, *args):
    # code-lint plans after its audit, in a directory holding only the test's schemas: aklr comes from
    # PYTHONPATH, as in the workflow's PYTHONPATH=.
    return subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, args)],
        cwd=root,
        env=os.environ | {"PYTHONPATH": str(REPOSITORY)},
        capture_output=True,
        text=True,
        check=False,
    )


def plan(root, audit):
    done = shards(root, "--report", audit)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_a_change_to_one_plugin_validates_its_stack_alone(tmp_path):
    changed = write_schema(tmp_path, "sglang", 1, 10)
    write_schema(tmp_path, "aiter", 2, 10)
    audit = write_audit(tmp_path, [changed], [changed])
    assert plan(tmp_path, audit) == {"include": [{"stack": "sglang", "index": 0, "count": 1}]}


def test_a_change_to_aiter_is_checked_in_every_image(tmp_path):
    changed = write_schema(tmp_path, "aiter", 1, 10)
    audit = write_audit(tmp_path, [changed], [changed])
    assert plan(tmp_path, audit) == {
        "include": [
            {"stack": "aiter", "index": 0, "count": 1},
            {"stack": "sglang", "index": 0, "count": 1},
            {"stack": "vllm", "index": 0, "count": 1},
        ]
    }


def test_a_full_validation_splits_each_stack_by_its_workloads(tmp_path):
    # 6000 aiter workloads, 3000 sglang and none of vllm's own: 2400 at most a shard.
    aiter = [write_schema(tmp_path, "aiter", uuid, 200) for uuid in range(30)]
    sglang = [write_schema(tmp_path, "sglang", 100 + uuid, 100) for uuid in range(30)]
    vllm = [write_schema(tmp_path, "vllm", 200 + uuid, 100, kernel=False) for uuid in range(30)]
    every = aiter + sglang + vllm
    audit = write_audit(tmp_path, every, every)
    counts = {}
    for entry in plan(tmp_path, audit)["include"]:
        counts.setdefault(entry["stack"], []).append((entry["index"], entry["count"]))
    assert counts == {
        "aiter": [(0, 3), (1, 3), (2, 3)],
        "sglang": [(0, 4), (1, 4), (2, 4), (3, 4)],
        "vllm": [(0, 3), (1, 3), (2, 3)],
    }


def test_the_shards_fit_one_github_matrix(tmp_path):
    # 256000 aiter workloads would take 107 shards of 2400 in each image.
    huge = [write_schema(tmp_path, "aiter", uuid, 256) for uuid in range(1000)]
    audit = write_audit(tmp_path, huge, huge)
    include = plan(tmp_path, audit)["include"]
    assert {entry["stack"]: entry["count"] for entry in include} == {"aiter": 85, "sglang": 85, "vllm": 85}
    assert len(include) == 255


@pytest.mark.parametrize(
    ("plugin", "message"),
    [("compat", "no stack validates"), ("missing", "no schema file")],
)
def test_the_plan_refuses_a_bench_path_it_cannot_place(tmp_path, plugin, message):
    placed = write_schema(tmp_path, "aiter", 1, 10)
    if plugin == "missing":
        lost = "aklr/plugins/vllm/ops/gemm/impls/flydsl/gone/0000000000000002.json"
    else:
        lost = write_schema(tmp_path, plugin, 2, 10)
    audit = write_audit(tmp_path, [placed, lost], [placed, lost])
    done = shards(tmp_path, "--report", audit)
    assert done.returncode != 0
    assert done.stdout == ""
    assert message in done.stderr and lost in done.stderr
