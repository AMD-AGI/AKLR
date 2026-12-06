"""Exercise target listing through its CLI on a scratch Git repository."""

import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts/targets.py"
OPS = "aklr/plugins/aiter/provider"


def repository(tmp_path, schemas, tables=None):
    for path, schema in schemas.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(schema if isinstance(schema, str) else json.dumps(schema))
    (tmp_path / "harness/automations/shepherd/models").mkdir(parents=True)
    for model, calls in (tables or {}).items():
        (tmp_path / f"harness/automations/shepherd/models/{model}.json").write_text(
            json.dumps({"model": model, "per": "forward pass", "calls": calls})
        )
    git = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "aklr", "harness"], check=True)
    subprocess.run([*git, "commit", "-qm", "schemas"], check=True)


def listed(tmp_path, *options, code=0):
    result = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "list", "--commit", "HEAD", *options],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == code, result.stderr
    return json.loads(result.stdout) if code == 0 else result.stderr


def test_a_scan_filters_and_a_named_schema_is_owed_its_reason(tmp_path):
    one, two = {"axes": {"m": 1}}, {"axes": {"m": 2}}
    kernel, none = {"sources": ["k.py"]}, {"sources": []}
    schemas = {
        f"{OPS}/gemm/impls/flydsl/has/a.json": {"kernel": kernel, "workloads": [one]},
        # Every workload is served by a sibling's kernel: not kernel-less. One unserved keeps the schema.
        f"{OPS}/gemm/impls/flydsl/has/served.json": {"kernel": none, "workloads": [one]},
        f"{OPS}/gemm/impls/flydsl/has/partly.json": {"kernel": none, "workloads": [one, two]},
        f"{OPS}/gemm/impls/triton/empty/a.json": {"kernel": {"language": "triton", "sources": []}},
        f"{OPS}/norm/impls/hip/empty/a.json": {"kernel": None},
        # One unreadable file on main must not hide the other targets.
        f"{OPS}/gemm/impls/flydsl/broken/a.json": "{broken",
    }
    repository(tmp_path, schemas, {"kimi-k3": {"has": {"m=1": 3, "m=2": 4}}})
    names = lambda result: [t["path"].removeprefix(OPS + "/") for t in result["targets"]]  # noqa: E731
    everything = listed(tmp_path)
    assert names(everything) == [
        "gemm/impls/flydsl/has/a.json",
        "gemm/impls/flydsl/has/partly.json",
        "gemm/impls/triton/empty/a.json",
        "norm/impls/hip/empty/a.json",
    ]
    assert [s["reason"] for s in everything["skipped"]] == [
        "not a schema: a JSON object whose kernel is an object"
    ]
    partly = everything["targets"][1]
    assert (partly["op"], partly["backend"], partly["has_kernel"]) == ("gemm", "flydsl", False)
    assert (partly["models"], partly["calls"]) == (["kimi-k3"], 7) and len(partly["schema_sha256"]) == 64
    # A campaign on a Point a sibling's kernel serves is measured against that kernel, not as a new one (fork
    # issue 31): the listing names those Points, and a schema with none says nothing.
    assert partly["served"] == [{"m": 1}] and "served" not in everything["targets"][2]
    assert names(listed(tmp_path, "--kind", "kernel-less", "--op", "gemm", "--backend", "flydsl")) == [
        "gemm/impls/flydsl/has/partly.json"
    ]
    assert names(listed(tmp_path, "--model", "kimi-k3", "--order", "calls")) == [
        "gemm/impls/flydsl/has/partly.json",
        "gemm/impls/flydsl/has/a.json",
    ]
    assert listed(tmp_path, "--model", "glm-5.2") == {**everything, "targets": []}
    # A name is the schema's directory; a named schema is kept even when a sibling serves it.
    named = listed(tmp_path, "--schema", "has", f"{OPS}/norm/impls/hip/empty/a.json", "nope", "--op", "gemm")
    assert len(named["targets"]) == 3
    assert {s["path"]: s["reason"] for s in named["skipped"]} == {
        "nope": "no schema of this name at this commit",
        f"{OPS}/norm/impls/hip/empty/a.json": "op not asked for",
    }
    result = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "list", "--commit", "nope"], cwd=tmp_path, capture_output=True
    )
    assert result.returncode == 2


def test_gap_is_the_time_over_the_roofline_times_the_models_calls(tmp_path):
    """A bf16 GEMM of n=128, k=512 has its roofline at the timer's floor, 4.1 µs. A workload's gap is its
    published time, or the baseline's where faster, over that, counted when at least --min-gap-us and once
    per call of the models; `--order gap` puts the kernel-less first, then the most gap first."""

    def gemm(*workloads, kernel=True, contract="gemm@1.0"):
        tensor = {"dtype": "bfloat16"}
        return {
            "contract_id": contract,
            "axes": {
                "m": {"type": "var"},
                "n": {"type": "const", "value": 128},
                "k": {"type": "const", "value": 512},
            },
            "attrs": {},
            "inputs": {"a": {**tensor, "shape": ["m", "k"]}, "b": {**tensor, "shape": ["n", "k"]}},
            "outputs": {"out": {**tensor, "shape": ["m", "n"]}},
            "layout_variants": {"by_name": {"row_major": {}}},
            "kernel": {"sources": ["k.py"] if kernel else []},
            "workloads": [
                {"axes": {"m": m}, "accuracy": "passed", "speedup": speedup, "microseconds": us}
                for m, us, speedup in workloads
            ],
        }

    schemas = {
        "often": gemm((1, 7.1, 2.0)),  # 3 µs over, 61 calls
        "far": gemm(
            (1, 54.1, 2.0), (2, 5.1, 2.0)
        ),  # 50 µs over, 2 calls of each model; 1 µs over: not counted
        "slow": gemm((1, 20.2, 0.5)),  # the baseline serves it in 10.1 µs: 6 µs over
        "attention": gemm((1, 54.1, 2.0), contract="unified_attention@1.0"),
        "empty": gemm((4, None, 2.0), kernel=False),
    }
    tables = {
        "kimi-k3": {
            "often": {"m=1": 61},
            "far": {"m=1": 2, "m=2": 2},
            "slow": {"m=1": 1},
            "empty": {"m=4": 1},
        }
        | {"attention": {"m=1": 1}},
        "glm-5.2": {"far": {"m=1": 2}},
    }
    repository(tmp_path, {f"{OPS}/gemm/impls/flydsl/{name}/a.json": s for name, s in schemas.items()}, tables)

    def found(*options):
        result = listed(tmp_path, "--order", "gap", "--min-gap-us", "2", *options)
        return [(t["name"], t.get("gap_us")) for t in result["targets"]]

    assert found() == [("empty", None), ("far", 200.0), ("often", 183.0), ("slow", 6.0), ("attention", None)]
    assert found("--model", "kimi-k3")[:3] == [("empty", None), ("often", 183.0), ("far", 100.0)]
    assert found("--model", "glm-5.2") == [("far", 100.0)]
    attention = listed(tmp_path, "--schema", "attention")["targets"][0]
    assert attention["no_roofline"] == "no cost formula for unified_attention"
    far = listed(tmp_path, "--schema", "far")["targets"][0]
    assert [(g["axes"], g["gap_us"], g["calls"]) for g in far["gaps"]] == [
        ({"m": 1}, 50.0, 4),
        ({"m": 2}, 1.0, 2),
    ]
