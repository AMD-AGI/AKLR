import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts/targets.py"
OPS = "aklr/plugins/aiter/provider"


def repository(tmp_path, schemas):
    for path, schema in schemas.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(schema if isinstance(schema, str) else json.dumps(schema))
    git = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "aklr"], check=True)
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
        f"{OPS}/gemm/impls/flydsl/has/served.json": {"kernel": none, "workloads": [one]},
        f"{OPS}/gemm/impls/flydsl/has/partly.json": {"kernel": none, "workloads": [one, two]},
        f"{OPS}/gemm/impls/triton/empty/a.json": {"kernel": {"language": "triton", "sources": []}},
        f"{OPS}/norm/impls/hip/empty/a.json": {"kernel": None},
        f"{OPS}/gemm/impls/flydsl/broken/a.json": "{broken",
    }
    repository(tmp_path, schemas)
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
    assert len(partly["schema_sha256"]) == 64
    assert set(partly) == {"path", "name", "op", "backend", "has_kernel", "schema_sha256", "served"}
    assert set(everything["targets"][0]) == {"path", "name", "op", "backend", "has_kernel", "schema_sha256"}
    assert partly["served"] == [{"m": 1}] and "served" not in everything["targets"][2]
    assert names(listed(tmp_path, "--kind", "kernel-less", "--op", "gemm", "--backend", "flydsl")) == [
        "gemm/impls/flydsl/has/partly.json"
    ]
    for gone in (("--model", "kimi-k3"), ("--order", "gap"), ("--min-gap-us", "2")):
        assert "unrecognized arguments" in listed(tmp_path, *gone, code=2)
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
