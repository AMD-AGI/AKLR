"""The batch's helper: the schema file a campaign optimizes, and the result it returns."""

import json
import subprocess
import sys
from pathlib import Path

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "automations/shepherd/playbooks/optimize-and-deliver-kernels/worker/package.py"
)
SCHEMA = "aklr/plugins/aiter/provider/gemm/impls/flydsl/name/abc.json"


def run(*args, code=0):
    result = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), *map(str, args)], capture_output=True, text=True
    )
    assert result.returncode == code, result.stderr
    return result.stdout


def spec(tmp_path, **more):
    value = {
        "id": "5-b1-c0",
        "card": 3,
        "target": {"schema": SCHEMA, "points": None},
        "mode": "new",
        "backend": "flydsl",
        "loop_hours": 1.5,
        "model": "claude-opus-5-5",
        "goal": {"kind": "speedup", "value": 1.2},
        **more,
    }
    (tmp_path / "spec.json").write_text(json.dumps(value))
    return tmp_path / "spec.json"


def clone(tmp_path, sources=()):
    root = tmp_path / "clone"
    (root / SCHEMA).parent.mkdir(parents=True)
    workloads = [{"axes": {"m": m}, "speedup": 2.0, "microseconds": 9.0} for m in (1, 2, 512)]
    (root / SCHEMA).write_text(json.dumps({"kernel": {"sources": list(sources)}, "workloads": workloads}))
    for name in sources:
        (root / SCHEMA).with_name(name).write_text("# kernel\n")
    git = ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "base"], check=True)
    return root, git


def test_the_schema_file_holds_the_targets_points_and_no_measurement(tmp_path):
    root, _ = clone(tmp_path)
    points = [{"m": 1}, {"m": 2}]
    path = Path(
        run(
            "schema", spec(tmp_path, target={"schema": SCHEMA, "points": points}), root, tmp_path / "t"
        ).strip()
    )
    assert path.parts[-5:] == Path(SCHEMA).parts[-5:] and root not in path.parents
    assert json.loads(path.read_text())["workloads"] == [{"axes": {"m": 1}}, {"axes": {"m": 2}}]
    run(
        "schema",
        spec(tmp_path, target={"schema": SCHEMA, "points": [{"m": 3}]}),
        root,
        tmp_path / "u",
        code=2,
    )
    # A schema without a kernel cannot be re-optimized, and one with a kernel is not new.
    run("schema", spec(tmp_path, mode="reoptimize"), root, tmp_path / "v", code=2)


def test_a_reoptimization_starts_from_the_kernel_the_schema_has(tmp_path):
    root, _ = clone(tmp_path, sources=["kernel.py"])
    run("schema", spec(tmp_path), root, tmp_path / "new", code=2)
    path = Path(run("schema", spec(tmp_path, mode="reoptimize"), root, tmp_path / "t").strip())
    assert json.loads(path.read_text())["kernel"]["sources"] == []
    assert (tmp_path / "t/starting_kernel/kernel.py").read_text() == "# kernel\n"


def test_env_and_specs(tmp_path):
    assert run("env", spec(tmp_path)).splitlines() == [
        "CARD=3",
        "BACKEND=flydsl",
        "MODE=new",
        "LOOP_HOURS=1.5",
        "MODEL=claude-opus-5-5",
        f"SCHEMA_PATH={SCHEMA}",
        "NAME=name",
    ]
    (tmp_path / "specs.json").write_text(json.dumps([{"id": "a"}, {"id": "b"}]))
    assert run("specs", tmp_path / "specs.json", tmp_path).split() == ["a", "b"]
    assert json.loads((tmp_path / "b.json").read_text()) == {"id": "b"}


def test_the_result_is_the_stage_the_files_show(tmp_path):
    root, git = clone(tmp_path)
    base = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    run_dir = tmp_path / "run"
    (run_dir / "task/workspace/forge_experiments").mkdir(parents=True)

    def result():
        return json.loads(run("result", spec(tmp_path), run_dir, root, base))

    def steps(*ended):
        lines = [json.dumps({"stage": name, "exit_code": code}) for name, code in ended]
        (run_dir / "stages.jsonl").write_text("\n".join(lines))

    assert result()["stage"] == "started"
    steps(("prepare", 1))
    assert result()["stage"] == "started"
    steps(("prepare", 0), ("agent", 0))
    (run_dir / "task/baseline.json").write_text('{"m=1": 9.0}')
    (run_dir / "report.md").write_text("all Points 3x faster")  # A claim: it moves no stage.
    assert (result()["stage"], result()["baseline"]) == ("prepare", {"m=1": 9.0})
    (run_dir / "task/forge_loop.log").write_text("round 1 kept\n")
    assert result()["stage"] == "loop"
    (root / SCHEMA).with_name("kernel.py").write_text("# new\n")
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "kernel"], check=True)
    delivered = result()
    assert (delivered["stage"], delivered["commits"]) == ("finalize", 1)
    assert delivered["changed_files"] == [str(Path(SCHEMA).with_name("kernel.py"))]
    steps(("prepare", 0), ("agent", 0), ("export-check", 0), ("validate", 0), ("stress", 0))
    (run_dir / "stress.log").write_text("stress: FAIL\n")
    assert result()["stage"] == "finalize"
    (run_dir / "stress.log").write_text("...\nstress: PASS\n")
    assert result()["stage"] == "validated"
    steps(("prepare", 0), ("agent", 0), ("export-check", 0), ("validate", 1), ("stress", 0))
    assert (result()["stage"], result()["checks"]["validate"]) == ("finalize", 1)
