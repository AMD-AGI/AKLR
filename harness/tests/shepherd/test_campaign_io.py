"""The batch's helper: the schema file a campaign optimizes, and the result it returns."""

import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts/campaign-runner/campaign_io.py"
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
        "GOAL_KIND=speedup",
        "GOAL_VALUE=1.2",
    ]
    assert "GOAL_VALUE=''" in run("env", spec(tmp_path, goal={"kind": "entry_bar"}))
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


def test_the_loops_state_says_what_it_kept_and_whether_the_goal_is_met(tmp_path):
    workspace = tmp_path / "workspace"
    experiments = workspace / "forge_experiments"
    experiments.mkdir(parents=True)
    # No loop yet: nothing kept, no Point measured, the goal not met.
    assert json.loads(run("loop", spec(tmp_path), workspace)) == {"kept": 0, "cases": {}, "goal_met": False}
    (experiments / "run_state.json").write_text(
        json.dumps({"baseline_case_times": {"m=1": 10.0, "m=512": 8.0}, "best_case_times": {"m=1": 8.0, "m=512": 5.0}})
    )
    events = [{"type": "iteration_result", "iter": 1, "decision": "KEEP"}, {"type": "iteration_result", "iter": 2, "decision": "REVERT"}]
    (experiments / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
    state = json.loads(run("loop", spec(tmp_path), workspace))
    assert state["kept"] == 1 and state["cases"] == {"m=1": 1.25, "m=512": 1.6}
    # A speedup goal is met on every Point or not at all; the other kinds never stop the loop early.
    assert state["goal_met"] is True
    assert json.loads(run("loop", spec(tmp_path, goal={"kind": "speedup", "value": 1.5}), workspace))["goal_met"] is False
    assert json.loads(run("loop", spec(tmp_path, goal={"kind": "roofline", "value": 0.8}), workspace))["goal_met"] is False
    assert json.loads(run("loop", spec(tmp_path, goal={"kind": "entry_bar"}), workspace))["goal_met"] is False


# The pod's entry and what comes back from it.

POD = SCRIPT.parent / "entrypoint.sh"
SPECS = [{"target": {"schema": SCHEMA, "points": None}, "model": "claude-opus-5-5"}]


def pod_log(tmp_path, worker, minutes="1", secret=True):
    """What a batch's pod prints for `worker` in place of run_campaigns.sh: the workload's entry point, run here."""
    import base64
    import os
    import shutil

    folder = tmp_path / "campaign-runner"
    folder.mkdir(exist_ok=True)
    for path in (POD, SCRIPT):
        shutil.copy(path, folder)
    (folder / "run_campaigns.sh").write_text(worker)
    (folder / "beside.txt").write_text("rides along\n")
    secrets = tmp_path / "secrets"
    if secret:
        (secrets / "model-access").mkdir(parents=True, exist_ok=True)
        (secrets / "model-access/ANTHROPIC_API_KEY").write_text("model-key\n")
        (secrets / "model-access/ANTHROPIC_BASE_URL").write_text("https://gateway/Anthropic\n")
    result = subprocess.run(
        ["bash", str(folder / "entrypoint.sh")],
        env={
            **os.environ,
            "SHEPHERD_ONCE": "1",
            "SHEPHERD_SECRETS": str(secrets),
            "SHEPHERD_MODEL_SECRET": "model-access",
            "SHEPHERD_BATCH": "5-b1",
            "SHEPHERD_SPECS": base64.b64encode(json.dumps(SPECS).encode()).decode(),
            "TIMEOUT_MINUTES": minutes,
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "model-key" not in result.stdout
    return result.stdout


def test_the_pod_gives_the_worker_its_folder_the_named_specs_and_the_model_from_the_mounted_secret(tmp_path):
    log = pod_log(
        tmp_path,
        'cat "$INPUT/specs.json"; echo; cat "$INPUT/beside.txt"; echo "$ANTHROPIC_BASE_URL $ANTHROPIC_SMALL_FAST_MODEL";'
        ' echo "${ANTHROPIC_CUSTOM_HEADERS%%:*} ${#ANTHROPIC_API_KEY}"; exit 3',
    )
    output = [line[7:] for line in log.splitlines() if line.startswith("step | ")]
    # A campaign's name and card are its place in the batch: the same names the request's record gives them.
    assert [(s["id"], s["card"]) for s in json.loads(output[0])] == [("5-b1-c0", 0)]
    assert output[1:] == ["rides along", "https://gateway/Anthropic claude-opus-5-5", "Ocp-Apim-Subscription-Key 9"]
    assert [line.split()[1] for line in log.splitlines() if line.startswith("SHEPHERD_DONE ")] == ["3"]


def test_a_pod_without_the_models_secret_says_so_and_runs_nothing(tmp_path):
    log = pod_log(tmp_path, "echo ran", secret=False)
    assert "step | " not in log and "SHEPHERD_DONE" not in log
    assert [line for line in log.splitlines() if line.startswith("SHEPHERD_ERROR ") and "model-access" in line]


def test_the_pod_stops_a_worker_at_its_limit(tmp_path):
    log = pod_log(tmp_path, "sleep 30", minutes="0.02")
    assert [line.split()[1] for line in log.splitlines() if line.startswith("SHEPHERD_DONE ")] == ["124"]


def test_unpack_returns_what_the_worker_left_in_its_output_from_the_pods_log(tmp_path):
    log = pod_log(tmp_path, 'mkdir "$OUTPUT/d"; echo r > "$OUTPUT/d/report.md"; echo \'{"stage": 1}\' > "$OUTPUT/batch.json"')
    # As a tool hands the log over: the lines inside JSON, or as they are.
    (tmp_path / "log.json").write_text(json.dumps({"logs": log.splitlines()}))
    out = json.loads(run("unpack", tmp_path / "log.json", tmp_path / "got"))
    assert (out["exit_code"], out["files"]) == (0, ["batch.json", "d/report.md"])
    assert (tmp_path / "got/d/report.md").read_text() == "r\n"
    (tmp_path / "log.txt").write_text(log)
    assert json.loads(run("unpack", tmp_path / "log.txt", tmp_path / "again"))["sha256"] == out["sha256"]


def test_unpack_refuses_links_a_broken_archive_and_an_unfinished_worker(tmp_path):
    log = pod_log(tmp_path, 'ln -s /etc/passwd "$OUTPUT/link"; echo ok > "$OUTPUT/file"')
    (tmp_path / "log.txt").write_text(log)
    run("unpack", tmp_path / "log.txt", tmp_path / "got", code=2)
    lines = pod_log(tmp_path, 'echo ok > "$OUTPUT/file"').splitlines()
    data = next(n for n, line in enumerate(lines) if line.startswith("SHEPHERD_DATA "))
    (tmp_path / "log.txt").write_text("\n".join([*lines[:data], "SHEPHERD_DATA dGFtcGVyZWQ=", *lines[data + 1 :]]))
    run("unpack", tmp_path / "log.txt", tmp_path / "got", code=2)
    (tmp_path / "log.txt").write_text("\n".join(lines[:1]))
    run("unpack", tmp_path / "log.txt", tmp_path / "got", code=2)
    assert not (tmp_path / "got").exists()
