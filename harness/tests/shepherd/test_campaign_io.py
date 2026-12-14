import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts/campaign/runtime/campaign_io.py"
SCHEMA = "aklr/plugins/aiter/provider/gemm/impls/flydsl/name/abc.json"


def run(*args, code=0):
    completed = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), *map(str, args)], capture_output=True, text=True
    )
    assert completed.returncode == code, completed.stderr
    return completed.stdout


def spec(tmp_path, **more):
    value = {
        "id": "c77",
        "issue": "5",
        "target": {"schema": SCHEMA, "points": None},
        "mode": "new",
        "backend": "flydsl",
        "loop_hours": 1.5,
        "model": "claude-opus-5-5",
        "plateau_rounds": 3,
        **more,
    }
    (tmp_path / "spec.json").write_text(json.dumps(value))
    return tmp_path / "spec.json"


def clone(tmp_path, sources=()):
    root = tmp_path / "clone"
    (root / SCHEMA).parent.mkdir(parents=True)
    workloads = [{"axes": {"m": m}, "speedup": 2.0, "microseconds": 9.0} for m in (1, 2, 512)]
    # A schema holds its kernel's files inline, as every schema on main does.
    inline = [{"path": name, "content": "# kernel\n"} for name in sources]
    (root / SCHEMA).write_text(json.dumps({"kernel": {"sources": inline}, "workloads": workloads}))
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
    run("schema", spec(tmp_path, mode="reoptimize"), root, tmp_path / "v", code=2)


def test_a_reoptimization_starts_from_the_kernel_the_schema_has(tmp_path):
    root, _ = clone(tmp_path, sources=["kernel.py"])
    run("schema", spec(tmp_path), root, tmp_path / "new", code=2)
    path = Path(run("schema", spec(tmp_path, mode="reoptimize"), root, tmp_path / "t").strip())
    assert json.loads(path.read_text())["kernel"]["sources"] == []
    assert (tmp_path / "t/starting_kernel/kernel.py").read_text() == "# kernel\n"


def test_env_is_the_specs_values_as_shell_assignments(tmp_path):
    assert run("env", spec(tmp_path)).splitlines() == [
        "BACKEND=flydsl",
        "MODE=new",
        "LOOP_HOURS=1.5",
        "MODEL=claude-opus-5-5",
        f"SCHEMA_PATH={SCHEMA}",
        "NAME=name",
    ]
    start_from_spec = spec(tmp_path, start_from={"branch": "shepherd/5-abc", "sha": "c" * 40})
    assert run("env", start_from_spec).splitlines()[-2:] == [
        "START_FROM=shepherd/5-abc",
        "START_SHA=" + "c" * 40,
    ]


def test_the_result_is_the_stage_the_files_show(tmp_path):
    root, git = clone(tmp_path)
    base = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    run_dir = tmp_path / "run"
    (run_dir / "task/workspace/forge_experiments").mkdir(parents=True)

    def read_result():
        return json.loads(run("result", spec(tmp_path), run_dir, root, base))

    def write_stages(*stage_exit_codes):
        lines = [json.dumps({"stage": name, "exit_code": code}) for name, code in stage_exit_codes]
        (run_dir / "stages.jsonl").write_text("\n".join(lines))

    assert read_result()["stage"] == "started"
    write_stages(("prepare", 1))
    assert read_result()["stage"] == "started"
    write_stages(("prepare", 0), ("agent", 0))
    (run_dir / "task/baseline.json").write_text('{"m=1": 9.0}')
    (run_dir / "report.md").write_text("all Points 3x faster")
    assert (read_result()["stage"], read_result()["baseline"]) == ("prepare", {"m=1": 9.0})
    (run_dir / "task/forge_loop.log").write_text("round 1 kept\n")
    assert read_result()["stage"] == "loop"
    (root / SCHEMA).with_name("kernel.py").write_text("# new\n")
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "kernel"], check=True)
    delivered = read_result()
    assert (delivered["stage"], delivered["commits"]) == ("finalize", 1)
    head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert delivered["head"] == head
    assert delivered["changed_files"] == [str(Path(SCHEMA).with_name("kernel.py"))]
    write_stages(("prepare", 0), ("agent", 0), ("export-check", 0), ("validate", 0), ("stress", 0))
    (run_dir / "stress.log").write_text("stress: FAIL\n")
    assert read_result()["stage"] == "finalize"
    (run_dir / "stress.log").write_text("...\nstress: PASS\n")
    assert read_result()["stage"] == "validated"
    write_stages(("prepare", 0), ("agent", 0), ("export-check", 0), ("validate", 1), ("stress", 0))
    assert (read_result()["stage"], read_result()["checks"]["validate"]) == ("finalize", 1)


def test_the_result_gives_the_stop_reason_and_a_knowledge_commit_is_not_a_kernel(tmp_path):
    root, git = clone(tmp_path)
    base = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    run_dir = tmp_path / "run"
    (run_dir / "task").mkdir(parents=True)
    (run_dir / "stages.jsonl").write_text(json.dumps({"stage": "prepare", "exit_code": 0}))
    (run_dir / "task/forge_loop.log").write_text("round 4: no gain\n")

    def read_result():
        return json.loads(run("result", spec(tmp_path), run_dir, root, base))

    assert read_result()["ended"] is None
    (run_dir / "ended").write_text("plateau\n")
    assert read_result()["ended"] == "plateau"
    (run_dir / "ended").write_text("tired")
    assert read_result()["ended"] is None
    page = root / "harness/skills/kernel-optimization-book/flydsl/split_k.md"
    page.parent.mkdir(parents=True)
    page.write_text("split-K pays below m=64\n")
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "knowledge"], check=True)
    knowledge_result = read_result()
    head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert (knowledge_result["stage"], knowledge_result["knowledge_commit"]) == ("loop", head)
    assert knowledge_result["changed_files"] == ["harness/skills/kernel-optimization-book/flydsl/split_k.md"]
    assert knowledge_result["issue"] == "5"
    assert "goal" not in knowledge_result
    (root / SCHEMA).with_name("kernel.py").write_text("# new\n")
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "kernel"], check=True)
    rejected = read_result()
    assert (rejected["stage"], rejected["knowledge_commit"]) == ("finalize", head)


def test_a_loop_that_ended_without_saying_why_used_its_hours(tmp_path):
    root, git = clone(tmp_path)
    base = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    run_dir = tmp_path / "run"
    (run_dir / "task").mkdir(parents=True)
    (run_dir / "task/forge_loop.log").write_text("round 3\n")
    steps = [{"stage": "prepare", "exit_code": 0}, {"stage": "agent", "exit_code": 124}]
    (run_dir / "stages.jsonl").write_text("\n".join(map(json.dumps, steps)))
    assert json.loads(run("result", spec(tmp_path), run_dir, root, base))["ended"] is None
    steps[1]["exit_code"] = 0
    (run_dir / "stages.jsonl").write_text("\n".join(map(json.dumps, steps)))
    assert json.loads(run("result", spec(tmp_path), run_dir, root, base))["ended"] == "hours"


@pytest.mark.parametrize(
    "sha", ["--upload-pack=touch pwned", "C" * 40, "c" * 39, "main", "", None], ids=lambda sha: repr(sha)[:12]
)
def test_a_start_sha_that_is_not_a_full_commit_is_refused_before_git(tmp_path, sha):
    start_from_spec = spec(tmp_path, start_from={"branch": "shepherd/5-abc", "sha": sha})
    assert run("env", start_from_spec, code=2) == ""


ENTRY = SCRIPT.parent / "entrypoint.sh"


def container(tmp_path, worker, minutes="1", key="model-key", code=0):
    """Run the container's entry with `worker` in place of run_campaign.sh, in folders of tmp_path."""
    folder = tmp_path / "campaign"
    folder.mkdir(exist_ok=True)
    for path in (ENTRY, SCRIPT):
        shutil.copy(path, folder)
    (folder / "run_campaign.sh").write_text(worker)
    spec(folder)
    printed = tmp_path / "container.log"
    env = {name: value for name, value in os.environ.items() if not name.startswith("ANTHROPIC_")}
    with printed.open("w") as log:
        completed = subprocess.run(
            ["bash", str(folder / "entrypoint.sh")],
            env={
                **env,
                "INPUT_DIR": str(folder),
                "OUTPUT_DIR": str(tmp_path / "out"),
                "CAMPAIGN_WORK_DIR": str(tmp_path / "work"),
                "ANTHROPIC_API_KEY": key,
                "ANTHROPIC_BASE_URL": "https://gateway/Anthropic",
                "MAIN_SHA": "a" * 40,
                "TIMEOUT_MINUTES": minutes,
                "CONTAINER_LOG": str(printed),
            },
            stdout=log,
            stderr=subprocess.PIPE,
            text=True,
            timeout=60,
        )
    text = printed.read_text()
    assert completed.returncode == code, completed.stderr + text
    assert "model-key" not in text
    return text


def test_the_entry_gives_the_worker_the_spec_and_the_model_gateway(tmp_path):
    log = container(
        tmp_path,
        'echo "$MODE $BACKEND $LOOP_HOURS $ANTHROPIC_BASE_URL $ANTHROPIC_SMALL_FAST_MODEL";'
        ' echo "${ANTHROPIC_CUSTOM_HEADERS%%:*} ${#ANTHROPIC_API_KEY}"; exit 3',
        code=3,
    )
    assert [line[7:] for line in log.splitlines() if line.startswith("step | ")] == [
        "new flydsl 1.5 https://gateway/Anthropic claude-opus-5-5",
        "Ocp-Apim-Subscription-Key 9",
    ]


def test_a_container_without_the_models_key_says_so_and_runs_nothing(tmp_path):
    log = container(tmp_path, "echo ran", key="", code=1)
    assert "step | " not in log and "ANTHROPIC_API_KEY" in log
    assert not (tmp_path / "out/result.json").exists()


def test_the_entry_stops_a_worker_at_its_limit_and_still_returns_its_result(tmp_path):
    container(tmp_path, "echo began; sleep 30", minutes="0.02", code=124)
    assert json.loads((tmp_path / "out/result.json").read_text())["stage"] == "started"
    assert "began" in (tmp_path / "out/log_tail.txt").read_text()


def test_the_entry_prints_a_workers_line_while_the_worker_still_runs(tmp_path):
    log = container(
        tmp_path, 'echo early; sleep 2; grep -q "^step | early" "$CONTAINER_LOG" && echo "seen in time"'
    )
    assert "step | seen in time" in log


def test_the_entry_returns_the_result_the_patch_and_the_log_tail(tmp_path):
    worker = """
    git clone -q "$SOURCE" "$CAMPAIGN_WORK_DIR/clone" && cd "$CAMPAIGN_WORK_DIR/clone" || exit 1
    echo '{"stage": "prepare", "exit_code": 0}' > "$CAMPAIGN_WORK_DIR/run/stages.jsonl"
    echo more > new.txt; git add new.txt
    git -c user.name=t -c user.email=t@t commit -qm "feat: a kernel"
    echo "worked"
    """
    root, git = clone(tmp_path)
    base = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    folder = tmp_path / "campaign"
    folder.mkdir()
    for path in (ENTRY, SCRIPT):
        shutil.copy(path, folder)
    (folder / "run_campaign.sh").write_text(worker)
    spec(folder)
    env = {name: value for name, value in os.environ.items() if not name.startswith("ANTHROPIC_")}
    completed = subprocess.run(
        ["bash", str(folder / "entrypoint.sh")],
        env={
            **env,
            "INPUT_DIR": str(folder),
            "OUTPUT_DIR": str(tmp_path / "out"),
            "CAMPAIGN_WORK_DIR": str(tmp_path / "work"),
            "SOURCE": str(root),
            "ANTHROPIC_API_KEY": "model-key",
            "ANTHROPIC_BASE_URL": "https://gateway/Anthropic",
            "MAIN_SHA": base,
            "TIMEOUT_MINUTES": "1",
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr + completed.stdout
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == [
        "changes.patch",
        "log_tail.txt",
        "result.json",
    ]
    result = json.loads((tmp_path / "out/result.json").read_text())
    assert (result["id"], result["issue"], result["stage"], result["start"]) == ("c77", "5", "prepare", base)
    assert result["changed_files"] == ["new.txt"] and result["commits"] == 1
    assert "Subject: [PATCH] feat: a kernel" in (tmp_path / "out/changes.patch").read_text()
    assert "worked" in (tmp_path / "out/log_tail.txt").read_text()
