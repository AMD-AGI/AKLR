import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

RUNNER = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts/campaign/runtime"
POD = RUNNER.parent / "pod"


def retried(tmp_path, script):
    return subprocess.run(
        ["bash", "-euo", "pipefail", "-c", f'source "{RUNNER / "retry.sh"}"; {script}'],
        cwd=tmp_path,
        env={**os.environ, "RETRY_PAUSE": "0"},
        capture_output=True,
        text=True,
        timeout=60,
    )


def tries(tmp_path):
    return (tmp_path / "tries").read_text().count("try")


def test_retry_repeats_failed_download(tmp_path):
    process_result = retried(
        tmp_path, "flaky() { echo try >> tries; [[ $(wc -l < tries) -ge 2 ]]; }; retry flaky; echo went on"
    )
    assert process_result.returncode == 0 and tries(tmp_path) == 2 and "went on" in process_result.stdout
    assert "try 1 of 3 failed" in process_result.stderr and "flaky" in process_result.stderr


def test_retry_returns_last_exit_code(tmp_path):
    process_result = retried(tmp_path, "retry bash -c 'echo try >> tries; exit 7'; echo went on")
    assert process_result.returncode == 7 and tries(tmp_path) == 3 and "went on" not in process_result.stdout


def test_retry_runs_successful_download_once(tmp_path):
    process_result = retried(tmp_path, "retry bash -c 'echo try >> tries'")
    assert process_result.returncode == 0 and tries(tmp_path) == 1 and not process_result.stderr


def test_bootstrap_retries_every_download():
    text = (RUNNER / "bootstrap.sh").read_text()
    remote = re.compile(r"https://|pip install|claude -p|git .*\b(clone|fetch)\b")
    retried_functions = set(re.findall(r"^\s*retry (\w+)$", text, re.M))
    found = 0
    for line in map(str.strip, text.splitlines()):
        if line.startswith("#") or not remote.search(line):
            continue
        found += 1
        function = re.match(r"(\w+)\(\) \{", line)
        assert line.startswith("retry ") or (function and function.group(1) in retried_functions), line
    assert found >= 8


def test_bootstrap_clones_named_repository(tmp_path):
    text = (RUNNER / "bootstrap.sh").read_text()
    (clone,) = re.findall(r"^clone_aklr\(\) \{.*\}$", text, re.M)
    process_result = subprocess.run(
        ["bash", "-euc", f'git() {{ echo "$@"; }}; {clone}; clone_aklr'],
        env={**os.environ, "RUNTIME_DIR": str(tmp_path), "REPOSITORY": "someone/fork"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert process_result.returncode == 0, process_result.stderr
    assert "https://github.com/someone/fork.git" in process_result.stdout


FAKE_BOOTSTRAP = """
echo run >> "$COUNT"; sleep 1
RUNTIME_DIR=${RUNTIME_DIR:-$CAMPAIGN_WORK_DIR}
mkdir -p "$RUNTIME_DIR/venv/bin" "$RUNTIME_DIR/aiter-jit"
: > "$RUNTIME_DIR/venv/bin/activate"; echo built > "$RUNTIME_DIR/aiter-jit/module.so"
git init -q "$RUNTIME_DIR/aklr"
git -C "$RUNTIME_DIR/aklr" -c user.name=t -c user.email=t@t commit -q --allow-empty -m base
echo "install fake"
"""


def run_campaigns(tmp_path, number, *arguments, bootstrap=FAKE_BOOTSTRAP, inputs=None, **more):
    ended = []
    for campaign_index in range(number):
        own = tmp_path / str(campaign_index)
        (own / "campaign").mkdir(parents=True, exist_ok=True)
        for script in ("run_campaign.sh", "retry.sh"):
            shutil.copy(RUNNER / script, own / "campaign")
        (own / "campaign/bootstrap.sh").write_text(bootstrap)
        for name, text in (inputs or {}).items():
            path = own / "campaign" / name
            path.write_bytes(text) if isinstance(text, bytes) else path.write_text(text)
        (own / "pod").mkdir(exist_ok=True)
        for script in ("result.py", "reap.py"):
            shutil.copy(POD / script, own / "pod")
        env = {
            **os.environ,
            "INPUT_DIR": str(own / "campaign"),
            "OUTPUT_DIR": str(own / "out"),
            "CAMPAIGN_WORK_DIR": str(own / "b"),
            "TASK_PARENT": str(tmp_path / "tasks"),
            "ID": f"c{campaign_index}",
            "GOAL": "",
            "DEADLINE_UNIX": "0",
            "MAX_ROUNDS": "0",
            "ROOFLINE_TARGET": "0",
            "EFFORT": "high",
            "TIMEOUT_MINUTES": "60",
            "MAIN_SHA": "0" * 40,
            "COUNT": str(tmp_path / "count"),
            **more,
        }
        (own / "out").mkdir(exist_ok=True)
        command = ["bash", str(own / "campaign/run_campaign.sh"), *arguments]
        process_result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=60)
        ended.append((process_result.stdout, process_result.returncode))
    return ended


def test_shared_pod_installs_one_read_only_runtime_before_its_campaigns(tmp_path):
    runtime = tmp_path / "runtime"
    ((installed, install_code),) = run_campaigns(tmp_path, 1, "bootstrap", RUNTIME_DIR=str(runtime))
    assert install_code == 0, installed
    ended = run_campaigns(tmp_path, 3, RUNTIME_DIR=str(runtime))
    assert [code for _, code in ended] == [128, 128, 128], ended
    for campaign_index in range(3):
        assert read_steps(tmp_path, campaign_index) == [
            ("runtime", 0),
            ("clone", 0),
            ("baseline", 128),
            ("end", 128),
        ]
    assert (tmp_path / "count").read_text().count("run") == 1
    assert not runtime.stat().st_mode & 0o222 and not (runtime / "aiter-jit/module.so").stat().st_mode & 0o222
    for campaign_index in range(3):
        own = tmp_path / str(campaign_index) / "b"
        assert (own / "clone/.git/objects/info/alternates").read_text().startswith(str(runtime / "aklr"))
        assert (own / "aiter-jit/module.so").stat().st_mode & 0o200 and (own / "home").is_dir()
    subprocess.run(["chmod", "-R", "u+w", str(runtime)], check=True)


def test_shared_campaign_without_installed_runtime_ends_without_installing(tmp_path):
    ((printed, code),) = run_campaigns(tmp_path, 1, RUNTIME_DIR=str(tmp_path / "runtime"))
    assert code == 1 and "shared runtime" in printed
    assert not (tmp_path / "count").exists() and not (tmp_path / "0/b/clone").exists()


def test_single_campaign_installs_own_runtime(tmp_path):
    ((printed, code),) = run_campaigns(tmp_path, 1)
    own = tmp_path / "0/b"
    assert code == 128 and "install fake" in printed
    assert read_steps(tmp_path) == [("bootstrap", 0), ("clone", 0), ("baseline", 128), ("end", 128)]
    assert (own / "venv/bin/activate").is_file() and (own / "clone/.git").is_dir()
    assert not (own / "clone/.git/objects/info/alternates").exists()
    assert own.stat().st_mode & 0o200


def make_fork(tmp_path):
    fork = tmp_path / "github/someone/fork.git"
    subprocess.run(["git", "init", "-q", str(fork)], check=True)
    return {
        "REPOSITORY": "someone/fork",
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": f"url.{tmp_path / 'github'}/.insteadOf",
        "GIT_CONFIG_VALUE_0": "https://github.com/",
        "RETRY_PAUSE": "0",
    }


RECORDING_FORGE_TASK = """import os, pathlib, sys
import shutil, subprocess
open(os.environ["PREPARED"], "w").write("{tree}\\n" + "\\n".join(sys.argv[1:]))
workspace = pathlib.Path(sys.argv[sys.argv.index("--run-dir") + 1]) / "workspace"
workspace.mkdir(parents=True)
kernel = sys.argv[sys.argv.index("--starting-kernel") + 1] if "--starting-kernel" in sys.argv else None
(workspace / "kernel.py").write_text(open(kernel + "/kernel.py").read() if kernel else "TORCH = True\\n")
(workspace / "program.md").write_text("# brief\\n")
(workspace / "driver.py").write_text(
    "import os, pathlib, sys\\n"
    "kernel = (pathlib.Path(__file__).parent / 'kernel.py').read_text().strip()\\n"
    "open(os.environ['EVENTS'], 'a').write(' '.join(['driver', *sys.argv[1:], kernel]) + chr(10))\\n"
    "code = int(os.environ.get('STRESS_CODE', '0'))\\n"
    "print('stress: differs from the call alone: m=528' if code else '', 'stress: FAIL' if code else 'stress: PASS')\\n"
    "sys.exit(code)\\n"
)
subprocess.run(["git", "init", "-q", str(workspace)], check=True)
subprocess.run(["git", "-C", str(workspace), "add", "-A"], check=True)
subprocess.run(["git", "-C", str(workspace), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "task"])
for script in ("forge_loop.sh", "forge_loop_resume.sh"):
    shutil.copy(os.environ["FAKE_LOOP"], workspace.parent / script)
"""

FAKE_LOOP = """#!/bin/sh
case " $* " in *" --help "*) printf '%s\\n' "${LOOP_HELP---after-round TEXT}"; exec true ;; esac
echo "$0 $*" >> "$LOOP_ARGS"
echo loop >> "$EVENTS"
state=$(dirname "$0")/workspace/forge_experiments
mkdir -p "$state"
printf '{"session_status": "%s", "termination_reason": "%s", "iteration": 2}' \\
  "${LOOP_STATUS:-paused}" "${LOOP_REASON:-budget_exhausted}" > "$state/run_state.json"
exit "${LOOP_CODE:-0}"
"""

CLONING_BOOTSTRAP = """
RUNTIME_DIR=${RUNTIME_DIR:-$CAMPAIGN_WORK_DIR}
mkdir -p "$RUNTIME_DIR/venv/bin"; : > "$RUNTIME_DIR/venv/bin/activate"
git clone -q "https://github.com/$REPOSITORY.git" "$RUNTIME_DIR/aklr"
git -C "$RUNTIME_DIR/aklr" checkout -q "$MAIN_SHA"
"""

RECORDING_AKLR = """import os, sys
open(os.environ["EVENTS"], "a").write(" ".join(["aklr", *sys.argv[1:2]]) + chr(10))
"""

FAKE_AGENT = """#!/bin/sh
echo "$FORGE_TASK $RUN" > "$AGENT"
echo agent >> "$EVENTS"
if [ -n "${DELIVER:-}" ]; then
  echo kernel > delivered.txt && git add delivered.txt && git commit -qm "a kernel"
fi
"""


def commit_files(repository, files, message):
    for name, text in files.items():
        (repository / name).parent.mkdir(parents=True, exist_ok=True)
        (repository / name).write_text(text)
    git = ["git", "-C", str(repository), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", message], check=True)
    return subprocess.run(
        [*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()


def run_pinned_campaign(
    tmp_path,
    bootstrap=CLONING_BOOTSTRAP,
    reoptimize=False,
    code=0,
    inputs=None,
    main_forge_task=None,
    fork_files=None,
    **more,
):
    schema_path = "aklr/ops/toy/impls/toy/toy.json"
    fork_env = make_fork(tmp_path)
    fork = tmp_path / "github/someone/fork.git"
    sources = [{"path": "kernel.py", "content": "DELIVERED = True\n"}] if reoptimize else []
    main_sha = commit_files(
        fork,
        {
            "harness/scripts/forge_task/__main__.py": main_forge_task
            or RECORDING_FORGE_TASK.format(tree="main"),
            "aklr/__init__.py": "",
            "aklr/__main__.py": RECORDING_AKLR,
            schema_path: json.dumps({"kernel": {"sources": sources}, "workloads": []}),
            **(fork_files or {}),
        },
        "main",
    )
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "claude").write_text(FAKE_AGENT)
    (tools / "claude").chmod(0o755)
    (tmp_path / "fake_loop.sh").write_text(FAKE_LOOP)
    (tmp_path / "fake_loop.sh").chmod(0o755)
    mode = "reoptimize" if reoptimize else "new"
    spec = {"target": {"schema": schema_path}, "mode": mode, "backend": "triton"}
    env = fork_env | {
        "MAIN_SHA": main_sha,
        "TIMEOUT_MINUTES": "200",
        "LOOP_HOURS": "1",
        "MODE": mode,
        "BACKEND": "triton",
        "MODEL": "m",
        "PREPARED": str(tmp_path / "prepared"),
        "AGENT": str(tmp_path / "agent"),
        "EVENTS": str(tmp_path / "events"),
        "FAKE_LOOP": str(tmp_path / "fake_loop.sh"),
        "LOOP_ARGS": str(tmp_path / "loop_args"),
        "PATH": os.pathsep.join([str(tools), str(Path(sys.executable).parent), os.environ["PATH"]]),
    }
    ((printed, ended),) = run_campaigns(
        tmp_path,
        1,
        bootstrap=bootstrap,
        inputs={
            "campaign_io.py": (RUNNER / "campaign_io.py").read_text(),
            "spec.json": json.dumps(spec),
            **(inputs or {}),
        },
        **(env | more),
    )
    assert ended == code, printed
    return (tmp_path / "agent").read_text().split() if (tmp_path / "agent").exists() else None


def read_events(tmp_path):
    events = tmp_path / "events"
    return events.read_text().splitlines() if events.exists() else []


def read_steps(tmp_path, campaign_index=0):
    lines = (tmp_path / str(campaign_index) / "b/run/stages.jsonl").read_text().splitlines()
    return [(step["stage"], step.get("exit_code")) for step in map(json.loads, lines)]


def read_loop_runs(tmp_path):
    return [line.split() for line in (tmp_path / "loop_args").read_text().splitlines()]


def test_campaign_prepares_and_publishes_with_pinned_tools(tmp_path):
    publisher, run = run_pinned_campaign(tmp_path)
    tree, command, *arguments = (tmp_path / "prepared").read_text().splitlines()
    assert (tree, command) == ("main", "prepare")
    assert arguments[arguments.index("--aklr-root") + 1] == str(tmp_path / "tasks/c0/clone")
    assert arguments[arguments.index("--run-dir") + 1] == run == str(tmp_path / "tasks/c0/task")
    assert Path(publisher).is_relative_to(tmp_path / "0/b/aklr")
    assert "--anchor" not in arguments and "--starting-kernel" not in arguments


def test_reoptimization_scores_against_the_pinned_kernel(tmp_path):
    run_pinned_campaign(tmp_path, reoptimize=True)
    _, command, *arguments = (tmp_path / "prepared").read_text().splitlines()
    assert command == "prepare"
    kernel = Path(arguments[arguments.index("--starting-kernel") + 1])
    assert (kernel / "kernel.py").read_text() == "DELIVERED = True\n"
    assert arguments[arguments.index("--anchor") + 1] == "start"


def test_starting_kernel_passes_the_tasks_stress_before_the_agent_starts(tmp_path):
    run_pinned_campaign(tmp_path, reoptimize=True)
    assert read_events(tmp_path) == ["driver --stress DELIVERED = True", "loop", "agent"]
    assert read_steps(tmp_path) == [
        ("bootstrap", 0),
        ("clone", 0),
        ("baseline", 0),
        ("target", 0),
        ("prepare", 0),
        ("baseline-stress", 0),
        ("agent", 0),
        ("end", 0),
    ]


def test_starting_kernel_failing_stress_ends_the_campaign_before_the_agent(tmp_path):
    run_pinned_campaign(tmp_path, reoptimize=True, code=1, STRESS_CODE="1")
    assert read_events(tmp_path) == ["driver --stress DELIVERED = True"]
    assert read_steps(tmp_path)[-2:] == [("baseline-stress", 1), ("end", 1)]
    assert "m=528" in (tmp_path / "0/b/run/baseline_stress.log").read_text()


def test_campaign_without_starting_kernel_runs_no_baseline_stress(tmp_path):
    run_pinned_campaign(tmp_path)
    assert read_events(tmp_path) == ["loop", "agent"]
    assert "baseline-stress" not in dict(read_steps(tmp_path))


def test_failed_prepare_ends_the_campaign_with_its_code_and_log(tmp_path):
    failing = 'import sys\nprint("cannot supply 8 resources")\nsys.exit(2)\n'
    run_pinned_campaign(tmp_path, code=2, main_forge_task=failing)
    assert read_steps(tmp_path)[-2:] == [("prepare", 2), ("end", 2)]
    assert "cannot supply 8 resources" in (tmp_path / "0/b/run/prepare.log").read_text()
    assert read_events(tmp_path) == []


def test_selected_points_reach_prepare(tmp_path):
    spec = {"target": {"schema": "aklr/ops/toy/impls/toy/toy.json", "points": [{"m": 1}]}, "mode": "new"}
    run_pinned_campaign(tmp_path, inputs={"spec.json": json.dumps(spec)})
    _, _, *arguments = (tmp_path / "prepared").read_text().splitlines()
    assert arguments[arguments.index("--points") + 1] == str(tmp_path / "0/b/target/points.json")


VENV_PYTHON = """
printf '#!/bin/sh\\necho "$VIRTUAL_ENV" > "$VENV_SEEN"\\nexec python3 "$@"\\n' > "$RUNTIME_DIR/venv/bin/python"
chmod +x "$RUNTIME_DIR/venv/bin/python"
"""


def test_campaign_runs_the_runtime_venv(tmp_path):
    run_pinned_campaign(
        tmp_path, bootstrap=CLONING_BOOTSTRAP + VENV_PYTHON, VENV_SEEN=str(tmp_path / "venv_seen")
    )
    assert (tmp_path / "venv_seen").read_text().strip() == str(tmp_path / "0/b/venv")


@pytest.mark.parametrize(
    ("slot_minutes", "loop_hours", "low", "high"),
    [("150", "4", 1.7, 1.75), ("300", "4", 4.0, 4.0), ("300", "2", 2.0, 2.0)],
    ids=["shared-slot", "whole-pod", "loop-hours-ceiling"],
)
def test_loop_leaves_forty_minutes_of_the_slot_after_it(tmp_path, slot_minutes, loop_hours, low, high):
    run_pinned_campaign(tmp_path, TIMEOUT_MINUTES=slot_minutes, LOOP_HOURS=loop_hours)
    ((script, *options),) = read_loop_runs(tmp_path)
    assert script == str(tmp_path / "tasks/c0/task/forge_loop.sh")
    assert low <= float(options[options.index("--max-hours") + 1]) <= high
    assert "--deadline-unix" not in options
    assert "--max-rounds" not in options and "--roofline-target" not in options


@pytest.mark.parametrize("legacy_pin", ["", "c" * 40], ids=["in-tree", "hyperloom"])
def test_loop_honors_goal_rounds_and_deadline_on_the_pinned_engine(tmp_path, legacy_pin):
    deadline = int(time.time()) + 180 * 60
    run_pinned_campaign(
        tmp_path,
        LOOP_HOURS="4",
        HYPERLOOM_SHA=legacy_pin,
        GOAL="Goal: 1.2x on every Point",
        MAX_ROUNDS="7",
        ROOFLINE_TARGET="0.8",
        DEADLINE_UNIX=str(deadline),
    )
    ((_, *options),) = read_loop_runs(tmp_path)
    assert options[options.index("--max-rounds") + 1] == "7"
    assert 2.2 <= float(options[options.index("--max-hours") + 1]) <= 2.25
    if legacy_pin:
        assert options[options.index("--roofline-target") + 1] == "0.8"
        assert options[options.index("--roofline-ceiling") + 1] == "on"
        assert deadline - 46 * 60 <= int(options[options.index("--deadline-unix") + 1]) <= deadline - 45 * 60
    else:
        assert not {"--deadline-unix", "--roofline-ceiling", "--roofline-target"}.intersection(options)
    workspace = tmp_path / "tasks/c0/task/workspace"
    assert (
        (workspace / "program.md")
        .read_text()
        .endswith("## The request's goal\n\nGoal: 1.2x on every Point\n")
    )
    status = subprocess.run(
        ["git", "-C", str(workspace), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
    )
    assert status.stdout == ""


def test_time_paused_loop_leaves_a_checkpoint_before_the_agent(tmp_path):
    run_pinned_campaign(tmp_path)
    checkpoint = json.loads((tmp_path / "0/b/run/checkpoint.json").read_text())
    assert checkpoint["available"] and (tmp_path / "0/out/checkpoint.tar.gz").is_file()
    assert json.loads((tmp_path / "0/b/run/loop.json").read_text()) == {"exit_code": 0}


def test_a_driver_in_another_session_is_gone_before_resume(tmp_path, monkeypatch):
    driver = """
if [ ! -e "$EVENTS.driver" ]; then
  setsid sleep 8 </dev/null >/dev/null 2>&1 &
  echo $! > "$EVENTS.driver"
  sleep 0.1
elif kill -0 "$(cat "$EVENTS.driver")" 2>/dev/null; then
  echo overlap >> "$EVENTS"
fi
"""
    monkeypatch.setattr(sys.modules[__name__], "FAKE_LOOP", FAKE_LOOP.replace('exit "$', driver + 'exit "$'))
    run_pinned_campaign(tmp_path, LOOP_CODE="3", LOOP_STATUS="running")
    assert read_events(tmp_path).count("loop") == 2
    assert "overlap" not in read_events(tmp_path)


def test_reach_goal_delivery_is_admitted_by_one_aklr_validate(tmp_path):
    run_pinned_campaign(tmp_path, code=1, GOAL="Goal: Reach at least 1.2x over aiter", DELIVER="1")
    assert read_events(tmp_path) == [
        "loop",
        "agent",
        "aklr export",
        "aklr validate",
        "driver --stress TORCH = True",
    ]
    assert ("validate", 1) in read_steps(tmp_path)


@pytest.mark.parametrize(
    ("more", "runs"),
    [
        ({"LOOP_CODE": "3"}, 1),
        ({"LOOP_CODE": "3", "LOOP_STATUS": "running"}, 2),
    ],
    ids=["failed-session-with-a-paused-state", "crash-resumed-once"],
)
def test_a_failed_session_leaves_no_checkpoint(tmp_path, more, runs):
    run_pinned_campaign(tmp_path, **more)
    assert not (tmp_path / "0/out/checkpoint.tar.gz").exists()
    assert not json.loads((tmp_path / "0/b/run/checkpoint.json").read_text())["available"]
    assert [Path(script).name for script, *_ in read_loop_runs(tmp_path)] == [
        "forge_loop.sh",
        "forge_loop_resume.sh",
    ][:runs]


ROUND_LOOP = """
hook=$(printf '%s\\n' "$@" | sed -n '/^--after-round$/{n;p;}')
workspace=$(dirname "$0")/workspace
mkdir -p "$workspace/forge_experiments/kernelforge"
for round in 1 2; do
  echo "ROUND = $round" > "$workspace/kernel.py"
  git -C "$workspace" -c user.name=t -c user.email=t@t commit -qam "round $round"
  printf '{"iter": %s, "kept": true}\\n' "$round" >> "$workspace/forge_experiments/kernelforge/rounds.jsonl"
  bash -c "$hook" > /dev/null
  tar -xzOf "$OUTPUT_DIR/checkpoint.tar.gz" task/workspace/kernel.py >> "$EVENTS"
done
"""
FORGE_TASK_DIR = Path(__file__).resolve().parents[2] / "scripts/forge_task"
REAL_FORGE_TASK = {
    f"harness/scripts/forge_task/{name}": (FORGE_TASK_DIR / name).read_text()
    for name in ("__init__.py", "schema.py", "workspace.py")
}


@pytest.mark.parametrize(
    ("more", "code", "kept", "finalize_only"),
    [
        ({"LOOP_REASON": "budget_exhausted"}, 0, True, False),
        ({"LOOP_REASON": "directions_exhausted"}, 0, False, True),
        ({"LOOP_REASON": "round_cap_reached", "DELIVER": "1", "STRESS_CODE": "1"}, 1, True, True),
        ({"LOOP_CODE": "3"}, 0, False, None),
    ],
    ids=["time-pause", "finalized", "finalization-failed", "failed-session"],
)
def test_each_recorded_round_leaves_a_checkpoint_the_ending_keeps_or_drops(
    tmp_path, monkeypatch, more, code, kept, finalize_only
):
    monkeypatch.setattr(
        sys.modules[__name__], "FAKE_LOOP", FAKE_LOOP.replace('exit "$', ROUND_LOOP + 'exit "$')
    )
    run_pinned_campaign(tmp_path, code=code, **more)
    assert read_events(tmp_path)[1:3] == ["ROUND = 1", "ROUND = 2"]
    assert (
        (tmp_path / "0/out/checkpoint.tar.gz").exists()
        == kept
        == (tmp_path / "0/out/checkpoint.sha256").exists()
    )
    assert (
        json.loads((tmp_path / "0/b/run/checkpoint.json").read_text()).get("finalize_only") == finalize_only
    )


def test_a_checkpoint_of_an_ended_loop_resumes_only_its_finalization(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_AUTHOR_DATE", "2026-12-17T00:00:00Z")
    monkeypatch.setenv("GIT_COMMITTER_DATE", "2026-12-17T00:00:00Z")
    evidence = "[roofline] round 2 reached 0.9 of the ceiling"
    monkeypatch.setattr(
        sys.modules[__name__],
        "FAKE_LOOP",
        FAKE_LOOP.replace('exit "$', f"{ROUND_LOOP}echo '{evidence}'\nexit \"$"),
    )
    (tmp_path / "lost").mkdir()
    (tmp_path / "resumed").mkdir()
    failed = {"LOOP_REASON": "round_cap_reached", "MAX_ROUNDS": "2", "DELIVER": "1", "STRESS_CODE": "1"}
    parent = str(tmp_path / "tasks")
    run_pinned_campaign(tmp_path / "lost", code=1, fork_files=REAL_FORGE_TASK, TASK_PARENT=parent, **failed)
    archive = (tmp_path / "lost/0/out/checkpoint.tar.gz").read_bytes()
    shutil.move(tmp_path / "tasks", tmp_path / "lost-pod-tasks")
    # 100 minutes hold no further search hour, but enough to finalize; failing again leaves no checkpoint.
    run_pinned_campaign(
        tmp_path / "resumed",
        code=1,
        fork_files=REAL_FORGE_TASK,
        inputs={"checkpoint.tar.gz": archive},
        TASK_PARENT=parent,
        RESUME="1",
        MAX_ROUNDS="2",
        TIMEOUT_MINUTES="100",
        DELIVER="1",
        STRESS_CODE="1",
    )
    assert read_events(tmp_path / "resumed")[0] == "agent" and "loop" not in read_events(tmp_path / "resumed")
    assert not (tmp_path / "resumed/loop_args").exists()
    assert (tmp_path / "tasks/c0/task/workspace/kernel.py").read_text() == "ROUND = 2\n"
    assert evidence in (tmp_path / "tasks/c0/task/forge_loop.log").read_text()
    assert json.loads((tmp_path / "resumed/0/b/run/loop.json").read_text()) == {"exit_code": 0}
    assert not json.loads((tmp_path / "resumed/0/b/run/checkpoint.json").read_text())["available"]
    assert not (tmp_path / "resumed/0/out/checkpoint.tar.gz").exists()


FAKE_KERNELFORGE = {
    "kernelforge/__init__.py": "",
    "kernelforge/cli.py": """import os, pathlib, sys
args = sys.argv[1:]
if "--help" in args:
    print(os.environ.get("LOOP_HELP", "--after-round TEXT"))
    sys.exit(0)
open(os.environ["LOOP_ARGS"], "a").write(" ".join(["kernelforge", *args]) + chr(10))
open(os.environ["EVENTS"], "a").write("loop" + chr(10))
state = pathlib.Path(args[args.index("--workspace") + 1]) / "forge_experiments/run_state.json"
state.write_text('{"session_status": "paused", "termination_reason": "budget_exhausted", "iteration": 3}')
""",
}
OLDER_ENGINE_HELP = "Usage: forge-loop [OPTIONS]"


def test_an_older_engine_runs_without_the_round_hook_and_keeps_its_time_pause(tmp_path):
    run_pinned_campaign(tmp_path, LOOP_HELP=OLDER_ENGINE_HELP)
    ((_, *options),) = read_loop_runs(tmp_path)
    assert "--after-round" not in options and "--max-hours" in options
    assert json.loads((tmp_path / "0/b/run/checkpoint.json").read_text())["finalize_only"] is False
    assert (tmp_path / "0/out/checkpoint.tar.gz").is_file()


@pytest.mark.parametrize("help_text", ["--after-round TEXT", OLDER_ENGINE_HELP], ids=["current", "older"])
def test_a_time_paused_checkpoint_resumes_its_loop_on_either_engine(tmp_path, monkeypatch, help_text):
    monkeypatch.setenv("GIT_AUTHOR_DATE", "2026-12-17T00:00:00Z")
    monkeypatch.setenv("GIT_COMMITTER_DATE", "2026-12-17T00:00:00Z")
    (tmp_path / "lost").mkdir()
    (tmp_path / "resumed").mkdir()
    parent, files = str(tmp_path / "tasks"), REAL_FORGE_TASK | FAKE_KERNELFORGE
    run_pinned_campaign(tmp_path / "lost", fork_files=files, TASK_PARENT=parent, LOOP_HELP=help_text)
    archive = (tmp_path / "lost/0/out/checkpoint.tar.gz").read_bytes()
    shutil.move(tmp_path / "tasks", tmp_path / "lost-pod-tasks")
    run_pinned_campaign(
        tmp_path / "resumed",
        fork_files=files,
        inputs={"checkpoint.tar.gz": archive},
        TASK_PARENT=parent,
        RESUME="1",
        LOOP_HELP=help_text,
    )
    ((engine, *options),) = read_loop_runs(tmp_path / "resumed")
    assert engine == "kernelforge" and options[:2] == ["forge-loop", "--resume"]
    assert ("--after-round" in options) == (help_text != OLDER_ENGINE_HELP)
    assert read_events(tmp_path / "resumed")[0] == "loop"


def test_campaign_prompt_publishes_with_the_tool_the_script_prepared_with():
    text = (RUNNER / "campaign.md").read_text()
    assert 'python "$FORGE_TASK" publish "$RUN"' in text
    assert "python harness/scripts/forge_task" not in text


def test_validate_reads_only_schema_files_the_campaign_kept():
    assert "git diff --name-only --diff-filter=d " in (RUNNER / "run_campaign.sh").read_text()


NAMES = {
    "INPUT": "INPUT_DIR",
    "OUTPUT": "OUTPUT_DIR",
    "B": "CAMPAIGN_WORK_DIR",
    "RUNTIME": "RUNTIME_DIR",
}


def make_entrypoint_campaign(tmp_path, run_campaign):
    campaign = tmp_path / "campaign"
    campaign.mkdir()
    shutil.copy(RUNNER / "entrypoint.sh", campaign)
    (campaign / "campaign_io.py").write_text(
        "import sys\nprint('MODEL=m' if sys.argv[1] == 'env' else '{\"stage\": \"started\"}')\n"
    )
    (campaign / "run_campaign.sh").write_text(run_campaign)
    return campaign


def test_campaign_process_holding_the_log_does_not_hold_the_entrypoint(tmp_path):
    campaign = make_entrypoint_campaign(tmp_path, "setsid sleep 60 &\necho left one behind\n")
    env = {
        **os.environ,
        "ANTHROPIC_API_KEY": "key",
        "ANTHROPIC_BASE_URL": "https://example.invalid",
        "TIMEOUT_MINUTES": "1",
        "MAIN_SHA": "0" * 40,
        "INPUT_DIR": str(campaign),
        "OUTPUT_DIR": str(tmp_path / "out"),
        "CAMPAIGN_WORK_DIR": str(tmp_path / "b"),
    }
    started = time.monotonic()
    process_result = subprocess.run(
        [
            sys.executable,
            str(POD / "reap.py"),
            str(tmp_path / "proof"),
            "bash",
            str(campaign / "entrypoint.sh"),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert process_result.returncode == 0, process_result.stdout + process_result.stderr
    assert "step | left one behind" in process_result.stdout and time.monotonic() - started < 20
    assert (tmp_path / "proof").exists()
    assert json.loads((tmp_path / "out/result.json").read_text()) == {"stage": "started"}


@pytest.mark.parametrize("current", [False, True], ids=["legacy-only", "current-wins"])
def test_legacy_folder_names_are_supported(tmp_path, current):
    campaign = make_entrypoint_campaign(
        tmp_path, "".join(f'echo "{new}=${{{new}}}"\n' for new in NAMES.values())
    )
    legacy = {old: str(tmp_path / f"legacy-{old}") for old in NAMES}
    legacy["INPUT"] = str(campaign)
    renamed = {new: str(tmp_path / f"current-{new}") for new in NAMES.values()} if current else {}
    if current:
        renamed["INPUT_DIR"] = str(campaign)
        legacy["INPUT"] = str(tmp_path / "missing")
    env = {
        name: value for name, value in os.environ.items() if name not in NAMES and name not in NAMES.values()
    }
    env |= {
        "ANTHROPIC_API_KEY": "key",
        "ANTHROPIC_BASE_URL": "https://example.invalid",
        "TIMEOUT_MINUTES": "1",
        "MAIN_SHA": "0" * 40,
        **legacy,
        **renamed,
    }
    process_result = subprocess.run(
        ["bash", str(campaign / "entrypoint.sh")], env=env, capture_output=True, text=True, timeout=60
    )
    assert process_result.returncode == 0, process_result.stdout + process_result.stderr
    for old, new in NAMES.items():
        expected = renamed[new] if current else legacy[old]
        assert f"step | {new}={expected}" in process_result.stdout
