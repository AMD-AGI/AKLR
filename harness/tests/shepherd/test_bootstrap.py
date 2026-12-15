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
            (own / "campaign" / name).write_text(text)
        (own / "pod").mkdir(exist_ok=True)
        shutil.copy(POD / "result.py", own / "pod")
        env = {
            **os.environ,
            "INPUT_DIR": str(own / "campaign"),
            "CAMPAIGN_WORK_DIR": str(own / "b"),
            "TIMEOUT_MINUTES": "60",
            "MAIN_SHA": "0" * 40,
            "COUNT": str(tmp_path / "count"),
            **more,
        }
        command = ["bash", str(own / "campaign/run_campaign.sh"), *arguments]
        process_result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=60)
        ended.append((process_result.stdout, process_result.returncode))
    return ended


def test_shared_pod_installs_one_read_only_runtime_before_its_campaigns(tmp_path):
    runtime = tmp_path / "runtime"
    ((installed, install_code),) = run_campaigns(tmp_path, 1, "bootstrap", RUNTIME_DIR=str(runtime))
    assert install_code == 0, installed
    ended = run_campaigns(tmp_path, 3, RUNTIME_DIR=str(runtime))
    assert [code for _, code in ended] == [0, 0, 0], ended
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
    assert code == 0 and "install fake" in printed
    assert (own / "venv/bin/activate").is_file() and (own / "clone/.git").is_dir()
    assert not (own / "clone/.git/objects/info/alternates").exists()
    assert own.stat().st_mode & 0o200


def make_fork(tmp_path):
    fork = tmp_path / "github/someone/fork.git"
    git = ["git", "-C", str(fork), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "init", "-q", str(fork)], check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "the branch's tip"], check=True)
    branch_tip_sha = subprocess.run(
        [*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    return branch_tip_sha, {
        "REPOSITORY": "someone/fork",
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": f"url.{tmp_path / 'github'}/.insteadOf",
        "GIT_CONFIG_VALUE_0": "https://github.com/",
        "RETRY_PAUSE": "0",
        "START_FROM": "shepherd/5-abc",
    }


def read_clone_head(tmp_path):
    clone = tmp_path / "0/b/clone"
    return subprocess.run(
        ["git", "-C", str(clone), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout


def test_campaign_starts_from_branch_tip(tmp_path):
    branch_tip_sha, more = make_fork(tmp_path)
    ((printed, code),) = run_campaigns(tmp_path, 1, START_SHA=branch_tip_sha, **more)
    assert code == 0 and read_clone_head(tmp_path).strip() == branch_tip_sha
    assert "cannot start from" not in printed


def test_unfetchable_start_stops_after_three_tries(
    tmp_path,
):
    _, more = make_fork(tmp_path)
    gone = "c" * 40
    own = tmp_path / "0"
    ((printed, code),) = run_campaigns(tmp_path, 1, START_SHA=gone, **more)
    assert code == 0 and f"cannot start from {gone}" in printed
    log = (own / "b/run/carry.log").read_text()
    assert log.count("try ") == 3 and len(log) < 2000
    assert not (own / "b/run/stages.jsonl").exists()


RECORDING_FORGE_TASK = """import os, sys
open(os.environ["PREPARED"], "w").write("{tree}\\n" + "\\n".join(sys.argv[1:]))
"""

CLONING_BOOTSTRAP = """
RUNTIME_DIR=${RUNTIME_DIR:-$CAMPAIGN_WORK_DIR}
mkdir -p "$RUNTIME_DIR/venv/bin"; : > "$RUNTIME_DIR/venv/bin/activate"
git clone -q "https://github.com/$REPOSITORY.git" "$RUNTIME_DIR/aklr"
git -C "$RUNTIME_DIR/aklr" checkout -q "$MAIN_SHA"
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


def run_branch_campaign(tmp_path, bootstrap=CLONING_BOOTSTRAP, branch_kernel=False, **more):
    schema_path = "aklr/ops/toy/impls/toy/toy.json"
    fork = tmp_path / "github/someone/fork.git"
    subprocess.run(["git", "init", "-q", str(fork)], check=True)
    main_sha = commit_files(
        fork,
        {
            "harness/scripts/forge_task/__main__.py": RECORDING_FORGE_TASK.format(tree="main"),
            schema_path: json.dumps({"kernel": {"sources": []}, "workloads": []}),
        },
        "main",
    )
    branch_files = {"harness/scripts/forge_task/__main__.py": RECORDING_FORGE_TASK.format(tree="branch")}
    if branch_kernel:
        delivered = {
            "kernel": {"sources": [{"path": "kernel.py", "content": "DELIVERED = True\n"}]},
            "workloads": [],
        }
        branch_files[schema_path] = json.dumps(delivered)
    branch_sha = commit_files(fork, branch_files, "the branch's earlier rounds")
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "claude").write_text('#!/bin/sh\necho "$FORGE_TASK $LOOP_MAX_HOURS" > "$AGENT"\n')
    (tools / "claude").chmod(0o755)
    spec = {"target": {"schema": schema_path}, "mode": "new"}
    if branch_kernel:
        spec["start_from"] = {"branch": "shepherd/5-toy", "sha": branch_sha}
    env = {
        "REPOSITORY": "someone/fork",
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": f"url.{tmp_path / 'github'}/.insteadOf",
        "GIT_CONFIG_VALUE_0": "https://github.com/",
        "RETRY_PAUSE": "0",
        "START_FROM": "shepherd/5-toy",
        "START_SHA": branch_sha,
        "MAIN_SHA": main_sha,
        "TIMEOUT_MINUTES": "200",
        "LOOP_HOURS": "1",
        "MODE": "new",
        "BACKEND": "triton",
        "MODEL": "m",
        "PREPARED": str(tmp_path / "prepared"),
        "AGENT": str(tmp_path / "agent"),
        "PATH": os.pathsep.join([str(tools), str(Path(sys.executable).parent), os.environ["PATH"]]),
    }
    ((printed, code),) = run_campaigns(
        tmp_path,
        1,
        bootstrap=bootstrap,
        inputs={
            "campaign_io.py": (RUNNER / "campaign_io.py").read_text(),
            "spec.json": json.dumps(spec),
        },
        **(env | more),
    )
    assert code == 0, printed
    return (tmp_path / "agent").read_text().split() if (tmp_path / "agent").exists() else None


def test_campaign_from_a_branch_prepares_and_publishes_with_main_tools(tmp_path):
    publisher, _ = run_branch_campaign(tmp_path)
    tree, command, *arguments = (tmp_path / "prepared").read_text().splitlines()
    assert (tree, command) == ("main", "prepare")
    assert arguments[arguments.index("--aklr-root") + 1] == str(tmp_path / "0/b/clone")
    assert Path(publisher).is_relative_to(tmp_path / "0/b/aklr")
    assert "branch" not in (Path(publisher) / "__main__.py").read_text()
    assert "--anchor" not in arguments and "--starting-kernel" not in arguments


def test_new_campaign_continuing_a_delivered_kernel_scores_against_it(tmp_path):
    run_branch_campaign(tmp_path, branch_kernel=True)
    _, command, *arguments = (tmp_path / "prepared").read_text().splitlines()
    assert command == "prepare"
    kernel = Path(arguments[arguments.index("--starting-kernel") + 1])
    assert (kernel / "kernel.py").read_text() == "DELIVERED = True\n"
    assert arguments[arguments.index("--anchor") + 1] == "start"


VENV_PYTHON = """
printf '#!/bin/sh\\necho "$VIRTUAL_ENV" > "$VENV_SEEN"\\nexec python3 "$@"\\n' > "$RUNTIME_DIR/venv/bin/python"
chmod +x "$RUNTIME_DIR/venv/bin/python"
"""


def test_campaign_runs_the_runtime_venv(tmp_path):
    run_branch_campaign(
        tmp_path, bootstrap=CLONING_BOOTSTRAP + VENV_PYTHON, VENV_SEEN=str(tmp_path / "venv_seen")
    )
    assert (tmp_path / "venv_seen").read_text().strip() == str(tmp_path / "0/b/venv")


@pytest.mark.parametrize(
    ("slot_minutes", "loop_hours", "low", "high"),
    [("150", "4", 1.5, 1.6), ("300", "4", 3.6, 3.7), ("300", "2", 2.0, 2.0)],
    ids=["shared-slot", "whole-pod", "loop-hours-ceiling"],
)
def test_loop_leaves_a_third_of_a_short_slot_after_it(tmp_path, slot_minutes, loop_hours, low, high):
    _, loop_max_hours = run_branch_campaign(tmp_path, TIMEOUT_MINUTES=slot_minutes, LOOP_HOURS=loop_hours)
    assert low <= float(loop_max_hours) <= high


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
