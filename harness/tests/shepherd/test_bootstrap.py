import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

RUNNER = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts/campaign/runtime"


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


def test_a_download_that_fails_once_is_asked_for_again(tmp_path):
    process_result = retried(
        tmp_path, "flaky() { echo try >> tries; [[ $(wc -l < tries) -ge 2 ]]; }; retry flaky; echo went on"
    )
    assert process_result.returncode == 0 and tries(tmp_path) == 2 and "went on" in process_result.stdout
    assert "try 1 of 3 failed" in process_result.stderr and "flaky" in process_result.stderr


def test_a_download_that_keeps_failing_ends_the_bootstrap_with_its_own_code(tmp_path):
    process_result = retried(tmp_path, "retry bash -c 'echo try >> tries; exit 7'; echo went on")
    assert process_result.returncode == 7 and tries(tmp_path) == 3 and "went on" not in process_result.stdout


def test_a_download_that_succeeds_is_asked_for_once(tmp_path):
    process_result = retried(tmp_path, "retry bash -c 'echo try >> tries'")
    assert process_result.returncode == 0 and tries(tmp_path) == 1 and not process_result.stderr


def test_every_download_of_the_bootstrap_is_retried():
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


def test_the_bootstrap_clones_the_repository_the_workload_names(tmp_path):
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


def campaigns(tmp_path, number, **more):
    """Start `number` campaigns side by side, each in a folder of its own, up to where they clone AKLR."""
    started = []
    for campaign_index in range(number):
        own = tmp_path / str(campaign_index)
        (own / "campaign").mkdir(parents=True)
        for script in ("run_campaign.sh", "retry.sh"):
            shutil.copy(RUNNER / script, own / "campaign")
        (own / "campaign/bootstrap.sh").write_text(FAKE_BOOTSTRAP)
        env = {
            **os.environ,
            "INPUT_DIR": str(own / "campaign"),
            "CAMPAIGN_WORK_DIR": str(own / "b"),
            "TIMEOUT_MINUTES": "60",
            "MAIN_SHA": "0" * 40,
            "COUNT": str(tmp_path / "count"),
            **more,
        }
        command = ["bash", str(own / "campaign/run_campaign.sh")]
        started.append(subprocess.Popen(command, env=env, stdout=subprocess.PIPE, text=True))
    return [(process.communicate(timeout=60)[0], process.returncode) for process in started]


def test_campaigns_that_share_a_pod_install_one_runtime_and_none_writes_to_it(tmp_path):
    runtime = tmp_path / "runtime"
    ended = campaigns(tmp_path, 3, RUNTIME_DIR=str(runtime))
    assert [code for _, code in ended] == [0, 0, 0], ended
    assert (tmp_path / "count").read_text().count("run") == 1
    assert sum("install fake" in printed for printed, _ in ended) == 1
    assert not runtime.stat().st_mode & 0o222 and not (runtime / "aiter-jit/module.so").stat().st_mode & 0o222
    for campaign_index in range(3):
        own = tmp_path / str(campaign_index) / "b"
        assert (own / "clone/.git/objects/info/alternates").read_text().startswith(str(runtime / "aklr"))
        assert (own / "aiter-jit/module.so").stat().st_mode & 0o200 and (own / "home").is_dir()
    subprocess.run(["chmod", "-R", "u+w", str(runtime)], check=True)


def test_a_campaign_alone_installs_its_runtime_in_its_own_folder(tmp_path):
    ((printed, code),) = campaigns(tmp_path, 1)
    own = tmp_path / "0/b"
    assert code == 0 and "install fake" in printed
    assert (own / "venv/bin/activate").is_file() and (own / "clone/.git").is_dir()
    assert not (own / "clone/.git/objects/info/alternates").exists()
    assert own.stat().st_mode & 0o200


def a_fork(tmp_path):
    """A repository the campaign fetches as https://github.com/someone/fork.git, and its tip."""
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


def head(tmp_path):
    clone = tmp_path / "0/b/clone"
    return subprocess.run(
        ["git", "-C", str(clone), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout


def test_a_campaign_that_carries_a_branch_starts_from_its_tip(tmp_path):
    branch_tip_sha, more = a_fork(tmp_path)
    ((printed, code),) = campaigns(tmp_path, 1, START_SHA=branch_tip_sha, **more)
    assert code == 0 and head(tmp_path).strip() == branch_tip_sha
    assert "cannot start from" not in printed


def test_a_campaign_whose_start_cannot_be_fetched_stops_after_three_tries_instead_of_starting_from_main(
    tmp_path,
):
    _, more = a_fork(tmp_path)
    gone = "c" * 40
    own = tmp_path / "0"
    ((printed, code),) = campaigns(tmp_path, 1, START_SHA=gone, **more)
    assert code == 0 and f"cannot start from {gone}" in printed
    log = (own / "b/run/carry.log").read_text()
    assert log.count("try ") == 3 and len(log) < 2000
    assert not (own / "b/run/stages.jsonl").exists()


def test_what_measures_on_a_gpu_that_campaigns_share_holds_its_lock():
    text = (RUNNER / "run_campaign.sh").read_text()
    assert 'flock "$SHEPHERD_GPU_LOCK_FILE" env -u SHEPHERD_GPU_LOCK_FILE -u SHEPHERD_GPU_LOCK "$@"' in text
    for stage in ("prepare", "validate", "stress"):
        assert re.search(rf"^run_stage {stage} run_with_gpu_lock timeout \d+m python ", text, re.M), stage
    # A driver that an earlier forge_task wrote, on a carried branch, reads the lock's old name.
    assert "export SHEPHERD_GPU_LOCK=$SHEPHERD_GPU_LOCK_FILE" in text
    # A schema file the campaign deleted is not one to validate.
    assert "git diff --name-only --diff-filter=d " in text


NAMES = {
    "INPUT": "INPUT_DIR",
    "OUTPUT": "OUTPUT_DIR",
    "B": "CAMPAIGN_WORK_DIR",
    "RUNTIME": "RUNTIME_DIR",
    "SHEPHERD_GPU_LOCK": "SHEPHERD_GPU_LOCK_FILE",
}


@pytest.mark.parametrize("current", [False, True], ids=["legacy-only", "current-wins"])
def test_a_job_queued_before_the_rename_still_names_its_folders_and_lock(tmp_path, current):
    campaign = tmp_path / "campaign"
    campaign.mkdir()
    shutil.copy(RUNNER / "entrypoint.sh", campaign)
    (campaign / "campaign_io.py").write_text(
        "import sys\nprint('MODEL=m' if sys.argv[1] == 'env' else '{\"stage\": \"started\"}')\n"
    )
    (campaign / "run_campaign.sh").write_text("".join(f'echo "{new}=${{{new}}}"\n' for new in NAMES.values()))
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
