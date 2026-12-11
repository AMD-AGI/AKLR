import os
import re
import shutil
import subprocess
from pathlib import Path

RUNNER = Path(__file__).resolve().parents[2] / "automations/shepherd/optimize-and-deliver-kernels/campaign"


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
    done = retried(
        tmp_path, "flaky() { echo try >> tries; [[ $(wc -l < tries) -ge 2 ]]; }; retry flaky; echo went on"
    )
    assert done.returncode == 0 and tries(tmp_path) == 2 and "went on" in done.stdout
    assert "try 1 of 3 failed" in done.stderr and "flaky" in done.stderr


def test_a_download_that_keeps_failing_ends_the_bootstrap_with_its_own_code(tmp_path):
    done = retried(tmp_path, "retry bash -c 'echo try >> tries; exit 7'; echo went on")
    assert done.returncode == 7 and tries(tmp_path) == 3 and "went on" not in done.stdout


def test_a_download_that_succeeds_is_asked_for_once(tmp_path):
    done = retried(tmp_path, "retry bash -c 'echo try >> tries'")
    assert done.returncode == 0 and tries(tmp_path) == 1 and not done.stderr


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
    done = subprocess.run(
        ["bash", "-euc", f'git() {{ echo "$@"; }}; {clone}; clone_aklr'],
        env={**os.environ, "RUNTIME": str(tmp_path), "REPOSITORY": "someone/fork"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert "https://github.com/someone/fork.git" in done.stdout


FAKE_BOOTSTRAP = """
echo run >> "$COUNT"; sleep 1
RUNTIME=${RUNTIME:-$B}
mkdir -p "$RUNTIME/venv/bin" "$RUNTIME/aiter-jit"
: > "$RUNTIME/venv/bin/activate"; echo built > "$RUNTIME/aiter-jit/module.so"
git init -q "$RUNTIME/aklr"
git -C "$RUNTIME/aklr" -c user.name=t -c user.email=t@t commit -q --allow-empty -m base
echo "install fake"
"""


def campaigns(tmp_path, number, **more):
    """Start `number` campaigns side by side, each in a folder of its own, up to where they clone AKLR."""
    started = []
    for place in range(number):
        own = tmp_path / str(place)
        (own / "campaign").mkdir(parents=True)
        shutil.copy(RUNNER / "run_campaign.sh", own / "campaign")
        (own / "campaign/bootstrap.sh").write_text(FAKE_BOOTSTRAP)
        env = {
            **os.environ,
            "INPUT": str(own / "campaign"),
            "B": str(own / "b"),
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
    ended = campaigns(tmp_path, 3, RUNTIME=str(runtime))
    assert [code for _, code in ended] == [0, 0, 0], ended
    assert (tmp_path / "count").read_text().count("run") == 1
    assert sum("install fake" in printed for printed, _ in ended) == 1
    assert not runtime.stat().st_mode & 0o222 and not (runtime / "aiter-jit/module.so").stat().st_mode & 0o222
    for place in range(3):
        own = tmp_path / str(place) / "b"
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


def test_what_measures_on_a_gpu_that_campaigns_share_holds_its_lock():
    text = (RUNNER / "run_campaign.sh").read_text()
    assert 'flock "$SHEPHERD_GPU_LOCK" env -u SHEPHERD_GPU_LOCK "$@"' in text
    for stage in ("prepare", "validate", "stress"):
        assert re.search(rf"^stage {stage} gpu timeout \d+m python ", text, re.M), stage
    # A schema file the campaign deleted is not one to validate.
    assert "git diff --name-only --diff-filter=d " in text
