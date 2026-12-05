"""A batch's bootstrap: a download that fails is asked for again before the batch is given up."""

import os
import re
import subprocess
from pathlib import Path

RUNNER = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts/campaign-runner"


def retried(tmp_path, script):
    """`script` in a shell that has `retry`, as bootstrap.sh has it, with no pause between tries."""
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
    # The bootstrap's log says what was asked for again.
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


def test_the_bootstrap_clones_the_repository_the_batch_names(tmp_path):
    text = (RUNNER / "bootstrap.sh").read_text()
    (clone,) = re.findall(r"^clone_aklr\(\) \{.*\}$", text, re.M)
    done = subprocess.run(
        ["bash", "-euc", f'git() {{ echo "$@"; }}; {clone}; clone_aklr'],
        env={**os.environ, "B": str(tmp_path), "REPOSITORY": "someone/fork"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert "https://github.com/someone/fork.git" in done.stdout
