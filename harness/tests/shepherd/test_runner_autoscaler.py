import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

SHEPHERD = Path(__file__).resolve().parents[2] / "automations/shepherd"
AUTOSCALER = SHEPHERD / "optimize-and-deliver-kernels/runner-autoscaler"


def test_a_pod_runs_one_runner_as_the_image_has_it_and_asks_github_for_nothing_but_the_runner():
    text = (AUTOSCALER / "run-runner.sh").read_text()
    assert subprocess.run(["sh", "-n", AUTOSCALER / "run-runner.sh"]).returncode == 0
    assert "pipefail" not in text and "[[" not in text
    assert "gh api" not in text and "api.github.com" not in text and "generate-jitconfig" not in text
    assert "docker" not in text and "env -i" not in text and "PATH=" not in text and "shared_nfs" not in text
    assert "sha256sum -c" in text and "tar --no-same-owner -xzf runner.tgz" in text
    assert "RUNNER_ALLOW_RUNASROOT=1 ACTIONS_RUNNER_INPUT_JITCONFIG=${REGISTRATION:?} exec ./run.sh" in text
    assert "--jitconfig" not in text


def test_one_runner_runs_with_the_registration_and_the_images_path(tmp_path):
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "run.sh").write_text(
        f'#!/bin/bash\n{{ echo "$RUNNER_ALLOW_RUNASROOT"; echo "$ACTIONS_RUNNER_INPUT_JITCONFIG"; echo "$PATH"; }} > {tmp_path}/seen\n'
    )
    (pack / "run.sh").chmod(0o755)
    subprocess.run(["tar", "-czf", tmp_path / "runner.tgz", "-C", pack, "."], check=True)
    tools = tmp_path / "bin"
    tools.mkdir()
    (tools / "curl").write_text(
        f'#!/bin/bash\nwhile [[ $1 != -o ]]; do shift; done\ncp {tmp_path}/runner.tgz "$2"\n'
    )
    (tools / "sha256sum").write_text("#!/bin/bash\ncat > /dev/null\n")
    for tool in tools.iterdir():
        tool.chmod(0o755)
    path = f"{tools}:/opt/venv/bin:{os.environ['PATH']}"
    script = "REGISTRATION='abc+/='\n" + (AUTOSCALER / "run-runner.sh").read_text()
    env = {**os.environ, "PATH": path, "TMPDIR": str(tmp_path)}
    done = subprocess.run(["sh", "-c", script], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    root, registration, seen = (tmp_path / "seen").read_text().split()
    assert (root, registration) == ("1", "abc+/=") and f"{tools}:/opt/venv/bin:" in seen


def test_the_runner_the_autoscaler_reads_is_whole_and_its_service_passes_no_credential_on_a_command_line():
    runner = json.loads((SHEPHERD / "gpu-runner.json").read_text())
    assert runner["url"].startswith("https://") and runner["workspaces"] and runner["kind"] == "PyTorchJob"
    for name in ("max_concurrent", "timeout_minutes"):
        assert isinstance(runner[name], int) and runner[name] >= 1, name
    for name in ("cpu", "memory", "sharedMemory", "ephemeralStorage"):
        assert isinstance(runner[name], str) and runner[name], name
    unit = (AUTOSCALER / "shepherd-runner-autoscaler.service").read_text()
    assert "-config %h/.shepherd/gpu-runner.json -stack %h/.shepherd/stack.json" in unit
    assert "EnvironmentFile=%h/.shepherd/runner-autoscaler.env" in unit
    assert "TOKEN" not in unit and "PRIVATE_KEY" not in unit and "SAFE_KEY" not in unit
    assert not (AUTOSCALER / "runner-autoscaler").exists()


@pytest.mark.skipif(shutil.which("go") is None, reason="needs Go")
def test_the_autoscalers_own_tests_pass():
    done = subprocess.run(["go", "test", "./..."], cwd=AUTOSCALER, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
