"""Commands on the GPUs of a machine, with the real gpulock and commands that need no GPU."""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd"))

from scenarios.kernel.workers.kernel import gpu


@pytest.fixture
def run(monkeypatch, tmp_path):
    monkeypatch.setattr(gpu, "LOCKS", tmp_path / "gpus")
    # The GPUs of the machine that runs the tests may be busy.
    monkeypatch.setenv("GPULOCK_KFD", str(tmp_path / "none"))
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)

    def run(script, gpus=1, minutes=1, **env):
        with open(tmp_path / "output", "a") as output:
            return gpu.run_on_gpu(["bash", "-c", script], {**os.environ, **env}, minutes, output, gpus)

    return run


def test_more_commands_than_gpus_never_share_one(run, tmp_path):
    log = tmp_path / "log"
    hold = f'echo "start $HIP_VISIBLE_DEVICES" >> {log}; sleep 0.5; echo "end $HIP_VISIBLE_DEVICES" >> {log}'
    sizes = [1] * 10 + [4, 8]
    with ThreadPoolExecutor(len(sizes)) as pool:
        assert set(pool.map(lambda gpus: run(hold, gpus), sizes)) == {0}
    taken = set()
    for line in log.read_text().splitlines():
        event, devices = line.split()
        devices = set(devices.split(","))
        assert not taken & devices if event == "start" else devices <= taken
        taken = taken | devices if event == "start" else taken - devices
    assert not taken


def test_a_command_over_its_time_is_ended_and_an_exit_code_is_the_command_s(run):
    assert run("sleep 60", minutes=0.5 / 60) != 0
    assert run("exit 7") == 7


def test_the_devices_of_the_job_are_kept(run, monkeypatch, tmp_path):
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "4,5")
    script = f'echo "$ROCR_VISIBLE_DEVICES/$HIP_VISIBLE_DEVICES" > {tmp_path}/devices'
    assert run(script, HIP_VISIBLE_DEVICES="7") == 0
    assert (tmp_path / "devices").read_text() in ("4,5/0\n", "4,5/1\n")
