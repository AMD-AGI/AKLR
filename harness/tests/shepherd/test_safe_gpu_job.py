"""The workload .github/scripts/safe_gpu_job.py asks SaFE for: the whole node unless a job names fewer GPUs."""

import base64
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / ".github/scripts/safe_gpu_job.py"

ENV = {
    "GITHUB_RUN_ID": "1",
    "GITHUB_RUN_ATTEMPT": "1",
    "GITHUB_JOB": "gpu",
    "GITHUB_SERVER_URL": "https://github.com",
    "GITHUB_REPOSITORY": "o/r",
    "GITHUB_SHA": "0" * 40,
    "IMAGE": "img@sha256:" + "0" * 64,
    "AKLR_GPU_PRIORITY": "medium",
    "TIMEOUT_MINUTES": "150",
}


def payload_for(monkeypatch, **env):
    """The body create() posts, for a job whose environment is ENV and ``env``."""
    spec = importlib.util.spec_from_file_location("safe_gpu_job", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("SAFE_GPUS", "SAFE_MEMORY", "SAFE_TIMEOUT_MINUTES", "SAFE_WORKSPACE_STORAGE", "PASS_ENV"):
        monkeypatch.delenv(name, raising=False)
    for name, value in {**ENV, **env}.items():
        monkeypatch.setenv(name, value)
    posted = []
    deployment = module.Deployment.__new__(module.Deployment)
    deployment.name = "aklr-1-1-gpu"
    # SaFE answers the first GET with the workload, so create() does not wait
    deployment.api = lambda method, suffix="", payload=None, allow=(): (
        posted.append(payload) if method == "POST" else {"workloadId": deployment.name}
    )
    deployment.create("true\n")
    (body,) = posted
    return body


def test_a_job_that_names_no_gpus_asks_for_the_whole_node(monkeypatch):
    (resources,) = payload_for(monkeypatch)["resources"]
    assert resources == dict(
        replica=1, gpu="8", cpu="96", memory="512Gi", sharedMemory="64Gi", ephemeralStorage="300Gi"
    )


def test_a_job_that_names_its_memory_keeps_it_on_the_whole_node(monkeypatch):
    (resources,) = payload_for(monkeypatch, SAFE_MEMORY="1900Gi")["resources"]
    assert resources["gpu"] == "8" and resources["cpu"] == "96" and resources["memory"] == "1900Gi"


@pytest.mark.parametrize(
    ("gpus", "cpu", "memory", "shared"),
    [("1", "12", "64Gi", "8Gi"), ("2", "24", "128Gi", "16Gi"), ("4", "48", "256Gi", "32Gi")],
)
def test_a_job_that_names_fewer_gpus_asks_for_their_share_of_the_node(monkeypatch, gpus, cpu, memory, shared):
    body = payload_for(monkeypatch, SAFE_GPUS=gpus)
    (resources,) = body["resources"]
    assert resources == dict(
        replica=1, gpu=gpus, cpu=cpu, memory=memory, sharedMemory=shared, ephemeralStorage="300Gi"
    )
    # nothing else of the workload changes with the GPUs
    whole = payload_for(monkeypatch)
    assert {k: v for k, v in body.items() if k != "resources"} == {
        k: v for k, v in whole.items() if k != "resources"
    }


def test_a_job_that_names_fewer_gpus_and_its_memory_keeps_the_memory(monkeypatch):
    (resources,) = payload_for(monkeypatch, SAFE_GPUS="2", SAFE_MEMORY="300Gi")["resources"]
    assert resources["gpu"] == "2" and resources["memory"] == "300Gi" and resources["cpu"] == "24"


@pytest.mark.parametrize("gpus", ["0", "9", "16", "two", "", "2.5", "-1"])
def test_a_number_of_gpus_outside_one_to_eight_is_refused(monkeypatch, gpus):
    with pytest.raises(ValueError, match="SAFE_GPUS"):
        payload_for(monkeypatch, SAFE_GPUS=gpus)


def test_the_script_the_pod_runs_is_the_one_handed_in(monkeypatch):
    body = payload_for(monkeypatch, SAFE_GPUS="2")
    assert base64.b64decode(body["env"]["AKLR_SCRIPT"]) == b"true\n"
    assert json.loads(json.dumps(body))["env"]["TIMEOUT_MINUTES"] == "150"
