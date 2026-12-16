"""The workload .github/scripts/safe_gpu_job.py asks SaFE for: the CI workspace's as before, or one that waits in the
queue of SAFE_WORKSPACE, where people develop, as anyone there does."""

import importlib.util
import time
import types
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


def deployment_for(monkeypatch, **env):
    """The module, a deployment of a job whose environment is ENV and ``env`` (None: unset), and what it posted."""
    spec = importlib.util.spec_from_file_location("safe_gpu_job", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in (
        "SAFE_MEMORY",
        "SAFE_TIMEOUT_MINUTES",
        "SAFE_WORKSPACE_STORAGE",
        "SAFE_WORKSPACE",
        "PASS_ENV",
    ):
        monkeypatch.delenv(name, raising=False)
    for name, value in {**ENV, **env}.items():
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    posted = []
    deployment = module.Deployment.__new__(module.Deployment)
    deployment.name = "aklr-1-1-gpu"

    def api(method, suffix="", payload=None, allow=()):
        # SaFE answers the first GET with the workload, so create() does not wait
        return posted.append(payload) if method == "POST" else {"workloadId": deployment.name}

    deployment.api = api
    return module, deployment, posted


def payload_for(monkeypatch, **env):
    """The body create() posts, for a job whose environment is ENV and ``env``."""
    _, deployment, posted = deployment_for(monkeypatch, **env)
    deployment.create("true\n")
    (body,) = posted
    return body


def test_a_job_that_names_no_workspace_asks_the_ci_workspace_for_what_it_did(monkeypatch):
    body = payload_for(monkeypatch)
    assert body["workspaceId"] == "crusoe-hyperloom-cicd" and body["priority"] == 1
    assert body["lowUtilizationExempt"] is True and "pendingTimeout" not in body
    assert body["resources"] == [
        dict(replica=1, gpu="8", cpu="96", memory="512Gi", sharedMemory="64Gi", ephemeralStorage="300Gi")
    ]


def test_a_job_in_a_development_workspace_waits_in_its_queue_as_anyone_there_does(monkeypatch):
    body = payload_for(
        monkeypatch, SAFE_WORKSPACE="hl-dev", SAFE_PENDING_MINUTES="150", AKLR_GPU_PRIORITY=None
    )
    # the default priority, no exemption from the low-use stop, and SaFE gives up the wait after the job does
    assert body["workspaceId"] == "hl-dev" and body["priority"] == 0
    assert "lowUtilizationExempt" not in body and body["pendingTimeout"] == 155 * 60
    own = payload_for(monkeypatch)
    differ = {"workspaceId", "priority", "lowUtilizationExempt", "pendingTimeout"}
    assert {k: v for k, v in body.items() if k not in differ} == {
        k: v for k, v in own.items() if k not in differ
    }


@pytest.mark.parametrize("pending", [None, "soon"])
def test_a_job_in_a_development_workspace_names_the_minutes_it_waits(monkeypatch, pending):
    _, deployment, posted = deployment_for(monkeypatch, SAFE_WORKSPACE="hl-dev", SAFE_PENDING_MINUTES=pending)
    with pytest.raises(ValueError, match="SAFE_PENDING_MINUTES"):
        deployment.create("true\n")
    assert posted == []


def collected(monkeypatch, tmp_path, states, pending):
    """collect() of a job that waits ``pending`` minutes for a node, its workload answering each GET with the next of
    ``states``, the last one for good; the module's time moves only as it sleeps."""
    module, deployment, _ = deployment_for(monkeypatch)
    now = [1_000_000.0]
    monkeypatch.setattr(
        module,
        "time",
        types.SimpleNamespace(
            time=lambda: now[0], sleep=lambda s: now.__setitem__(0, now[0] + s), gmtime=time.gmtime
        ),
    )
    answers = iter(states)
    last = []

    def api(method, suffix="", payload=None, allow=()):
        last[:] = [next(answers, last[0] if last else None)]
        return last[0]

    deployment.api = api
    deployment.pending = pending
    return deployment.collect(tmp_path / "reports")


def test_a_pod_no_node_takes_in_the_minutes_the_job_names_is_given_up(monkeypatch, tmp_path):
    waiting = {"phase": "Pending", "message": "waiting for resources", "pods": []}
    with pytest.raises(
        RuntimeError, match="no node took the pod in 5 minutes: Pending waiting for resources"
    ) as raised:
        collected(monkeypatch, tmp_path, [waiting], 5)
    assert type(raised.value).__name__ == "NoGpu"


@pytest.mark.parametrize(
    ("pods", "pending"),
    [
        # on its node, waiting for the image: the hour for that stands, not the minutes for a node
        ([{"podId": "p", "hostIP": "10.0.0.1"}], 5),
        # a job in the CI workspace waits for a node as long as it takes
        ([], None),
    ],
)
def test_a_pod_is_not_given_up_on_its_node_or_by_a_job_that_names_no_minutes(
    monkeypatch, tmp_path, pods, pending
):
    waiting = {"phase": "Pending", "message": "", "pods": pods}
    with pytest.raises(RuntimeError, match="ended before the tests: Stopped") as raised:
        collected(monkeypatch, tmp_path, [waiting] * 100 + [{"phase": "Stopped"}], pending)
    assert type(raised.value).__name__ == "RuntimeError"


def test_why_no_gpu_ran_the_job_is_left_for_its_later_steps(monkeypatch, tmp_path, capsys):
    module, *_ = deployment_for(monkeypatch)
    code = module.report_no_gpu(module.NoGpu("no node took the pod in 150 minutes"), tmp_path / "gpu-reports")
    assert code == 1
    assert (tmp_path / "gpu-reports" / "NOT_RUN").read_text() == "no node took the pod in 150 minutes\n"
    assert "::warning::NOT_RUN, no node took the pod in 150 minutes" in capsys.readouterr().out
