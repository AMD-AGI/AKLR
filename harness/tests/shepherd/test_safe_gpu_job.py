"""The workload .github/scripts/safe_gpu_job.py asks SaFE for: the whole node unless a job names fewer GPUs, in the
workspace of the jobs' own unless a job names others and one of them has the GPUs free."""

import base64
import importlib.util
import json
import time
import types
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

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


def deployment_for(monkeypatch, nodes=None, **env):
    """The module, a deployment of a job whose environment is ENV and ``env``, what it posted and which workspaces
    it asked the nodes of. ``nodes`` maps a workspace to the free GPUs of each of its nodes."""
    spec = importlib.util.spec_from_file_location("safe_gpu_job", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in (
        "SAFE_GPUS",
        "SAFE_MEMORY",
        "SAFE_TIMEOUT_MINUTES",
        "SAFE_WORKSPACE_STORAGE",
        "SAFE_WORKSPACES",
        "SAFE_FREE_WAIT_MINUTES",
        "SAFE_PENDING_MINUTES",
        "SAFE_QUEUE_IN",
        "PASS_ENV",
    ):
        monkeypatch.delenv(name, raising=False)
    for name, value in {**ENV, **env}.items():
        monkeypatch.setenv(name, value)
    posted, looked = [], []
    deployment = module.Deployment.__new__(module.Deployment)
    deployment.name = "aklr-1-1-gpu"

    def api(method, suffix="", payload=None, allow=(), url=None):
        if url == module.Deployment.NODES:
            workspace = parse_qs(urlsplit(suffix).query)["workspaceId"][0]
            looked.append(workspace)
            return {"items": [{"availResources": {"amd.com/gpu": free}} for free in nodes[workspace]]}
        # SaFE answers the first GET with the workload, so create() does not wait
        return posted.append(payload) if method == "POST" else {"workloadId": deployment.name}

    deployment.api = api
    return module, deployment, posted, looked


def payload_for(monkeypatch, nodes=None, **env):
    """The body create() posts, for a job whose environment is ENV and ``env``."""
    _, deployment, posted, _ = deployment_for(monkeypatch, nodes, **env)
    deployment.create("true\n")
    (body,) = posted
    return body


def clock(monkeypatch, module):
    """The module's own time, which moves only as the module sleeps, and a module that never stops is told so."""
    now, slept = [1_000_000.0], []

    def sleep(seconds):
        slept.append(seconds)
        assert len(slept) < 2000, "the module sleeps for ever"
        now[0] += seconds

    fake = types.SimpleNamespace(time=lambda: now[0], sleep=sleep, strftime=time.strftime, gmtime=time.gmtime)
    monkeypatch.setattr(module, "time", fake)
    return fake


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


def test_a_job_that_names_no_workspaces_goes_to_its_own_without_looking_and_is_let_off_the_low_use_stop(
    monkeypatch,
):
    _, deployment, posted, looked = deployment_for(monkeypatch, SAFE_GPUS="2")
    deployment.create("true\n")
    (body,) = posted
    assert body["workspaceId"] == "crusoe-hyperloom-cicd" and body["lowUtilizationExempt"] is True
    assert looked == []


def test_a_job_that_names_workspaces_goes_to_the_first_with_a_node_that_has_its_gpus_free(monkeypatch):
    nodes = {"hl-dev": [0, 1, 0], "turbo-dev": [0, 2], "third": [8]}
    body = payload_for(monkeypatch, nodes, SAFE_GPUS="2", SAFE_WORKSPACES="hl-dev,turbo-dev,third")
    assert body["workspaceId"] == "turbo-dev"
    # a workspace other than the jobs' own keeps its limits on low use: the job is not let off them
    assert "lowUtilizationExempt" not in body
    # nothing else of the workload changes with the workspace
    own = payload_for(monkeypatch, SAFE_GPUS="2")
    assert {
        k: v for k, v in body.items() if k not in {"workspaceId", "lowUtilizationExempt", "priority"}
    } == {k: v for k, v in own.items() if k not in {"workspaceId", "lowUtilizationExempt", "priority"}}
    # and where people develop it asks with the default priority of 0, not the CI's
    assert body["priority"] == 0 and own["priority"] == 1


def test_the_first_workspace_with_the_gpus_free_takes_the_job_and_the_others_are_not_asked(monkeypatch):
    module, deployment, posted, looked = deployment_for(
        monkeypatch, {"hl-dev": [2], "turbo-dev": [8]}, SAFE_GPUS="2", SAFE_WORKSPACES="hl-dev,turbo-dev"
    )
    deployment.create("true\n")
    assert posted[0]["workspaceId"] == "hl-dev" and looked == ["hl-dev"]


def test_a_workspace_that_the_job_may_use_and_has_no_nodes_is_not_one_with_gpus_free(monkeypatch):
    body = payload_for(
        monkeypatch, {"empty": [], "turbo-dev": [4]}, SAFE_GPUS="4", SAFE_WORKSPACES="empty,turbo-dev"
    )
    assert body["workspaceId"] == "turbo-dev"


def test_a_job_that_finds_no_node_with_its_gpus_free_asks_for_no_pod(monkeypatch):
    module, deployment, posted, looked = deployment_for(
        monkeypatch, {"hl-dev": [0, 1], "turbo-dev": [1]}, SAFE_GPUS="2", SAFE_WORKSPACES="hl-dev,turbo-dev"
    )
    clock(monkeypatch, module)
    with pytest.raises(
        module.NoGpu, match=r"no node of hl-dev, turbo-dev has 2 GPUs free .*hl-dev 1, turbo-dev 1"
    ):
        deployment.create("true\n")
    assert posted == [] and looked == ["hl-dev", "turbo-dev"]


def test_a_job_that_may_wait_looks_again_every_two_minutes_and_takes_what_has_come_free(monkeypatch):
    nodes = {"hl-dev": [0]}
    module, deployment, posted, looked = deployment_for(
        monkeypatch, nodes, SAFE_GPUS="2", SAFE_WORKSPACES="hl-dev", SAFE_FREE_WAIT_MINUTES="10"
    )
    fake = clock(monkeypatch, module)
    sleeps = []
    sleep = fake.sleep
    fake.sleep = lambda seconds: (sleeps.append(seconds), sleep(seconds), nodes.update({"hl-dev": [0, 2]}))
    deployment.create("true\n")
    assert posted[0]["workspaceId"] == "hl-dev" and looked == ["hl-dev", "hl-dev"] and sleeps == [120]


def test_a_job_that_may_wait_gives_up_after_its_minutes(monkeypatch):
    module, deployment, posted, looked = deployment_for(
        monkeypatch, {"hl-dev": [0]}, SAFE_GPUS="2", SAFE_WORKSPACES="hl-dev", SAFE_FREE_WAIT_MINUTES="5"
    )
    clock(monkeypatch, module)
    with pytest.raises(module.NoGpu):
        deployment.create("true\n")
    # at 0, 2 and 4 minutes it looked and slept; at 6 it looked and gave up
    assert posted == [] and len(looked) == 4


def test_a_job_that_names_a_workspace_to_queue_in_asks_for_the_pod_there_when_no_node_has_its_gpus_free(
    monkeypatch,
):
    module, deployment, posted, looked = deployment_for(
        monkeypatch,
        {"hl-dev": [0, 0], "turbo-dev": [0]},
        SAFE_GPUS="8",
        SAFE_WORKSPACES="hl-dev,turbo-dev",
        SAFE_QUEUE_IN="hl-dev",
        SAFE_FREE_WAIT_MINUTES="0",
        SAFE_PENDING_MINUTES="150",
    )
    clock(monkeypatch, module)
    deployment.create("true\n")
    (body,) = posted
    assert body["workspaceId"] == "hl-dev" and looked == ["hl-dev", "turbo-dev"]
    # the pod asks as anyone there does: the default priority, no exemption from the low-use stop; SaFE too stops
    # it, five minutes after the job gives up, when nobody deletes it
    assert body["priority"] == 0 and "lowUtilizationExempt" not in body
    assert body["pendingTimeout"] == 155 * 60
    (resources,) = body["resources"]
    assert resources["gpu"] == "8"


def test_the_line_that_names_a_workload_in_a_development_workspace_says_the_default_priority(
    monkeypatch, capsys
):
    _, deployment, posted, _ = deployment_for(
        monkeypatch, {"hl-dev": [8]}, SAFE_GPUS="8", SAFE_WORKSPACES="hl-dev"
    )
    deployment.create("true\n")
    assert posted[0]["priority"] == 0
    assert " at default priority" in capsys.readouterr().out
    # the CI workspace's own job still says the priority of the job
    _, deployment, posted, _ = deployment_for(monkeypatch, SAFE_GPUS="8")
    capsys.readouterr()
    deployment.create("true\n")
    assert posted[0]["priority"] == 1 and " at medium priority" in capsys.readouterr().out


def test_a_workspace_with_the_gpus_free_takes_the_job_before_the_one_it_queues_in(monkeypatch):
    body = payload_for(
        monkeypatch,
        {"hl-dev": [0], "turbo-dev": [8]},
        SAFE_GPUS="8",
        SAFE_WORKSPACES="hl-dev,turbo-dev",
        SAFE_QUEUE_IN="hl-dev",
    )
    assert body["workspaceId"] == "turbo-dev"


def test_a_job_without_a_workspace_to_queue_in_still_gives_up_and_a_pod_asks_for_no_pending_timeout(
    monkeypatch,
):
    module, deployment, posted, _ = deployment_for(
        monkeypatch, {"hl-dev": [0]}, SAFE_GPUS="8", SAFE_WORKSPACES="hl-dev"
    )
    clock(monkeypatch, module)
    with pytest.raises(module.NoGpu):
        deployment.create("true\n")
    assert posted == []
    assert "pendingTimeout" not in payload_for(monkeypatch)


@pytest.mark.parametrize(
    "env",
    [
        {"SAFE_WORKSPACES": "hl-dev", "SAFE_QUEUE_IN": "turbo-dev"},
        {"SAFE_WORKSPACES": "hl-dev", "SAFE_QUEUE_IN": "hl-dev,turbo-dev"},
        {"SAFE_QUEUE_IN": "hl-dev"},
    ],
)
def test_a_workspace_to_queue_in_that_the_job_may_not_use_is_refused(monkeypatch, env):
    with pytest.raises(ValueError, match="SAFE_QUEUE_IN"):
        payload_for(monkeypatch, {"hl-dev": [0]}, **env)


@pytest.mark.parametrize(
    ("workspaces", "wait"), [("", "0"), (",", "0"), ("hl-dev", "x"), ("hl-dev", "-1"), ("hl-dev", "1.5")]
)
def test_workspaces_and_minutes_that_are_none_are_refused(monkeypatch, workspaces, wait):
    with pytest.raises(ValueError, match="SAFE_WORKSPACES"):
        payload_for(monkeypatch, {"hl-dev": [8]}, SAFE_WORKSPACES=workspaces, SAFE_FREE_WAIT_MINUTES=wait)


def collected(monkeypatch, tmp_path, states, **env):
    """collect() of a job whose workload answers each GET with the next of ``states``, the last one for good."""
    module, deployment, _, _ = deployment_for(monkeypatch, **env)
    clock(monkeypatch, module)
    answers = iter(states)
    last = []

    def api(method, suffix="", payload=None, allow=(), url=None):
        last[:] = [next(answers, last[0] if last else None)]
        return last[0]

    deployment.api = api
    return deployment.collect(tmp_path / "reports")


def test_a_pod_no_node_takes_in_the_minutes_the_job_names_is_given_up(monkeypatch, tmp_path):
    waiting = {"phase": "Pending", "message": "waiting for resources", "pods": []}
    with pytest.raises(
        RuntimeError, match="no node took the pod in 5 minutes: Pending waiting for resources"
    ) as raised:
        collected(monkeypatch, tmp_path, [waiting], SAFE_PENDING_MINUTES="5")
    assert type(raised.value).__name__ == "NoGpu"


def test_a_pod_on_its_node_is_not_given_up_for_the_minutes_the_job_names(monkeypatch, tmp_path):
    # on its node, waiting for the image: the job's own hour for that stands, not the minutes for a node
    scheduled = {"phase": "Pending", "message": "", "pods": [{"podId": "p", "hostIP": "10.0.0.1"}]}
    gone = {"phase": "Stopped"}
    with pytest.raises(RuntimeError, match="ended before the tests: Stopped") as raised:
        collected(monkeypatch, tmp_path, [scheduled] * 100 + [gone], SAFE_PENDING_MINUTES="5")
    assert type(raised.value).__name__ == "RuntimeError"


def test_a_job_that_names_no_minutes_for_a_node_waits_for_one(monkeypatch, tmp_path):
    waiting = {"phase": "Pending", "message": "", "pods": []}
    gone = {"phase": "Stopped"}
    with pytest.raises(RuntimeError, match="ended before the tests: Stopped") as raised:
        collected(monkeypatch, tmp_path, [waiting] * 1000 + [gone])
    assert type(raised.value).__name__ == "RuntimeError"


def test_a_number_of_minutes_for_a_node_that_is_none_is_refused(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="SAFE_PENDING_MINUTES"):
        collected(monkeypatch, tmp_path, [{"phase": "Pending", "pods": []}], SAFE_PENDING_MINUTES="soon")


def test_why_no_gpu_ran_the_job_is_left_for_its_later_steps(monkeypatch, tmp_path, capsys):
    module, *_ = deployment_for(monkeypatch)
    code = module.report_no_gpu(module.NoGpu("no node of a has 2 GPUs free"), tmp_path / "gpu-reports")
    assert code == 75
    assert (tmp_path / "gpu-reports" / "NOT_RUN").read_text() == "no node of a has 2 GPUs free\n"
    assert "::warning::NOT_RUN, no node of a has 2 GPUs free" in capsys.readouterr().out


def test_a_workspace_whose_nodes_come_back_as_null_has_no_gpus_free(monkeypatch):
    module, deployment, posted, _ = deployment_for(
        monkeypatch, {"turbo-dev": [2]}, SAFE_GPUS="2", SAFE_WORKSPACES="hl-dev,turbo-dev"
    )
    original = deployment.api

    def api(method, suffix="", payload=None, allow=(), url=None):
        # SaFE answers 200 with items null for a workspace the key may not read: nothing free there, not an error
        if url == module.Deployment.NODES and "hl-dev" in suffix:
            return {"items": None}
        return original(method, suffix, payload, allow, url)

    deployment.api = api
    deployment.create("true\n")
    assert posted[0]["workspaceId"] == "turbo-dev"


def probe_of(monkeypatch, answers, **env):
    """The lines probe() prints for a runner whose key SaFE answers with ``answers``, (what, workspace) to a body or
    to the code of a refusal, and what the probe posted."""
    module, deployment, posted, _ = deployment_for(monkeypatch, **env)

    def api(method, suffix="", payload=None, allow=(), url=None):
        assert (
            method == "GET"
            and payload is None
            and url in {None, module.Deployment.NODES, module.Deployment.WORKSPACES}
        )
        if url == module.Deployment.NODES:
            key = ("nodes", parse_qs(urlsplit(suffix).query)["workspaceId"][0])
        elif url is None:
            key = ("workloads", parse_qs(urlsplit(suffix).query)["workspaceId"][0])
            answers.setdefault(key, {"items": []})
        else:
            key = ("workspace", suffix.lstrip("/"))
        if isinstance(answers[key], int):
            raise HTTPError(url, answers[key], f"Forbidden from GET {suffix}: no", {}, None)
        return answers[key]

    deployment.api = api
    return deployment.probe(), posted


def test_a_probe_prints_what_the_key_sees_of_each_workspace_and_submits_nothing(monkeypatch, capsys):
    quota = {"phase": "Running", "totalQuota": {"amd.com/gpu": 144}, "availQuota": {"amd.com/gpu": 96}}
    nodes = [{"availResources": {"amd.com/gpu": 0}}, {"availResources": {"amd.com/gpu": 3}}]
    lines, posted = probe_of(
        monkeypatch,
        {
            ("nodes", "hl-dev"): {"items": nodes},
            ("workspace", "hl-dev"): quota,
            ("nodes", "turbo-dev"): {"items": None},
            ("workspace", "turbo-dev"): 403,
            ("nodes", "crusoe-hyperloom-cicd"): {"items": []},
            ("workspace", "crusoe-hyperloom-cicd"): quota,
        },
        SAFE_WORKSPACES="hl-dev,turbo-dev",
    )
    fields = "fields ['availQuota', 'phase', 'totalQuota']"
    none = "by (phase, GPUs, replicas) []"
    assert lines == [
        "hl-dev nodes: HTTP 200, 2 nodes, free GPUs per node [0, 3]",
        "hl-dev workspace: HTTP 200, Running, GPUs 96 free of 144 by its quota",
        f"hl-dev workspace settings: no field names preempt or queue; {fields}",
        "hl-dev workspace values: {}",
        f"hl-dev workloads: HTTP 200, 0 in all, {none}",
        "turbo-dev nodes: HTTP 200, 0 nodes, free GPUs per node []",
        "turbo-dev workspace: HTTP 403 Forbidden from GET /turbo-dev: no",
        f"turbo-dev workloads: HTTP 200, 0 in all, {none}",
        "crusoe-hyperloom-cicd nodes: HTTP 200, 0 nodes, free GPUs per node []",
        "crusoe-hyperloom-cicd workspace: HTTP 200, Running, GPUs 96 free of 144 by its quota",
        f"crusoe-hyperloom-cicd workspace settings: no field names preempt or queue; {fields}",
        "crusoe-hyperloom-cicd workspace values: {}",
        f"crusoe-hyperloom-cicd workloads: HTTP 200, 0 in all, {none}",
    ]
    assert capsys.readouterr().out.splitlines() == lines and posted == []


def test_a_probe_writes_the_lines_to_the_step_summary(monkeypatch, tmp_path):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    probe_of(
        monkeypatch,
        {("nodes", "crusoe-hyperloom-cicd"): {"items": []}, ("workspace", "crusoe-hyperloom-cicd"): 401},
    )
    assert "crusoe-hyperloom-cicd workspace: HTTP 401" in summary.read_text()


def test_a_probe_prints_the_fields_of_a_workspace_that_name_preemption_or_a_queue(monkeypatch):
    workspace = {
        "phase": "Running",
        "enablePreempt": True,
        "spec": {"queuePolicy": "fifo", "flavorId": "mi355"},
        "totalQuota": {"amd.com/gpu": 8},
        "availQuota": {"amd.com/gpu": 2},
    }
    lines, _ = probe_of(
        monkeypatch,
        {
            ("nodes", "crusoe-hyperloom-cicd"): {"items": []},
            ("workspace", "crusoe-hyperloom-cicd"): workspace,
        },
    )
    assert (
        "crusoe-hyperloom-cicd workspace settings: {'enablePreempt': True, 'spec.queuePolicy': 'fifo'};"
        " fields ['availQuota', 'enablePreempt', 'phase', 'spec', 'totalQuota']"
    ) in lines


def test_a_probe_prints_the_sizes_of_the_workloads_of_a_workspace_and_a_few_of_its_fields(monkeypatch):
    workspace = {
        "phase": "Running",
        "accessPolicy": {"mode": "node"},
        "flavorId": "mi355",
        "managers": ["somebody"],
        "totalQuota": {"amd.com/gpu": 8},
        "availQuota": {"amd.com/gpu": 2},
    }
    workloads = {
        "items": [
            {"phase": "Running", "resources": [{"gpu": "8", "replica": 1}], "userName": "somebody"},
            {"phase": "Running", "resources": [{"gpu": "8", "replica": 1}]},
            {"phase": "Pending", "resources": [{"gpu": "2", "replica": 1}]},
            {"phase": "Running", "resources": None},
        ]
    }
    lines, _ = probe_of(
        monkeypatch,
        {
            ("nodes", "crusoe-hyperloom-cicd"): {"items": []},
            ("workspace", "crusoe-hyperloom-cicd"): workspace,
            ("workloads", "crusoe-hyperloom-cicd"): workloads,
        },
    )
    text = "\n".join(lines)
    assert "workspace values: {'accessPolicy': \"{'mode': 'node'}\", 'flavorId': 'mi355'}" in text
    assert "somebody" not in text
    assert (
        "workloads: HTTP 200, 4 in all, by (phase, GPUs, replicas) "
        "[(('Pending', '2', 1), 1), (('Running', '8', 1), 2), (('Running', None, None), 1)]"
    ) in text
