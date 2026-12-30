import http.server
import json
import os
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd"))

from common.worker.result import Outcome, Result
from scenarios.kernel.workers.kernel import checkpoint, simulation
from scenarios.kernel.workers.kernel import worker as kernel_worker
from scenarios.kernel.workers.kernel.model_proxy import create_model_proxy
from scenarios.kernel.workers.kernel.target import KernelTarget


def run_worker(monkeypatch, tmp_path, targets):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GROUP_TARGETS", json.dumps(targets))
    for name in ("ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
        monkeypatch.delenv(name, raising=False)
    code = kernel_worker.KernelWorker().main(["run"])
    return code, {path.stem: json.loads(path.read_text()) for path in Path("results").glob("*.json")}


def test_targets_are_judged_together_and_one_failure_leaves_the_others(monkeypatch, tmp_path):
    def simulate(target):
        if target.simulate == "failure":
            raise RuntimeError("the GPU is gone")
        return Result(target=target, outcome=Outcome.SUCCESS, reason="done")

    monkeypatch.setattr(kernel_worker, "simulate", simulate)
    targets = [
        {"id": "a", "ranks": 2, "simulate": "success"},
        {"id": "b", "simulate": "failure"},
        {"id": "c", "ranks": 4, "simulate": "success"},
    ]
    code, results = run_worker(monkeypatch, tmp_path, targets)
    assert code == 1
    assert results["a"]["outcome"] == results["c"]["outcome"] == "success"
    assert results["b"]["outcome"] == "failure" and results["b"]["reason"] == "the GPU is gone"


def test_a_target_without_the_agents_files_fails_with_the_reason(monkeypatch, tmp_path):
    code, results = run_worker(monkeypatch, tmp_path, [{"id": "a", "schema": "gemm"}])
    assert code == 1 and "left nothing" in results["a"]["reason"]


def test_a_measurement_needs_no_agent(monkeypatch, tmp_path):
    def measure(target):
        return Result(target=target, outcome=Outcome.SUCCESS, reason=target.measure[0])

    monkeypatch.setattr(kernel_worker, "measure_kernels", measure)
    code, results = run_worker(monkeypatch, tmp_path, [{"id": "a", "measure": ["aklr/plugins/a.json"]}])
    assert code == 0 and results["a"]["reason"] == "aklr/plugins/a.json"


@pytest.mark.parametrize(
    "name, value",
    [("ROCR_VISIBLE_DEVICES", "0"), ("CUDA_VISIBLE_DEVICES", "0"), ("GPU_DEVICE_ORDINAL", "0")],
)
def test_a_device_selection_that_conflicts_is_refused(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        kernel_worker.check_device_variables([KernelTarget(id="a", simulate="success", ranks=2)])


@pytest.mark.parametrize("ending", ["success", "unmet", "failure", "interrupted"])
def test_a_simulated_target_ends_as_it_asks(monkeypatch, tmp_path, ending):
    monkeypatch.setattr(simulation, "run_on_gpu", lambda *_, **__: 0)
    monkeypatch.setattr(simulation, "RESULTS_DIRECTORY", tmp_path / "results")
    monkeypatch.setenv("SHEPHERD_RESULTS", str(tmp_path / "results"))
    target = KernelTarget(id="a", simulate=ending)
    assert simulation.simulate(target).outcome == ending
    # A later run finds the checkpoint of an interrupted one.
    assert simulation.simulate(target).outcome == ("success" if ending == "interrupted" else ending)


def test_a_checkpoint_outside_a_worker_job_does_nothing(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for name in ("SHEPHERD_RESULTS", "SHEPHERD_EARLIER_CHECKPOINTS"):
        monkeypatch.delenv(name, raising=False)
    checkpoint.write_checkpoint("a", {"round": 3})
    assert checkpoint.read_checkpoint("a") is None
    assert list(tmp_path.iterdir()) == []


BODY = b'{"model": "opus"}'


def test_the_proxy_replaces_the_callers_key_and_passes_the_answer_through():
    received = {}

    class Upstream(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            received.update(path=self.path, body=body, headers=dict(self.headers))
            self.send_response(429)
            self.send_header("retry-after", "7")
            self.end_headers()
            self.wfile.write(b"data: one\n\n")

        def log_message(self, *arguments):
            pass

    upstream = http.server.HTTPServer(("127.0.0.1", 0), Upstream)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    proxy = create_model_proxy(f"http://127.0.0.1:{upstream.server_port}/Anthropic", "secret", "opus")
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{proxy.server_port}"
    request = urllib.request.Request(
        f"{url}/v1/messages?beta=true", BODY, {"X-Api-Key": "none", "anthropic-version": "1"}
    )
    with pytest.raises(urllib.error.HTTPError) as answer:
        urllib.request.urlopen(request)
    assert (answer.value.code, answer.value.headers["retry-after"]) == (429, "7")
    assert answer.value.read() == b"data: one\n\n"
    headers = {name.lower(): value for name, value in received["headers"].items()}
    assert received["path"] == "/Anthropic/v1/messages?beta=true" and received["body"] == BODY
    assert headers["x-api-key"] == headers["ocp-apim-subscription-key"] == "secret"
    assert headers["anthropic-version"] == "1"
    received.clear()
    for path, body in (("/v1/files", BODY), ("/v1/messages", b'{"model": "other"}'), ("/v1/messages", b"[")):
        with pytest.raises(urllib.error.HTTPError, match="403"):
            urllib.request.urlopen(f"{url}{path}", body)
    assert not received
    proxy.shutdown()
    upstream.shutdown()


WORKFLOWS = Path(__file__).resolve().parents[2] / "automations/shepherd/workflows"


def test_the_agents_never_get_the_model_s_key():
    workflow = yaml.safe_load((WORKFLOWS / "optimize-kernels.md").read_text().split("---\n")[1])
    assert workflow["engine"]["env"]["ANTHROPIC_API_KEY"] == "none"
    assert workflow["permissions"] == {"contents": "read"}
    holders = [step["name"] for step in workflow["steps"] if "secrets." in json.dumps(step)]
    assert holders == ["Start the proxy that holds the model's key"]


def test_docker_is_there_before_gh_aw_starts_a_container():
    repository = Path(__file__).resolve().parents[3]
    lock = yaml.safe_load((repository / ".github/workflows/optimize-kernels.lock.yml").read_text())
    names = [step.get("name") for step in lock["jobs"]["agent"]["steps"]]
    assert names.index("Install the Docker CLI") < names.index("Download container images")


def test_the_job_that_judges_has_no_secrets_and_reads_what_the_agents_uploaded():
    jobs = yaml.safe_load((WORKFLOWS / "kernel-worker.yml").read_text())["jobs"]
    assert "secrets." not in json.dumps(jobs["worker"]) and "environment" not in jobs["worker"]
    assert jobs["worker"]["needs"] == ["plan", "optimize"]
    upload = yaml.safe_load((WORKFLOWS / "optimize-kernels.md").read_text().split("---\n")[1])["post-steps"][
        -1
    ]
    (download,) = [
        step for step in jobs["worker"]["steps"] if step.get("with", {}).get("path") == "optimized"
    ]
    assert upload["with"]["name"].replace("inputs", "matrix") == download["with"]["name"]


@pytest.mark.parametrize("targets, machines", [([{"schema": "a", "simulate": None}], 1), ([{"schema": "", "simulate": None}], 0),
                                               ([{"schema": "", "simulate": "success"}], 0)])  # fmt: skip
def test_only_machines_with_kernels_to_write_get_an_agent(tmp_path, targets, machines):
    steps = yaml.safe_load((WORKFLOWS / "kernel-worker.yml").read_text())["jobs"]["plan"]["steps"]
    (step,) = [step for step in steps if step.get("id") == "agents"]
    matrix = json.dumps({"include": [{"group": 0, "targets": targets}]})
    environment = {**os.environ, "MATRIX": matrix, "GITHUB_OUTPUT": str(tmp_path / "output")}
    subprocess.run(["bash", "-e", "-c", step["run"]], env=environment, check=True)
    output = (tmp_path / "output").read_text().strip().removeprefix("matrix=")
    assert len(json.loads(output)["include"]) == machines
    # The condition of the job compares with exactly this text.
    assert machines or output == '{"include":[]}'
