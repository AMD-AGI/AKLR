# SPDX-License-Identifier: MIT
"""Sweep outcomes and CI summaries without launching a GPU container."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from agentx import docker_launch, serving_config, sweep


class SweepCase:
    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.root = root
        self.monkeypatch = monkeypatch
        self.summary_path = self.root / "summary.md"
        monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(self.summary_path))
        target = {
            "run": {"completed": True, "points_expected": 2},
            "points": [
                {
                    "arm": "tp8",
                    "conc": conc,
                    "status": "ok",
                    "tput_per_gpu": 100,
                    "p90_full_response_intvty": 20,
                    "raw_data": {
                        "request_metrics": {
                            "throughput": {"per_gpu": {"total_tput_tps": 100}},
                            "latency": {"full_response_itl": {"p90": 0.05}},
                        }
                    },
                }
                for conc in (1, 2)
            ],
        }
        self.results = {**copy.deepcopy(target), "control": copy.deepcopy(target)}

    def launch(self, code=0, *, save=True):
        before = json.dumps(self.results)

        def run(args, _options):
            if save:
                (args.out / "results.json").write_text(before)
            return code

        self.monkeypatch.setattr(docker_launch, "run", run)
        result = sweep.main(["--serving", str(self.root / "serving.json"), "--out", str(self.root)])
        if save:
            assert (self.root / "results.json").read_text() == before
        return result, self.summary_path.read_text()


@pytest.fixture
def sweep_case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SweepCase:
    return SweepCase(tmp_path, monkeypatch)


def test_complete_sweep_reports_success(sweep_case):
    code, summary = sweep_case.launch()
    assert code == 0
    assert "AgentX sweep: Success" in summary
    assert "4/4 measurement points successful" in summary


def test_partial_sweep_counts_both_modes_and_preserves_errors(sweep_case):
    sweep_case.results["points"][0].update(status="failed", error="server failed before ready")
    code, summary = sweep_case.launch()
    assert code == 0
    assert "AgentX sweep: Partial success" in summary
    assert "3/4 measurement points successful" in summary
    assert "| enabled | 1 | 1 | 0 | 2 |" in summary
    assert "| disabled | 2 | 0 | 0 | 2 |" in summary


def test_failed_or_invalid_points_do_not_count_as_successful(sweep_case):
    for target in (sweep_case.results, sweep_case.results["control"]):
        target["points"][0]["status"] = "failed"
        target["points"][1]["tput_per_gpu"] = 0
    code, summary = sweep_case.launch()
    assert code == 1
    assert "AgentX sweep: Failed" in summary
    assert "0/4 measurement points successful" in summary


def test_missing_measurements_are_distinct_from_failed_points(sweep_case):
    sweep_case.results["run"]["completed"] = False
    sweep_case.results["points"] = []
    code, summary = sweep_case.launch()
    assert code == 0
    assert "AgentX sweep: Partial success" in summary
    assert "2/4 measurement points successful" in summary
    assert "| enabled | 0 | 0 | 2 | 2 |" in summary


@pytest.mark.parametrize("process_code", [1, 130, 137, 143])
def test_process_failure_and_cancellation_are_not_hidden_by_saved_points(sweep_case, process_code):
    sweep_case.results["points"].pop()
    sweep_case.results["run"]["completed"] = False
    code, summary = sweep_case.launch(process_code)
    assert code == process_code
    assert "AgentX sweep: Failed" in summary
    assert "AgentX sweep: Partial success" not in summary
    assert "3/4 measurement points successful" in summary
    assert "| enabled | 1 | 0 | 1 | 2 |" in summary
    assert "| disabled | 2 | 0 | 0 | 2 |" in summary
    assert f"Sweep process exited with status {process_code}" in summary


def test_process_failure_is_failed_even_when_all_points_succeeded(sweep_case):
    code, summary = sweep_case.launch(1)
    assert code == 1
    assert "AgentX sweep: Failed" in summary
    assert "AgentX sweep: Partial success" not in summary
    assert "4/4 measurement points successful" in summary
    assert "| enabled | 2 | 0 | 0 | 2 |" in summary
    assert "| disabled | 2 | 0 | 0 | 2 |" in summary


def test_missing_results_cannot_turn_a_process_exit_into_success(sweep_case):
    code, summary = sweep_case.launch(save=False)
    assert code == 1
    assert "No usable measurement results were saved" in summary


def test_duplicate_measurements_are_not_reported_as_successful(sweep_case):
    sweep_case.results["points"][1] = copy.deepcopy(sweep_case.results["points"][0])
    code, summary = sweep_case.launch()
    assert code == 1
    assert "No usable measurement results were saved" in summary


class DockerOutcomeCase:
    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.root = root
        self.monkeypatch = monkeypatch
        self.serving = {
            "schema": 4,
            "model": {"id": "fixture"},
            "target": {"id": "mi355x"},
            "framework": {"id": "sglang"},
            "image": {"run": "example.invalid/server@sha256:" + "a" * 64},
            "hardware": {"gpu_count": 8},
            "weights": {"repo": "example/model", "revision": "b" * 40},
            "source": {"kind": "inferencex", "repo": "example/source", "sha": "c" * 40},
            "client": {"repo": "example/source", "sha": "c" * 40},
            "grid_sha256": "d" * 64,
            "arms": {"tp8": {}},
            "points": [
                {
                    "arm": "tp8",
                    "conc": 1,
                    "client_env": {"FRAMEWORK": "sglang"},
                    "hashes": {"serve_spec_sha256": "e" * 64},
                }
            ],
        }
        serving_path = self.root / "serving.json"
        serving_path.write_text(
            json.dumps({**self.serving, "selection": serving_config.full_selection(self.serving)})
        )
        self.args = SimpleNamespace(
            out=self.root / "out",
            cache=None,
            work=None,
            serving=serving_path,
            run_id="fixture",
            hub=self.root,
            image=None,
        )

    def launch(self, *, completed):
        self.commands = []

        def command(_launcher, argv, **_kwargs):
            self.commands.append(argv)
            if argv[:3] == ["docker", "start", "--attach"]:
                current = json.loads((self.args.out / "results.json").read_text())
                for target in (current, current["control"]):
                    target["run"]["completed"] = completed
                    target["points"] = [
                        {"arm": "tp8", "conc": 1, "status": "failed", "error": "server startup failed"}
                    ]
                if not completed:
                    current["control"]["points"][0].update(
                        status="ok",
                        error=None,
                        tput_per_gpu=100,
                        p90_full_response_intvty=20,
                        raw_data={
                            "request_metrics": {
                                "throughput": {"per_gpu": {"total_tput_tps": 100}},
                                "latency": {"full_response_itl": {"p90": 0.05}},
                            }
                        },
                    )
                (self.args.out / "results.json").write_text(json.dumps(current))
                return 1, "container log tail"
            if "status" in argv:
                return 0, ""
            return 0, str(self.root / "git-metadata")

        self.monkeypatch.setattr(docker_launch.Launcher, "command", command)
        self.monkeypatch.setattr(
            docker_launch.Launcher, "image", lambda _launcher, _reference: ("sha256:fixture", {})
        )
        self.monkeypatch.setattr(docker_launch.Launcher, "cleanup", lambda _launcher, _name, _started: None)
        code = docker_launch.run(self.args, [])
        return code, json.loads((self.args.out / "results.json").read_text())


@pytest.fixture
def docker_case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DockerOutcomeCase:
    return DockerOutcomeCase(tmp_path, monkeypatch)


def test_all_failed_measurements_keep_completion_and_individual_errors(docker_case):
    code, results = docker_case.launch(completed=True)
    assert code == 1
    for target in (results, results["control"]):
        assert target["run"]["completed"]
        assert "error" not in target["run"]
        assert target["points"][0]["error"] == "server startup failed"
    assert "All measurement points failed" in (docker_case.args.out / "launcher.log").read_text()


def test_container_runs_bash_instead_of_the_image_entrypoint(docker_case):
    docker_case.launch(completed=True)
    create = next(argv for argv in docker_case.commands if argv[:2] == ["docker", "create"])
    assert create[create.index("--entrypoint") + 1] == "bash"
    image = create.index("sha256:fixture")
    assert create[image + 1 : image + 3] == ["-c", docker_launch.CONTAINER_COMMAND]
    assert (
        'scripts/install_aklr.sh /agentx/cache "$AGENTX_FRAMEWORK" "$AGENTX_AITER"'
        in docker_launch.CONTAINER_COMMAND
    )
    assert f"AGENTX_FRAMEWORK={docker_case.serving['framework']['id']}" in create
    # the image's own AITER unless the run's framework names stack.json's
    assert "AGENTX_AITER=image" in create


def test_container_failure_remains_failed_even_after_a_successful_point(docker_case):
    code, results = docker_case.launch(completed=False)
    assert code == 1
    assert not results["run"]["completed"]
    assert "Container exited with status 1" in results["run"]["error"]
    assert results["control"]["points"][0]["status"] == "ok"


def test_run_client_aborts_hung_client_when_server_exits(monkeypatch):
    import sys

    from perf_utils import server as srv

    dead_server = SimpleNamespace(poll=lambda: 134, returncode=134)
    with pytest.raises(RuntimeError, match="server exited with code 134"):
        srv.run_client(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            timeout=30,
            server=dead_server,
            health_url="http://127.0.0.1:1/health",
            health_poll_s=0.05,
        )


def test_run_client_aborts_hung_client_after_consecutive_health_failures(monkeypatch):
    import sys

    from perf_utils import server as srv

    alive_server = SimpleNamespace(poll=lambda: None, returncode=None)
    monkeypatch.setattr(srv, "http_ok", lambda _url, timeout=30.0: False)
    with pytest.raises(RuntimeError, match="failed 3 consecutive times"):
        srv.run_client(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            timeout=30,
            server=alive_server,
            health_url="http://127.0.0.1:1/health",
            health_poll_s=0.02,
            max_health_failures=3,
        )


def test_run_client_recovers_from_transient_health_failures(monkeypatch):
    import sys

    from perf_utils import server as srv

    alive_server = SimpleNamespace(poll=lambda: None, returncode=None)
    outcomes = iter([False, False, True, True, True, True])
    monkeypatch.setattr(srv, "http_ok", lambda _url, timeout=30.0: next(outcomes, True))
    code = srv.run_client(
        [sys.executable, "-c", "import time; time.sleep(0.15)"],
        timeout=30,
        server=alive_server,
        health_url="http://127.0.0.1:1/health",
        health_poll_s=0.03,
        max_health_failures=3,
    )
    assert code == 0
