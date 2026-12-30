"""No round of Shepherd ends with a hotspot that was forgotten."""

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd"))

from common.request import evidence
from scenarios.inference import hotspot_status
from scenarios.inference.hotspot_status import find_handled_hotspots, save_status

START = datetime(2026, 12, 26, tzinfo=timezone.utc)
KERNEL = {"id": "k", "hotspot": "gate"}
INTERFACE = {"id": "plugin-gate", "hotspot": {"id": "gate", "call_site": "a.py:1 f"}}


def worker_run(id, target, ended_after=None, state="success"):
    """A Worker run that ended some minutes after the round started, or still runs, and how its target ended."""
    ended_at = START + timedelta(minutes=ended_after or 0)
    is_finished = ended_after is not None
    return SimpleNamespace(id=id, targets=[target], is_finished=is_finished, ended_at=ended_at, state=state)


@pytest.fixture(autouse=True)
def results(monkeypatch):
    """Each run's result, without GitHub."""

    def read_run(run):
        return [SimpleNamespace(id=target["id"], state=run.state) for target in run.targets], None

    monkeypatch.setattr(hotspot_status, "read_run", read_run)


@pytest.mark.parametrize(
    "runs, handled",
    [
        ([], None),
        ([worker_run(1, INTERFACE)], "run 1 is running"),
        # Its interface alone makes no hotspot faster.
        ([worker_run(1, INTERFACE, -5)], None),
        # The round could not know of its end, and the next one will.
        ([worker_run(1, INTERFACE, 5)], "run 1 is running"),
        ([worker_run(1, INTERFACE, -5), worker_run(2, KERNEL, -4)], "run 2 ended as success"),
        # A later interface does not undo the kernel.
        ([worker_run(1, KERNEL, -5), worker_run(2, INTERFACE, -4)], "run 1 ended as success"),
        ([worker_run(1, KERNEL, -5, "unmet")], "run 1 ended as unmet"),
        # Without a verdict on the kernel the work has to go on, although the run itself may be a success.
        ([worker_run(1, KERNEL, -5, "interrupted")], None),
        ([worker_run(1, KERNEL, -5, "failure")], None),
        ([worker_run(1, KERNEL, -5, "interrupted"), worker_run(2, KERNEL, -4)], "run 2 ended as success"),
        ([worker_run(1, KERNEL), worker_run(2, KERNEL, -4, "interrupted")], "run 1 is running"),
        # A kernel for no hotspot, as in a kernel request.
        ([worker_run(1, {"id": "k"})], None),
    ],
)
def test_a_hotspot_is_handled_by_a_kernel_run_or_a_running_interface_run(runs, handled):
    assert find_handled_hotspots(runs, START).get("gate") == handled


def check(directory, *arguments, diagnosed=("gate", "norm"), handled=(), deferred=()):
    status = directory / "status.json"
    saved = {
        "diagnosed": diagnosed,
        "handled": dict.fromkeys(handled, "run 1"),
        "deferred": dict.fromkeys(deferred, "waits"),
    }
    status.write_text(json.dumps(saved))
    handoff = str(directory / "handoff")
    hotspot_status.main(["check", "--status", str(status), "--handoff", handoff, *arguments])


def write_handoff(directory, name, content):
    (directory / "handoff").mkdir(exist_ok=True)
    (directory / "handoff" / name).write_text(json.dumps(content))


def test_every_hotspot_is_handled_dispatched_or_deferred_with_a_reason(tmp_path):
    with pytest.raises(SystemExit, match="gate, norm$"):
        check(tmp_path)
    check(tmp_path, "--targets", json.dumps([INTERFACE]), handled=["norm"])
    # An empty reason is none.
    write_handoff(tmp_path, "deferred_hotspots.json", {"gate": " ", "norm": "below the noise"})
    with pytest.raises(SystemExit, match=": gate$"):
        check(tmp_path)


def test_a_round_that_only_waits_need_not_repeat_the_reasons(tmp_path):
    """Round 52267867353 of issue 193 was refused for that, with six kernel runs at work."""
    check(tmp_path, handled=["norm"], deferred=["gate"])
    with pytest.raises(SystemExit, match=": gate$"):
        check(tmp_path, "--targets", json.dumps([{"id": "n", "hotspot": "norm"}]), deferred=["gate"])
    write_handoff(tmp_path, "hotspots.json", {"hotspots": [{"id": "gate"}]})
    with pytest.raises(SystemExit, match=": gate$"):
        check(tmp_path, deferred=["gate"])


def test_the_diagnosis_of_this_round_replaces_the_one_before(tmp_path):
    write_handoff(tmp_path, "hotspots.json", {"hotspots": [{"id": "router"}]})
    with pytest.raises(SystemExit, match=": router$"):
        check(tmp_path)


def test_a_request_without_a_diagnosis_forgets_nothing(tmp_path):
    check(tmp_path, diagnosed=())


@pytest.mark.parametrize(
    "issue, runs, diagnosed, deferred",
    [
        (7, [worker_run(1, {"id": "k"})], ["gate"], {"gate": "x"}),
        # What the hotspot waited for has ended.
        (7, [worker_run(1, {"id": "k"}, -5)], ["gate"], {}),
        (8, [], [], {}),
    ],
)
def test_the_newest_diagnosis_and_reasons_of_the_request_count(
    monkeypatch, tmp_path, issue, runs, diagnosed, deferred
):
    handoffs = {
        9: {"handoff/hotspots.json": {"hotspots": [{"id": "old"}]}},
        10: {
            "handoff/hotspots.json": {"hotspots": [{"id": "gate"}]},
            "handoff/deferred_hotspots.json": {"gate": "old"},
        },
        11: {"handoff/deferred_hotspots.json": {"gate": "x"}},
    }

    class Repository:
        def list_artifacts(self, run_id):
            return [{"name": "handoff", "expired": False, "files": handoffs[run_id]}]

        def download_artifact(self, artifact, directory):
            for name, content in artifact["files"].items():
                file = Path(directory, name)
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text(json.dumps(content))

    shepherd_runs = {7: [{"id": id} for id in handoffs], 8: []}
    monkeypatch.setattr(evidence, "rounds_by_issue", lambda _: shepherd_runs)
    monkeypatch.setattr(hotspot_status, "worker_runs", lambda *_: runs)
    save_status(Repository(), issue, tmp_path / "status.json")
    status = json.loads((tmp_path / "status.json").read_text())
    assert status == {"diagnosed": diagnosed, "handled": {}, "deferred": deferred}
