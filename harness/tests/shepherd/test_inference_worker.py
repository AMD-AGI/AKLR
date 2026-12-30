import json
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "harness/automations/shepherd"))
sys.path.insert(0, str(ROOT / "harness/skills/diagnose-inference/scripts"))

import check_hotspots
from scenarios.inference.acceptance.metrics import OFFICIAL, compare_repetitions
from scenarios.inference.workers import workload as workload_cli
from scenarios.inference.workers.inference import worker as inference_worker
from scenarios.inference.workers.inference.target import InferenceTarget
from scenarios.inference.workers.inference.worker import InferenceWorker
from scenarios.inference.workers.version import SETTINGS, VERSION, StepError, Version
from scenarios.inference.workers.workload import (
    NotMeasuredError,
    NotServedError,
    VersionError,
    WorkloadCli,
    WorkloadError,
)

FIELDS = {"id": "e2e", "workload": "m/mi355x/sglang/8k1k", "concurrency": 48}


@pytest.mark.parametrize(
    "changes",
    [
        {"id": "round-2"},
        {"workload": "m"},
        {"concurrency": 0},
        {"mode": "other"},
        {"metric": "other"},
        {"metric": "completed"},
        {"limits": {"p90_ttft_ms": {"loss": 0}}},
        {"limits": {"p90_ttft_ms": {"said": "no worse"}}},
        {"limits": {"p90_ttft_ms": {"loss": 0, "value": 1, "said": "no worse"}}},
        {"limits": {"p90_ttft_ms": {"loss": 5, "said": "5%"}}},
        {"limits": {"p90_ttft_ms": {"value": 0, "said": "none"}}},
        {"limits": {"completed": {"loss": 0, "said": "no worse"}}},
        {"limits": {"tput_per_gpu": {"loss": 0, "said": "no worse"}}},
        {"goal": 10},
        {"goal": "0.1"},
        {"settings": [{"env": {"a": "1", "b": "2"}}]},
        {"settings": [{"env": {"a": "1"}, "arguments": {"b": "2"}}]},
        {"settings": [{"other": {"a": "1"}}]},
        {"settings": [{"env": {"a": 1}}]},
        {"settings": ["a"]},
        {"mode": "acceptance", "settings": [{"env": {"a": "1"}}]},
        {"granted_by": "ann"},
        {"simulate": {"a": "fast"}},
        {"remove": [".github/workflows/x.yml"]},
        {"remove": ["measured/settings.json"]},
        {"kernels": "all"},
        {"kernels": ["../k.json"]},
        {"mode": "acceptance", "kernels": []},
    ],
)
def test_a_request_with_an_invalid_field_is_refused(changes):
    with pytest.raises(ValueError):
        InferenceTarget.from_dict({**FIELDS, **changes})


def check_plan(monkeypatch, returncode, inputs=None, **changes):
    done = types.SimpleNamespace(returncode=returncode, stderr="REFUSED: unknown workload")
    monkeypatch.setattr(workload_cli.subprocess, "run", lambda *_, **__: done)
    InferenceWorker().check_plan([InferenceTarget.from_dict({**FIELDS, **changes})], inputs or {})


class Thread:
    """Issue 7, which ann opened, with one comment, whose id is 5."""

    def __init__(self, body, comment, author, type):
        self.issue = {"title": "Faster", "body": body, "user": {"login": "ann", "type": "User"}}
        self.comments = [{"id": 5, "body": comment, "user": {"login": author, "type": type}}]

    def get(self, path):
        if path == "issues/7":
            return self.issue
        return {"permission": "write" if path == "collaborators/ann/permission" else "read"}

    def list(self, path):
        assert path.startswith("issues/7/comments")
        return self.comments


@pytest.fixture
def check_setting(monkeypatch):
    """Whether Shepherd may test the setting, by the texts of the issue."""
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")

    def check(
        value="0.9", body=None, comment="", author="ann", type="User", granted_by=5, context='{"run_id": "1"}'
    ):
        thread = Thread(body, comment, author, type)
        monkeypatch.setattr(inference_worker, "Repository", lambda name: thread)
        settings = [{"arguments": {"mem-fraction-static": value}}]
        inputs = {"issue": "7", "aw_context": context}
        check_plan(monkeypatch, 0, inputs, settings=settings, granted_by=granted_by)

    return check


@pytest.mark.parametrize(
    "text",
    [
        "/shepherd allow mem-fraction-static=0.9",
        "可以把--mem-fraction-static改成0.88或0.9。",
        "`mem-fraction-static`: 0.9.",
    ],
)
def test_a_setting_that_a_person_named_with_its_value_may_be_tested(check_setting, text):
    check_setting(comment=text)
    check_setting(body=text, granted_by=None)


@pytest.mark.parametrize(
    "text",
    ["/shepherd allow mem-fraction-static", "Try what helps.\r\n  /shepherd allow mem-fraction-static \r\n"],
)
def test_a_setting_that_a_person_allowed_without_a_value_may_have_any(check_setting, text):
    for value in ("0.9", "0.85"):
        check_setting(comment=text, value=value)


@pytest.mark.parametrize(
    "changes",
    [
        {"comment": "mem-fraction-static=0.95"},
        {"comment": "mem-fraction-static=10.9"},
        {"comment": "mem-fraction-static-draft=0.9"},
        {"comment": "Change what you like."},
        {"comment": "mem-fraction-static=0.9", "author": "stranger"},
        {"comment": "mem-fraction-static=0.9", "type": "Bot"},
        {"comment": "mem-fraction-static=0.9", "granted_by": 6},
        # The issue itself does not say it.
        {"comment": "mem-fraction-static=0.9", "granted_by": None},
        # Only a line of its own allows every value.
        {"comment": "/shepherd allow mem-fraction-static=0.8", "value": "0.9"},
        {"comment": "Do not /shepherd allow mem-fraction-static", "value": "0.9"},
        {"comment": "/shepherd allow mem-fraction-static-draft", "value": "0.9"},
    ],
)
def test_a_setting_that_no_person_with_write_permission_named_is_refused(check_setting, changes):
    with pytest.raises(ValueError, match="mem-fraction-static|granted_by"):
        check_setting(**changes)


def test_a_person_who_dispatches_the_run_grants_its_settings_by_that(check_setting):
    check_setting(context="", granted_by=None)


def test_a_run_has_one_end_to_end_step_whose_workload_exists(monkeypatch):
    # Each starts from the version that the one before left.
    with pytest.raises(ValueError, match="target ids must be unique"):
        InferenceWorker()._parse_targets(json.dumps([FIELDS, FIELDS]))
    check_plan(monkeypatch, 0)
    with pytest.raises(ValueError, match="unknown workload"):
        check_plan(monkeypatch, 2)


def test_final_acceptance_needs_an_accuracy_benchmark_of_the_model(monkeypatch):
    with pytest.raises(ValueError, match="accuracy.yaml has no m"):
        check_plan(monkeypatch, 0, mode="acceptance")
    with pytest.raises(ValueError, match="accuracy.yaml has no m"):
        check_plan(monkeypatch, 0, mode="delivery")
    check_plan(monkeypatch, 0, mode="acceptance", workload="glm52-fp4/mi355x/sglang/8k1k")


HOTSPOT = {
    "id": "moe",
    "metric": "tput_per_gpu",
    "where": "decode, the experts",
    "why": "two launches for each expert",
    "call_site": "sglang/srt/layers/moe.py:120 forward",
    "stack": ["moe.py:120 forward"],
    "shapes": ["[48, 4096]"],
    "dtypes": ["bfloat16"],
    "calls_per_step": 61,
    "share": 0.10,
    "max_gain": 0.11,
    "confidence": "confirmed",
    "evidence": "perf_report.csv, row 3",
}


def write_diagnosis(directory, *found, **fields):
    path = directory / "hotspots.json"
    path.write_text(json.dumps({"complete": True, "missing": "", "hotspots": list(found), **fields}))
    return path


def test_a_diagnosis_is_checked_by_program(tmp_path):
    def check(*found, **fields):
        check_hotspots.check(json.loads(write_diagnosis(tmp_path, *found, **fields).read_text()))

    check(HOTSPOT)
    for changes, reason in (
        ({"share": 1.2}, "share"),
        ({"confidence": "sure"}, "confidence"),
        # Removing a tenth of the time cannot make anything 50% faster.
        ({"max_gain": 0.5}, "max_gain"),
        ({"evidence": ""}, "evidence"),
        ({"stack": []}, "stack"),
    ):
        with pytest.raises(ValueError, match=reason):
            check({**HOTSPOT, **changes})
    with pytest.raises(ValueError, match="unique"):
        check(HOTSPOT, HOTSPOT)
    with pytest.raises(ValueError, match="missing"):
        check(HOTSPOT, complete=False)


def test_the_check_of_a_diagnosis_fails_the_step_with_the_reason(tmp_path, capsys):
    check_hotspots.main([str(write_diagnosis(tmp_path, HOTSPOT))])
    with pytest.raises(SystemExit):
        check_hotspots.main([str(write_diagnosis(tmp_path, {**HOTSPOT, "stack": []}))])
    assert "moe has no stack" in capsys.readouterr().err


@pytest.fixture
def cli(monkeypatch, tmp_path):
    """The wrapper with a fake `python3 -m workload` that leaves `answer` and records its commands."""
    fake = types.SimpleNamespace(answer={}, served={"A": {"fallbacks": []}}, code=0, commands=[], logs={})

    def run(command, **_):
        fake.commands.append(command)
        out = Path(command[command.index("--out") + 1])
        out.mkdir(parents=True)
        (out / "results.json").write_text(json.dumps(fake.answer))
        (out / "served.json").write_text(json.dumps(fake.served))
        (out / "manifest.json").write_text("{}")
        for directory, text in fake.logs.items():
            (out / directory).mkdir(parents=True)
            (out / directory / "server.log").write_text(text)
        return subprocess.CompletedProcess(command, fake.code)

    monkeypatch.setattr(workload_cli.subprocess, "run", run)

    def create(self, directory, confirm=()):
        (directory / "grant.json").write_text(json.dumps(self.settings))
        return directory / "version.json"

    monkeypatch.setattr(Version, "create", create)
    target = InferenceTarget.from_dict(FIELDS)
    fake.cli = WorkloadCli(target, tmp_path)
    return fake


def repetition(version, throughput, ttft, concurrency=48):
    """As e2e_perf records it: the official metrics beside those of its client."""
    raw = {"p90_ttft_ms": ttft, "total_token_throughput": 8 * throughput, "completed": 96, "date": "2026"}
    point = {"conc": concurrency, "status": "ok", "raw": raw}
    return {
        "version": version,
        "points": [{**point, "tput_per_gpu": throughput, "p90_full_response_intvty": 50.0}],
    }


def test_a_gain_is_positive_when_the_version_is_better(cli):
    cli.answer = {"repetitions": [repetition("A", 100.0, 500.0), repetition("B", 105.0, 600.0)]}
    measured = cli.cli.measure(Version("0"), Version("0", settings={"env": {"A": "1"}}))
    assert measured.keys() == {
        "tput_per_gpu",
        "p90_full_response_intvty",
        "p90_ttft_ms",
        "total_token_throughput",
    }
    assert measured["tput_per_gpu"] == {"gain": pytest.approx(0.05), "noise": None, "value": 105.0}
    assert measured["p90_ttft_ms"]["gain"] == pytest.approx(-0.2)
    command = " ".join(map(str, cli.commands[0]))
    assert "workload measure" in command
    assert "--workload m/mi355x/sglang/8k1k" in command and "--concurrency 48" in command
    assert command.count("--version") == 2
    grant = Path(command.split("--grant ")[1].split()[0])
    assert json.loads(grant.read_text()) == {"arguments": {}, "env": {"A": ["1"]}}


def test_the_noise_is_the_widest_spread_of_one_version():
    alone = compare_repetitions([repetition("A", 100.0, 500.0), repetition("A", 104.0, 0)])["48"]
    assert alone["tput_per_gpu"] == {"gain": None, "noise": pytest.approx(4 / 102), "value": 102.0}
    # A value of 0 has no gain.
    assert "p90_ttft_ms" not in alone


def test_the_official_metrics_are_those_of_the_benchmarks():
    texts = [(ROOT / "benchmarks" / name / "utils.py").read_text() for name in ("e2e_perf", "agentx")]
    for name in OFFICIAL:
        assert all(f'"{name}"' in text for text in texts), name


def test_a_limit_quotes_a_person_with_write_permission(monkeypatch):
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    limits = {"p90_ttft_ms": {"value": 2000, "said": "P90 TTFT stays below 2 s"}}
    inputs = {"issue": "7", "aw_context": '{"run_id": "1"}'}

    def check(body="", comment="", author="ann", type="User", inputs=inputs):
        thread = Thread(body, comment, author, type)
        monkeypatch.setattr(inference_worker, "Repository", lambda name: thread)
        check_plan(monkeypatch, 0, inputs, limits=limits)

    text = "Faster, but the P90 TTFT stays below 2 s."
    check(body=text)
    check(comment=text)
    check(inputs={"issue": "7", "aw_context": ""})
    for changes in ({}, {"comment": text, "author": "stranger"}, {"comment": text, "type": "Bot"}):
        with pytest.raises(ValueError, match="no person with write permission"):
            check(**changes)


def test_the_traces_have_the_server_log_of_the_measurement_of_their_version(cli, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(workload_cli.socket, "gethostname", lambda: "node7")
    kept, dropped = Version("0"), Version("0", settings={"env": {"A": "1"}})
    cli.answer = {"repetitions": [repetition("A", 1.0, 1.0)]}
    cli.logs = {
        "repetitions/1-A": "node7 cold",
        "repetitions/2-B": "dropped",
        "repetitions/3-A": "node7 queue 5",
        "traces": "",
    }
    cli.cli.measure(kept, dropped)
    cli.cli.profile(kept)
    assert Path("traces/server.log").read_text() == "the machine queue 5"
    # Of a version that this run did not measure there is none.
    shutil.rmtree("traces")
    cli.cli.profile(Version("1"))
    assert not Path("traces/server.log").exists()


@pytest.mark.parametrize(
    "code, answer, error",
    [
        (3, {"error": "e", "served": {"B": [{"path": "a", "served": False}]}}, NotServedError),
        (1, {"error": "e", "repetitions": [{"version": "A"}, {"version": "B"}]}, VersionError),
        (1, {"error": "e", "repetitions": [{"version": "A"}]}, WorkloadError),
        (2, {}, WorkloadError),
    ],
)
def test_a_failed_measurement_says_whose_fault_it_was(cli, code, answer, error):
    cli.code, cli.answer = code, {"outcome": "failed", **answer}
    with pytest.raises(WorkloadError) as raised:
        cli.cli.measure(Version("0"), Version("0"))
    assert type(raised.value) is error


def test_an_incomplete_trace_is_captured_once_more(cli):
    cli.code, cli.answer = 1, {"outcome": "failed", "error": "rank 0 has no step"}
    with pytest.raises(WorkloadError, match="no step"):
        cli.cli.profile(Version("0"))
    assert len(cli.commands) == 2


@pytest.fixture
def exported(cli, tmp_path, monkeypatch):
    """What `aklr export` writes for the calls of the workload, below the op's name."""
    monkeypatch.chdir(tmp_path)
    steps = []

    def run_in_version(name, *command):
        steps.append(name)
        if name == "export":
            file = Path(command[command.index("--to") + 1], "moe/impls/flydsl/moe_m8/0a.json")
            file.parent.mkdir(parents=True)
            file.write_text(json.dumps({"workloads": [{"axes": {"m": 8}}, {"axes": {"m": 768}}]}))

    monkeypatch.setattr(workload_cli, "run_in_version", run_in_version)
    return steps


def test_a_kernel_without_measurements_makes_the_calls_invalid(cli):
    def answer_with(*reasons):
        calls = [{"contract": f"op{index}@1.0", "reason": reason} for index, reason in enumerate(reasons)]
        cli.served = {"A": {"fallbacks": calls}}

    answer_with("no_workload", "not_qualified")
    cli.cli.export_calls(Version("0"), "calls")
    answer_with("no_workload", "not_measured", "not_measured")
    with pytest.raises(NotMeasuredError, match="op1@1.0, op2@1.0"):
        cli.cli.export_calls(Version("0"), "calls")


def add_op(directory):
    (VERSION / directory).mkdir(parents=True)
    (VERSION / directory / "contract.py").touch()


def test_an_exported_schema_goes_to_the_op_it_belongs_to(cli, exported):
    add_op("aklr/plugins/aiter/provider/moe")
    # Named like the op, but without its contract.
    (VERSION / "aklr/plugins/sglang/moe").mkdir(parents=True)
    path = "aklr/plugins/aiter/provider/moe/impls/flydsl/moe_m8/0a.json"
    assert cli.cli.export_schemas(Version("0"), "flydsl") == {path: [{"m": 8}, {"m": 768}]}
    assert (VERSION / path).is_file() and exported == ["export", "export check"]
    assert "workload served" in " ".join(map(str, cli.commands[0]))


@pytest.mark.parametrize(
    ("changed", "route", "is_exported"),
    [
        ("aklr/plugins/aiter/provider/moe/api.py", "", True),
        # A route of another plugin that serves its call with an op that AKLR has already.
        ("aklr/plugins/sglang/route.py", "from aklr.plugins.aiter.provider.moe.api import moe", True),
        ("aklr/plugins/sglang/route.py", "from aklr.plugins.aiter.provider.moe_topk.api import topk", False),
        ("tests/plugins/sglang/test_route.py", "from aklr.plugins.aiter.provider.moe.api import moe", False),
    ],
)
def test_an_interface_exports_only_the_ops_it_serves(cli, exported, changed, route, is_exported):
    add_op("aklr/plugins/aiter/provider/moe")
    (VERSION / changed).parent.mkdir(parents=True, exist_ok=True)
    (VERSION / changed).write_text(route)
    assert bool(cli.cli.export_schemas(Version("0"), "flydsl", [changed])) == is_exported


@pytest.mark.parametrize("ops", [[], ["aklr/plugins/aiter/moe", "aklr/plugins/sglang/moe"]])
def test_an_exported_schema_without_one_place_is_an_error(cli, exported, ops):
    for op in ops:
        add_op(op)
    with pytest.raises(StepError, match=f"{len(ops)} directories .* moe"):
        cli.cli.export_schemas(Version("0"), "flydsl")


def test_the_accuracy_of_kept_settings_is_not_passed_by_a_benchmark_that_ignores_them(
    cli, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    settings = VERSION / SETTINGS
    settings.parent.mkdir(parents=True)
    settings.write_text(json.dumps({"env": {"A": "1"}}))
    assert cli.cli.accuracy(Version("0")) == "unknown with the kept settings"
    assert cli.commands == []
