# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from aklr.core.contract.op import OpContract
from aklr.core.platform import env
from aklr.core.validation import (
    Fault,
    FindingCode,
    SanitizeReport,
    SanitizeValidator,
    ValidationScope,
    VerifyValidator,
    validate,
)
from aklr.core.validation.report import PlatformRecord
from aklr.core.validation.validators import escape
from aklr.core.validation.validators.sanitize import (
    Extraction,
    SanitizeCheckResult,
    SanitizeIssue,
    Sanitizer,
    SanitizeRecord,
)
from tests.op_case import OpCase

_PLATFORM = PlatformRecord("gfx950", "MI355X", 1, "7", "2", "3", "0.5")
_LAUNCH = {
    "kernel": "exchange",
    "grid": [1, 1, 1],
    "block": [128, 1, 1],
    "dynamic_shared_bytes": 0,
    "arrays": [
        {"name": "in", "kind": "in", "dtype": "f32", "shape": [64]},
        {"name": "out", "kind": "out", "dtype": "f32", "shape": [128]},
    ],
    "params": [{"ptr": "in"}, {"ptr": "out"}],
}
# What a replay of `exchange` under rocJITsu prints when it ran: rocJITsu's dispatch and the launcher's own line.
_DISPATCHED = {
    "stderr": "[rocjitsu] Kernel dispatch: exchange grid=(1,1,1) block=(128,1,1)\n",
    "stdout": "AKLR_REPLAY_OK kernel=exchange\n",
}
# The race reports of rocJITsu's race detector (docs/race-detector.md), the header in its newer form.
_LDS_RACE = """\
RACE kernel=exchange symbol=exchange dispatch=1 type=LDS access=read reg=508 wave=0 lane=0 wg=0,0,0 conflict=unknown
Race on LDS byte 508 [workgroup (0, 0, 0), wave 0, lane 0]: read-after-write (RAW).
  Current access: read at PC 0x73aee4951728.
  Conflict: transfer from VGPRs into LDS at PC 0x73aee495171c, wave 1.
  The detector observed no synchronization between waves 1 and 0 for this access.
       PC              Instruction
  ==>  0x73aee495171c  ds_write_b32 v0, v1  ; <-- wave 1
END_RACE
"""
_VGPR_RACE = """\
RACE kernel=exchange symbol=exchange dispatch=1 type=VGPR access=read reg=4 width=2 producer_pc=0x1000 consumer_pc=0x1010 counter=vmcnt required_wait=0 wave=0 lane=0 wg=0,0,0
Race on VGPR v4 [workgroup (0, 0, 0), wave 0, lane 0]: read-after-write (RAW).
  Pending: global load into v[4:5] at PC 0x1000; pending counters: vmcnt.
END_RACE
"""
_FAKE_ROCJITSU = """\
#!PYTHON
import json, os, pathlib, sys, time
argv = sys.argv[1:]
config = json.loads(pathlib.Path(argv[argv.index("--config") + 1]).read_text())
race = config.get("plugins", {}).get("race", {})
if (config.get("wait_checking"), config.get("require_all_plugins"), race.get("lds_waw")) != ("on", True, True):
    sys.exit("rocjitsu: the race detector is not enabled")
if race.get("trace_context") != 64:
    sys.exit("rocjitsu: the race settings of the GPU config were lost")
if "gpu" not in config:
    sys.exit("rocjitsu: the config names no GPU")
launcher, capsule = argv[argv.index("--") + 1 :]
if not pathlib.Path(launcher).is_file():
    sys.exit(f"rocjitsu: no launcher at {launcher}")
with open(CALLS, "a") as calls:
    calls.write(capsule + "\\n")
reply = json.loads(pathlib.Path(capsule).with_name("rocjitsu.json").read_text())
running = reply.get("running")
if running:
    marker = pathlib.Path(running) / str(os.getpid())
    marker.touch()
    with open(running + ".counts", "a") as counts:
        counts.write(f"{len(list(pathlib.Path(running).iterdir()))}\\n")
time.sleep(reply.get("sleep", 0))
if running:
    marker.unlink()
sys.stdout.write(reply.get("stdout", ""))
sys.stderr.write(reply.get("stderr", ""))
sys.exit(reply.get("exit", 0))
"""
_FAKE_WAITCHECK = """\
#!PYTHON
import json, pathlib, sys
argv = sys.argv[1:]
target = argv[argv.index("--target") + 1]
diagnostics = pathlib.Path(argv[argv.index("--diagnostics-jsonl") + 1])
code_object = pathlib.Path(argv[-1])
with open(CALLS, "a") as calls:
    calls.write(f"{target} {code_object.read_bytes().hex()}\\n")
replied = code_object.with_name("waitcheck.json")
reply = json.loads(replied.read_text()) if replied.is_file() else {}
diagnostics.write_text("".join(json.dumps(record) + "\\n" for record in reply.get("jsonl", [])))
sys.stdout.write(reply.get("stdout", ""))
sys.stderr.write(reply.get("stderr", ""))
sys.exit(reply.get("exit", 0))
"""
_FAKE_COMPILER = """\
#!PYTHON
import pathlib, sys
built = pathlib.Path(sys.argv[sys.argv.index("-o") + 1])
built.write_text("#!/bin/sh\\n")
built.chmod(0o755)
"""


def _tool(directory: Path, name: str, text: str) -> Path:
    binary = directory / name
    binary.write_text(text.replace("PYTHON", sys.executable), encoding="utf-8")
    binary.chmod(0o755)
    return binary


@pytest.fixture
def tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """rocjitsu, rj_waitcheck and a C++ compiler, mocked on PATH, and rocJITsu's gfx950 config beside them.

    rocjitsu prints the reply written beside the capsule it replays and logs each capsule to
    ``rocjitsu.calls``; rj_waitcheck prints the one beside the code object it reads and logs each code
    object to ``waitcheck.calls``."""
    prefix = tmp_path / "rocjitsu"
    directory = prefix / "bin"
    directory.mkdir(parents=True)
    _tool(directory, "rocjitsu", _FAKE_ROCJITSU.replace("CALLS", repr(str(tmp_path / "rocjitsu.calls"))))
    _tool(
        directory, "rj_waitcheck", _FAKE_WAITCHECK.replace("CALLS", repr(str(tmp_path / "waitcheck.calls")))
    )
    _tool(directory, "g++", _FAKE_COMPILER)
    configs = prefix / "share/rocjitsu/configs"
    configs.mkdir(parents=True)
    (configs / "gfx950_mi350x.json").write_text(
        json.dumps({"gpu": "mi350x", "plugins": {"race": {"trace_context": 64}}}), encoding="utf-8"
    )
    monkeypatch.setenv("PATH", str(directory))
    return directory


def _schema(n: int = 1) -> OpContract:
    """A gemm schema of a FlyDSL kernel serving the workloads m=1..n."""
    case = OpCase.of("gemm@1.0")
    workloads = [
        case.contract.workload_for(case.point.model_copy(update={"axes": case.point.axes | {"m": m}}), {})
        for m in range(1, n + 1)
    ]
    kernel = {
        "language": "flydsl",
        "targets": [{"arch": "gfx950", "hardware": "MI355X"}],
        "requires": {"flydsl": ">=0"},
        "entry_point": "kernel.py::run",
        "sources": [{"path": "kernel.py", "content": "def run(**_):\n    pass\n"}],
    }
    return case.contract.narrow(case.point, workloads=workloads, kernel=kernel)


class _Extractor:
    """The extraction, mocked: each workload yields one kernel, its code object and its replay capsule, in
    the directory it is given, with the replies the mocked tools give for it beside them. The capsules of
    all workloads are alike unless ``distinct``, which passes each its own ``m`` as a kernel argument."""

    def __init__(
        self,
        rocjitsu: dict | None = None,
        waitcheck: dict | None = None,
        code_object: bytes = b"\x7fELF exchange",
        failure: str = "",
        capsule_skip_reason: str = "",
        kernel: str = "exchange",
        distinct: bool = False,
    ) -> None:
        self.rocjitsu = _DISPATCHED if rocjitsu is None else rocjitsu
        self.waitcheck = waitcheck
        self.code_object, self.failure, self.capsule_skip_reason = code_object, failure, capsule_skip_reason
        self.kernel, self.distinct = kernel, distinct
        self.directories: list[Path] = []

    def __call__(self, root, schema_path, schema, directory, first, count, device) -> list[Extraction]:
        self.directories.append(directory)
        extractions = []
        for workload in schema.workloads[first : first + count]:
            if self.failure:
                extractions.append(
                    Extraction(schema_path=schema_path, axes=workload.axes, failure=self.failure)
                )
                continue
            m = workload.axes["m"]
            where = directory / f"m={m}"
            where.mkdir(parents=True)
            (where / "exchange.s").write_text("\t.amdhsa_kernel exchange\n", encoding="utf-8")
            code_object = where / "exchange.hsaco"
            code_object.write_bytes(self.code_object)
            capsule = where / "capsule.json"
            capsule.write_text(
                json.dumps(
                    {
                        "code_object_path": str(code_object),
                        "kernel": self.kernel,
                        "arch": "gfx950",
                        "grid": [1, 1, 1],
                        "block": [128, 1, 1],
                        "dynamic_shared_bytes": 0,
                        "kernarg_hex": f"{m if self.distinct else 0:032x}",
                        "pointer_patches": [
                            {"offset": 0, "array": "in", "byte_offset": 0},
                            {"offset": 8, "array": "out", "byte_offset": 0},
                        ],
                        "arrays": [
                            {"name": "in", "size_bytes": 256, "blob_path": None},
                            {"name": "out", "size_bytes": 512, "blob_path": None},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (where / "rocjitsu.json").write_text(json.dumps(self.rocjitsu), encoding="utf-8")
            if self.waitcheck is not None:
                (where / "waitcheck.json").write_text(json.dumps(self.waitcheck), encoding="utf-8")
            extractions.append(
                Extraction(
                    schema_path=schema_path,
                    axes=workload.axes,
                    kernel=self.kernel,
                    arch="gfx950",
                    isa_path=str(where / "exchange.s"),
                    launch=_LAUNCH,
                    code_object_path=str(code_object),
                    capsule_path=None if self.capsule_skip_reason else str(capsule),
                    capsule_skip_reason=self.capsule_skip_reason,
                )
            )
        return extractions


def _scope(tmp_path: Path, *schemas: OpContract) -> ValidationScope:
    paths = []
    for number, schema in enumerate(schemas or (_schema(),)):
        path = tmp_path / f"aklr/plugins/aiter/provider/gemm/impls/flydsl/{schema.name}/{number:0>16}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(schema.schema_text(), encoding="utf-8")
        paths.append(path)
    return ValidationScope(tmp_path, "1" * 40, None, tuple(paths), tuple(paths))


def _sanitize(tmp_path: Path, extractor: _Extractor, *schemas: OpContract, **options) -> SanitizeReport:
    return SanitizeValidator(extractor=extractor, **options).run(_scope(tmp_path, *schemas), _PLATFORM)


def _records(report: SanitizeReport) -> dict[str, SanitizeRecord]:
    """The only record of each tool."""
    tools = [record.tool for record in report.records]
    assert len(tools) == len(set(tools))
    return {record.tool: record for record in report.records}


def _statuses(report: SanitizeReport) -> dict[str, str]:
    return {tool: record.status for tool, record in _records(report).items()}


def _details(report: SanitizeReport) -> dict[str, str]:
    return {tool: record.detail for tool, record in _records(report).items()}


def _issues(report: SanitizeReport, tool: str) -> list[tuple[str, str]]:
    return [(issue.category, issue.summary) for issue in _records(report)[tool].issues]


def _markdown(report: SanitizeReport) -> list[str]:
    return [line for block in report.markdown_blocks() for line in block.lines()]


def _calls(tmp_path: Path, tool: str) -> list[str]:
    calls = tmp_path / f"{tool}.calls"
    return calls.read_text().splitlines() if calls.is_file() else []


def test_a_replay_rocjitsu_dispatched_without_a_race_and_a_code_object_without_a_hazard_are_clean(
    tmp_path, tools
):
    report = _sanitize(tmp_path, _Extractor())
    assert report.status == "passed"
    assert report.findings == ()
    assert _statuses(report) == {"rj_waitcheck": "clean", "rocjitsu": "clean"}
    records = _records(report)
    assert records["rj_waitcheck"].workload is None
    assert str(records["rocjitsu"].workload) == "m=1"
    assert records["rj_waitcheck"].kernel == records["rocjitsu"].kernel == "exchange"
    assert report.granularities == {"rj_waitcheck": "code_object", "rocjitsu": "launch"}
    assert report.console_lines()[1] == "  clean 2, rejected 0, unchecked 0"
    assert set(report.tools) == {"rocjitsu", "rj_waitcheck"}


def test_rocjitsu_runs_the_gfx950_config_beside_its_binary_with_the_race_detector_merged_onto_it(
    tmp_path, tools, monkeypatch
):
    # The mocked rocjitsu refuses a config without the race detector, without the GPU it emulates, or
    # without the race settings the GPU config carries. No environment variable names another config.
    monkeypatch.setenv("AKLR_ROCJITSU_CONFIG", str(tmp_path / "custom.json"))
    env.reset_cache()
    report = _sanitize(tmp_path, _Extractor())
    assert _statuses(report)["rocjitsu"] == "clean"
    assert (
        str((tools.parent / "share/rocjitsu/configs/gfx950_mi350x.json").resolve())
        in report.tools["rocjitsu"]
    )


def test_rocjitsu_falls_back_to_any_config_for_the_architecture(tmp_path, tools):
    configs = tools.parent / "share/rocjitsu/configs"
    (configs / "gfx950_mi350x.json").rename(configs / "gfx950_other.json")
    report = _sanitize(tmp_path, _Extractor())
    assert _statuses(report)["rocjitsu"] == "clean"
    assert str((configs / "gfx950_other.json").resolve()) in report.tools["rocjitsu"]


def test_without_a_gfx950_config_the_replay_is_unchecked(tmp_path, tools):
    (tools.parent / "share/rocjitsu/configs/gfx950_mi350x.json").unlink()
    report = _sanitize(tmp_path, _Extractor())
    assert report.status == "passed"
    assert _statuses(report) == {"rj_waitcheck": "clean", "rocjitsu": "unchecked"}
    assert _details(report)["rocjitsu"].startswith("no-config: ")
    assert "AKLR_ROCJITSU_CONFIG" not in _details(report)["rocjitsu"]


@pytest.mark.parametrize(
    "race",
    [
        pytest.param(_LDS_RACE, id="read_after_write"),
        pytest.param(
            _LDS_RACE.replace("access=read", "access=write").replace(
                "read-after-write (RAW)", "write-after-read (WAR)"
            ),
            id="write_after_read",
        ),
        pytest.param(
            _LDS_RACE.replace(
                "RACE kernel=exchange symbol=exchange dispatch=1 type=LDS access=read",
                "RACE type=LDS",
            ).replace(" conflict=unknown", ""),
            id="older_header",
        ),
    ],
)
def test_an_lds_race_rocjitsu_reports_rejects_the_launch_as_an_lds_race(tmp_path, tools, race):
    report = _sanitize(tmp_path, _Extractor({"stderr": _DISPATCHED["stderr"] + race, "stdout": ""}))
    assert report.status == "failed"
    assert _statuses(report) == {"rj_waitcheck": "clean", "rocjitsu": "rejected"}
    heading = next(line for line in race.splitlines() if line.startswith("Race on LDS"))
    assert _issues(report, "rocjitsu") == [("lds_race", heading)]
    (finding,) = report.findings
    assert finding.code == FindingCode.SANITIZE_REJECTED
    assert (FindingCode(finding.code).fault, str(finding.workload)) == (Fault.CANDIDATE, "m=1")
    assert finding.detail == f"rocjitsu lds_race exchange: {heading}"


def test_an_lds_write_after_write_rocjitsu_reports_names_its_writers_and_the_barrier_in_flight(
    tmp_path, tools
):
    race = (
        _LDS_RACE.replace("access=read", "access=write")
        .replace("read-after-write (RAW)", "write-after-write (WAW)")
        .replace(
            "  The detector observed",
            "  Possible writers: wave 1 at PC 0x73aee495171c, wave 2 at PC 0x73aee4951740.\n"
            "  A barrier is in flight: wave 1 has not arrived at s_barrier at PC 0x73aee4951730.\n"
            "  The detector observed",
        )
    )
    report = _sanitize(tmp_path, _Extractor({"stderr": race, "stdout": _DISPATCHED["stdout"]}))
    assert _issues(report, "rocjitsu") == [
        (
            "lds_race",
            "Race on LDS byte 508 [workgroup (0, 0, 0), wave 0, lane 0]: write-after-write (WAW).;"
            " Possible writers: wave 1 at PC 0x73aee495171c, wave 2 at PC 0x73aee4951740.;"
            " A barrier is in flight: wave 1 has not arrived at s_barrier at PC 0x73aee4951730.",
        )
    ]


@pytest.mark.parametrize(
    ("kind", "category"),
    [
        ("VGPR", "register_race"),
        ("ACC_VGPR", "register_race"),
        ("SGPR", "register_race"),
        ("TTMP", "register_race"),
        ("GLOBAL", "global_race"),
    ],
)
def test_a_race_rocjitsu_reports_is_classed_by_its_kind(tmp_path, tools, kind, category):
    race = _VGPR_RACE.replace("VGPR", kind)
    report = _sanitize(tmp_path, _Extractor(_DISPATCHED | {"stderr": _DISPATCHED["stderr"] + race}))
    assert report.status == "failed"
    summary = f"Race on {kind} v4 [workgroup (0, 0, 0), wave 0, lane 0]: read-after-write (RAW)."
    assert _issues(report, "rocjitsu") == [(category, summary)]
    (finding,) = report.findings
    assert finding.detail == f"rocjitsu {category} exchange: {summary}"


def test_races_of_two_categories_reject_once_per_category(tmp_path, tools):
    races = _LDS_RACE + _LDS_RACE.replace("byte 508", "byte 512") + _VGPR_RACE
    report = _sanitize(tmp_path, _Extractor(_DISPATCHED | {"stderr": _DISPATCHED["stderr"] + races}))
    assert [category for category, _ in _issues(report, "rocjitsu")] == [
        "lds_race",
        "lds_race",
        "register_race",
    ]
    assert [finding.detail.split(":")[0] for finding in report.findings] == [
        "rocjitsu lds_race exchange",
        "rocjitsu register_race exchange",
    ]
    assert report.findings[0].detail.endswith(" (and 1 more)")


def test_races_found_before_a_replay_crashed_still_reject(tmp_path, tools):
    reply = {"stderr": _DISPATCHED["stderr"] + _LDS_RACE + "rocjitsu: queue aborted\n", "exit": 134}
    report = _sanitize(tmp_path, _Extractor(reply))
    assert _statuses(report)["rocjitsu"] == "rejected"
    assert [category for category, _ in _issues(report, "rocjitsu")] == ["lds_race"]
    assert _details(report)["rocjitsu"] == "crashed: rocjitsu exited 134: rocjitsu: queue aborted"


@pytest.mark.parametrize(
    ("reply", "reason"),
    [
        pytest.param({"stdout": "", "stderr": ""}, "unattested", id="no_dispatch_seen"),
        pytest.param(
            {"stdout": "AKLR_REPLAY_OK kernel=another\n", "stderr": ""}, "unattested", id="another_kernel_ran"
        ),
        pytest.param(
            {"stdout": "AKLR_REPLAY_OK kernel=exchange\n", "stderr": ""},
            "unattested",
            id="the_kernel_ran_without_a_rocjitsu_dispatch",
        ),
        pytest.param(
            {
                "stdout": "",
                "stderr": "[rocjitsu] Kernel dispatch: other_kernel grid=(1,1,1) block=(64,1,1)\n",
            },
            "unattested",
            id="another_kernel_dispatched",
        ),
        pytest.param(
            {"stdout": "", "stderr": "[rocjitsu] Kernel dispatch: exchange_v2 grid=(1,1,1)\n"},
            "unattested",
            id="a_kernel_named_after_it_dispatched",
        ),
        pytest.param(
            {"stderr": "AKLR_REPLAY_ERROR hipModuleLoad: invalid kernel file\n", "exit": 1},
            "crashed",
            id="launcher_failed",
        ),
        pytest.param({"stderr": "rocjitsu: unsupported instruction\n", "exit": 1}, "crashed", id="crashed"),
    ],
)
def test_a_replay_rocjitsu_did_not_show_running_is_unchecked_never_clean(tmp_path, tools, reply, reason):
    report = _sanitize(tmp_path, _Extractor(reply))
    assert report.status == "passed"
    assert _statuses(report) == {"rj_waitcheck": "clean", "rocjitsu": "unchecked"}
    assert _details(report)["rocjitsu"].startswith(f"{reason}: ")


@pytest.mark.parametrize(
    "dispatched",
    [
        "[rocjitsu] Kernel dispatch: exchange grid=(1,1,1) block=(128,1,1)\n",
        '[rocjitsu] Kernel dispatch: "exchange" grid=(1,1,1) block=(128,1,1)\n',
    ],
    ids=["bare", "quoted"],
)
def test_a_dispatch_rocjitsu_names_the_kernel_in_attests_the_replay(tmp_path, tools, dispatched):
    report = _sanitize(tmp_path, _Extractor({"stdout": "", "stderr": dispatched}))
    assert _statuses(report)["rocjitsu"] == "clean"


@pytest.mark.parametrize(
    ("symbol", "status"),
    [
        ("_Z3fooILi64EEvv", "clean"),
        ("_Z3fooILi64EEvv.kd", "clean"),
        ("_Z3fooILi64EEvv_other", "unchecked"),
    ],
    ids=["symbol", "descriptor", "another_symbol"],
)
def test_a_dispatch_rocjitsu_names_the_mangled_symbol_of_attests_the_replay(tmp_path, tools, symbol, status):
    dispatched = f'[rocjitsu] Kernel dispatch: "void foo<64>()" symbol="{symbol}"\n'
    report = _sanitize(tmp_path, _Extractor({"stdout": "", "stderr": dispatched}, kernel="_Z3fooILi64EEvv"))
    assert _statuses(report)["rocjitsu"] == status


@pytest.mark.parametrize("cap", [1, 2])
def test_rocjitsu_replays_no_more_workloads_at_once_than_its_cap(tmp_path, tools, cap):
    running = tmp_path / "running"
    running.mkdir()
    reply = _DISPATCHED | {"running": str(running), "sleep": 0.5}
    report = _sanitize(
        tmp_path,
        _Extractor(reply, distinct=True),
        _schema(n=4),
        n_workers=4,
        rocjitsu_max_concurrent=cap,
    )
    assert {record.status for record in report.records} == {"clean"}
    counts = [int(n) for n in (tmp_path / "running.counts").read_text().split()]
    assert len(counts) == 4
    assert max(counts) == cap


def test_launches_with_alike_capsules_are_replayed_once_and_each_judged(tmp_path, tools):
    report = _sanitize(tmp_path, _Extractor(), _schema(n=3), n_workers=3)
    assert len(_calls(tmp_path, "rocjitsu")) == 1
    replays = [record for record in report.records if record.tool == "rocjitsu"]
    assert [str(record.workload) for record in replays] == ["m=1", "m=2", "m=3"]
    assert {record.status for record in replays} == {"clean"}


def test_launches_whose_capsules_differ_are_each_replayed(tmp_path, tools):
    _sanitize(tmp_path, _Extractor(distinct=True), _schema(n=3), n_workers=3)
    assert len(_calls(tmp_path, "rocjitsu")) == 3


def test_a_replay_that_outruns_its_time_is_unchecked(tmp_path, tools):
    report = _sanitize(tmp_path, _Extractor(_DISPATCHED | {"sleep": 60}), rocjitsu_seconds=0.5)
    assert report.status == "passed"
    assert _statuses(report)["rocjitsu"] == "unchecked"
    assert _details(report)["rocjitsu"] == "timeout: rocjitsu ran 0.5 s"


def test_without_rocjitsu_the_replay_is_unchecked_and_the_code_object_still_checked(tmp_path, tools):
    (tools / "rocjitsu").unlink()
    report = _sanitize(tmp_path, _Extractor())
    assert report.status == "passed"
    assert _statuses(report) == {"rj_waitcheck": "clean", "rocjitsu": "unchecked"}
    assert _details(report)["rocjitsu"] == "no-rocjitsu: the rocjitsu binary is not on PATH"


def test_without_a_compiler_for_the_launcher_the_replay_is_unchecked(tmp_path, tools):
    (tools / "g++").unlink()
    report = _sanitize(tmp_path, _Extractor())
    assert report.status == "passed"
    assert _statuses(report)["rocjitsu"] == "unchecked"
    assert _details(report)["rocjitsu"].startswith("no-launcher: ")


def test_a_launch_too_large_to_capture_is_unchecked_for_that_reason(tmp_path, tools):
    skipped = "capsule: 300 MiB of inputs exceed the 256 MiB a capsule holds"
    report = _sanitize(tmp_path, _Extractor(capsule_skip_reason=skipped))
    assert _statuses(report) == {"rj_waitcheck": "clean", "rocjitsu": "unchecked"}
    assert _details(report)["rocjitsu"] == skipped


def test_an_unrepresentable_launch_still_checks_its_code_object(tmp_path, tools):
    def extract(*args):
        records = _Extractor()(*args)
        return [
            item.model_copy(
                update={
                    "failure": "launch: unavailable",
                    "launch": None,
                    "capsule_path": None,
                    "emulated": True,
                }
            )
            for item in records
        ]

    report = _sanitize(tmp_path, extract, _schema(n=2))
    assert [(r.tool, r.status) for r in report.records] == [
        ("rj_waitcheck", "clean"),
        ("rocjitsu", "unchecked"),
        ("rocjitsu", "unchecked"),
    ]
    assert report.emulated_workloads == 2


def test_without_rocjitsu_a_launch_too_large_to_capture_says_rocjitsu_is_missing(tmp_path, tools):
    (tools / "rocjitsu").unlink()
    skipped = "capsule: 300 MiB of inputs exceed the 256 MiB a capsule holds"
    report = _sanitize(tmp_path, _Extractor(capsule_skip_reason=skipped))
    assert _details(report)["rocjitsu"] == "no-rocjitsu: the rocjitsu binary is not on PATH"


def test_each_workload_that_does_not_compile_is_unchecked_once_per_tool(tmp_path, tools):
    report = _sanitize(tmp_path, _Extractor(failure="requires: flydsl>=0.5"), _schema(n=2))
    assert report.status == "passed"
    assert [(record.tool, str(record.workload), record.status) for record in report.records] == [
        ("rj_waitcheck", "m=1", "unchecked"),
        ("rocjitsu", "m=1", "unchecked"),
        ("rj_waitcheck", "m=2", "unchecked"),
        ("rocjitsu", "m=2", "unchecked"),
    ]
    assert {record.detail for record in report.records} == {"requires: flydsl>=0.5"}
    assert report.console_lines()[1] == "  clean 0, rejected 0, unchecked 4"


def test_without_rj_waitcheck_the_code_object_is_unchecked_and_the_replay_still_judged(tmp_path, tools):
    (tools / "rj_waitcheck").unlink()
    report = _sanitize(tmp_path, _Extractor())
    assert report.status == "passed"
    assert _statuses(report) == {"rj_waitcheck": "unchecked", "rocjitsu": "clean"}
    assert _details(report)["rj_waitcheck"] == "no-waitcheck: the rj_waitcheck binary is not on PATH"


_HAZARDS = [
    {
        "kernel": "exchange",
        "pc": "0x1c",
        "instruction": "v_add_f32 v0, v1, v2",
        "message": "v1 is read while its global load is pending: needs s_waitcnt vmcnt(0)",
    },
    {"kernel": "another", "pc": "0x40", "message": "s4 is read while its scalar load is pending"},
]


def test_a_code_object_shared_by_workloads_is_checked_and_reported_once(tmp_path, tools):
    report = _sanitize(
        tmp_path, _Extractor(waitcheck={"exit": 4, "jsonl": _HAZARDS}, distinct=True), _schema(n=4)
    )
    assert report.status == "failed"
    assert [(record.tool, str(record.workload), record.status) for record in report.records] == [
        ("rj_waitcheck", "None", "rejected"),
        *(("rocjitsu", f"m={m}", "clean") for m in range(1, 5)),
    ]
    (finding,) = report.findings
    assert finding.workload is None
    assert finding.detail == (
        "rj_waitcheck wait_hazard exchange: 0x1c `v_add_f32 v0, v1, v2`:"
        " v1 is read while its global load is pending: needs s_waitcnt vmcnt(0)"
    )
    assert _calls(tmp_path, "waitcheck") == ["gfx950 " + b"\x7fELF exchange".hex()]
    assert report.console_lines()[1] == "  clean 4, rejected 1, unchecked 0"


def test_a_code_object_in_two_schemas_is_reported_in_each_and_checked_once(tmp_path, tools):
    report = _sanitize(tmp_path, _Extractor(), _schema(n=2), _schema(n=1))
    checked = [record for record in report.records if record.tool == "rj_waitcheck"]
    assert len({record.schema_path for record in checked}) == len(checked) == 2
    assert len(_calls(tmp_path, "waitcheck")) == 1


def test_hazards_only_in_other_kernels_of_the_code_object_leave_this_one_clean(tmp_path, tools):
    report = _sanitize(tmp_path, _Extractor(waitcheck={"exit": 4, "jsonl": _HAZARDS[1:]}))
    assert _statuses(report)["rj_waitcheck"] == "clean"


def test_a_wait_hazard_rj_waitcheck_writes_names_its_section_offset_and_instruction(tmp_path, tools):
    record = {
        "schema": "rj_waitcheck.diagnostic.v1",
        "kernel_name": "exchange",
        "section_offset_hex": "0x120",
        "instruction": "v_add_u32 v0, v1, v2",
        "message": "v1 is read while its global load is pending",
    }
    report = _sanitize(tmp_path, _Extractor(waitcheck={"exit": 4, "jsonl": [record]}))
    assert _statuses(report)["rj_waitcheck"] == "rejected"
    assert _issues(report, "rj_waitcheck") == [
        ("wait_hazard", "0x120 `v_add_u32 v0, v1, v2`: v1 is read while its global load is pending")
    ]


def test_hazards_rj_waitcheck_prints_but_does_not_write_are_read_from_its_output(tmp_path, tools):
    printed = "hazard kernel=exchange pc=0x1c: v1 is read while its global load is pending\n"
    report = _sanitize(tmp_path, _Extractor(waitcheck={"exit": 4, "stdout": printed}))
    assert _issues(report, "rj_waitcheck") == [("wait_hazard", printed.strip())]


@pytest.mark.parametrize(
    ("reply", "status", "detail"),
    [
        pytest.param({"exit": 0}, "clean", "", id="clean"),
        pytest.param(
            {"exit": 1, "stderr": "rj_waitcheck: the CFG of exchange is irreducible\n"},
            "unchecked",
            "incomplete: rj_waitcheck: the CFG of exchange is irreducible",
            id="incomplete",
        ),
        pytest.param(
            {"exit": 2, "stderr": "rj_waitcheck: unsupported target gfx950\n"},
            "unchecked",
            "unsupported: rj_waitcheck: unsupported target gfx950",
            id="unsupported",
        ),
        pytest.param({"exit": 70}, "unchecked", "crashed: rj_waitcheck exited 70", id="crashed"),
    ],
)
def test_rj_waitcheck_exit_codes(tmp_path, tools, reply, status, detail):
    report = _sanitize(tmp_path, _Extractor(waitcheck=reply))
    assert report.status == "passed"
    assert _statuses(report)["rj_waitcheck"] == status
    assert _details(report)["rj_waitcheck"] == detail


def test_a_check_rj_waitcheck_outruns_is_unchecked(tmp_path, tools):
    _tool(tools, "rj_waitcheck", "#!PYTHON\nimport time\ntime.sleep(60)\n")
    report = _sanitize(tmp_path, _Extractor(), waitcheck_seconds=0.5)
    assert _statuses(report)["rj_waitcheck"] == "unchecked"
    assert _details(report)["rj_waitcheck"] == "timeout: rj_waitcheck ran 0.5 s"


class _OddWorkloads(Sanitizer):
    """A tool sanitize does not ship: it rejects each launch of an odd ``m``."""

    name = "odd_workloads"
    granularity = "launch"

    def __init__(self) -> None:
        self.prepared: list[Path] = []

    @property
    def description(self) -> str:
        return "rejects odd m"

    def prepare(self, directory: Path) -> None:
        self.prepared.append(directory)

    def check(self, extraction: Extraction, directory: Path) -> SanitizeCheckResult:
        m = extraction.axes["m"]
        if m % 2 == 0:
            return SanitizeCheckResult(status="clean")
        return SanitizeCheckResult(
            status="rejected", issues=(SanitizeIssue(category="odd", summary=f"m={m} is odd"),)
        )


def test_a_sanitizer_passed_in_runs_beside_none_of_the_shipped_ones(tmp_path):
    odd = _OddWorkloads()
    report = _sanitize(tmp_path, _Extractor(), _schema(n=3), sanitizers=[odd])
    assert len(odd.prepared) == 1
    assert report.tools == {"odd_workloads": "rejects odd m"}
    assert report.granularities == {"odd_workloads": "launch"}
    assert [(record.tool, str(record.workload), record.status) for record in report.records] == [
        ("odd_workloads", "m=1", "rejected"),
        ("odd_workloads", "m=2", "clean"),
        ("odd_workloads", "m=3", "rejected"),
    ]
    assert [finding.detail for finding in report.findings] == [
        "odd_workloads odd exchange: m=1 is odd",
        "odd_workloads odd exchange: m=3 is odd",
    ]
    assert f"| {escape('odd_workloads')} | launches | 1 | 2 | 0 |" in _markdown(report)


def test_a_sanitize_run_removes_what_it_extracted(tmp_path, tools):
    extractor = _Extractor()
    _sanitize(tmp_path, extractor)
    assert extractor.directories
    assert not any(directory.exists() for directory in extractor.directories)


def test_sanitize_and_verify_run_together_extract_each_workload_once(tmp_path, tools):
    extractor = _Extractor(distinct=True)
    scope = _scope(tmp_path, _schema(n=17))

    report = validate(scope, [VerifyValidator(extractor=extractor), SanitizeValidator(extractor=extractor)])

    verify, sanitize = report.validators
    assert (verify.name, sanitize.name) == ("verify", "sanitize")
    assert len(extractor.directories) == 2  # workloads 1-16 and 17, once for both validators
    # verify ran first and sanitize still replayed what it extracted, removed only after both
    replays = [record for record in sanitize.records if record.tool == "rocjitsu"]
    assert {record.status for record in sanitize.records} == {"clean"}
    assert len(replays) == len(verify.path_records) == 17
    assert sanitize.emulated_workloads == 0
    assert not any(directory.exists() for directory in extractor.directories)


def test_the_report_counts_each_tool_and_lists_what_was_rejected_and_unchecked(tmp_path, tools):
    report = _sanitize(
        tmp_path,
        _Extractor(
            {"stderr": _DISPATCHED["stderr"] + _LDS_RACE, "stdout": ""},
            waitcheck={"exit": 2, "stderr": "rj_waitcheck: unsupported target\n"},
        ),
    )
    lines = _markdown(report)
    assert "| tool | scope | clean | rejected | unchecked |" in lines
    assert f"| {escape('rj_waitcheck')} | code objects | 0 | 0 | 1 |" in lines
    assert "| rocjitsu | launches | 0 | 1 | 0 |" in lines
    assert "| tool | why | count |" in lines
    assert f"| {escape('rj_waitcheck')} | unsupported | 1 |" in lines
    assert any(
        line.startswith("| flydsl/") and f"| rocjitsu | {escape('lds_race')} |" in line for line in lines
    )
    assert report.console_lines()[1] == "  clean 0, rejected 1, unchecked 1"


def test_a_written_report_reads_back(tmp_path, tools):
    report = _sanitize(tmp_path, _Extractor({"stderr": _DISPATCHED["stderr"] + _VGPR_RACE, "stdout": ""}))
    written = TypeAdapter(SanitizeReport).dump_python(report, mode="json")
    assert written["name"] == "sanitize"
    assert TypeAdapter(SanitizeReport).validate_python(written) == report


# A kernel reading `prefix`, updating `bank` in place and writing the output `normalized`, which dispatch
# allocates and the kernel overwrites: no value of it before the launch is worth replaying.
_THREE_POINTERS_HIP = """\
#include <hip/hip_runtime.h>
extern "C" __global__ void touch(const short *prefix, short *bank, short *normalized) {
    bank[threadIdx.x] += prefix[threadIdx.x];
    normalized[threadIdx.x] = bank[threadIdx.x];
}
"""
_TOUCH = """\
import struct

from aklr.core.jit import hsaco

from .codeobjects import TOUCH

_TOUCH = hsaco.Kernel(TOUCH, "touch")


def run(*, prefix, bank, normalized, **_):
    kernarg = struct.pack("<QQQ", prefix.data_ptr(), bank.data_ptr(), normalized.data_ptr())
    _TOUCH.launch((1,), (64,), kernarg, device=prefix.device)
"""


def _code_object(directory: Path) -> bytes:
    torch = pytest.importorskip("torch")
    if torch.version.hip is None:
        pytest.skip("needs a ROCm build of torch, which the hsaco builder launches code objects through")
    if shutil.which("hipcc") is None:
        pytest.skip("needs ROCm's hipcc to build the code object")
    source = directory / "touch.hip"
    source.write_text(_THREE_POINTERS_HIP)
    built = directory / "touch.co"
    for arch in ("gfx950", "gfx942"):
        done = subprocess.run(
            ["hipcc", f"--offload-arch={arch}", "--offload-device-only", "--no-gpu-bundle-output", "-O1"]
            + ["-o", str(built), str(source)],
            capture_output=True,
            check=False,
        )
        if done.returncode == 0:
            return built.read_bytes()
    pytest.skip("hipcc builds no code object for gfx950 or gfx942")


def test_a_capsule_keeps_the_values_of_inputs_and_not_of_outputs_dispatch_allocates(tmp_path):
    built = _code_object(tmp_path)
    schema = OpCase.of("attn_res@1.0").schema(
        _TOUCH, language="hsaco", other_sources={"codeobjects.py": f'"""touch."""\n\nTOUCH = {built!r}\n'}
    )
    schema_path = f"aklr/plugins/aiter/provider/attn_res/impls/hsaco/{schema.name}/{0:0>16}.json"
    (tmp_path / schema_path).parent.mkdir(parents=True)
    (tmp_path / schema_path).write_text(schema.schema_text())

    (extraction,) = Extraction.of_schema(tmp_path, schema_path, schema, tmp_path / "extracted", 0, 1, None)

    assert extraction.failure == ""
    assert {array["name"]: array["kind"] for array in extraction.launch["arrays"]} == {
        "prefix": "in",
        "bank": "out",
        "normalized": "out",
    }
    capsule = json.loads(Path(extraction.capsule_path).read_text())
    arrays = {array["name"]: array for array in capsule["arrays"]}
    assert arrays["prefix"]["blob_path"] is not None
    assert arrays["bank"]["blob_path"] is not None
    assert arrays["normalized"]["blob_path"] is None
    assert arrays["normalized"]["size_bytes"] == 4 * 256 * 2


# A Triton kernel reading a table its `run` makes, which is no tensor of the contract: out[:64] = table.
_TABLE_TRITON = """\
import torch
import triton
import triton.language as tl


@triton.jit
def copy_table(table, out, n: tl.constexpr):
    offsets = tl.arange(0, n)
    tl.store(out + offsets, tl.load(table + offsets))


def run(*, a, out, **_):
    table = torch.arange(1, 65, dtype=torch.bfloat16, device=a.device)
    copy_table[(1,)](table, out, 64)
"""


def test_a_tensor_the_kernel_reads_that_the_contract_does_not_name_is_captured_with_its_values(tmp_path):
    pytest.importorskip("triton")
    torch = pytest.importorskip("torch")
    if torch.version.hip is None:
        pytest.skip("needs a ROCm build of torch, whose HIP driver Triton compiles through")
    schema = OpCase.of("gemm@1.0").schema(_TABLE_TRITON, language="triton")
    schema_path = f"aklr/plugins/aiter/provider/gemm/impls/triton/{schema.name}/{0:0>16}.json"
    (tmp_path / schema_path).parent.mkdir(parents=True)
    (tmp_path / schema_path).write_text(schema.schema_text())

    (extraction,) = Extraction.of_schema(tmp_path, schema_path, schema, tmp_path / "extracted", 0, 1, None)

    assert extraction.failure == ""
    capsule = json.loads(Path(extraction.capsule_path).read_text())
    table = next(patch["array"] for patch in capsule["pointer_patches"] if patch["offset"] == 0)
    (array,) = [array for array in capsule["arrays"] if array["name"] == table]
    assert array["blob_path"] is not None
    expected = torch.arange(1, 65, dtype=torch.bfloat16).view(torch.uint8).numpy().tobytes()
    assert Path(array["blob_path"]).read_bytes() == expected
