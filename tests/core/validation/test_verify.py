# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from aklr.core.contract import semantics
from aklr.core.contract.op import OpContract
from aklr.core.platform.device import DeviceTarget
from aklr.core.validation import ValidationScope, VerifyReport, VerifyValidator
from aklr.core.validation.report import PlatformRecord
from aklr.core.validation.validators import escape
from aklr.core.validation.validators.verify import Extraction
from tests.op_case import OpCase

_PLATFORM = PlatformRecord("gfx950", "MI355X", 1, "7", "2", "3", "0.5")
_RULES = (
    "lds_race",
    "barrier_epoch",
    "pending_read",
    "lds_bounds",
    "lds_uninitialized_read",
    "global_bounds",
)
# `in` is 64 f32 at 0x10000..0x10100 and `out` 128 f32 at 0x20000..0x20200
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

# What `volta solve` 0.1.0 (ptx_verifier 886c9fd) prints: the check table of a run, then its conclusion.
_CHECKS = (
    "barrier epochs (named barriers) (Algorithm 1)",
    "barrier epochs (mbarrier phases) (Algorithm 1)",
    "mbarrier ordering (Algorithm 2)",
    "memory-conflict freedom (Algorithm 3)",
    "proxy ordering (Algorithm 4)",
    "tensor-operation ordering (Algorithms 5 and 6)",
    "resource lifetime (Algorithm 7)",
    "allocation order (PTX ISA tcgen05.alloc)",
    "allocation permit (PTX ISA tcgen05.relinquish_alloc_permit)",
    "mbarrier release order (phase chain)",
)
_WRITE_READ = """\
      MemoryConflict { kind: WriteRead, location: ByteLocation { space: Shared, addr: 256 }, earlier: EventId(67), later: EventId(136) }
        e67 async op 1   line 348: ds_write_b32 v1, v2
        e136 async op 2   line 352: ds_read_b32 v0, v0
      ... (125 more)
"""
_READ_WRITE = _WRITE_READ.replace("WriteRead", "ReadWrite")
_WAW_UNVERIFIED = (
    "waw-unverified: volta cannot compare concurrent write values or read liveness (checked by sanitize): "
)
_DUPLICATE_LOAD = """\
      MemoryConflict { kind: WriteWrite, location: ByteLocation { space: Shared, addr: 0 }, earlier: EventId(1), later: EventId(65) }
        e1 async op 0   line 90: buffer_load_dword v4, s[4:7], 0 offen lds
        e65 async op 1   line 90: buffer_load_dword v4, s[4:7], 0 offen lds
"""
_DUPLICATE_STORE = """\
      MemoryConflict { kind: WriteWrite, location: ByteLocation { space: Shared, addr: 0 }, earlier: EventId(9), later: EventId(10) }
        e9 async op 3   line 440: ds_write_b32 v21, v19
        e10 async op 3   line 440: ds_write_b32 v21, v19
"""
_STORE_RACE = (
    "wave 0 aborted at instruction 251: LDS race at 0x1a40: wave 0 lanes 3 and 4 both write it"
    " at instruction 251, in no specified order"
)
_LANGUAGES = ("triton", "flydsl", "hsaco")
_BARRIER = """\
      EpochViolation { barrier: SyncObjectId(0), generation: GenerationId(0), next: GenerationId(1), synchronization: EventId(70), operation: EventId(140), predecessor: Some(EventId(139)) }
        e70 generation 0  line 18: s_barrier
        e139 t1           line 19: ds_read_b32 v0, v0
        e140 t1           line 20: ds_write_b32 v1, v2
"""


def _log(failed: dict[str, str] | None = None, abort: str = "", deadlock: bool = False) -> str:
    """A run's output: the checks named in ``failed`` FAIL with those witnesses, the run stopped at ``abort``."""
    failed = failed or {}
    lines = ["kernel.s: AMD gfx950 kernel", "  time: 0.002s"]
    lines.append(f"  no outputs: {abort}" if abort else "  output 'out': 128 element(s) written")
    lines.append("kernel: graph verification")
    for check in _CHECKS:
        witness = next((w for name, w in failed.items() if check.startswith(name)), None)
        lines.append(f"  {check:<55} {'PASS' if witness is None else 'FAIL'}")
        lines += (witness or "").splitlines()
    if deadlock:
        lines.append("  trace: deadlock, 2 blocked thread(s)")
    reasons = ["the trace deadlocked"] * deadlock + [f"{name} failed" for name in failed]
    if reasons:
        conclusion = "REJECTED"
    elif abort:
        conclusion = "UNKNOWN"
        reasons = [f"the trace generator aborted, so the graph is only a prefix: {abort.partition(': ')[2]}"]
    else:
        conclusion = "VERIFIED"
    lines.append(f"GRAPH VERIFICATION: {conclusion} (no equivalence check requested)")
    return "\n".join(lines + [f"  {reason}" for reason in reasons]) + "\n"


_FAKE_VOLTA = """\
#!{python}
import pathlib, re, sys
if sys.argv[1] == "--help":
    print("The Volta PTX analysis engine.")
elif sys.argv[1] == "--version":
    print("volta 0.1.0")
else:
    log = pathlib.Path(sys.argv[2]).with_suffix(".log").read_text()
    print(log, end="")
    conclusion = re.search(r"^GRAPH VERIFICATION: (\\w+)", log, re.MULTILINE)
    sys.exit({{"VERIFIED": 0, "REJECTED": 1, "UNKNOWN": 2}}[conclusion[1]] if conclusion else 1)
"""


@pytest.fixture
def volta(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The volta binary, mocked on PATH: it prints the log written beside the ISA it is given."""
    directory = tmp_path / "bin"
    directory.mkdir()
    binary = directory / "volta"
    binary.write_text(_FAKE_VOLTA.format(python=sys.executable), encoding="utf-8")
    binary.chmod(0o755)
    monkeypatch.setenv("PATH", str(directory))
    return binary


def _schema(
    source: str | None = "def run(**_):\n    pass\n", n: int = 1, language: str = "flydsl"
) -> OpContract:
    """A gemm schema of a ``language`` kernel serving the workloads m=1..n; None: a definition, without sources."""
    case = OpCase.of("gemm@1.0")
    workloads = [
        case.contract.workload_for(case.point.model_copy(update={"axes": case.point.axes | {"m": m}}), {})
        for m in range(1, n + 1)
    ]
    kernel = {
        "language": language,
        "targets": [{"arch": "gfx950", "hardware": "MI355X"}],
        "requires": {"flydsl": ">=0"},
        "entry_point": "kernel.py::run",
        "sources": [] if source is None else [{"path": "kernel.py", "content": source}],
    }
    return case.contract.narrow(case.point, workloads=workloads, kernel=kernel)


class _Extractor:
    """The FlyDSL ISA extraction, mocked: each workload yields one kernel whose ISA is beside the log
    volta prints for it, or yields none, for the reason given."""

    def __init__(self, tmp_path: Path, log: str = "", failure: str = "", launch: dict | None = None) -> None:
        self.directory, self.log, self.failure = tmp_path, log, failure
        self.launch = launch or _LAUNCH
        self.extracted: list[tuple[str, int, int, str | None]] = []

    def __call__(self, root, schema_path, schema, directory, first, count, device) -> list[Extraction]:
        self.extracted.append((schema_path, first, count, device))
        extractions = []
        for workload in schema.workloads[first : first + count]:
            if self.failure:
                extractions.append(
                    Extraction(schema_path=schema_path, axes=workload.axes, failure=self.failure)
                )
                continue
            isa = self.directory / f"isa{len(self.extracted)}_{workload.axes['m']}.s"
            isa.write_text("\t.amdhsa_kernel exchange\n", encoding="utf-8")
            isa.with_suffix(".log").write_text(self.log, encoding="utf-8")
            extractions.append(
                Extraction(
                    schema_path=schema_path,
                    axes=workload.axes,
                    kernel="exchange",
                    isa_path=str(isa),
                    launch=self.launch,
                )
            )
        return extractions


def _verify(tmp_path: Path, extractor: _Extractor, *schemas: OpContract, devices=()) -> VerifyReport:
    paths = []
    for number, schema in enumerate(schemas or (_schema(),)):
        path = tmp_path / f"aklr/plugins/aiter/provider/gemm/impls/flydsl/{schema.name}/{number:0>16}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(schema.schema_text(), encoding="utf-8")
        paths.append(path)
    scope = ValidationScope(tmp_path, "1" * 40, None, tuple(paths), tuple(paths))
    return VerifyValidator(devices, extractor=extractor).run(scope, _PLATFORM)


def _statuses(report: VerifyReport) -> dict[str, str]:
    """The only extracted kernel's status under each rule."""
    (record,) = report.path_records
    return {verdict.rule: verdict.status for verdict in record.verdicts}


def _details(report: VerifyReport) -> dict[str, str]:
    (record,) = report.path_records
    return {verdict.rule: verdict.detail for verdict in record.verdicts}


def test_a_run_volta_verifies_proves_every_rule(tmp_path, volta):
    report = _verify(tmp_path, _Extractor(tmp_path, _log()))
    assert report.status == "passed"
    assert report.findings == ()
    assert _statuses(report) == dict.fromkeys(_RULES, "proved")
    assert report.tools == {"volta": "volta 0.1.0 at an unrecorded commit"}


@pytest.mark.parametrize(
    ("conflict", "kind"),
    [(_WRITE_READ, "WriteRead"), (_READ_WRITE, "ReadWrite")],
    ids=["read_after_write", "write_after_read"],
)
def test_a_read_and_a_write_of_lds_without_an_order_reject_the_race_rule_alone(
    tmp_path, volta, conflict, kind
):
    report = _verify(tmp_path, _Extractor(tmp_path, _log({"memory-conflict freedom": conflict})))
    assert report.status == "failed"
    assert _statuses(report) == dict.fromkeys(_RULES, "proved") | {"lds_race": "rejected"}
    (finding,) = report.findings
    assert finding.code == "isa_rejected"
    assert str(finding.workload) == "m=1"
    assert finding.detail == (
        f"VR1 lds_race exchange: {kind} conflict at Shared 0x100"
        " between `line 348: ds_write_b32 v1, v2` and `line 352: ds_read_b32 v0, v0`"
    )


def test_a_load_to_lds_two_waves_repeat_is_left_unchecked_for_sanitize(tmp_path, volta):
    report = _verify(tmp_path, _Extractor(tmp_path, _log({"memory-conflict freedom": _DUPLICATE_LOAD})))
    assert report.status == "passed"
    assert _statuses(report)["lds_race"] == "unchecked"
    assert _details(report)["lds_race"] == (
        _WAW_UNVERIFIED + "WriteWrite conflict at Shared 0x0"
        " between `line 90: buffer_load_dword v4, s[4:7], 0 offen lds` (async op 0)"
        " and `line 90: buffer_load_dword v4, s[4:7], 0 offen lds` (async op 1)"
    )
    markdown = "\n".join(line for block in report.markdown_blocks() for line in block.lines())
    assert f"| {escape('VR1 lds_race')} | {escape('waw-unverified')} | 1 |" in markdown


def test_an_lds_race_the_run_stopped_at_other_than_lanes_of_one_store_rejects_even_beside_a_duplicate_load(
    tmp_path, volta
):
    abort = "wave 1 aborted at instruction 7: LDS race at 0x1a40: waves 0 and 1 both write it, in no specified order"
    report = _verify(
        tmp_path, _Extractor(tmp_path, _log({"memory-conflict freedom": _DUPLICATE_LOAD}, abort))
    )
    assert report.status == "failed"
    assert _statuses(report)["lds_race"] == "rejected"
    assert _details(report)["lds_race"] == abort.partition("aborted at ")[2]


def test_a_failed_check_volta_lists_no_witness_for_is_rejected(tmp_path, volta):
    failed = {"memory-conflict freedom": "", "barrier epochs (named barriers)": ""}
    report = _verify(tmp_path, _Extractor(tmp_path, _log(failed)))
    assert report.status == "failed"
    statuses = _statuses(report)
    assert statuses["lds_race"] == statuses["barrier_epoch"] == "rejected"
    assert _details(report)["lds_race"] == "volta failed memory-conflict freedom without a witness"


def test_duplicate_loads_volta_lists_only_some_of_are_unchecked_and_say_so(tmp_path, volta):
    truncated = _DUPLICATE_LOAD + "      ... (2 more)\n"
    report = _verify(tmp_path, _Extractor(tmp_path, _log({"memory-conflict freedom": truncated})))
    assert report.status == "passed"
    assert _statuses(report)["lds_race"] == "unchecked"
    assert _details(report)["lds_race"].startswith("undecided: volta omitted 2 more conflicts after")


@pytest.mark.parametrize("language", _LANGUAGES)
def test_lanes_of_one_store_are_left_unchecked_for_sanitize_when_the_run_stopped_there(
    tmp_path, volta, language
):
    log = _log({"memory-conflict freedom": _DUPLICATE_STORE}, _STORE_RACE)
    report = _verify(tmp_path, _Extractor(tmp_path, log), _schema(language=language))
    assert report.status == "passed"
    assert _statuses(report)["lds_race"] == "unchecked"
    assert _details(report)["lds_race"] == (
        _WAW_UNVERIFIED + "WriteWrite conflict at Shared 0x0"
        " between `line 440: ds_write_b32 v21, v19` (async op 3)"
        " and `line 440: ds_write_b32 v21, v19` (async op 3); the run aborted at "
        + _STORE_RACE.partition("aborted at ")[2]
    )


@pytest.mark.parametrize(
    "store",
    [
        "ds_write_b128 v21, v[4:7]",
        "ds_write2_b64 v21, v[4:5], v[6:7] offset1:8",
        "ds_write2st64_b32 v21, v4, v5",
        "ds_write_b16_d16_hi v21, v4",
    ],
    ids=["b128", "write2-b64", "write2st64-b32", "b16-d16-hi"],
)
def test_lanes_of_one_store_of_any_width_are_left_unchecked_for_sanitize(tmp_path, volta, store):
    log = _log({"memory-conflict freedom": _DUPLICATE_STORE.replace("ds_write_b32 v21, v19", store)})
    report = _verify(tmp_path, _Extractor(tmp_path, log))
    assert report.status == "passed"
    assert _statuses(report)["lds_race"] == "unchecked"
    assert _details(report)["lds_race"].startswith(_WAW_UNVERIFIED + "WriteWrite conflict")


@pytest.mark.parametrize("language", _LANGUAGES)
def test_two_waves_storing_one_word_at_one_instruction_are_left_unchecked_for_sanitize(
    tmp_path, volta, language
):
    two_waves = _DUPLICATE_STORE.replace("e10 async op 3", "e10 async op 4")
    report = _verify(
        tmp_path,
        _Extractor(tmp_path, _log({"memory-conflict freedom": two_waves})),
        _schema(language=language),
    )
    assert report.status == "passed"
    assert _statuses(report)["lds_race"] == "unchecked"
    assert _details(report)["lds_race"] == (
        _WAW_UNVERIFIED + "WriteWrite conflict at Shared 0x0"
        " between `line 440: ds_write_b32 v21, v19` (async op 3)"
        " and `line 440: ds_write_b32 v21, v19` (async op 4)"
    )


def test_lanes_of_one_store_volta_lists_only_some_of_are_undecided(tmp_path, volta):
    truncated = _DUPLICATE_STORE + "      ... (29 more)\n"
    report = _verify(tmp_path, _Extractor(tmp_path, _log({"memory-conflict freedom": truncated})))
    assert report.status == "passed"
    assert _statuses(report)["lds_race"] == "unchecked"
    assert _details(report)["lds_race"].startswith(
        "undecided: volta omitted 29 more conflicts after WriteWrite"
    )


def test_two_waves_of_one_store_volta_lists_only_some_of_and_stops_at_are_undecided(tmp_path, volta):
    two_waves = _DUPLICATE_STORE.replace("e10 async op 3", "e10 async op 4") + "      ... (93 more)\n"
    report = _verify(
        tmp_path, _Extractor(tmp_path, _log({"memory-conflict freedom": two_waves}, _STORE_RACE))
    )
    assert report.status == "passed"
    assert _statuses(report)["lds_race"] == "unchecked"
    assert _details(report)["lds_race"].startswith(
        "undecided: volta omitted 93 more conflicts after WriteWrite"
    )


def test_a_duplicate_load_beside_a_duplicate_store_is_left_unchecked_for_sanitize(tmp_path, volta):
    failed = {"memory-conflict freedom": _DUPLICATE_STORE + _DUPLICATE_LOAD}
    report = _verify(tmp_path, _Extractor(tmp_path, _log(failed)))
    assert report.status == "passed"
    assert _statuses(report)["lds_race"] == "unchecked"
    assert _details(report)["lds_race"].startswith(_WAW_UNVERIFIED + "WriteWrite conflict at Shared 0x0")


@pytest.mark.parametrize("language", _LANGUAGES)
def test_a_store_race_the_run_stopped_at_with_no_conflict_listed_is_unchecked(tmp_path, volta, language):
    report = _verify(tmp_path, _Extractor(tmp_path, _log(abort=_STORE_RACE)), _schema(language=language))
    assert report.status == "passed"
    assert _statuses(report)["lds_race"] == "unchecked"
    assert _details(report)["lds_race"] == (
        _WAW_UNVERIFIED + "the run aborted at " + _STORE_RACE.partition("aborted at ")[2]
    )


@pytest.mark.parametrize(
    "race",
    [
        "LDS race at 0x1a40: waves 0 and 1 both write it, in no specified order",
        "LDS race at 0x1a40: wave 0 lanes 3 and 4 both write it at instruction 251, in no specified order;"
        " wave 1 reads it",
    ],
    ids=["hypothetical_two_waves", "hypothetical_trailing_text"],
)
def test_a_run_stopped_at_an_lds_race_other_than_lanes_of_one_store_is_rejected(tmp_path, volta, race):
    abort = f"wave 1 aborted at instruction 251: {race}"
    report = _verify(tmp_path, _Extractor(tmp_path, _log(abort=abort)))
    assert report.status == "failed"
    assert _statuses(report)["lds_race"] == "rejected"
    assert _details(report)["lds_race"] == abort.partition("aborted at ")[2]


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (
            "line 90: buffer_load_dword v4, s[4:7], 0 offen lds",
            "line 97: buffer_load_dword v5, s[4:7], 0 offen lds",
        ),
        # c11c9885: an unrolled loop stores its padding lanes to one dummy word (A_PAD_OFF) at each step.
        ("line 440: ds_write_b32 v21, v19", "line 463: ds_write_b32 v21, v20 offset:1024"),
    ],
    ids=["two_loads_to_lds", "two_unrolled_stores"],
)
def test_two_different_instructions_writing_one_lds_word_are_unchecked_never_proved(
    tmp_path, volta, first, second
):
    two_lines = (
        "      MemoryConflict { kind: WriteWrite, location: ByteLocation { space: Shared, addr: 0 },"
        " earlier: EventId(1), later: EventId(65) }\n"
        f"        e1 async op 0   {first}\n"
        f"        e65 async op 1   {second}\n"
    )
    report = _verify(tmp_path, _Extractor(tmp_path, _log({"memory-conflict freedom": two_lines})))
    assert report.status == "passed"
    assert report.findings == ()
    assert _statuses(report)["lds_race"] == "unchecked"
    assert _details(report)["lds_race"] == (
        _WAW_UNVERIFIED + f"WriteWrite conflict at Shared 0x0 between `{first}` and `{second}`"
    )


def test_two_different_stores_volta_lists_only_some_of_are_undecided(tmp_path, volta):
    two_lines = _DUPLICATE_STORE.replace(
        "e10 async op 3   line 440: ds_write_b32 v21, v19", "e10 async op 4   line 463: ds_write_b32 v21, v20"
    )
    report = _verify(
        tmp_path, _Extractor(tmp_path, _log({"memory-conflict freedom": two_lines + "      ... (7 more)\n"}))
    )
    assert report.status == "passed"
    assert _statuses(report)["lds_race"] == "unchecked"
    assert _details(report)["lds_race"].startswith(
        "undecided: volta omitted 7 more conflicts after WriteWrite"
    )


@pytest.mark.parametrize("conflict", [_WRITE_READ, _READ_WRITE], ids=["read_after_write", "write_after_read"])
def test_a_race_between_a_read_and_a_write_beside_a_duplicate_store_is_still_rejected(
    tmp_path, volta, conflict
):
    failed = {"memory-conflict freedom": _DUPLICATE_STORE + conflict.replace("      ... (125 more)\n", "")}
    report = _verify(tmp_path, _Extractor(tmp_path, _log(failed)))
    assert report.status == "failed"
    assert _statuses(report)["lds_race"] == "rejected"
    assert _details(report)["lds_race"].endswith(
        " conflict at Shared 0x100 between `line 348: ds_write_b32 v1, v2` and `line 352: ds_read_b32 v0, v0`"
    )


def test_a_barrier_generation_not_separated_from_the_next_rejects_the_barrier_rule(tmp_path, volta):
    failed = {"barrier epochs (named barriers)": _BARRIER}
    report = _verify(tmp_path, _Extractor(tmp_path, _log(failed)))
    assert _statuses(report) == dict.fromkeys(_RULES, "proved") | {"barrier_epoch": "rejected"}
    (finding,) = report.findings
    assert finding.detail == (
        "VR2 barrier_epoch exchange: generation 0 of barrier 0 is not separated from generation 1:"
        " `line 18: s_barrier`, `line 19: ds_read_b32 v0, v0`, `line 20: ds_write_b32 v1, v2`"
    )


def test_a_deadlocked_trace_rejects_the_barrier_rule(tmp_path, volta):
    report = _verify(tmp_path, _Extractor(tmp_path, _log(deadlock=True)))
    assert _statuses(report)["barrier_epoch"] == "rejected"
    assert _details(report)["barrier_epoch"] == "the trace deadlocked, 2 blocked thread(s)"


@pytest.mark.parametrize(
    ("abort", "rule", "number"),
    [
        pytest.param(
            "wave 0 aborted at instruction 7: vector register v2 in lane 0 has a pending load",
            "pending_read",
            3,
            id="vector_register_read_before_its_wait",
        ),
        pytest.param(
            "wave 0 aborted at instruction 5: scalar register s0 has a pending load",
            "pending_read",
            3,
            id="scalar_register_read_before_its_wait",
        ),
        pytest.param(
            "wave 1 aborted at instruction 8: LDS access at 0x100 is misaligned or outside the 256-byte allocation",
            "lds_bounds",
            4,
            id="lds_access_past_the_allocation",
        ),
        pytest.param(
            "wave 0 aborted at instruction 9: LDS access at 0xfc is misaligned or outside the 256-byte allocation",
            "lds_bounds",
            4,
            id="lds_access_running_past_the_allocation",
        ),
        pytest.param(
            "wave 1 aborted at instruction 6: 4-byte read at 0x10100 is not an element of an input array",
            "global_bounds",
            6,
            id="global_read_past_its_array",
        ),
        pytest.param(
            "wave 1 aborted at instruction 6: 4-byte write at 0x20200 is not an element of an output array",
            "global_bounds",
            6,
            id="global_write_past_its_array",
        ),
    ],
)
def test_a_run_that_stops_at_a_defect_rejects_its_rule_and_leaves_the_others_unchecked(
    tmp_path, volta, abort, rule, number
):
    report = _verify(tmp_path, _Extractor(tmp_path, _log(abort=abort)))
    assert report.status == "failed"
    assert _statuses(report) == dict.fromkeys(_RULES, "unchecked") | {rule: "rejected"}
    (finding,) = report.findings
    stopped = abort.removeprefix("wave 0 aborted at ").removeprefix("wave 1 aborted at ")
    assert finding.detail == f"VR{number} {rule} exchange: {stopped}"
    assert all(d.startswith("aborted: ") for r, d in _details(report).items() if r != rule)


# `in` and `out` are 129 bf16 each, 258 bytes: at 0x10000..0x10102 and 0x20000..0x20102; `ws` 64 i32 at 0x30000..0x30100
_ODD_BF16_LAUNCH = _LAUNCH | {
    "arrays": [
        {"name": "in", "kind": "in", "dtype": "bf16", "shape": [129]},
        {"name": "out", "kind": "out", "dtype": "bf16", "shape": [129]},
        {"name": "ws", "kind": "out", "dtype": "i32", "shape": [64]},
    ],
}


@pytest.mark.parametrize(
    ("abort", "status"),
    [
        pytest.param(
            "wave 0 aborted at instruction 6: 4-byte write at 0x20100 is not an element of an output array",
            "rejected",
            id="a_store_running_past_its_array_is_rejected",
        ),
        # Volta reports a 16-bit store it cannot place with the same words: this one is in bounds.
        pytest.param(
            "wave 0 aborted at instruction 6: 4-byte write at 0x300fe is not an element of an output array",
            "unchecked",
            id="a_16_bit_store_to_the_last_half_of_a_word_array_is_unchecked",
        ),
        # Volta reads whole words: a 16-bit load of the last element stops here too.
        pytest.param(
            "wave 0 aborted at instruction 6: 4-byte read at 0x10100 is not an element of an input array",
            "unchecked",
            id="a_load_running_past_its_array_is_unchecked",
        ),
    ],
)
def test_a_global_access_that_starts_in_an_array_and_runs_past_its_end(tmp_path, volta, abort, status):
    report = _verify(tmp_path, _Extractor(tmp_path, _log(abort=abort), launch=_ODD_BF16_LAUNCH))
    assert _statuses(report)["global_bounds"] == status


@pytest.mark.parametrize(
    "abort",
    [
        pytest.param(
            "wave 0 aborted at instruction 9: LDS access at 0x2 is misaligned or outside the 256-byte allocation",
            id="misaligned_lds_access_inside_the_allocation",
        ),
        pytest.param(
            "wave 0 aborted at instruction 6: 4-byte read at 0x20010 is not an element of an input array",
            id="read_of_an_output_array",
        ),
        pytest.param(
            "wave 0 aborted at instruction 6: 4-byte write at 0x10000 is not an element of an output array",
            id="write_of_an_input_array",
        ),
        pytest.param(
            "wave 0 aborted at instruction 7: 4-byte write at 0x0 is not an element of an output array",
            id="write_through_an_address_no_array_is_near",
        ),
        pytest.param(
            "wave 0 aborted at instruction 7: 4-byte read at 0x30000 is not an element of an input array",
            id="read_beyond_the_page_after_the_last_array",
        ),
        pytest.param(
            "wave 0 aborted at instruction 6: buffer access at byte offset 0xfe is partially out of range",
            id="buffer_access_partly_in_range",
        ),
        pytest.param(
            "wave 0 aborted at instruction 3: unsupported instruction", id="unsupported_instruction"
        ),
    ],
)
def test_a_run_that_stops_at_what_volta_does_not_model_is_unchecked(tmp_path, volta, abort):
    report = _verify(tmp_path, _Extractor(tmp_path, _log(abort=abort)))
    assert report.status == "passed"
    assert report.findings == ()
    assert _statuses(report) == dict.fromkeys(_RULES, "unchecked")
    stopped = abort.removeprefix("wave 0 aborted at ")
    assert set(_details(report).values()) == {f"aborted: {stopped}"}


def test_an_lds_word_read_before_any_write_is_unchecked_under_its_own_reason(tmp_path, volta):
    abort = "wave 0 aborted at instruction 10: LDS read at 0x100 of a word no wave has written"
    report = _verify(tmp_path, _Extractor(tmp_path, _log(abort=abort)))
    assert report.status == "passed"
    assert _statuses(report) == dict.fromkeys(_RULES, "unchecked")
    details = _details(report)
    assert details.pop("lds_uninitialized_read") == (
        "uninitialized-read: instruction 10: LDS read at 0x100 of a word no wave has written"
    )
    assert set(details.values()) == {
        "aborted: instruction 10: LDS read at 0x100 of a word no wave has written"
    }


def test_a_race_found_before_the_run_stopped_is_still_rejected(tmp_path, volta):
    abort = "wave 0 aborted at instruction 3: unsupported instruction"
    report = _verify(tmp_path, _Extractor(tmp_path, _log({"memory-conflict freedom": _WRITE_READ}, abort)))
    assert _statuses(report) == dict.fromkeys(_RULES, "unchecked") | {"lds_race": "rejected"}
    assert _details(report)["lds_race"].endswith(
        "; the run aborted at instruction 3: unsupported instruction"
    )


def test_a_launch_volta_cannot_run_is_unchecked(tmp_path, volta):
    log = "kernel.s: AMD gfx950 kernel\nerror: unsupported launch: AMD array `in` has 1-byte elements\n"
    report = _verify(tmp_path, _Extractor(tmp_path, log))
    assert report.status == "passed"
    assert _statuses(report) == dict.fromkeys(_RULES, "unchecked")
    assert set(_details(report).values()) == {
        "unsupported: unsupported launch: AMD array `in` has 1-byte elements"
    }


def test_an_invalid_schema_is_reported_and_the_others_still_verified(tmp_path, volta):
    invalid = tmp_path / "aklr/plugins/aiter/provider/gemm/impls/flydsl/broken/0000000000000000.json"
    invalid.parent.mkdir(parents=True)
    invalid.write_text("{}", encoding="utf-8")
    path = tmp_path / "aklr/plugins/aiter/provider/gemm/impls/flydsl/valid/0000000000000000.json"
    path.parent.mkdir(parents=True)
    path.write_text(_schema().schema_text(), encoding="utf-8")
    scope = ValidationScope(tmp_path, "1" * 40, None, (invalid, path), (invalid, path))
    report = VerifyValidator(extractor=_Extractor(tmp_path, _log())).run(scope, _PLATFORM)
    (finding,) = report.findings
    assert finding.code == "schema_invalid"
    assert finding.schema_path == scope.relative_path(invalid)
    assert _statuses(report) == dict.fromkeys(_RULES, "proved")


def test_without_volta_every_rule_is_unchecked(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    report = _verify(tmp_path, _Extractor(tmp_path, _log()))
    assert report.status == "passed"
    assert _statuses(report) == dict.fromkeys(_RULES, "unchecked")
    assert set(_details(report).values()) == {"no-volta: the volta binary is not on PATH"}


def test_a_workload_that_does_not_compile_is_unchecked_for_that_reason(tmp_path, volta):
    report = _verify(tmp_path, _Extractor(tmp_path, failure="requires: flydsl>=0.5"))
    assert report.status == "passed"
    assert _statuses(report) == dict.fromkeys(_RULES, "unchecked")
    assert set(_details(report).values()) == {"requires: flydsl>=0.5"}


def test_every_workload_of_every_kernel_is_compiled_and_a_definition_is_not(tmp_path, volta):
    extractor = _Extractor(tmp_path, _log())
    report = _verify(tmp_path, extractor, _schema(n=6), _schema(source=None), devices=(4, 5))
    assert len(report.path_records) == 6
    assert sorted(str(record.workload) for record in report.path_records) == [f"m={m}" for m in range(1, 7)]
    assert len({schema_path for schema_path, *_ in extractor.extracted}) == 1
    assert sorted((first, count) for _, first, count, _ in extractor.extracted) == [(0, 4), (4, 4)]
    assert {device for *_, device in extractor.extracted} == {"4", "5"}


def test_cpu_extraction_amortizes_imports_and_keeps_every_workload(tmp_path, volta):
    extractor = _Extractor(tmp_path, _log())
    report = _verify(tmp_path, extractor, _schema(n=17))
    assert len(extractor.extracted) == 2
    assert sorted(entry.workload.axes["m"] for entry in report.path_records) == list(range(1, 18))


def test_the_report_counts_each_rule_and_lists_what_was_rejected(tmp_path, volta):
    abort = "wave 0 aborted at instruction 7: vector register v2 in lane 0 has a pending load"
    report = _verify(tmp_path, _Extractor(tmp_path, _log(abort=abort)))
    lines = [line for block in report.markdown_blocks() for line in block.lines()]
    assert "| rule | proved | rejected | unchecked |" in lines
    assert "| VR3 pending&#95;read | 0 | 1 | 0 |" in lines
    assert "| VR1 lds&#95;race | 0 | 0 | 1 |" in lines
    assert "| VR1 lds&#95;race | aborted | 1 |" in lines
    assert any(line.startswith("| flydsl/") and "| VR3 pending&#95;read |" in line for line in lines)
    assert report.console_lines()[1] == "  proved 0, rejected 1, unchecked 5"


def test_a_written_report_reads_back(tmp_path, volta):
    report = _verify(tmp_path, _Extractor(tmp_path, _log({"memory-conflict freedom": _WRITE_READ})))
    written = TypeAdapter(VerifyReport).dump_python(report, mode="json")
    assert written["name"] == "verify"
    assert TypeAdapter(VerifyReport).validate_python(written) == report


def test_a_kernel_whose_isa_cannot_be_extracted_names_the_extraction_and_its_log(tmp_path):
    schema = OpCase.of("gemm@1.0").schema("raise RuntimeError('broken kernel')\n")
    schema_path = f"aklr/plugins/aiter/provider/gemm/impls/flydsl/{schema.name}/{0:0>16}.json"
    (tmp_path / schema_path).parent.mkdir(parents=True)
    (tmp_path / schema_path).write_text(schema.schema_text(), encoding="utf-8")
    (extraction,) = Extraction.of_schema(tmp_path, schema_path, schema, tmp_path / "extracted", 0, 1, None)
    assert extraction.kernel is None
    assert extraction.failure.startswith("extract: ")
    assert (tmp_path / "extracted" / "extractor.log").is_file()


def test_a_kernel_targeting_only_hardware_is_extracted_for_no_architecture(tmp_path):
    schema = OpCase.of("gemm@1.0").schema()
    schema = schema.model_copy(
        update={"kernel": schema.kernel.model_copy(update={"targets": (DeviceTarget(hardware="MI355X"),)})}
    )
    schema_path = f"aklr/plugins/aiter/provider/gemm/impls/flydsl/{schema.name}/{0:0>16}.json"
    (extraction,) = Extraction.of_schema(tmp_path, schema_path, schema, tmp_path / "extracted", 0, 1, None)
    assert extraction.kernel is None
    assert extraction.failure == "target: the kernel names no architecture to extract its ISA for"


# A Triton kernel copying the first elements of `a` to `out`.
_COPY_TRITON = """\
import triton
import triton.language as tl


@triton.jit
def copy(out, a, n, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    mask = offsets < n
    tl.store(out + offsets, tl.load(a + offsets, mask=mask), mask=mask)


def run(*, a, out, **_):
    copy[(1,)](out, a, min(a.numel(), out.numel()), BLOCK=64)
"""


def test_a_triton_kernel_is_extracted_with_its_code_object_and_the_tensors_it_is_handed(tmp_path):
    pytest.importorskip("triton")
    schema = OpCase.of("gemm@1.0").schema(_COPY_TRITON, language="triton")
    schema_path = f"aklr/plugins/aiter/provider/gemm/impls/triton/{schema.name}/{0:0>16}.json"
    (tmp_path / schema_path).parent.mkdir(parents=True)
    (tmp_path / schema_path).write_text(schema.schema_text())

    (extraction,) = Extraction.of_schema(tmp_path, schema_path, schema, tmp_path / "extracted", 0, 1, None)

    assert extraction.failure == ""
    assert extraction.kernel == "copy"
    assert ".amdhsa_kernel copy" in Path(extraction.isa_path).read_text()
    assert Path(extraction.code_object_path).is_file()
    assert extraction.launch["params"][:2] == [{"ptr": "out"}, {"ptr": "a"}]
    assert {array["name"]: array["kind"] for array in extraction.launch["arrays"]} == {
        "out": "out",
        "a": "in",
    }


def test_cpu_extraction_uses_the_declared_wave_size_without_a_cuda_device(tmp_path):
    pytest.importorskip("triton")
    source = _COPY_TRITON.replace("copy[(1,)]", 'copy[lambda args: (args["BLOCK"] // 32,)]').replace(
        "BLOCK=64)", "BLOCK=64, num_warps=2)"
    )
    schema = OpCase.of("gemm@1.0").schema(source, language="triton")
    target = DeviceTarget.from_names("gfx1100", "W7900")
    schema = schema.model_copy(update={"kernel": schema.kernel.model_copy(update={"targets": (target,)})})
    path = f"aklr/plugins/aiter/provider/gemm/impls/triton/{schema.name}/{0:0>16}.json"
    (tmp_path / path).parent.mkdir(parents=True)
    (tmp_path / path).write_text(schema.schema_text())
    (extraction,) = Extraction.of_schema(tmp_path, path, schema, tmp_path / "extracted", 0, 1, None)
    assert not extraction.failure
    assert extraction.launch["grid"] == [2, 1, 1]
    assert extraction.launch["block"] == [64, 1, 1]


def test_a_wrapper_querying_the_active_triton_driver_requires_the_runtime(tmp_path, rocjitsu):
    pytest.importorskip("triton")
    if pytest.importorskip("torch").cuda.is_available():
        pytest.skip("requires a CPU host")
    calls, _ = rocjitsu
    source = _COPY_TRITON.replace(
        "    copy[", "    triton.runtime.driver.active.get_current_device()\n    copy["
    )
    schema = _schema(source, language="triton")
    path = f"aklr/plugins/aiter/provider/gemm/impls/triton/{schema.name}/{0:0>16}.json"
    (tmp_path / path).parent.mkdir(parents=True)
    (tmp_path / path).write_text(schema.schema_text())

    records = Extraction.of_schema(tmp_path, path, schema, tmp_path / "out", 0, 1, None)

    assert all(not record.launch for record in records)
    assert any(record.needs_runtime for record in records)
    assert len(calls.read_text().splitlines()) == 1


# Two pointers and the work dimension, so its code object lists `hidden_grid_dims`.
_TWO_POINTERS_HIP = """\
#include <hip/hip_runtime.h>
extern "C" __device__ unsigned __ockl_get_work_dim(void);
extern "C" __global__ void copy(const float *a, float *b) {
    b[threadIdx.x] = a[threadIdx.x] + (float)__ockl_get_work_dim();
}
"""
# One scratch tensor at both pointers, on a one-dimensional grid; kept alive for the extractor to find.
_ONE_SCRATCH_TWICE = """\
import struct

import torch

from aklr.core.jit import hsaco

from .codeobjects import COPY

_COPY = hsaco.Kernel(COPY, "copy")
_SCRATCH = []


def run(*, a, **_):
    _SCRATCH.append(torch.zeros(64, dtype=torch.float32, device=a.device))
    pointer = _SCRATCH[-1].data_ptr()
    _COPY.launch((4,), (64,), struct.pack("<QQ", pointer, pointer), device=a.device)
"""


def _word_at(params, offset):
    at = 0
    for param in params:
        if at == offset:
            return param
        at += 8 if "ptr" in param else 4
    raise LookupError(offset)


def _copy_code_object(tmp_path):
    source = tmp_path / "copy.hip"
    source.write_text(_TWO_POINTERS_HIP)
    built = tmp_path / "copy.co"
    subprocess.run(
        ["hipcc", "--offload-arch=gfx950", "--offload-device-only", "--no-gpu-bundle-output", "-O1"]
        + ["-o", str(built), str(source)],
        check=True,
        capture_output=True,
    )
    return built


@pytest.mark.skipif(shutil.which("hipcc") is None, reason="needs ROCm's hipcc to build the code object")
def test_a_launch_is_laid_out_as_the_hip_runtime_passes_it(tmp_path):
    built = _copy_code_object(tmp_path)
    schema = OpCase.of("gemm@1.0").schema(
        _ONE_SCRATCH_TWICE,
        language="hsaco",
        other_sources={"codeobjects.py": f'"""The copy kernel."""\n\nCOPY = {built.read_bytes()!r}\n'},
    )
    schema_path = f"aklr/plugins/aiter/provider/gemm/impls/hsaco/{schema.name}/{0:0>16}.json"
    (tmp_path / schema_path).parent.mkdir(parents=True)
    (tmp_path / schema_path).write_text(schema.schema_text())

    (extraction,) = Extraction.of_schema(tmp_path, schema_path, schema, tmp_path / "extracted", 0, 1, None)

    assert extraction.failure == ""
    params = extraction.launch["params"]
    # One address is one array, wherever it is passed.
    assert _word_at(params, 0) == _word_at(params, 8)
    assert len(extraction.launch["arrays"]) == 1
    # The HIP runtime launches every kernel as a three-dimensional NDRange (ROCm/clr hipamd/src/hip_module.cpp)
    # and passes its dimension count as `hidden_grid_dims`, at offset 80 of this kernel's arguments.
    assert _word_at(params, 80) == {"int": 3}
    # Sanitize replays the launch from its code object and a capsule: the explicit arguments, with the
    # one scratch array's device address patched in at both pointers.
    assert extraction.arch == "gfx950"
    assert Path(extraction.code_object_path).read_bytes() == built.read_bytes()
    capsule = json.loads(Path(extraction.capsule_path).read_text())
    assert (capsule["kernel"], capsule["arch"], capsule["grid"], capsule["block"]) == (
        "copy",
        "gfx950",
        [4, 1, 1],
        [64, 1, 1],
    )
    assert capsule["code_object_path"] == extraction.code_object_path
    assert len(bytes.fromhex(capsule["kernarg_hex"])) == 16
    (array,) = capsule["arrays"]
    assert array["size_bytes"] == 64 * 4
    assert capsule["pointer_patches"] == [
        {"offset": 0, "array": array["name"], "byte_offset": 0},
        {"offset": 8, "array": array["name"], "byte_offset": 0},
    ]


# `a` copied to a scratch tensor of the call's own, freed when it returns.
_INTO_A_SCRATCH = """\
import struct

import torch

from aklr.core.jit import hsaco

from .codeobjects import COPY

_COPY = hsaco.Kernel(COPY, "copy")


def run(*, a, **_):
    scratch = torch.empty(64, dtype=torch.float32, device=a.device)
    _COPY.launch((1,), (64,), struct.pack("<QQ", a.data_ptr(), scratch.data_ptr()), device=a.device)
"""


@pytest.mark.skipif(shutil.which("hipcc") is None, reason="needs ROCm's hipcc to build the code object")
def test_a_scratch_tensor_freed_after_its_launch_is_replayed_as_a_workspace(tmp_path):
    built = _copy_code_object(tmp_path)
    schema = OpCase.of("gemm@1.0").schema(
        _INTO_A_SCRATCH,
        language="hsaco",
        other_sources={"codeobjects.py": f'"""The copy kernel."""\n\nCOPY = {built.read_bytes()!r}\n'},
    )
    schema_path = f"aklr/plugins/aiter/provider/gemm/impls/hsaco/{schema.name}/{0:0>16}.json"
    (tmp_path / schema_path).parent.mkdir(parents=True)
    (tmp_path / schema_path).write_text(schema.schema_text())

    (extraction,) = Extraction.of_schema(tmp_path, schema_path, schema, tmp_path / "extracted", 0, 1, None)

    assert extraction.failure == ""
    assert _word_at(extraction.launch["params"], 0) == {"ptr": "a"}
    assert _word_at(extraction.launch["params"], 8) == {"ptr": "workspace8"}
    assert {"name": "workspace8", "kind": "out", "dtype": "i32", "shape": [64]} in extraction.launch["arrays"]
    capsule = json.loads(Path(extraction.capsule_path).read_text())
    assert {"offset": 8, "array": "workspace8", "byte_offset": 0} in capsule["pointer_patches"]


# rocjitsu, mocked: it logs its arguments and runs the program after `--`, emulating no GPU.
_FAKE_ROCJITSU = """\
#!{python}
import os, sys
with open({calls!r}, "a", encoding="utf-8") as calls:
    calls.write(" ".join(sys.argv[1:]) + "\\n")
program = sys.argv[sys.argv.index("--") + 1 :]
os.execv(program[0], program)
"""


@pytest.fixture
def rocjitsu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """rocjitsu, mocked on PATH with its gfx950 config: the file it logs its calls to, and that config."""
    binary = tmp_path / "rocjitsu/bin/rocjitsu"
    binary.parent.mkdir(parents=True)
    calls = tmp_path / "rocjitsu.calls"
    binary.write_text(_FAKE_ROCJITSU.format(python=sys.executable, calls=str(calls)), encoding="utf-8")
    binary.chmod(0o755)
    config = tmp_path / "rocjitsu/share/rocjitsu/configs/gfx950_mi350x.json"
    config.parent.mkdir(parents=True)
    config.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("PATH", f"{binary.parent}{os.pathsep}{os.environ['PATH']}")
    return calls, config


def test_a_hip_kernel_is_extracted_on_the_gpu_rocjitsu_emulates_and_fails_without_one(tmp_path, rocjitsu):
    calls, config = rocjitsu
    schema = OpCase.of("gemm@1.0").schema("this is no HIP\n", language="hip")
    schema_path = f"aklr/plugins/aiter/provider/gemm/impls/hip/{schema.name}/{0:0>16}.json"
    (tmp_path / schema_path).parent.mkdir(parents=True)
    (tmp_path / schema_path).write_text(schema.schema_text())

    (extraction,) = Extraction.of_schema(tmp_path, schema_path, schema, tmp_path / "extracted", 0, 1, None)

    assert extraction.failure == "extract: RuntimeError: the emulated GPU is not available"
    (call,) = calls.read_text().splitlines()
    assert call.split()[:4] == ["--config", str(config.resolve()), "--", sys.executable]


@pytest.mark.skipif(shutil.which("hipcc") is None, reason="needs ROCm's hipcc")
def test_verify_compiles_hip_before_the_device_is_available_for_launch(tmp_path, rocjitsu):
    from aklr.core import aot
    from tests.op_case import HIP_GEMM_KERNEL_SOURCE

    calls, _ = rocjitsu
    schema = OpCase.of("gemm@1.0").schema(HIP_GEMM_KERNEL_SOURCE, language="hip")
    path = tmp_path / f"aklr/plugins/aiter/provider/gemm/impls/hip/{schema.name}/{0:0>16}.json"
    path.parent.mkdir(parents=True)
    path.write_text(schema.schema_text())
    scope = ValidationScope(tmp_path, "1" * 40, None, (path,), (path,))
    report = VerifyValidator(n_workers=1).run(scope, _PLATFORM)
    assert report.path_records and calls.exists()
    compiler = aot.AOTBackend.resolve("hip")(schema.kernel.targets[0])
    assert compiler.compile(schema).status == "cached"


# Record which process queries the GPU emulated by rocjitsu.
_ONE_EMULATED_GPU = """\
import os

import torch

parent_pid = os.getpid()


def is_available():
    with open({events!r}, "a", encoding="utf-8") as events:
        events.write("child\\n" if os.getpid() != parent_pid else "parent\\n")
    return True


torch.cuda.is_available = is_available
"""


def test_only_the_workload_queries_the_emulated_gpu_in_a_process_that_may_use_it(
    tmp_path, rocjitsu, monkeypatch
):
    events = tmp_path / "gpu.events"
    site = tmp_path / "emulated"
    site.mkdir()
    (site / "sitecustomize.py").write_text(_ONE_EMULATED_GPU.format(events=str(events)), encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(site), prepend=os.pathsep)
    schema = OpCase.of("gemm@1.0").schema("this is no HIP\n", language="hip")
    schema_path = f"aklr/plugins/aiter/provider/gemm/impls/hip/{schema.name}/{0:0>16}.json"
    (tmp_path / schema_path).parent.mkdir(parents=True)
    (tmp_path / schema_path).write_text(schema.schema_text())

    Extraction.of_schema(tmp_path, schema_path, schema, tmp_path / "extracted", 0, 1, None)

    queries = events.read_text(encoding="utf-8").splitlines()
    assert "parent" not in queries
    assert "child" in queries


def test_offline_triton_extracts_every_launch_without_emulating_input_generation(
    tmp_path, rocjitsu, monkeypatch
):
    pytest.importorskip("triton")
    calls, _ = rocjitsu
    (tmp_path / "sitecustomize.py").write_text(
        "from aklr.core.validation.validators._extract import _launch\n_launch.CAPSULE_LIMIT_BYTES = 1\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)
    schema = _schema(_COPY_TRITON, n=3, language="triton")
    path = f"aklr/plugins/aiter/provider/gemm/impls/triton/{schema.name}/{0:0>16}.json"
    (tmp_path / path).parent.mkdir(parents=True)
    (tmp_path / path).write_text(schema.schema_text())
    records = Extraction.of_schema(tmp_path, path, schema, tmp_path / "out", 0, 3, None)
    assert [r.axes for r in records] == [dict(w.axes) for w in schema.workloads]
    assert all(r.kernel == "copy" and r.launch and not r.failure for r in records), records
    assert not calls.exists()


def test_one_triton_specialization_keeps_each_workloads_grid(tmp_path):
    pytest.importorskip("triton")
    source = _COPY_TRITON.replace("copy[(1,)]", "copy[(a.shape[0],)]").replace(
        "min(a.numel(), out.numel())", "16"
    )
    schema = _schema(source, n=3, language="triton")
    path = f"aklr/plugins/aiter/provider/gemm/impls/triton/{schema.name}/{0:0>16}.json"
    (tmp_path / path).parent.mkdir(parents=True)
    (tmp_path / path).write_text(schema.schema_text())
    records = Extraction.of_schema(tmp_path, path, schema, tmp_path / "out", 0, 3, None, replay=False)
    assert [record.launch["grid"] for record in records] == [[1, 1, 1], [2, 1, 1], [3, 1, 1]]
    assert len({record.code_object_path for record in records}) == 1
    assert all(Path(record.code_object_path).is_file() for record in records)


def test_a_replayable_input_needs_device_rng_even_if_the_launch_can_be_captured_offline(tmp_path, rocjitsu):
    pytest.importorskip("triton")
    calls, _ = rocjitsu
    schema = _schema(_COPY_TRITON, language="triton")
    path = f"aklr/plugins/aiter/provider/gemm/impls/triton/{schema.name}/{0:0>16}.json"
    (tmp_path / path).parent.mkdir(parents=True)
    (tmp_path / path).write_text(schema.schema_text())
    records = Extraction.of_schema(tmp_path, path, schema, tmp_path / "out", 0, 1, None)
    assert any(item.launch for item in records)
    assert not any(item.capsule_path for item in records)
    assert len(calls.read_text().splitlines()) == 1


def test_verify_alone_does_not_generate_device_inputs_for_replay(tmp_path, rocjitsu):
    pytest.importorskip("triton")
    from aklr.core.validation import validate

    calls, _ = rocjitsu
    schema = _schema(_COPY_TRITON, language="triton")
    path = tmp_path / f"aklr/plugins/aiter/provider/gemm/impls/triton/{schema.name}/{0:0>16}.json"
    path.parent.mkdir(parents=True)
    path.write_text(schema.schema_text())
    scope = ValidationScope(tmp_path, "1" * 40, None, (path,), (path,))
    report = validate(scope, [VerifyValidator(n_workers=1)])
    (record,) = report.validators[0].path_records
    assert record.kernel == "copy"
    assert not calls.exists()


def test_without_rocjitsu_a_hip_kernel_is_extracted_without_an_emulated_gpu(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.chdir("/")
    schema = OpCase.of("gemm@1.0").schema("this is no HIP\n", language="hip")
    schema_path = f"aklr/plugins/aiter/provider/gemm/impls/hip/{schema.name}/{0:0>16}.json"
    (tmp_path / schema_path).parent.mkdir(parents=True)
    (tmp_path / schema_path).write_text(schema.schema_text())

    (extraction,) = Extraction.of_schema(tmp_path, schema_path, schema, tmp_path / "extracted", 0, 1, None)

    assert extraction.failure.startswith("extract: ")


# A FlyDSL kernel handed raw pointers (`from_c_void_p`), as the committed GEMMs are: out[:8] = a[:8].
_RAW_POINTER_FLYDSL = """\
import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.compiler import from_c_void_p
from flydsl.expr import rocdl
from flydsl.expr.typing import T


def _rsrc(pointer):
    return rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(pointer, 16))


@flyc.kernel(known_block_size=[64, 1, 1])
def copy8(out: fx.Pointer, a: fx.Pointer):
    data = rocdl.raw_ptr_buffer_load(T.bf16x8, _rsrc(a), 0, 0)
    rocdl.raw_ptr_buffer_store(fx.arith.unwrap(data), _rsrc(out), fx.Int32(0).ir_value(), fx.Int32(0).ir_value())


@flyc.jit
def launch(out: fx.Pointer, a: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
    copy8(out, a).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)


def _pointer(tensor):
    return from_c_void_p(fx.BFloat16, tensor.data_ptr(), assumed_align=16)


def run(*, a, out, **_):
    launch(_pointer(out), _pointer(a), fx.Stream(torch.cuda.current_stream(a.device) if a.is_cuda else None))
"""


def test_flydsl_run_only_reuses_the_binary_and_binds_the_new_launch(tmp_path, monkeypatch):
    pytest.importorskip("flydsl", minversion="0.5")
    cache = tmp_path / "cache"
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(cache))
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "1")
    (first,) = _extracted(tmp_path / "build", _COMPUTED_LAUNCH_FLYDSL)
    assert not first.failure and first.launch["grid"] == [7, 1, 1]
    assert list(cache.rglob("*.pkl"))
    monkeypatch.setenv("FLYDSL_RUNTIME_RUN_ONLY", "1")
    (second,) = _extracted(
        tmp_path / "reuse", _COMPUTED_LAUNCH_FLYDSL.replace(", 3, fx.Stream", ", 4, fx.Stream")
    )
    assert not second.failure and second.launch["grid"] == [9, 1, 1]
    assert second.launch["params"][:3] == [{"ptr": "out"}, {"ptr": "a"}, {"int": 5}]
    assert Path(first.code_object_path).read_bytes() == Path(second.code_object_path).read_bytes()
    assert Path(first.isa_path).read_bytes() == Path(second.isa_path).read_bytes()


def test_flydsl_binds_integer_addresses_only_on_the_live_launcher_branch(tmp_path):
    pytest.importorskip("flydsl")
    source = (
        _RAW_POINTER_FLYDSL.split("def run(")[0]
        .replace("out: fx.Pointer, a: fx.Pointer", "out: fx.Int64, a: fx.Int64")
        .replace(
            "def _rsrc(pointer):",
            "def _rsrc(pointer):\n"
            "    pointer = fx.inttoptr(fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Global, 16), pointer)",
        )
        .replace("stream: fx.Stream =", "enabled: fx.Int32, stream: fx.Stream =")
        .replace("    copy8(out, a).launch", "    if enabled != 0:\n        copy8(out, a).launch")
    )
    source += """
def run(*, a, out, **_):
    stream = fx.Stream(torch.cuda.current_stream(a.device) if a.is_cuda else None)
    compiled = flyc.compile(launch, 0, 0, 0, stream)
    compiled(out.data_ptr(), a.data_ptr(), 1, stream)
"""
    records = _extracted(tmp_path, source)
    assert not records[0].failure, records[0].failure
    (record,) = records
    assert record.launch["params"][:2] == [{"ptr": "out"}, {"ptr": "a"}]
    assert {p["array"] for p in json.loads(Path(record.capsule_path).read_text())["pointer_patches"]} == {
        "out",
        "a",
    }
    scratch = source.replace(
        "compiled(out.data_ptr(), a.data_ptr(), 1, stream)",
        "scratch = torch.empty(256, dtype=torch.uint8, device=a.device)\n"
        "    base = scratch.data_ptr()\n"
        "    compiled(base + 128, base + 64, 1, stream)",
    )
    (aliased,) = _extracted(tmp_path / "scratch", scratch)
    capsule = json.loads(Path(aliased.capsule_path).read_text())
    (storage,) = capsule["arrays"]
    assert storage["size_bytes"] == 256
    assert capsule["pointer_patches"] == [
        {"offset": 0, "array": storage["name"], "byte_offset": 128},
        {"offset": 8, "array": storage["name"], "byte_offset": 64},
    ]


def test_a_flydsl_kernel_handed_raw_pointers_is_extracted_with_the_tensors_they_point_at(tmp_path):
    pytest.importorskip("flydsl")
    schema = OpCase.of("gemm@1.0").schema(_RAW_POINTER_FLYDSL)
    schema_path = f"aklr/plugins/aiter/provider/gemm/impls/flydsl/{schema.name}/{0:0>16}.json"
    (tmp_path / schema_path).parent.mkdir(parents=True)
    (tmp_path / schema_path).write_text(schema.schema_text())

    (extraction,) = Extraction.of_schema(tmp_path, schema_path, schema, tmp_path / "extracted", 0, 1, None)

    assert extraction.failure == ""
    assert extraction.kernel.startswith("copy8")
    assert extraction.launch["params"][:2] == [{"ptr": "out"}, {"ptr": "a"}]
    inputs = _drawn_inputs(schema)
    assert next(a["shape"] for a in extraction.launch["arrays"] if a["name"] == "a") == list(
        inputs["a"].shape
    )
    assert {array["name"]: array["kind"] for array in extraction.launch["arrays"]} == {
        "out": "out",
        "a": "in",
    }


def test_a_narrow_view_keeps_the_input_extent_and_replay_bytes(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("flydsl")
    source = (
        _RAW_POINTER_FLYDSL.replace("a: fx.Pointer", "a: fx.Tensor")
        .replace("_rsrc(a)", "_rsrc(fx.get_iter(a))")
        .replace("_pointer(a), fx.Stream", "torch.as_strided(a, (1,), (1,)), fx.Stream")
    )
    expected = _drawn_inputs(OpCase.of("gemm@1.0").schema(source))["a"]
    (record,) = _extracted(tmp_path, source)
    assert not record.failure, record.failure
    array = next(a for a in record.launch["arrays"] if a["name"] == "a")
    assert array["shape"] == [expected.numel()]
    capsule = json.loads(Path(record.capsule_path).read_text())
    blob = next(a for a in capsule["arrays"] if a["name"] == "a")
    assert blob["size_bytes"] == expected.nbytes
    assert Path(blob["blob_path"]).read_bytes() == expected.view(torch.uint8).numpy().tobytes()


def test_replay_uses_one_input_for_two_views_at_different_offsets(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    source = _COPY_TRITON.replace("out, a, min(a.numel(), out.numel())", "a.flatten()[8:], a, a.numel() - 8")
    schema = OpCase.of("gemm@1.0").schema(source, language="triton")
    path = f"aklr/plugins/aiter/provider/gemm/impls/triton/{schema.name}/{0:0>16}.json"
    (tmp_path / path).parent.mkdir(parents=True)
    (tmp_path / path).write_text(schema.schema_text())
    (record,) = Extraction.of_schema(tmp_path, path, schema, tmp_path / "out", 0, 1, None)
    assert not record.failure
    capsule = json.loads(Path(record.capsule_path).read_text())
    (array,) = capsule["arrays"]
    expected = _drawn_inputs(schema)["a"]
    assert Path(array["blob_path"]).read_bytes() == expected.view(torch.uint8).numpy().tobytes()
    assert capsule["pointer_patches"] == [
        {"offset": 0, "array": array["name"], "byte_offset": 8 * expected.element_size()},
        {"offset": 8, "array": array["name"], "byte_offset": 0},
    ]


# The launcher computes the grid and a kernel argument from its own runtime argument, as the committed
# attention and MLA kernels do: grid (2n+1, 1, 1) and count n+1.
_COMPUTED_LAUNCH_FLYDSL = (
    _RAW_POINTER_FLYDSL.replace(
        "def copy8(out: fx.Pointer, a: fx.Pointer):",
        "def copy8(out: fx.Pointer, a: fx.Pointer, count: fx.Int32):",
    )
    .replace(
        """def launch(out: fx.Pointer, a: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
    copy8(out, a).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)""",
        """def launch(out: fx.Pointer, a: fx.Pointer, n: fx.Int32, stream: fx.Stream = fx.Stream(None)):
    copy8(out, a, n + 1).launch(grid=(n * 2 + 1, 1, 1), block=(64, 1, 1), stream=stream)""",
    )
    .replace(
        "launch(_pointer(out), _pointer(a), fx.Stream(", "launch(_pointer(out), _pointer(a), 3, fx.Stream("
    )
)


def test_a_flydsl_launch_its_launcher_computes_is_extracted_with_the_computed_values(tmp_path):
    pytest.importorskip("flydsl")
    assert _COMPUTED_LAUNCH_FLYDSL.count("n + 1") == 1 and ", 3, fx.Stream(" in _COMPUTED_LAUNCH_FLYDSL
    schema = OpCase.of("gemm@1.0").schema(_COMPUTED_LAUNCH_FLYDSL)
    schema_path = f"aklr/plugins/aiter/provider/gemm/impls/flydsl/{schema.name}/{0:0>16}.json"
    (tmp_path / schema_path).parent.mkdir(parents=True)
    (tmp_path / schema_path).write_text(schema.schema_text())

    (extraction,) = Extraction.of_schema(tmp_path, schema_path, schema, tmp_path / "extracted", 0, 1, None)

    assert extraction.failure == ""
    assert (extraction.launch["grid"], extraction.launch["block"]) == ([7, 1, 1], [64, 1, 1])
    assert extraction.launch["params"][:3] == [{"ptr": "out"}, {"ptr": "a"}, {"int": 4}]


# The launcher compiled once on example tensors and then called on the call's own, as the committed GEMMs do.
_COMPILED_ONCE_FLYDSL = _RAW_POINTER_FLYDSL.replace(
    """def run(*, a, out, **_):
    launch(_pointer(out), _pointer(a), fx.Stream(torch.cuda.current_stream(a.device) if a.is_cuda else None))""",
    """def run(*, a, out, **_):
    examples = torch.empty_like(out), torch.empty_like(a)
    compiled = flyc.compile(launch, *map(_pointer, examples), fx.Stream(torch.cuda.current_stream(a.device) if a.is_cuda else None))
    del examples
    compiled(_pointer(out), _pointer(a), fx.Stream(torch.cuda.current_stream(a.device) if a.is_cuda else None))""",
)


def test_a_flydsl_launcher_compiled_on_examples_is_extracted_at_its_compile_and_at_its_call(tmp_path):
    pytest.importorskip("flydsl")
    assert "compiled(_pointer(out)" in _COMPILED_ONCE_FLYDSL
    schema = OpCase.of("gemm@1.0").schema(_COMPILED_ONCE_FLYDSL)
    schema_path = f"aklr/plugins/aiter/provider/gemm/impls/flydsl/{schema.name}/{0:0>16}.json"
    (tmp_path / schema_path).parent.mkdir(parents=True)
    (tmp_path / schema_path).write_text(schema.schema_text())

    at_compile, at_call = Extraction.of_schema(
        tmp_path, schema_path, schema, tmp_path / "extracted", 0, 1, None
    )

    # flyc.compile launches on live pointers: the examples, then the call's own tensors.
    assert (at_compile.failure, at_call.failure) == ("", "")
    assert [a["name"] for a in at_compile.launch["arrays"]] == ["workspace0", "workspace8"]
    assert at_call.launch["params"][:2] == [{"ptr": "out"}, {"ptr": "a"}]


def test_explicit_compile_only_on_live_arguments_records_only_the_subsequent_call(tmp_path):
    pytest.importorskip("flydsl", minversion="0.5.3")
    source = _COMPILED_ONCE_FLYDSL.replace(
        "else None))\n    del examples", "else None), compile_only=True)\n    del examples"
    )
    assert "compile_only=True" in source
    (record,) = _extracted(tmp_path, source)
    assert not record.failure
    assert record.launch["params"][:2] == [{"ptr": "out"}, {"ptr": "a"}]


# A null raw pointer, as a launcher passes for an absent optional tensor.
_NULL_POINTER_FLYDSL = _RAW_POINTER_FLYDSL.replace(
    "launch(_pointer(out), _pointer(a), fx.Stream(",
    "launch(_pointer(out), from_c_void_p(fx.BFloat16, 0, assumed_align=16), fx.Stream(",
)


def test_a_null_raw_pointer_is_passed_as_zero_bytes_and_no_array(tmp_path):
    pytest.importorskip("flydsl")
    assert "from_c_void_p(fx.BFloat16, 0," in _NULL_POINTER_FLYDSL
    schema = OpCase.of("gemm@1.0").schema(_NULL_POINTER_FLYDSL)
    schema_path = f"aklr/plugins/aiter/provider/gemm/impls/flydsl/{schema.name}/{0:0>16}.json"
    (tmp_path / schema_path).parent.mkdir(parents=True)
    (tmp_path / schema_path).write_text(schema.schema_text())

    (extraction,) = Extraction.of_schema(tmp_path, schema_path, schema, tmp_path / "extracted", 0, 1, None)

    assert extraction.failure == ""
    assert extraction.launch["params"][:3] == [{"ptr": "out"}, {"int": 0}, {"int": 0}]
    assert [array["name"] for array in extraction.launch["arrays"]] == ["out"]


# A raw pointer to a scratch tensor the call frees before it returns.
_FREED_SCRATCH_FLYDSL = _RAW_POINTER_FLYDSL.replace(
    """def run(*, a, out, **_):
    launch(_pointer(out), _pointer(a), fx.Stream(torch.cuda.current_stream(a.device) if a.is_cuda else None))""",
    """def run(*, a, out, **_):
    scratch = torch.empty(4096, dtype=torch.bfloat16, device=a.device)
    launch(_pointer(out), _pointer(scratch), fx.Stream(torch.cuda.current_stream(a.device) if a.is_cuda else None))
    del scratch""",
)


def test_a_raw_pointer_is_resolved_to_the_tensor_it_points_at_when_launched(tmp_path):
    pytest.importorskip("flydsl")
    assert "del scratch" in _FREED_SCRATCH_FLYDSL
    schema = OpCase.of("gemm@1.0").schema(_FREED_SCRATCH_FLYDSL)
    schema_path = f"aklr/plugins/aiter/provider/gemm/impls/flydsl/{schema.name}/{0:0>16}.json"
    (tmp_path / schema_path).parent.mkdir(parents=True)
    (tmp_path / schema_path).write_text(schema.schema_text())

    (extraction,) = Extraction.of_schema(tmp_path, schema_path, schema, tmp_path / "extracted", 0, 1, None)

    assert extraction.failure == ""
    (scratch,) = (array for array in extraction.launch["arrays"] if array["name"] != "out")
    assert (scratch["dtype"], scratch["shape"]) == ("bf16", [4096])
    capsule = json.loads(Path(extraction.capsule_path).read_text())
    assert all(array["blob_path"] is None for array in capsule["arrays"])

    written = _FREED_SCRATCH_FLYDSL.replace(
        "    launch(_pointer", "    scratch.view(-1).fill_(1)\n    launch(_pointer"
    )
    (initialized,) = _extracted(tmp_path / "written", written)
    capsule = json.loads(Path(initialized.capsule_path).read_text())
    (blob,) = [array["blob_path"] for array in capsule["arrays"] if array["blob_path"]]
    assert Path(blob).read_bytes() == b"\x80\x3f" * 4096


# Compiled on null pointers alone, which FlyDSL treats as placeholders, and never called.
_COMPILED_ON_PLACEHOLDERS_FLYDSL = _RAW_POINTER_FLYDSL.replace(
    """def run(*, a, out, **_):
    launch(_pointer(out), _pointer(a), fx.Stream(torch.cuda.current_stream(a.device) if a.is_cuda else None))""",
    """def run(*, a, out, **_):
    null = from_c_void_p(fx.BFloat16, 0, assumed_align=16)
    flyc.compile(launch, null, null, fx.Stream(torch.cuda.current_stream(a.device) if a.is_cuda else None))""",
)


def test_a_flydsl_launcher_compiled_on_placeholders_and_never_called_launches_nothing(tmp_path):
    pytest.importorskip("flydsl")
    assert "flyc.compile(launch, null, null" in _COMPILED_ON_PLACEHOLDERS_FLYDSL
    schema = OpCase.of("gemm@1.0").schema(_COMPILED_ON_PLACEHOLDERS_FLYDSL)
    schema_path = f"aklr/plugins/aiter/provider/gemm/impls/flydsl/{schema.name}/{0:0>16}.json"
    (tmp_path / schema_path).parent.mkdir(parents=True)
    (tmp_path / schema_path).write_text(schema.schema_text())

    (extraction,) = Extraction.of_schema(tmp_path, schema_path, schema, tmp_path / "extracted", 0, 1, None)

    assert extraction.failure == "extract: the call launched no FlyDSL kernel"


@pytest.mark.parametrize(
    ("grid", "n"),
    [
        pytest.param("n * 65536 * 65536 + 1", 3, id="a_product_past_i32"),
        pytest.param("(n * 65536) // 65536", 40000, id="a_quotient_of_a_product_past_i32"),
    ],
)
def test_a_flydsl_grid_its_launcher_computes_past_its_integer_type_is_not_taken(tmp_path, grid, n):
    pytest.importorskip("flydsl")
    source = _COMPUTED_LAUNCH_FLYDSL.replace("grid=(n * 2 + 1, 1, 1)", f"grid=({grid}, 1, 1)").replace(
        ", 3, fx.Stream(", f", {n}, fx.Stream("
    )
    assert f"grid=({grid}, 1, 1)" in source and f", {n}, fx.Stream(" in source
    schema = OpCase.of("gemm@1.0").schema(source)
    schema_path = f"aklr/plugins/aiter/provider/gemm/impls/flydsl/{schema.name}/{0:0>16}.json"
    (tmp_path / schema_path).parent.mkdir(parents=True)
    (tmp_path / schema_path).write_text(schema.schema_text())

    (extraction,) = Extraction.of_schema(tmp_path, schema_path, schema, tmp_path / "extracted", 0, 1, None)

    assert extraction.failure.startswith("launch: the grid (")


def _extracted(root, source):
    schema = OpCase.of("gemm@1.0").schema(source)
    schema_path = f"aklr/plugins/aiter/provider/gemm/impls/flydsl/{schema.name}/{0:0>16}.json"
    (root / schema_path).parent.mkdir(parents=True)
    (root / schema_path).write_text(schema.schema_text())
    return Extraction.of_schema(root, schema_path, schema, root / "extracted", 0, 1, None)


def test_large_weights_are_drawn_only_when_the_launcher_reads_them(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("flydsl")

    schema = OpCase.of("gemm@1.0").schema(_RAW_POINTER_FLYDSL)
    weight = _drawn_inputs(schema)["b"]
    log = tmp_path / "draws"
    (tmp_path / "sitecustomize.py").write_text(
        f"""import torch
from pathlib import Path
from aklr.core.validation.validators._extract import _launch
import os
_launch.CAPSULE_LIMIT_BYTES = int(os.environ.get("CAPSULE_LIMIT", "1"))
original = torch.randn
def draw(shape, **kwargs):
    if tuple(shape) == {tuple(weight.shape)!r}:
        Path({str(log)!r}).touch()
    return original(shape, **kwargs)
torch.randn = draw
"""
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)
    source = _RAW_POINTER_FLYDSL.replace("a, out, **_", "a, b, out, **_").replace(
        "_pointer(a), fx.Stream", "_pointer(b), fx.Stream"
    )
    (record,) = _extracted(tmp_path / "pointer", source)
    assert not record.failure
    assert record.launch["params"][1] == {"ptr": "b"}
    assert not log.exists()
    viewed = source.replace(
        "_pointer(b), fx.Stream", "_pointer(b.view(torch.uint8).contiguous().view(-1)), fx.Stream"
    )
    (record,) = _extracted(tmp_path / "view", viewed)
    assert not record.failure
    assert record.launch["params"][1] == {"ptr": "b"}
    assert not log.exists()
    flat = """    raw = b.transpose(0, 1).transpose(0, 1).view(torch.uint8)
    size = raw.untyped_storage().size()
    b = torch.as_strided(raw, (size,), (1,), 0).view(torch.int32)
"""
    (record,) = _extracted(
        tmp_path / "flat", source.replace("    launch(_pointer", flat + "    launch(_pointer")
    )
    assert not record.failure
    assert record.launch["params"][1] == {"ptr": "b"}
    assert not log.exists()
    expected = tmp_path / "weight.pt"
    torch.save(weight, expected)
    read = f"    assert torch.equal(b.view(-1).cpu(), torch.load({str(expected)!r}, weights_only=True).view(-1))\n"
    (record,) = _extracted(
        tmp_path / "read", source.replace("    launch(_pointer", read + "    launch(_pointer")
    )
    assert not record.failure
    assert log.exists()
    log.unlink()
    first_bytes = weight.view(torch.uint8).flatten()[:16].tolist()
    for export in ("tolist()", "numpy().tolist()"):
        compare = f"    assert b.view(torch.uint8).flatten()[:16].{export} == {first_bytes}\n"
        (record,) = _extracted(
            tmp_path / export, source.replace("    launch(_pointer", compare + "    launch(_pointer")
        )
        assert not record.failure
        assert log.exists()
        log.unlink()
    storage = "    first = b.untyped_storage()[0]\n"
    (record,) = _extracted(
        tmp_path / "storage", source.replace("    launch(_pointer", storage + "    launch(_pointer")
    )
    assert not record.failure
    assert log.exists()
    log.unlink()

    # The weight alone fits. Only the launch reveals whether both inputs fit.
    both = source.replace("launch(_pointer(out)", "launch(_pointer(a)")
    monkeypatch.setenv("CAPSULE_LIMIT", str(weight.nbytes))
    (large,) = _extracted(tmp_path / "large", both)
    assert "exceed" in large.capsule_skip_reason
    assert not log.exists()
    monkeypatch.setenv("CAPSULE_LIMIT", str(weight.nbytes + _drawn_inputs(schema)["a"].nbytes))
    (small,) = _extracted(tmp_path / "fits", both)
    assert log.exists()
    arrays = json.loads(Path(small.capsule_path).read_text())["arrays"]
    for array in arrays:
        value = _drawn_inputs(schema)[array["name"]]
        assert Path(array["blob_path"]).read_bytes() == value.view(torch.uint8).numpy().tobytes()


_COPY_IDS_TRITON = """\
import triton
import triton.language as tl


@triton.jit
def copy_ids(out, ids, n, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    mask = offsets < n
    tl.store(out + offsets, tl.load(ids + offsets, mask=mask).to(tl.bfloat16), mask=mask)


def run(*, topk_ids, out, **_):
    copy_ids[(1,)](out, topk_ids, topk_ids.numel(), BLOCK=64)
"""


def _drawn_inputs(schema):
    workload = schema.workloads[0]
    point = schema.point_with_contract_id(workload.axes, schema.contract_id)
    schema_json = schema.model_dump(mode="json")
    return semantics.row_major_inputs(
        schema_json,
        schema_json["workloads"][0],
        schema.distributions_at(point),
        input_set="trial 0",
        device="cpu",
    )


def test_integer_metadata_does_not_require_an_emulated_device(tmp_path, rocjitsu):
    pytest.importorskip("triton")
    calls, _ = rocjitsu
    source = _COPY_IDS_TRITON.replace("out, topk_ids, topk_ids.numel()", "out, out, topk_ids.numel()")
    schema = OpCase.of("fused_moe@1.0").schema(source, language="triton")
    path = f"aklr/plugins/aiter/provider/fused_moe/impls/triton/{schema.name}/{0:0>16}.json"
    (tmp_path / path).parent.mkdir(parents=True)
    (tmp_path / path).write_text(schema.schema_text())

    (record,) = Extraction.of_schema(tmp_path, path, schema, tmp_path / "out", 0, 1, None)

    assert not record.failure
    assert record.launch["params"][:2] == [{"ptr": "out"}, {"ptr": "out"}]
    assert not calls.exists()


def test_without_rocjitsu_a_cpu_extraction_hands_the_kernel_the_index_values_the_cpu_draws(
    tmp_path, monkeypatch
):
    pytest.importorskip("triton")
    searched = os.environ["PATH"].split(os.pathsep)
    without_rocjitsu = [path for path in searched if not os.path.exists(os.path.join(path, "rocjitsu"))]
    monkeypatch.setenv("PATH", os.pathsep.join(without_rocjitsu))
    schema = OpCase.of("fused_moe@1.0").schema(_COPY_IDS_TRITON, language="triton")
    schema_path = f"aklr/plugins/aiter/provider/fused_moe/impls/triton/{schema.name}/{0:0>16}.json"
    (tmp_path / schema_path).parent.mkdir(parents=True)
    (tmp_path / schema_path).write_text(schema.schema_text())

    (extraction,) = Extraction.of_schema(tmp_path, schema_path, schema, tmp_path / "extracted", 0, 1, None)

    assert (extraction.failure, extraction.kernel) == ("", "copy_ids")
    (ids,) = [array for array in extraction.launch["arrays"] if array["name"] == "topk_ids"]
    assert ids["contents"] == _drawn_inputs(schema)["topk_ids"].flatten().tolist()
