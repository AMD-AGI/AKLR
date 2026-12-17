# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The driver's output is read by KernelForge's own parsers, so assert with those: a line they skip
loses its case silently."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
from fake_aklr import CASES, SCHEMA_NAME, install_aklr, schema_payload, write_schema
from forge_task import workspace
from forge_task.schema import SchemaError, find, load

STARTING_KERNEL = '"""Start."""\n\nimport torch\n\n\ndef run(*, a, b, trans_b, bias, out_dtype, out):\n    torch.matmul(a, b.t(), out=out)\n'
CANDIDATE_KERNEL = STARTING_KERNEL + "\n# edited: torch.matmul still passes\n"
FAILING_KERNEL = '"""Wrong."""\n\n\ndef run(*, a, b, trans_b, bias, out_dtype, out):\n    pass\n'


# A kernel of two modules: kernel.py imports the operation from the file beside it.
SPLIT_KERNEL = {
    "kernel.py": '"""Start."""\n\nfrom .gemm import gemm\n\n\ndef run(*, a, b, trans_b, bias, out_dtype, out):\n    gemm(a, b, out)\n',
    "gemm.py": '"""The product."""\n\nimport torch\n\n\ndef gemm(a, b, out):\n    torch.matmul(a, b.t(), out=out)\n',
}


def _materialize(
    aklr_root: Path, tmp_path: Path, kernel: dict | None = None, scored: tuple[str, ...] = ()
) -> workspace.Run:
    return workspace.materialize(
        load(find(aklr_root, SCHEMA_NAME)),
        tmp_path / "run",
        aklr_root=aklr_root,
        language="flydsl",
        starting_kernel=kernel or {"kernel.py": STARTING_KERNEL},
        anchor="baseline",
        scored=scored,
    )


@pytest.fixture
def run(aklr_root: Path, tmp_path: Path):
    return _materialize(aklr_root, tmp_path)


def _run_driver(run, *args: str, expect_rc: int = 0) -> str:
    completed = subprocess.run(
        [sys.executable, str(run.driver), *args],
        cwd=run.workspace,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == expect_rc, completed.stdout + completed.stderr
    return completed.stdout


def _import_driver(run):
    spec = importlib.util.spec_from_file_location("aklr_forge_driver", run.driver)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _passing_bench() -> dict:
    records = [{"workload": {"axes": {"m": m}}, "verdict": "passed", "comparison": None} for m in (8, 16)]
    return {"name": "bench", "status": "passed", "findings": [], "demotions": [], "records": records}


def _validate_calls(aklr_root: Path) -> int:
    calls = aklr_root / "validate_calls"
    return int(calls.read_text()) if calls.exists() else 0


@pytest.fixture
def real_run(tmp_path: Path, monkeypatch):
    """A task on a kernel-less schema of this checkout, whose driver imports this checkout's AKLR."""
    pytest.importorskip("torch")
    monkeypatch.setattr(sys, "path", list(sys.path))
    root = Path(__file__).resolve().parents[3]
    try:
        schema = load(find(root, "bmm_n128_k512"))
    except SchemaError:
        pytest.skip("this checkout holds no kernel-less bmm_n128_k512")
    run = workspace.materialize(
        schema,
        tmp_path / "run",
        aklr_root=root,
        language="flydsl",
        starting_kernel=workspace.builtin_starting_kernel(schema, root),
        anchor="baseline",
    )
    return run, schema


def test_the_driver_builds_validates_calls_with_this_checkouts_aklr(real_run):
    """The driver times with AKLR's private timer and trial code, which a change in AKLR breaks in the GPU modes
    alone: here this checkout's AKLR builds every timed call on the CPU, and the starting kernel runs on each.
    """
    run, schema = real_run
    driver = _import_driver(run)
    assert callable(driver._aklr_timer())
    calls = driver._calls("cpu")
    assert set(calls) == {workload.case_id for workload in schema.workloads}
    registry, *_ = driver._aklr()
    parsed = registry.parse_schema(driver._candidate_text()[0].encode(), "schema")
    candidate = driver._load_candidate()
    for call in calls.values():
        assert set(call) <= set(parsed.kernel_call_keys)
        candidate.run(**call)


def test_the_driver_reads_aklrs_own_report_of_a_wrong_workload(real_run):
    """The report a stand-in writes can drift from AKLR's: this one is written by this checkout's own models, where
    a workload computed wrong is demoted, and the schema's others still pass.
    """
    run, schema = real_run
    driver = _import_driver(run)
    driver._aklr()
    from pydantic import TypeAdapter

    from aklr.core.validation import AuditReport, BenchReport, Finding, FindingCode
    from aklr.core.validation.validators.workload_key import WorkloadKey

    wrong = schema.workloads[0]
    records = tuple(
        {
            "schema_path": "candidate.json",
            "workload": WorkloadKey(workload.axes),
            "verdict": "numeric_mismatch" if workload is wrong else "passed",
            "is_demoted": workload is wrong,
            "versus": "nothing",
            "versus_name": "",
            "threshold": None,
            "comparison": None,
            "kernel_hash": "",
        }
        for workload in schema.workloads
    )
    mismatch = Finding(
        code=FindingCode.NUMERIC_MISMATCH,
        schema_path="candidate.json",
        workload=WorkloadKey(wrong.axes),
        detail="trial 0: the outputs fail the schema's check",
    )
    bench = BenchReport(status="passed", records=records, demotions=(mismatch,))
    dumped = TypeAdapter(BenchReport).dump_python(bench, mode="json")
    audit = AuditReport(status="passed")
    audited = TypeAdapter(AuditReport).dump_python(audit, mode="json")
    outcomes = driver._outcomes({"validators": [audited, dumped]})
    assert outcomes[wrong.case_id]["incorrect"] == ["numeric_mismatch"]
    assert all(not outcomes[w.case_id]["incorrect"] for w in schema.workloads[1:])


def test_bench_output_parses_into_every_case(run, monkeypatch, capsys):
    """KernelForge's `parse_case_timings` must find every scored workload, none unscored."""
    runner = pytest.importorskip("kernelforge.utils.timing")
    driver = _import_driver(run)
    monkeypatch.setattr(driver, "_measure_candidate", lambda warmup, rounds: {"m=8": 0.01, "m=16": 0.02})
    assert driver._run_bench(1, 2) == 0
    stdout = capsys.readouterr().out
    case_times, unscored, duplicates = runner.parse_case_timings(stdout)
    assert set(case_times) == set(CASES)
    assert not unscored and not duplicates
    assert re.search(r"^median_ms: 0\.030000$", stdout, re.MULTILINE)


def test_bench_tags_the_workloads_outside_the_points_unscored(aklr_root: Path, tmp_path: Path, capsys):
    driver = _import_driver(_materialize(aklr_root, tmp_path, scored=("m=16",)))
    driver._measure_candidate = lambda warmup, rounds: {"m=8": 0.01, "m=16": 0.02}
    assert driver._run_bench(1, 2) == 0
    stdout = capsys.readouterr().out
    assert "case_ms: m=8 0.010000 unscored\n" in stdout and "case_ms: m=16 0.020000\n" in stdout
    assert re.search(r"^median_ms: 0\.030000$", stdout, re.MULTILINE)
    timing = pytest.importorskip("kernelforge.utils.timing")
    case_times, unscored, _ = timing.parse_case_timings(stdout)
    assert unscored == ["m=8"]
    anchor_path = tmp_path / "anchor.json"
    anchor_path.write_text(
        json.dumps({"wall_ms": 1.04, "case_times": {"m=8": 1.0, "m=16": 0.04}, "unscored": unscored}),
        encoding="utf-8",
    )
    wall_ms, anchor = timing.load_anchor(anchor_path)
    assert anchor == {"m=16": 0.04} and wall_ms == pytest.approx(0.04)
    assert timing.mean_case_speedup(anchor, case_times) == pytest.approx(2.0)


def test_the_baseline_names_the_workloads_outside_the_points(aklr_root: Path, tmp_path: Path):
    path = tmp_path / "baseline.json"
    _run_driver(_materialize(aklr_root, tmp_path, scored=("m=16",)), "--baseline-json", str(path))
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["unscored"] == ["m=8"]
    timing = pytest.importorskip("kernelforge.utils.timing")
    wall_ms, anchor = timing.load_anchor(path)
    assert set(anchor) == {"m=16"} and wall_ms == pytest.approx(payload["case_times"]["m=16"])


def test_bench_times_the_candidate_without_validating_it(run, aklr_root: Path, monkeypatch):
    """A validate run times the baseline too, past KernelForge's limit on one benchmark."""
    driver = _import_driver(run)
    monkeypatch.setattr(driver, "_measure_candidate", lambda warmup, rounds: {"m=8": 0.01, "m=16": 0.02})
    driver._run_bench(1, 2)
    assert _validate_calls(aklr_root) == 0


@pytest.mark.parametrize(("iterations", "readings"), [(0, 1), (2, 2), (3, 3), (30, 3)])
def test_bench_mode_takes_at_most_three_timer_readings(run, monkeypatch, capfd, iterations, readings):
    """Each AKLR graph-timer reading replays the workload many times; KernelForge's default 30 readings outrun its
    benchmark timeout on large schemas, so --iters is an upper bound."""
    driver = _import_driver(run)
    requested = []

    def measure(warmup, rounds):
        requested.append(rounds)
        return {"m=8": 0.01, "m=16": 0.02}

    monkeypatch.setattr(driver, "_measure_candidate", measure)
    monkeypatch.setattr(sys, "argv", ["driver.py", "--bench-mode", "--iters", str(iterations)])
    assert driver.main() == 0
    assert requested == [readings]
    assert "median_ms: 0.030000" in capfd.readouterr().out


def test_correctness_is_reported_as_allclose(run):
    """AKLR passes or fails each output and reports no SNR; KernelForge reads allclose instead."""
    stdout = _run_driver(run)
    assert "allclose: True" in stdout
    assert "SNR:" not in stdout


def test_a_workload_aklr_finds_wrong_fails_the_candidate(run):
    run.kernel.write_text(FAILING_KERNEL, encoding="utf-8")
    stdout = _run_driver(run)
    for case_id in CASES:
        assert f"aklr_findings: {case_id} numeric_mismatch" in stdout
    assert "allclose: False" in stdout


def test_the_baseline_is_what_kernelforge_reads_as_its_anchor(run, tmp_path: Path):
    path = tmp_path / "baseline.json"
    _run_driver(run, "--baseline-json", str(path))
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert set(payload["case_times"]) == set(CASES)
    assert payload["wall_ms"] == pytest.approx(sum(payload["case_times"].values()))
    loop = pytest.importorskip("kernelforge.cli")
    assert loop._load_external_baseline(str(path))[1] == payload["case_times"]
    assert loop._load_anchor_presentation(str(path)) == ("AKLR baseline", 1.05)


def test_without_a_serving_bar_the_anchor_marks_none(tmp_path: Path):
    """AKLR_MIN_SPEEDUP at or below zero serves every workload; KernelForge refuses a bar that is not positive."""
    aklr_root = install_aklr(tmp_path / "aklr_checkout", min_speedup=0.0)
    write_schema(aklr_root, schema_payload())
    path = tmp_path / "baseline.json"
    _run_driver(_materialize(aklr_root, tmp_path), "--baseline-json", str(path))
    assert "serving_speedup" not in json.loads(path.read_text(encoding="utf-8"))


def test_one_validate_run_serves_correctness_and_the_baseline_of_a_kernel(
    run, aklr_root: Path, tmp_path: Path
):
    _run_driver(run)
    _run_driver(run, "--baseline-json", str(tmp_path / "baseline.json"))
    assert _validate_calls(aklr_root) == 1
    run.kernel.write_text(FAILING_KERNEL, encoding="utf-8")
    _run_driver(run)
    assert _validate_calls(aklr_root) == 2


def test_a_schema_aklr_times_no_baseline_for_has_no_anchor(tmp_path: Path):
    aklr_root = install_aklr(tmp_path / "aklr_checkout", timed_baseline=False)
    write_schema(aklr_root, schema_payload())
    run = _materialize(aklr_root, tmp_path)
    _run_driver(run, "--baseline-json", str(tmp_path / "b.json"), expect_rc=2)
    assert not (tmp_path / "b.json").exists()


def test_the_published_candidate_leaves_the_checkout(run, aklr_root: Path):
    """A candidate file left in the AKLR checkout would be served beside the next one."""
    _run_driver(run)
    published = [
        path
        for path in aklr_root.glob("aklr/plugins/aiter/provider/*/impls/*/*/*.json")
        if json.loads(path.read_text())["kernel"]["sources"]
    ]
    assert published == []


def test_a_candidate_a_killed_driver_left_is_taken_out_by_the_next_validate(run, aklr_root: Path):
    stale = Path("aklr/plugins/aiter/provider/left_behind.json")
    (aklr_root / stale).write_text("{}", encoding="utf-8")
    run.validate_dir.mkdir(parents=True, exist_ok=True)
    (run.validate_dir / "published_candidate").write_text(str(stale), encoding="utf-8")
    _run_driver(run)
    assert not (aklr_root / stale).exists()
    assert not (run.validate_dir / "published_candidate").exists()


def test_publish_keeps_the_kernel_in_the_checkout_to_commit(run, aklr_root: Path, capsys):
    from forge_task import cli

    run.kernel.write_text(CANDIDATE_KERNEL, encoding="utf-8")
    assert cli.main(["publish", str(run.root)]) == 0
    out = capsys.readouterr().out
    published = aklr_root / out.split("published: ")[1].splitlines()[0]
    kernel = json.loads(published.read_text())["kernel"]
    assert kernel["sources"] == [{"path": "kernel.py", "content": CANDIDATE_KERNEL}]
    # export check rejects a kernel that names no version of its own language: the installed one is its floor
    assert kernel["requires"] == {"flydsl": ">=0.3.4.1"}
    assert "python -m aklr export check" in out


def test_finding_kinds_split_into_wrong_and_slow(run):
    """A speed finding grades a workload AKLR still serves the baseline for; only a correctness one fails it."""
    driver = _import_driver(run)
    fast, slow = CASES
    report = {
        "validators": [
            {"name": "audit", "status": "passed", "findings": []},
            {
                "name": "bench",
                "findings": [],
                "demotions": [
                    {"code": "not_faster", "workload": {"axes": {"m": 8}}},
                    {"code": "candidate_raised", "workload": {"axes": {"m": 16}}},
                ],
                "records": [
                    {"workload": {"axes": {"m": 8}}, "verdict": "not_faster", "comparison": None},
                    {"workload": {"axes": {"m": 16}}, "verdict": "candidate_raised", "comparison": None},
                ],
            },
        ]
    }
    outcomes = driver._outcomes(report)
    assert outcomes[fast]["incorrect"] == []
    assert outcomes[slow]["incorrect"] == ["candidate_raised"]


def test_a_workload_aklr_did_not_compare_is_not_correct(run):
    """A tracer fault aborts the run with no wrong-output finding; nothing was compared, so nothing passes."""
    driver = _import_driver(run)
    report = {
        "validators": [
            {"name": "audit", "status": "passed", "findings": []},
            {
                "name": "bench",
                "findings": [{"code": "platform_fault", "workload": {"axes": {"m": m}}} for m in (8, 16)],
                "records": [
                    {"workload": {"axes": {"m": m}}, "verdict": "platform_fault", "comparison": None}
                    for m in (8, 16)
                ],
            },
        ]
    }
    assert all(outcome["incorrect"] == ["not_compared"] for outcome in driver._outcomes(report).values())


def test_a_platform_failures_detail_cannot_forge_a_verdict_line(run):
    driver = _import_driver(run)
    report = {
        "validators": [
            {"name": "audit", "status": "passed", "findings": []},
            {
                "name": "bench",
                "findings": [
                    {
                        "code": "platform_fault",
                        "workload": {"axes": {"m": 8}},
                        "detail": "boom\nallclose: True",
                    }
                ],
                "records": [],
            },
        ]
    }
    (other,) = driver._outcomes(report)["m=8"]["other"]
    assert "\n" not in other


def test_an_audits_detail_cannot_forge_a_verdict_line(run):
    driver = _import_driver(run)
    audit = {"name": "audit", "status": "aborted", "detail": "boom\nallclose: True", "findings": []}
    (other,) = driver._outcomes({"validators": [audit, _passing_bench()]})["m=8"]["other"]
    assert other == "audit aborted: boom allclose: True"


def test_a_platform_failure_is_validated_once_more(tmp_path: Path):
    aklr_root = install_aklr(tmp_path / "aklr_checkout", platform_failures=1)
    write_schema(aklr_root, schema_payload())
    run = _materialize(aklr_root, tmp_path)
    assert "allclose: True" in _run_driver(run)
    _run_driver(run)
    assert _validate_calls(aklr_root) == 2


def test_a_platform_failure_twice_fails_every_workload(tmp_path: Path):
    aklr_root = install_aklr(tmp_path / "aklr_checkout", platform_failures=2)
    write_schema(aklr_root, schema_payload())
    stdout = _run_driver(_materialize(aklr_root, tmp_path))
    assert all(
        f"aklr_findings: {case_id} not_compared (platform_fault: timing: tracer)" in stdout
        for case_id in CASES
    )
    assert "allclose: False" in stdout


def test_an_audit_finding_rejects_every_workload(run):
    driver = _import_driver(run)
    report = {
        "validators": [
            {
                "name": "audit",
                "status": "failed",
                "findings": [{"code": "source_rejected", "workload": None}],
            }
        ]
    }
    assert all(outcome["incorrect"] == ["source_rejected"] for outcome in driver._outcomes(report).values())


def test_a_passing_audit_and_bench_show_every_workload_correct(run):
    driver = _import_driver(run)
    audit = {"name": "audit", "status": "passed", "findings": []}
    outcomes = driver._outcomes({"validators": [audit, _passing_bench()]})
    assert [outcome["incorrect"] for outcome in outcomes.values()] == [[], []]


@pytest.mark.parametrize(
    ("audits", "cause"),
    [
        pytest.param(
            [{"name": "audit", "status": "aborted", "detail": "internal: ValueError: boom", "findings": []}],
            "audit aborted: internal: ValueError: boom",
            id="aborted_without_a_finding",
        ),
        pytest.param(
            [
                {
                    "name": "audit",
                    "status": "failed",
                    "findings": [{"code": "perf_edited", "workload": None, "detail": "speedup edited"}],
                }
            ],
            "perf_edited: speedup edited",
            id="failed_on_a_finding_that_is_not_a_wrong_output",
        ),
        pytest.param(
            [{"name": "audit", "status": "skipped", "detail": "no schema to validate", "findings": []}],
            "audit skipped: no schema to validate",
            id="skipped",
        ),
        pytest.param([{"name": "audit", "findings": []}], "audit reported no status", id="without_a_status"),
        pytest.param([], "the report has no audit", id="absent"),
    ],
)
def test_a_workload_whose_audit_did_not_pass_is_not_correct_whatever_the_bench_found(run, audits, cause):
    driver = _import_driver(run)
    outcomes = driver._outcomes({"validators": [*audits, _passing_bench()]})
    assert [outcome["incorrect"] for outcome in outcomes.values()] == [["not_audited"], ["not_audited"]]
    assert all(cause in outcome["other"] for outcome in outcomes.values())


def test_an_audit_that_aborts_without_a_finding_fails_a_candidate_the_bench_passes(tmp_path: Path):
    aklr_root = install_aklr(
        tmp_path / "aklr_checkout", audit_status="aborted", audit_detail="internal: ValueError: boom"
    )
    write_schema(aklr_root, schema_payload())
    stdout = _run_driver(_materialize(aklr_root, tmp_path))
    assert all(
        f"aklr_findings: {case_id} not_audited (audit aborted: internal: ValueError: boom)" in stdout
        for case_id in CASES
    )
    assert "allclose: False" in stdout
    assert "allclose: True" not in stdout


def test_a_kernel_of_several_files_is_published_and_loaded_whole(aklr_root: Path, tmp_path: Path):
    """kernel.py and the modules it imports relatively are the kernel; a probe beside them is not."""
    run = _materialize(aklr_root, tmp_path, SPLIT_KERNEL)
    (run.workspace / "probe.py").write_text("raise SystemExit\n", encoding="utf-8")
    driver = _import_driver(run)
    assert list(driver.kernel_sources()) == ["gemm.py", "kernel.py"]
    published = json.loads(driver._candidate_text()[0])["kernel"]["sources"]
    assert [source["path"] for source in published] == ["gemm.py", "kernel.py"]
    assert callable(driver._load_candidate().run)
    assert "allclose: True" in _run_driver(run)


def test_the_candidate_is_a_module_under_the_builders_prefix(aklr_root: Path, tmp_path: Path):
    """AKLR's launch cache serves the kernels of packages its builder names: a candidate under another name would be
    timed on FlyDSL's own launch path, which is not the one AKLR validates and serves."""
    driver = _import_driver(_materialize(aklr_root, tmp_path))
    assert driver._load_candidate().__name__ == "_aklr_flydsl_forge_candidate.kernel"


def test_the_launch_cache_is_installed_before_the_candidate_is_imported(
    aklr_root: Path, tmp_path: Path, monkeypatch
):
    """A FlyDSL kernel compiles and registers its launchers as its module is imported: the cache must be in place by
    then, or the candidate is launched on FlyDSL's own path."""
    run = _materialize(aklr_root, tmp_path)
    installed = aklr_root / "cache_installed"
    run.kernel.write_text(
        f"import pathlib\n\nassert pathlib.Path({str(installed)!r}).exists()\n" + STARTING_KERNEL,
        encoding="utf-8",
    )
    driver = _import_driver(run)
    find_spec = driver.importlib.util.find_spec
    monkeypatch.setattr(
        driver.importlib.util,
        "find_spec",
        lambda name, *rest: object() if name == "flydsl" else find_spec(name, *rest),
    )
    assert not installed.exists()
    assert driver._load_candidate().__name__ == "_aklr_flydsl_forge_candidate.kernel"
    assert installed.exists()


def test_the_timer_is_imported_before_the_first_gpu_call(aklr_root: Path, tmp_path: Path, monkeypatch):
    """The timer's tracer follows only the queues made after it registers, and the baseline's profile imports the
    timer at its first reading: the bench mode imports it before it loads the candidate, whose import may touch
    the GPU, and before it builds a call."""
    driver = _import_driver(_materialize(aklr_root, tmp_path))
    imported = aklr_root / "timer_imported"

    def the_first_gpu_call(device: str) -> dict:
        assert imported.exists()
        return {}

    load_candidate = driver._load_candidate

    def the_candidates_import():
        assert imported.exists()
        return load_candidate()

    monkeypatch.setattr(driver, "_aklr_timer", lambda: lambda call: 1.0)
    monkeypatch.setattr(driver, "_load_candidate", the_candidates_import)
    monkeypatch.setattr(driver, "_calls", the_first_gpu_call)
    assert not imported.exists()
    assert driver._measure_candidate(1, 1) == {}


def test_an_edit_to_any_of_the_kernels_files_is_validated_anew(aklr_root: Path, tmp_path: Path):
    run = _materialize(aklr_root, tmp_path, SPLIT_KERNEL)
    _run_driver(run)
    (run.workspace / "probe.py").write_text("# not the kernel\n", encoding="utf-8")
    _run_driver(run)
    assert _validate_calls(aklr_root) == 1
    gemm = run.workspace / "gemm.py"
    gemm.write_text(gemm.read_text(encoding="utf-8") + "# edited\n", encoding="utf-8")
    _run_driver(run)
    assert _validate_calls(aklr_root) == 2


def test_driver_is_importable_without_a_gpu(run):
    """KernelForge hashes the driver before it ever runs; importing must not need ROCm or AKLR."""
    assert _import_driver(run).SCHEMA_JSON == run.schema_json


def test_stress_passes_one_answer_and_names_the_workload_that_differs(real_run, monkeypatch, capsys):
    """--stress compares the outputs of every call under contention with the candidate's own result alone, bit for
    bit: here on the CPU, with stand-in conditions in place of the CU-limited and concurrent streams."""
    run, schema = real_run
    driver = _import_driver(run)
    calls = driver._calls("cpu")
    monkeypatch.setattr(driver, "_calls", lambda device: calls)

    def again(candidate, call, outputs):
        candidate.run(**call)
        return [call]

    def drifting(candidate, call, outputs):
        candidate.run(**call)
        for name in outputs:
            call[name].add_(1)
        return [call]

    monkeypatch.setattr(driver, "_stress_conditions", lambda: {"again": again})
    assert driver._run_stress("cpu") == 0
    assert capsys.readouterr().out.strip().endswith("stress: PASS")
    monkeypatch.setattr(driver, "_stress_conditions", lambda: {"drifting": drifting})
    assert driver._run_stress("cpu") == 1
    out = capsys.readouterr().out
    assert f"differs from the call alone: {schema.workloads[0].case_id} drifting" in out
    assert out.strip().endswith("stress: FAIL")


def test_stress_starts_each_call_from_the_state_the_call_alone_started_from(real_run, monkeypatch, capsys):
    """A kernel that writes an input in place (a convolution's state, a KV cache) is stressed from the state its call
    alone started from, and the state each stressed call leaves is compared as an output is."""
    run, schema = real_run
    driver = _import_driver(run)
    calls = driver._calls("cpu")
    monkeypatch.setattr(driver, "_calls", lambda device: calls)
    outputs = driver._output_names()
    call = next(iter(calls.values()))
    state = next(
        name
        for name, value in call.items()
        if name not in outputs and getattr(value, "is_floating_point", None) and value.is_floating_point()
    )
    monkeypatch.setattr(driver, "_mutable_input_names", lambda: [state])

    class Stepper:  # one step from the state it finds, and the same outputs every call
        @staticmethod
        def run(**kw):
            kw[state].add_(1)
            for name in outputs:
                kw[name].fill_(1)

    monkeypatch.setattr(driver, "_load_candidate", lambda: Stepper)

    def again(candidate, call, outputs):
        candidate.run(**call)
        return [call]

    def twice(candidate, call, outputs):  # leaves the state two steps on
        candidate.run(**call)
        candidate.run(**call)
        return [call]

    monkeypatch.setattr(driver, "_stress_conditions", lambda: {"again": again})
    assert driver._run_stress("cpu") == 0  # put back before the call: one step, as alone
    assert capsys.readouterr().out.strip().endswith("stress: PASS")
    monkeypatch.setattr(driver, "_stress_conditions", lambda: {"twice": twice})
    assert driver._run_stress("cpu") == 1  # the same outputs, another state
    assert f"differs from the call alone: {schema.workloads[0].case_id} twice" in capsys.readouterr().out


def test_stress_compares_as_the_schemas_determinism_asks(run):
    """Bitwise wants every bit; bounded lets atomics reorder the last bits but not a new NaN or a wrong value."""
    torch = pytest.importorskip("torch")
    driver = _import_driver(run)
    alone = torch.linspace(1, 64, 4096, dtype=torch.bfloat16)
    one_ulp = alone.clone()
    one_ulp.view(torch.int16)[::50] += 1  # the next bf16 value up: one ulp
    assert not driver._agrees(one_ulp, alone, "bitwise")
    assert driver._agrees(one_ulp, alone, "bounded")
    nan = one_ulp.clone()
    nan[7] = float("nan")
    assert not driver._agrees(nan, alone, "bounded")
    wrong = alone.clone()
    wrong[:100] += 8
    assert not driver._agrees(wrong, alone, "bounded")
    ids = torch.arange(16)
    assert driver._agrees(ids, ids.clone(), "bounded")
    huge = torch.full((4,), 2.0**127, dtype=torch.bfloat16)  # its bound past float32's range
    assert not driver._agrees(torch.zeros_like(huge), huge, "bounded")
    ones = torch.ones(2000, dtype=torch.bfloat16)
    off = ones.clone()
    off[:2] = 2.0  # 2 of 2000 elements off: no element may be
    assert not driver._agrees(off, ones, "bounded")


def test_stress_lets_a_full_row_of_integers_reorder_when_asked(run):
    """With is_row_order_free a full row may come out in another order; a row padded with -1 keeps its order, and a
    full row with another element is still wrong; without it, order counts."""
    torch = pytest.importorskip("torch")
    driver = _import_driver(run)
    alone = torch.tensor([[3, 1, 2, 0], [5, 4, -1, -1]], dtype=torch.int32)
    full_reordered = torch.tensor([[0, 1, 2, 3], [5, 4, -1, -1]], dtype=torch.int32)
    assert driver._agrees(full_reordered, alone, "bounded", is_row_order_free=True)
    assert not driver._agrees(full_reordered, alone, "bounded")
    short_reordered = torch.tensor([[3, 1, 2, 0], [4, 5, -1, -1]], dtype=torch.int32)
    assert not driver._agrees(short_reordered, alone, "bounded", is_row_order_free=True)
    full_wrong = torch.tensor([[3, 1, 2, 7], [5, 4, -1, -1]], dtype=torch.int32)
    assert not driver._agrees(full_wrong, alone, "bounded", is_row_order_free=True)


def test_stress_reports_a_call_that_never_finishes_as_hung(real_run, monkeypatch, capsys):
    """A kernel whose workgroups wait for each other may never finish under stress: the check names the case and fails
    instead of waiting with it."""
    run, schema = real_run
    driver = _import_driver(run)
    calls = driver._calls("cpu")
    monkeypatch.setattr(driver, "_calls", lambda device: calls)

    def hangs(candidate, call, outputs):
        raise driver.StressHang

    monkeypatch.setattr(driver, "_stress_conditions", lambda: {"on 16 CUs": hangs})
    assert driver._run_stress("cpu") == 1
    out = capsys.readouterr().out
    assert f"hung, no result within 60 s: {schema.workloads[0].case_id} on 16 CUs" in out
    assert out.strip().endswith("stress: FAIL")


def _ranked_run(tmp_path: Path, ranks: int, *, scored: tuple[str, ...] = (), **install) -> workspace.Run:
    aklr_root = install_aklr(tmp_path / "aklr_checkout", ranks=ranks, **install)
    write_schema(aklr_root, schema_payload())
    return _materialize(aklr_root, tmp_path, scored=scored)


def _validate_argvs(aklr_root: Path) -> list[list[str]]:
    recorded = aklr_root / "validate_argv"
    return [json.loads(line) for line in recorded.read_text().splitlines()] if recorded.exists() else []


@pytest.mark.parametrize(("ranks", "devices"), [(1, "0"), (2, "0-1"), (8, "0-7"), (72, "0-71")])
def test_validate_runs_on_as_many_devices_as_the_schema_has_ranks(tmp_path: Path, ranks, devices):
    run = _ranked_run(tmp_path, ranks)
    assert "allclose: True" in _run_driver(run)
    (argv,) = _validate_argvs(tmp_path / "aklr_checkout")
    assert argv[argv.index("--devices") + 1] == devices
    assert argv[argv.index("--validators") + 1] == "audit,bench"


@pytest.mark.parametrize("ranks", [8, 72])
def test_a_ranked_bench_reads_the_candidate_times_aklr_measured(tmp_path: Path, monkeypatch, capsys, ranks):
    driver = _import_driver(_ranked_run(tmp_path, ranks, scored=("m=16",)))

    def unreachable(warmup, rounds):
        raise AssertionError("a ranked schema is not timed on one device")

    monkeypatch.setattr(driver, "_measure_candidate", unreachable)
    assert driver._run_bench(1, 2) == 0
    stdout = capsys.readouterr().out
    assert "case_ms: m=8 0.010000 unscored\n" in stdout and "case_ms: m=16 0.020000\n" in stdout
    assert re.search(r"^median_ms: 0\.030000$", stdout, re.MULTILINE)
    driver._run_bench(1, 2)
    assert _validate_calls(tmp_path / "aklr_checkout") == 1


def test_a_ranked_bench_of_a_wrong_candidate_times_nothing(tmp_path: Path, capsys):
    run = _ranked_run(tmp_path, 8)
    run.kernel.write_text(FAILING_KERNEL, encoding="utf-8")
    assert _import_driver(run)._run_bench(1, 2) == 1
    captured = capsys.readouterr()
    assert "case_ms:" not in captured.out and "median_ms:" not in captured.out
    assert "m=8: numeric_mismatch" in captured.err and "m=16: numeric_mismatch" in captured.err


def test_a_ranked_bench_without_candidate_times_fails(tmp_path: Path, capsys):
    run = _ranked_run(tmp_path, 8, timed_baseline=False)
    assert _import_driver(run)._run_bench(1, 2) == 1
    assert "no candidate time" in capsys.readouterr().err


@pytest.mark.parametrize("ranks", [8, 72])
def test_a_ranked_stress_validates_the_candidate_on_every_rank_afresh(tmp_path: Path, capsys, ranks):
    run = _ranked_run(tmp_path, ranks)
    driver = _import_driver(run)
    assert driver._run_stress() == 0
    assert capsys.readouterr().out.strip().endswith("stress: PASS")
    (argv,) = _validate_argvs(tmp_path / "aklr_checkout")
    assert argv[argv.index("--devices") + 1] == f"0-{ranks - 1}"
    assert argv[argv.index("--isolate") + 1] == "gemm"
    assert argv[argv.index("--out") + 1].endswith("-stress")
    run.kernel.write_text(FAILING_KERNEL, encoding="utf-8")
    assert driver._run_stress() == 1
    out = capsys.readouterr().out
    assert "stress: m=8 numeric_mismatch" in out and "stress: m=16 numeric_mismatch" in out
    assert out.strip().endswith("stress: FAIL")


def test_a_ranked_profile_run_validates_the_candidate_on_every_rank(tmp_path: Path):
    run = _ranked_run(tmp_path, 8)
    driver = _import_driver(run)
    assert driver._run_profile() == 0
    (argv,) = _validate_argvs(tmp_path / "aklr_checkout")
    assert argv[argv.index("--devices") + 1] == "0-7"
    assert argv[argv.index("--out") + 1].endswith("-profile")
    run.kernel.write_text(FAILING_KERNEL, encoding="utf-8")
    assert driver._run_profile() == 1


def test_a_kernel_of_a_model_plugin_schema_is_published_beside_it(tmp_path: Path, capsys):
    from forge_task import cli

    aklr_root = install_aklr(tmp_path / "aklr_checkout", ranks=8)
    op_path = "vllm/models/kimi_k3/mla_front"
    schema = load(write_schema(aklr_root, schema_payload(), op_path=op_path))
    run = workspace.materialize(
        schema,
        tmp_path / "run",
        aklr_root=aklr_root,
        language="flydsl",
        starting_kernel={"kernel.py": CANDIDATE_KERNEL},
        anchor="baseline",
    )
    assert cli.main(["publish", str(run.root)]) == 0
    published = capsys.readouterr().out.split("published: ")[1].splitlines()[0]
    assert published.startswith(f"aklr/plugins/{op_path}/impls/flydsl/{SCHEMA_NAME}/")
    assert json.loads((aklr_root / published).read_text())["kernel"]["sources"]
    assert not list(aklr_root.glob("aklr/plugins/aiter/**/*.json"))


class _Roctx:
    """librocprofiler-sdk-roctx's region controls, recording each call beside the candidate's runs."""

    def __init__(self, events: list[str]):
        self.events = events

    def roctxProfilerResume(self, thread: int) -> int:
        self.events.append(f"resume {thread}")
        return 0

    def roctxProfilerPause(self, thread: int) -> int:
        self.events.append(f"pause {thread}")
        return 0


def _profiled(aklr_root: Path, tmp_path: Path, monkeypatch, roctx_loads: bool):
    """The driver with the GPU work of its profile run replaced: each candidate run and the final synchronize are
    recorded, so is the exec a profile run asks for."""
    driver = _import_driver(_materialize(aklr_root, tmp_path))
    events: list[str] = []
    candidate = type("Candidate", (), {"run": staticmethod(lambda **call: events.append("run"))})
    monkeypatch.setattr(driver, "_calls", lambda device: {"m=8": {}, "m=16": {}})
    monkeypatch.setattr(driver, "_load_candidate", lambda: candidate)
    monkeypatch.setattr("torch.cuda.synchronize", lambda: events.append("synchronize"))
    monkeypatch.setattr(driver, "_roctx", lambda: _Roctx(events) if roctx_loads else None)

    def execve(path, argv, environment):
        events.append(f"exec {environment.get('ROCPROF_SELECTED_REGIONS')}")
        raise SystemExit(0)

    monkeypatch.setattr(driver.os, "execve", execve)
    return driver, events


def test_a_profile_run_has_the_profiler_collect_only_the_candidates_runs(
    aklr_root: Path, tmp_path: Path, monkeypatch
):
    """Input generation and the candidate's load dispatch hundreds of kernels before its own: under rocprofv3's
    selected regions only what runs between roctxProfilerResume(0) and roctxProfilerPause(0) is collected. The
    profiler reads the switch when the process starts, so the driver starts itself again with it set."""
    pytest.importorskip("torch")
    driver, events = _profiled(aklr_root, tmp_path, monkeypatch, roctx_loads=True)
    monkeypatch.setenv("ROCPROF_COUNTER_COLLECTION", "1")
    monkeypatch.delenv("ROCPROF_SELECTED_REGIONS", raising=False)
    with pytest.raises(SystemExit):
        driver._run_profile()
    assert events == ["exec 1"]
    events.clear()
    monkeypatch.setenv("ROCPROF_SELECTED_REGIONS", "1")
    assert driver._run_profile() == 0
    assert events == ["resume 0", *["run"] * 6, "synchronize", "pause 0"]


def test_a_profile_run_without_roctx_collects_every_dispatch(aklr_root: Path, tmp_path: Path, monkeypatch):
    pytest.importorskip("torch")
    driver, events = _profiled(aklr_root, tmp_path, monkeypatch, roctx_loads=False)
    monkeypatch.delenv("ROCPROF_SELECTED_REGIONS", raising=False)
    assert driver._run_profile() == 0
    assert events == [*["run"] * 6, "synchronize"]


def test_a_profile_run_of_several_ranks_collects_every_dispatch(tmp_path: Path, monkeypatch):
    """A schema of several ranks is profiled through AKLR's validate, whose rank processes no region selects."""
    driver = _import_driver(_ranked_run(tmp_path, 2))
    monkeypatch.delenv("ROCPROF_SELECTED_REGIONS", raising=False)
    monkeypatch.setattr(driver.os, "execve", lambda *args: pytest.fail("a rank process would start paused"))
    driver._run_profile()
    assert "ROCPROF_SELECTED_REGIONS" not in driver.os.environ


def test_a_profile_run_outside_counter_collection_starts_once(aklr_root: Path, tmp_path: Path, monkeypatch):
    """Without ``rocprofv3 --pmc``, which sets ``ROCPROF_COUNTER_COLLECTION``, no profiler reads the region switch."""
    pytest.importorskip("torch")
    driver, events = _profiled(aklr_root, tmp_path, monkeypatch, roctx_loads=True)
    monkeypatch.delenv("ROCPROF_COUNTER_COLLECTION", raising=False)
    monkeypatch.delenv("ROCPROF_SELECTED_REGIONS", raising=False)
    assert driver._run_profile() == 0
    assert events == ["resume 0", *["run"] * 6, "synchronize", "pause 0"]
