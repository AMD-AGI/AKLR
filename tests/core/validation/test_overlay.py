# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""``python -m aklr overlay``: every schema a validation run measured, and the manifest of what it measured."""

import hashlib
import json
import subprocess
from concurrent.futures import Future
from pathlib import Path

import pytest

from aklr.core.contract.op import OpContract
from aklr.core.platform import toolchain
from aklr.core.validation import BenchValidator, ValidationReport, ValidationScope
from aklr.core.validation.overlay import main
from aklr.core.validation.report import PlatformRecord
from tests.op_case import GEMM_KERNEL_SOURCE, OpCase

_PLATFORM = PlatformRecord("gfx950", "MI355X", 1, "7", "2", "3", "0.3")
_OTHER_KERNEL = GEMM_KERNEL_SOURCE + "# another kernel\n"
_PR_HEAD = "a" * 40


@pytest.fixture(autouse=True)
def _triton_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    """The schemas here require triton, which a CPU test machine may lack."""
    monkeypatch.setattr(toolchain, "toolchain_version", lambda name: "3.8.0")


def _kernel(source: str) -> dict:
    return {
        "language": "triton",
        "targets": [{"arch": "gfx950", "hardware": "MI355X"}],
        "requires": {"triton": ">=0"},
        "entry_point": "kernel.py::run",
        "sources": [{"path": "kernel.py", "content": source}],
    }


def _gemm(source: str = GEMM_KERNEL_SOURCE, speedup: float | None = None, n: int = 1) -> OpContract:
    """A gemm schema of the workloads m=1..n, each stored passed at speedup with the time the mocked tasks measure
    (None: unmeasured)."""
    case = OpCase.of("gemm@1.0")
    workloads = []
    for m in range(1, n + 1):
        point = case.point.model_copy(update={"axes": case.point.axes | {"m": m}})
        workload = case.contract.workload_for(point, {})
        if speedup is not None:
            measured = {"accuracy": "passed", "speedup": speedup, "microseconds": 1000.0}
            workload = workload.model_copy(update=measured)
        workloads.append(workload)
    return case.contract.narrow(case.point, workloads=workloads, kernel=_kernel(source))


def _norm(epsilon: float, speedup: float | None = None) -> OpContract:
    """An rmsnorm schema of one workload at the scalar epsilon, stored passed at speedup (None: unmeasured)."""
    case = OpCase.of("rmsnorm@1.0")
    workload = case.contract.workload_for(case.point, {"epsilon": epsilon})
    if speedup is not None:
        workload = workload.model_copy(update={"accuracy": "passed", "speedup": speedup})
    return case.contract.narrow(case.point, workloads=[workload], kernel=_kernel(GEMM_KERNEL_SOURCE))


class _Tasks:
    """The bench's task processes, mocked: each workload's opponent took ``ratios[first axis value]`` times its
    Candidate's time on one trial; a string is a finding's code instead."""

    def __init__(self, ratios: dict[int, float | str]) -> None:
        self.ratios = ratios

    def for_devices(self, *_args, **_kwargs) -> "_Tasks":
        return self

    def __enter__(self) -> "_Tasks":
        return self

    def __exit__(self, *_exc) -> None:
        return None

    def submit(self, run, **_options) -> Future:
        task = run.__self__
        results = []
        for workload in task.workloads:
            axes = workload.key.axes
            outcome = self.ratios[next(iter(axes.values()))]
            result: dict = {"key": {"axes": axes}}
            if isinstance(outcome, str):
                where = {"schema_path": task.schema_path, "workload": {"axes": axes}}
                result["findings"] = [{"code": outcome, "detail": "scripted"} | where]
            else:
                result |= {"candidate_ms": [1.0], "opponent_ms": [outcome]}
            results.append(result)
        future: Future = Future()
        future.set_result(json.dumps(results))
        return future


class _Repo:
    """A checkout with schemas, its validation run with the bench's tasks mocked, and the overlay of that run."""

    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.root = root
        self.monkeypatch = monkeypatch
        self.report_dir = root.parent / "validation-report"
        self._git("init", "-q")
        monkeypatch.chdir(root)

    def _git(self, *args: str) -> str:
        argv = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(self.root), *args]
        return subprocess.run(argv, check=True, capture_output=True, text=True).stdout.strip()

    def write(self, schema: OpContract, uuid: str) -> Path:
        directory = f"aklr/plugins/aiter/provider/{schema.op_type}/impls/triton/{schema.name}"
        path = self.root / directory / f"{uuid:0>16}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(schema.schema_text(), encoding="utf-8")
        return path

    def commit(self) -> str:
        self._git("add", "-A")
        self._git("commit", "-q", "--allow-empty", "-m", "c")
        return self._git("rev-parse", "HEAD")

    def validate(self, ratios: dict[int, float | str], base: str | None, *paths: Path) -> str:
        """Commit, measure ``paths`` against ``base`` and write the report as ``python -m aklr validate`` does;
        the commit measured."""
        head = self.commit()
        scope = ValidationScope(self.root, head, base, paths, paths)
        self.monkeypatch.setattr("aklr.core.validation.validators.bench.validator.Executor", _Tasks(ratios))
        bench = BenchValidator(["cuda:0"]).run(scope, _PLATFORM)
        relative = tuple(map(scope.relative_path, paths))
        report = ValidationReport(
            head_sha=head,
            base_sha=base,
            platform=_PLATFORM,
            schema_paths=relative,
            bench_paths=relative,
            validators=(bench,),
        )
        report.write(self.report_dir)
        report.write_schemas(self.root, self.report_dir / "schemas")
        return head

    def overlay(self, *options: str) -> dict:
        assert main(["--report", str(self.report_dir), *options]) == 0
        return json.loads((self.report_dir / "measurement_manifest.json").read_text())

    def relative(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    def measured(self, path: Path) -> list[float | None]:
        """The speedups the overlay holds for a schema; ``FileNotFoundError`` without its file."""
        text = (self.report_dir / "rl-measured-overlay" / self.relative(path)).read_text()
        return [w.get("speedup") for w in json.loads(text)["workloads"]]


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Repo:
    root = tmp_path / "checkout"
    root.mkdir()
    return _Repo(root, monkeypatch)


def _plan(point: dict) -> tuple:
    """What a point's plan was: (is_released, defends, holds, versus, expected_threshold, admission)."""
    names = ("is_released", "defends", "holds", "versus", "expected_threshold", "admission")
    return tuple(point[name] for name in names)


def test_a_schema_measured_within_the_write_back_tolerance_is_in_the_overlay_all_the_same(
    repo: _Repo,
) -> None:
    """validate's schemas/ holds only the files a run moved by more than 2%: the next stage would take a run
    that measured 1.51 where 1.5 is committed for a run that measured nothing."""
    steady = repo.write(_gemm(speedup=1.5), "1")
    other = repo.write(_gemm(_OTHER_KERNEL, speedup=1.5), "2")
    repo.validate({1: 1.51}, None, steady, other)
    manifest = repo.overlay()
    assert not (repo.report_dir / "schemas").exists()
    assert repo.measured(steady) == [1.51]
    assert repo.measured(other) == [1.51]
    assert [p["artifact_state"] for p in manifest["points"]] == ["MEASURED_UNCHANGED", "MEASURED_UNCHANGED"]
    assert manifest["has_bench_paths"] is True
    assert manifest["bench_paths"] == [repo.relative(steady), repo.relative(other)]


def test_a_schema_validate_wrote_back_is_marked_updated(repo: _Repo) -> None:
    path = repo.write(_gemm(speedup=1.5), "1")
    repo.validate({1: 1.8}, None, path)
    (point,) = repo.overlay()["points"]
    assert (repo.report_dir / "schemas" / repo.relative(path)).exists()
    assert repo.measured(path) == [1.8]
    assert point["artifact_state"] == "MEASURED_UPDATED"
    assert point["measured"] == {"accuracy": "passed", "speedup": 1.8, "microseconds": 1000.0}


def test_the_manifest_names_the_pull_requests_head_the_commit_measured_and_the_base(repo: _Repo) -> None:
    """CI validates a pull request's merge commit, which is not the head a later stage checks out by."""
    repo.write(_gemm(_OTHER_KERNEL, speedup=1.2), "1")
    base = repo.commit()
    path = repo.write(_gemm(), "2")
    tested = repo.validate({1: 1.3}, base, path)
    manifest = repo.overlay("--pr-head", _PR_HEAD)
    assert (manifest["pr_head_sha"], manifest["tested_sha"], manifest["base_sha"]) == (_PR_HEAD, tested, base)
    assert manifest["mode"] == "pr_incremental"
    assert repo.overlay()["pr_head_sha"] == tested


def test_the_overlays_digest_is_of_its_files(repo: _Repo) -> None:
    one, two = repo.write(_gemm(speedup=1.5), "1"), repo.write(_gemm(_OTHER_KERNEL, speedup=1.5), "2")
    repo.validate({1: 1.6}, None, one, two)
    manifest = repo.overlay()
    overlay = repo.report_dir / manifest["overlay_dir"]
    files = {
        p.relative_to(overlay).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(overlay.rglob("*.json"))
    }
    assert list(manifest["overlay_files"].items()) == list(files.items())
    lines = "".join(f"{path}\0{digest}\n" for path, digest in files.items())
    assert manifest["overlay_sha256"] == hashlib.sha256(lines.encode()).hexdigest()
    assert sorted(files) == sorted(map(repo.relative, (one, two)))


class TestPlan:
    """Per point, what decided its threshold and its admission: a stage that asks more of a changed point than
    validate does needs to tell a new or edited one from one the base already holds."""

    def test_a_kernel_new_to_a_released_base_enters_hard_against_its_incumbent(self, repo: _Repo) -> None:
        repo.write(_gemm(_OTHER_KERNEL, speedup=1.2), "1")
        base = repo.commit()
        path = repo.write(_gemm(), "2")
        repo.validate({1: 1.04}, base, path)
        (point,) = repo.overlay()["points"]
        assert _plan(point) == (True, False, False, "incumbent", "hard_entry", "hard_entry")
        # the speedup written is over the baseline: the incumbent's 1.2 times the 1.04 over it
        assert point["measured"]["speedup"] == 1.248

    def test_a_kernel_new_to_a_released_base_without_an_incumbent_enters_hard_against_the_baseline(
        self, repo: _Repo
    ) -> None:
        repo.write(_norm(1e-3, speedup=1.2), "1")
        base = repo.commit()
        path = repo.write(_gemm(), "2")
        repo.validate({1: 1.3}, base, path)
        (point,) = repo.overlay()["points"]
        assert _plan(point) == (True, False, False, "baseline", "hard_entry", "hard_entry")

    def test_a_point_the_change_measures_at_other_scalars_retains_and_is_admitted_hard(
        self, repo: _Repo
    ) -> None:
        """The base holds the kernel at this point, not at these scalars."""
        path = repo.write(_norm(1e-3, speedup=1.06), "2")
        base = repo.commit()
        path.write_text(_norm(1e-4, speedup=1.06).schema_text(), encoding="utf-8")
        size = next(iter(_norm(1e-3).workloads[0].axes.values()))
        repo.validate({size: 1.1}, base, path)
        (point,) = repo.overlay()["points"]
        assert _plan(point) == (True, True, False, "baseline", "retain", "hard_entry")
        assert point["scalars"] == _norm(1e-4).workloads[0].scalars != _norm(1e-3).workloads[0].scalars

    def test_a_point_the_base_holds_as_it_is_retains_and_is_admitted_soft(self, repo: _Repo) -> None:
        path = repo.write(_gemm(speedup=1.06), "2")
        base = repo.commit()
        repo.validate({1: 1.04}, base, path)
        manifest = repo.overlay()
        assert _plan(manifest["points"][0]) == (True, True, True, "baseline", "retain", "soft_entry")
        assert manifest["soft_admissions"] == [repo.relative(path)]

    def test_without_a_base_every_point_retains_and_a_new_one_is_admitted_hard(self, repo: _Repo) -> None:
        path = repo.write(_gemm(), "2")
        repo.validate({1: 1.08}, None, path)
        manifest = repo.overlay()
        assert _plan(manifest["points"][0]) == (False, False, False, "baseline", "retain", "hard_entry")
        assert (manifest["mode"], manifest["base_sha"]) == ("full_no_base", None)

    def test_a_first_release_is_not_released(self, repo: _Repo) -> None:
        base = repo.commit()
        path = repo.write(_gemm(), "2")
        repo.validate({1: 1.08}, base, path)
        manifest = repo.overlay()
        assert _plan(manifest["points"][0]) == (False, False, False, "baseline", "retain", "hard_entry")
        assert manifest["mode"] == "pr_incremental"

    def test_the_plan_is_the_runs_own_whatever_the_overlay_is_written_under(
        self, repo: _Repo, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Planned again here it would depend on this process: without the incumbent's toolchain, or at another
        AKLR_MIN_SPEEDUP, the same report would read as timed against the baseline."""
        repo.write(_gemm(_OTHER_KERNEL, speedup=1.2), "1")
        base = repo.commit()
        path = repo.write(_gemm(), "2")
        repo.validate({1: 1.07}, base, path)
        monkeypatch.setattr(toolchain, "toolchain_version", lambda name: None)
        monkeypatch.setenv("AKLR_MIN_SPEEDUP", "2.0")
        manifest = repo.overlay()
        assert _plan(manifest["points"][0]) == (True, False, False, "incumbent", "hard_entry", "hard_entry")
        assert manifest["min_speedup"] == 1.05


def test_a_point_is_named_as_dispatch_traces_it(repo: _Repo) -> None:
    """The next stage looks for the point in the ``[aklr op]`` lines of a server: its contract, its scenario, its
    axes and the kernel, as those lines write them."""
    schema = _gemm(n=2)
    path = repo.write(schema, "2")
    repo.validate({1: 1.3, 2: 1.4}, None, path)
    points = repo.overlay()["points"]
    case = OpCase.of("gemm@1.0")
    assert [p["workload_key"] for p in points] == ["m=1", "m=2"]
    for point, workload in zip(points, schema.workloads, strict=True):
        traced = schema.point(workload.axes)
        assert point["contract_id"] == "gemm@1.0"
        assert point["scenario"] == case.contract.name_at(traced)
        assert point["point"] == ",".join(f"{a}={v}" for a, v in traced.axes.items())
        assert point["kernel_hash"] == schema.kernel.content_hash
        assert point["kernel_ref"] == f"triton:{schema.name}:{schema.kernel.content_hash[:12]}"
        assert point["any_size_axes"] == [a for a, spec in case.contract.axes.items() if spec.any_size]


def test_a_schema_the_bench_could_not_measure_has_no_overlay_file(repo: _Repo) -> None:
    measured, faulted = repo.write(_gemm(speedup=1.5), "1"), repo.write(_gemm(_OTHER_KERNEL, n=2), "2")
    repo.validate({1: 1.6, 2: "platform_fault"}, None, measured, faulted)
    manifest = repo.overlay()
    states = {(p["schema_path"], p["workload_key"]): p["artifact_state"] for p in manifest["points"]}
    assert states == {
        (repo.relative(measured), "m=1"): "MEASURED_UPDATED",
        (repo.relative(faulted), "m=1"): "NOT_MEASURED",
        (repo.relative(faulted), "m=2"): "NOT_MEASURED",
    }
    assert list(manifest["overlay_files"]) == [repo.relative(measured)]
    with pytest.raises(FileNotFoundError):
        repo.measured(faulted)


def _refused(repo: _Repo, capsys) -> str:
    with pytest.raises(SystemExit) as exit_info:
        main(["--report", str(repo.report_dir)])
    assert exit_info.value.code == 2
    assert not (repo.report_dir / "measurement_manifest.json").exists()
    return capsys.readouterr().err


def test_a_schema_edited_since_the_run_is_refused(repo: _Repo, capsys) -> None:
    """HEAD is still the commit measured; the file is not that commit's, and would get its measurements."""
    path = repo.write(_gemm(speedup=1.5), "1")
    tested = repo.validate({1: 1.6}, None, path)
    path.write_text(_gemm(_OTHER_KERNEL, speedup=1.5).schema_text(), encoding="utf-8")
    assert f"{repo.relative(path)} is not the file of {tested[:12]}" in _refused(repo, capsys)


def _edit_report(repo: _Repo, edit) -> None:
    path = repo.report_dir / "report.json"
    report = json.loads(path.read_text())
    edit(next(v for v in report["validators"] if v["name"] == "bench"))
    path.write_text(json.dumps(report))


def test_a_report_of_another_kernel_than_the_checkouts_is_refused(repo: _Repo, capsys) -> None:
    """A run on an edited working tree names the commit and measured something else."""
    repo.validate({1: 1.6}, None, repo.write(_gemm(speedup=1.5), "1"))
    _edit_report(repo, lambda bench: bench["records"][0].update(kernel_hash="0" * 64))
    assert "the report measured another kernel than the checkout holds" in _refused(repo, capsys)


def test_a_report_of_other_scalars_than_the_checkouts_is_refused(repo: _Repo, capsys) -> None:
    path = repo.write(_norm(1e-3, speedup=1.06), "1")
    size = next(iter(_norm(1e-3).workloads[0].axes.values()))
    repo.validate({size: 1.1}, None, path)

    def other_epsilon(bench: dict) -> None:
        (measured,) = bench["evaluations"][repo.relative(path)].values()
        measured["scalars"]["epsilon"] = 0.5

    _edit_report(repo, other_epsilon)
    assert "at other scalars than the checkout holds" in _refused(repo, capsys)


@pytest.mark.parametrize(
    ("any_size_axes", "refused"),
    [(None, "carry no any_size_axes: validate again"), (["m", "n", "k"], "are not the contract's")],
)
def test_a_report_whose_any_size_axes_are_not_the_contracts_is_refused(
    repo: _Repo, capsys, any_size_axes, refused: str
) -> None:
    """The manifest hands on the axes a trace may carry at any size: taken from the record of the run, and checked
    against the contract, so that no other axis is let free."""
    repo.validate({1: 1.6}, None, repo.write(_gemm(speedup=1.5), "1"))
    _edit_report(repo, lambda bench: bench["records"][0].update(any_size_axes=any_size_axes))
    assert refused in _refused(repo, capsys)


def test_a_report_without_its_plan_is_refused(repo: _Repo, capsys) -> None:
    """A report an earlier AKLR wrote: its records do not say what decided their thresholds."""
    repo.validate({1: 1.6}, None, repo.write(_gemm(speedup=1.5), "1"))
    _edit_report(repo, lambda bench: bench["records"][0].update(admission=None))
    assert "carry no plan: validate again" in _refused(repo, capsys)


def _bench_path(repo: _Repo, path: str) -> None:
    """Rewrite the report as one that benched ``path``."""
    file = repo.report_dir / "report.json"
    report = json.loads(file.read_text())
    report["bench_paths"] = report["schema_paths"] = [path]
    file.write_text(json.dumps(report))


def test_a_bench_path_that_is_not_a_schemas_path_in_the_repository_is_refused(repo: _Repo, capsys) -> None:
    """The overlay is written at each bench path under its own directory: an absolute path, or one that climbs
    out, would name the committed schema itself, and the overlay's text would be written over it."""
    path = repo.write(_gemm(speedup=1.5), "1")
    repo.validate({1: 1.6}, None, path)
    committed = path.read_bytes()
    relative = repo.relative(path)
    escaping = [
        str(path),
        f"../checkout/{relative}",
        f"aklr/plugins/../plugins/{relative.split('/', 2)[2]}",
        "x.json",
    ]
    for named in escaping:
        _bench_path(repo, named)
        assert "is not a schema file's path in the repository" in _refused(repo, capsys), named
    assert path.read_bytes() == committed
    assert not (repo.report_dir / "rl-measured-overlay").exists()


def test_a_bench_path_behind_a_link_or_missing_is_refused(repo: _Repo, capsys) -> None:
    path = repo.write(_gemm(speedup=1.5), "1")
    repo.validate({1: 1.6}, None, path)
    linked = path.parent.parent / "linked"
    linked.symlink_to(path.parent, target_is_directory=True)
    _bench_path(repo, repo.relative(linked / path.name))
    assert "is not a file of this checkout, or is behind a link" in _refused(repo, capsys)
    _bench_path(repo, repo.relative(path.with_name("0" * 15 + "9.json")))
    assert "is not a file of this checkout, or is behind a link" in _refused(repo, capsys)


def test_a_schema_of_several_targets_is_measured_and_not_written(repo: _Repo) -> None:
    """A schema holds measurements for one kernel target only: with them, dispatch would refuse the file, and
    with it every schema of the overlay."""
    schema = _gemm()
    both = _kernel(GEMM_KERNEL_SOURCE) | {
        "targets": [{"arch": "gfx950", "hardware": "MI355X"}, {"arch": "gfx942", "hardware": "MI300X"}]
    }
    path = repo.write(schema.model_copy(update={"kernel": type(schema.kernel).model_validate(both)}), "1")
    repo.validate({1: 1.6}, None, path)
    manifest = repo.overlay()
    assert manifest["overlay_files"] == {}
    assert [p["artifact_state"] for p in manifest["points"]] == ["MEASURED_NOT_WRITTEN"]
    assert (
        "its kernel targets are not this device alone" in manifest["unwritten_schemas"][repo.relative(path)]
    )
    assert manifest["points"][0]["measured"]["speedup"] == 1.6


def test_a_run_that_benched_nothing_has_an_empty_overlay(repo: _Repo) -> None:
    """A change of routes alone: validate's scope holds no schema to measure."""
    tested = repo.validate({}, None)
    manifest = repo.overlay()
    assert (manifest["has_bench_paths"], manifest["points"], manifest["overlay_files"]) == (False, [], {})
    assert manifest["tested_sha"] == tested
    assert (repo.report_dir / "rl-measured-overlay").is_dir()


def test_an_earlier_overlay_is_replaced(repo: _Repo) -> None:
    path = repo.write(_gemm(speedup=1.5), "1")
    repo.validate({1: 1.6}, None, path)
    stale = repo.report_dir / "rl-measured-overlay" / "stale.json"
    stale.parent.mkdir(parents=True)
    stale.write_text("{}")
    repo.overlay()
    assert not stale.exists()


def test_a_checkout_at_another_commit_than_the_reports_is_refused(repo: _Repo, capsys) -> None:
    path = repo.write(_gemm(speedup=1.5), "1")
    tested = repo.validate({1: 1.6}, None, path)
    repo.commit()
    with pytest.raises(SystemExit) as exit_info:
        main(["--report", str(repo.report_dir)])
    assert exit_info.value.code == 2
    assert f"the report measured {tested[:12]}" in capsys.readouterr().err
    assert not (repo.report_dir / "measurement_manifest.json").exists()


def test_a_directory_without_a_report_is_refused(repo: _Repo, capsys) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--report", str(repo.report_dir)])
    assert exit_info.value.code == 2
    assert "report.json" in capsys.readouterr().err
