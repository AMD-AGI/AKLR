# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.


import json
import subprocess
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from pydantic import TypeAdapter

from aklr.core.contract.op import OpContract
from aklr.core.contract.spec import WorkloadSpec
from aklr.core.platform import toolchain
from aklr.core.platform.device import DeviceTarget
from aklr.core.validation import ValidationScope
from aklr.core.validation.report import PlatformRecord
from aklr.core.validation.validators.bench import BenchValidator, InputSampler, OpBench
from tests.op_case import GEMM_KERNEL_SOURCE, OpCase

_TARGET = DeviceTarget.from_names("gfx950", "MI355X")
_PLATFORM = PlatformRecord("gfx950", "MI355X", 1, "7", "2", "3", "0.3")
_OTHER_KERNEL = GEMM_KERNEL_SOURCE + "# another kernel\n"
_HARDWARE = {"gfx950": "MI355X", "gfx942": "MI300X"}
_BASELINE = "aklr.plugins.aiter.provider.gemm.baseline.GemmBaseline"


@pytest.fixture(autouse=True)
def _triton_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    """The schemas here require triton, which a CPU test machine may lack."""
    monkeypatch.setattr(toolchain, "toolchain_version", lambda name: "3.8.0")


def _kernel(source: str | None = GEMM_KERNEL_SOURCE, arch: str = "gfx950", requires: str = ">=0") -> dict:
    """A triton kernel of one source; None: a definition's, without sources."""
    return {
        "language": "triton",
        "targets": [{"arch": arch, "hardware": _HARDWARE[arch]}],
        "requires": {"triton": requires},
        "entry_point": "kernel.py::run",
        "sources": [] if source is None else [{"path": "kernel.py", "content": source}],
    }


def _schema(
    source: str | None = GEMM_KERNEL_SOURCE,
    speedup: float | None = None,
    n: int = 1,
    arch: str = "gfx950",
    requires: str = ">=0",
    failed: tuple[int, ...] = (),
) -> OpContract:
    """A gemm schema of the workloads m=1..n, each stored passed at speedup (None: unmeasured), those in failed
    stored failed."""
    case = OpCase.of("gemm@1.0")
    workloads = []
    for m in range(1, n + 1):
        point = case.point.model_copy(update={"axes": case.point.axes | {"m": m}})
        workload = case.contract.workload_for(point, {})
        if m in failed:
            workload = workload.model_copy(update={"accuracy": "failed"})
        elif speedup is not None:
            workload = workload.model_copy(update={"accuracy": "passed", "speedup": speedup})
        workloads.append(workload)
    return case.contract.narrow(case.point, workloads=workloads, kernel=_kernel(source, arch, requires))


def _norm_schema(
    epsilon: float, source: str = GEMM_KERNEL_SOURCE, speedup: float | None = None
) -> OpContract:
    """An rmsnorm schema of one workload at the scalar epsilon, stored passed at speedup (None: unmeasured)."""
    case = OpCase.of("rmsnorm@1.0")
    workload = case.contract.workload_for(case.point, {"epsilon": epsilon})
    if speedup is not None:
        workload = workload.model_copy(update={"accuracy": "passed", "speedup": speedup})
    return case.contract.narrow(case.point, workloads=[workload], kernel=_kernel(source))


def _group_schema(ep_size: int) -> OpContract:
    """A mega_moe schema of one workload, on an expert-parallel group of ep_size ranks."""
    case = OpCase.of("mega_moe@1.0")
    point = case.point.model_copy(update={"attrs": case.point.attrs | {"ep_size": ep_size}})
    return case.contract.narrow(point, workloads=[case.contract.workload_for(point, {})], kernel=_kernel())


def _tp_schema(tp_size: int) -> OpContract:
    """A latent-MoE tail schema of one workload, on a tensor-parallel group of tp_size ranks: an op type with no
    bench of its own."""
    case = OpCase.of("kimi_k3_latent_moe_tail@1.0")
    point = case.point.model_copy(update={"attrs": case.point.attrs | {"tp_size": tp_size}})
    return case.contract.narrow(point, workloads=[case.contract.workload_for(point, {})], kernel=_kernel())


def _timed(ratio: float) -> dict:
    """A task's result for a workload whose opponent took ratio times its Candidate's time on one trial."""
    return {"candidate_ms": [1.0], "opponent_ms": [ratio]}


class _Tasks:
    """The bench's task processes, mocked: a task answers for each of its workloads with the outcome scripted
    for it, by its axes' first value: a result's fields, a finding's code, or None for no result."""

    def __init__(self, outcomes: dict[int, dict | str | None] | None = None, error: Exception | None = None):
        self.outcomes = outcomes or {}
        self.error = error
        self.submitted: list[
            tuple[str, int, dict]
        ] = []  # each task's schema path, workload count and options

    def for_devices(self, *_args, **_kwargs) -> "_Tasks":
        return self

    def __enter__(self) -> "_Tasks":
        return self

    def __exit__(self, *_exc) -> None:
        return None

    def submit(self, run, **options) -> Future:
        task = run.__self__  # the task submitted: its schema path and workloads are what a real task reads
        self.submitted.append((task.schema_path, len(task.workloads), options))
        future: Future = Future()
        if self.error is not None:
            future.set_exception(self.error)
            return future
        results = []
        for workload in task.workloads:
            axes = workload.key.axes
            outcome = self.outcomes.get(next(iter(axes.values())), {})
            if isinstance(outcome, str):
                finding = {"code": outcome, "schema_path": task.schema_path, "workload": {"axes": axes}}
                outcome = {"findings": [finding | {"detail": "scripted"}]}
            if outcome is not None:
                results.append({"key": {"axes": axes}} | outcome)
        future.set_result(json.dumps(results))
        return future


class _Repo:
    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.root = root
        self.monkeypatch = monkeypatch
        self._git("init", "-q")

    def _git(self, *args: str) -> str:
        argv = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(self.root), *args]
        return subprocess.run(argv, check=True, capture_output=True, text=True).stdout.strip()

    def write(self, schema: OpContract, uuid: str, name: str | None = None) -> Path:
        path = (
            self.root
            / f"aklr/plugins/aiter/provider/{schema.op_type}/impls/triton/{name or schema.name}/{uuid:0>16}.json"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(schema.schema_text(), encoding="utf-8")
        return path

    def commit(self) -> str:
        self._git("add", "-A")
        self._git("commit", "-q", "--allow-empty", "-m", "c")
        return self._git("rev-parse", "HEAD")

    def _scope(self, base: str | None, paths: tuple[Path, ...]) -> ValidationScope:
        return ValidationScope(self.root, self.commit(), base, paths, paths)

    def plans(self, base: str | None, *paths: Path, validator: BenchValidator | None = None) -> list:
        return (validator or BenchValidator(["cuda:0"])).plan(self._scope(base, paths), _TARGET)

    def run(self, tasks: _Tasks, base: str | None, *paths: Path, validator: BenchValidator | None = None):
        self.monkeypatch.setattr("aklr.core.validation.validators.bench.validator.Executor", tasks)
        return (validator or BenchValidator(["cuda:0"])).run(self._scope(base, paths), _PLATFORM)


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Repo:
    return _Repo(tmp_path, monkeypatch)


def _only(plans: list):
    assert len(plans) == 1
    assert len(plans[0].workloads) == 1
    return plans[0].workloads[0]


def _baseline(workload) -> tuple:
    """A planned workload timed against the Baseline: its opponent's kind, its threshold and the Baseline's name."""
    return workload.opponent.label, workload.threshold, workload.opponent.baseline


def _written(report) -> dict:
    """The workloads the report writes back for its only schema, by key."""
    (evaluations,) = report.evaluations.values()
    return evaluations


def _codes(findings) -> list[str]:
    return [f.code for f in findings]


class TestPlan:
    def test_a_kernel_less_schema_is_not_benched(self, repo: _Repo) -> None:
        assert repo.plans(None, repo.write(_schema(source=None), "1")) == []

    @pytest.mark.parametrize("is_released", [False, True], ids=["first_release", "released"])
    def test_without_an_incumbent_the_baseline_is_timed(self, repo: _Repo, is_released: bool) -> None:
        if is_released:
            repo.write(_schema(), "1", name="another_schema")
        base = repo.commit()
        workload = _only(repo.plans(base, repo.write(_schema(), "2")))
        assert _baseline(workload) == ("baseline", "hard_entry" if is_released else "retain", _BASELINE)

    def test_without_a_base_the_baseline_is_timed_at_retain(self, repo: _Repo) -> None:
        workload = _only(repo.plans(None, repo.write(_schema(), "2")))
        assert _baseline(workload) == ("baseline", "retain", _BASELINE)

    def test_a_candidate_that_is_its_own_incumbent_retains_against_the_baseline(self, repo: _Repo) -> None:
        path = repo.write(_schema(speedup=1.5), "1")
        base = repo.commit()
        assert _baseline(_only(repo.plans(base, path))) == ("baseline", "retain", _BASELINE)

    def test_an_incumbent_without_a_stored_speedup_leaves_the_baseline_to_be_timed(
        self, repo: _Repo, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # a speedup over it could not be carried to one over the Baseline, which a passed workload must have
        monkeypatch.setenv("AKLR_MIN_SPEEDUP", "0")  # an unmeasured base kernel serves
        repo.write(_schema(_OTHER_KERNEL), "1")
        base = repo.commit()
        workload = _only(repo.plans(base, repo.write(_schema(), "2")))
        assert _baseline(workload) == ("baseline", "hard_entry", _BASELINE)

    def test_another_incumbent_is_timed_at_hard_entry_with_its_stored_speedup(self, repo: _Repo) -> None:
        repo.write(_schema(_OTHER_KERNEL, speedup=2.0), "1")
        base = repo.commit()
        workload = _only(repo.plans(base, repo.write(_schema(), "2")))
        opponent = workload.opponent
        assert (opponent.label, workload.threshold, opponent.stored_speedup, opponent.baseline) == (
            "incumbent",
            "hard_entry",
            2.0,
            _BASELINE,
        )
        assert opponent.path.endswith("0000000000000001.json")

    def test_an_incumbent_measured_at_other_scalars_leaves_the_baseline_to_be_timed(
        self, repo: _Repo
    ) -> None:
        # its stored speedup is of another call: carried over, it would write a wrong one against the Baseline
        repo.write(_norm_schema(1e-3, _OTHER_KERNEL, speedup=2.0), "1")
        base = repo.commit()
        workload = _only(repo.plans(base, repo.write(_norm_schema(1e-4), "2")))
        assert workload.opponent.label == "baseline"

    def test_an_incumbent_measured_at_the_same_scalars_is_timed(self, repo: _Repo) -> None:
        repo.write(_norm_schema(1e-3, _OTHER_KERNEL, speedup=2.0), "1")
        base = repo.commit()
        workload = _only(repo.plans(base, repo.write(_norm_schema(1e-3), "2")))
        assert (workload.opponent.label, workload.opponent.stored_speedup) == ("incumbent", 2.0)

    def test_a_schema_that_does_not_parse_is_its_own_finding_and_the_others_are_planned(
        self, repo: _Repo
    ) -> None:
        broken = repo.root / f"aklr/plugins/aiter/provider/gemm/impls/triton/broken/{'1':0>16}.json"
        broken.parent.mkdir(parents=True)
        broken.write_text("{not json", encoding="utf-8")
        broken_plan, plan = repo.plans(None, broken, repo.write(_schema(), "2"))
        assert (broken_plan.workloads, _codes(broken_plan.findings)) == ((), ["schema_invalid"])
        assert (len(plan.workloads), plan.findings) == (1, ())

    def test_the_incumbent_with_the_higher_stored_speedup_is_chosen(self, repo: _Repo) -> None:
        repo.write(_schema(_OTHER_KERNEL, speedup=1.5), "1")
        repo.write(_schema(_OTHER_KERNEL + "# third\n", speedup=2.5), "3")
        base = repo.commit()
        assert _only(repo.plans(base, repo.write(_schema(), "2"))).opponent.stored_speedup == 2.5

    def test_among_equal_stored_speedups_the_incumbent_is_the_one_dispatch_serves(self, repo: _Repo) -> None:
        schemas = [_schema(_OTHER_KERNEL + f"# {i}\n", speedup=2.0) for i in "13"]
        for name, schema in zip("13", schemas, strict=True):
            repo.write(schema, name)
        base = repo.commit()
        served = max(schemas, key=lambda s: s.rank_key(s.workloads[0]))
        opponent = _only(repo.plans(base, repo.write(_schema(), "2"))).opponent
        assert opponent.schema.kernel.content_hash == served.kernel.content_hash

    def test_the_own_kernel_is_preferred_to_a_faster_incumbent(self, repo: _Repo) -> None:
        repo.write(_schema(_OTHER_KERNEL, speedup=3.0), "1")
        path = repo.write(_schema(speedup=1.1), "2")
        base = repo.commit()
        assert _only(repo.plans(base, path)).opponent.label == "baseline"

    def test_a_base_schema_that_does_not_qualify_is_no_incumbent(self, repo: _Repo) -> None:
        repo.write(_schema(_OTHER_KERNEL, speedup=1.0), "1")  # below AKLR_MIN_SPEEDUP's 1.05
        base = repo.commit()
        workload = _only(repo.plans(base, repo.write(_schema(), "2")))
        assert _baseline(workload) == ("baseline", "hard_entry", _BASELINE)

    def test_a_base_kernel_the_change_deletes_is_no_incumbent(self, repo: _Repo) -> None:
        deleted = repo.write(_schema(_OTHER_KERNEL, speedup=2.0), "1")
        base = repo.commit()
        deleted.unlink()
        workload = _only(repo.plans(base, repo.write(_schema(), "2")))
        assert _baseline(workload) == ("baseline", "hard_entry", _BASELINE)

    def test_a_base_kernel_the_change_replaces_in_its_file_is_no_incumbent(self, repo: _Repo) -> None:
        repo.write(_schema(_OTHER_KERNEL, speedup=2.0), "1")
        base = repo.commit()
        workload = _only(repo.plans(base, repo.write(_schema(), "1")))
        assert _baseline(workload) == ("baseline", "hard_entry", _BASELINE)

    def test_a_base_kernel_the_change_moves_to_another_file_is_still_the_incumbent(self, repo: _Repo) -> None:
        moved = repo.write(_schema(_OTHER_KERNEL, speedup=2.0), "1")
        base = repo.commit()
        moved.rename(moved.with_name(f"{'3':0>16}.json"))
        workload = _only(repo.plans(base, repo.write(_schema(), "2")))
        assert (workload.opponent.label, workload.opponent.stored_speedup) == ("incumbent", 2.0)

    @pytest.mark.parametrize(("arch", "label"), [("gfx950", "incumbent"), ("gfx942", "baseline")])
    def test_only_a_base_kernel_that_runs_on_the_target_is_an_incumbent(
        self, repo: _Repo, arch: str, label: str
    ) -> None:
        repo.write(_schema(_OTHER_KERNEL, arch=arch, speedup=2.0), "1")
        base = repo.commit()
        candidate = repo.write(_schema(), "2")
        assert _only(repo.plans(base, candidate)).opponent.label == label

    def test_a_base_file_that_is_not_json_is_the_platforms(self, repo: _Repo) -> None:
        broken = repo.root / f"aklr/plugins/aiter/provider/gemm/impls/triton/{_schema().name}/{'1':0>16}.json"
        broken.parent.mkdir(parents=True)
        broken.write_text("{not json", encoding="utf-8")
        base = repo.commit()
        (plan,) = repo.plans(base, repo.write(_schema(), "2"))
        assert plan.workloads == ()
        assert _codes(plan.findings) == ["platform_fault"]

    def test_a_base_file_of_another_format_is_ignored(self, repo: _Repo) -> None:
        other = repo.root / f"aklr/plugins/aiter/provider/gemm/impls/triton/{_schema().name}/{'1':0>16}.json"
        other.parent.mkdir(parents=True)
        other.write_text('{"contract_id": "gemm@1.0"}', encoding="utf-8")
        base = repo.commit()
        (plan,) = repo.plans(base, repo.write(_schema(), "2"))
        assert plan.findings == ()
        assert plan.workloads[0].opponent.label == "baseline"

    def test_a_kernel_for_other_hardware_is_skipped(self, repo: _Repo) -> None:
        (plan,) = repo.plans(None, repo.write(_schema(arch="gfx942"), "2"))
        assert (plan.workloads, plan.findings) == ((), ())
        assert plan.skipped == "the kernel targets gfx942/MI300X, not this gfx950/MI355X"

    def test_a_kernel_whose_requires_this_environment_misses_is_skipped(self, repo: _Repo) -> None:
        (plan,) = repo.plans(None, repo.write(_schema(requires=">=99"), "2"))
        assert plan.workloads == ()
        assert plan.findings == ()
        assert plan.skipped.startswith("triton ")

    def test_untimed_the_workloads_not_recorded_failed_are_checked_against_nothing(self, repo: _Repo) -> None:
        repo.write(_schema(_OTHER_KERNEL, speedup=2.0), "1")
        base = repo.commit()
        path = repo.write(_schema(n=2, failed=(1,)), "2")
        (plan,) = repo.plans(base, path, validator=BenchValidator(["cuda:0"], timed=False))
        assert [(str(w.key), w.opponent.label) for w in plan.workloads] == [("m=2", "nothing")]


class TestTasks:
    def test_a_long_schema_is_split_into_even_tasks_of_at_most_sixteen_workloads(self, repo: _Repo) -> None:
        tasks = _Tasks()
        repo.run(tasks, None, repo.write(_schema(n=40), "2"))
        assert sorted(count for _, count, _ in tasks.submitted) == [13, 13, 14]

    def test_the_costliest_tasks_start_first(self, repo: _Repo) -> None:
        small = repo.write(_schema(n=2), "1", name="small_schema")
        large = repo.write(_schema(n=40), "2")
        tasks = _Tasks()
        repo.run(tasks, None, small, large)
        assert [count for _, count, _ in tasks.submitted] == [14, 13, 13, 2]

    def test_the_widest_tasks_start_first_and_keep_the_cost_order(self, repo: _Repo) -> None:
        paths = (
            repo.write(_schema(n=2), "1", name="small_schema"),
            repo.write(_group_schema(2), "2", name="narrow"),
            repo.write(_schema(n=40), "3"),
            repo.write(_group_schema(8), "4", name="wide"),
        )
        tasks = _Tasks()
        repo.run(tasks, None, *paths)
        widths = [(options["resource_request"].count, count) for _, count, options in tasks.submitted]
        assert widths == [(8, 1), (2, 1), (1, 14), (1, 13), (1, 13), (1, 2)]

    def test_an_op_runs_on_one_rank_in_a_reused_process(self, repo: _Repo) -> None:
        tasks = _Tasks()
        repo.run(tasks, None, repo.write(_schema(), "2"))
        ((_, _, options),) = tasks.submitted
        assert (options["resource_request"].count, options["runner"]) == (1, "reuse")

    def test_an_isolated_op_type_runs_in_a_fresh_process(self, repo: _Repo) -> None:
        tasks = _Tasks()
        repo.run(
            tasks, None, repo.write(_schema(), "2"), validator=BenchValidator(["cuda:0"], isolate={"gemm"})
        )
        assert tasks.submitted[0][2]["runner"] == "disposable"

    def test_a_group_op_runs_on_its_benchs_ranks_in_fresh_processes(self, repo: _Repo) -> None:
        tasks = _Tasks()
        repo.run(tasks, None, repo.write(_group_schema(4), "2"))
        ((_, _, options),) = tasks.submitted
        assert (options["resource_request"].count, options["runner"]) == (4, "disposable")

    def test_a_group_op_without_a_bench_of_its_own_runs_on_its_contracts_ranks(self, repo: _Repo) -> None:
        tasks = _Tasks()
        repo.run(tasks, None, repo.write(_tp_schema(8), "2"))
        ((_, _, options),) = tasks.submitted
        assert (options["resource_request"].count, options["runner"]) == (8, "disposable")

    def test_a_task_has_its_build_and_per_workload_budgets(self, repo: _Repo) -> None:
        tasks = _Tasks()
        repo.run(tasks, None, repo.write(_schema(n=3), "2"))
        assert tasks.submitted[0][2]["timeout_secs"] == 900 + 3 * 300


class TestVerdict:
    def test_a_faster_candidate_is_admitted_with_its_speedup_over_the_baseline(self, repo: _Repo) -> None:
        path = repo.write(_schema(), "2")
        report = repo.run(_Tasks({1: _timed(1.5)}), None, path)
        assert report.status == "passed"
        assert report.findings == ()
        assert report.demotions == ()
        assert [r.verdict for r in report.records] == ["passed"]
        ((evaluation,),) = [list(e.values()) for e in report.evaluations.values()]
        assert (evaluation.accuracy, evaluation.speedup) == ("passed", 1.5)

    def test_a_finished_task_is_reported_under_its_schemas_plain_name(
        self, repo: _Repo, capsys: pytest.CaptureFixture[str]
    ) -> None:
        path = repo.write(_schema(), "2", name="gemm_n2048_k2048")
        repo.run(_Tasks({1: _timed(1.5)}), None, path)
        assert "bench: [1/1 100%] triton/gemm_n2048_k2048/00000000: 1 workloads" in capsys.readouterr().err

    def test_each_finished_task_is_counted_against_the_tasks_submitted(
        self, repo: _Repo, capsys: pytest.CaptureFixture[str]
    ) -> None:
        paths = [repo.write(_schema(), uuid, name=f"gemm_{uuid}") for uuid in ("2", "3")]
        repo.run(_Tasks({1: _timed(1.5)}), None, *paths)
        lines = [line for line in capsys.readouterr().err.splitlines() if "workloads," in line]
        assert [line.split("bench: ")[1].split(" triton/")[0] for line in lines] == [
            "[1/2  50%]",
            "[2/2 100%]",
        ]

    def test_an_inaccurate_workload_is_demoted_without_a_speedup(self, repo: _Repo) -> None:
        path = repo.write(_schema(n=2), "2")
        report = repo.run(_Tasks({1: "numeric_mismatch", 2: _timed(1.5)}), None, path)
        assert report.findings == ()
        assert _codes(report.demotions) == ["numeric_mismatch"]
        assert report.records[0].is_demoted
        assert report.records[0].verdict == "numeric_mismatch"
        assert _written(report)["m=1"] == WorkloadSpec(axes={"m": 1}, accuracy="failed")

    @pytest.mark.parametrize(
        ("is_released", "ratio", "code"),
        [
            pytest.param(False, 0.98, "regressed", id="retain"),
            pytest.param(True, 1.05, "not_faster", id="hard_entry"),
        ],
    )
    def test_a_ratio_at_or_below_its_threshold_is_a_performance_demotion(
        self, repo: _Repo, is_released: bool, ratio: float, code: str
    ) -> None:
        if is_released:
            repo.write(_schema(), "1", name="another_schema")
        base = repo.commit() if is_released else None
        path = repo.write(_schema(n=2), "2")
        report = repo.run(_Tasks({1: _timed(ratio), 2: _timed(1.5)}), base, path)
        assert _codes(report.demotions) == [code]
        evaluation = _written(report)["m=1"]
        assert (evaluation.accuracy, evaluation.speedup) == ("passed", ratio)

    @pytest.mark.parametrize(("speedup", "codes"), [(1.049, ["no_qualifying_workload"]), (1.05, [])])
    def test_a_workload_admits_at_a_published_speedup_of_five_percent(
        self, repo: _Repo, speedup: float, codes: list[str]
    ) -> None:
        """Admission's bar is dispatch's: the speedup written back, compared with >= as dispatch compares it."""
        report = repo.run(_Tasks({1: _timed(speedup)}), None, repo.write(_schema(), "2"))
        assert _codes(report.findings) == codes

    @pytest.mark.parametrize(("speedup", "codes"), [(1.029, ["no_qualifying_workload"]), (1.03, [])])
    def test_a_kernel_the_base_already_holds_stays_admitted_at_the_soft_entry(
        self, repo: _Repo, speedup: float, codes: list[str]
    ) -> None:
        """A kernel measured near Hard Entry moves across it from run to run: once in, it stays down to Soft
        Entry."""
        path = repo.write(_schema(speedup=1.06), "2")
        base = repo.commit()
        report = repo.run(_Tasks({1: _timed(speedup)}), base, path)
        assert report.demotions == ()
        assert _codes(report.findings) == codes
        assert _written(report)["m=1"].speedup == speedup

    def test_a_kernel_new_to_a_released_base_is_not_admitted_at_the_soft_entry(self, repo: _Repo) -> None:
        repo.write(_schema(), "1", name="another_schema")
        base = repo.commit()
        report = repo.run(_Tasks({1: _timed(1.04)}), base, repo.write(_schema(), "2"))
        assert _codes(report.findings) == ["no_qualifying_workload"]

    @pytest.mark.parametrize(("speedup", "codes"), [(1.009, ["no_qualifying_workload"]), (1.01, [])])
    def test_the_soft_entry_is_the_environments(
        self, repo: _Repo, monkeypatch: pytest.MonkeyPatch, speedup: float, codes: list[str]
    ) -> None:
        monkeypatch.setenv("AKLR_SOFT_MIN_SPEEDUP", "1.01")
        path = repo.write(_schema(speedup=1.06), "2")
        base = repo.commit()
        report = repo.run(_Tasks({1: _timed(speedup)}), base, path)
        assert _codes(report.findings) == codes
        assert report.bars == {"hard_entry": 1.05, "soft_entry": 1.01, "retain": 0.99}
        assert [f.detail for f in report.findings] == [
            "no workload passed accuracy and cleared Hard Entry (1.05),"
            " or Soft Entry (1.01) where the base holds this kernel"
        ] * len(codes)

    def test_a_kernel_new_to_a_released_base_is_not_admitted_at_the_environments_soft_entry(
        self, repo: _Repo, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("AKLR_SOFT_MIN_SPEEDUP", "1.01")
        repo.write(_schema(), "1", name="another_schema")
        base = repo.commit()
        report = repo.run(_Tasks({1: _timed(1.04)}), base, repo.write(_schema(), "2"))
        assert _codes(report.findings) == ["no_qualifying_workload"]

    @pytest.mark.parametrize(
        ("stored", "codes"),
        [
            pytest.param(1.06, [], id="stored_at_hard_entry"),
            pytest.param(1.03, [], id="stored_at_soft_entry"),
            pytest.param(1.029, ["no_qualifying_workload"], id="stored_below_soft_entry"),
            pytest.param(None, ["no_qualifying_workload"], id="unmeasured"),
        ],
    )
    def test_without_a_base_a_workload_stored_at_the_soft_entry_is_admitted_there(
        self, repo: _Repo, stored: float | None, codes: list[str]
    ) -> None:
        """A run of everything, as main's after a cancelled run, has no base to say what was held: the
        file's own stored measurement says it."""
        report = repo.run(_Tasks({1: _timed(1.04)}), None, repo.write(_schema(speedup=stored), "2"))
        assert _codes(report.findings) == codes
        assert len(report.soft_admissions) == (0 if codes else 1)

    def test_with_a_base_a_stored_speedup_does_not_admit_a_new_kernel_at_the_soft_entry(
        self, repo: _Repo
    ) -> None:
        repo.write(_schema(), "1", name="another_schema")
        base = repo.commit()
        report = repo.run(_Tasks({1: _timed(1.04)}), base, repo.write(_schema(speedup=1.06), "2"))
        assert _codes(report.findings) == ["no_qualifying_workload"]

    @pytest.mark.parametrize(
        "changed",
        [
            pytest.param({"requires": ">=1"}, id="requires"),
            pytest.param({"source": _OTHER_KERNEL}, id="sources"),
        ],
    )
    def test_a_kernel_the_change_edits_is_not_admitted_at_the_soft_entry(
        self, repo: _Repo, changed: dict
    ) -> None:
        path = repo.write(_schema(speedup=1.06), "2")
        base = repo.commit()
        path.write_text(_schema(speedup=1.06, **changed).schema_text(), encoding="utf-8")
        report = repo.run(_Tasks({1: _timed(1.04)}), base, path)
        assert _codes(report.findings) == ["no_qualifying_workload"]

    def test_a_workload_the_change_measures_at_other_scalars_is_not_admitted_at_the_soft_entry(
        self, repo: _Repo
    ) -> None:
        held = _norm_schema(1e-3, speedup=1.06)
        path = repo.write(held, "2")
        base = repo.commit()
        path.write_text(_norm_schema(1e-4, speedup=1.06).schema_text(), encoding="utf-8")
        size = next(iter(held.workloads[0].axes.values()))
        report = repo.run(_Tasks({size: _timed(1.04)}), base, path)
        assert _codes(report.findings) == ["no_qualifying_workload"]

    @pytest.mark.parametrize(
        ("outcomes", "listed", "line"),
        [
            pytest.param(
                {1: _timed(1.04), 2: _timed(1.04)},
                1,
                ["1 schemas admitted at Soft Entry only: no workload reached Hard Entry (1.05)"],
                id="soft",
            ),
            pytest.param(
                {1: _timed(1.04), 2: "numeric_mismatch"},
                1,
                ["1 schemas admitted at Soft Entry only: no workload reached Hard Entry (1.05)"],
                id="soft_and_a_demotion",
            ),
            pytest.param({1: _timed(1.04), 2: _timed(1.2)}, 0, [], id="soft_and_hard"),
            pytest.param({1: _timed(1.06), 2: _timed(1.06)}, 0, [], id="hard"),
            pytest.param({1: _timed(1.029), 2: _timed(1.029)}, 0, [], id="not_admitted"),
            pytest.param({1: _timed(1.04), 2: "platform_fault"}, 0, [], id="soft_and_a_platform_fault"),
        ],
    )
    def test_a_schema_admitted_only_at_the_soft_entry_is_listed(
        self, repo: _Repo, outcomes: dict, listed: int, line: list[str]
    ) -> None:
        path = repo.write(_schema(speedup=1.06, n=2), "2")
        base = repo.commit()
        report = repo.run(_Tasks(outcomes), base, path)
        assert [p.endswith("0000000000000002.json") for p in report.soft_admissions] == [True] * listed
        assert [text for text in report.console_lines() if "Soft Entry only" in text] == line

    def test_passing_retain_without_clearing_hard_entry_admits_nothing(self, repo: _Repo) -> None:
        report = repo.run(_Tasks({1: _timed(1.0)}), None, repo.write(_schema(), "2"))
        assert report.demotions == ()
        assert _codes(report.findings) == ["no_qualifying_workload"]
        assert report.evaluations != {}  # its Demotions are still written back

    def test_a_speedup_over_an_incumbent_is_carried_through_its_stored_speedup(self, repo: _Repo) -> None:
        repo.write(_schema(_OTHER_KERNEL, speedup=2.0), "1")
        base = repo.commit()
        path = repo.write(_schema(), "2")
        report = repo.run(_Tasks({1: _timed(1.5)}), base, path)
        assert _written(report)["m=1"].speedup == 3.0

    @pytest.mark.parametrize(
        ("code", "status"), [("platform_fault", "aborted"), ("baseline_unbound", "failed")]
    )
    def test_a_platform_or_schema_finding_decides_the_validator_and_writes_nothing(
        self, repo: _Repo, code: str, status: str
    ) -> None:
        report = repo.run(_Tasks({1: code, 2: _timed(1.5)}), None, repo.write(_schema(n=2), "2"))
        assert _codes(report.findings) == [code]
        assert report.evaluations == {}
        assert report.status == status

    def test_a_baseline_timed_workload_writes_back_its_kernels_median_time(self, repo: _Repo) -> None:
        timings = {"candidate_ms": [0.0123456, 0.02, 0.01], "opponent_ms": [0.03, 0.04, 0.02]}
        report = repo.run(_Tasks({1: timings}), None, repo.write(_schema(), "2"))
        assert _written(report)["m=1"].microseconds == 12.3

    def test_a_workload_timed_against_an_incumbent_writes_back_no_time(self, repo: _Repo) -> None:
        repo.write(_schema(_OTHER_KERNEL, speedup=2.0), "1")
        base = repo.commit()
        report = repo.run(_Tasks({1: _timed(1.5)}), base, repo.write(_schema(), "2"))
        assert _written(report)["m=1"].microseconds is None

    def test_a_skipped_schema_is_listed_and_decides_nothing(self, repo: _Repo) -> None:
        report = repo.run(_Tasks(), None, repo.write(_schema(requires=">=99"), "2"))
        assert (report.status, report.findings, report.records, report.evaluations) == ("passed", (), (), {})
        ((path, why),) = report.skipped_schemas.items()
        assert path.endswith("0000000000000002.json")
        assert why.startswith("triton ")
        assert "1 schemas skipped: kernel.requires or kernel.targets" in report.console_lines()

    @pytest.mark.parametrize(
        ("outcome", "codes", "status"),
        [pytest.param({}, [], "passed", id="accurate"), ("numeric_mismatch", ["numeric_mismatch"], "failed")],
    )
    def test_untimed_a_wrong_output_fails_the_validator_and_nothing_is_written_back(
        self, repo: _Repo, outcome: dict | str, codes: list[str], status: str
    ) -> None:
        validator = BenchValidator(["cuda:0"], timed=False)
        report = repo.run(_Tasks({1: outcome}), None, repo.write(_schema(), "2"), validator=validator)
        assert (_codes(report.findings), report.status) == (codes, status)
        assert (report.demotions, report.evaluations) == ((), {})

    def test_a_task_that_raises_is_the_platforms_for_each_of_its_workloads(self, repo: _Repo) -> None:
        path = repo.write(_schema(n=2), "2")
        report = repo.run(_Tasks(error=RuntimeError("the task raised")), None, path)
        assert _codes(report.findings) == ["platform_fault", "platform_fault"]
        assert report.status == "aborted"
        assert report.evaluations == {}

    def test_an_opposed_workload_that_comes_back_untimed_is_the_platforms(self, repo: _Repo) -> None:
        report = repo.run(_Tasks({1: {}}), None, repo.write(_schema(), "2"))
        assert _codes(report.findings) == ["platform_fault"]
        assert report.evaluations == {}

    def test_an_unopposed_workload_that_comes_back_timed_is_the_platforms(self, repo: _Repo) -> None:
        validator = BenchValidator(["cuda:0"], timed=False)
        report = repo.run(_Tasks({1: _timed(1.5)}), None, repo.write(_schema(), "2"), validator=validator)
        assert _codes(report.findings) == ["platform_fault"]
        assert report.evaluations == {}

    def test_a_record_names_what_its_workload_was_timed_against(self, repo: _Repo) -> None:
        report = repo.run(_Tasks({1: _timed(1.5)}), None, repo.write(_schema(), "2"))
        (record,) = report.records
        assert (record.versus, record.versus_name) == ("baseline", _BASELINE)
        assert (record.comparison.ratio, record.comparison.speedup) == (pytest.approx(1.5), 1.5)

    def test_the_report_records_the_thresholds_it_judged_by(self, repo: _Repo) -> None:
        report = repo.run(_Tasks({1: _timed(1.5)}), None, repo.write(_schema(), "2"))
        assert report.bars == {"hard_entry": 1.05, "soft_entry": 1.03, "retain": 0.99}

    def test_a_workload_without_a_result_is_the_platforms(self, repo: _Repo) -> None:
        report = repo.run(_Tasks({1: None}), None, repo.write(_schema(), "2"))
        assert _codes(report.findings) == ["platform_fault"]

    def test_demotions_alone_pass_the_validator(self, repo: _Repo) -> None:
        path = repo.write(_schema(n=2), "2")
        report = repo.run(_Tasks({1: "candidate_raised", 2: _timed(1.5)}), None, path)
        assert report.status == "passed"
        assert _codes(report.demotions) == ["candidate_raised"]
        assert set(_written(report)) == {"m=1", "m=2"}

    def test_the_report_names_each_records_and_demotions_workload(self, repo: _Repo) -> None:
        path = repo.write(_schema(n=2), "2")
        report = repo.run(_Tasks({1: "candidate_raised", 2: _timed(1.5)}), None, path)
        written = TypeAdapter(type(report)).dump_python(report, mode="json")
        assert [r["workload"] for r in written["records"]] == [{"axes": {"m": 1}}, {"axes": {"m": 2}}]
        assert [f["workload"] for f in written["demotions"]] == [{"axes": {"m": 1}}]
        assert all("axes" not in r for r in written["records"] + written["demotions"])

    def test_the_protocol_is_named_by_its_profile(self, repo: _Repo) -> None:
        path = repo.write(_schema(), "2")
        three = repo.run(_Tasks({1: _timed(1.5)}), None, path).protocol
        assert repo.run(_Tasks({1: _timed(1.5)}), None, path).protocol == three
        assert (
            repo.run(
                _Tasks({1: _timed(1.5)}), None, path, validator=BenchValidator(["cuda:0"], num_trials=4)
            ).protocol
            != three
        )

    def test_a_workload_whose_runs_on_the_same_inputs_differ_is_demoted_as_inaccurate(
        self, repo: _Repo
    ) -> None:
        path = repo.write(_schema(n=2), "2")
        report = repo.run(
            _Tasks({1: "not_repeatable", 2: _timed(1.5)}),
            None,
            path,
            validator=BenchValidator(["cuda:0"], check_repeat=True),
        )
        assert report.status == "passed"
        assert _codes(report.demotions) == ["not_repeatable"]
        assert (report.records[0].verdict, report.records[0].is_demoted) == ("not_repeatable", True)
        assert _written(report)["m=1"].accuracy == "failed"

    def test_a_record_carries_the_plan_that_decided_its_threshold_and_admission(self, repo: _Repo) -> None:
        """What a later reader of the report cannot work out again without the base, the device and the toolchain
        the run had: here the base defends the point (the same kernel) and does not hold it (other scalars)."""
        held = _norm_schema(1e-3, speedup=1.06)
        path = repo.write(held, "2")
        base = repo.commit()
        path.write_text(_norm_schema(1e-4, speedup=1.06).schema_text(), encoding="utf-8")
        size = next(iter(held.workloads[0].axes.values()))
        report = repo.run(_Tasks({size: _timed(1.1)}), base, path)
        (record,) = report.records
        plan = (record.threshold, record.admission, record.is_released, record.defends, record.holds)
        assert plan == ("retain", "hard_entry", True, True, False)
        assert report.min_speedup == 1.05

    def test_a_record_names_the_axes_its_contract_leaves_any_size(self, repo: _Repo) -> None:
        """Dispatch serves such an axis at any size, and a trace of a served call carries the call's own size there:
        a reader matching the trace to the record compares every other axis, and needs to be told which."""
        report = repo.run(_Tasks({1: _timed(1.5)}), None, repo.write(_schema(), "2"))
        (record,) = report.records
        contract = OpCase.of("gemm@1.0").contract
        assert record.any_size_axes == tuple(name for name, axis in contract.axes.items() if axis.any_size)

    def test_an_untimed_record_carries_no_plan(self, repo: _Repo) -> None:
        validator = BenchValidator(["cuda:0"], timed=False)
        report = repo.run(_Tasks({}), None, repo.write(_schema(), "2"), validator=validator)
        (record,) = report.records
        assert (record.threshold, record.admission, record.holds) == (None, None, None)
        assert report.min_speedup is None

    def test_the_repeat_check_is_off_unless_asked_and_named_by_the_protocol(self, repo: _Repo) -> None:
        path = repo.write(_schema(), "2")
        plain = repo.run(_Tasks({1: _timed(1.5)}), None, path)
        checked = repo.run(
            _Tasks({1: _timed(1.5)}), None, path, validator=BenchValidator(["cuda:0"], check_repeat=True)
        )
        assert (plain.profile.is_repeat_checked, checked.profile.is_repeat_checked) == (False, True)
        assert plain.protocol != checked.protocol

    @pytest.mark.parametrize("num_trials", [0, -1])
    def test_a_bench_of_no_trials_is_refused(self, num_trials: int) -> None:
        with pytest.raises(ValueError, match="num_trials"):
            BenchValidator(["cuda:0"], num_trials=num_trials)

    def test_a_schema_that_does_not_parse_fails_the_bench_and_the_others_are_measured(
        self, repo: _Repo
    ) -> None:
        broken = repo.root / f"aklr/plugins/aiter/provider/gemm/impls/triton/broken/{'1':0>16}.json"
        broken.parent.mkdir(parents=True)
        broken.write_text("{not json", encoding="utf-8")
        report = repo.run(_Tasks({1: _timed(1.5)}), None, broken, repo.write(_schema(), "2"))
        assert (report.status, _codes(report.findings)) == ("failed", ["schema_invalid"])
        assert [r.verdict for r in report.records] == ["passed"]
        assert len(report.evaluations) == 1

    def test_a_report_read_back_shows_the_protocol_it_was_measured_under(self, repo: _Repo) -> None:
        report = repo.run(_Tasks({1: _timed(1.5)}), None, repo.write(_schema(), "2"))
        adapter = TypeAdapter(type(report))
        written = adapter.dump_python(report, mode="json") | {"protocol": "0123456789abcdef"}
        rendered = [line for b in adapter.validate_python(written).markdown_blocks() for line in b.lines()]
        assert any("protocol 0123456789abcdef" in line for line in rendered)


@pytest.mark.parametrize("ep_size", [1, 2])
def test_a_mega_moe_task_runs_on_ep_size_ranks_in_fresh_processes(ep_size: int) -> None:
    schema = _group_schema(ep_size)
    bench = OpBench.for_op(schema.op_type)
    assert (bench.ranks(schema), bench.isolate(schema)) == (ep_size, True)


@pytest.mark.parametrize("tp_size", [1, 8])
def test_a_contracts_ranks_are_its_benchs_unless_the_op_type_registers_its_own(tp_size: int) -> None:
    schema = _tp_schema(tp_size)
    bench = OpBench.for_op(schema.op_type)
    assert (bench.ranks(schema), bench.isolate(schema)) == (tp_size, tp_size > 1)


def test_a_trial_draws_its_workloads_own_scalars() -> None:
    case = OpCase.of("rmsnorm@1.0")
    workload = case.contract.workload_for(case.point, {"epsilon": 1e-3})
    schema = case.contract.narrow(case.point, workloads=[workload], kernel=_kernel())
    inputs = InputSampler(schema, workload.axes).draw(0, 0, "cpu")
    assert inputs["epsilon"] == workload.scalars["epsilon"] != 1e-6


_NAN = float("nan")


@pytest.mark.parametrize(
    ("first", "second", "differing"),
    [
        pytest.param({"y": [1.0, 2.0]}, {"y": [1.0, 2.0]}, [], id="the_same_values"),
        pytest.param({"y": [1.0, _NAN]}, {"y": [1.0, _NAN]}, [], id="the_same_nan"),
        pytest.param({"y": [1.0, 2.0]}, {"y": [1.0, 2.0000002]}, ["y"], id="one_ulp"),
        pytest.param({"y": [0.0]}, {"y": [-0.0]}, ["y"], id="the_sign_of_zero"),
        pytest.param({"y": [1.0], "state": [3.0]}, {"y": [1.0], "state": [4.0]}, ["state"], id="one_of_two"),
        pytest.param({"y": [1.0, 2.0]}, {"y": [1.0]}, ["y"], id="another_shape"),
        pytest.param({"y": 1.0}, {"y": 1.0}, [], id="a_scalar"),
    ],
)
def test_two_runs_repeat_only_bit_for_bit(first: dict, second: dict, differing: list[str]) -> None:
    tensors = [
        {o: torch.tensor(v, dtype=torch.float32) for o, v in outputs.items()} for outputs in (first, second)
    ]
    assert OpBench.unrepeated(*tensors) == differing


def test_two_runs_of_another_dtype_do_not_repeat() -> None:
    first, second = {"y": torch.zeros(2, dtype=torch.float32)}, {"y": torch.zeros(4, dtype=torch.bfloat16)}
    assert OpBench.unrepeated(first, second) == ["y"]


class _Candidate:
    """A built kernel as the bench binds it: binding copies the inputs, and each call writes its result, the input
    plus the calls so far times drift, into the one buffer it hands back every time."""

    def __init__(self, drift: float, raising_at: int = 0) -> None:
        self.drift = drift
        self.raising_at = raising_at
        self.calls = 0
        self.out = torch.empty(4)

    def bind(self, inputs: dict, axes: dict, sizes: dict | None = None):
        x = inputs["x"].clone()

        def run() -> dict:
            self.calls += 1
            if self.calls == self.raising_at:
                raise RuntimeError("out of memory")
            self.out.copy_(x + self.calls * self.drift)
            return {"y": self.out}

        return run


@pytest.fixture
def one_rank(monkeypatch: pytest.MonkeyPatch) -> None:
    """A process group of this process alone, which a finding is agreed on across."""
    monkeypatch.setattr("torch.distributed.get_world_size", lambda: 1)
    monkeypatch.setattr(
        "torch.distributed.all_gather_object", lambda gathered, own: gathered.__setitem__(0, own)
    )


def _repeat_check(candidate: _Candidate) -> dict:
    """The repeat check of a trial on the candidate; the trial's inputs afterwards."""
    inputs = {"x": torch.ones(4), "epsilon": 1e-6}
    plan = SimpleNamespace(key=SimpleNamespace(axes={"m": 1}))
    OpBench("gemm.json", candidate, None, "cpu").check_repeat(plan, inputs, None, trial=0)
    return inputs


@pytest.mark.usefixtures("one_rank")
def test_the_repeat_check_runs_the_candidate_twice_more_on_a_trials_inputs() -> None:
    candidate = _Candidate(drift=0.0)
    inputs = _repeat_check(candidate)
    assert candidate.calls == 2
    assert torch.equal(inputs["x"], torch.ones(4))  # the trial's inputs are left for its timing


@pytest.mark.usefixtures("one_rank")
def test_a_kernel_that_hands_back_one_buffer_is_compared_with_its_first_runs_values() -> None:
    """Its second run overwrites what its first returned: compared as returned, the two would always agree."""
    candidate = _Candidate(drift=1e-3)
    with pytest.raises(Exception, match="not_repeatable: trial 0: two runs on the same inputs differ in y"):
        _repeat_check(candidate)
    assert candidate.calls == 2


@pytest.mark.usefixtures("one_rank")
def test_a_repeat_that_raises_is_the_candidates_finding_agreed_on_before_the_next_call() -> None:
    """Each repeat is its own step across the ranks: a rank whose call raised does not leave the others in the
    next call's collective."""
    candidate = _Candidate(drift=0.0, raising_at=1)
    with pytest.raises(Exception, match="candidate_raised: trial 0: repeat 0: RuntimeError: out of memory"):
        _repeat_check(candidate)
    assert candidate.calls == 1
