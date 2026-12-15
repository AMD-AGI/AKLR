# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.


import json
import subprocess
import threading
from concurrent.futures import Future
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from aklr.core.contract.op import OpContract
from aklr.core.contract.spec import WorkloadSpec
from aklr.core.platform import toolchain
from aklr.core.platform.device import DeviceTarget
from aklr.core.validation import ValidationScope
from aklr.core.validation.report import PlatformRecord
from aklr.core.validation.validators.bench import BenchValidator, GpuActivity, InputSampler, OpBench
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
    for it, by its axes' first value: a result's fields, a finding's code, or None for no result. A one-rank task
    runs on the device its metadata prefers (cuda:0 without one; once on moved[device] instead when moved names
    it), a task of n ranks on cuda:0..n-1, for one second per workload or the seconds per workload scripted for
    its schema's name; a schema named in crash fails its first task as its runner crashes."""

    def __init__(
        self,
        outcomes: dict[int, dict | str | None] | None = None,
        error: Exception | None = None,
        secs_per_workload: dict[str, float] | None = None,
        crash: tuple[str, ...] = (),
        moved: dict[str, str] | None = None,
    ):
        self.outcomes = outcomes or {}
        self.error = error
        self.secs_per_workload = secs_per_workload or {}
        self.crash = set(crash)
        self.moved = moved or {}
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
        name = task.schema_path.split("/")[-2]
        count = options["resource_request"].count
        preferred = (options.get("metadata") or {}).get("device", "cuda:0")
        if count == 1:
            future.devices = (self.moved.pop(preferred, preferred),)
        else:
            future.devices = tuple(f"cuda:{index}" for index in range(count))
        future.run_secs = self.secs_per_workload.get(name, 1.0) * len(task.workloads)
        if self.error is not None or name in self.crash:
            self.crash.discard(name)
            future.set_exception(self.error or RuntimeError("the runner crashed"))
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


class _HeldTasks(_Tasks):
    """_Tasks that answer no task until hold tasks are submitted, then all of them; a held task is on no device
    yet. Each submission records how many answers were still held then. After 5 s every task is answered at
    once, so that a bench waiting for an answer before its next submission fails instead of hanging."""

    def __init__(self, hold: int):
        super().__init__()
        self.hold = hold
        self.held: list[tuple[Future, Future]] = []
        self.held_at_submission: list[int] = []
        self.expired = threading.Event()
        self.lock = threading.RLock()
        timer = threading.Timer(5.0, self.expire)
        timer.daemon = True
        timer.start()

    def submit(self, run, **options) -> Future:
        answer = super().submit(run, **options)
        future: Future = Future()
        future.devices = ()
        future.run_secs = None
        with self.lock:
            self.held_at_submission.append(sum(not f.done() for _, f in self.held))
            self.held.append((answer, future))
            if len(self.held) >= self.hold or self.expired.is_set():
                self.answer()
        return future

    def expire(self) -> None:
        self.expired.set()
        self.answer()

    def answer(self) -> None:
        with self.lock:
            for answer, future in self.held:
                if not future.done():
                    future.devices, future.run_secs = answer.devices, answer.run_secs
                    future.set_result(answer.result())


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

    @pytest.mark.parametrize("has_base", [False, True], ids=["no_base", "base_without_the_name"])
    def test_without_a_base_schema_of_its_name_no_other_schema_of_the_name_is_read(
        self, repo: _Repo, has_base: bool
    ) -> None:
        # only a base schema of the name can be an incumbent, so another language's schema of it is not opened
        unreadable = (
            repo.root / f"aklr/plugins/aiter/provider/gemm/impls/hip/{_schema().name}/{'1':0>16}.json"
        )
        (unreadable / "inside").mkdir(parents=True)
        (unreadable / "inside" / "file").write_text("", encoding="utf-8")
        base = repo.commit() if has_base else None
        workload = _only(repo.plans(base, repo.write(_schema(), "2")))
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

    def test_candidates_of_one_name_list_each_base_directory_and_read_each_base_file_once(
        self, repo: _Repo, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo.write(_schema(_OTHER_KERNEL, speedup=1.5), "1")
        repo.write(_schema(_OTHER_KERNEL + "# third\n", speedup=2.5), "3")
        base = repo.commit()
        candidates = repo.write(_schema(), "2"), repo.write(_schema(GEMM_KERNEL_SOURCE + "# fourth\n"), "4")
        reads = []
        run = subprocess.run

        def recorded(argv, *args, **kwargs):
            reads.extend(tuple(argv[argv.index(c) :]) for c in ("ls-tree", "cat-file") if c in argv)
            return run(argv, *args, **kwargs)

        monkeypatch.setattr(subprocess, "run", recorded)
        plans = repo.plans(base, *candidates)
        assert [p.workloads[0].opponent.stored_speedup for p in plans] == [2.5, 2.5]
        assert {c for c, *_ in reads} == {"ls-tree", "cat-file"}
        assert len(reads) == len(set(reads))

    def test_a_base_file_of_the_name_that_is_not_json_is_a_finding_of_every_candidate(
        self, repo: _Repo
    ) -> None:
        repo.write(_schema(_OTHER_KERNEL, speedup=2.0), "1")
        broken = repo.write(_schema(_OTHER_KERNEL, speedup=2.0), "3")
        broken.write_text("{not json", encoding="utf-8")
        base = repo.commit()
        plans = repo.plans(
            base, repo.write(_schema(), "2"), repo.write(_schema(GEMM_KERNEL_SOURCE + "# 4\n"), "4")
        )
        assert [(p.workloads, _codes(p.findings)) for p in plans] == [((), ["platform_fault"])] * 2
        assert all("0000000000000003.json is not JSON" in p.findings[0].detail for p in plans)

    def test_a_base_file_that_is_not_json_is_a_finding_before_a_later_base_file_git_cannot_read(
        self, repo: _Repo, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # base files of the name are read in order: the first one's finding comes before the later one's git failure
        repo.write(_schema(_OTHER_KERNEL, speedup=2.0), "1").write_text("{not json", encoding="utf-8")
        unreadable = repo.write(_schema(_OTHER_KERNEL, speedup=2.0), "3").relative_to(repo.root)
        base = repo.commit()
        run = subprocess.run

        def unable_to_read_the_later_file(argv, *args, **kwargs):
            request = kwargs.get("input") or b""
            if "cat-file" in argv and (str(unreadable) in argv[-1] or str(unreadable).encode() in request):
                return subprocess.CompletedProcess(argv, 128, b"", b"fatal: unable to read the object")
            return run(argv, *args, **kwargs)

        monkeypatch.setattr(subprocess, "run", unable_to_read_the_later_file)
        (plan,) = repo.plans(base, repo.write(_schema(), "2"))
        assert (plan.workloads, _codes(plan.findings)) == ((), ["platform_fault"])
        assert "0000000000000001.json is not JSON" in plan.findings[0].detail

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
    def test_one_rank_workloads_are_dealt_in_chunks_that_shrink_toward_the_end(self, repo: _Repo) -> None:
        """A chunk is half the work left per device, at most 16 workloads and at least 2, and leaves no rest
        under 2: 40 workloads on one device are 16, 12, 6, 3 and the last 3."""
        tasks = _Tasks()
        repo.run(tasks, None, repo.write(_schema(n=40), "2"))
        assert [count for _, count, _ in tasks.submitted] == [16, 12, 6, 3, 3]

    def test_the_schema_with_the_most_work_starts_first_and_keeps_its_device(self, repo: _Repo) -> None:
        """On one device: 16 of the 40 (half of the 42 left), 13 (half of 26), 7, then the last 4, then the 2."""
        small = repo.write(_schema(n=2), "1", name="small_schema")
        large = repo.write(_schema(n=40), "2")
        tasks = _Tasks()
        repo.run(tasks, None, small, large)
        assert [count for _, count, _ in tasks.submitted] == [16, 13, 7, 4, 2]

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
        assert widths == [(8, 1), (2, 1), (1, 16), (1, 13), (1, 7), (1, 4), (1, 2)]

    def test_one_rank_work_fills_the_devices_left_beside_the_group_tasks_that_fit_before_any_ends(
        self, repo: _Repo
    ) -> None:
        """On 5 devices, the first 4-rank task is held its 4 devices, the second fits only after it, so one
        device takes one-rank work at once: 3 workloads, half of the 30 left per device."""
        large = repo.write(_schema(n=30), "1", name="gemm_schema")
        first = repo.write(_group_schema(4), "2", name="first")
        second = repo.write(_group_schema(4), "3", name="second")
        tasks = _HeldTasks(hold=3)
        repo.run(tasks, None, large, first, second, validator=BenchValidator([f"cuda:{i}" for i in range(5)]))
        widths = [(options["resource_request"].count, count) for _, count, options in tasks.submitted]
        assert widths[:3] == [(4, 1), (4, 1), (1, 3)]
        assert tasks.held_at_submission[:3] == [0, 1, 2]
        assert sum(count for width, count in widths if width == 1) == 30

    def test_a_device_keeps_the_schema_its_process_already_ran(self, repo: _Repo) -> None:
        """Two devices start on the two schemas; every later chunk of a schema goes to the device that ran it."""
        paths = [repo.write(_schema(n=20), uuid, name=f"gemm_{uuid}") for uuid in ("1", "2")]
        tasks = _Tasks()
        repo.run(tasks, None, *paths, validator=BenchValidator(["cuda:0", "cuda:1"]))
        devices = {(path, options["metadata"]["device"]) for path, _, options in tasks.submitted}
        assert sorted(device for _, device in devices) == ["cuda:0", "cuda:1"]
        assert sum(count for _, count, _ in tasks.submitted) == 40

    def test_a_contract_no_device_has_started_goes_before_more_work_of_a_started_one(
        self, repo: _Repo
    ) -> None:
        """cuda:0 starts the gemm with the most work; cuda:1 takes the one rmsnorm workload, whose contract no
        process has run and whose first call may cost more than its estimate, before the other 40 gemm ones."""
        paths = [repo.write(_schema(n=40), uuid, name=f"gemm_{uuid}") for uuid in ("1", "2")]
        norm = repo.write(_norm_schema(1e-3), "3", name="norm")
        tasks = _Tasks()
        repo.run(tasks, None, *paths, norm, validator=BenchValidator(["cuda:0", "cuda:1"]))
        path, _, options = tasks.submitted[1]
        assert (path.split("/")[-2], options["metadata"]["device"]) == ("norm", "cuda:1")
        assert sum(count for _, count, _ in tasks.submitted) == 81

    def test_seconds_observed_per_workload_size_the_chunks(self, repo: _Repo) -> None:
        """After a second chunk of each schema on its device, gemm_slow measured at 3 s a workload and gemm_fast
        at 1 s: of the 45 + 12 s left, a quarter is 5 slow workloads; of the 30 + 12 s, the 12 fast ones."""
        slow = repo.write(_schema(n=40), "1", name="gemm_slow")
        fast = repo.write(_schema(n=40), "2", name="gemm_fast")
        tasks = _Tasks(secs_per_workload={"gemm_slow": 3.0})
        repo.run(tasks, None, slow, fast, validator=BenchValidator(["cuda:0", "cuda:1"]))
        chunks = [(path.split("/")[-2], count) for path, count, _ in tasks.submitted]
        assert chunks[:6] == [
            ("gemm_slow", 16),
            ("gemm_fast", 16),
            ("gemm_fast", 12),
            ("gemm_slow", 9),
            ("gemm_slow", 5),
            ("gemm_fast", 12),
        ]

    @pytest.mark.parametrize(
        ("crash", "second"), [((), "gemm_a"), (("gemm_a",), "gemm_c")], ids=["kept", "crashed"]
    )
    def test_a_device_whose_process_crashed_takes_the_schema_with_the_most_work_left(
        self, repo: _Repo, crash: tuple[str, ...], second: str
    ) -> None:
        paths = [repo.write(_schema(n=40), uuid, name=f"gemm_{uuid}") for uuid in ("a", "c")]
        tasks = _Tasks(crash=crash)
        repo.run(tasks, None, *paths)
        assert tasks.submitted[1][0].split("/")[-2] == second

    def test_a_task_run_on_another_device_than_preferred_loses_no_device_and_no_work(
        self, repo: _Repo
    ) -> None:
        """The first task, meant for cuda:0, runs on cuda:1: cuda:0 still gets work and every workload runs."""
        paths = [repo.write(_schema(n=20), uuid, name=f"gemm_{uuid}") for uuid in ("1", "2")]
        tasks = _Tasks(moved={"cuda:0": "cuda:1"})
        repo.run(tasks, None, *paths, validator=BenchValidator(["cuda:0", "cuda:1"]))
        later = [options["metadata"]["device"] for _, _, options in tasks.submitted[2:]]
        assert {"cuda:0", "cuda:1"} <= set(later)
        assert sum(count for _, count, _ in tasks.submitted) == 40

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


def _busy_files(tmp_path: Path, percents: dict[str, int]) -> dict[str, Path]:
    """A gpu_busy_percent file per device, each reading its percent."""
    files = {}
    for device, percent in percents.items():
        files[device] = tmp_path / f"{device.replace(':', '_')}_gpu_busy_percent"
        files[device].write_text(f"{percent}\n")
    return files


class TestGpuActivity:
    def test_each_devices_busy_percent_is_averaged_over_the_window(self, tmp_path: Path) -> None:
        activity = GpuActivity(_busy_files(tmp_path, {"cuda:0": 40, "cuda:1": 80}))
        with activity:
            pass
        utilization = activity.utilization()
        assert utilization is not None
        assert utilization.busy_percent == {"cuda:0": 40.0, "cuda:1": 80.0}
        assert utilization.mean_percent == 60.0
        assert utilization.samples >= 2

    def test_a_device_whose_busy_percent_cannot_be_read_leaves_no_utilization(self, tmp_path: Path) -> None:
        activity = GpuActivity({"cuda:0": tmp_path / "missing"})
        with activity:
            pass
        assert activity.utilization() is None

    def test_a_device_read_on_only_some_samples_leaves_no_utilization(self, tmp_path: Path) -> None:
        files = _busy_files(tmp_path, {"cuda:0": 40, "cuda:1": 80})
        activity = GpuActivity(files)
        with activity:
            files["cuda:1"].unlink()
        assert activity.utilization() is None

    def test_the_bench_reports_its_devices_utilization_over_its_run(
        self, repo: _Repo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        files = _busy_files(tmp_path, {"cuda:0": 30, "cuda:1": 90})
        monkeypatch.setattr(GpuActivity, "for_devices", classmethod(lambda cls, devices: cls(files)))
        validator = BenchValidator(["cuda:0", "cuda:1"])
        report = repo.run(_Tasks({1: _timed(1.5)}), None, repo.write(_schema(), "2"), validator=validator)
        assert report.gpu_utilization is not None
        assert report.gpu_utilization.mean_percent == 60.0
        assert "GPU busy 60.0% on average over 2 devices" in "\n".join(report.console_lines())
        rendered = [line for b in report.markdown_blocks() for line in b.lines()]
        assert any("GPU busy 60.0% on average over 2 devices" in line for line in rendered)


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
