import dataclasses
import importlib.util
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from aklr.core.aot import Compiler
from aklr.core.platform.device import DeviceTarget
from aklr.core.validation._prepare import precompile

REPOSITORY = Path(__file__).resolve().parents[3]
GIB = 2**30


def run_cli(*args, arch="gfx950"):
    environment = os.environ | {"PYTHONPATH": str(REPOSITORY), "GPU_ARCHS": arch}
    return subprocess.run(
        [sys.executable, "-m", precompile.MODULE, *map(str, args)],
        cwd=REPOSITORY, env=environment, capture_output=True, text=True, check=False,
    )  # fmt: skip


def test_a_scope_without_schemas_writes_stats_of_nothing_compiled(tmp_path):
    # aklr/plugins/compat holds no schema.
    done = run_cli("--under", "aklr/plugins/compat", "--num-trials", "2", "--out", tmp_path / "stats.json")
    assert done.returncode == 0, done.stderr
    stats = json.loads((tmp_path / "stats.json").read_text())
    assert (stats["schema_paths"], stats["timed"], stats["num_trials"], stats["results"]) == ([], True, 2, [])
    assert stats["target"] == {"arch": "gfx950", "hardware": "MI355X", "cu_num": 256}
    assert set(stats["schemas"].values()) == {0}
    assert stats["calls"] == {"total": 0, "ok": 0, "failed": 0}
    assert "::" not in done.stdout


@pytest.mark.parametrize(
    ("args", "arch", "message"),
    [
        ((), "gfx942", "GPU_ARCHS is gfx942, not gfx950"),
        (("--hardware", "MI300X"), "gfx950", "no ahead-of-time compile for gfx950/MI300X"),
        (
            ("--target", "gfx942", "--hardware", "MI300X"),
            "gfx942",
            "no ahead-of-time compile for gfx942/MI300X",
        ),
    ],
    ids=["GPU_ARCHS of another arch", "another hardware", "another target"],
)
def test_a_target_the_cpu_cannot_compile_for_is_refused(tmp_path, args, arch, message):
    out = tmp_path / "stats.json"
    done = run_cli("--under", "aklr/plugins/compat", *args, "--out", out, arch=arch)
    assert done.returncode == 2
    assert message in done.stderr
    assert not out.exists()


AFFINITY = len(os.sched_getaffinity(0))


@pytest.mark.parametrize(
    ("files", "budget"),
    [
        ({"cpu.max": "200000 100000\n", "memory.max": "68719476736\n"}, (min(AFFINITY, 2), 64 * GIB)),
        ({"cpu.max": "max 100000\n", "memory.max": "max\n"}, (AFFINITY, 512 * GIB)),
        (
            {
                "cpu/cpu.cfs_quota_us": "150000\n",
                "cpu/cpu.cfs_period_us": "100000\n",
                "memory/memory.limit_in_bytes": "34359738368\n",
            },
            (1, 32 * GIB),
        ),
        (
            {
                "cpu/cpu.cfs_quota_us": "-1\n",
                "cpu/cpu.cfs_period_us": "100000\n",
                "memory/memory.limit_in_bytes": "9223372036854771712\n",
            },
            (AFFINITY, 512 * GIB),
        ),
        ({"cpu.max": "garbled\n", "memory.max": "unknown\n"}, (AFFINITY, 512 * GIB)),
        ({}, (AFFINITY, 512 * GIB)),
    ],
    ids=[
        "cgroup v2 limits",
        "cgroup v2 unlimited",
        "cgroup v1 limits",
        "cgroup v1 unlimited",
        "unreadable",
        "no cgroup",
    ],
)
def test_the_cpus_and_memory_are_the_tightest_known_limits(tmp_path, files, budget):
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemTotal: {1024 * GIB // 1024} kB\nMemAvailable: {512 * GIB // 1024} kB\n")
    assert precompile.available_resources(tmp_path, meminfo) == budget


@pytest.mark.parametrize(
    ("cpus", "memory", "workers"),
    [(64, 1024 * GIB, 8), (32, 1024 * GIB, 4), (64, 40 * GIB, 2), (4, 512 * GIB, 1), (2, 1 * GIB, 1)],
    ids=["cpu bound", "32 cpus", "memory bound", "few cpus", "at least one"],
)
def test_the_workers_fit_the_cpus_and_memory(cpus, memory, workers):
    assert precompile.worker_count(cpus, memory) == workers


def unit(tmp_path, name, code, cost=1.0):
    result = tmp_path / f"{name}.json"
    argv = [sys.executable, "-c", code, str(result)]
    return precompile.Unit(name=name, argv=argv, result=result, log=tmp_path / f"{name}.log", cost=cost)


COMPILED = "import json, sys; json.dump({'status': 'compiled', 'calls': {'total': 2, 'ok': 2, 'failed': 0}}, open(sys.argv[1], 'w'))"
CRASHED = "import sys; print('the compiler crashed'); sys.exit(3)"
# Killed while writing: the result is cut short.
TRUNCATED = "import sys; open(sys.argv[1], 'w').write('{\"status\": \"comp')"
# The hung worker leaves a child of its own, as a compiler it waits for would.
HUNG = "import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); time.sleep(60)"


def test_each_worker_ends_in_a_result_and_the_run_goes_on(tmp_path):
    units = [
        unit(tmp_path, "hung", HUNG, cost=3),
        unit(tmp_path, "crashed", CRASHED, cost=2),
        unit(tmp_path, "truncated", TRUNCATED, cost=2),
        unit(tmp_path, "compiled", COMPILED, cost=1),
        precompile.Unit(
            name="missing",
            argv=[str(tmp_path / "no-such-python")],
            result=tmp_path / "m.json",
            log=tmp_path / "m.log",
            cost=1,
        ),
    ]
    started = time.monotonic()
    results = precompile.run_units(
        units, workers=2, env=dict(os.environ), timeout_secs=2, deadline=started + 30
    )
    assert time.monotonic() - started < 20
    by_name = {r["schema"]: r for r in results}
    assert by_name["compiled"]["status"] == "compiled"
    assert by_name["crashed"]["status"] == "failed"
    assert "exit 3" in by_name["crashed"]["reason"] and "the compiler crashed" in by_name["crashed"]["reason"]
    assert by_name["truncated"]["status"] == "failed"
    assert "unreadable result" in by_name["truncated"]["reason"]
    assert by_name["missing"]["status"] == "failed"
    assert "no-such-python" in by_name["missing"]["reason"]
    assert by_name["hung"]["status"] == "timed_out"
    leftover = subprocess.run(
        ["pgrep", "-f", "time.sleep\\(60\\)"], capture_output=True, text=True, check=False
    )
    assert leftover.stdout == ""


def test_a_worker_past_the_deadline_is_not_started(tmp_path):
    units = [unit(tmp_path, "late", COMPILED)]
    results = precompile.run_units(
        units, workers=1, env=dict(os.environ), timeout_secs=60, deadline=time.monotonic() - 1
    )
    assert [(r["schema"], r["status"]) for r in results] == [("late", "not_started")]
    assert not (tmp_path / "late.json").exists()


def test_units_of_one_compile_run_it_once_and_share_its_result_in_their_order(tmp_path):
    ran = tmp_path / "ran"
    code = f"open({str(ran)!r}, 'a').write('ran\\n')"
    units = [
        precompile.Unit(name, [sys.executable, "-c", code], None, tmp_path / f"{index}.log", cost=1)
        for index, name in enumerate(("module_a", "module_b", "module_a"))
    ]
    results = precompile.run_units(
        units, workers=2, env=dict(os.environ), timeout_secs=30, deadline=time.monotonic() + 30
    )
    assert [(r["schema"], r["status"]) for r in results] == [
        ("module_a", "compiled"),
        ("module_b", "compiled"),
        ("module_a", "compiled"),
    ]
    assert ran.read_text() == "ran\nran\n"


# Exits 0 only when its own AITER_MAX_JOBS was added to the pool's environment.
OWN_JOBS = "import os, sys; print('jobs', os.environ.get('AITER_MAX_JOBS'), os.environ.get('POOL')); sys.exit(0 if os.environ.get('AITER_MAX_JOBS') == '4' and os.environ.get('POOL') == '1' else 3)"


@pytest.mark.parametrize(
    ("code", "status"),
    [(OWN_JOBS, "compiled"), (CRASHED, "failed"), (HUNG, "timed_out")],
    ids=["ok", "crashed", "hung"],
)
def test_a_worker_without_a_result_file_is_judged_by_its_exit_and_gets_its_own_environment(
    tmp_path, code, status
):
    worker = precompile.Unit(
        name="aot",
        argv=[sys.executable, "-c", code],
        result=None,
        log=tmp_path / "aot.log",
        cost=1,
        env={"AITER_MAX_JOBS": "4"},
    )
    environment = {k: v for k, v in os.environ.items() if k != "AITER_MAX_JOBS"} | {"POOL": "1"}
    (result,) = precompile.run_units(
        [worker], workers=1, env=environment, timeout_secs=2, deadline=time.monotonic() + 30
    )
    assert result["status"] == status
    assert "calls" not in result


def test_a_schema_compiled_by_aiters_aot_is_partial_without_calls_and_fails_with_any_of_its_aots(tmp_path):
    replayed = unit(tmp_path, "one", COMPILED)
    replayed = dataclasses.replace(replayed, schemas=("one",))
    aot = [
        precompile.Unit("aot 48", [], None, tmp_path / "a.log", 1, schemas=("a", "b")),
        precompile.Unit("aot 16", [], None, tmp_path / "b.log", 1, schemas=("b", "c")),
    ]
    calls = {"total": 2, "ok": 2, "failed": 0}
    done = [
        {"schema": "one", "status": "compiled", "calls": calls, "elapsed_secs": 1.5},
        {"schema": "aot 48", "status": "compiled", "elapsed_secs": 120.0},
        {
            "schema": "aot 16",
            "status": "failed",
            "reason": "the worker ended with exit 1: [FAIL]",
            "elapsed_secs": 3.0,
        },
    ]
    a, b, c, one = sorted(precompile.schema_results([replayed, *aot], done), key=lambda r: r["schema"])
    assert one == done[0]
    assert [(r["schema"], r["status"]) for r in (a, b, c)] == [
        ("a", "partial"),
        ("b", "failed"),
        ("c", "failed"),
    ]
    assert all(r["calls"] == {"total": 0, "ok": 0, "failed": 0} for r in (a, b, c))
    assert "Candidate" in a["reason"] and "aot 48" in a["reason"]
    assert "aot 16" in b["reason"] and "exit 1: [FAIL]" in b["reason"] and "aot 48" not in b["reason"]


def as_called(torch, inputs):
    """Each input as a call on a device gets it: a tensor's shape, dtype and the strides of its copy there
    (``.to(device, copy=True)``, as bench's layout encoding copies it), a scalar's type and value."""
    return [
        (name, value.shape, value.dtype, torch.empty_like(value, device="meta").stride())
        if torch.is_tensor(value)
        else (name, type(value), value)
        for name, value in inputs.items()
    ]


def test_a_draw_is_described_by_meta_tensors_of_what_bench_draws_for_every_contract():
    torch = pytest.importorskip("torch")
    from aklr.core.validation.validators.bench import InputSampler
    from tests.op_case import OpCase

    differing = {}
    for case in OpCase.all():
        schema = case.schema()
        sampler = InputSampler(schema, schema.workloads[0].axes)
        described = precompile.metadata_draw(sampler, 0)
        assert all(v.device.type == "meta" for v in described.values() if torch.is_tensor(v)), (
            case.contract_id
        )
        drawn = sampler.draw_group(0, 1, "cpu")[0]
        if as_called(torch, described) != as_called(torch, drawn):
            differing[case.contract_id] = (as_called(torch, described), as_called(torch, drawn))
    assert differing == {}


def dsa_topk_sampler():
    from aklr.core.validation.validators.bench import InputSampler
    from tests.op_case import OpCase

    schema = OpCase.of("dsa_topk_transform@1.0").schema()
    axes = schema.workloads[0].axes
    # two requests of two rows each, as the small Point's 4 tokens of 2 sequences
    call = {"axes": dict(axes), "rows_per_request": 2, "kv": [3, 5], "trace": "toy"}
    return InputSampler(schema, axes, (call,))


def test_a_trace_calls_tensors_are_described_as_bench_draws_them():
    torch = pytest.importorskip("torch")
    sampler = dsa_topk_sampler()
    drawn = sampler.draw_group(0, 1, "cpu")[0]
    assert as_called(torch, precompile.metadata_draw(sampler, 0)) == as_called(torch, drawn)


class TransposedPageTable:
    """A trace adapter whose page table is int64 and column-major: unlike the contract's own row-major int32."""

    def tensors(self, call, generator):
        import torch

        seqs, slots = call["axes"]["n_seqs"], call["axes"]["n_slots"]
        return {"page_table_size_1": torch.arange(seqs * slots).reshape(slots, seqs).t()}


class ReadsLengths:
    """A trace adapter whose tensors' sizes are values it drew."""

    def tensors(self, call, generator):
        import torch

        lengths = torch.randint(1, 5, (call["axes"]["n_seqs"],), generator=generator)
        return {"lengths": torch.zeros(int(lengths.sum()), dtype=torch.int32)}


def test_a_trace_adapters_own_layout_and_dtype_replace_the_contracts(monkeypatch):
    torch = pytest.importorskip("torch")
    from aklr.core.validation import traces

    sampler = dsa_topk_sampler()
    monkeypatch.setattr(traces, "adapter", lambda schema, contract: TransposedPageTable())
    described = precompile.metadata_draw(sampler, 0)
    drawn = sampler.draw_group(0, 1, "cpu")[0]
    assert drawn["page_table_size_1"].dtype == torch.int64 and drawn["page_table_size_1"].stride() == (1, 2)
    assert as_called(torch, described) == as_called(torch, drawn)


def test_a_trace_adapter_that_reads_a_value_it_drew_fails_the_draw_and_draws_nothing_for_real(monkeypatch):
    pytest.importorskip("torch")
    from aklr.core.validation import traces

    monkeypatch.setattr(traces, "adapter", lambda schema, contract: ReadsLengths())
    with pytest.raises(RuntimeError, match="data-dependent|_local_scalar_dense"):
        precompile.metadata_draw(dsa_topk_sampler(), 0)


def test_meta_inputs_get_the_strides_to_gives_the_same_tensors_on_a_device():
    torch = pytest.importorskip("torch")

    def views(base):
        return {
            "contiguous": base,
            "sliced": base[:, 1:5],
            "transposed": base.t(),
            "offset": base[2:],
            "expanded": base[:1].expand(6, 8),
            "every_other": base[:, ::2],
            "channels_last": base.reshape(1, 2, 3, 8).permute(0, 2, 3, 1),
        }

    real = views(torch.zeros(6, 8))
    meta = views(torch.zeros(6, 8, device="meta")) | {"scale": 0.5}
    assert precompile.device_strides(meta) == {
        name: tensor.to("meta").stride() for name, tensor in real.items()
    }


MI355X = DeviceTarget.from_names("gfx950", "MI355X")


@pytest.fixture
def compiler():
    return Compiler(MI355X)


def toy_gemm(tmp_path, name, source, language="triton"):
    from tests.op_case import KERNEL_TARGET, OpCase

    case = OpCase.of("gemm@1.0")
    workloads = [
        case.contract.workload_for(case.point.model_copy(update={"axes": case.point.axes | {"m": m}}), {})
        for m in (1, 2, 3)
    ]
    kernel = {
        "language": language,
        "targets": [KERNEL_TARGET],
        "requires": {language: ">=0"},
        "entry_point": "kernel.py::run",
        "sources": [{"path": "kernel.py", "content": source}],
    }
    schema = case.contract.narrow(case.point, workloads=workloads, kernel=kernel)
    path = tmp_path / f"aklr/plugins/aiter/provider/gemm/impls/{language}/{name}/{0:016}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(schema.schema_text(), encoding="utf-8")
    return schema, path


def replayed(tmp_path, schema_plan, profile, name, environment):
    plan_file = tmp_path / f"{name}.plan"
    plan_file.write_bytes(pickle.dumps((MI355X, pickle.dumps((schema_plan, profile)))))
    argv = [
        sys.executable,
        "-m",
        precompile.MODULE,
        "--replay",
        str(plan_file),
        str(tmp_path / f"{name}.json"),
    ]
    unit = precompile.Unit(name, argv, tmp_path / f"{name}.json", tmp_path / f"{name}.log", cost=1.0)
    return precompile.run_units([unit], 1, environment, 600, time.monotonic() + 600)[0]


def test_an_opponent_that_kills_the_worker_leaves_every_candidate_call_done_and_counted(tmp_path):
    if importlib.util.find_spec("aiter") is None or importlib.util.find_spec("triton") is None:
        pytest.skip("the replay needs aiter's FlyDSL dry run and triton")
    from aklr.core.validation import ValidationScope
    from aklr.core.validation.validators.bench import BenchValidator
    from aklr.core.validation.validators.bench._plan._opponent import IncumbentOpponent

    calls = tmp_path / "candidate-calls"
    counting = (
        "import os\n\n\ndef run(*, a, b, out, **_):\n"
        "    with open(os.environ['PRECOMPILE_TEST_CALLS'], 'a') as calls:\n        calls.write('call\\n')\n"
    )
    aborting = "import os\n\n\ndef run(**_):\n    os.abort()\n"
    _, path = toy_gemm(tmp_path, "counting", counting)
    incumbent, _ = toy_gemm(tmp_path, "aborting", aborting)
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(tmp_path)]
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "toy"]):
        subprocess.run(git + args, check=True)
    head = subprocess.run(
        git + ["rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    validator = BenchValidator(["cuda:0"])
    scope = ValidationScope(tmp_path, head, None, (path,), (path,))
    (schema_plan,) = validator.plan(scope, DeviceTarget.from_names("gfx950", "MI355X"))
    environment, unsupported = precompile.replay_environment(1, Compiler(MI355X))
    if unsupported is not None:
        pytest.skip(unsupported)
    environment = (
        os.environ
        | environment
        | {
            "PYTHONPATH": str(REPOSITORY),
            "PRECOMPILE_TEST_CALLS": str(calls),
            "TRITON_CACHE_DIR": str(tmp_path / "triton"),
            "AKLR_KERNEL_CACHE_DIR": str(tmp_path / "aklr-kernels"),
        }
    )

    untimed = replayed(
        tmp_path, dataclasses.replace(schema_plan, is_timed=False), validator.profile, "untimed", environment
    )
    expected = untimed["calls"]["ok"]
    assert untimed["status"] == "compiled" and expected >= len(schema_plan.workloads)
    calls.unlink()

    opponent = IncumbentOpponent("toy", "aborting", incumbent, None)
    workloads = tuple(dataclasses.replace(w, opponent=opponent) for w in schema_plan.workloads)
    timed = replayed(
        tmp_path,
        dataclasses.replace(schema_plan, workloads=workloads),
        validator.profile,
        "timed",
        environment,
    )

    assert timed["status"] == "failed" and "exit -6" in timed["reason"]
    assert timed["calls"] == {"total": expected, "ok": expected, "failed": 0}
    assert len(calls.read_text().splitlines()) == expected


def replayed_alone(tmp_path, source, language):
    """The untimed replay of one toy gemm whose kernel is ``source``, with caches of its own under tmp_path."""
    from aklr.core.validation import ValidationScope
    from aklr.core.validation.validators.bench import BenchValidator

    _, path = toy_gemm(tmp_path, "toy", source, language)
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(tmp_path)]
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "toy"]):
        subprocess.run(git + args, check=True)
    head = subprocess.run(
        git + ["rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    validator = BenchValidator(["cuda:0"], timed=False)
    scope = ValidationScope(tmp_path, head, None, (path,), (path,))
    (schema_plan,) = validator.plan(scope, DeviceTarget.from_names("gfx950", "MI355X"))
    environment, unsupported = precompile.replay_environment(1, Compiler(MI355X))
    if unsupported is not None:
        pytest.skip(unsupported)
    environment |= {
        "PYTHONPATH": str(REPOSITORY),
        "TRITON_CACHE_DIR": str(tmp_path / "triton"),
        "FLYDSL_RUNTIME_CACHE_DIR": str(tmp_path / "flydsl"),
        "AKLR_KERNEL_CACHE_DIR": str(tmp_path / "aklr-kernels"),
    }
    return replayed(tmp_path, schema_plan, validator.profile, "toy", environment)


TRITON_LAUNCH = """
import triton
import triton.language as tl


@triton.jit
def zero(out, n, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    tl.store(out + offsets, 0.0, mask=offsets < n)


def run(*, a, b, out, **_):
    zero[(1,)](out, out.numel(), BLOCK=64)
"""


def test_a_triton_launch_is_left_to_the_gpu_and_fails_its_calls_in_aiters_dry_run(tmp_path):
    # aiter's dry run answers Triton's target queries and refuses a launch: Triton has no public way to compile
    # the launch a kernel makes without making it.
    if importlib.util.find_spec("aiter") is None or importlib.util.find_spec("triton") is None:
        pytest.skip("the replay needs aiter's FlyDSL dry run and triton")
    result = replayed_alone(tmp_path, TRITON_LAUNCH, "triton")
    assert result["status"] == "partial"
    assert result["calls"]["ok"] == 0 and result["calls"]["failed"] == result["calls"]["total"] > 0
    assert all("outside the FlyDSL AOT dry run" in failure["error"] for failure in result["failures"])
    assert not list((tmp_path / "triton").rglob("*.hsaco"))


FLYDSL_LAUNCHES = """
import flydsl.compiler as flyc
import flydsl.expr as fx


@flyc.kernel
def nothing(n: fx.Int32):
    pass


@flyc.jit
def launch(n: fx.Int32, stream: fx.Stream = fx.Stream(None)):
    nothing(n).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)


def run(*, a, b, out, **_):
    launch(out.shape[0])
    flyc.compile(launch, out.shape[0])(out.shape[0])
"""


def test_a_flydsl_launch_compiles_into_flydsls_cache_and_a_compiled_function_it_returns_none_of_fails_the_call(
    tmp_path,
):
    # Under COMPILE_ONLY=1 FlyDSL compiles and files each launch, and flyc.compile returns None.
    # Each call goes through dispatch's generated output allocation, whose builtins are empty; torch's first CUDA
    # factory call imports through its caller's builtins, so the replay makes that call before any dispatch.
    if importlib.util.find_spec("aiter") is None or importlib.util.find_spec("flydsl") is None:
        pytest.skip("the replay needs aiter's FlyDSL dry run and flydsl")
    result = replayed_alone(tmp_path, FLYDSL_LAUNCHES, "flydsl")
    assert result["status"] == "partial"
    assert result["calls"]["ok"] == 0 and result["calls"]["failed"] == result["calls"]["total"] > 0
    assert all("'NoneType' object is not callable" in failure["error"] for failure in result["failures"])
    assert len(list((tmp_path / "flydsl").rglob("*.pkl"))) == 1
    assert set(result) == {"schema", "steps", "calls", "draw_secs", "failures", "status", "elapsed_secs"}


AOT_FINGERPRINT = """
import sys
from aklr.core.aot import Compiler
from aklr.core.platform.device import DeviceTarget

if sys.argv[1] == "replay":
    with Compiler(DeviceTarget.from_names("gfx950", "MI355X")).flydsl_replay():
        from aiter.ops.flydsl import aot_cache

        print(aot_cache.fingerprint())
else:
    from aiter.ops.flydsl import aot_cache

    print(aot_cache.fingerprint())
"""


def test_the_replay_files_aiters_flydsl_kernels_where_the_gpu_bench_looks_them_up(
    tmp_path, monkeypatch, compiler
):
    aiter = importlib.util.find_spec("aiter")
    if aiter is None or importlib.util.find_spec("flydsl") is None:
        pytest.skip("needs aiter and flydsl")
    if not any(
        Path(root, "ops", "flydsl", "aot_cache.py").is_file() for root in aiter.submodule_search_locations
    ):
        pytest.skip("this aiter files no FlyDSL kernels ahead of time")
    monkeypatch.setenv("PYTHONPATH", str(REPOSITORY))
    monkeypatch.setenv("FLYDSL_AUTOTUNE_CACHE_DIR", str(tmp_path / "cache" / "flydsl-autotune"))
    environment, unsupported = precompile.replay_environment(1, compiler)
    if unsupported is not None:
        pytest.skip(unsupported)
    bench = {"FLYDSL_GPU_ARCH": "gfx950", "CU_NUM": "256"}

    def fingerprint(side, env):
        run = subprocess.run(
            [sys.executable, "-c", AOT_FINGERPRINT, side],
            env=env, cwd=REPOSITORY, capture_output=True, text=True, check=False,
        )  # fmt: skip
        return run.returncode, run.stdout.splitlines()[-1:], run.stderr

    replayed = fingerprint("replay", environment)
    measured = fingerprint("bench", os.environ | bench)
    assert replayed[0] == measured[0] == 0, replayed[2][-1500:] + measured[2][-1500:]
    assert replayed[1] == measured[1]
    refused = fingerprint("replay", os.environ | bench)
    assert refused[0] != 0 and "AITER_AOT_REPLAY=1 and GPU_ARCHS=gfx950" in refused[2]


EMPTY_SCOPE = """
import sys

sys.modules["aklr.plugins.aiter"] = None
from aklr.core.validation._prepare import precompile

sys.exit(precompile.main(["--target", "gfx950", "--hardware", "MI355X", "--out", sys.argv[1]]))
"""


def test_a_scope_without_schemas_compiles_nothing_without_loading_any_op(tmp_path):
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(tmp_path)]
    for args in (["init", "-q"], ["commit", "-q", "--allow-empty", "-m", "empty"]):
        subprocess.run(git + args, check=True)
    (tmp_path / "aklr/plugins").mkdir(parents=True)
    out = tmp_path / "stats.json"
    run = subprocess.run(
        [sys.executable, "-c", EMPTY_SCOPE, str(out)],
        env=os.environ | {"PYTHONPATH": str(REPOSITORY), "GPU_ARCHS": "gfx950"},
        cwd=tmp_path, capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert run.returncode == 0, run.stdout[-1500:] + run.stderr[-1500:]
    stats = json.loads(out.read_text())
    assert stats["schema_paths"] == [] and stats["results"] == [] and stats["runner"] is None


def aot_argv(experts_per_rank):
    return [
        sys.executable, "-m", "aiter.aot.flydsl.mega_moe", "--world-size", "8",
        "--experts-per-rank", str(experts_per_rank), "--topk", "6", "--model-dim", "7168", "--inter-dim", "384",
        "--swiglu-limit", "10.0", "--mtpr", "8192", "--quant", "a8w4",
    ]  # fmt: skip


def test_a_schema_on_several_ranks_is_compiled_by_one_aiter_aot_of_its_baselines_profile_or_is_unsupported(
    tmp_path, monkeypatch, compiler
):
    from aklr.core.platform import toolchain
    from aklr.core.validation import ValidationScope
    from aklr.core.validation.validators.bench import BenchValidator
    from tests.op_case import KERNEL_TARGET, OpCase

    monkeypatch.setattr(toolchain, "toolchain_version", lambda name: "3.8.0")
    kernel = {
        "language": "triton",
        "targets": [KERNEL_TARGET],
        "requires": {"triton": ">=0"},
        "entry_point": "kernel.py::run",
        "sources": [{"path": "kernel.py", "content": "def run(**_): ...\n"}],
    }
    paths = []
    for index, (contract_id, attrs, axes) in enumerate(
        (
            ("mega_moe@1.0", {"ep_size": 8}, {}),
            ("mega_moe@1.0", {"ep_size": 8}, {}),
            ("mega_moe@1.0", {"ep_size": 8}, {"n_experts": 16}),
            ("mega_moe@1.0", {"ep_size": 2}, {}),
            ("kimi_k3_latent_moe_tail@1.0", {"tp_size": 2}, {}),
            ("gemm@1.0", {}, {}),
        )
    ):
        case = OpCase.of(contract_id)
        point = case.point.model_copy(
            update={"attrs": case.point.attrs | attrs, "axes": case.point.axes | axes}
        )
        schema = case.contract.narrow(point, workloads=[case.contract.workload_for(point, {})], kernel=kernel)
        path = (
            tmp_path
            / f"aklr/plugins/aiter/provider/{schema.op_type}/impls/triton/{schema.name}/{index:016}.json"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(schema.schema_text(), encoding="utf-8")
        paths.append(path)
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(tmp_path)]
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "toy"]):
        subprocess.run(git + args, check=True)
    head = subprocess.run(
        git + ["rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    ep8, ep8_again, ep8_16, ep2, kimi, one_rank = (str(path.relative_to(tmp_path)) for path in paths)
    target = DeviceTarget.from_names("gfx950", "MI355X")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    validator = BenchValidator(["cuda:0"])
    plans = validator.plan(ValidationScope(tmp_path, head, None, tuple(paths), tuple(paths)), target)
    units, results = precompile.schema_units(compiler, plans, validator.profile, scratch, threads=4)
    aot = {tuple(u.argv): (u.schemas, u.env) for u in units if u.result is None}
    jobs = {"AITER_MAX_JOBS": "4"}
    assert aot == {tuple(aot_argv(8)): ((ep8, ep8_again), jobs), tuple(aot_argv(16)): ((ep8_16,), jobs)}
    assert [(u.schemas, u.env) for u in units if u.result is not None] == [((one_rank,), {})]
    assert sorted((r["schema"], r["status"]) for r in results) == sorted(
        [(ep2, "unsupported"), (kimi, "unsupported")]
    )

    untimed = BenchValidator(["cuda:0"], timed=False)
    plans = untimed.plan(ValidationScope(tmp_path, head, None, (paths[0],), (paths[0],)), target)
    units, results = precompile.schema_units(compiler, plans, untimed.profile, scratch, threads=4)
    assert units == []
    assert [(r["schema"], r["status"]) for r in results] == [(ep8, "unsupported")]
    assert "Baseline" in results[0]["reason"]


def planned_toy_gemm(tmp_path, timed):
    from aklr.core.validation import ValidationScope
    from aklr.core.validation.validators.bench import BenchValidator

    _, path = toy_gemm(tmp_path, "toy", "def run(**_):\n    pass\n")
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(tmp_path)]
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "toy"]):
        subprocess.run(git + args, check=True)
    head = subprocess.run(
        git + ["rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    validator = BenchValidator(["cuda:0"], timed=timed)
    scope = ValidationScope(tmp_path, head, None, (path,), (path,))
    return validator.plan(scope, DeviceTarget.from_names("gfx950", "MI355X"))


def test_only_the_aiter_modules_of_the_baselines_a_bench_times_against_are_built(tmp_path, compiler):
    # In aiter's dry run a C++ op answers with its fake and builds nothing: the modules a Baseline reaches on the
    # GPU are the ones it declares. A bf16 gemm's Baseline needs none of the 8-bit gemms' modules; untimed, none.
    from aklr.plugins.aiter.provider.gemm.baseline import GemmBaseline

    timed = planned_toy_gemm(tmp_path / "timed", timed=True)
    assert precompile.aiter_modules(compiler, timed) == list(GemmBaseline.aiter_modules)
    assert "module_gemm_a8w8" not in GemmBaseline.aiter_modules
    assert precompile.aiter_modules(compiler, planned_toy_gemm(tmp_path / "untimed", timed=False)) == []


class TwoModules:
    aiter_modules = ("module_a", "module_shared")


class ThreeModules:
    aiter_modules = ("module_b", "module_shared", "module_c")


class Unbuilt:
    aiter_modules = ("module_of_an_incumbent_only",)


def stand_in_plan(baseline, opponent):
    from aklr.core.validation.validators.bench._plan._opponent import BaselineOpponent, IncumbentOpponent

    opponents = {
        "baseline": BaselineOpponent("aklr.Baseline"),
        "incumbent": IncumbentOpponent("aklr.Baseline", "other", None, None),
    }
    workload = SimpleNamespace(opponent=opponents[opponent])
    return SimpleNamespace(
        schema=SimpleNamespace(baseline=baseline), findings=(), skipped=None, workloads=[workload]
    )


def test_the_modules_of_several_baselines_build_each_once_each_baselines_heaviest_first(compiler):
    plans = [
        stand_in_plan(TwoModules(), "baseline"),
        stand_in_plan(ThreeModules(), "baseline"),
        stand_in_plan(Unbuilt(), "incumbent"),
    ]
    assert precompile.aiter_modules(compiler, plans) == ["module_a", "module_b", "module_shared", "module_c"]


def test_every_aiter_module_a_baseline_declares_is_in_the_installed_aiters_build_config():
    from aklr.core.contract.registry import ContractRegistry

    spec = importlib.util.find_spec("aiter")
    if spec is None:
        pytest.skip("aiter is not installed")
    config = Path(spec.submodule_search_locations[0], "jit", "optCompilerConfig.json")
    built = json.loads(config.read_text())
    declared = {
        type(contract.baseline).__qualname__: getattr(contract.baseline, "aiter_modules", ())
        for contract in ContractRegistry.default().contracts()
    }
    assert "module_gemm_a8w8_bpreshuffle_cktile" in declared["GemmA8w8Baseline"]
    assert {name: [m for m in modules if m not in built] for name, modules in declared.items()} == {
        name: [] for name in declared
    }


@pytest.mark.parametrize(
    ("cpus", "memory", "jobs"),
    [(96, 200 * GIB, "48"), (96, 30 * GIB, "10"), (1, 200 * GIB, "1")],
    ids=["cpus", "memory", "one cpu"],
)
def test_aiter_modules_build_in_their_order_two_at_a_time_sharing_the_cpus_and_memory_given(
    tmp_path, compiler, cpus, memory, jobs
):
    units = precompile.aiter_module_units(
        ["module_big", "module_mid", "module_small"], compiler.target, tmp_path, cpus, memory
    )
    assert [u.name for u in sorted(units, key=lambda u: u.cost, reverse=True)] == [
        "module_big",
        "module_mid",
        "module_small",
    ]
    assert {u.env["AITER_MAX_JOBS"] for u in units} == {jobs}


def test_aiter_modules_get_the_cpus_and_memory_the_replays_leave():
    assert precompile.left_for_aiter_modules(cpus=112, memory=440 * GIB, workers=14) == (98, 216 * GIB)
    assert precompile.left_for_aiter_modules(cpus=8, memory=16 * GIB, workers=1) == (7, 0)


def test_a_budget_spent_before_any_start_leaves_modules_and_hip_not_started_and_the_stats_written(
    tmp_path,
):
    # The aiter modules and the HIP candidates start against the same budget as the schemas: none starts once it is
    # spent.
    _, path = toy_gemm(tmp_path, "toy", TRITON_LAUNCH)
    hip = hip_gemm(tmp_path, "hip")
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(tmp_path)]
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "toy"]):
        subprocess.run(git + args, check=True)
    out = tmp_path / "stats.json"
    triton = tmp_path / "triton"
    environment = os.environ | {
        "PYTHONPATH": str(REPOSITORY),
        "GPU_ARCHS": "gfx950",
        "TRITON_CACHE_DIR": str(triton),
        "AKLR_KERNEL_CACHE_DIR": str(tmp_path / "aklr-kernels"),
    }
    argv = [
        sys.executable,
        "-m",
        precompile.MODULE,
        str(path),
        str(hip),
        "--budget-secs",
        "0",
        "--out",
        str(out),
    ]
    done = subprocess.run(argv, cwd=tmp_path, env=environment, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stdout[-1500:] + done.stderr[-1500:]
    stats = json.loads(out.read_text())
    assert "triton" not in stats
    assert not triton.exists() or not any(triton.iterdir())
    assert [(r["schemas"], r["status"]) for r in stats["hip"]] == [
        ([str(hip.relative_to(tmp_path))], "not_started")
    ]
    assert not (tmp_path / "aklr-kernels").exists()
    modules = stats["aiter_modules"]
    assert [(m["module"], m["status"]) for m in modules] == [
        ("module_deepgemm_opus", "not_started"),
        ("module_custom", "not_started"),
        ("module_gemm_a16w16_asm", "not_started"),
    ]
    assert "0/3 AITER modules built" in done.stdout
    assert "0/1 HIP candidates compiled" in done.stdout


def test_an_aiter_module_is_built_by_aiters_prebuild_into_its_jit_directory_or_fails_by_name(
    tmp_path, compiler
):
    if importlib.util.find_spec("aiter") is None:
        pytest.skip("the build needs aiter")
    jit = tmp_path / "aiter-jit"
    environment = os.environ | {
        "PYTHONPATH": str(REPOSITORY),
        "GPU_ARCHS": "gfx950",
        "AITER_JIT_DIR": str(jit),
    }
    modules = ["module_gemm_a16w16_asm", "module_no_such_thing"]
    units = precompile.aiter_module_units(modules, compiler.target, tmp_path, cpus=8, memory=16 * GIB)
    built, missing = precompile.run_units(units, 2, environment, 900, time.monotonic() + 900)
    assert (built["schema"], built["status"]) == ("module_gemm_a16w16_asm", "compiled"), built
    assert (jit / "module_gemm_a16w16_asm.so").is_file()
    assert (missing["schema"], missing["status"]) == ("module_no_such_thing", "failed")
    assert "module_no_such_thing" in missing["reason"]


def test_a_triton_candidate_is_left_to_the_gpu_and_only_its_dry_run_is_recorded(tmp_path):
    # The replay leaves a Triton launch to the GPU; verify's native Triton groups compile it there, not precompile.
    if importlib.util.find_spec("aiter") is None or importlib.util.find_spec("triton") is None:
        pytest.skip("the precompile needs aiter's FlyDSL dry run and triton")
    _, path = toy_gemm(tmp_path, "toy", TRITON_LAUNCH)
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(tmp_path)]
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "toy"]):
        subprocess.run(git + args, check=True)
    out, triton = tmp_path / "stats.json", tmp_path / "cache" / "triton"
    environment = os.environ | {
        "PYTHONPATH": str(REPOSITORY),
        "GPU_ARCHS": "gfx950",
        "TRITON_CACHE_DIR": str(triton),
        "AKLR_KERNEL_CACHE_DIR": str(tmp_path / "cache" / "aklr-kernels"),
        "FLYDSL_RUNTIME_CACHE_DIR": str(tmp_path / "cache" / "flydsl"),
    }
    argv = [sys.executable, "-m", precompile.MODULE, str(path), "--no-timing", "--out", str(out)]
    done = subprocess.run(argv, cwd=tmp_path, env=environment, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stdout[-1500:] + done.stderr[-1500:]
    stats = json.loads(out.read_text())
    (result,) = stats["results"]
    assert (result["schema"], result["status"]) == (str(path.relative_to(tmp_path)), "partial"), result
    assert result["calls"]["ok"] == 0 and result["calls"]["failed"] == result["calls"]["total"] > 0
    assert "triton" not in stats
    assert not list(triton.rglob("*.hsaco"))
    assert "Triton" not in done.stdout


def hip_gemm(tmp_path, name):
    from tests.op_case import HIP_GEMM_KERNEL_SOURCE, OpCase

    schema = OpCase.of("gemm@1.0").schema(HIP_GEMM_KERNEL_SOURCE, language="hip")
    path = tmp_path / f"aklr/plugins/aiter/provider/gemm/impls/hip/{name}/{0:016}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(schema.schema_text(), encoding="utf-8")
    return path


def test_hip_candidates_of_one_package_are_compiled_once_on_the_cpu_for_the_planned_arch(tmp_path):
    # The replay cannot build a HIP Candidate: the runtime's HipBuilder builds for the GPU it runs on. The library is
    # compiled beside the replays, where the GPU bench's HipBuilder only loads it, and counted apart from the replays.
    from aklr.core.jit import hip_extension

    if not hip_extension.is_available():
        pytest.skip("the build needs a ROCm torch, hipcc and ninja")
    paths = [hip_gemm(tmp_path, "one"), hip_gemm(tmp_path, "two")]
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(tmp_path)]
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "toy"]):
        subprocess.run(git + args, check=True)
    out, kernels = tmp_path / "stats.json", tmp_path / "cache" / "aklr-kernels"
    environment = os.environ | {
        "PYTHONPATH": str(REPOSITORY),
        "GPU_ARCHS": "gfx950",
        "AKLR_KERNEL_CACHE_DIR": str(kernels),
        "TRITON_CACHE_DIR": str(tmp_path / "cache" / "triton"),
        "FLYDSL_RUNTIME_CACHE_DIR": str(tmp_path / "cache" / "flydsl"),
    }
    argv = [sys.executable, "-m", precompile.MODULE, *map(str, paths), "--no-timing", "--out", str(out)]
    done = subprocess.run(argv, cwd=tmp_path, env=environment, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stdout[-1500:] + done.stderr[-1500:]
    stats = json.loads(out.read_text())
    (result,) = stats["hip"]
    assert result["status"] == "compiled", result
    assert result["schemas"] == sorted(str(path.relative_to(tmp_path)) for path in paths)
    package = result["package"]
    (library,) = (kernels / "hip" / package).glob(f"*/{package}.so")
    assert (library.parent / "built").is_file()
    assert "--offload-arch=gfx950" in (library.parent / "build.ninja").read_text()
    assert stats["schemas"]["planned"] == 2
    assert "1/1 HIP candidates compiled" in done.stdout


def test_a_hip_build_for_a_target_the_cpu_cannot_compile_for_is_refused_before_building(tmp_path):
    from tests.op_case import HIP_GEMM_KERNEL_SOURCE, OpCase

    schema = tmp_path / "hip.schema"
    schema.write_bytes(pickle.dumps(OpCase.of("gemm@1.0").schema(HIP_GEMM_KERNEL_SOURCE, language="hip")))
    kernels = tmp_path / "aklr-kernels"
    environment = os.environ | {
        "PYTHONPATH": str(REPOSITORY),
        "GPU_ARCHS": "gfx942",
        "AKLR_KERNEL_CACHE_DIR": str(kernels),
    }
    argv = [sys.executable, "-m", precompile.MODULE, "--build-hip", str(schema)]
    argv += ["--target", "gfx942", "--hardware", "MI300X"]
    done = subprocess.run(argv, cwd=tmp_path, env=environment, capture_output=True, text=True, check=False)
    assert done.returncode == 2, done.stdout[-1500:] + done.stderr[-1500:]
    assert "gfx942/MI300X" in done.stderr
    assert not kernels.exists()
