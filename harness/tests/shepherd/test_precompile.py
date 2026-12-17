"""Validation's CPU precompile of a bench: the calls bench makes on the GPU, handed to aklr.core.aot's Compiler and
compiled on a CPU into the caches the GPU bench reads."""

import dataclasses
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from aklr.core.aot import Compiler
from aklr.core.platform.device import DeviceTarget
from aklr.core.validation.validators.bench import _aot

REPOSITORY = Path(__file__).resolve().parents[3]
MI355X = DeviceTarget.from_names("gfx950", "MI355X")


def committed(checkout):
    """Commits ``checkout``; its head."""
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(checkout)]
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-q", "--allow-empty", "-m", "toy"]):
        subprocess.run(git + args, check=True)
    return subprocess.run(
        git + ["rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()


def scope_of(checkout, paths):
    from aklr.core.validation import ValidationScope

    return ValidationScope(checkout, committed(checkout), None, tuple(paths), tuple(paths))


@pytest.fixture
def caches(monkeypatch, tmp_path):
    """The compilers' caches temporary directories, as CI names them, and this checkout importable by workers."""
    directories = {
        "triton": ("TRITON_CACHE_DIR", tmp_path / "cache/triton"),
        "flydsl-runtime": ("FLYDSL_RUNTIME_CACHE_DIR", tmp_path / "cache/flydsl-runtime"),
        "aklr-kernels": ("AKLR_KERNEL_CACHE_DIR", tmp_path / "cache/aklr-kernels"),
        "tvm-ffi": ("TVM_FFI_CACHE_DIR", tmp_path / "cache/tvm-ffi"),
        "aiter-jit": ("AITER_JIT_DIR", tmp_path / "cache/aiter-jit"),
    }
    for variable, directory in directories.values():
        monkeypatch.setenv(variable, str(directory))
    monkeypatch.setenv("FLYDSL_AUTOTUNE_CACHE_DIR", str(tmp_path / "cache/flydsl-autotune"))
    monkeypatch.setenv("PYTHONPATH", str(REPOSITORY))
    monkeypatch.setenv("GPU_ARCHS", "gfx950")
    from aklr.core.platform import env

    env.reset_cache()
    return {cache: directory for cache, (_, directory) in directories.items()}


def precompiled(scope, caches, *, timed=True, **options):
    from aklr.core.validation import BenchValidator

    stats = BenchValidator((), timed=timed).precompile(scope, MI355X, **options)
    return stats, {outcome["key"]: outcome for outcome in stats["outcomes"]}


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
        described = sampler.draw_meta(0)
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
    assert as_called(torch, sampler.draw_meta(0)) == as_called(torch, drawn)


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
    described = sampler.draw_meta(0)
    drawn = sampler.draw_group(0, 1, "cpu")[0]
    assert drawn["page_table_size_1"].dtype == torch.int64 and drawn["page_table_size_1"].stride() == (1, 2)
    assert as_called(torch, described) == as_called(torch, drawn)


def test_a_trace_adapter_that_reads_a_value_it_drew_fails_the_draw_and_draws_nothing_for_real(monkeypatch):
    pytest.importorskip("torch")
    from aklr.core.validation import traces

    monkeypatch.setattr(traces, "adapter", lambda schema, contract: ReadsLengths())
    with pytest.raises(RuntimeError, match="data-dependent|_local_scalar_dense"):
        dsa_topk_sampler().draw_meta(0)


def test_same_shape_trace_calls_with_different_strides_or_dtypes_are_all_replayed(monkeypatch):
    torch = pytest.importorskip("torch")
    from aklr.core.validation import traces
    from aklr.core.validation.validators.bench import InputSampler
    from tests.op_case import OpCase

    class VaryingLayout:
        def tensors(self, call, generator):
            seqs, slots = call["axes"]["n_seqs"], call["axes"]["n_slots"]
            if call["variant"] == "transposed":
                return {"page_table_size_1": torch.arange(seqs * slots).reshape(slots, seqs).t()}
            return {"page_table_size_1": torch.arange(seqs * slots, dtype=torch.int32).reshape(seqs, slots)}

    schema = OpCase.of("dsa_topk_transform@1.0").schema()
    axes = schema.workloads[0].axes
    calls = (
        {"axes": dict(axes), "variant": "row_major", "trace": "t"},
        {"axes": dict(axes), "variant": "transposed", "trace": "t"},
    )
    sampler = InputSampler(schema, axes, calls)
    monkeypatch.setattr(traces, "adapter", lambda s, c: VaryingLayout())
    seen = [sampler.draw_meta(trial)["page_table_size_1"] for trial in _aot.replay_trials(sampler)]
    assert [(t.shape, t.dtype, t.stride()) for t in seen] == [
        (torch.Size([axes["n_seqs"], axes["n_slots"]]), torch.int32, (axes["n_slots"], 1)),
        (torch.Size([axes["n_seqs"], axes["n_slots"]]), torch.int64, (1, axes["n_seqs"])),
    ]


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
    layouts = _aot.replay_inputs(meta, torch.device("cpu"))
    assert layouts.pop("scale") == 0.5
    for name, tensor in real.items():
        assert layouts[name].stride() == tensor.to("meta").stride()
        assert layouts[name].shape == tensor.shape and layouts[name].dtype == tensor.dtype


def toy_gemm(checkout, name, source, language="triton"):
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
    path = checkout / f"aklr/plugins/aiter/provider/gemm/impls/{language}/{name}/{0:016}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(schema.schema_text(), encoding="utf-8")
    return path


def hip_gemm(checkout, name):
    from tests.op_case import HIP_GEMM_KERNEL_SOURCE, OpCase

    schema = OpCase.of("gemm@1.0").schema(HIP_GEMM_KERNEL_SOURCE, language="hip")
    path = checkout / f"aklr/plugins/aiter/provider/gemm/impls/hip/{name}/{0:016}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(schema.schema_text(), encoding="utf-8")
    return path


@pytest.fixture
def any_toolchain(monkeypatch):
    """Every toolchain a kernel requires installed, as on the CI image: planning skips no toy kernel."""
    from aklr.core.platform import toolchain

    monkeypatch.setattr(toolchain, "toolchain_version", lambda name: "3.8.0")


def planned(checkout, paths, timed=True):
    from aklr.core.validation import BenchValidator

    validator = BenchValidator(["cuda:0"], timed=timed)
    return validator.plan(scope_of(checkout, paths), MI355X), validator.profile


def test_a_schema_on_several_ranks_compiles_its_baseline_by_one_aot_command_and_leaves_its_candidate_to_the_gpu(
    tmp_path, any_toolchain
):
    from tests.op_case import KERNEL_TARGET, OpCase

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
    ep8, ep8_again, ep8_16, ep2, kimi, one_rank = (str(path.relative_to(tmp_path)) for path in paths)
    plans, profile = planned(tmp_path, paths)
    tasks, outcomes = _aot.bench_tasks(Compiler(MI355X), plans, profile)

    commands = [task for task in tasks if task.backend == "flydsl" and task.heavy]
    assert {task.run.keywords["argv"]: task.covers for task in commands} == {
        tuple(aot_argv(8)): (ep8, ep8_again),
        tuple(aot_argv(16)): (ep8_16,),
    }
    assert all(task.cost == float("inf") for task in commands)
    assert [(task.key, task.covers) for task in tasks if task.backend == "flydsl" and not task.heavy] == [
        (f"{one_rank} [baseline]", (one_rank,))
    ]
    by_schema = {outcome.key: outcome for outcome in outcomes if outcome.role == "candidate"}
    assert {key: outcome.status for key, outcome in by_schema.items()} == {
        ep8: "fallback",
        ep8_again: "fallback",
        ep8_16: "fallback",
        ep2: "fallback",
        kimi: "fallback",
        one_rank: "fallback",
    }
    assert "Candidate compiles at its first call on the GPU" in by_schema[ep8].reason
    assert "aiter.aot.flydsl.mega_moe" in by_schema[ep8].reason
    assert "no ahead-of-time command" in by_schema[ep2].reason

    plans, profile = planned(tmp_path, paths[:1], timed=False)
    tasks, outcomes = _aot.bench_tasks(Compiler(MI355X), plans, profile)
    assert tasks == []
    assert [(outcome.key, outcome.status) for outcome in outcomes] == [(ep8, "fallback")]


def aot_argv(experts_per_rank):
    return [
        sys.executable, "-m", "aiter.aot.flydsl.mega_moe", "--world-size", "8",
        "--experts-per-rank", str(experts_per_rank), "--topk", "6", "--model-dim", "7168", "--inter-dim", "384",
        "--swiglu-limit", "10.0", "--mtpr", "8192", "--quant", "a8w4",
    ]  # fmt: skip


def test_only_the_aiter_modules_of_the_baselines_a_bench_times_against_are_built_first(
    tmp_path, any_toolchain
):
    # In aiter's dry run a C++ op answers with its fake and builds nothing: the modules a Baseline reaches on the
    # GPU are the ones it declares. A bf16 gemm's Baseline needs none of the 8-bit gemms' modules; untimed, none.
    from aklr.plugins.aiter.provider.gemm.baseline import GemmBaseline

    path = toy_gemm(tmp_path / "timed", "toy", "def run(**_):\n    pass\n")
    plans, profile = planned(tmp_path / "timed", [path])
    tasks, _ = _aot.bench_tasks(Compiler(MI355X), plans, profile)
    modules = [task.key for task in tasks if task.backend == "aiter"]
    assert modules == list(GemmBaseline.aiter_modules)
    assert "module_gemm_a8w8" not in modules
    assert [task.backend for task in sorted(tasks, key=lambda t: t.cost, reverse=True)][: len(modules)] == [
        "aiter"
    ] * len(modules)
    assert [task.backend for task in tasks if task.backend in ("runtime", "flydsl")] == [
        "runtime",
        "flydsl",
    ]

    path = toy_gemm(tmp_path / "untimed", "toy", "def run(**_):\n    pass\n")
    plans, profile = planned(tmp_path / "untimed", [path], timed=False)
    tasks, outcomes = _aot.bench_tasks(Compiler(MI355X), plans, profile)
    assert [task.backend for task in tasks] == ["runtime"]
    assert [(o.backend, o.role, o.status) for o in outcomes] == [("triton", "candidate", "fallback")]


def test_every_aiter_module_a_baseline_declares_is_in_the_installed_aiters_build_config():
    from aklr.core.contract.registry import ContractRegistry

    spec = importlib.util.find_spec("aiter")
    if spec is None:
        pytest.skip("aiter is not installed")
    config = Path(spec.submodule_search_locations[0], "jit", "optCompilerConfig.json")
    built = json.loads(config.read_text())
    declared = {
        type(contract.baseline).__qualname__: [
            *contract.baseline.aot_modules(contract, 1),
            *contract.baseline.aot_modules(contract, 8),
        ]
        for contract in ContractRegistry.default().contracts()
    }
    assert "module_gemm_a8w8_bpreshuffle_cktile" in declared["GemmA8w8Baseline"]
    assert "module_moe_asm" in declared["MegaMoeBaseline"]
    assert {name: [m for m in modules if m not in built] for name, modules in declared.items()} == {
        name: [] for name in declared
    }


def test_a_scope_without_schemas_compiles_nothing_without_loading_any_op_or_aiter(tmp_path):
    (tmp_path / "aklr/plugins").mkdir(parents=True)
    code = (
        "import json, sys\n"
        "sys.modules['aklr.plugins.aiter'] = None\n"
        "from aklr.core.platform.device import DeviceTarget\n"
        "from aklr.core.validation import BenchValidator, ValidationScope\n"
        "scope = ValidationScope.of_working_tree(None, None)\n"
        "stats = BenchValidator(()).precompile(scope, DeviceTarget.from_names('gfx950', 'MI355X'))\n"
        "print(json.dumps([stats['schema_paths'], stats['outcomes'], 'aiter' in sys.modules]))\n"
    )
    committed(tmp_path)
    run = subprocess.run(
        [sys.executable, "-c", code],
        env=os.environ | {"PYTHONPATH": str(REPOSITORY), "GPU_ARCHS": "gfx950"},
        cwd=tmp_path, capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert run.returncode == 0, run.stdout[-1500:] + run.stderr[-1500:]
    assert json.loads(run.stdout.splitlines()[-1]) == [[], [], False]


@pytest.mark.parametrize(
    ("gpu_archs", "target", "message"),
    [
        ("gfx942", MI355X, "GPU_ARCHS is gfx942, not gfx950"),
        ("gfx950", DeviceTarget.from_names("gfx950", "MI300X"), "no ahead-of-time compile for gfx950/MI300X"),
        ("gfx942", DeviceTarget.from_names("gfx942", "MI300X"), "no ahead-of-time compile for gfx942/MI300X"),
    ],
    ids=["GPU_ARCHS of another arch", "another hardware", "another target"],
)
def test_a_target_the_cpu_cannot_compile_for_is_refused(tmp_path, monkeypatch, gpu_archs, target, message):
    from aklr.core.validation import BenchValidator

    monkeypatch.setenv("GPU_ARCHS", gpu_archs)
    scope = scope_of(tmp_path, [])
    with pytest.raises(ValueError, match=message):
        BenchValidator(()).precompile(scope, target)


needs_the_dry_run = pytest.mark.skipif(
    any(importlib.util.find_spec(name) is None for name in ("aiter", "flydsl", "triton")),
    reason="the replay needs aiter's FlyDSL dry run, flydsl and triton",
)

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


@needs_the_dry_run
def test_a_triton_candidate_falls_back_to_static_triton_while_runtime_helpers_compile_triton(
    tmp_path, caches
):
    path = toy_gemm(tmp_path, "toy", TRITON_LAUNCH)
    stats, outcomes = precompiled(scope_of(tmp_path, [path]), caches, timed=False, workers=2)
    replay = outcomes[str(path.relative_to(tmp_path))]
    assert (replay["backend"], replay["role"], replay["status"]) == ("triton", "candidate", "fallback"), (
        replay
    )
    assert outcomes["runtime helpers"]["status"] == "compiled", outcomes["runtime helpers"]
    assert list(caches["triton"].rglob("_flush_l2_cache_kernel.hsaco"))
    assert stats["statuses"]["failed"] == 0, [o for o in stats["outcomes"] if o["status"] == "failed"]
    assert stats["by_role"]["candidate"]["fallback"] == 1


FLYDSL_STAGES = """
import flydsl.compiler as flyc
import flydsl.expr as fx

STREAM = fx.Stream(None)


@flyc.kernel
def nothing(n: fx.Int32):
    pass


@flyc.jit
def launch(n: fx.Int32, stream: fx.Stream = STREAM):
    nothing(n).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)


def run(*, a, b, out, **_):
    launch(out.shape[0] + 1)
"""


@needs_the_dry_run
def test_a_flydsl_candidate_compiles_into_flydsls_cache_and_distinguishes_candidate_role(tmp_path, caches):
    path = toy_gemm(tmp_path, "toy", FLYDSL_STAGES, "flydsl")
    stats, outcomes = precompiled(scope_of(tmp_path, [path]), caches, timed=False, workers=1)
    replay = outcomes[str(path.relative_to(tmp_path))]
    assert (replay["backend"], replay["role"], replay["status"], replay["fallbacks"]) == (
        "flydsl",
        "candidate",
        "verified",
        (),
    ), replay
    assert len(list(caches["flydsl-runtime"].rglob("*.pkl"))) == 1
    assert stats["by_backend"]["flydsl"]["verified"] == 1
    assert stats["by_role"]["candidate"]["verified"] == 1

    _, outcomes = precompiled(scope_of(tmp_path, [path]), caches, timed=False, workers=1)
    again = outcomes[str(path.relative_to(tmp_path))]
    assert (again["status"], again["written"]) == ("verified", 0), again


@needs_the_dry_run
def test_an_opponent_that_kills_the_worker_fails_its_schema_alone(tmp_path, caches):
    from aklr.core.validation.validators.bench._plan._opponent import IncumbentOpponent

    path = toy_gemm(tmp_path, "counting", FLYDSL_STAGES, "flydsl")
    other = toy_gemm(tmp_path, "other", FLYDSL_STAGES, "flydsl")
    toy_gemm(tmp_path, "aborting", "import os\n\n\ndef run(**_):\n    os.abort()\n", "flydsl")
    incumbent_path = tmp_path / "aklr/plugins/aiter/provider/gemm/impls/flydsl/aborting/0000000000000000.json"
    plans, profile = planned(tmp_path, [path, other, incumbent_path])
    plan, other_plan, incumbent_plan = plans
    opponent = IncumbentOpponent("toy", "aborting", incumbent_plan.schema, None)
    aborting = dataclasses.replace(
        plan, workloads=tuple(dataclasses.replace(w, opponent=opponent) for w in plan.workloads)
    )
    tasks, _ = _aot.bench_tasks(Compiler(MI355X), [aborting, other_plan], profile)
    tasks = [task for task in tasks if task.backend == "flydsl"]
    results = Compiler(MI355X).compile_batch(tasks, workers=2)
    outcomes = {outcome.key: outcome for outcome in results}
    killed = outcomes[f"{path.relative_to(tmp_path)} [incumbent aborting]"]
    assert outcomes[str(path.relative_to(tmp_path))].status == "verified"
    assert killed.status == "failed" and "exit -6" in killed.reason, killed
    assert outcomes[str(other.relative_to(tmp_path))].status == "verified"


@needs_the_dry_run
def test_a_budget_spent_before_any_start_leaves_every_task_not_started(tmp_path, caches):
    path = toy_gemm(tmp_path, "toy", FLYDSL_STAGES, "flydsl")
    hip = hip_gemm(tmp_path, "hip")
    stats, outcomes = precompiled(scope_of(tmp_path, [path, hip]), caches, budget_secs=0)
    started = {key: o["status"] for key, o in outcomes.items() if o["status"] != "not_started"}
    assert started == {}
    assert {o["backend"] for o in outcomes.values()} >= {"flydsl", "aiter", "hip", "runtime"}
    assert not list(caches["triton"].rglob("*.hsaco"))
    assert stats["statuses"]["not_started"] == len(outcomes)


def test_hip_candidates_of_one_package_are_compiled_once_on_the_cpu_for_the_planned_arch(tmp_path, caches):
    # The replay cannot build a HIP Candidate: the runtime's HipBuilder builds for the GPU it runs on. The library is
    # compiled beside the replays, where the GPU bench's HipBuilder only loads it.
    from aklr.core.jit import hip_extension

    if not hip_extension.is_available():
        pytest.skip("the build needs a ROCm torch, hipcc and ninja")
    paths = [hip_gemm(tmp_path, "one"), hip_gemm(tmp_path, "two")]
    plans, profile = planned(tmp_path, paths, timed=False)
    tasks, _ = _aot.bench_tasks(Compiler(MI355X), plans, profile)
    hip = [task for task in tasks if task.backend == "hip"]
    assert [task.covers for task in hip] == [tuple(sorted(str(path.relative_to(tmp_path)) for path in paths))]
    results = Compiler(MI355X).compile_batch(hip, workers=1)
    (outcome,) = [outcome for outcome in results if outcome.backend == "hip"]
    assert outcome.status == "compiled" and outcome.written >= 1, outcome
    package = outcome.key
    (library,) = (caches["aklr-kernels"] / "hip" / package).glob(f"*/{package}.so")
    assert "--offload-arch=gfx950" in (library.parent / "build.ninja").read_text()
    results = Compiler(MI355X).compile_batch(hip, workers=1)
    (again,) = [outcome for outcome in results if outcome.backend == "hip"]
    assert (again.status, again.reused) == ("cached", 1), again


AOT_FINGERPRINT = """
import sys
from aklr.core.aot import Compiler
from aklr.core.platform.device import DeviceTarget

if sys.argv[1] == "replay":
    with Compiler(DeviceTarget.from_names("gfx950", "MI355X")).compile_context():
        from aiter.ops.flydsl import aot_cache

        print(aot_cache.fingerprint())
else:
    from aiter.ops.flydsl import aot_cache

    print(aot_cache.fingerprint())
"""

REPLAY_ENV = (
    "import json; from aiter.aot.flydsl.common import replay_env; print(json.dumps(replay_env('gfx950')))"
)


@needs_the_dry_run
def test_the_replay_files_aiters_flydsl_kernels_where_the_gpu_bench_looks_them_up(tmp_path, monkeypatch):
    aiter = importlib.util.find_spec("aiter")
    if not any(
        Path(root, "ops", "flydsl", "aot_cache.py").is_file() for root in aiter.submodule_search_locations
    ):
        pytest.skip("this aiter files no FlyDSL kernels ahead of time")
    monkeypatch.setenv("PYTHONPATH", str(REPOSITORY))
    monkeypatch.setenv("FLYDSL_AUTOTUNE_CACHE_DIR", str(tmp_path / "cache" / "flydsl-autotune"))
    found = subprocess.run([sys.executable, "-c", REPLAY_ENV], capture_output=True, text=True, check=True)
    environment = json.loads(found.stdout.splitlines()[-1])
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


def test_the_precompile_stats_say_what_each_task_did(tmp_path, caches, monkeypatch, any_toolchain):
    calls = []

    def compile_batch(self, tasks, **options):
        from aklr.core.aot import CompileResult

        calls.append(([task.key for task in tasks], options))
        return tuple(
            CompileResult(task.key, task.backend, "compiled", role=task.role, covers=task.covers)
            for task in tasks
        )

    monkeypatch.setattr(Compiler, "compile_batch", compile_batch)
    path = toy_gemm(tmp_path, "toy", "def run(**_):\n    pass\n", "flydsl")
    stats, outcomes = precompiled(scope_of(tmp_path, [path]), caches, timed=False, workers=3, budget_secs=60)
    ((keys, options),) = calls
    assert options == {"workers": 3, "timeout_secs": 1800.0, "budget_secs": 60}
    assert keys == ["runtime helpers", str(path.relative_to(tmp_path))]
    assert stats["schema_paths"] == [str(path.relative_to(tmp_path))]
    assert (stats["timed"], stats["num_trials"], stats["workers"]) == (False, 3, 3)
    assert stats["target"] == {"arch": "gfx950", "hardware": "MI355X", "cu_num": 256}
    assert stats["statuses"]["compiled"] == 2 and set(outcomes) == set(keys)
    assert stats["by_backend"]["flydsl"]["compiled"] == 1
    assert stats["by_role"]["runtime"]["compiled"] == 1


def test_replay_plan_skips_building_candidate_when_only_replaying_baseline(
    tmp_path, monkeypatch, any_toolchain
):
    from contextlib import contextmanager
    from dataclasses import replace
    from unittest.mock import MagicMock

    from aklr.core.validation.validators.bench._aot import replay_plan
    from aklr.core.validation.validators.bench._measure._built_kernel import BuiltKernel
    from aklr.core.validation.validators.bench._measure._op_bench import OpBench
    from aklr.core.validation.validators.bench._measure._profile import MeasurementProfile
    from aklr.core.validation.validators.bench._plan._opponent import BaselineOpponent
    from aklr.core.validation.validators.bench._plan._plan import SchemaPlan
    from aklr.core.validation.validators.bench.validator import BenchValidator

    path = toy_gemm(tmp_path, "toy", "def run(**_):\n    pass\n", "triton")
    plan = BenchValidator((), timed=False).plan(scope_of(tmp_path, [path]), MI355X)[0]
    schema = plan.schema
    workload = replace(plan.workloads[0], opponent=BaselineOpponent(baseline="toy"))
    plan = SchemaPlan(path="toy.json", schema=schema, workloads=(workload,))
    built_calls = []
    baseline_calls = []

    def fail_build(*args, **kwargs):
        built_calls.append(args)
        raise RuntimeError("HSACO/HIP candidate cannot load on CPU")

    @contextmanager
    def fake_context(self):
        yield {("mgr", "k1")}

    class FakeBench(OpBench):
        @classmethod
        def setup(cls, _schema):
            pass

        def sampler(self, _workload):
            s = MagicMock()
            s.calls = []
            s.sizes_of.return_value = schema.workloads[0].axes
            s.draw_meta.return_value = {"x": 1}
            return s

    monkeypatch.setattr(BuiltKernel, "build", classmethod(fail_build))
    monkeypatch.setattr(OpBench, "for_op", staticmethod(lambda _op: FakeBench))
    monkeypatch.setattr(Compiler, "compile_context", fake_context)
    monkeypatch.setattr(
        BaselineOpponent,
        "bind",
        lambda self, bench, inputs, key, sizes=None: (
            lambda: baseline_calls.append(bench.candidate.schema.name)
        ),
    )
    result = replay_plan(plan, MeasurementProfile(), "baseline", Compiler(MI355X))
    assert built_calls == []
    assert baseline_calls == [schema.name]
    assert result.role == "baseline" and result.status == "requested"


def test_bench_tasks_isolates_candidate_and_baseline_replays_into_separate_tasks(tmp_path, any_toolchain):
    from dataclasses import replace

    from aklr.core.validation.validators.bench._aot import bench_tasks
    from aklr.core.validation.validators.bench._measure._profile import MeasurementProfile
    from aklr.core.validation.validators.bench._plan._opponent import BaselineOpponent
    from aklr.core.validation.validators.bench._plan._plan import SchemaPlan
    from aklr.core.validation.validators.bench.validator import BenchValidator

    path = toy_gemm(tmp_path, "toy", "def run(**_):\n    pass\n", "flydsl")
    plan = BenchValidator((), timed=False).plan(scope_of(tmp_path, [path]), MI355X)[0]
    workload = replace(plan.workloads[0], opponent=BaselineOpponent(baseline="toy"))
    plan = SchemaPlan(path="toy.json", schema=plan.schema, workloads=(workload,))
    tasks, _ = bench_tasks(Compiler(MI355X), [plan], MeasurementProfile())
    flydsl_tasks = [(task.key, task.role) for task in tasks if task.backend == "flydsl"]
    assert ("toy.json", "candidate") in flydsl_tasks
    assert ("toy.json [baseline]", "baseline") in flydsl_tasks


def test_mla_decode_baselines_declare_module_mla_metadata():
    from aklr.plugins.aiter.provider.mla.baseline import MlaDecodeFwdBaseline, MlaDecodeFwdCprrBaseline

    assert "module_mla_metadata" in MlaDecodeFwdBaseline.aiter_modules
    assert "module_mla_metadata" in MlaDecodeFwdCprrBaseline.aiter_modules
    assert MlaDecodeFwdBaseline.aot_replay_unavailable
    assert MlaDecodeFwdCprrBaseline.aot_replay_unavailable


def test_each_incumbent_gets_its_own_workloads(tmp_path, any_toolchain):
    from aklr.core.validation.validators.bench._plan._opponent import IncumbentOpponent

    paths = [toy_gemm(tmp_path, name, FLYDSL_STAGES, "flydsl") for name in ("own", "a", "b")]
    (own, a, b), profile = planned(tmp_path, paths)
    workloads = tuple(
        dataclasses.replace(own.workloads[0], opponent=IncumbentOpponent("toy", plan.path, plan.schema, None))
        for plan in (a, b)
    )
    tasks, _ = _aot.bench_tasks(Compiler(MI355X), [dataclasses.replace(own, workloads=workloads)], profile)
    incumbents = [task for task in tasks if task.role == "incumbent"]
    assert len({task.key for task in incumbents}) == 2
    assert [task.cost for task in incumbents] == [1, 1]
