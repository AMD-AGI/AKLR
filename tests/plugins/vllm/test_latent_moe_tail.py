# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's latent-MoE tail on vLLM (ROCmLatentMoERunner._shard_up_proj_tail) to AKLR's kimi_k3_latent_moe_tail: what
its contract states, what the route takes and hands over, and which calls go back to vLLM. Then the layer's front
(KimiMoE.forward's gate, router and latent projection) to kimi_k3_latent_moe_front.

The route keeps, for the process, the dispatcher's verdict by rows and norm epsilon, the group set up by serving
kernel, and each row bucket's first-call check. Every runner here has an epsilon of its own and every op a kernel
package of its own, and vLLM's tail always agrees with the op, so that no test meets what another left."""

import inspect
import itertools
import sys
import types
from types import SimpleNamespace

import pytest
import torch

import aklr.plugins.vllm as plugin
from aklr.core.contract.fastkey import FastKeyCodec, FastKeyFnGenerator
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.kimi_k3 import prefill_ar
from aklr.plugins.vllm.models.kimi_k3.latent_moe import api, failstop
from aklr.plugins.vllm.models.kimi_k3.latent_moe.contract import KIMI_K3_LATENT_MOE_TAIL
from aklr.plugins.vllm.models.kimi_k3.latent_moe_front import api as front_api
from aklr.plugins.vllm.models.kimi_k3.latent_moe_front.contract import KIMI_K3_LATENT_MOE_FRONT
from tests.op_case import OpCase

CALLEE = "vllm.models.kimi_k3.amd.latent_moe_runner.ROCmLatentMoERunner._shard_up_proj_tail"
(TAIL,) = (declared.route for declared in hook.routes() if declared.callee == CALLEE)

TP, HIDDEN, LATENT = 8, 7168, 3584
BF16 = torch.bfloat16
SERIAL = itertools.count(1)


def test_the_contract_states_vllms_write_into_the_shared_partial():
    """vLLM's tail adds the up-projection into its shared output in place; the op says so, so that vLLM's tail is
    its baseline as vLLM calls it."""
    assert KIMI_K3_LATENT_MOE_TAIL.mutable_inputs == ("shared",)


def test_the_contract_states_the_ops_rows():
    """The tail has no row limit of its own: vLLM runs it on every step, a prefill chunk's thousands of tokens too."""
    rows = KIMI_K3_LATENT_MOE_TAIL.axes["n_tokens"]
    assert rows.lo == 1 and rows.hi >= 8192


class Op:
    """The op as the route sees it: its calls, what its dispatcher answers, its out; served by a kernel in a package
    of its own."""

    def __init__(self, reason=None):
        self.calls, self.asked, self.reason = [], [], reason
        self.package = f"tests_latent_moe_tail_kernel_{next(SERIAL)}"

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return torch.ones(args[0].shape[0], HIDDEN)

    def serving(self, *args, **kwargs):
        """The kernel that serves the call (aklr's Python builders' metadata), else the reason."""
        self.asked.append((args, kwargs))
        if self.reason is not None:
            return self.reason
        return SimpleNamespace(misc={"module_name": f"{self.package}.kernel"})


class KeyedOp(Op):
    """The op as its dispatcher answers on one rank: the contract's own fast key reads each call."""

    def __init__(self):
        super().__init__()
        self.key = FastKeyFnGenerator(FastKeyCodec.from_contract(KIMI_K3_LATENT_MOE_TAIL), None).generate()

    def serving(self, *args, **kwargs):
        call = dict(zip(("routed", "shared", "up_weight", "norm_weight"), args, strict=True)) | kwargs
        if self.key(call | {"out_dtype": None, "out": None}) is None:
            self.asked.append((args, kwargs))
            return FallbackReason.OUT_OF_CONTRACT
        return super().serving(*args, **kwargs)


@pytest.fixture
def vllm_tp(monkeypatch):
    """vLLM's TP group as the route reads it: TP 8, this rank's index settable, one pipeline stage; its executor's
    timeout on a step (``step_seconds``, vLLM's default); no graph is being captured; vLLM's TP all-reduce
    reducing what every rank gives it (rank 0's ones, the others' zeros: ones); vLLM's own tail, which the first
    call of a row bucket is checked against, agreeing with the op; and no step watch registered."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    tp = SimpleNamespace(rank_in_group=0, world_size=TP, cpu_group=None, stages=1, step_seconds=300)
    envs = types.ModuleType("vllm.envs")

    def setting(name):
        if name == "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS":
            return tp.step_seconds
        raise AttributeError(name)

    envs.__getattr__ = setting
    vllm = types.ModuleType("vllm")
    vllm.envs = envs
    distributed = types.ModuleType("vllm.distributed")
    distributed.get_tp_group = lambda: tp
    distributed.get_pp_group = lambda: SimpleNamespace(world_size=tp.stages)
    distributed.get_tensor_model_parallel_rank = lambda: tp.rank_in_group
    distributed.get_tensor_model_parallel_world_size = lambda: tp.world_size
    distributed.tensor_model_parallel_all_reduce = torch.ones_like
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.envs", envs)
    monkeypatch.setitem(sys.modules, "vllm.distributed", distributed)
    vllms_tail = lambda self, fused_output, shared_output, trunc_size: torch.ones(
        fused_output.shape[0], HIDDEN
    )  # noqa: E731
    monkeypatch.setattr(api, "original", lambda route: vllms_tail)
    monkeypatch.setattr(plugin, "AFTER_STEP", [])
    return tp


@pytest.fixture
def op(monkeypatch, vllm_tp):
    """The op, the setups its kernel's runtime was asked for (``setups``) and the groups they made (``groups``)."""
    fake = Op()
    fake.setups, fake.groups = [], []

    def setup(cpu_group, rank, world, device):
        fake.setups.append((rank, world, device))
        # a group state as the route reads it: its CPU group, its waits' timeout as the runtime makes it (10 s), and
        # what the fail-stop's watch copies its word with
        group = SimpleNamespace(
            cpu_group=cpu_group, wait_seconds=10, hip=None, failed_word=0, peer_table=torch.zeros(1)
        )
        fake.groups.append(group)
        return group

    runtime = types.ModuleType(f"{fake.package}.runtime")
    runtime.setup = setup
    monkeypatch.setitem(sys.modules, runtime.__name__, runtime)
    monkeypatch.setattr(api, "kimi_k3_latent_moe_tail", fake)
    return fake


def runner(preshard=True, rank=0, reduced=False, final_reduce=None, **others):
    """ROCmLatentMoERunner as the route reads it: the norm (its epsilon this runner's own), the up-projection (this
    rank's rows, or all), its final reduce of the shared output, and what ``others`` of vLLM's the test sets on it."""
    gen = torch.Generator().manual_seed(rank)
    rows = HIDDEN // TP if preshard else HIDDEN
    transform = SimpleNamespace(
        norm=SimpleNamespace(
            weight=torch.randn(LATENT, generator=gen).to(BF16), variance_epsilon=1e-5 + 1e-9 * next(SERIAL)
        ),
        up_proj=SimpleNamespace(weight=torch.randn(rows, LATENT, generator=gen).to(BF16)),
        row_sharded=preshard,
    )
    return SimpleNamespace(
        routed_output_transform=transform,
        _up_proj_preshard=preshard,
        _up_proj_shard_size=HIDDEN // TP,
        _fused_output_is_reduced=reduced,
        _maybe_reduce_final_output=final_reduce,
        **others,
    )


def image(monkeypatch, defers_final=False, quantized=False, token_group=False, min_rows=0):
    """What vLLM's Kimi-K3.1 image sets on the runner beyond vLLM's own, as the route reads it (api.image_tail)."""
    tail = api.ImageTail(
        defers_final_all_reduce=defers_final,
        quantized_routed_input=quantized,
        token_group=token_group,
        min_sharded_tokens=min_rows,
    )
    monkeypatch.setattr(api, "image_tail", lambda run: tail)


def deferring(monkeypatch, min_rows=4, quantized=True, has_token_group=True):
    """The runner as vLLM's Kimi-K3.1-Pro image sets it up at TP8 DCP8: a quantized routed input resolved, and a
    routed down-projection that shards the tokens of at least ``min_sharded_tokens`` rows over the DCP group (8192
    in vLLM; lowered here to rows the kernel takes, so that only the route's own condition can decline them)."""
    image(monkeypatch, quantized=quantized, token_group=has_token_group, min_rows=min_rows)
    return runner()


def outputs(n, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(n, LATENT, generator=gen).to(BF16), torch.randn(n, HIDDEN, generator=gen).to(BF16)


def test_the_route_takes_vllms_parameters():
    assert list(inspect.signature(TAIL).parameters) == ["self", "fused_output", "shared_output", "trunc_size"]


def changed(case, monkeypatch=None):
    run, (fused, shared), trunc = runner(), outputs(4), None
    if case == "padded":
        trunc = HIDDEN - 256
    elif case == "reduced":
        run = runner(reduced=True)
    elif case == "no_norm":
        run.routed_output_transform.norm = None
    elif case == "final_all_reduce_skipped":
        run.moe_config = SimpleNamespace(skip_final_all_reduce=True)
    elif case == "final_all_reduce_deferred":
        run = runner()
        image(monkeypatch, defers_final=True)
    elif case == "projection_deferred":
        run = deferring(monkeypatch)
    elif case == "rows_0":
        fused, shared = outputs(0)
    elif case == "fp16":
        fused = fused.half()
    elif case == "strided":
        fused = torch.randn(LATENT, 4).to(BF16).T
    elif case == "shared_width":
        shared = shared[:, : HIDDEN // 2].contiguous()
    elif case == "norm_fp32":
        run.routed_output_transform.norm.weight = run.routed_output_transform.norm.weight.float()
    return run, fused, shared, trunc


@pytest.mark.parametrize(
    "case",
    [
        "padded",
        "reduced",
        "no_norm",
        "final_all_reduce_skipped",
        "final_all_reduce_deferred",
        "projection_deferred",
    ],
)
def test_what_no_contract_states_goes_back_to_vllm_untouched(op, monkeypatch, case):
    """vLLM's tail computing something else than the op (padded columns stripped, a routed output reduced already,
    no latent norm, the final all-reduce left to the caller, or deferred to the next layer's as vLLM's Kimi-K3.1
    image does under amd_kernels' fused all-reduce, or a routed input projected inside the experts' prepare, whose
    output that image cuts to the hidden width): declined before the dispatcher is asked, the group set up or the
    op run."""
    run, fused, shared, trunc = changed(case, monkeypatch)
    assert TAIL(run, fused, shared, trunc) is FallbackReason.OUT_OF_CONTRACT
    assert op.asked == [] and op.calls == [] and op.setups == []


@pytest.mark.parametrize("case", ["fp16", "strided", "shared_width", "norm_fp32"])
def test_operands_the_contract_does_not_state_are_its_dispatchers_to_decline(vllm_tp, monkeypatch, case):
    """Dtypes, shapes and layouts are the op's to judge: the route hands the call over, and the contract's fast key
    declines it (no launch)."""
    keyed = KeyedOp()
    monkeypatch.setattr(api, "kimi_k3_latent_moe_tail", keyed)
    run, fused, shared, trunc = changed(case)
    assert TAIL(run, fused, shared, trunc) is FallbackReason.OUT_OF_CONTRACT
    assert len(keyed.asked) == 1 and keyed.calls == []


@pytest.mark.parametrize(
    "setup",
    [{"min_rows": 5}, {"quantized": False}, {"has_token_group": False}],
    ids=["fewer_rows_than_the_projection_shards", "a_bf16_or_unresolved_routed_input", "no_token_group"],
)
def test_a_call_that_cannot_have_deferred_the_projection_reaches_the_dispatcher(op, monkeypatch, setup):
    """The Kimi-K3.1 image defers the projection from ``min_sharded_tokens`` rows of a quantized routed input with a
    token group alone: its decode steps, far under that, are the op's to serve."""
    op.reason = FallbackReason.NOT_QUALIFIED
    assert TAIL(deferring(monkeypatch, **setup), *outputs(4), HIDDEN) is FallbackReason.NOT_QUALIFIED
    assert len(op.asked) == 1 and op.calls == [] and op.setups == []


def test_a_call_without_rows_goes_back_to_vllm(op):
    run, fused, shared, trunc = changed("rows_0")
    assert TAIL(run, fused, shared, trunc) is FallbackReason.NO_WORKLOAD
    assert op.asked == [] and op.calls == [] and op.setups == []


@pytest.mark.parametrize("trunc", [None, HIDDEN])
def test_an_unpadded_hidden_dim_reaches_the_dispatcher(op, trunc):
    """vLLM 0.34.0 passes the shared experts' width, HIDDEN, as the tail's trunc_size whenever the latent MoE has
    shared experts, padded or not: keeping states[..., :HIDDEN] strips nothing, so the call is the op's to serve."""
    op.reason = FallbackReason.NOT_QUALIFIED
    assert TAIL(runner(), *outputs(8), trunc) is FallbackReason.NOT_QUALIFIED
    assert len(op.asked) == 1 and op.calls == [] and op.setups == []


class UpProj:
    """kimi_k3_latent_up_proj as the route sees it: what its dispatcher answers, its calls."""

    def __init__(self, reason=None):
        self.calls, self.asked, self.reason = [], [], reason

    def serving(self, *args, **kwargs):
        self.asked.append((args, kwargs))
        return self.reason if self.reason is not None else SimpleNamespace(misc={})

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return torch.empty(0)


@pytest.mark.parametrize("n", [15, 129, 1000])
def test_rows_past_the_kernels_go_to_the_up_projection_op_before_the_dispatcher(op, monkeypatch, n):
    """Rows the contract states that the committed schema, 14 rows at most, has no workload for: neither the tail
    op's dispatcher nor its group is asked; the norm and up-projection's op is, and where it declines vLLM's tail
    runs untouched."""
    up = UpProj(FallbackReason.NO_WORKLOAD)
    monkeypatch.setattr(api, "kimi_k3_latent_up_proj", up)
    assert TAIL(runner(), *outputs(n), None) is FallbackReason.NO_WORKLOAD
    assert op.asked == [] and op.calls == [] and op.setups == []
    assert len(up.asked) == 1 and up.calls == []


@pytest.mark.parametrize("rank", [0, 3])
def test_the_up_projection_op_runs_between_vllms_all_reduces(vllm_tp, op, monkeypatch, rank):
    """Where it serves: vLLM's first all-reduce makes the latent, the op takes it with this rank's columns of the
    shared output (a column slice, written in place) and this rank's rows of the up-projection, and vLLM's final
    reduce of the whole shared output is the tail's out."""
    vllm_tp.rank_in_group = rank
    up = UpProj()
    monkeypatch.setattr(api, "kimi_k3_latent_up_proj", up)
    reduced = []
    sys.modules["vllm.distributed"].tensor_model_parallel_all_reduce = lambda t: reduced.append(t) or t * 2

    def final_reduce(states, trunc, output_is_reduced):
        return "final", states, trunc, output_is_reduced

    run, (fused, shared) = runner(preshard=False, final_reduce=final_reduce), outputs(40)
    final, states, trunc, is_reduced = TAIL(run, fused, shared, None)
    assert final == "final" and states is shared and trunc is None and is_reduced is False
    assert len(reduced) == 1 and reduced[0] is fused and op.asked == [] and op.setups == []
    ((args, kwargs),) = up.calls
    latent, norm_weight, up_weight, columns = args
    assert torch.equal(latent, fused * 2) and norm_weight is run.routed_output_transform.norm.weight
    cols = slice(rank * (HIDDEN // TP), (rank + 1) * (HIDDEN // TP))
    assert torch.equal(up_weight, run.routed_output_transform.up_proj.weight[cols])
    assert columns.data_ptr() == shared[:, cols].data_ptr() and columns.stride() == (HIDDEN, 1)
    assert kwargs == {"eps": run.routed_output_transform.norm.variance_epsilon, "storage": "strided_rows"}


class Norm:
    """The latent RMSNorm as vLLM's own tail calls it: three times its input here."""

    def __init__(self, weight, eps):
        self.weight, self.variance_epsilon = weight, eps

    def __call__(self, x):
        return x * 3


@pytest.mark.parametrize(
    ("served", "sequence_parallel"),
    [(False, False), (True, False), (False, True)],
    ids=["up_projection_declines", "up_projection_serves", "sequence_parallel"],
)
def test_a_prefills_all_reduces_go_through_the_codec_entry(
    vllm_tp, op, monkeypatch, served, sequence_parallel
):
    """A tail whose all-reduces reach prefill_ar.MIN_BYTES (here 40 rows): the latent's and the whole shared
    output's go through the codec entry, vLLM's own all-reduce and final reduce not called; between them the norm
    and up-projection are the op's where it serves, else vLLM's own norm and GEMM into this rank's columns. Under
    vLLM's sequence parallelism, where vLLM's final reduce reduces nothing, that one stays vLLM's."""
    monkeypatch.setattr(prefill_ar, "MIN_BYTES", 40 * LATENT * 2)
    up = UpProj(None if served else FallbackReason.NO_WORKLOAD)
    monkeypatch.setattr(api, "kimi_k3_latent_up_proj", up)
    entry = []
    monkeypatch.setattr(prefill_ar, "all_reduce", lambda t, site: entry.append((site, t)) or t * 2)

    def vllms_all_reduce(t):
        raise AssertionError("vLLM's all-reduce")

    sys.modules["vllm.distributed"].tensor_model_parallel_all_reduce = vllms_all_reduce

    def final_reduce(states, trunc, output_is_reduced):
        return "final", states, trunc, output_is_reduced

    run, (fused, shared) = runner(final_reduce=final_reduce), outputs(40)
    run.moe_config = SimpleNamespace(is_sequence_parallel=sequence_parallel)
    norm = run.routed_output_transform.norm
    run.routed_output_transform.norm = Norm(norm.weight, norm.variance_epsilon)
    cols = slice(0, HIDDEN // TP)
    expected = shared.clone()
    expected[:, cols] += (fused * 2 * 3) @ run.routed_output_transform.up_proj.weight.t()
    out = TAIL(run, fused, shared, None)
    assert [site for site, _ in entry] == (["latent"] if sequence_parallel else ["latent", "moe out"])
    assert entry[0][1] is fused and op.asked == [] and op.setups == []
    if sequence_parallel:
        assert out[0] == "final" and out[1] is shared
    else:
        assert entry[1][1] is shared and torch.equal(out, shared * 2)
    if served:
        ((args, _),) = up.calls
        assert torch.equal(args[0], fused * 2)
    else:
        assert up.calls == []
        torch.testing.assert_close(shared, expected, rtol=2**-7, atol=2**-5)


def shared_rows(width=HIDDEN, pitch=HIDDEN, n=40):
    """The routed partial and a shared output of ``width`` columns, its rows ``pitch`` apart, of ``n`` rows (no
    storage: only their shapes and strides are read)."""
    fused = torch.empty(n, LATENT, dtype=BF16, device="meta")
    return fused, torch.empty_strided((n, width), (pitch, 1), dtype=BF16, device="meta")


@pytest.mark.parametrize(
    ("rank", "width", "pitch"),
    [(0, HIDDEN // 2, HIDDEN), (TP - 1, HIDDEN // 2, HIDDEN), (0, HIDDEN, 2**26), (TP - 1, HIDDEN, 2**31)],
    ids=["narrow_rank0", "narrow_last_rank", "rows_past_32_bit_offsets", "pitch_past_int32"],
)
def test_shared_outputs_the_up_projection_cannot_take_go_back_on_every_rank_before_any_all_reduce(
    vllm_tp, op, monkeypatch, rank, width, pitch
):
    """Every rank reads the same shapes and pitch: a shared output narrower than the TP group's columns (the last
    rank's would be past its end), or whose rows the kernel's 32-bit offsets or int32 pitch cannot reach, goes back to
    vLLM on every rank before any rank takes its columns, reduces or asks the dispatcher."""
    vllm_tp.rank_in_group = rank
    up = UpProj()
    monkeypatch.setattr(api, "kimi_k3_latent_up_proj", up)
    reduced = []
    sys.modules["vllm.distributed"].tensor_model_parallel_all_reduce = lambda t: reduced.append(t) or t
    assert TAIL(runner(), *shared_rows(width, pitch), None) is FallbackReason.OUT_OF_CONTRACT
    assert reduced == [] and up.asked == [] and up.calls == [] and op.asked == []


def test_the_pitch_of_vllms_shared_output_reaches_the_up_projection_op(vllm_tp, op, monkeypatch):
    """vLLM's shared output, its rows hidden_size apart, at the most rows the op's kernel builds take (256)."""
    up = UpProj(FallbackReason.NO_WORKLOAD)
    monkeypatch.setattr(api, "kimi_k3_latent_up_proj", up)
    assert TAIL(runner(), *shared_rows(n=256), None) is FallbackReason.NO_WORKLOAD
    assert len(up.asked) == 1


def test_pipeline_stages_go_back_to_vllm(vllm_tp, op):
    """Only the last stage's step output leaves its workers, so a wait that gave up in an earlier stage would reach
    the scheduler unchecked: under pipeline parallelism vLLM keeps its tail."""
    vllm_tp.stages = 2
    run, fused, shared, trunc = changed(None)
    assert TAIL(run, fused, shared, trunc) is FallbackReason.OUT_OF_CONTRACT
    assert op.asked == [] and op.setups == []


def test_another_tp_size_is_the_dispatchers_to_judge(vllm_tp, op):
    """The op states TP 2 and 4 too: the call goes over with vLLM's TP size, and the dispatcher decides (a schema of
    that size, or not)."""
    vllm_tp.world_size = 4
    op.reason = FallbackReason.NO_WORKLOAD
    run, fused, shared, trunc = changed(None)
    assert TAIL(run, fused, shared, trunc) is FallbackReason.NO_WORKLOAD
    ((_, kwargs),) = op.asked
    assert kwargs["tp_size"] == 4 and op.setups == []


def test_a_call_the_dispatcher_declines_goes_back_before_the_setup(op):
    op.reason = FallbackReason.NOT_QUALIFIED
    run, (fused, shared) = runner(), outputs(10)
    for _ in range(2):  # the verdict is kept: asked once
        assert TAIL(run, fused, shared, None) is FallbackReason.NOT_QUALIFIED
    assert len(op.asked) == 1 and op.calls == [] and op.setups == []


def test_a_supported_call_hands_vllms_operands_over(op):
    """vLLM's own tensors, no copy: the routed and shared partials, this rank's up rows, the norm's weight and eps;
    the group set up once, over vLLM's TP group, and its fail-stop watched after every step."""
    run = runner()
    fused, shared = outputs(10)
    out = TAIL(run, fused, shared, None)
    assert out.shape == (10, HIDDEN)
    TAIL(run, *outputs(3), None)
    ((args, kwargs), _) = op.calls
    assert args[0] is fused and args[1] is shared
    assert args[2] is run.routed_output_transform.up_proj.weight
    assert args[3] is run.routed_output_transform.norm.weight
    assert kwargs == {"tp_size": TP, "eps": run.routed_output_transform.norm.variance_epsilon}
    assert op.setups == [(0, TP, fused.device)] and plugin.AFTER_STEP == [failstop.after_step]


def test_a_row_buckets_check_waits_for_an_eager_pass_vllms_all_reduce_reduces_on(vllm_tp, op):
    """Inside a graph capture's window vLLM runs each graph size once eagerly, and its custom all-reduce may return
    zeros there without reducing: that pass goes back to vLLM with the bucket unchecked, and the next eager call, on
    which the all-reduce reduces, is checked and served."""
    distributed = sys.modules["vllm.distributed"]
    distributed.tensor_model_parallel_all_reduce = torch.zeros_like
    run = runner()
    assert TAIL(run, *outputs(10), None) is FallbackReason.NOT_WARMED
    assert op.calls == []
    distributed.tensor_model_parallel_all_reduce = torch.ones_like
    assert TAIL(run, *outputs(10), None).shape == (10, HIDDEN)
    assert len(op.calls) == 1


@pytest.mark.parametrize("rank", [0, 3])
def test_every_rank_sends_both_all_reduce_probes_when_the_first_comes_back_unreduced(vllm_tp, op, rank):
    """A rank whose first probe comes back unreduced still all-reduces the second, as every other rank does, or the
    TP group would hang on it: rank 0 sends ones, the others zeros, a tensor like the routed partial and one like the
    shared output."""
    sent = []

    def all_reduce(probe):
        sent.append(probe.clone())
        return torch.zeros_like(probe) if len(sent) == 1 else torch.ones_like(probe)

    sys.modules["vllm.distributed"].tensor_model_parallel_all_reduce = all_reduce
    vllm_tp.rank_in_group = rank
    fused, shared = outputs(10)
    assert TAIL(runner(rank=rank), fused, shared, None) is FallbackReason.NOT_WARMED
    assert [probe.shape for probe in sent] == [fused.shape, shared.shape]
    assert all(bool((probe == (1 if rank == 0 else 0)).all()) for probe in sent)
    assert op.calls == []


def test_a_graph_capture_of_rows_no_eager_call_has_checked_keeps_vllms_tail(vllm_tp, op, monkeypatch):
    """The kernel is not captured unchecked: where the window's eager pass could not check it (vLLM's all-reduce did
    not reduce on it), the capture of those rows goes back to vLLM too."""
    sys.modules["vllm.distributed"].tensor_model_parallel_all_reduce = torch.zeros_like
    run = runner()
    assert TAIL(run, *outputs(10), None) is FallbackReason.NOT_WARMED
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert TAIL(run, *outputs(10), None) is FallbackReason.NOT_WARMED
    assert op.calls == []


@pytest.mark.parametrize(("step_seconds", "waits"), [(300, 300), (1200, 1200), (5, 10)])
def test_the_kernels_waits_last_as_long_as_vllm_lets_a_step_run(vllm_tp, op, step_seconds, waits):
    """A TP rank late to the layer delays vLLM's own tail, and stops the server only at vLLM's timeout on the step:
    the kernel's waits give up no sooner, and never sooner than its runtime's own timeout."""
    vllm_tp.step_seconds = step_seconds
    TAIL(runner(), *outputs(10), None)
    (group,) = op.groups
    assert group.wait_seconds == waits


@pytest.mark.parametrize("rank", [0, 3, 7])
def test_a_replicated_up_projection_hands_this_ranks_rows_over(vllm_tp, op, rank):
    vllm_tp.rank_in_group = rank
    run = runner(preshard=False)
    TAIL(run, *outputs(5), None)
    up = op.calls[0][0][2]
    shard = HIDDEN // TP
    assert up.shape == (shard, LATENT) and up.is_contiguous()
    assert up.data_ptr() == run.routed_output_transform.up_proj.weight[rank * shard].data_ptr()
    assert op.setups == [(rank, TP, up.device)]


def test_a_group_the_ranks_could_not_set_up_keeps_every_call_with_vllm(op, monkeypatch):
    asked = []
    failing = types.ModuleType(f"{op.package}.runtime")
    failing.setup = lambda *args: asked.append(args)  # None: the ranks agreed it cannot be set up
    monkeypatch.setitem(sys.modules, failing.__name__, failing)
    run = runner()
    for n in (10, 14):
        assert TAIL(run, *outputs(n), None) is FallbackReason.OUT_OF_CONTRACT
    assert op.calls == [] and len(asked) == 1 and plugin.AFTER_STEP == []


def test_the_handed_over_operands_are_a_point_of_the_contract(op):
    """The contract's own key reads the route's call as a Point of the committed schema's (no device check on the
    CPU)."""
    TAIL(runner(), *outputs(10), None)
    ((args, kwargs), *_) = op.calls
    codec = FastKeyCodec.from_contract(KIMI_K3_LATENT_MOE_TAIL)
    call = dict(zip(("routed", "shared", "up_weight", "norm_weight"), args, strict=True)) | kwargs
    call |= {"out_dtype": None, "out": None}
    assert FastKeyFnGenerator(codec, None).generate()(call) is not None


# Kimi-K3's latent-MoE front (KimiMoE.forward's gate, router and latent projection) to kimi_k3_latent_moe_front: the
# routes run the op where the layer starts and answer vLLM's own calls with its outputs; anything else is vLLM's.

FRONT_EXPERTS, FRONT_TOPK = 896, 16
FRONT_ROUTES = {
    declared.callee.rsplit(".", 2)[-2] + "." + declared.callee.rsplit(".", 1)[-1]: declared
    for declared in hook.routes()
    if declared.group == "kimi_k3.latent_moe_front"
}


class GroupedTopKRouter(SimpleNamespace):
    """vLLM's router, by its class's name."""


class UnquantizedLinearMethod(SimpleNamespace):
    """vLLM's unquantized linear method, by its class's name."""


def front_layer(**router_changes):
    """KimiMoE as the routes read it: its gate (bf16 weight, float32 logits, the correction bias), its runner (the
    latent projection, the router)."""
    gen = torch.Generator().manual_seed(7)
    bias = torch.nn.Parameter(torch.randn(FRONT_EXPERTS, generator=gen))
    gate = SimpleNamespace(
        weight=torch.nn.Parameter(torch.randn(FRONT_EXPERTS, HIDDEN, generator=gen).to(BF16)),
        e_score_correction_bias=bias,
        out_dtype=torch.float32,
        bias=None,
        is_unquantized=True,
        return_bias=True,
    )
    router = GroupedTopKRouter(
        top_k=FRONT_TOPK,
        scoring_func="sigmoid",
        renormalize=True,
        e_score_correction_bias=bias,
        num_expert_group=1,
        topk_group=1,
        num_fused_shared_experts=0,
        routed_scaling_factor=1.0,
        eplb_state=None,
    )
    vars(router).update(router_changes)
    transform = SimpleNamespace(
        weight=torch.nn.Parameter(torch.randn(LATENT, HIDDEN, generator=gen).to(BF16)),
        bias=None,
        quant_method=UnquantizedLinearMethod(),
    )
    runner = SimpleNamespace(router=router, routed_input_transform=transform)
    return SimpleNamespace(gate=gate, experts=runner, layer_idx=3)


# the package of the kernel the op's dispatcher serves the front with, as the routes see it
FRONT_PACKAGE = "aklr_test_front_kernel"


class FrontOp:
    """The op as the routes see it: its calls, and its outputs (or a reason); the rows of each call its dispatcher
    was asked about without a launch (``asked``)."""

    def __init__(self, reason=None):
        self.calls, self.reason, self.asked = [], reason, []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self.reason is not None:
            return self.reason
        return kwargs["logits"], args[4], args[5], kwargs["latent"]

    def serving(self, *args, **kwargs):
        self.asked.append(args[0].shape[0])
        if self.reason is not None:
            return self.reason
        return SimpleNamespace(misc={"module_name": f"{FRONT_PACKAGE}.kernel"})


@pytest.fixture
def front(monkeypatch, vllm_tp):
    """The op, and vLLM's own KimiMoE.forward, which asks the routes for the gate's logits, the latent rows and the
    top-k as vLLM's forward and runner do (``seen``); the serving kernel's runtime, whose state by device index
    (``states``) holds its waits' timeout as the runtime makes it (10 s)."""
    fake = FrontOp()
    monkeypatch.setattr(front_api, "kimi_k3_latent_moe_front", fake)
    fake.states = {}
    runtime = types.ModuleType(f"{FRONT_PACKAGE}.runtime")
    runtime.state = lambda index: fake.states.setdefault(index, SimpleNamespace(wait_seconds=10))
    monkeypatch.setitem(sys.modules, FRONT_PACKAGE, types.ModuleType(FRONT_PACKAGE))
    monkeypatch.setitem(sys.modules, runtime.__name__, runtime)
    seen = []

    def vllms_forward(moe, hidden_states):
        rows = hidden_states.view(-1, HIDDEN)
        logits, _ = FRONT_ROUTES["GateLinear.forward"].route(moe.gate, rows)
        latent, shared_input = FRONT_ROUTES["MoERunner.apply_routed_input_transform"].route(moe.experts, rows)
        topk = FRONT_ROUTES["FusedMoERouter.select_experts"].route(moe.experts.router, latent, logits, None)
        seen.append((logits, latent, shared_input, topk))
        return "vLLM's output"

    monkeypatch.setattr(front_api, "original", lambda route: vllms_forward)
    fake.seen = seen
    return fake


def test_the_front_routes_are_one_group_on_vllm_0_35_0():
    assert sorted(FRONT_ROUTES) == [
        "FusedMoERouter.select_experts",
        "GateLinear.forward",
        "KimiMoE.forward",
        "MoERunner.apply_routed_input_transform",
    ]
    assert {declared.versions for declared in FRONT_ROUTES.values()} == {("0.35.0",)}


def test_the_front_contract_returns_what_vllms_calls_return():
    assert list(KIMI_K3_LATENT_MOE_FRONT.outputs) == ["logits", "topk_weights", "topk_ids", "latent"]


def test_a_served_layer_hands_the_ops_outputs_to_vllms_calls(front):
    """The op on the layer's own tensors, then vLLM's forward, whose gate, projection and router get the op's
    outputs; the shared experts get the layer's rows."""
    moe, x = front_layer(), torch.randn(6, HIDDEN).to(BF16)
    assert FRONT_ROUTES["KimiMoE.forward"].route(moe, x) == "vLLM's output"
    ((args, kwargs),) = front.calls
    assert args[0] is x and args[1].data_ptr() == moe.gate.weight.data_ptr()
    assert args[3].data_ptr() == moe.experts.routed_input_transform.weight.data_ptr()
    assert kwargs["routed_scaling_factor"] == 1.0
    ((logits, latent, shared_input, topk),) = front.seen
    assert (
        logits is kwargs["logits"] and latent is kwargs["latent"] and shared_input.data_ptr() == x.data_ptr()
    )
    assert topk == (args[4], args[5]) and args[5].dtype == torch.int32 and args[5].shape == (6, FRONT_TOPK)


@pytest.mark.parametrize(
    "change",
    [
        {"scoring_func": "softmax"},
        {"renormalize": False},
        {"num_expert_group": 2},
        {"num_fused_shared_experts": 1},
        {"eplb_state": object()},
        {"e_score_correction_bias": None},
        {"masks_padding": True},
    ],
    ids=["softmax", "unnormalized", "groups", "fused_shared", "eplb", "no_bias", "masks_padding"],
)
def test_a_router_that_is_not_the_ops_keeps_the_layer_with_vllm(front, change):
    moe = front_layer(**change)
    assert (
        FRONT_ROUTES["KimiMoE.forward"].route(moe, torch.randn(6, HIDDEN).to(BF16))
        is FallbackReason.OUT_OF_CONTRACT
    )
    assert front.calls == []


@pytest.mark.parametrize("case", ["rows_not_committed", "fp16_rows", "quantized_projection", "gate_bias"])
def test_what_the_op_does_not_compute_goes_back_before_the_dispatcher(front, case):
    moe, x = front_layer(), torch.randn(6, HIDDEN).to(BF16)
    if case == "rows_not_committed":
        x = torch.randn(7, HIDDEN).to(BF16)
    elif case == "fp16_rows":
        x = x.half()
    elif case == "quantized_projection":
        moe.experts.routed_input_transform.quant_method = SimpleNamespace()
    elif case == "gate_bias":
        moe.gate.bias = torch.zeros(FRONT_EXPERTS)
    assert FRONT_ROUTES["KimiMoE.forward"].route(moe, x) is FallbackReason.OUT_OF_CONTRACT
    assert front.calls == []


@pytest.mark.parametrize(
    "case", ["monolithic", "naive_dispatch", "runner_gate", "batch_invariant", "micro_batches"]
)
def test_a_step_that_would_not_take_the_ops_outputs_stays_with_vllm(front, monkeypatch, case):
    """Experts that route by themselves, logits gathered across ranks, a gate inside the runner, vLLM's
    batch-invariant gate, or micro-batches that could run two fronts at once: the op does not run."""
    moe = front_layer()
    if case == "monolithic":
        # the runner's quant method, set at construction as vLLM's runner holds it
        moe.experts = SimpleNamespace(**vars(moe.experts), _quant_method=SimpleNamespace(is_monolithic=True))
    elif case == "naive_dispatch":
        moe.experts.do_naive_dispatch_combine = True
    elif case == "runner_gate":
        moe.experts.gate = object()
    else:
        vllm = types.ModuleType("vllm")
        vllm.envs = SimpleNamespace(VLLM_BATCH_INVARIANT=case == "batch_invariant")
        context = types.ModuleType("vllm.forward_context")
        context.is_forward_context_available = lambda: True
        context.get_forward_context = lambda: SimpleNamespace(
            ubatch_slices=[object()] if case == "micro_batches" else None
        )
        monkeypatch.setitem(sys.modules, "vllm", vllm)
        monkeypatch.setitem(sys.modules, "vllm.forward_context", context)
    assert (
        FRONT_ROUTES["KimiMoE.forward"].route(moe, torch.randn(6, HIDDEN).to(BF16))
        is FallbackReason.OUT_OF_CONTRACT
    )
    assert front.calls == []


@pytest.mark.parametrize(
    ("stream_off", "threshold", "rows", "is_served"),
    [(False, 256, 6, True), (True, 256, 6, False), (False, 4, 6, False)],
    ids=["gate_and_projection_calls", "stream_off", "rows_past_the_stream_threshold"],
)
def test_vllms_merged_front_takes_the_ops_outputs_only_where_it_calls_the_gate_and_projection(
    front, vllm_tp, stream_off, threshold, rows, is_served
):
    """vLLM 0.35.0's merged front (the layer's merged_front_weight) calls the gate and the latent projection as the
    stock path does below VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD rows with the shared experts' stream on; at
    other rows up to 4096 one GEMM and aiter's epilogue compute them, which ask no route: the layer stays vLLM's."""
    envs = sys.modules["vllm"].envs
    envs.VLLM_DISABLE_SHARED_EXPERTS_STREAM = stream_off
    envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD = threshold
    moe = front_layer()
    moe.merged_front_weight = torch.zeros(1)
    out = FRONT_ROUTES["KimiMoE.forward"].route(moe, torch.randn(rows, HIDDEN).to(BF16))
    assert (out == "vLLM's output") is is_served
    assert len(front.calls) == int(is_served)


def test_the_front_kernels_waits_last_as_long_as_vllm_lets_a_step_run(front, vllm_tp):
    """The op's kernels wait inside a launch, one workgroup for another, and a wait that gives up fails its tokens:
    before a row count's first launch the route raises the waits of the kernel that serves it to vLLM's timeout on
    a step, asking the dispatcher once a row count."""
    vllm_tp.step_seconds = 1200
    moe = front_layer()
    for rows in (10, 10, 12):
        assert (
            FRONT_ROUTES["KimiMoE.forward"].route(moe, torch.randn(rows, HIDDEN).to(BF16)) == "vLLM's output"
        )
    assert front.asked == [10, 12] and len(front.calls) == 3
    assert front.states[None].wait_seconds == 1200  # CPU rows: no device index


def test_the_front_kernels_waits_are_never_shorter_than_their_own(front, vllm_tp):
    vllm_tp.step_seconds = 5
    FRONT_ROUTES["KimiMoE.forward"].route(front_layer(), torch.randn(14, HIDDEN).to(BF16))
    assert front.states[None].wait_seconds == 10


def test_a_row_count_the_dispatcher_has_not_warmed_is_asked_again(front):
    """A Point warms at its first eager call: the route raises the waits at the row count's first served call."""
    moe = front_layer()
    front.reason = FallbackReason.NOT_WARMED
    assert FRONT_ROUTES["KimiMoE.forward"].route(moe, torch.randn(15, HIDDEN).to(BF16)) is (
        FallbackReason.OUT_OF_CONTRACT
    )
    assert front.states == {}
    front.reason = None
    assert FRONT_ROUTES["KimiMoE.forward"].route(moe, torch.randn(15, HIDDEN).to(BF16)) == "vLLM's output"
    assert front.asked == [15, 15] and front.states[None].wait_seconds == 300


def test_a_layer_the_op_declines_runs_vllms_forward_untouched(front):
    front.reason = FallbackReason.NOT_QUALIFIED
    assert FRONT_ROUTES["KimiMoE.forward"].route(front_layer(), torch.randn(6, HIDDEN).to(BF16)) is (
        FallbackReason.OUT_OF_CONTRACT
    )
    assert front.seen == []


def test_calls_outside_a_served_layer_are_vllms(front, monkeypatch):
    """Another gate, other rows, int64 ids, or no layer running: vLLM's own calls."""
    moe, x = front_layer(), torch.randn(6, HIDDEN).to(BF16)
    gate, runner = (
        FRONT_ROUTES["GateLinear.forward"].route,
        FRONT_ROUTES["MoERunner.apply_routed_input_transform"].route,
    )
    select = FRONT_ROUTES["FusedMoERouter.select_experts"].route
    assert gate(moe.gate, x) is FallbackReason.OUT_OF_CONTRACT
    assert runner(moe.experts, x) is FallbackReason.OUT_OF_CONTRACT
    answers = []

    def vllms_forward(layer, hidden_states):
        other = torch.randn(6, HIDDEN).to(BF16)
        answers.append(gate(front_layer().gate, hidden_states))
        answers.append(gate(layer.gate, other))
        answers.append(runner(layer.experts, other))
        logits, _ = gate(layer.gate, hidden_states)
        answers.append(select(layer.experts.router, hidden_states, logits, torch.int64))
        answers.append(select(layer.experts.router, hidden_states, logits.clone(), None))
        return "vLLM's output"

    monkeypatch.setattr(front_api, "original", lambda route: vllms_forward)
    FRONT_ROUTES["KimiMoE.forward"].route(moe, x)
    assert answers == [FallbackReason.OUT_OF_CONTRACT] * 5


def front_call(n_tokens=2, hidden=1024):
    """The front's inputs at Kimi-K3's 896 experts and top 16, all zero, for the reference."""
    return {
        "x": torch.zeros(n_tokens, hidden, dtype=BF16),
        "gate_weight": torch.zeros(FRONT_EXPERTS, hidden, dtype=BF16),
        "correction_bias": torch.zeros(FRONT_EXPERTS),
        "down_weight": torch.zeros(64, hidden, dtype=BF16),
        "topk_ids": torch.zeros(n_tokens, FRONT_TOPK, dtype=torch.int32),
        "routed_scaling_factor": 1.0,
    }


def front_outputs(expected):
    return {name: expected[name].clone() for name in KIMI_K3_LATENT_MOE_FRONT.outputs}


def test_the_front_logits_bound_holds_a_sum_that_cancels():
    """Partials 65536.0078125 and -65536 sum to 0.0078125: a kernel that loses the partials' lowest bit returns 0."""
    call = front_call()
    call["x"][0, 0], call["x"][0, 1], call["x"][0, 896] = 256.0, 1.0 / 128, 256.0
    call["gate_weight"][5, 0], call["gate_weight"][5, 1], call["gate_weight"][5, 896] = 256.0, 1.0, -256.0
    reference = KIMI_K3_LATENT_MOE_FRONT.reference
    expected = reference.reference(**call)
    assert expected["logits"][0, 5].item() == 0.0078125
    schema = OpCase.of(KIMI_K3_LATENT_MOE_FRONT.contract_id).schema()
    assert reference.check(front_outputs(expected), expected, schema) == {}
    lost = front_outputs(expected)
    lost["logits"][0, 5] = 0.0
    assert list(reference.check(lost, expected, schema)) == ["logits"]


def test_the_front_check_holds_equal_scores_to_aiters_rank():
    """All-zero rows and bias score every expert alike: aiter's rank alone chooses, expert 252 first, in its order."""
    reference = KIMI_K3_LATENT_MOE_FRONT.reference
    expected = reference.reference(**front_call())
    chosen = expected["topk_ids"][0]
    assert chosen[0] == 252
    schema = OpCase.of(KIMI_K3_LATENT_MOE_FRONT.contract_id).schema()
    assert reference.check(front_outputs(expected), expected, schema) == {}
    for ids in (
        torch.arange(FRONT_TOPK, dtype=torch.int32).repeat(2, 1),  # the first 16 experts, equal scores
        expected["topk_ids"].flip(-1),  # aiter's 16, out of its order
    ):
        other = front_outputs(expected)
        other["topk_ids"] = ids
        assert "topk_ids" in reference.check(other, expected, schema)
