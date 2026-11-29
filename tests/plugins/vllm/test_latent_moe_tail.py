# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's latent-MoE tail on vLLM (ROCmLatentMoERunner._shard_up_proj_tail) to AKLR's kimi_k3_latent_moe_tail: what
its contract states, what the route takes and hands over, and which calls go back to vLLM.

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
from aklr.plugins.vllm.models.kimi_k3.latent_moe import api, failstop
from aklr.plugins.vllm.models.kimi_k3.latent_moe.contract import KIMI_K3_LATENT_MOE_TAIL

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
    """vLLM's TP group as the route reads it: TP 8, this rank's index settable, one pipeline stage; no graph is being
    captured; vLLM's own tail, which the first call of a row bucket is checked against, agreeing with the op; and no
    step watch registered."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    tp = SimpleNamespace(rank_in_group=0, world_size=TP, cpu_group=None, stages=1)
    distributed = types.ModuleType("vllm.distributed")
    distributed.get_tp_group = lambda: tp
    distributed.get_pp_group = lambda: SimpleNamespace(world_size=tp.stages)
    distributed.get_tensor_model_parallel_rank = lambda: tp.rank_in_group
    distributed.get_tensor_model_parallel_world_size = lambda: tp.world_size
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.distributed", distributed)
    vllms_tail = lambda self, fused_output, shared_output, trunc_size: torch.ones(
        fused_output.shape[0], HIDDEN
    )  # noqa: E731
    monkeypatch.setattr(api, "original", lambda route: vllms_tail)
    monkeypatch.setattr(plugin, "AFTER_STEP", [])
    return tp


@pytest.fixture
def op(monkeypatch, vllm_tp):
    """The op, and the setups its kernel's runtime was asked for (``setups``)."""
    fake = Op()
    fake.setups = []

    def setup(cpu_group, rank, world, device):
        fake.setups.append((rank, world, device))
        # a group state as the route reads it: its CPU group, and what the fail-stop's watch copies its word with
        return SimpleNamespace(cpu_group=cpu_group, hip=None, failed_word=0, peer_table=torch.zeros(1))

    runtime = types.ModuleType(f"{fake.package}.runtime")
    runtime.setup = setup
    monkeypatch.setitem(sys.modules, runtime.__name__, runtime)
    monkeypatch.setattr(api, "kimi_k3_latent_moe_tail", fake)
    return fake


def runner(preshard=True, rank=0, reduced=False):
    """ROCmLatentMoERunner as the route reads it: the norm (its epsilon this runner's own), the up-projection (this
    rank's rows, or all)."""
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
    )


def outputs(n, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(n, LATENT, generator=gen).to(BF16), torch.randn(n, HIDDEN, generator=gen).to(BF16)


def test_the_route_takes_vllms_parameters():
    assert list(inspect.signature(TAIL).parameters) == ["self", "fused_output", "shared_output", "trunc_size"]


def changed(case):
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
        vars(run).update(_akr_defer_final=True)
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
    "case", ["padded", "reduced", "no_norm", "final_all_reduce_skipped", "final_all_reduce_deferred"]
)
def test_what_no_contract_states_goes_back_to_vllm_untouched(op, case):
    """vLLM's tail computing something else than the op (padded columns stripped, a routed output reduced already,
    no latent norm, the final all-reduce left to the caller or deferred to the next layer's, as vLLM's Kimi-K3.1
    image does under amd_kernels' fused all-reduce + attention residual): declined before the dispatcher is asked,
    the group set up or the op run."""
    run, fused, shared, trunc = changed(case)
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


@pytest.mark.parametrize("n", [15, 129, 1000])
def test_rows_past_the_kernels_go_back_to_vllm_before_the_dispatcher(op, n):
    """Rows the contract states that the committed schema, 14 rows at most, has no workload for."""
    assert TAIL(runner(), *outputs(n), None) is FallbackReason.NO_WORKLOAD
    assert op.asked == [] and op.calls == [] and op.setups == []


def deferring(run, min_rows=8192, quantized=True, token_group=True):
    """The runner as vLLM's Kimi-K3.1-Pro image sets it up at TP8 DCP8: a quantized routed input
    resolved (``enable_quantized_routed_input``) and the routed down-projection (``KimiRoutedInputLinear``) sharding
    the tokens of at least ``min_sharded_tokens`` rows over the DCP group."""
    vars(run).update(_quantized_routed_input=quantized)
    run.routed_input_transform = SimpleNamespace(
        _token_group=SimpleNamespace() if token_group else None, min_sharded_tokens=min_rows
    )
    return run


@pytest.mark.parametrize("n", [8, 12])
def test_a_call_that_may_have_deferred_the_projection_goes_back_to_vllm(vllm_tp, op, n):
    """latent_moe_runner.py:147: from min_sharded_tokens rows, _fused_forward projects the routed input inside the
    experts' MXFP4 prepare and cuts their output to moe_config.hidden_dim columns (defer_projection); the route leaves
    every call that branch may have made to vLLM, before the dispatcher is asked (here the threshold lowered to 8 rows
    to stay under the kernel's 128; vLLM's is 8192)."""
    run = deferring(runner(), min_rows=8)
    assert TAIL(run, *outputs(n), HIDDEN) is FallbackReason.OUT_OF_CONTRACT
    assert op.asked == [] and op.calls == [] and op.setups == []


@pytest.mark.parametrize(
    "setup",
    [
        lambda run: deferring(run, min_rows=8),  # fewer rows than the threshold
        lambda run: deferring(run, min_rows=4, quantized=False),  # the routed input left in bf16
        lambda run: deferring(run, min_rows=4, quantized=None),  # not yet resolved
        lambda run: deferring(run, min_rows=4, token_group=False),  # no DCP token group (TP != DCP)
        lambda run: run,  # vLLM 0.34.0: none of these attributes
    ],
    ids=["below_threshold", "bf16_routed_input", "unresolved", "no_token_group", "vllm_0_34"],
)
def test_a_call_that_cannot_have_deferred_the_projection_reaches_the_dispatcher(vllm_tp, op, setup):
    op.reason = FallbackReason.NOT_QUALIFIED
    assert TAIL(setup(runner()), *outputs(5), HIDDEN) is FallbackReason.NOT_QUALIFIED
    assert len(op.asked) == 1 and op.calls == []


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
