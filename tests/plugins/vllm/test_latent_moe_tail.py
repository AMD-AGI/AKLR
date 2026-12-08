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
import logging
import sys
import types
from types import SimpleNamespace

import pytest
import torch

import aklr.plugins.vllm as plugin
from aklr.core.contract.fastkey import FastKeyCodec, FastKeyFnGenerator
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.kimi_k3 import latent_moe_stock_path
from aklr.plugins.vllm.models.kimi_k3.latent_moe import api, failstop
from aklr.plugins.vllm.models.kimi_k3.latent_moe.contract import KIMI_K3_LATENT_MOE_TAIL
from aklr.plugins.vllm.models.kimi_k3.latent_moe_front import api as front_api
from aklr.plugins.vllm.models.kimi_k3.latent_moe_front.contract import KIMI_K3_LATENT_MOE_FRONT
from aklr.plugins.vllm.models.kimi_k3.latent_moe_front_small import api as small_api
from aklr.plugins.vllm.models.kimi_k3.latent_moe_front_small.contract import KIMI_K3_LATENT_MOE_FRONT_SMALL
from aklr.plugins.vllm.models.kimi_k3.latent_moe_routed_shared import api as routed_api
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
    timeout on a step (``step_seconds``, vLLM's default); no graph is being captured; vLLM's own tail, which the
    first call of a row bucket is checked against, agreeing with the op; and no step watch registered."""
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


def runner(preshard=True, rank=0, reduced=False, final_reduce=None):
    """ROCmLatentMoERunner as the route reads it: the norm (its epsilon this runner's own), the up-projection (this
    rank's rows, or all), and its final reduce of the shared output."""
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


@pytest.mark.parametrize("case", ["padded", "reduced", "no_norm", "final_all_reduce_skipped"])
def test_what_no_contract_states_goes_back_to_vllm_untouched(op, case):
    """vLLM's tail computing something else than the op (padded columns stripped, a routed output reduced already,
    no latent norm, the final all-reduce left to the caller): declined before the dispatcher is asked, the group set
    up or the op run."""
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
# the front's own route on KimiMoE.forward and the stock path's three, which the front's functions answer on 0.34.0
FRONT_GROUPS = ("kimi_k3.latent_moe_front", "kimi_k3.latent_moe_stock_path")
FRONT_ROUTES = {
    declared.callee.rsplit(".", 2)[-2] + "." + declared.callee.rsplit(".", 1)[-1]: declared
    for declared in hook.routes()
    if declared.group in FRONT_GROUPS
}


@pytest.fixture(autouse=True)
def vllm_0_34_0(monkeypatch):
    """The installed vLLM is 0.34.0: the stock path's routes hand their calls to the front's functions."""
    monkeypatch.setattr(latent_moe_stock_path, "installed_vllm", lambda: "0.34.0")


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


def test_the_front_routes_are_one_group_on_vllm_0_34_0():
    """The front's own route is its group, on 0.34.0 alone; the three calls after it are the stock path's group,
    declared on 0.34.0 and on the Kimi-K3.1 image, whose routed op answers them there: a callee has one route."""
    assert sorted(FRONT_ROUTES) == [
        "FusedMoERouter.select_experts",
        "GateLinear.forward",
        "KimiMoE.forward",
        "MoERunner.apply_routed_input_transform",
    ]
    versions = {name: (declared.group, declared.versions) for name, declared in FRONT_ROUTES.items()}
    assert versions.pop("KimiMoE.forward") == ("kimi_k3.latent_moe_front", ("0.34.0",))
    assert set(versions.values()) == {("kimi_k3.latent_moe_stock_path", latent_moe_stock_path.VERSIONS)}
    assert latent_moe_stock_path.VERSIONS[0] == "0.34.0"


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
    ],
    ids=["softmax", "unnormalized", "groups", "fused_shared", "eplb", "no_bias"],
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


def front_outputs(expected, contract=KIMI_K3_LATENT_MOE_FRONT):
    return {name: expected[name].clone() for name in contract.outputs}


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


@pytest.mark.parametrize(
    "contract", [KIMI_K3_LATENT_MOE_FRONT, KIMI_K3_LATENT_MOE_FRONT_SMALL], ids=["front", "small_front"]
)
def test_the_front_check_holds_equal_scores_to_aiters_rank(contract):
    """All-zero rows and bias score every expert alike: aiter's rank alone chooses, expert 252 first, in its order.
    Kimi-K3.1's small front (and with it the front with the shared experts, whose check it is) holds its choice
    there as Kimi-K3's front does."""
    call = front_call()
    if contract is KIMI_K3_LATENT_MOE_FRONT_SMALL:
        call["sorted_token_ids"] = torch.zeros(1024, dtype=torch.int32)
    reference = contract.reference
    expected = reference.reference(**call)
    chosen = expected["topk_ids"][0]
    assert chosen[0] == 252
    schema = OpCase.of(contract.contract_id).schema()
    assert reference.check(front_outputs(expected, contract), expected, schema) == {}
    for ids in (
        torch.arange(FRONT_TOPK, dtype=torch.int32).repeat(2, 1),  # the first 16 experts, equal scores
        expected["topk_ids"].flip(-1),  # aiter's 16, out of its order
    ):
        other = front_outputs(expected, contract)
        other["topk_ids"] = ids
        assert "topk_ids" in reference.check(other, expected, schema)


def test_the_small_front_check_holds_a_groups_codes_to_the_scale_they_were_written_under():
    """bf16 6.0 is e2m1 code 7 at scale 2**0, the reference's. Scale 2**1 is one a projection a bf16 step away
    (6.03125) gives, but code 7 under it is 12.0: the group's scale and codes fail together."""
    call = front_call()
    call["sorted_token_ids"] = torch.zeros(1024, dtype=torch.int32)
    call["x"][0, 0], call["down_weight"][0, 0] = 6.0, 1.0
    reference = KIMI_K3_LATENT_MOE_FRONT_SMALL.reference
    expected = reference.reference(**call)
    assert (expected["scales"][0, 0].item(), expected["codes"][0, 0].item()) == (127, 7)
    schema = OpCase.of(KIMI_K3_LATENT_MOE_FRONT_SMALL.contract_id).schema()
    assert reference.check(front_outputs(expected, KIMI_K3_LATENT_MOE_FRONT_SMALL), expected, schema) == {}
    other = front_outputs(expected, KIMI_K3_LATENT_MOE_FRONT_SMALL)
    other["scales"][0, 0] = 128
    assert "scales" in reference.check(other, expected, schema)


@pytest.mark.parametrize(
    ("byte", "codes", "failing"),
    [
        (0, 0x07, []),  # column 1: 0 where the reference has -0
        (1, 0x08, []),  # column 2: -0 where the reference has 0
        (0, 0x8F, ["codes"]),  # column 0: -6 where the reference has 6
        (0, 0x80, ["codes"]),  # column 0: 0 where the reference has 6
        (0, 0x88, ["codes"]),  # column 0: -0 where the reference has 6
    ],
    ids=[
        "zero_for_negative_zero",
        "negative_zero_for_zero",
        "six_negated",
        "zero_for_six",
        "negative_zero_for_six",
    ],
)
def test_the_small_front_check_asks_no_sign_of_a_zero_code(byte, codes, failing):
    """A row's group of 6.0, -2**-10 and 2**-10 at scale 2**0: e2m1 codes 7, 8 (zero, negative) and 0. A kernel's
    float32 sum of products that cancel may land on the other side of zero, and both zero codes are 0 to whoever
    reads them: either is taken where the reference's is a zero code. A code that is not zero keeps its sign, and
    no zero code stands for it."""
    call = front_call()
    call["sorted_token_ids"] = torch.zeros(1024, dtype=torch.int32)
    call["x"][0, 0], call["down_weight"][0, 0] = 1.0, 6.0
    call["down_weight"][1, 0], call["down_weight"][2, 0] = -(2.0**-10), 2.0**-10
    reference = KIMI_K3_LATENT_MOE_FRONT_SMALL.reference
    expected = reference.reference(**call)
    assert (expected["scales"][0, 0].item(), expected["codes"][0, :2].tolist()) == (127, [0x87, 0x00])
    other = front_outputs(expected, KIMI_K3_LATENT_MOE_FRONT_SMALL)
    other["codes"][0, byte] = codes
    schema = OpCase.of(KIMI_K3_LATENT_MOE_FRONT_SMALL.contract_id).schema()
    assert list(reference.check(other, expected, schema)) == failing


# Kimi-K3.1's front on its image: amd_kernels' router and down-projection entries inside akr_moe.forward
# (kimi_k3_latent_moe_front_small, with the layer's shared experts kimi_k3_latent_moe_front_shared), and the stock
# path's gate, projection, top-k, experts and shared experts (kimi_k3_latent_moe_routed_shared)

K31 = "0.0.0+kk31.020490a.rocm100.rocm100"
AKR_MOE = "vllm.models.kimi_k3.amd.akr_moe"
FUSED_MOE = "vllm.model_executor.layers.fused_moe"
ROUTER = "amd_kernels.moe.latent_moe_common.router_sigmoid_bias_topk"
DOWN_QUANT = "amd_kernels.gemm.bf16_common.bf16_latent_down_mxfp4_quant"
SORT = (
    "sorted_token_ids",
    "sorted_weights",
    "sorted_expert_ids",
    "num_valid_ids",
    "m_indices",
    "reverse_sorted",
)


def k31_route(callee):
    """The route that answers ``callee`` on the Kimi-K3.1 image: the image's own, or the stock path's."""
    (route,) = (d.route for d in hook.routes() if d.callee == callee and K31 in d.versions)
    return route


@pytest.mark.parametrize(
    "op",
    ["latent_moe_front_shared", "latent_moe_front_small", "latent_moe_routed_shared"],
)
def test_the_routes_of_kimi_k31s_moe_ops_are_on_its_image_alone(op):
    """What these ops' routes replace is in vLLM's Kimi-K3.1-Pro image and in no release: hooked on that build, and
    on any other vLLM not at all (a route untested on the installed vLLM is not hooked)."""
    declared = [
        d for d in hook.routes() if d.route.__module__ == f"aklr.plugins.vllm.models.kimi_k3.{op}.api"
    ]
    assert declared and all(d.versions == (K31,) for d in declared)


def k31_layer(router_ok=True, down_ok=True):
    """KimiMoE as akr_moe.forward and the routes read it: its three weights, and its chain's state as ``chain``,
    where image_chain reads it once chained() patched it."""
    return SimpleNamespace(
        chain=SimpleNamespace(router_ok=router_ok, down_ok=down_ok),
        gate=SimpleNamespace(
            weight=torch.nn.Parameter(torch.zeros(48, 8, dtype=BF16)),
            e_score_correction_bias=torch.nn.Parameter(torch.zeros(48)),
        ),
        experts=SimpleNamespace(
            routed_input_transform=SimpleNamespace(weight=torch.nn.Parameter(torch.zeros(64, 8, dtype=BF16)))
        ),
    )


def chained(monkeypatch):
    """The image's chain state of a layer, as small_api.image_chain reads it: the state k31_layer gave it, else none."""
    monkeypatch.setattr(small_api, "image_chain", lambda moe: getattr(moe, "chain", None))


def akr_moe_forward(entries):
    """vLLM's akr_moe.forward as the hooks leave it: its first two calls ask their routes, whose answers are kept."""

    def forward(moe, x):
        aux = dict.fromkeys(SORT, torch.empty(0, dtype=torch.int32)) | {"moe_buf": None}
        entries.append(
            k31_route(ROUTER)(x, moe.gate.weight.data, moe.gate.e_score_correction_bias.data, aux=aux)
        )
        entries.append(k31_route(DOWN_QUANT)(x, moe.experts.routed_input_transform.weight.data))
        return "the layer's output"

    return forward


@pytest.mark.parametrize("reason", [None, FallbackReason.NOT_MEASURED], ids=["served", "the_op_declines"])
def test_a_k31_layers_forward_runs_the_small_front_once_for_both_of_amd_kernels_entries(monkeypatch, reason):
    """Served: the router's entry gets the op's top-k, the down projection's entry its codes and scales, without a
    second launch. Declined: both entries go back to amd_kernels' kernels, the router's with the op's reason."""
    calls, entries, codes, scales = [], [], torch.zeros(1), torch.ones(1)

    def op(*args, **kwargs):
        calls.append((args, kwargs))
        return reason or (*args[4:], codes, scales)

    monkeypatch.setattr(small_api, "kimi_k3_latent_moe_front_small", op)
    monkeypatch.setattr(small_api, "original", lambda route: akr_moe_forward(entries))
    chained(monkeypatch)
    moe, x = k31_layer(), torch.zeros(5, 8, dtype=BF16)
    assert k31_route(f"{AKR_MOE}.forward")(moe, x) == "the layer's output"
    ((args, kwargs),) = calls
    weights = (moe.gate.weight, moe.gate.e_score_correction_bias, moe.experts.routed_input_transform.weight)
    assert args[0] is x and [a.data_ptr() for a in args[1:4]] == [w.data_ptr() for w in weights]
    assert kwargs == {"routed_scaling_factor": 1.0}
    if reason is not None:
        assert entries == [reason, FallbackReason.OUT_OF_CONTRACT]
        return
    (topk_weights, topk_ids), (kept_codes, kept_scales) = entries
    assert topk_weights is args[4] and topk_ids is args[5] and topk_ids.shape == (5, 16)
    assert kept_codes is codes and kept_scales is scales


@pytest.mark.parametrize(
    ("callee", "call"),
    [
        (f"{AKR_MOE}.forward", lambda x: (k31_layer(router_ok=False), x)),
        (f"{AKR_MOE}.forward", lambda x: (k31_layer(down_ok=False), x)),
        (f"{AKR_MOE}.forward", lambda x: (SimpleNamespace(), x)),
        (ROUTER, lambda x: (x, x, x)),
        (DOWN_QUANT, lambda x: (x, x)),
        (f"{AKR_MOE}._shared", lambda x: (k31_layer(), x)),
        (f"{FUSED_MOE}.router.gate_linear.GateLinear.forward", lambda x: (SimpleNamespace(), x)),
        (
            "vllm.models.kimi_k3.amd.latent_moe_runner.ROCmLatentMoERunner._fused_forward",
            lambda x: (x, x, x, x, x),
        ),
        (f"{FUSED_MOE}.runner.moe_runner.MoERunner.apply_routed_input_transform", lambda x: (x, x)),
        (f"{FUSED_MOE}.router.fused_moe_router.FusedMoERouter.select_experts", lambda x: (x, x, x)),
        (f"{FUSED_MOE}.experts.rocm_aiter_moe.AiterExperts.apply", lambda x: (x,) * 16),
        (f"{FUSED_MOE}.runner.shared_experts.SharedExperts.maybe_forward_async", lambda x: (x, x)),
    ],
    ids=[
        "a_layer_whose_chain_skips_the_router",
        "a_layer_whose_chain_skips_the_down_projection",
        "a_layer_without_amd_kernels_chain",
        "the_router_outside_a_layers_forward",
        "the_down_projection_outside_a_layers_forward",
        "shared_experts_no_front_kept_a_partial_for",
        "a_gate_of_no_layer_on_the_stock_path",
        "a_forward_without_the_gates_token",
        "a_projection_without_the_gates_token",
        "a_top_k_without_the_gates_token",
        "experts_without_the_routers_top_k",
        "a_shared_experts_start_of_no_layer_on_the_path",
    ],
)
def test_a_call_that_is_not_a_k31_layers_own_goes_back_to_vllm(monkeypatch, callee, call):
    """Each route of the two fronts and of the routed op answers for the layer and rows its chain entered alone:
    amd_kernels' warm-up calls, another layer's and a layer vLLM keeps are vLLM's own, and no op is asked."""
    chained(monkeypatch)
    for module, op in (
        (small_api, "kimi_k3_latent_moe_front_small"),
        (routed_api, "kimi_k3_latent_moe_routed_shared"),
    ):
        monkeypatch.setattr(module, op, lambda *args, **kwargs: pytest.fail("the op ran"))
    # the stock path's three routes hand their calls to the routed op's functions on the image
    monkeypatch.setattr(latent_moe_stock_path, "installed_vllm", lambda: K31)
    assert k31_route(callee)(*call(torch.zeros(5, 8, dtype=BF16))) is FallbackReason.OUT_OF_CONTRACT


def vllm_step(monkeypatch, *, micro_batches=False, batch_invariant=False):
    """vLLM's environment switches and forward context of a step, as the routes read them."""
    vllm = types.ModuleType("vllm")
    vllm.envs = SimpleNamespace(VLLM_BATCH_INVARIANT=batch_invariant)
    context = types.ModuleType("vllm.forward_context")
    context.is_forward_context_available = lambda: True
    context.get_forward_context = lambda: SimpleNamespace(
        ubatch_slices=[object(), object()] if micro_batches else None
    )
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.forward_context", context)


def test_a_micro_batched_step_leaves_a_k31_layers_chain_to_amd_kernels(monkeypatch):
    """Micro-batches would run two layers' fronts at once, each waiting for all of its workgroups: the layer's
    forward is vLLM's own, untouched, and neither front is asked."""
    chained(monkeypatch)
    vllm_step(monkeypatch, micro_batches=True)
    monkeypatch.setattr(
        small_api, "kimi_k3_latent_moe_front_small", lambda *a, **k: pytest.fail("the op ran")
    )
    route = k31_route(f"{AKR_MOE}.forward")
    assert route(k31_layer(), torch.zeros(5, 8, dtype=BF16)) is FallbackReason.OUT_OF_CONTRACT


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("micro_batches", "micro-batches"),
        ("batch_invariant", "batch-invariant mode"),
        ("gate_bias", "a gate with a bias"),
        ("quantized_gate", "a gate that is quantized"),
    ],
)
def test_a_k31_stock_path_whose_gate_the_op_would_not_reproduce_stays_with_vllm(
    monkeypatch, caplog, case, reason
):
    """Past amd_kernels' rows: micro-batches (two layers' ops at once), vLLM's batch-invariant gate (a bf16 GEMM
    cast to float32), a gate with a bias or a quantized gate. The gate's route hands nothing over: vLLM's gate
    computes the logits and the layer stays on vLLM's stock path."""
    monkeypatch.setattr(latent_moe_stock_path, "installed_vllm", lambda: K31)
    # vLLM's own answer: the layer goes down the stock path
    monkeypatch.setattr(routed_api, "original", lambda route: lambda moe, x: False)
    monkeypatch.setattr(
        routed_api, "kimi_k3_latent_moe_routed_shared", lambda *a, **k: pytest.fail("the op ran")
    )
    vllm_step(monkeypatch, micro_batches=case == "micro_batches", batch_invariant=case == "batch_invariant")
    moe, x = k31_layer(), torch.zeros(200, 8, dtype=BF16)
    vars(moe.gate).update(out_dtype=torch.float32, bias=None, is_unquantized=True, return_bias=True)
    moe.experts.router = GroupedTopKRouter()
    if case == "gate_bias":
        moe.gate.bias = torch.zeros(48)
    elif case == "quantized_gate":
        moe.gate.is_unquantized = False
    assert k31_route(f"{AKR_MOE}.eligible")(moe, x) is False
    with caplog.at_level(logging.WARNING):
        gate = k31_route(f"{FUSED_MOE}.router.gate_linear.GateLinear.forward")
        assert gate(moe.gate, x) is FallbackReason.OUT_OF_CONTRACT
    assert f"the layer stays on vLLM's path, {reason}" in caplog.text


# Kimi-K3.1's stock path, call by call as vLLM makes them (KimiMoE.forward, ROCmLatentMoERunner._fused_forward,
# MoERunner._forward_impl), each asking its route first: the routed op's chain from the gate to the shared experts'
# slot vLLM reads after the experts

ROWS, WIDTH, ROUTED_LATENT, EXPERTS, TOPK = 6, 8, 4, 6, 2
SITU = 4.0, 25.0  # Kimi-K3.1's SiTU beta and linear beta
STOCK_PATH = {
    "eligible": f"{AKR_MOE}.eligible",
    "gate": f"{FUSED_MOE}.router.gate_linear.GateLinear.forward",
    "fused_forward": "vllm.models.kimi_k3.amd.latent_moe_runner.ROCmLatentMoERunner._fused_forward",
    "routed_input": f"{FUSED_MOE}.runner.moe_runner.MoERunner.apply_routed_input_transform",
    "shared_start": f"{FUSED_MOE}.runner.shared_experts.SharedExperts.maybe_forward_async",
    "select_experts": f"{FUSED_MOE}.router.fused_moe_router.FusedMoERouter.select_experts",
    "experts": f"{FUSED_MOE}.experts.rocm_aiter_moe.AiterExperts.apply",
}


class KimiMoE(SimpleNamespace):
    """vLLM's KimiMoE, a layer the routes remember by (weakly)."""

    __hash__ = object.__hash__  # a module's, by identity


class SharedMLP(SimpleNamespace):
    """vLLM's KimiMLP behind the shared experts: its calls counted, its output twos."""

    def __call__(self, x):
        self.calls += 1
        return torch.full((x.shape[0], WIDTH), 2.0, dtype=BF16)


class SharedExperts(SimpleNamespace):
    """vLLM's SharedExperts as the routes use it (routed_api.shared_slot): the MLP, the order vLLM works out, and
    the one slot vLLM reads after the experts, which holds one output at a time."""

    def order(self, x):
        return SimpleNamespace(name="MULTI_STREAM_OVERLAPPED")

    @property
    def taken(self):
        return self.slot is not None

    def fill(self, output):
        assert self.slot is None, "two producers for one slot"
        self.slot = output

    def read(self):
        assert self.slot is not None, "a slot vLLM reads that nobody filled"
        output, self.slot = self.slot, None
        return output


def routed_layer():
    """KimiMoE on the stock path as the routes read it, every check of the routed op's passing."""
    gen = torch.Generator().manual_seed(11)
    bias = torch.nn.Parameter(torch.randn(EXPERTS, generator=gen))
    gate = SimpleNamespace(
        weight=torch.nn.Parameter(torch.randn(EXPERTS, WIDTH, generator=gen).to(BF16)),
        e_score_correction_bias=bias,
        out_dtype=torch.float32,
        bias=None,
        is_unquantized=True,
        return_bias=True,
    )
    router = GroupedTopKRouter(
        top_k=TOPK,
        scoring_func="sigmoid",
        renormalize=True,
        e_score_correction_bias=bias,
        routed_scaling_factor=1.0,
        bias_vl=None,
        eplb_state=None,
        capture_fn=None,
    )
    transform = SimpleNamespace(
        weight=torch.nn.Parameter(torch.randn(ROUTED_LATENT, WIDTH, generator=gen).to(BF16)),
        bias=None,
        quant_method=UnquantizedLinearMethod(),
    )
    mlp = SharedMLP(
        calls=0,
        gate_up_proj=SimpleNamespace(
            weight=torch.nn.Parameter(torch.zeros(2 * WIDTH, WIDTH, dtype=BF16)), bias=None
        ),
        down_proj=SimpleNamespace(
            weight=torch.nn.Parameter(torch.zeros(WIDTH, WIDTH, dtype=BF16)), bias=None, reduce_results=False
        ),
        act_fn=SimpleNamespace(beta=SITU[0], linear_beta=SITU[1]),
    )
    shared = SharedExperts(layer=mlp, slot=None, enable_dbo=False)
    stock = SimpleNamespace(
        tail_shardable=True,
        fused_output_is_reduced=False,
        quant_method=SimpleNamespace(is_monolithic=False, topk_indices_dtype=None, skip_forward_padding=True),
        shared_experts=shared,
        hash_indices_table=None,
        routing_replay_out=None,
    )
    moe_config = SimpleNamespace(
        pcp_size=1,
        hidden_dim=ROUTED_LATENT,
        hidden_dim_unpadded=ROUTED_LATENT,
        intermediate_pad=0,
        swiglu_limit=None,
        activation_situ_beta=SITU[0],
        activation_situ_linear_beta=SITU[1],
    )
    aiter = SimpleNamespace(
        quant_config=SimpleNamespace(
            use_mxfp4_w4a4=False,
            use_mxfp4_w4a16=True,
            w1_bias=None,
            w2_bias=None,
            w1_scale=torch.ones(1),
            w2_scale=torch.ones(1),
            a1_scale=None,
            a2_scale=None,
        ),
        moe_config=moe_config,
        calls=0,
    )
    runner = SimpleNamespace(
        router=router,
        routed_input_transform=transform,
        stock=stock,
        aiter=aiter,
        gate=None,
        do_naive_dispatch_combine=False,
        moe_config=moe_config,
    )
    return KimiMoE(gate=gate, experts=runner, shared_experts=mlp, layer_idx=5)


class RoutedOp:
    """The routed op: its calls, and its outputs (the top-k tensors it was handed, outs of ones, shared of threes)
    or the reason it declines."""

    def __init__(self, reason=None):
        self.calls, self.reason = 0, reason

    def __call__(self, x, *args, **kwargs):
        self.calls += 1
        if self.reason is not None:
            return self.reason
        out = torch.ones(x.shape[0], ROUTED_LATENT, dtype=BF16)
        return args[9], args[10], out, torch.full((x.shape[0], WIDTH), 3.0, dtype=BF16)


def stock_path_ask(name, own, *args, **kwargs):
    """vLLM's call ``name`` as the hook makes it: its route's answer, vLLM's own where the route gives the call
    back."""
    answer = k31_route(STOCK_PATH[name])(*args, **kwargs)
    return own(*args, **kwargs) if answer is FallbackReason.OUT_OF_CONTRACT else answer


@pytest.fixture
def stock_path(monkeypatch):
    """vLLM's stock path on the Kimi-K3.1 image: ``forward(moe, x)`` runs a layer as KimiMoE.forward, the
    runner's _fused_forward and MoERunner._forward_impl do, returning the shared experts' output vLLM reads from
    their slot and the experts' output; ``skip_experts`` makes a forward that does not reach the experts' route."""
    monkeypatch.setattr(latent_moe_stock_path, "installed_vllm", lambda: K31)
    vllm_step(monkeypatch)
    monkeypatch.setattr(routed_api, "stock_runner", lambda runner: runner.stock)
    monkeypatch.setattr(routed_api, "shared_slot", lambda shared: shared)
    monkeypatch.setattr(routed_api, "aiter_rounds_rows_to_mxfp4", lambda w1, rows: None)
    path = SimpleNamespace(skip_experts=False, op=RoutedOp())
    monkeypatch.setattr(routed_api, "kimi_k3_latent_moe_routed_shared", lambda *a, **k: path.op(*a, **k))

    def gate(gate, x):
        return x.float() @ gate.weight.float().T, None

    def routed_input(runner, x):
        return x @ runner.routed_input_transform.weight.T, x

    def shared_start(shared, x):
        shared.fill(shared.layer(x))
        return True

    def select_experts(router, latent, logits, dtype=None, *, input_ids=None):
        return torch.full((logits.shape[0], TOPK), 0.5), torch.zeros(logits.shape[0], TOPK, dtype=torch.int32)

    def experts(aiter, output, *args):
        aiter.calls += 1
        output.fill_(-1.0)

    def fused_forward(runner, hidden_states, router_logits, input_ids, shared_experts_input):
        latent, shared_rows = stock_path_ask("routed_input", routed_input, runner, hidden_states)
        shared = runner.stock.shared_experts
        stock_path_ask("shared_start", shared_start, shared, shared_rows)
        weights, ids = stock_path_ask(
            "select_experts", select_experts, runner.router, latent, router_logits, None, input_ids=input_ids
        )
        output = torch.empty(latent.shape[0], ROUTED_LATENT, dtype=BF16)
        w1 = w2 = torch.zeros(1)
        call = (
            output,
            latent,
            w1,
            w2,
            weights,
            ids,
            SimpleNamespace(name="SITU"),
            EXPERTS,
            *(None,) * 6,
            False,
        )
        if path.skip_experts:
            experts(runner.aiter, *call)
        else:
            stock_path_ask("experts", experts, runner.aiter, *call)
        return shared.read(), output

    owns = {
        latent_moe_stock_path.gate: gate,
        latent_moe_stock_path.routed_input: routed_input,
        latent_moe_stock_path.select_experts: select_experts,
    }
    routes = {"eligible": lambda moe, x: False, "fused_forward": fused_forward, "experts": experts}
    for name, own in routes.items():
        owns[k31_route(STOCK_PATH[name])] = own
    monkeypatch.setattr(
        routed_api, "original", lambda route: owns.get(route) or pytest.fail(f"{route} has no own")
    )

    def forward(moe, x):
        assert k31_route(STOCK_PATH["eligible"])(moe, x) is False
        logits, _ = stock_path_ask("gate", gate, moe.gate, x)
        return stock_path_ask("fused_forward", fused_forward, moe.experts, x, logits, None, None)

    path.forward = forward
    return path


def rows(n=ROWS):
    return torch.randn(n, WIDTH, generator=torch.Generator().manual_seed(n)).to(BF16)


def test_a_k31_layers_first_eager_call_learns_beside_vllms_shared_experts_and_the_next_skips_their_start(
    stock_path,
):
    """The first eager call of a layer at its rows runs the op beside vLLM's shared experts, whose output vLLM
    reads; at the next call of those rows vLLM's start is skipped, the op fills the slot, and vLLM's experts, gate
    and shared MLP do not run. Each slot vLLM reads had one producer (SharedExperts.fill)."""
    moe, x = routed_layer(), rows()
    shared, out = stock_path.forward(moe, x)
    assert stock_path.op.calls == 1 and moe.shared_experts.calls == 1 and moe.experts.aiter.calls == 0
    assert torch.equal(shared, torch.full_like(shared, 2.0)) and torch.equal(out, torch.ones_like(out))
    shared, out = stock_path.forward(moe, x)
    assert stock_path.op.calls == 2 and moe.shared_experts.calls == 1 and moe.experts.aiter.calls == 0
    assert torch.equal(shared, torch.full_like(shared, 3.0)) and torch.equal(out, torch.ones_like(out))
    # other rows of the layer learn on their own
    stock_path.forward(moe, rows(ROWS + 1))
    assert moe.shared_experts.calls == 2


def test_a_k31_layer_the_op_declines_after_a_skipped_start_runs_vllms_shared_experts_inline_then_stays_vllms(
    stock_path,
):
    """Where the op declines once the shared experts' start was skipped, vLLM's shared MLP fills the slot on the
    calling stream and vLLM's experts run; later calls of those rows are vLLM's own, start included, and the op is
    not asked again."""
    moe, x = routed_layer(), rows()
    stock_path.forward(moe, x)
    stock_path.op.reason = FallbackReason.NOT_MEASURED
    shared, out = stock_path.forward(moe, x)
    assert stock_path.op.calls == 2 and moe.shared_experts.calls == 2 and moe.experts.aiter.calls == 1
    assert torch.equal(shared, torch.full_like(shared, 2.0)) and torch.equal(out, torch.full_like(out, -1.0))
    shared, out = stock_path.forward(moe, x)
    assert stock_path.op.calls == 2 and moe.shared_experts.calls == 3 and moe.experts.aiter.calls == 2
    assert torch.equal(shared, torch.full_like(shared, 2.0))


def test_a_k31_layer_the_op_declines_at_its_first_call_stays_with_vllm(stock_path):
    """An op that declines at a layer's first eager call: vLLM's own steps run late on that call, and the layer's
    later calls at those rows are vLLM's, start included, without asking the op."""
    stock_path.op = RoutedOp(FallbackReason.NOT_MEASURED)
    moe, x = routed_layer(), rows()
    for calls in (1, 2):
        shared, out = stock_path.forward(moe, x)
        assert moe.shared_experts.calls == calls and moe.experts.aiter.calls == calls
        assert torch.equal(out, torch.full_like(out, -1.0))
    assert stock_path.op.calls == 1


def test_a_k31_forward_that_misses_the_experts_route_stops(stock_path):
    """A forward whose experts never reach their route ran on logits nobody computed: it stops rather than
    returning them, and the next forward starts clean."""
    moe, x = routed_layer(), rows()
    stock_path.skip_experts = True
    with pytest.raises(RuntimeError, match="did not reach the experts' route"):
        stock_path.forward(moe, x)
    stock_path.skip_experts = False
    shared, out = stock_path.forward(routed_layer(), x)
    assert torch.equal(out, torch.ones_like(out))
