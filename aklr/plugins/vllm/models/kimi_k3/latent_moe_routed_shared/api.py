# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The routed latent-MoE op with the layer's shared experts: its api and its vLLM routes.

Past amd_kernels' 192 rows vLLM's Kimi-K3.1 image runs a MoE layer on its stock path (``KimiMoE.forward``,
``models/kimi_k3/amd/linear.py``): the gate's GEMM, then in ``ROCmLatentMoERunner._fused_forward`` the latent down
projection's GEMM and, inside ``MoERunner._forward_impl``, the shared experts started on a stream of their own
(``SharedExperts.maybe_forward_async``), the router's top-k and aiter's fused MoE; behind the experts vLLM waits
for the shared experts and hands their output to the layer's tail. The op is the gate, the projection, the top-k,
the experts and the shared experts of the same rows, computed once where vLLM calls the experts, when everything
they take is at hand, so the second stream has nothing left of the layer. Seven routes hand the path over and
leave vLLM's own calls in place around it (four are this module's own; the gate's, the projection's and the
router's callees have their routes in ``latent_moe_stock_path``, since another op's routes answer them on vLLM
0.34.0, and those hand the calls to this module's functions on the Kimi-K3.1 image: ``answers``, at the end of
this file):

- ``akr_moe.eligible``, which ``KimiMoE.forward`` asks first: vLLM's own answer, and where it sends the layer down
  the stock path, the layer and its rows remembered for the gate's route (the gate does not know its layer);
- the gate's forward, which computes nothing where the stock path would hand its calls over (``_not_handed_over``)
  and returns float32 logits nobody wrote: a token, which only the routes below read;
- the runner's ``_fused_forward``, vLLM's own, watched for the token's layer: it must reach the experts' route;
- the runner's ``apply_routed_input_transform``, which returns a latent tensor nobody wrote for the layer's rows;
- ``SharedExperts.maybe_forward_async``, the shared experts' start: for a layer and a row count the op is known
  to take it starts nothing and returns False, as vLLM's own does where the shared experts do not overlap. vLLM
  then neither runs them inline (the order it works out is still the two streams') nor waits for them; it reads
  the runner's slot for their output once the experts have returned;
- the router's ``select_experts``, which answers the token with top-k tensors nobody wrote;
- the experts' ``apply``, which runs the op on the layer's rows and weights and the experts' own, into those top-k
  tensors and vLLM's output, where aiter would have run SiTUv2 on MXFP4 rows of them (``_not_the_ops``), and puts
  the op's shared partial into the runner's slot where the shared experts' start was skipped.

What the op takes is learned, a layer and a row count at a time, at an eager call (outside a graph capture): the
first one finds vLLM's shared experts started as always, runs the op all the same (its partial unused), and
remembers the layer and the rows if every check held and the op served. Only from then on is the shared experts'
start skipped, in eager steps and in captures alike. So a capture records the op only where the eager pass before
it ran it (the dispatcher's Point is warm), and any capture an eager call did not precede records vLLM's own steps.

Where the op does not serve (a row count without a measured workload, a disabled op, experts that are not SiTUv2
on MXFP4, a layer whose shared experts are not two plain bf16 weights around SiTU 4 / 25, a layer an earlier call
left to vLLM at these rows, a runner whose shared experts would not start on their own stream) the experts' route
makes vLLM's own calls then, late: its gate, its projection, its top-k and its experts, on the tensors they would
have had. Shared experts whose start was skipped run there first, as vLLM's own three launches, and the layer is
not taken at those rows again. Every other call is left to vLLM: a layer without amd_kernels' state
(``KimiMoE.forward`` does not ask ``eligible`` for it), another gate, rows or runner than the remembered layer's,
a stock path that would not make these calls for the layer. What was kept is dropped when the layer's
``_fused_forward`` returns and at the next ``eligible``. A token whose forward returns without the experts' route
having run ends the step: the experts ran on logits nobody computed; so does a latent handed out that reaches the
experts' route as another tensor: vLLM made those rows from a latent nobody computed.
``AKLR_DISABLE=kimi_k3_latent_moe_routed_shared@1.0`` runs vLLM's own calls.

Each worker's log says what the routes do, at warning level, each line once: ``aklr routed latent-MoE route
serves: first at <rows> rows, layer <index>`` at the first call the op serves, then ``... serves: <count> layers of
its first step``; ``aklr routed latent-MoE with shared experts serves: first at <rows> rows`` when the shared
experts' start is first skipped for that row count and the op fills their slot (``... in a graph capture`` where
that is inside one), and ``... stands aside: <why>, first at <rows> rows`` for each distinct reason that start was
not skipped or was skipped for a call the op then did not serve; ``aklr routed latent-MoE route falls back: the
layer stays on vLLM's path, <what of the layer>`` where the gate's route hands nothing over; ``... falls back:
vLLM's own steps run late, the experts' call has <what>`` and ``... vLLM's own steps run late, <why the op did not
serve>, first at <rows> rows`` from the experts' route, a line for each distinct condition or reason."""

from __future__ import annotations

import dataclasses
import inspect
import logging
import threading
import weakref

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.models.kimi_k3 import latent_moe_stock_path
from aklr.plugins.vllm.models.kimi_k3.latent_moe_front_shared.reference import SITU_BETA, SITU_LINEAR_BETA
from aklr.plugins.vllm.models.kimi_k3.latent_moe_routed_shared.contract import (
    KIMI_K3_LATENT_MOE_ROUTED_SHARED,
)

__all__ = [
    "SharedSlot",
    "StockRunner",
    "aiter_rounds_rows_to_mxfp4",
    "kimi_k3_latent_moe_routed_shared",
    "shared_slot",
    "stock_runner",
]

_LOGGER = logging.getLogger(__name__)
# what the routes have said in this process: each line once (``_said``)
_SEEN: set[str] = set()
_VERSIONS = ("0.0.0+kk31.020490a.rocm100.rocm100",)
_GROUP = "kimi_k3.latent_moe_routed_shared"
_KIMI_MOE = "vllm.models.kimi_k3.amd.linear.KimiMoE"
_RUNNER = "vllm.models.kimi_k3.amd.latent_moe_runner.ROCmLatentMoERunner"
_FUSED_MOE = "vllm.model_executor.layers.fused_moe"
# the rows the experts' kernel sorts (a token a thread, an expert's routes counted in 8 bits)
_MAX_ROWS = 255
# vLLM's routers whose choice is the op's for sigmoid scores, the layer's bias and one group
_ROUTERS = ("GroupedTopKRouter", "FusedTopKBiasRouter")
# the order vLLM works out for shared experts it starts on their own stream (``SharedExpertsOrder``)
_TWO_STREAMS = "MULTI_STREAM_OVERLAPPED"
# per layer, the row counts asked at an eager call: whether every check held and the op served there
_TAKEN: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


@dataclasses.dataclass
class _Kept:
    """What the routes keep of a layer on the stock path: the layer, its rows, the token returned as its gate's
    logits, then the latent and top-k tensors handed to vLLM unwritten, the router's own arguments, the shared
    experts whose start was skipped (the experts' route owes their slot the shared partial), and whether the
    experts' route has run."""

    moe: object
    x: torch.Tensor
    logits: torch.Tensor
    latent: torch.Tensor | None = None
    topk: tuple | None = None
    select: tuple | None = None
    owed: object | None = None
    done: bool = False


class _Step:
    """The first step the op served, for the route's two lines on it: its rows, the layers served so far, the
    last one's index, and whether both lines are out."""

    rows: int | None = None
    layers: int = 0
    last: int = -1
    told: bool = False


_STEP = _Step()


class _Call(threading.local):
    """The layer ``KimiMoE.forward`` sends down the stock path (the layer, its rows), and what is kept for it: a
    thread's own (micro-batches may run their layers on threads of their own)."""

    layer: tuple | None = None
    kept: _Kept | None = None


_CALL = _Call()


class StockRunner:
    """vLLM's ``ROCmLatentMoERunner`` (and its router) as the routes read what it keeps under private names, each
    read when the route reads it (``stock_runner``)."""

    def __init__(self, runner):
        self.runner = runner

    @property
    def tail_shardable(self):
        """Whether the runner's tail shards its rows (``_fused_forward`` is its path)."""
        return self.runner._tail_shardable

    @property
    def fused_output_is_reduced(self):
        """Whether the experts' output comes reduced over the TP group."""
        return self.runner._fused_output_is_reduced

    @property
    def quant_method(self):
        """The experts' quantization method (its ``is_monolithic``, ``topk_indices_dtype``,
        ``skip_forward_padding``)."""
        return self.runner._quant_method

    @property
    def shared_experts(self):
        """The runner's shared experts (vLLM's ``SharedExperts``), None where it has none."""
        return getattr(self.runner, "_shared_experts", None)

    @property
    def hash_indices_table(self):
        """The router's hash table, or None."""
        return getattr(self.runner.router, "_hash_indices_table", None)

    @property
    def routing_replay_out(self):
        """The router's routing replay buffer, or None."""
        return self.runner.router._routing_replay_out


def stock_runner(runner) -> StockRunner:
    """``runner`` (vLLM's ``ROCmLatentMoERunner``) as the routes read it."""
    return StockRunner(runner)


class SharedSlot:
    """vLLM's ``SharedExperts`` as the routes use what it keeps under private names: its layer, the order it works
    out for rows, and the slot vLLM reads their output from (``shared_slot``)."""

    def __init__(self, shared):
        self.shared = shared

    @property
    def layer(self):
        """The shared experts' MLP: called on rows, their output."""
        return self.shared._layer

    def order(self, x):
        """The order vLLM works out for ``x``'s rows (``SharedExpertsOrder``)."""
        return self.shared._determine_shared_experts_order(x)

    @property
    def taken(self) -> bool:
        """Whether the slot holds an output nobody took yet."""
        return self.shared._output[self.shared._output_idx] is not None

    def fill(self, output) -> None:
        """Put ``output`` in the slot vLLM reads the shared experts' output from."""
        self.shared._output[self.shared._output_idx] = output


def shared_slot(shared) -> SharedSlot:
    """``shared`` (vLLM's ``SharedExperts``) as the routes use it."""
    return SharedSlot(shared)


@api(KIMI_K3_LATENT_MOE_ROUTED_SHARED)
def kimi_k3_latent_moe_routed_shared(
    x,
    gate_weight,
    correction_bias,
    down_weight,
    shared_gate_up_weight,
    shared_down_weight,
    w1,
    w2,
    w1_scale,
    w2_scale,
    topk_weights,
    topk_ids,
    beta,
    linear_beta,
    routed_scaling_factor=1.0,
    out_dtype=None,
    out=None,
    shared=None,
): ...


@vllm_route(
    f"{_KIMI_MOE}.forward", "vllm.models.kimi_k3.amd.akr_moe.eligible", versions=_VERSIONS, group=_GROUP
)
def _eligible(moe, x):
    """vLLM's own answer to whether the layer runs amd_kernels' chain; a layer it sends down the stock path is
    remembered with its rows for the gate's route, which ``KimiMoE.forward`` calls next."""
    _CALL.layer = _CALL.kept = None
    eligible = original(_eligible)(moe, x)
    if not eligible:
        _CALL.layer = (moe, _rows(x))
    return eligible


def _gate(self, x):
    """The gate as ``KimiMoE.forward`` calls it (``self.gate(hidden_states)``) for the layer it sends down the
    stock path: a token for the float32 logits, which the experts' route computes with everything else. Any other
    gate call is vLLM's GEMM. No function of vLLM's names ``forward`` where it calls the gate (the call goes
    through ``Module.__call__``): the hook's check of the caller passes on ``forward(`` in ``KimiMoE.forward``'s
    own definition, not on this call."""
    layer, _CALL.layer, _CALL.kept = _CALL.layer, None, None
    if layer is None:
        return FallbackReason.OUT_OF_CONTRACT
    moe, rows = layer
    if self is not moe.gate or _rows(x) != rows:
        return FallbackReason.OUT_OF_CONTRACT
    kept_by = _not_handed_over(moe, x)
    if kept_by is not None:
        _falls_back(f"the layer stays on vLLM's path, {kept_by}")
        return FallbackReason.OUT_OF_CONTRACT
    # the token: logits of the gate's shape and dtype that nothing wrote, known by their memory
    logits = torch.empty((x.shape[0], self.weight.shape[0]), dtype=torch.float32, device=x.device)
    _CALL.kept = _Kept(moe, x, logits)
    return logits, None


@vllm_route(f"{_RUNNER}.forward", f"{_RUNNER}._fused_forward", versions=_VERSIONS, group=_GROUP)
def _fused_forward(self, hidden_states, router_logits, input_ids, shared_experts_input):
    """vLLM's own ``_fused_forward`` for the gate's token, held to reaching the experts' route with it; logits that
    are no token are vLLM's forward untouched."""
    kept = _CALL.kept
    if kept is None or not _same(router_logits, kept.logits):
        return FallbackReason.OUT_OF_CONTRACT
    try:
        if (
            self is not kept.moe.experts
            or not _same(hidden_states, kept.x)
            or shared_experts_input is not None
        ):
            raise RuntimeError(
                "aklr: the routed latent-MoE op's logits reached another forward than their layer's: "
                "nobody computed them"
            )
        result = original(_fused_forward)(self, hidden_states, router_logits, input_ids, shared_experts_input)
        if not kept.done:
            raise RuntimeError(
                "aklr: the routed latent-MoE op's logits did not reach the experts' route: "
                "the experts ran on logits nobody computed"
            )
        return result
    finally:
        _CALL.kept = None


def _routed_input(self, hidden_states):
    """The latent down projection of the token's layer and rows: a latent tensor nobody wrote (the experts' route
    projects), beside the rows for the shared experts, as vLLM's own returns them. Any other call is vLLM's
    projection. vLLM starts the shared experts next: with the latent handed out their route may skip that start."""
    kept = _CALL.kept
    if (
        kept is None
        or kept.latent is not None
        or self is not kept.moe.experts
        or not _same(hidden_states, kept.x)
    ):
        return FallbackReason.OUT_OF_CONTRACT
    latent = self.routed_input_transform.weight.shape[0]
    kept.latent = hidden_states.new_empty((hidden_states.shape[0], latent))
    return kept.latent, hidden_states


@vllm_route(
    f"{_FUSED_MOE}.runner.moe_runner.MoERunner._forward_impl",
    f"{_FUSED_MOE}.runner.shared_experts.SharedExperts.maybe_forward_async",
    versions=_VERSIONS,
    group=_GROUP,
)
def _shared_start(self, shared_experts_input):
    """The shared experts' start as ``MoERunner._forward_impl`` calls it for the token's layer once its latent is
    handed out: nothing started and False where the op takes the layer at these rows (the experts' route then
    fills the slot vLLM reads); any other call is vLLM's own start."""
    kept = _CALL.kept
    if kept is None or kept.latent is None:
        return FallbackReason.OUT_OF_CONTRACT
    kept.owed = None
    moe = kept.moe
    if self is not stock_runner(moe.experts).shared_experts or _rows(shared_experts_input) != _rows(kept.x):
        return FallbackReason.OUT_OF_CONTRACT
    n = shared_experts_input.shape[0]
    if not _TAKEN.get(moe, {}).get(n):
        if _capturing(shared_experts_input) and n not in _TAKEN.get(moe, {}):
            _stands_aside("a graph capture no eager call of the layer at these rows came before", n)
        return FallbackReason.OUT_OF_CONTRACT
    why = _not_skipped(self, shared_experts_input)
    if why is not None:
        return _stands_aside(why, n)
    kept.owed = self
    return False


def _select_experts(self, hidden_states, router_logits, topk_indices_dtype=None, *, input_ids=None):
    """The router's choice for the gate's token: top-k tensors nobody wrote, which the experts' route fills
    (``_not_handed_over`` saw that the router would do nothing more to them). Any other logits are vLLM's routing."""
    kept = _CALL.kept
    if kept is None or not _same(router_logits, kept.logits):
        return FallbackReason.OUT_OF_CONTRACT
    n, device = router_logits.shape[0], router_logits.device
    kept.topk = (
        torch.empty((n, self.top_k), dtype=torch.float32, device=device),
        torch.empty((n, self.top_k), dtype=torch.int32, device=device),
    )
    kept.select = (topk_indices_dtype, input_ids)
    return kept.topk


@vllm_route(
    f"{_FUSED_MOE}.modular_kernel.FusedMoEKernelModularImpl._fused_experts",
    f"{_FUSED_MOE}.experts.rocm_aiter_moe.AiterExperts.apply",
    versions=_VERSIONS,
    group=_GROUP,
)
def _experts(
    self,
    output,
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    activation,
    global_num_experts,
    expert_map,
    a1q_scale,
    a2_scale,
    workspace13,
    workspace2,
    expert_tokens_meta,
    apply_router_weight_on_input,
):
    """aiter's experts called with the top-k tensors the router's route handed out: the op, into those tensors and
    into ``output`` as vLLM's own ``apply`` leaves aiter's result there, its shared partial into the runner's slot
    where the shared experts' start was skipped; where the call is not the op's or the op does not serve, the
    shared experts whose start was skipped and vLLM's own gate, projection, top-k and experts, now. Experts called
    with any other top-k are vLLM's."""
    kept = _CALL.kept
    if kept is None or kept.topk is None or not _same(topk_ids, kept.topk[1]):
        return FallbackReason.OUT_OF_CONTRACT
    kept.done = True
    moe, x = kept.moe, kept.x
    runner = moe.experts
    owed, kept.owed = kept.owed, None
    is_latent = kept.latent is not None and _same(hidden_states, kept.latent)
    if kept.latent is not None and not is_latent:
        # vLLM made these rows from the latent tensor nobody wrote: no call of vLLM's own can run on them
        raise RuntimeError(
            "aklr: the routed latent-MoE op's latent reached the experts as another tensor: "
            "vLLM made it from rows nobody computed"
        )
    other = "a latent the route did not hand out"
    if is_latent:
        other = _not_the_ops(
            self,
            output,
            w1,
            activation,
            expert_map,
            a1q_scale,
            expert_tokens_meta,
            apply_router_weight_on_input,
        )
    if other is not None:
        if owed is not None:
            _TAKEN.setdefault(moe, {})[x.shape[0]] = False
            _stands_aside(
                "the experts' call is not the op's after the shared experts' start was skipped", x.shape[0]
            )
        _falls_back(f"vLLM's own steps run late, the experts' call has {other}")
    else:
        result = _served(
            moe,
            owed,
            x,
            moe.gate.weight.data,
            moe.gate.e_score_correction_bias.data,
            runner.routed_input_transform.weight.data,
            w1,
            w2,
            self.quant_config.w1_scale,
            self.quant_config.w2_scale,
            kept.topk[0],
            kept.topk[1],
            beta=float(self.moe_config.activation_situ_beta),
            linear_beta=float(self.moe_config.activation_situ_linear_beta),
            routed_scaling_factor=float(runner.router.routed_scaling_factor),
            out_dtype=output.dtype,
        )
        if not isinstance(result, str):
            # as AiterExperts.apply: no copy where the result can be the output
            if (
                output.shape == result.shape
                and output.dtype == result.dtype
                and output.device == result.device
                and output.is_contiguous()
                and result.is_contiguous()
                and output._base is None
            ):
                output.set_(result)
            else:
                output.copy_(result)
            _serves(x.shape[0], getattr(moe, "layer_idx", None))
            return None
        _falls_back(f"vLLM's own steps run late, {result}", f"first at {x.shape[0]} rows")
    if owed is not None:
        # vLLM's shared experts on the calling stream, into the slot their start would have filled
        slot = shared_slot(owed)
        slot.fill(slot.layer(x))
    # vLLM's own callables of the stock path's three callees, whose routes are latent_moe_stock_path's
    logits = original(latent_moe_stock_path.gate)(moe.gate, x)[0]
    latent = original(latent_moe_stock_path.routed_input)(runner, x)[0] if is_latent else hidden_states
    dtype, input_ids = kept.select
    weights, ids = original(latent_moe_stock_path.select_experts)(
        runner.router, latent, logits, dtype, input_ids=input_ids
    )
    return original(_experts)(
        self,
        output,
        latent,
        w1,
        w2,
        weights,
        ids,
        activation,
        global_num_experts,
        expert_map,
        a1q_scale,
        a2_scale,
        workspace13,
        workspace2,
        expert_tokens_meta,
        apply_router_weight_on_input,
    )


def _served(
    moe,
    owed,
    x,
    gate_weight,
    correction_bias,
    down_weight,
    w1,
    w2,
    w1_scale,
    w2_scale,
    topk_weights,
    topk_ids,
    **scalars,
):
    """The op for the experts' route, ``owed`` the shared experts whose start was skipped (None where vLLM started
    them): the experts' output where the op ran (the top-k tensors written, the shared partial in the runner's
    slot where it is owed), else why it did not serve, in the log's words. An eager call of a layer at rows not
    asked before runs the op beside vLLM's shared experts and remembers whether it served (``_TAKEN``); a layer
    an earlier call left to vLLM, a start not skipped for a layer the op takes, and a capture no eager call came
    before are vLLM's, the op not asked."""
    n = x.shape[0]
    asked = _TAKEN.setdefault(moe, {})
    if owed is None and n in asked:
        if asked[n]:
            return "the shared experts' start was not skipped for a layer the op takes at these rows"
        return "an earlier call left the layer at these rows to vLLM"
    if owed is None and _capturing(x):
        return "a graph capture no eager call of the layer at these rows came before"
    why = "the layer's shared experts are not two plain bf16 weights around SiTU 4 / 25"
    weights = _shared_weights(moe, x)
    if weights is not None:
        result = kimi_k3_latent_moe_routed_shared(
            x,
            gate_weight,
            correction_bias,
            down_weight,
            *weights,
            w1,
            w2,
            w1_scale,
            w2_scale,
            topk_weights,
            topk_ids,
            **scalars,
        )
        if not isinstance(result, FallbackReason):
            outputs = KIMI_K3_LATENT_MOE_ROUTED_SHARED.outputs_by_name(result)
            if owed is None:
                # the eager call that learns: vLLM's shared experts ran beside the op, whose partial is not used
                asked[n] = True
            else:
                shared_slot(owed).fill(outputs["shared"])
                where = " in a graph capture" if _capturing(x) else ""
                _said(f"with shared experts serves: first at {n} rows{where}")
            return outputs["out"]
        why = f"the op declines ({result.value})"
    asked[n] = False
    if owed is not None:
        _stands_aside(f"{why} after the shared experts' start was skipped", n)
    return why


def _falls_back(reason: str, where: str = "") -> None:
    """One line for each distinct reason the routes leave a layer to vLLM (``where``, the first call's, is not part
    of the reason)."""
    _said(f"route falls back: {reason}, {where}" if where else f"route falls back: {reason}", key=reason)


def _stands_aside(why: str, rows: int) -> FallbackReason:
    """One line for each distinct reason the shared experts' start is not skipped, or was skipped for a call the
    op then does not serve."""
    _said(f"with shared experts stands aside: {why}, first at {rows} rows", key=why)
    return FallbackReason.OUT_OF_CONTRACT


def _said(line: str, key: str | None = None) -> None:
    """One line of the routes' in this worker's log, at warning level (it shows at any vLLM log level), once for
    its ``key`` (the line itself without one)."""
    if (key or line) not in _SEEN:
        _SEEN.add(key or line)
        _LOGGER.warning("aklr routed latent-MoE %s", line)


def _serves(rows: int, layer: int | None) -> None:
    """The route's two lines on the op serving: the first call it served, and how many layers of that call's step
    it served, known at the next served call of a layer at or before the last one (the next step's)."""
    step = _STEP
    if step.told:
        return
    if step.rows is None:
        step.rows = rows
        step.told = layer is None  # a layer that does not say which it is: steps cannot be told apart
        _LOGGER.warning(
            "aklr routed latent-MoE route serves: first at %d rows%s",
            rows,
            "" if layer is None else f", layer {layer}",
        )
    elif layer is None or layer <= step.last:
        step.told = True
        _LOGGER.warning("aklr routed latent-MoE route serves: %d layers of its first step", step.layers)
        return
    step.layers += 1
    step.last = -1 if layer is None else layer


def _not_handed_over(moe, x) -> str | None:
    """What keeps vLLM's stock path from making, for this layer and these rows, the calls the routes are on with
    nothing between them that reads the tensors nobody wrote (the first that applies, in the route's log's words),
    or None where it makes them:

    - bf16 rows in one piece, no more than the experts' kernel takes, a step that is not split into micro-batches
      (each micro-batch's layer would run the op beside the other's) and not batch-invariant (vLLM's gate is then
      a bf16 GEMM cast to float32);
    - the gate returning float32 logits of the rows as they are (an unquantized bf16 weight, no bias) beside
      ``None``, as ``KimiMoE.forward`` unpacks them;
    - the runner's ``_fused_forward`` (a shardable tail, the fused output not reduced), no gate or dispatch of
      its own between the logits and the router, modular experts that take int32 ids and the latent rows as the
      projection returns them (``_maybe_pad_hidden_states`` copies rows it pads), a projection that is the rows
      times its unquantized weight (no bias);
    - a router whose choice is the op's: sigmoid scores, this layer's bias, one group, renormalized, with nothing
      done to the ids after (no padding rows, no hash table, no vision bias, no EPLB map, no capture)."""
    gate, runner = moe.gate, moe.experts
    router, transform, stock = runner.router, runner.routed_input_transform, stock_runner(runner)
    checks = (
        ("rows that are not bf16", lambda: x.dtype != torch.bfloat16),
        ("rows in more than one piece", lambda: not x.is_contiguous()),
        (f"more than {_MAX_ROWS} rows", lambda: x.shape[0] > _MAX_ROWS),
        ("micro-batches", _micro_batched),
        ("batch-invariant mode", lambda: _vllm_flag("VLLM_BATCH_INVARIANT")),
        ("a gate whose logits are not float32", lambda: gate.out_dtype != torch.float32),
        ("a gate with a bias", lambda: getattr(gate, "bias", None) is not None),
        ("a gate that is quantized", lambda: not getattr(gate, "is_unquantized", False)),
        ("a gate that returns no bias slot", lambda: not gate.return_bias),
        ("a tail that is not shardable", lambda: not stock.tail_shardable),
        ("a fused output that comes reduced", lambda: stock.fused_output_is_reduced),
        ("a gate inside the runner", lambda: runner.gate is not None),
        ("dispatch and combine around the experts", lambda: runner.do_naive_dispatch_combine),
        ("prefill context parallel", lambda: runner.moe_config.pcp_size != 1),
        ("monolithic experts", lambda: stock.quant_method.is_monolithic),
        (
            "expert ids that are not int32",
            lambda: stock.quant_method.topk_indices_dtype not in (None, torch.int32),
        ),
        (
            "a latent padded for the experts",
            lambda: (
                not stock.quant_method.skip_forward_padding
                and runner.moe_config.hidden_dim != transform.weight.shape[0]
            ),
        ),
        ("a projection with a bias", lambda: getattr(transform, "bias", None) is not None),
        (
            "a projection that is quantized",
            lambda: type(getattr(transform, "quant_method", None)).__name__ != "UnquantizedLinearMethod",
        ),
        (f"another router ({type(router).__name__})", lambda: type(router).__name__ not in _ROUTERS),
        ("scores that are not sigmoid", lambda: router.scoring_func != "sigmoid"),
        ("weights that are not renormalized", lambda: not router.renormalize),
        ("a router without a correction bias", lambda: router.e_score_correction_bias is None),
        (
            "another correction bias than the gate's",
            lambda: not _same(router.e_score_correction_bias.data, gate.e_score_correction_bias.data),
        ),
        (
            "expert groups",
            lambda: getattr(router, "num_expert_group", 1) != 1 or getattr(router, "topk_group", 1) != 1,
        ),
        ("fused shared experts", lambda: getattr(router, "num_fused_shared_experts", 0)),
        ("padding rows skipped", lambda: getattr(router, "skip_padding", False)),
        ("a hash table", lambda: stock.hash_indices_table is not None),
        ("a vision bias", lambda: router.bias_vl is not None),
        ("EPLB", lambda: router.eplb_state is not None),
        ("a routing capture", lambda: router.capture_fn is not None),
        ("a routing replay", lambda: stock.routing_replay_out is not None),
    )
    return next((what for what, applies in checks if applies()), None)


def _not_the_ops(
    experts, output, w1, activation, expert_map, a1q_scale, expert_tokens_meta, apply_router_weight_on_input
) -> str | None:
    """What keeps vLLM's ``AiterExperts.apply`` from turning this call into aiter's fused MoE as the op's experts
    are (``rocm_aiter_fused_experts``; the first that applies, in the route's log's words), or None where it is
    the op's: SiTUv2 with gate and up rows separated, MXFP4 weights with their two scales, every expert and every
    token routed, weighted after stage 2, no padding, no limit, no scales of the rows, a bf16 output, and aiter
    rounding the rows to MXFP4 (its own answer, as its fused MoE asks).

    vLLM's name for the experts does not say what aiter does with the rows. Kimi-K3's are a weight-only MXFP4
    checkpoint on ``AITER_MXFP4_BF16`` (``Mxfp4MoEMethod``, ``is_k3_situ_aiter``), whose config is W4A16
    (``mxfp4_w4a16_moe_quant_config``): vLLM hands aiter bf16 rows and aiter's SiTUv2 rounds them. Under either
    name vLLM passes the same arguments on, but for the experts' biases, which it passes for W4A16 only."""
    quant, config = experts.quant_config, experts.moe_config
    pad = config.intermediate_pad
    if pad is None:
        pad = config.intermediate_size_per_partition - config.intermediate_size_per_partition_unpadded
    checks = (
        ("another activation than SiTU", getattr(activation, "name", None) != "SITU"),
        ("an expert map", expert_map is not None),
        ("rows that come with scales", a1q_scale is not None),
        ("tokens counted per expert", expert_tokens_meta is not None),
        ("the routes' weights applied to the rows", apply_router_weight_on_input),
        ("weights that are not MXFP4", not (quant.use_mxfp4_w4a4 or quant.use_mxfp4_w4a16)),
        (
            "expert biases",
            not quant.use_mxfp4_w4a4 and (quant.w1_bias is not None or quant.w2_bias is not None),
        ),
        ("no weight scales", quant.w1_scale is None or quant.w2_scale is None),
        ("static scales of the rows", quant.a1_scale is not None or quant.a2_scale is not None),
        ("a padded latent width", config.hidden_dim_unpadded != output.shape[-1]),
        ("a padded intermediate width", pad),
        ("a SwiGLU limit", config.swiglu_limit),
        (
            "no SiTU betas",
            config.activation_situ_beta is None or config.activation_situ_linear_beta is None,
        ),
        ("an output that is not bf16", output.dtype != torch.bfloat16),
    )
    other = next((what for what, applies in checks if applies), None)
    if other is not None:
        return other
    return aiter_rounds_rows_to_mxfp4(w1, output.shape[0])


def aiter_rounds_rows_to_mxfp4(w1, rows: int) -> str | None:
    """aiter's own answer for its fused MoE on ``w1`` at ``rows`` rows, as ``rocm_aiter_fused_experts`` asks it: None
    where it rounds bf16 rows to MXFP4 with gate and up rows separated (the op's experts), else what it does
    instead, in the route's log's words."""
    from aiter import ActivationType, QuantType, dtypes
    from aiter.fused_moe import resolve_activation_dtype
    from vllm._aiter_ops import rocm_aiter_ops

    if rocm_aiter_ops.is_fused_moe_situv2_gate_up_interleaved():
        return "gate and up rows interleaved"
    extra = {}
    if "gate_up_interleave" in inspect.signature(resolve_activation_dtype).parameters:
        extra["gate_up_interleave"] = getattr(w1, "gate_up_interleave", None)
    picked = resolve_activation_dtype(
        QuantType.per_1x32,
        w1.dtype,
        activation=ActivationType.Situv2,
        gate_mode="separated",
        M=rows,
        hidden_dtype=torch.bfloat16,
        has_a1_scale=False,
        **extra,
    )
    return None if picked == dtypes.fp4x2 else "rows aiter keeps bf16"


def _shared_weights(moe, x):
    """The layer's shared experts' two weights as the op takes them (the parameters' plain tensors), or None for a
    layer whose shared experts are not the op's: vLLM's ``KimiMLP`` behind the runner's shared experts, two bf16
    weights of the rows' device without a bias, the rank's partial left unreduced, SiTU with the contract's
    constants."""
    mlp = getattr(moe, "shared_experts", None)
    gate_up, down = getattr(mlp, "gate_up_proj", None), getattr(mlp, "down_proj", None)
    act = getattr(mlp, "act_fn", None)
    shared = stock_runner(moe.experts).shared_experts
    if gate_up is None or down is None or shared is None or shared_slot(shared).layer is not mlp:
        return None
    if getattr(gate_up, "bias", None) is not None or getattr(down, "bias", None) is not None:
        return None
    if getattr(down, "reduce_results", False):
        return None
    if (getattr(act, "beta", None), getattr(act, "linear_beta", None)) != (SITU_BETA, SITU_LINEAR_BETA):
        return None
    weights = gate_up.weight.data, down.weight.data
    if any(w.dtype != torch.bfloat16 or w.device != x.device or w.dim() != 2 for w in weights):
        return None
    return weights


def _not_skipped(shared_experts, x) -> str | None:
    """What keeps the shared experts' start from being skipped now (in the route's log's words), or None: vLLM
    would start them on their own stream for these rows, into a free slot that is the step's only one."""
    if getattr(shared_experts, "enable_dbo", False):
        return "micro-batches, each with a slot of its own"
    slot = shared_slot(shared_experts)
    order = slot.order(x)
    if getattr(order, "name", None) != _TWO_STREAMS:
        return f"vLLM's shared experts do not start on their own stream ({getattr(order, 'name', order)})"
    if slot.taken:
        return "an output of the shared experts nobody took"
    return None


def _micro_batched() -> bool:
    """Whether the step runs as micro-batches (dual-batch overlap or vLLM's ubatching)."""
    try:
        from vllm.forward_context import get_forward_context, is_forward_context_available
    except ImportError:
        return False
    return is_forward_context_available() and get_forward_context().ubatch_slices is not None


def _vllm_flag(name: str) -> bool:
    """vLLM's environment switch ``name``; off where there is no vLLM."""
    try:
        from vllm import envs
    except ImportError:
        return False
    return bool(getattr(envs, name, False))


def _capturing(x) -> bool:
    """Whether the call is recorded into a CUDA graph."""
    return x.is_cuda and torch.cuda.is_current_stream_capturing()


def _rows(x) -> tuple:
    """Rows by their memory and shape: a tensor crosses vLLM's custom ops as another object of the same memory."""
    return x.data_ptr(), tuple(x.shape)


def _same(a, b) -> bool:
    """Whether ``a`` is ``b``'s bytes: a parameter's ``.data`` is a new tensor at each read."""
    return a.data_ptr() == b.data_ptr() and a.shape == b.shape and a.dtype == b.dtype


# the stock path's three calls on the Kimi-K3.1 image: this module's answers
latent_moe_stock_path.answers(
    *_VERSIONS, gate=_gate, routed_input=_routed_input, select_experts=_select_experts
)
