# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import functools
import logging
import weakref
from typing import NamedTuple

from torch.utils.weak import WeakTensorKeyDictionary

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route, sglang_version, sglang_version_matches
from aklr.plugins.sglang.layers.mla_decode.api import dcp_target_verify
from aklr.plugins.sglang.models import moe_blocks
from aklr.plugins.sglang.models.forward_mla_rocm.api import mla_v_project, mla_v_project_lse
from aklr.plugins.sglang.models.kimi_k3 import failstop
from aklr.plugins.sglang.models.kimi_k3.baseline import FUSED_FRONT_AITER_ROWS
from aklr.plugins.sglang.models.kimi_k3.collectives import kimi_k3_all_gather, kimi_k3_reduce_scatter
from aklr.plugins.sglang.models.kimi_k3.contract import (
    KIMI_K3_DCP_VERIFY_EXCHANGE,
    KIMI_K3_LATENT_MOE,
    KIMI_K3_MLA_PREFILL_GATE,
    KIMI_K3_MLA_VC_OUTPUT_GATE,
    KIMI_K3_MLA_VERIFY_Q,
    KIMI_K3_MOE_FRONT_GEMM,
    KIMI_K3_MOE_FRONT_SHARED,
    KIMI_K3_MOE_FUSED_FRONT,
    KIMI_K3_MOE_FUSED_FRONT_SORTED,
)

_LOGGER = logging.getLogger(__name__)
_SEEN: set[str] = set()
# the sglang releases whose aiter backend the packed verify query was run on
_PACKED_QUERY_VERSIONS = ("1.0.0",)


def _once(reason: str) -> None:
    """Log each distinct reason a route hands a call back to sglang, once per process."""
    if reason not in _SEEN:
        _SEEN.add(reason)
        _LOGGER.warning("aklr kimi_k3 route falls back: %s", reason)


def _serves(what: str) -> None:
    """Log each distinct call a route serves, once per process."""
    if what not in _SEEN:
        _SEEN.add(what)
        _LOGGER.warning("aklr kimi_k3 route serves: %s", what)


__all__ = [
    "TAIL_OVERLAP_ROUTE_ID",
    "tail_overlap_taken",
    "dcp_exchange_input",
    "hand_mla_front",
    "kimi_k3_dcp_verify_exchange",
    "kimi_k3_latent_moe",
    "kimi_k3_mla_prefill_gate",
    "kimi_k3_mla_vc_output_gate",
    "kimi_k3_mla_verify_q",
    "kimi_k3_moe_front_gemm",
    "kimi_k3_moe_front_shared",
    "kimi_k3_moe_fused_front",
    "kimi_k3_moe_fused_front_sorted",
    "KimiK3MoeLayer",
    "SglangKimiK3",
    "latent_moe_falls_back",
    "moe_layer",
    "sglang_kimi_k3",
    "mla_front_verify_reason",
]

# what the Kimi-K3 monokernel's MLA front (kimik3_mla_front) computed for an MLA attention's next absorbed core, by
# the attention module: the query as the fp8 verify kernel reads it, and the output gate's projection
_HANDED_QUERY: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_HANDED_GATE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def hand_mla_front(attn, q_packed, gate) -> None:
    """kimik3_mla_front's outputs for ``attn``'s next forward_absorb_rocm_core: its DCP target verify reads
    ``q_packed`` (float8_e4m3fn, at the kernel's head count) as it is, and the o_proj wrapper gates by ``gate``
    (``_compute_output_gate`` below): neither packs nor projects its own. The attention's gate input is set as its
    forward sets it, with no gate stream: the gate is there already."""
    _HANDED_QUERY[attn] = q_packed
    _HANDED_GATE[attn] = gate
    attn._gate_hidden_states = gate
    attn._gate_pending_stream = None


def hand_output_gate(attn, gate) -> None:
    """The output gate a layer's front launch computed, for ``attn``'s next forward_absorb_rocm_core: the o_proj
    wrapper gates by it (``_compute_output_gate`` below) instead of running g_proj. The attention's gate input is set
    as its forward sets it, with no gate stream: the gate is there already."""
    _HANDED_GATE[attn] = gate
    attn._gate_hidden_states = gate
    attn._gate_pending_stream = None


def mla_front_verify_reason(attn, forward_batch) -> str | None:
    """Why ``attn``'s absorbed core would not read a query hand_mla_front left in this step: an sglang whose
    backend the packed query is not run on, or a step forward_absorb_rocm_core's DCP target verify does not take
    (``_dcp_verify_core_taken``); else None."""
    if not _packed_query_route_installed():
        return f"the packed verify query runs on sglang {', '.join(_PACKED_QUERY_VERSIONS)}"
    if not _dcp_verify_core_taken(attn, forward_batch, None, None, None):
        return "not a DCP target verify the route takes"
    return None


@api(KIMI_K3_LATENT_MOE)
def kimi_k3_latent_moe(
    hidden_states,
    front_weight,
    correction_bias,
    w1,
    w1_scale,
    w2,
    w2_scale,
    shared_w2,
    topk=16,
    latent=None,
    shared=None,
): ...


@api(KIMI_K3_MLA_VC_OUTPUT_GATE)
def kimi_k3_mla_vc_output_gate(latent, vc_weight, gate, output=None, fp32_sigmoid=False): ...


@api(KIMI_K3_MLA_VERIFY_Q)
def kimi_k3_mla_verify_q(q_nope, q_pe, q, storage="row_major"): ...


@api(KIMI_K3_MOE_FRONT_GEMM)
def kimi_k3_moe_front_gemm(x, weight, out_dtype=None, out=None): ...


class KimiK3MoeLayer:
    """sglang 1.0.0's KimiK3MoE as the MoE routes read it: what the layer keeps under sglang's private
    names, each read from the layer when the route reads it (``moe_layer``)."""

    def __init__(self, moe):
        self.moe = moe

    @property
    def a8w4_moe_min_tokens(self):
        """The fewest tokens sglang's own A8W4 experts take, or None."""
        return self.moe._a8w4_moe_min_tokens

    @property
    def a8w4_moe_max_tokens(self):
        """The most tokens sglang's own A8W4 experts take."""
        return self.moe._a8w4_moe_max_tokens

    @property
    def prefill_up_proj_cols(self):
        """The routed up projection's column split for long prefills, or None."""
        return self.moe._prefill_up_proj_cols

    def row_sharded_tail_eligible(self, num_tokens, has_prefix):
        """Whether sglang takes its row-sharded tail for the batch."""
        return self.moe._row_sharded_tail_eligible(num_tokens, has_prefix)

    @property
    def defer_routed_cast_eligible(self):
        """Whether the front is the fp32 one whose routed input the SiTU launch casts."""
        return self.moe._defer_routed_cast_eligible

    @property
    def route_quant_fuse_eligible(self):
        """Whether sglang fuses the routing into the routed input's quantization."""
        return self.moe._route_quant_fuse_eligible

    @property
    def fused_latent_tail_eligible(self):
        """Whether sglang may take its fused latent tail."""
        return self.moe._fused_latent_tail_eligible

    @property
    def front_weight(self):
        """The merged front weight [shared gate | up, router, latent], or None."""
        return self.moe._front_w

    @property
    def front_sizes(self):
        """The merged front's column counts, in its order."""
        return self.moe._front_sizes

    def forward_routed(self, hidden_states, router_logits, routed_input, latent):
        """sglang's top-k and routed experts, writing the experts' latent rows into ``latent``."""
        return self.moe._forward_routed(hidden_states, router_logits, routed_input, latent)

    def reduce_latent_and_shared(self, buf):
        """sglang's all-reduce of both partial sums."""
        return self.moe._reduce_latent_and_shared(buf)

    def latent_norm(self, latent):
        """sglang's norm of the reduced latent rows."""
        return self.moe._latent_norm(latent)

    def column_tail_and_next_read(self, latent, shared, prefix_sum):
        """sglang's column-split tail with the next attention's read, or None."""
        return self.moe._column_tail_and_next_read(latent, shared, prefix_sum)


def moe_layer(moe) -> KimiK3MoeLayer:
    """``moe`` (sglang 1.0.0's KimiK3MoE) as the MoE routes read it."""
    return KimiK3MoeLayer(moe)


class SglangKimiK3:
    """sglang 1.0.0's module-level names the MoE routes use, under sglang's private names, each looked up
    when the route uses it (``sglang_kimi_k3``)."""

    @property
    def topk_uses_aiter(self):
        """Whether sglang's top-k takes aiter's path (where biased_grouped_topk_gpu asks route_radix4)."""
        from sglang.srt.layers.moe import topk

        return topk._use_aiter

    @property
    def up_proj_column_split_min_tokens(self):
        """The fewest tokens of a batch sglang's routed up projection splits by columns."""
        from sglang.srt.models.kimi_k3_amd import moe

        return moe._UP_PROJ_COLUMN_SPLIT_MIN_TOKENS

    def add3(self, up, shared, prefix_sum, prefetch_bc):
        """sglang's sum of the routed up projection, the shared output and the residual prefix."""
        from sglang.srt.models import kimi_k3

        return kimi_k3._add3(up, shared, prefix_sum, prefetch_bc=prefetch_bc)


_SGLANG_KIMI_K3 = SglangKimiK3()


def sglang_kimi_k3() -> SglangKimiK3:
    """sglang 1.0.0's module-level names the MoE routes use."""
    return _SGLANG_KIMI_K3


# KimiK3MoE._fused_front off an fp32 front calls _k3_bf16_gemm(hidden_states, _front_w, out_dtype=torch.float32)
@sglang_route("sglang.srt.models.kimi_k3._k3_bf16_gemm", versions=("1.0.0",))
def _k3_bf16_gemm(x, weight, out=None, out_dtype=None):
    """Kimi-K3.1's MoE front to fp32: the op at the row counts a kernel of AKLR's serves, each measured against
    what _k3_bf16_gemm runs there (aiter's FlyDSL tile where aiter's table tunes the shape, torch.mm elsewhere);
    any other row count falls back to sglang's own. A bf16 output, an output given (the shared experts' down),
    the cutedsl backend and a graph mode or config that keeps MoE calls on sglang (deterministic inference among
    them, moe_blocks.runtime_falls_back, as the block routes) stay sglang's."""
    import torch

    if (
        out is not None
        or out_dtype != torch.float32
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or moe_blocks.runtime_falls_back()
    ):
        return FallbackReason.OUT_OF_CONTRACT
    from sglang.srt.layers.quantization.unquant import get_bf16_gemm_backend

    if get_bf16_gemm_backend().is_cutedsl():
        return FallbackReason.OUT_OF_CONTRACT
    return kimi_k3_moe_front_gemm(x=x, weight=weight, out_dtype=torch.float32)


@api(KIMI_K3_MLA_PREFILL_GATE)
def kimi_k3_mla_prefill_gate(q, k, v, gate, qo_indptr, sm_scale=192**-0.5, max_seq_len=8192, output=None): ...


@api(KIMI_K3_DCP_VERIFY_EXCHANGE)
def kimi_k3_dcp_verify_exchange(
    part, lse, empty, gate=None, tp_size=1, base_e=True, out=None, storage="strided_rows"
): ...


@sglang_route("sglang.srt.models.kimi_k3.KimiK3MoE._forward_fused", versions=("1.0.0",))
def _forward_fused(self, hidden_states, *, prefix_sum):
    """The front, routing, routed and shared experts as one op writing both partial sums into
    the buffer sglang all-reduces; then sglang's all-reduce, latent norm, up projection and
    tail add, as its single-collective branch runs them. A prefill block of
    ``TAIL_ROWS_MIN`` to ``TAIL_ROWS_MAX`` rows whose collectives kimi_k3_reduce_scatter and
    kimi_k3_all_gather serve runs the tail on this rank's eighth of the rows instead
    (``_tail_on_rows``), off the op's partial sums or, where the op does not serve, sglang's."""
    return _latent_moe_block(self, hidden_states, prefix_sum, hip=False)


@sglang_route("sglang.srt.models.kimi_k3.KimiK3MoE._forward_fused_hip", versions=("1.0.0",))
def _forward_fused_hip(self, hidden_states, *, prefix_sum):
    """_forward_fused as sglang runs it on gfx950 (KimiK3MoEHipMixin): the op's partial sums, then the tail the
    block takes there, sglang's: its row-sharded tail, its column-split up projection, or the single all-reduce
    with the next layer's attention read or the fused latent tail. The tail on this rank's eighth of the rows by
    kimi_k3_reduce_scatter and kimi_k3_all_gather is taken as on _forward_fused, but for a block whose residual
    the decoder layer handed on this rank's rows or whose stream the next layers read on them. A block of the fp32
    front, which kimi_k3_latent_moe does not take (latent_moe_falls_back), is ``_fp32_front_forward``'s; one it
    hands back of the tail's rows still takes the tail on this rank's rows off sglang's partial sums where that
    serves, the only part of the block such a block can take.

    A block sglang runs on its row-shard tail goes ahead of both, where ``tail_overlap_taken``: the same launches,
    with the reduce-scatter of the shared experts' sums on the MoE side stream beside the routed experts."""
    if tail_overlap_taken(self, hidden_states, prefix_sum):
        return _row_sharded_tail_overlapped(self, hidden_states, prefix_sum)
    if moe_layer(self).defer_routed_cast_eligible:
        out = _fp32_front_forward(self, hidden_states, prefix_sum)
        if (
            not isinstance(out, FallbackReason)
            or not TAIL_ROWS_MIN <= hidden_states.shape[0] <= TAIL_ROWS_MAX
        ):
            return out
    return _latent_moe_block(self, hidden_states, prefix_sum, hip=True)


# A route with no op behind it: AKLR_DISABLE takes this id and leaves the block to the code below it.
TAIL_OVERLAP_ROUTE_ID = "kimi_k3_moe_tail_overlap@1.0"
# the only rows taken, a prefill step of one or two 8192-token chunks: the two it is measured at
TAIL_OVERLAP_ROWS = (8192, 16384)


def tail_overlap_taken(moe, hidden_states, prefix_sum) -> bool:
    """Whether a block runs sglang's row-sharded tail here with the shared sums' reduce-scatter beside the routed
    experts: the blocks sglang's own _row_sharded_tail takes (gfx950 prefill, no K3 all-reduce fusion, a residual to
    add) of exactly ``TAIL_OVERLAP_ROWS`` rows, run eagerly (there is a side stream: not under graph capture),
    with sglang's A8W4 experts run by sglang's own functions, and shared sums too large for AITER's custom collective,
    which the latent's may be on too (two of them at a time would share its buffers). Not a block this module's tail
    on a rank's rows would take (``_tail_on_rows``), nor a layer on sglang's row-sharded front
    (SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_ROUTED_FRONT), which overlaps the two itself."""
    import torch

    num_tokens = hidden_states.shape[0]
    if (
        num_tokens not in TAIL_OVERLAP_ROWS
        or prefix_sum is None
        or TAIL_OVERLAP_ROUTE_ID in env.disabled_contracts()
    ):
        return False
    # Kimi-K3.1-Pro's daily recipe has its layers on sglang's row-sharded front
    if getattr(moe, "_row_front_on", False):
        return False
    if not moe_layer(moe).row_sharded_tail_eligible(num_tokens, True) or moe_blocks.runtime_falls_back():
        return False
    # a residual handed on this rank's rows, or a stream left on them, is not the tail on rows' (_latent_moe_block)
    if not moe._row_stream and prefix_sum.shape[0] == num_tokens and _tail_on_rows_taken(moe, num_tokens):
        return False
    from sglang.srt.models.kimi_k3_amd import moe as hip_moe
    from sglang.srt.runtime_context import get_parallel

    if hip_moe._eager_side_stream() is None or not _experts_run_by_sglang(moe, num_tokens):
        return False
    rows = -(-num_tokens // moe.tp_size) * moe.tp_size
    shared_sums = torch.empty(rows, hidden_states.shape[1], dtype=hidden_states.dtype, device="meta")
    return not _aiter_takes(get_parallel().tp_group, shared_sums)


def _aiter_takes(group, rows) -> bool:
    """Whether sglang's reduce-scatter of ``rows`` on ``group`` may run AITER's custom collective (the predicate
    GroupCoordinator._maybe_aiter_reduce_scatter asks, over-approximated), else RCCL."""
    comm = getattr(group, "ca_comm", None)
    return comm is not None and not getattr(comm, "disabled", True) and bool(comm.should_custom_ar(rows))


def _experts_run_by_sglang(moe, num_tokens: int) -> bool:
    """Whether the batch's routed experts are sglang's A8W4 grouped GEMMs through sglang's own functions, none of them
    hooked: what ``_routed_experts`` runs launch by launch."""
    names = ("_forward_routed", "_forward_routed_a8w4", "_run_a8w4")
    if any(hasattr(getattr(type(moe), name, None), "__wrapped__") for name in names):
        return False
    layer = moe_layer(moe)
    fewest = layer.a8w4_moe_min_tokens
    return fewest is not None and fewest <= num_tokens <= layer.a8w4_moe_max_tokens


def _routed_experts(moe, hidden_states, router_logits, routed_input, latent, release):
    """sglang 1.0.0's top-k, _forward_routed_a8w4 and k3_a8w4_moe, launch by launch with the same arguments, and
    ``release()`` once the gate-up GEMM is launched, so that what it launches runs beside the down GEMM and the top-k
    reduce. A routed input those GEMMs do not take runs sglang's experts whole, with ``release()`` after them."""
    import torch

    if not (routed_input.dtype == torch.bfloat16 and routed_input.is_contiguous()):
        moe_layer(moe).forward_routed(hidden_states, router_logits, routed_input, latent)
        release()
        return
    from sglang.kernels.ops.moe.k3_a8w4_gfx950 import (
        _DOWN_SEG_BLOCKS,
        _Y_CHUNK_COLS,
        _down,
        _gateup,
        _module,
        _sort_routes,
        pick_block_m,
        quant_mxfp8,
    )

    topk_output = moe.topk(hidden_states, router_logits)
    topk_ids, topk_weights = topk_output.topk_ids.to(torch.int32), topk_output.topk_weights.to(torch.float32)
    experts = moe.experts
    num_experts = experts.w13_weight.shape[0]
    block_m = pick_block_m(routed_input.shape[0], topk_ids.shape[1], num_experts)
    sorted_ids, expert_ids, num_valid = _sort_routes(
        topk_ids, topk_weights, num_experts=num_experts, hidden=routed_input.shape[1], block_m=block_m
    )
    a, a_scale = quant_mxfp8(routed_input)
    inter, inter_scale = _gateup(
        a,
        a_scale,
        experts.w13_weight,
        experts.w13_weight_scale,
        sorted_ids,
        expert_ids,
        num_valid,
        block_m=block_m,
        beta=experts.moe_runner_config.gemm1_alpha,
        linear_beta=experts.moe_runner_config.gemm1_clamp_limit,
    )
    release()
    y, pos = _down(
        inter,
        inter_scale,
        experts.w2_weight,
        experts.w2_weight_scale,
        sorted_ids,
        expert_ids,
        num_valid,
        topk_weights,
        block_m=block_m,
        seg_blocks=_DOWN_SEG_BLOCKS,
    )
    _module().reduce(y, topk_weights, pos, latent, _Y_CHUNK_COLS)


def _row_sharded_tail_overlapped(moe, hidden_states, prefix_sum):
    """sglang 1.0.0's _forward_fused_hip on its row-sharded tail, for a block ``tail_overlap_taken``: the
    reduce-scatter of the shared experts' partial sums starts on the MoE side stream once the routed experts' gate-up
    GEMM is launched, beside their down GEMM and top-k reduce, ahead of the latent's on the current stream. The same
    launches on the same tensors, in another order."""
    import torch
    from sglang.kernels.ops.activation import situ_and_mul
    from sglang.srt.models.kimi_k3 import _k3_bf16_gemm
    from sglang.srt.models.kimi_k3_amd import moe as hip_moe
    from sglang.srt.runtime_context import get_parallel

    num_tokens, hidden_size = hidden_states.shape
    tp_group = get_parallel().tp_group
    shared_experts, layer = moe.shared_experts, moe_layer(moe)
    defer_cast = layer.defer_routed_cast_eligible
    gate_up, router_logits, routed_input = moe._fused_front(hidden_states, cast_routed=not defer_cast)
    if defer_cast and not hip_moe._vector_aligned(routed_input):
        defer_cast, routed_input = False, routed_input.to(hidden_states.dtype)

    # the flat [latent | shared] buffer of rows padded to a multiple of TP, and each rank's rows of the sums
    latent_dim = moe.moe_hidden_size
    rows = -(-num_tokens // moe.tp_size) * moe.tp_size
    buf = hidden_states.new_empty(rows * (latent_dim + hidden_size))
    latent_rows = buf[: rows * latent_dim].view(rows, latent_dim)
    shared_rows = buf[rows * latent_dim :].view(rows, hidden_size)
    latent, shared_output = latent_rows[:num_tokens], shared_rows[:num_tokens]
    if rows > num_tokens:
        latent_rows[num_tokens:].zero_()
        shared_rows[num_tokens:].zero_()
    latent_sum = latent_rows.new_empty(rows // moe.tp_size, latent_dim)
    shared_sum = shared_rows.new_empty(rows // moe.tp_size, hidden_size)

    if defer_cast:
        routed_bf16 = torch.empty(routed_input.shape, dtype=shared_output.dtype, device=routed_input.device)
        act = situ_and_mul(
            gate_up,
            None,
            shared_experts.act_fn.beta,
            shared_experts.act_fn.linear_beta,
            (routed_input, routed_bf16),
        )
        routed_input = routed_bf16
    else:
        act = shared_experts.act_fn(gate_up)

    def shared_reduce_scatter():
        tp_group.reduce_scatter_tensor(shared_sum, shared_rows)

    _k3_bf16_gemm(act, shared_experts.down_proj.weight, out=shared_output)
    side = hip_moe._eager_side_stream()
    _serves(
        f"the MoE row-sharded tail of {num_tokens} rows with its shared reduce-scatter on the side stream"
    )
    _routed_experts(
        moe,
        hidden_states,
        router_logits,
        routed_input,
        latent,
        lambda: hip_moe._run_on_side_stream(side, shared_reduce_scatter),
    )
    tp_group.reduce_scatter_tensor(latent_sum, latent_rows)
    torch.cuda.current_stream().wait_stream(side)
    return moe._row_tail(latent_sum, shared_sum, num_tokens, prefix_sum)


def _latent_moe_block(moe, hidden_states, prefix_sum, *, hip: bool):
    """KimiK3MoE._forward_fused (``hip``: _forward_fused_hip) with kimi_k3_latent_moe for its partial sums."""
    if moe_blocks.runtime_falls_back():
        return FallbackReason.OUT_OF_CONTRACT
    num_tokens, hidden_size = hidden_states.shape
    # once the ranks have agreed the collectives do not serve, sglang's single all-reduce
    on_rows = _tail_on_rows_taken(moe, num_tokens) and TAIL_OPS.get(hidden_states.device, True)
    # gfx950: sglang's own tail on a rank's rows (padded to the TP size), and its column-split up projection
    row_sharded, up_proj_cols = False, None
    if hip:
        from sglang.srt.models.kimi_k3_amd import moe as hip_moe

        on_rows = (
            on_rows and not moe._row_stream and (prefix_sum is None or prefix_sum.shape[0] == num_tokens)
        )
        row_sharded = moe._row_sharded_tail_eligible(num_tokens, prefix_sum is not None)
        if num_tokens >= hip_moe._UP_PROJ_COLUMN_SPLIT_MIN_TOKENS and not row_sharded:
            up_proj_cols = moe._prefill_up_proj_cols
    op_falls_back = latent_moe_falls_back(moe)
    if op_falls_back and not on_rows:
        return FallbackReason.OUT_OF_CONTRACT
    latent_dim = moe.moe_hidden_size

    def padded_to(tp_size):
        return num_tokens + -num_tokens % tp_size

    # on a rank's rows the block is padded to a multiple of the TP size with zero rows, which the
    # reduce-scatter carries and the all-gather's slice drops
    padded = padded_to(TAIL_TP_SIZE if on_rows else moe.tp_size if row_sharded else 1)
    buf, latent_all, shared_all = _partial_sums(hidden_states, padded, latent_dim)
    tail = _tail_calls(latent_all, shared_all) if on_rows else None
    if tail is not None and not _tail_collectives(*tail):
        # the ranks' first block: the collectives do not serve
        tail, on_rows = None, False
        if op_falls_back:
            return FallbackReason.OUT_OF_CONTRACT
        if padded != padded_to(moe.tp_size if row_sharded else 1):
            padded = padded_to(moe.tp_size if row_sharded else 1)
            buf, latent_all, shared_all = _partial_sums(hidden_states, padded, latent_dim)
    if padded > num_tokens:
        latent_all[num_tokens:].zero_()
        shared_all[num_tokens:].zero_()
    latent = latent_all[:num_tokens]
    shared = shared_all[:num_tokens]
    out = FallbackReason.OUT_OF_CONTRACT
    if not op_falls_back:
        experts = moe.experts
        out = kimi_k3_latent_moe(
            hidden_states=hidden_states,
            front_weight=moe._front_w,
            correction_bias=moe.gate.e_score_correction_bias,
            w1=experts.w13_weight,
            w1_scale=experts.w13_weight_scale,
            w2=experts.w2_weight,
            w2_scale=experts.w2_weight_scale,
            shared_w2=moe.shared_experts.down_proj.weight,
            topk=moe.topk.topk_config.top_k,
            latent=latent,
            shared=shared,
        )
    if isinstance(out, FallbackReason):
        if not on_rows:
            return out
        _sglang_partial_sums(moe, hidden_states, latent, shared)
    if on_rows:
        if "tail_on_rows" not in _SEEN:
            _SEEN.add("tail_on_rows")
            _LOGGER.info("aklr kimi_k3 MoE tail on a rank's eighth of %d rows", num_tokens)
        if padded > num_tokens and "tail_on_padded_rows" not in _SEEN:
            _SEEN.add("tail_on_padded_rows")
            _LOGGER.info(
                "aklr kimi_k3 MoE tail on a rank's eighth of %d rows padded to %d", num_tokens, padded
            )
        return _tail_on_rows(moe, *tail, prefix_sum, num_tokens)
    if row_sharded:
        return moe._row_sharded_tail(latent_all, shared_all, num_tokens, prefix_sum)
    if up_proj_cols is not None:
        return moe._column_split_tail(latent, shared, prefix_sum, cols=up_proj_cols)
    return _all_reduce_tail(moe, buf, hidden_states, prefix_sum, hip=hip)


def _partial_sums(hidden_states, rows, latent_dim):
    """The flat buffer of ``rows`` rows sglang all-reduces, allocated as sglang allocates it (in symmetric memory
    where its TP group's allocations are), and its halves: (buf, the routed experts' latent rows, the shared
    experts' rows)."""
    from sglang.srt.models import kimi_k3

    hidden_size = hidden_states.shape[1]
    with kimi_k3.use_symmetric_memory(
        kimi_k3.get_parallel().tp_group, disabled=not kimi_k3.is_allocation_symmetric()
    ):
        buf = hidden_states.new_empty(rows * (latent_dim + hidden_size))
    return (
        buf,
        buf[: rows * latent_dim].view(rows, latent_dim),
        buf[rows * latent_dim :].view(rows, hidden_size),
    )


def _all_reduce_tail(moe, buf, hidden_states, prefix_sum, *, hip: bool):
    """sglang's single all-reduce of the partial sums in ``buf`` (``_partial_sums``' of the block's rows) and the
    tail after it: on gfx950 (``hip``) the one _hip_latent_tail takes where it takes one, else the latent norm, the
    up projection and the add of the shared output and the residual prefix."""
    layer = moe_layer(moe)
    num_tokens, hidden_size = hidden_states.shape
    latent_numel = num_tokens * moe.moe_hidden_size
    buf = layer.reduce_latent_and_shared(buf)
    latent = buf[:latent_numel].view(num_tokens, moe.moe_hidden_size)
    shared = buf[latent_numel:].view(num_tokens, hidden_size)
    if hip:
        stream = _hip_latent_tail(moe, latent, shared, prefix_sum)
        if stream is not None:
            return stream
    up, _ = moe.routed_expert_up_proj(layer.latent_norm(latent))
    return sglang_kimi_k3().add3(up, shared, prefix_sum, prefetch_bc=True)


def _hip_latent_tail(moe, latent, shared, prefix_sum):
    """_forward_fused_hip's tail after the single all-reduce where it is not the plain one: the column-parallel tail
    whose all-gather stages the next layer's attention read, or the fused latent tail kernel; else None."""
    layer = moe_layer(moe)
    if moe.next_attn_read is not None:
        stream = layer.column_tail_and_next_read(latent, shared, prefix_sum)
        if stream is not None:
            return stream
    if not layer.fused_latent_tail_eligible:
        return None
    from sglang.srt.models.kimi_k3_amd import moe as hip_moe

    tail, up_weight = hip_moe.kimi_k3_latent_tail_hip, moe.routed_expert_up_proj.weight
    if not tail.supports_latent_tail(latent, up_weight, shared, prefix_sum):
        return None
    norm = moe.routed_expert_norm
    return tail.k3_latent_tail(latent, norm.weight, norm.variance_epsilon, up_weight, shared, prefix_sum)


# A prefill block's rows from which the MoE tail runs on a rank's eighth of them: ATOM's floor for the same split
# (_MOE_ROW_SHARD_MIN_TOKENS); the daily recipe's blocks are 8192 or 16384 rows.
TAIL_ROWS_MIN = 4096
# the most rows the collectives' contracts take (n_tokens), the block padded
TAIL_ROWS_MAX = 65536
TAIL_TP_SIZE = 8
# the sglang release whose partial sums _sglang_partial_sums repeats
_TAIL_ROWS_VERSIONS = ("1.0.0",)


def _tail_on_rows_taken(moe, num_tokens: int) -> bool:
    """Whether the MoE tail runs on this rank's eighth of the rows: an eager block of
    TAIL_ROWS_MIN to TAIL_ROWS_MAX rows (padded) at TP8 on sglang 1.0.0's single-collective branch (no K3 all-reduce
    fusion), with a latent norm and an unquantized up projection."""
    import torch
    from sglang.srt.layers.communication import k3_ar_fusion
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    return (
        TAIL_ROWS_MIN <= num_tokens <= TAIL_ROWS_MAX - (-num_tokens % TAIL_TP_SIZE)
        and parallel.tp_size == TAIL_TP_SIZE
        and parallel.tp_group.world_size == TAIL_TP_SIZE
        and parallel.moe_ep_size == 1
        and not torch.cuda.is_current_stream_capturing()
        and not k3_ar_fusion.enabled()
        and moe.shared_experts is not None
        and moe.routed_expert_norm is not None
        and moe.routed_expert_up_proj is not None
        and type(moe.routed_expert_up_proj.quant_method).__name__ == "UnquantizedLinearMethod"
        and sglang_version_matches(sglang_version(), _TAIL_ROWS_VERSIONS)
    )


def _sglang_partial_sums(moe, hidden_states, latent, shared) -> None:
    """sglang 1.0.0's _forward_fused (and _forward_fused_hip) up to its single collective: the merged front, then the
    shared experts into ``shared`` and the routed ones into ``latent``, both TP-partial. (_forward_fused_hip's cast
    of the routed input riding the shared SiTU launch gives the same bf16 values as the front's own.)"""
    gate_up, router_logits, routed_input = moe._fused_front(hidden_states)
    moe._forward_shared(gate_up, shared)
    moe._forward_routed(hidden_states, router_logits, routed_input, latent)


def _tail_calls(latent, shared) -> tuple[dict, dict]:
    """The tail's reduce-scatter and all-gather calls on the padded partial sums: their outputs, a rank's rows and
    the gathered block."""
    rows = latent.shape[0] // TAIL_TP_SIZE
    latent_rows = latent.new_empty(rows, latent.shape[1])
    shared_rows = shared.new_empty(rows, shared.shape[1])
    rs = {"latent": latent, "shared": shared, "latent_out": latent_rows, "shared_out": shared_rows}
    rs |= {"tp_size": TAIL_TP_SIZE, "codec": TAIL_CODEC}
    ag = {
        "inp": shared_rows,
        "out": shared.new_empty(shared.shape),
        "tp_size": TAIL_TP_SIZE,
        "codec": TAIL_CODEC,
    }
    return rs, ag


def _tail_on_rows(moe, rs, ag, prefix_sum, num_tokens):
    """The tail of sglang's single-collective branch with the latent norm and the up projection
    on this rank's eighth of the rows: the [latent | shared] partial sums, padded to a multiple
    of the TP size, reduce-scattered by row, bf16(up + shared) on the rank's rows, gathered,
    the first ``num_tokens`` rows kept, then the pending prefix added, the roundings of sglang's
    _add3. A call a collective declines (every rank alike: the same shapes, the same kernels)
    runs torch.distributed's over the TP device group instead (sglang's group all-gather writes
    zeros in its warm-up)."""
    import torch.distributed as dist
    from sglang.srt.runtime_context import get_parallel

    tp = get_parallel().tp_group
    latent_rows, shared_rows, out = rs["latent_out"], rs["shared_out"], ag["out"]
    if isinstance(kimi_k3_reduce_scatter(**rs), FallbackReason):
        dist.reduce_scatter_tensor(latent_rows, rs["latent"], group=tp.device_group)
        dist.reduce_scatter_tensor(shared_rows, rs["shared"], group=tp.device_group)
    up, _ = moe.routed_expert_up_proj(moe._latent_norm(latent_rows))
    tail_rows = up + shared_rows
    if isinstance(kimi_k3_all_gather(**(ag | {"inp": tail_rows})), FallbackReason):
        dist.all_gather_into_tensor(out, tail_rows, group=tp.device_group)
    failstop.check(out.device, tp.cpu_group)
    out = out[:num_tokens]
    return out if prefix_sum is None else out + prefix_sum


# the wire format of the tail's reduce-scatter and all-gather (kimi_k3_reduce_scatter, kimi_k3_all_gather)
TAIL_CODEC = "int8"
# by device: whether every rank serves both collectives and set their groups up; their groups
TAIL_OPS: dict = {}
TAIL_GROUPS: dict = {}
# an in-kernel wait gives up after this long (the kernels' own 10 s; a prefill rank can be late by more)
_TAIL_WAIT_SECONDS = 600


def _tail_collectives(rs: dict, ag: dict) -> bool:
    """Whether the tail's collectives run as kimi_k3_reduce_scatter and kimi_k3_all_gather, decided once a device
    by every rank of the TP group alike (their kernels wait on each other inside): each rank asks its dispatcher
    with the call's tensors (the ops serve any row count) and the ranks agree over the TP group's CPU group; then
    the serving kernels' groups are set up through their runtimes, and the ranks agree they all were. Else the
    MoE runs sglang's single all-reduce (``_forward_fused``)."""
    import importlib

    import torch.distributed as dist
    from sglang.srt.runtime_context import get_parallel

    device = rs["latent"].device
    if device in TAIL_OPS:
        return TAIL_OPS[device]
    tp = get_parallel().tp_group
    packages, why = [], ""
    for op, call in ((kimi_k3_reduce_scatter, rs), (kimi_k3_all_gather, ag)):
        served = op.serving(**call)
        if isinstance(served, FallbackReason):
            why = f"{op.__name__}: {served.value}"
            break
        packages.append(served.misc["module_name"].rpartition(".")[0])
    verdicts = [None] * tp.world_size
    dist.all_gather_object(verdicts, (why, tuple(packages)), group=tp.cpu_group)
    why = next((w for w, _ in verdicts if w), "")
    if not why and len({p for _, p in verdicts}) != 1:
        why = "the ranks' dispatchers serve the collectives with different kernels"
    ok = not why
    if ok:
        for package in packages:
            if (device, package) not in TAIL_GROUPS:
                runtime = importlib.import_module(f"{package}.runtime")
                TAIL_GROUPS[(device, package)] = runtime.setup(
                    tp.cpu_group, tp.rank_in_group, tp.world_size, device
                )
        groups = [TAIL_GROUPS[(device, package)] for package in packages]
        set_up = [None] * tp.world_size
        dist.all_gather_object(set_up, all(group is not None for group in groups), group=tp.cpu_group)
        ok = all(set_up)
        why = "" if ok else "a rank's collective group could not be set up"
        for group in groups if ok else ():
            group.wait_seconds = max(group.wait_seconds, _TAIL_WAIT_SECONDS)
            failstop.watch(group, device)
    TAIL_OPS[device] = ok
    if ok:
        _LOGGER.info(
            "aklr kimi_k3 MoE tail on rows: kimi_k3_reduce_scatter / kimi_k3_all_gather (%s) by %s",
            TAIL_CODEC,
            ", ".join(packages),
        )
    else:
        _LOGGER.warning("aklr kimi_k3 MoE tail on rows not taken, sglang's all-reduce: %s", why)
    return ok


def _fp32_front_forward(self, hidden_states, prefix_sum):
    """The block on sglang 1.0.0's gfx950 path (KimiK3MoE._forward_fused_hip) with the fp32 front and the SiTU
    launch that casts the routed input, which Kimi-K3 and Kimi-K3.1 both take there with AITER (_front_fp32,
    _defer_routed_cast_eligible): its front as one op where one serves the batch (``_fused_front``), then sglang's
    experts, its all-reduce and the tail it takes after it, by its own methods. Every other batch is sglang's own
    forward, whose front GEMM and SiTU launch reach AKLR by their own routes (_k3_bf16_gemm,
    _forward_shared_casting_routed): a batch of sglang's own A8W4 experts (from 2048 tokens) or of its column-split
    or row-sharded tails, a graph mode or config that keeps MoE calls on sglang, and a batch the front op does not
    take. No op is asked for the whole layer."""
    layer = moe_layer(self)
    num_tokens = hidden_states.shape[0]
    a8w4_from = layer.a8w4_moe_min_tokens
    if (
        (a8w4_from is not None and num_tokens >= a8w4_from)
        or (
            num_tokens >= sglang_kimi_k3().up_proj_column_split_min_tokens
            and layer.prefill_up_proj_cols is not None
        )
        or layer.row_sharded_tail_eligible(num_tokens, prefix_sum is not None)
        or moe_blocks.runtime_falls_back()
    ):
        return FallbackReason.OUT_OF_CONTRACT
    return _fused_front(self, hidden_states, prefix_sum)


@api(KIMI_K3_MOE_FUSED_FRONT)
def kimi_k3_moe_fused_front(
    x,
    front_weight,
    correction_bias,
    shared_w2,
    routed_input,
    topk_weights,
    topk_ids,
    renormalize,
    beta=4.0,
    linear_beta=25.0,
    routed_scaling_factor=1.0,
    shared_out=None,
): ...


@api(KIMI_K3_MOE_FUSED_FRONT_SORTED)
def kimi_k3_moe_fused_front_sorted(
    x,
    front_weight,
    correction_bias,
    shared_w2,
    routed_input,
    topk_weights,
    topk_ids,
    moe_out,
    sorted_token_ids,
    sorted_weights,
    sorted_expert_ids,
    num_valid_ids,
    m_indices,
    reverse_sorted,
    renormalize,
    beta=4.0,
    linear_beta=25.0,
    routed_scaling_factor=1.0,
    shared_out=None,
): ...


# set where sglang's top-k did not take a routing the fused front staged: the front is sglang's from then on
_FUSED_FRONT_OFF = [False]
# set where aiter did not take a sort the fused front registered: the front leaves the sort to aiter from then on
_FRONT_SORT_OFF = [False]
# the arrays of aiter's BM = 16 sort of the routes, under the names aiter.presorted_moe registers them by
_FRONT_SORT = (
    "sorted_token_ids",
    "sorted_weights",
    "sorted_expert_ids",
    "num_valid_ids",
    "m_indices",
    "reverse_sorted",
)


def _front_said(line: str) -> None:
    """Log a line of the fused front's once per process."""
    if line not in _SEEN:
        _SEEN.add(line)
        _LOGGER.warning("aklr kimi_k3 fused MoE front %s", line)


def _front_sort(rows, operands, n_experts):
    """The front's launch as kimi_k3_moe_fused_front_sorted would make it for these operands of
    kimi_k3_moe_fused_front: (aiter's presort module, what to register with it) where that op takes the call and
    aiter would take its sort, else None. The registration is the launch's six sorted arrays, unwritten here,
    under aiter's names, and the routing and sizes they are of; aiter's own check of it (match_presorted_moe:
    pointers, sizes, dtypes) is asked here, before anything runs, with the block of aiter's presort."""
    import torch

    max_rows = KIMI_K3_MOE_FUSED_FRONT_SORTED.axes["n_tokens"].hi
    if _FRONT_SORT_OFF[0] or rows > max_rows:
        return None
    try:
        from aiter import presorted_moe
    except ImportError:  # an aiter before its presort API
        return None
    ids, weights = operands["topk_ids"], operands["topk_weights"]
    topk, block = ids.shape[1], presorted_moe.PRESORTED_MOE_BLOCK_M
    sort_rows = presorted_moe.aux_sort_capacity(rows, topk, n_experts, block)
    sizes = (sort_rows, sort_rows, sort_rows // block, 2, sort_rows, rows * topk)
    sort = {
        name: torch.empty(
            size, dtype=torch.float32 if name == "sorted_weights" else torch.int32, device=ids.device
        )
        for name, size in zip(_FRONT_SORT, sizes, strict=True)
    }
    # the experts' output rows are of the buffer allocated once an op takes the call: rows as wide and of their
    # dtype stand for them where the op is asked, in memory of their own (a call whose outputs share bytes is
    # outside the contract)
    reason = kimi_k3_moe_fused_front_sorted.fallback_reason(
        **operands, **sort, moe_out=torch.empty_like(operands["routed_input"])
    )
    if reason is not None:
        _front_said(f"leaves the routes' sort to aiter at {rows} rows: {reason.value}")
        return None
    registration = {
        **sort,
        "topk_ids_ptr": ids.data_ptr(),
        "topk_weights_ptr": weights.data_ptr(),
        "M": rows,
        "block_m": block,
        "num_experts": n_experts,
        "topk": topk,
    }
    if (
        presorted_moe.match_presorted_moe(
            registration, ids, weights, block_m=block, num_experts=n_experts, topk=topk
        )
        is None
    ):
        _FRONT_SORT_OFF[0] = True
        _LOGGER.error(
            "aklr kimi_k3 fused MoE front: aiter would not take the launch's sort of the routes at %d rows (its "
            "own line says why); the sort is aiter's from now on",
            rows,
        )
        return None
    return presorted_moe, registration


def _fused_front(self, hidden_states, prefix_sum):
    """The layer's front as one op (kimi_k3_moe_fused_front: sglang's fp32 front GEMM and
    kimi_k3_moe_front_shared in one launch), then sglang's experts through its own _forward_routed, its
    all-reduce and its tail. The launch writes no router logits: the routing it computed is staged for the
    top-k call _forward_routed makes on the logits it is handed (layers.moe_topk), an unwritten tensor here,
    and a call whose top-k did not take it is handed back whole. The top-k is route_radix4 (Kimi-K3.1), or
    aiter's biased_grouped_topk (Kimi-K3, SGLANG_K3_RADIX4_TOPK off) at FUSED_FRONT_AITER_ROWS, whose kernel
    routes as that does and where aiter's experts sort their own routes. Where
    kimi_k3_moe_fused_front_sorted takes the call the same launch also sorts the routes for aiter's BM = 16
    experts and zeroes their output: the sort is registered with aiter for the fused_moe call _forward_routed
    makes (aiter.presorted_moe), and nothing stays registered when _forward_routed returns or raises. Where the
    layer is not the op's or no front op takes the batch: why, before anything ran."""
    import torch
    from sglang.kernels.ops.moe import moe_route_radix4

    from aklr.plugins.sglang.layers.moe_topk import api as moe_topk_api

    rows = hidden_states.shape[0]
    layer = moe_layer(self)
    config, shared = self.topk.topk_config, self.shared_experts
    aiter_rows = rows in FUSED_FRONT_AITER_ROWS
    if (
        _FUSED_FRONT_OFF[0]
        # the merged fp32 front of [shared gate | up, router, latent] (the route asked for that branch of
        # _forward_fused_hip), then the SiTU launch that casts the routed input
        or layer.front_weight is None
        or tuple(layer.front_sizes)
        != (2 * shared.down_proj.weight.shape[1], self.experts.num_experts, self.moe_hidden_size)
        or shared.down_proj.weight.dtype != layer.front_weight.dtype
        or not hidden_states.is_contiguous()
        or (_front_shared_aiter_falls_back(self) if aiter_rows else _front_shared_falls_back(self))
    ):
        return FallbackReason.OUT_OF_CONTRACT
    operands = {
        "x": hidden_states,
        "front_weight": layer.front_weight,
        "correction_bias": config.correction_bias,
        "shared_w2": shared.down_proj.weight,
        **_front_shared_scalars(self),
        # the outputs the op does not allocate: the routed experts' input rows and the routing
        "routed_input": hidden_states.new_empty((rows, self.moe_hidden_size)),
        "topk_weights": torch.empty((rows, config.top_k), dtype=torch.float32, device=hidden_states.device),
        "topk_ids": torch.empty((rows, config.top_k), dtype=torch.int32, device=hidden_states.device),
    }
    # asked first, so that a call no op serves allocates no symmetric buffer
    presort = None if aiter_rows else _front_sort(rows, operands, self.experts.num_experts)
    if presort is None:
        reason = kimi_k3_moe_fused_front.fallback_reason(**operands)
        if reason is not None:
            _front_said(f"stands aside at {rows} rows: {reason.value}")
            return reason
    # the router logits' place: sglang's top-k checks and hands on a tensor of them, which no launch reads
    logits = hidden_states.new_empty((rows, self.experts.num_experts), dtype=torch.float32)
    if not aiter_rows and not moe_route_radix4.covered(
        logits, config.correction_bias, config.top_k, config.num_expert_group, config.topk_group
    ):
        _front_said(f"stands aside at {rows} rows: sglang's top-k would not route them through route_radix4")
        return FallbackReason.OUT_OF_CONTRACT
    buf, latent, shared_out = _partial_sums(hidden_states, rows, self.moe_hidden_size)
    routed, weights, ids = operands["routed_input"], operands["topk_weights"], operands["topk_ids"]
    if presort is None:
        out = kimi_k3_moe_fused_front(**operands, shared_out=shared_out)
    else:
        presorted_moe, registration = presort
        out = kimi_k3_moe_fused_front_sorted(
            **operands,
            **{name: registration[name] for name in _FRONT_SORT},
            moe_out=latent,
            shared_out=shared_out,
        )
    if isinstance(out, FallbackReason):
        _front_said(f"stands aside at {rows} rows: {out.value}")
        return out
    stage = moe_topk_api.stage_kimi_k3_aiter_routing if aiter_rows else moe_topk_api.stage_kimi_k3_routing
    stage(
        logits,
        config.correction_bias,
        weights,
        ids,
        operands["renormalize"],
        operands["routed_scaling_factor"],
    )
    is_sort_left = False
    if presort is not None:
        # the launch zeroed the experts' output rows, which aiter's second stage then accumulates into as they are
        presorted_moe.register_presorted_moe(
            {**registration, "moe_buf_zeroed": True, "moe_buf_ptr": latent.data_ptr()}
        )
    try:
        layer.forward_routed(hidden_states, logits, routed, latent)
    finally:
        if presort is not None:
            # aiter's fused_moe takes a registration off as it starts: one still there was not for any call
            is_sort_left = presorted_moe.pop_presorted_moe() is not None
    if is_sort_left:
        _FRONT_SORT_OFF[0] = True
        _LOGGER.error(
            "aklr kimi_k3 fused MoE front: the experts did not reach aiter's fused_moe at %d rows, for which the "
            "launch sorted the routes; the sort is left out from now on",
            rows,
        )
    if not moe_topk_api.staged_routing_taken():
        _FUSED_FRONT_OFF[0] = True
        _LOGGER.error(
            "aklr kimi_k3 fused MoE front: sglang's top-k did not take the routing the launch computed at %d "
            "rows; this call and every later one are sglang's own",
            rows,
        )
        return FallbackReason.OUT_OF_CONTRACT
    served = "sglang's front GEMM and kimi_k3_moe_front_shared"
    if presort is not None:
        served = "sglang's front GEMM, kimi_k3_moe_front_shared and aiter's sort of the routes"
    _front_said(f"serves {rows} rows: one launch for {served}")
    return _all_reduce_tail(self, buf, hidden_states, prefix_sum, hip=True)


def latent_moe_falls_back(moe) -> bool:
    """Whether ``moe`` runs other than as kimi_k3_latent_moe takes it: the bf16 fused front of
    [shared gate_up | router | latent down], sigmoid routing with a bias over every expert, no
    scaling, SiTU 4 / 25 experts of MXFP4 weights on aiter's a8w4 path, a bf16 shared down
    projection, and the single all-reduce of both partial sums."""
    from sglang.srt.layers.communication import k3_ar_fusion
    from sglang.srt.runtime_context import get_parallel

    experts, shared = moe.experts, moe.shared_experts
    return (
        not moe._eligible_for_fused_front
        or moe._front_fp32
        or moe._front_w is None
        or tuple(moe._front_sizes)
        != (2 * shared.down_proj.weight.shape[1], experts.num_experts, moe.moe_hidden_size)
        or k3_ar_fusion.enabled()
        # experts on a8w4 hold the gate-up-interleaved layout the op takes
        or not _a8w4()
        or get_parallel().moe_ep_size != 1
        or moe.num_shared_experts is None
        or type(shared.act_fn).__name__ != "SituAndMul"
        or (shared.act_fn.beta, shared.act_fn.linear_beta) != (4.0, 25.0)
        or shared.down_proj.weight.dtype != moe._front_w.dtype
        or _topk_falls_back(moe.topk)
        or _experts_fall_back(experts)
        or moe.routed_expert_norm is None
        or moe.routed_expert_up_proj is None
        or type(moe.routed_expert_up_proj.quant_method).__name__ != "UnquantizedLinearMethod"
    )


def _a8w4() -> bool:
    from sglang.srt.layers.quantization import mxfp4

    return mxfp4._aiter_situ_uses_gu_interleaved_weights()


def _topk_falls_back(topk) -> bool:
    """Whether ``topk`` routes other than by sigmoid score plus the bias over one group, its
    weights renormalized and unscaled."""
    config = topk.topk_config
    return (
        not config.use_grouped_topk
        or (config.num_expert_group or 1) != 1
        or (config.topk_group or 1) != 1
        or config.custom_routing_function is not None
        or config.scoring_func != "sigmoid"
        or config.correction_bias is None
        or not config.renormalize
        or moe_blocks.fused_shared_experts(config) != 0
        or config.routed_scaling_factor not in (None, 1.0)
        or config.apply_routed_scaling_factor_on_output
        or topk.waterfill_balancer is not None
        or topk.enable_waterfill
    )


def _experts_fall_back(experts) -> bool:
    """Whether ``experts`` run other than as SiTU on aiter's fused_moe over MXFP4 weights at
    sglang's standard dispatch."""
    if (
        type(experts).__name__ != "FusedMoE"
        or type(experts.quant_method).__name__ != "Mxfp4MoEMethod"
        or type(experts.dispatcher).__name__ != "StandardDispatcher"
        or experts.reduce_results
    ):
        return True
    method, config = experts.quant_method, experts.moe_runner_config
    runner = getattr(method, "runner", None)
    return (
        runner is None
        or not runner.runner_backend.is_aiter()
        or config.activation != "situ"
        or (config.gemm1_alpha, config.gemm1_clamp_limit) != (4.0, 25.0)
        or config.gate_up_interleaved
        or config.apply_router_weight_on_input
        or config.no_combine
        or method.with_bias
        # the op takes the experts at their sizes, unpadded
        or getattr(method, "hidden_pad", 0)
        or getattr(method, "intermediate_pad", 0)
    )


@sglang_route("sglang.srt.models.kimi_k3.KimiK3MLAAttention.forward_absorb_rocm_core", versions=("1.0.0",))
def _forward_absorb_rocm_core(
    self,
    q_pe,
    k_pe,
    q_nope_out,
    k_nope,
    forward_batch,
    zero_allocator,
    positions,
    topk_indices,
    llama_4_scaling,
    q_nope_unabsorbed=None,
):
    """The absorbed MLA core of a Kimi-K3 layer. On a plain attention backend (its last branch):
    sglang's attention, then the value absorption and the output gate as one op in place of
    rocm_absorb_v_bmm and the o_proj wrapper's gate, then o_proj. A DCP target verify on the aiter
    backend (its second branch): the query packed for the fp8 kernel by one op, the rest sglang's; or
    the query the layer's MLA front handed over (hand_mla_front) as it is."""
    handed = _HANDED_QUERY.pop(self, None)
    if handed is not None:
        if not _dcp_verify_core_taken(self, forward_batch, topk_indices, llama_4_scaling, q_nope_unabsorbed):
            raise RuntimeError(
                "Kimi-K3 MLA front: its query reached a core other than the DCP target verify's"
            )
        return _dcp_verify_core(self, q_pe, k_pe, q_nope_out, k_nope, forward_batch, q_packed=handed)
    if _dcp_verify_core_taken(self, forward_batch, topk_indices, llama_4_scaling, q_nope_unabsorbed):
        return _dcp_verify_core(self, q_pe, k_pe, q_nope_out, k_nope, forward_batch)
    if _absorb_core_falls_back(self, forward_batch, llama_4_scaling, q_nope_unabsorbed):
        return FallbackReason.OUT_OF_CONTRACT
    import torch

    tokens, heads, rank = q_nope_out.shape[0], self.num_local_heads, self.kv_lora_rank
    vc_weight = self.w_vc.transpose(1, 2)
    stand_ins = {
        "latent": q_nope_out.new_empty((tokens, heads, rank)),
        "gate": q_nope_out.new_empty((tokens, heads * vc_weight.shape[1])),
    }
    reason = kimi_k3_mla_vc_output_gate.fallback_reason(**stand_ins, vc_weight=vc_weight)
    if reason is not None:
        return reason
    q = torch.cat([q_nope_out, q_pe], dim=-1)
    k = torch.cat([k_nope, k_pe], dim=-1)
    latent = self.attn_mqa(q, k, k_nope, forward_batch, save_kv_cache=True).view(-1, heads, rank)
    # the op reads dense rows, and sglang's aiter backend hands 12 heads as a slice of the 16 it pads them to
    gated = _vc_gated(self, latent.contiguous(), vc_weight, "in the plain absorbed core")
    if gated is None:
        from sglang.srt.models.deepseek_common.attention_forward_methods import forward_mla_rocm

        # sglang's value absorption; its o_proj wrapper applies the gate, still pending
        gated = forward_mla_rocm.rocm_absorb_v_bmm(self, latent)
    output, _ = self.o_proj(gated)
    return output


def _dcp_verify_core_taken(attn, forward_batch, topk_indices, llama_4_scaling, q_nope_unabsorbed) -> bool:
    """Whether forward_absorb_rocm_core runs its aiter DCP branch for a target verify whose
    backend takes the asm cp round-robin kernel (it reads no verify window) with a
    float8_e4m3fn query, without the branches after it that the route leaves to sglang
    (autotune's dummy run, LoRA on kv_b, the DeepGEMM value absorption, the indexer's top-k
    hand-over)."""
    if (
        not forward_batch.forward_mode.is_target_verify()
        or attn.dcp_size <= 1
        or not _packed_query_route_installed()
    ):
        return False
    import torch
    from sglang.srt.layers.attention import aiter_backend
    from sglang.srt.layers.logits_processor import get_in_autotune_dummy_run
    from sglang.srt.models.deepseek_common.attention_forward_methods import forward_mla_rocm
    from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mha import (
        resolve_attn_backend,
    )
    from sglang.srt.models.deepseek_common.utils import FORWARD_ABSORB_CORE_ATTENTION_BACKENDS

    metadata = getattr(resolve_attn_backend(forward_batch), "forward_metadata", None)
    checks = (
        ("attention backend", attn.current_attention_backend in FORWARD_ABSORB_CORE_ATTENTION_BACKENDS),
        ("not aiter", not forward_mla_rocm._use_aiter),
        ("not the DCP decode phase", not attn.is_dcp_mla_decode_phase(forward_batch)),
        ("indexer top-k", topk_indices is not None or attn.next_skip_topk is not None),
        ("llama 4 scaling", llama_4_scaling is not None),
        ("unabsorbed query", q_nope_unabsorbed is not None),
        ("DeepGEMM absorption", attn.use_deep_gemm_bmm),
        (
            "LoRA on kv_b",
            forward_mla_rocm._SGLANG_EXPERIMENTAL_LORA_OPTI or forward_mla_rocm.is_kv_b_lora_active(attn),
        ),
        ("autotune's dummy run", get_in_autotune_dummy_run()),
        ("no asm cp round-robin verify", not getattr(metadata, "use_asm_cprr_verify", False)),
        # the backend casts the query to its fp8 type, float8_e4m3fn on gfx950
        ("fp8 type", aiter_backend.fp8_dtype != torch.float8_e4m3fn),
    )
    failed = [name for name, bad in checks if bad]
    if failed:
        _once(f"DCP target verify left to sglang: {', '.join(failed)}")
    return not failed


@functools.cache
def _packed_query_route_installed() -> bool:
    """Whether the installed sglang is one whose backend hands a packed query to the kernel through
    _forward_verify_asm_cprr below: the core's DCP branch packs the query only there."""
    return sglang_version_matches(sglang_version(), _PACKED_QUERY_VERSIONS)


def _dcp_verify_core(attn, q_pe, k_pe, q_nope_out, k_nope, forward_batch, q_packed=None):
    """forward_absorb_rocm_core's aiter DCP branch for a target verify: the query as the fp8
    kernel reads it (float8_e4m3fn, at the kernel's head count) from one op, where sglang
    concatenates it in bf16 and the backend casts and pads it, and which
    _forward_verify_asm_cprr below hands to the kernel as it is; no verify window, which the
    asm cp round-robin kernel does not read; then sglang's steps as it runs them, the partials
    going to the all-to-all's pack as the backend returns them (it takes any strides).
    ``q_packed``: that query already, which the layer's MLA front computed (q_nope_out and q_pe are
    then not read)."""
    import torch
    from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mha import (
        resolve_attn_backend,
    )

    heads = attn.num_local_heads * attn.dcp_size
    kernel_heads = resolve_attn_backend(forward_batch).forward_metadata.cprr_kernel_heads or heads
    if q_packed is not None:
        width = attn.kv_lora_rank + attn.qk_rope_head_dim
        if tuple(q_packed.shape[1:]) != (kernel_heads, width) or q_packed.dtype != torch.float8_e4m3fn:
            raise RuntimeError(
                f"Kimi-K3 MLA front: its query {tuple(q_packed.shape)} {q_packed.dtype}, the verify kernel reads "
                f"[tokens, {kernel_heads}, {width}] float8_e4m3fn"
            )
        return _dcp_verify_tail(attn, q_packed, k_pe, k_nope, forward_batch)
    tokens = q_nope_out.shape[0]

    def decline(reason: str) -> None:
        _once(
            f"DCP target verify's query: {reason} at q_nope {tuple(q_nope_out.shape)} {q_nope_out.dtype} "
            f"strides {q_nope_out.stride()}, q_pe {tuple(q_pe.shape)} {q_pe.dtype} strides "
            f"{q_pe.stride()}, {kernel_heads} kernel heads"
        )

    operands = {"q_nope": _head_rows(q_nope_out), "q_pe": _head_rows(q_pe), "storage": "strided_rows"}
    if operands["q_nope"] is None or operands["q_pe"] is None:
        decline("heads unevenly apart")
        return FallbackReason.OUT_OF_CONTRACT
    q = q_nope_out.new_empty(
        (tokens, kernel_heads, q_nope_out.shape[2] + q_pe.shape[2]), dtype=torch.float8_e4m3fn
    )
    q = kimi_k3_mla_verify_q(**operands, q=q)
    if isinstance(q, FallbackReason):
        decline(q.value)
        return q
    return _dcp_verify_tail(attn, q, k_pe, k_nope, forward_batch)


def _dcp_verify_tail(attn, q, k_pe, k_nope, forward_batch):
    """The DCP target verify from its packed query on: the KV write and the kernel, sglang's; then the heads'
    exchange and merge, the value absorption with the output gate, and o_proj. The exchange is
    kimi_k3_dcp_verify_exchange where AKLR serves it (``_exchange_plan``), the empty-shard masking in it: below the
    rows its projected-first schema serves, on the merged latent, then kimi_k3_mla_vc_output_gate where AKLR serves
    it; from them on, every head's partial projected by its W_UV first (one bmm over the group's heads: the merge is
    linear) and the values exchanged with the gate, a quarter of the bytes and no absorption after it. Where AKLR
    serves neither, sglang's steps as it runs them: its own projection before the merge where it takes one
    (``_dcp_project_before_merge``), else the partials going to the all-to-all's pack as the backend returns them (it
    takes any strides)."""
    from sglang.srt.layers.dcp import cp_lse_ag_out_rs_mla, dcp_a2a_lse_reduce
    from sglang.srt.layers.dcp.layout import is_mla_dcp_lse_base_on_e
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc
    from sglang.srt.model_executor.forward_context import get_kv_layers
    from sglang.srt.models.deepseek_common.attention_forward_methods import forward_mla_rocm
    from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mha import (
        resolve_attn_backend,
    )
    from sglang.srt.runtime_context import get_parallel

    get_kv_layers().layer(attn.attn_mqa.layer_id).store_mla(
        attn.attn_mqa, KVWriteLoc.for_batch(forward_batch), k_nope, k_pe
    )
    parallel = get_parallel()
    base_e = is_mla_dcp_lse_base_on_e(attn.current_attention_backend)
    backend = resolve_attn_backend(forward_batch)
    plan = _exchange_plan(attn, q.shape[0], base_e, parallel, backend.forward_metadata)
    if plan is not None:
        # the exchange masks the empty shards' rows as it pushes them: the backend's verify leaves them
        _UNMASKED[backend] = True
    try:
        attn_output, lse = attn.attn_mqa_for_dcp_decode(q, None, None, forward_batch, save_kv_cache=False)
    finally:
        _UNMASKED.pop(backend, None)
    attn_output = attn_output.view(-1, attn.num_local_heads * attn.dcp_size, attn.kv_lora_rank)
    if plan is not None and plan.weights is not None:
        projected = _project_first_by_op(attn, attn_output, lse, plan)
        if projected is None:
            projected = _project_first(attn, attn_output, lse, plan)
        output, _ = attn.o_proj(projected)
        return output
    if plan is not None:
        plan.call["part"] = dcp_exchange_input(plan.call["part"], attn_output)
        plan.call["lse"] = dcp_exchange_input(plan.call["lse"], lse)
        attn_output = _exchanged(plan)
    elif attn._dcp_project_before_merge():
        # every head's partial projected by the group's W_UV (sglang's own replica), then the values exchanged
        projected = dcp_a2a_lse_reduce(
            attn._dcp_project_partials(attn_output),
            lse.contiguous(),
            parallel.dcp_group,
            is_lse_base_on_e=base_e,
            comm_backend=parallel.dcp_comm_backend,
        )
        output, _ = attn.o_proj(projected.flatten(1, 2))
        return output
    elif parallel.dcp_comm_backend in ("a2a", "fi_a2a"):
        attn_output = dcp_a2a_lse_reduce(
            attn_output,
            lse,
            parallel.dcp_group,
            is_lse_base_on_e=base_e,
            comm_backend=parallel.dcp_comm_backend,
        )
    else:
        attn_output = cp_lse_ag_out_rs_mla(attn_output, lse, parallel.dcp_group, is_lse_base_on_e=base_e)
        attn_output = attn_output.transpose(0, 1)
    attn_output = attn_output.view(-1, attn.num_local_heads, attn.kv_lora_rank)
    gated = _vc_output_gate(attn, attn_output)
    if gated is not None:
        output, _ = attn.o_proj(gated)
        return output
    output, _ = attn.o_proj(forward_mla_rocm.rocm_absorb_v_bmm(attn, attn_output))
    return output


# every rank's W_UV of an MLA attention, [the group's heads, kv_lora_rank, v_head_dim] in rank order, by the
# attention: gathered at the first eager step whose exchange projects first (False: not to be had, _gather_w_uv)
_GROUP_W_UV: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
# those weights as mla_v_project_lse and mla_v_project take them, [heads, v_head_dim, kv_lora_rank] dense, by the
# gathered tensor
_W_UV_ROWS = WeakTensorKeyDictionary()
# the backends whose next DCP target verify leaves its empty-shard masking to kimi_k3_dcp_verify_exchange
_UNMASKED: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
# the exchange's calls served outside a graph capture, (device, rows, kind, base_e): each once, on every rank alike,
# which warms it for the captures; an eager call after that is sglang's
_EXCHANGE_WARMED: set = set()


class _Plan(NamedTuple):
    """kimi_k3_dcp_verify_exchange's call for a DCP target verify, its buffers allocated (the partials and LSEs
    filled once the verify returns them, the gate once it is computed), and the group's W_UV where it projects
    first."""

    call: dict
    weights: object


def _exchange_plan(attn, rows, base_e, parallel, metadata) -> _Plan | None:
    """kimi_k3_dcp_verify_exchange's call for this DCP target verify, or None where sglang's exchange runs: another
    comm backend, no empty-shard rows from the asm cp round-robin verify, a DCP group that is not the default
    group's ranks in order (the launch's peer memory is the default group's), or a call AKLR does not serve; and an
    eager call of rows and kind served eagerly once already. Projected first (the values with the gate) where a gate
    is pending and AKLR serves it, else on the latent. Every rank decides alike: by the step's rows, the call's
    shapes, the group, whether a graph is being captured and the dispatcher's verdict (every rank loads the same
    schemas and warms the same calls)."""
    import torch
    import torch.distributed as dist

    group = parallel.dcp_group
    empty = getattr(metadata, "cprr_empty_rows", None)
    if parallel.dcp_comm_backend != "a2a":
        _once(f"DCP verify exchange left to sglang: the {parallel.dcp_comm_backend} comm backend")
        return None
    if empty is None or empty.shape[0] < rows:
        _once("DCP verify exchange left to sglang: no empty-shard rows of the asm cp round-robin verify")
        return None
    if not dist.is_initialized() or list(group.ranks) != list(range(dist.get_world_size())):
        _once("DCP verify exchange left to sglang: a DCP group other than the default group's ranks")
        return None
    capturing = torch.cuda.is_current_stream_capturing()
    local, width, v_dim = attn.num_local_heads, attn.kv_lora_rank, attn.w_vc.shape[-1]
    heads, device = local * group.world_size, attn.w_vc.device

    def call(dim, gated):
        def empty_of(*shape, dtype=torch.bfloat16):
            return torch.empty(shape, dtype=dtype, device=device)

        return {
            "part": empty_of(rows, heads, dim),
            "lse": empty_of(rows, heads, dtype=torch.float32),
            "empty": empty[:rows],
            **({"gate": empty_of(rows, local, dim)} if gated else {}),
            "tp_size": group.world_size,
            "base_e": base_e,
            "out": empty_of(rows, local, dim),
            "storage": "strided_rows",  # the verify's partials and LSEs are slices at a padded head count
        }

    gated = _gate_pending(attn) and _bf16_value_path(attn)
    kinds = (("projected first", call(v_dim, True)),) if gated else ()
    for kind, exchange in (*kinds, ("latent", call(width, False))):
        reason = kimi_k3_dcp_verify_exchange.fallback_reason(**exchange)
        if reason is not None:
            _once(f"kimi_k3_dcp_verify_exchange ({kind}) at {rows} rows: {reason.value}")
            continue
        weights = None
        if "gate" in exchange:
            weights = _GROUP_W_UV.get(attn)
            if weights is None and not capturing:
                weights = _gather_w_uv(attn, group, heads)
            if weights is None or weights is False:
                _once(
                    f"kimi_k3_dcp_verify_exchange ({kind}): the group's W_UV is not as the bmm takes it, or its "
                    "gather did not hold every rank's"
                )
                continue
        key = (device, rows, kind, base_e)
        if not capturing:
            if key in _EXCHANGE_WARMED:
                return None  # served eagerly once already: an eager call is sglang's
            _EXCHANGE_WARMED.add(key)
        _serves(f"kimi_k3_dcp_verify_exchange ({kind}) at {rows} rows{'' if capturing else ', eagerly once'}")
        return _Plan(exchange, weights)
    return None


def _gate_pending(attn) -> bool:
    """Whether ``attn``'s o_proj wrapper has a gate to apply: sglang sets the gate input (and the wrapper) only on an
    attention with the output gate (mla_use_output_gate)."""
    return getattr(attn, "use_output_gate", False) and attn._gate_hidden_states is not None


def _bf16_value_path(attn) -> bool:
    """Whether rocm_absorb_v_bmm takes ``attn``'s value absorption on its bf16 W_UV as it is (no scale) and hands an
    unquantized o_proj its bf16 output, as the ops in its place compute it."""
    import torch

    return (
        attn.w_vc.dtype == torch.bfloat16
        and isinstance(attn.w_scale, (int, float))
        and attn.w_scale == 1.0
        and attn.o_proj.weight.dtype == torch.bfloat16
    )


def _gather_w_uv(attn, group, heads):
    """Every rank's W_UV of ``attn`` in rank order, [heads, kv_lora_rank, v_head_dim] bf16, kept for the attention;
    False (kept too: no later step asks again) where some rank's is not [heads / ranks, kv_lora_rank, v_head_dim],
    as the bmm takes it, or the gather did not bring some rank's own heads back as it sent them. Collective: every
    rank's exchange plan asks at the same eager step.

    The gather runs over torch.distributed's default group, whose ranks are the DCP group's in order
    (_exchange_plan checks), not over sglang's GroupCoordinator: the eager steps that ask are sglang's CUDA-graph
    warm-ups, inside graph_capture, where its all_gather_into_tensor takes aiter's custom all-gather and, the
    stream not capturing, only zeroes the output."""
    import torch
    import torch.distributed as dist

    mine = attn.w_vc.contiguous()
    local = heads // group.world_size
    if tuple(mine.shape) != (local, attn.kv_lora_rank, attn.w_vc.shape[-1]):
        _GROUP_W_UV[attn] = False
        return False
    weights = mine.new_empty((heads, *mine.shape[1:]))
    dist.all_gather_into_tensor(weights, mine)
    start = dist.get_rank() * local
    held = torch.tensor([int(torch.equal(weights[start : start + local], mine))], dtype=torch.int32)
    held = held.to(mine.device)
    dist.all_reduce(held, op=dist.ReduceOp.MIN)
    if not bool(held.item()):
        weights = False
    _GROUP_W_UV[attn] = weights
    if weights is not False:
        # copied here, where every attention's eager step comes: the route serves an eager exchange of a row count once
        # a process, for whichever attention asks first, and a captured step cannot copy. Finished before it is kept,
        # so every stream reads it whole.
        rows = weights.transpose(1, 2).contiguous()
        if rows.is_cuda:
            torch.cuda.current_stream(rows.device).synchronize()
        _W_UV_ROWS[weights] = rows
    return weights


def dcp_exchange_input(buffer, tensor):
    """``tensor`` as kimi_k3_dcp_verify_exchange's part or lse where the launch reads it in place of ``buffer``,
    which the call was planned with (the same shape, dtype and device, its rows dense, apart by a row or more, each
    starting on a 16-byte boundary): no copy launched. Else ``tensor`` copied into ``buffer``."""
    if (
        tensor.shape == buffer.shape
        and tensor.dtype == buffer.dtype
        and tensor.device == buffer.device
        and tensor.stride(-1) == 1
        and (tensor.dim() == 2 or tensor.stride(1) == tensor.shape[2])
        and tensor.stride(0) >= tensor.shape[1] * tensor.stride(1)
        and tensor.data_ptr() % 16 == 0
        and tensor.stride(0) * tensor.element_size() % 16 == 0
    ):
        return tensor
    buffer.copy_(tensor)
    return buffer


def _exchanged(plan: _Plan):
    """The exchange's out on a call every rank decided to serve: this rank declining it now would leave the others
    waiting in the launch, so it raises instead."""
    out = kimi_k3_dcp_verify_exchange(**plan.call)
    if isinstance(out, FallbackReason):
        raise RuntimeError(
            f"kimi_k3_dcp_verify_exchange declined ({out.value}) a DCP verify every rank decided to serve: the "
            "other ranks wait in the launch"
        )
    return out


def _project_first(attn, attn_output, lse, plan: _Plan):
    """o_proj's input: every head's partial times its W_UV (one bmm over the group's heads), then the values
    exchanged and merged with the output gate in one launch."""
    import torch

    call = plan.call
    torch.bmm(attn_output.transpose(0, 1), plan.weights, out=call["part"].transpose(0, 1))
    call["lse"] = dcp_exchange_input(call["lse"], lse)
    # the o_proj wrapper gates only while _gate_hidden_states is set: the exchange takes the gate
    gate = attn._compute_output_gate(attn._gate_hidden_states)
    attn._gate_hidden_states = None
    call["gate"] = gate.contiguous().view(call["out"].shape)
    return _exchanged(plan).flatten(1)


# how the route declares attn_output's and lse's rows to mla_v_project_lse: any distance apart, which dense ones are too
_ROWS_APART = "strided_rows"


def _project_first_by_op(attn, attn_output, lse, plan: _Plan):
    """_project_first with the projection into the exchange's part by an op: mla_v_project_lse, which writes the
    exchange's LSEs too, else mla_v_project and the copy. mla_v_project reads dense partials only, so it takes a
    verify sglang does not head-pad (96 gathered heads at up to 6 tokens a request); a padded one's partials are
    slices. None where neither takes the call: nothing is consumed then, and the gate is still pending."""
    rows = _W_UV_ROWS.get(plan.weights)
    if rows is None:
        return None
    call = plan.call
    both = mla_v_project_lse(
        attn_output=attn_output,
        w_vc=rows,
        lse=lse,
        storage=_ROWS_APART,
        output=call["part"],
        lse_out=call["lse"],
    )
    if not isinstance(both, FallbackReason):
        _serves("mla_v_project_lse before the DCP verify exchange")
    else:
        alone = mla_v_project(attn_output=attn_output, w_vc=rows, output=call["part"])
        if isinstance(alone, FallbackReason):
            _once(
                f"no op before the DCP verify exchange: mla_v_project_lse {both.value}, mla_v_project {alone.value}"
            )
            return None
        _serves("mla_v_project before the DCP verify exchange")
        call["lse"].copy_(lse)
    # the o_proj wrapper gates only while _gate_hidden_states is set: the exchange takes the gate
    gate = attn._compute_output_gate(attn._gate_hidden_states)
    attn._gate_hidden_states = None
    call["gate"] = gate.contiguous().view(call["out"].shape)
    return _exchanged(plan).flatten(1)


def _vc_output_gate(attn, latent):
    """o_proj's input from the merged latent [rows, heads, kv_lora_rank] by kimi_k3_mla_vc_output_gate (the value
    absorption and the o_proj wrapper's gate in one op), as the plain backend's branch takes them; None where a gate
    is not pending or AKLR does not serve the call, for rocm_absorb_v_bmm and the wrapper's gate."""
    if not _gate_pending(attn) or not _bf16_value_path(attn):
        return None
    return _vc_gated(attn, latent, attn.w_vc.transpose(1, 2), "in the DCP target verify")


def _layout(t) -> str:
    """A tensor as a fallback reason states it: an op's key turns on its dtype, strides and data alignment."""
    return f"{tuple(t.shape)} {t.dtype} stride {tuple(t.stride())} ptr%16={t.data_ptr() % 16}"


def _vc_gated(attn, latent, vc_weight, where: str):
    """o_proj's input from ``latent`` and ``attn``'s pending gate by kimi_k3_mla_vc_output_gate, or None where the op
    does not take this latent, the gate still pending. The op is asked about dense, aligned stand-ins, which the gate
    computed here need not be: a gate the op then declines gets sglang's own value absorption and gate, so no step
    fails."""
    import torch

    rows = latent.shape[0]
    stand_in = latent.new_empty((rows, attn.num_local_heads * vc_weight.shape[1]))
    reason = kimi_k3_mla_vc_output_gate.fallback_reason(latent=latent, vc_weight=vc_weight, gate=stand_in)
    if reason is not None:
        _once(f"kimi_k3_mla_vc_output_gate {where} at {rows} rows: {reason.value} (latent {_layout(latent)})")
        return None
    gate = attn._compute_output_gate(attn._gate_hidden_states)
    attn._gate_hidden_states = None
    gated = kimi_k3_mla_vc_output_gate(latent=latent, vc_weight=vc_weight, gate=gate)
    if not isinstance(gated, FallbackReason):
        _serves(f"kimi_k3_mla_vc_output_gate {where} at {rows} rows")
        return gated
    _once(f"kimi_k3_mla_vc_output_gate {where} at {rows} rows: {gated.value} for its gate ({_layout(gate)})")
    from sglang.srt.models.deepseek_common.attention_forward_methods import forward_mla_rocm

    return forward_mla_rocm.rocm_absorb_v_bmm(attn, latent) * torch.sigmoid(gate)


def _head_rows(t):
    """t [tokens, heads, dim] as its (tokens * heads, 1, dim) rows, where a token's heads are as far
    apart as a token's last head is from the next token's first (a dense tensor, or a column slice of
    one); else None."""
    tokens, heads, dim = t.shape
    if t.stride(2) != 1 or t.stride(1) < dim or t.stride(0) != heads * t.stride(1):
        return None
    return t.as_strided((tokens * heads, 1, dim), (t.stride(1), dim, 1))


# The verify kernel's two scales, a tensor per (device, value): made once outside a graph capture,
# so that a captured layer fills none
_SCALES: dict[tuple, object] = {}


def _scale(device, value: float):
    import torch

    key = (device, float(value))
    scale = _SCALES.get(key)
    if scale is None:
        scale = torch.full((), float(value), dtype=torch.float32, device=device)
        if not torch.cuda.is_current_stream_capturing():
            if scale.is_cuda:
                # filled before it is kept: every stream (a graph capture's too) reads the cached tensor
                torch.cuda.current_stream(scale.device).synchronize()
            _SCALES[key] = scale
    return scale


@sglang_route(
    "sglang.srt.layers.attention.aiter_backend.AiterAttnBackend._forward_verify_asm_cprr", versions=("1.0.0",)
)
def _forward_verify_asm_cprr(self, q, layer, k_descale, n_rows):
    """The backend's DCP target verify. The query _dcp_verify_core packed (float8_e4m3fn at the kernel's
    head count, on the sglang of _PACKED_QUERY_VERSIONS) goes to aiter's asm cp round-robin kernel without
    the backend's cast and pad_heads, the two scales tensors made once. Any other query is
    mla_decode's dcp_target_verify: one op call, or the backend's where that declines."""
    import torch

    if q.dtype != torch.float8_e4m3fn:
        return dcp_target_verify(self, q, layer, k_descale, n_rows)
    from sglang.srt.layers.attention import aiter_backend
    from sglang.srt.runtime_context import get_parallel

    fm = self.forward_metadata
    heads = layer.tp_q_head_num
    kernel_heads = fm.cprr_kernel_heads or heads
    if tuple(q.shape) != (n_rows, kernel_heads, layer.qk_head_dim):
        return FallbackReason.OUT_OF_CONTRACT
    out = q.new_empty((n_rows, kernel_heads, layer.v_head_dim), dtype=self.input_dtype)
    _, lse = aiter_backend.mla_decode_fwd(
        q,
        self.kv_layers.read(layer.layer_id).key().view(-1, 1, 1, layer.qk_head_dim),
        out,
        fm.qo_indptr,
        fm.cprr_kv_indptr,
        fm.cprr_kv_indices,
        fm.kv_last_page_len,
        fm.max_q_len,
        sm_scale=layer.scaling,
        work_meta_data=fm.work_metadata,
        work_indptr=fm.work_indptr,
        work_info_set=fm.work_info_set,
        reduce_indptr=fm.reduce_indptr,
        reduce_final_map=fm.reduce_final_map,
        reduce_partial_map=fm.reduce_partial_map,
        q_scale=_scale(q.device, 1.0),
        kv_scale=_scale(q.device, self._resolve_fp8_kv_scale_float(layer, k_descale)),
        intra_batch_mode=self.cprr_intra_batch_mode,
        num_kv_splits=self._kernel_num_kv_splits(),
        return_lse=True,
        g_kv_indptr=fm.global_kv_indptr,
        cp_world_size=self.dcp_world_size,
        cp_rank=get_parallel().attn_dcp_rank,
        causal=True,
    )
    lse = lse.view(n_rows, kernel_heads)
    if kernel_heads != heads:
        out, lse = out[:, :heads, :], lse[:, :heads]
    return out, lse


@sglang_route(
    "sglang.srt.layers.attention.aiter_backend.AiterAttnBackend._forward_verify_dcp", versions=("1.0.0",)
)
def _forward_verify_dcp(self, q, k_window, layer, k_descale):
    """The backend's DCP target verify where _dcp_verify_tail asked it to leave the empty-shard masking to
    kimi_k3_dcp_verify_exchange, which masks those rows as it pushes them: on the asm cp round-robin kernel, its
    partials and LSEs without the backend's two masked_fill_s. Every other call is sglang's."""
    if not _UNMASKED.pop(self, False) or not self.forward_metadata.use_asm_cprr_verify:
        return FallbackReason.OUT_OF_CONTRACT
    _serves("the DCP target verify leaves its empty-shard masking to kimi_k3_dcp_verify_exchange")
    return self._forward_verify_asm_cprr(q, layer, k_descale, self.forward_metadata.local_kv_lens.shape[0])


def _absorb_core_falls_back(attn, forward_batch, llama_4_scaling, q_nope_unabsorbed) -> bool:
    """Whether ``attn`` runs a branch of forward_absorb_rocm_core other than the plain one
    (cat, attention, value absorption on bf16 weights, gated o_proj), or no gate is pending."""
    import torch
    from sglang.srt.models.deepseek_common.attention_forward_methods import forward_mla_rocm
    from sglang.srt.models.deepseek_common.utils import FORWARD_ABSORB_CORE_ATTENTION_BACKENDS

    return (
        attn.current_attention_backend in FORWARD_ABSORB_CORE_ATTENTION_BACKENDS
        or attn.dcp_size > 1
        or attn.is_dcp_mla_decode_phase(forward_batch)
        or attn._skip_rope_for_aiter_fused_mla()
        # gfx1250: prepare left the rope to the core, which fuses it with the KV write
        or attn._fuse_rope_for_gfx1250_mla(forward_batch)
        or llama_4_scaling is not None
        or q_nope_unabsorbed is not None
        or attn.next_skip_topk is not None
        or attn.use_deep_gemm_bmm
        or forward_mla_rocm._SGLANG_EXPERIMENTAL_LORA_OPTI
        or forward_mla_rocm.is_kv_b_lora_active(attn)
        or forward_mla_rocm.is_in_tc_piecewise_cuda_graph()
        or not (attn.w_scale is None or (isinstance(attn.w_scale, float) and attn.w_scale == 1.0))
        # rocm_absorb_v_bmm quantizes o_proj's input for a quantized o_proj
        or attn.o_proj.weight.dtype != torch.bfloat16
        or not getattr(attn, "use_output_gate", False)
        or attn._gate_hidden_states is None
    )


@sglang_route(
    "sglang.srt.models.kimi_k3.KimiK3MLAAttention.forward_normal_core", versions=("0.5.22", "0.5.23", "1.0.0")
)
def _forward_normal_core(self, q, k, v, forward_batch, gate=None, key_value_num_tokens=None):
    """A Kimi-K3 prefill without cached prefix on the triton backend: the attention and the
    output gate as one op in place of attn_mha and the o_proj wrapper's gate, then o_proj."""
    if gate is not None or key_value_num_tokens is not None or _prefill_falls_back(self, forward_batch):
        return FallbackReason.OUT_OF_CONTRACT
    import torch
    from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mha import (
        resolve_attn_backend,
    )

    heads, tokens = self.num_local_heads, q.shape[0]
    qo_indptr = resolve_attn_backend(forward_batch).forward_metadata.qo_indptr
    q, k = q.view(tokens, heads, -1), k.view(tokens, heads, -1)
    v = v.view(tokens, heads, -1)
    arguments = {
        "q": q,
        "k": k,
        "sm_scale": self.attn_mha.scaling,
        "max_seq_len": max(forward_batch.extend_seq_lens_cpu),
    }
    stand_ins = {
        "v": v.new_empty(v.shape),
        "gate": q.new_empty((tokens, heads * v.shape[-1])),
        "qo_indptr": qo_indptr.new_empty(qo_indptr.shape, dtype=torch.int32),
    }
    reason = kimi_k3_mla_prefill_gate.fallback_reason(**stand_ins, **arguments)
    if reason is not None:
        return reason
    gate = self._compute_output_gate(self._gate_hidden_states)
    self._gate_hidden_states = None
    gated = kimi_k3_mla_prefill_gate(
        v=v.contiguous(), gate=gate, qo_indptr=qo_indptr.to(torch.int32), **arguments
    )
    if isinstance(gated, FallbackReason):
        raise RuntimeError(f"kimi_k3_mla_prefill_gate declined after the gate: {gated}")
    output, _ = self.o_proj(gated)
    return output


def _prefill_falls_back(attn, forward_batch) -> bool:
    """Whether the call is other than a plain causal prefill without cached prefix on the
    triton backend, with an output gate pending."""
    import torch
    from sglang.srt.lora.deepseek_mla_correction import is_kv_b_lora_active
    from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mha import (
        resolve_attn_backend,
    )

    mode, layer = forward_batch.forward_mode, attn.attn_mha
    backend = resolve_attn_backend(forward_batch)
    return (
        not mode.is_extend_without_speculative()
        or torch.cuda.is_current_stream_capturing()
        or type(backend).__name__ != "TritonAttnBackend"
        or backend.enable_deterministic
        # a DFLASH draft's backend keeps q and the dots in bf16 over its FP8 cache (extend_attention_fwd's bf16_dot)
        or getattr(backend, "draft_bf16_dot", False)
        or backend.dcp_size > 1
        or forward_batch.extend_seq_lens_cpu is None
        or any(forward_batch.extend_prefix_lens_cpu or ())
        or getattr(forward_batch, "mha_one_shot", None)
        or getattr(forward_batch, "_attn_output", None) is not None
        or layer.logit_cap
        or (layer.sliding_window_size is not None and layer.sliding_window_size > -1)
        or layer.is_cross_attention
        or is_kv_b_lora_active(attn)
        or not getattr(attn, "use_output_gate", False)
        or attn._gate_hidden_states is None
        or attn.o_proj.weight.dtype != torch.bfloat16
    )


@api(KIMI_K3_MOE_FRONT_SHARED)
def kimi_k3_moe_front_shared(
    front,
    correction_bias,
    shared_w2,
    routed_input,
    topk_weights,
    topk_ids,
    renormalize,
    beta=4.0,
    linear_beta=25.0,
    routed_scaling_factor=1.0,
    shared_out=None,
): ...


# the rows kimi_k3_moe_front_shared is asked for: 256 is the most tokens its FlyDSL kernel's flags and scratch
# hold (Kimi-K3.1's decode at 48 requests of 5 tokens is 240 rows); past them the call is sglang's
_FRONT_SHARED_MAX_TOKENS = 256


@sglang_route(
    "sglang.srt.models.kimi_k3_amd.moe.KimiK3MoEHipMixin._forward_shared_casting_routed", versions=("1.0.0",)
)
def _forward_shared_casting_routed(self, gate_up, shared_output, routed_input):
    """Kimi-K3.1's decode MoE between its fp32 front GEMM and its experts on sglang 1.0.0: the SiTU, the
    routed input's cast, the routing and the shared down projection as one op on the front output gate_up and
    routed_input are columns of, up to 256 tokens (kimi_k3_moe_front_shared); the routing is staged for the
    route_radix4 call that _forward_routed makes next on the same router columns (layers.moe_topk), which
    returns it. Past 256 tokens, where the op declines, and for a layer sglang would not route through
    route_radix4, the call is sglang's."""
    import torch
    from sglang.kernels.ops.moe import moe_route_radix4

    from aklr.plugins.sglang.layers.moe_topk import api as moe_topk_api

    if (
        moe_blocks.runtime_falls_back()
        or gate_up.shape[0] > _FRONT_SHARED_MAX_TOKENS
        or not shared_output.is_contiguous()
    ):
        return FallbackReason.OUT_OF_CONTRACT
    front = _front_output(gate_up, routed_input)
    shared = self.shared_experts
    config = self.topk.topk_config
    if (
        front is None
        or front.shape[1] != gate_up.shape[1] + self.experts.num_experts + routed_input.shape[1]
        or _front_shared_falls_back(self)
        or not moe_route_radix4.covered(
            _router_columns(front, gate_up.shape[1], self.experts.num_experts),
            config.correction_bias,
            config.top_k,
            config.num_expert_group,
            config.topk_group,
        )
    ):
        return FallbackReason.OUT_OF_CONTRACT
    rows = gate_up.shape[0]
    call = {
        "front": front,
        "correction_bias": config.correction_bias,
        "routed_input": torch.empty(routed_input.shape, dtype=shared_output.dtype, device=front.device),
        "topk_weights": torch.empty((rows, config.top_k), dtype=torch.float32, device=front.device),
        "topk_ids": torch.empty((rows, config.top_k), dtype=torch.int32, device=front.device),
        **_front_shared_scalars(self),
    }
    out = kimi_k3_moe_front_shared(shared_w2=shared.down_proj.weight, shared_out=shared_output, **call)
    if isinstance(out, FallbackReason):
        return out
    _, routed, weights, ids = out
    moe_topk_api.stage_kimi_k3_routing(
        _router_columns(front, gate_up.shape[1], self.experts.num_experts),
        config.correction_bias,
        weights,
        ids,
        call["renormalize"],
        call["routed_scaling_factor"],
    )
    return routed


def _front_shared_falls_back(moe) -> bool:
    """Whether ``moe``'s shared experts and top-k are other than the front ops take (kimi_k3_moe_front_shared and
    the fused fronts): a SiTU with both soft caps, Kimi-K3's ranking (_topk_falls_back) with a float32 bias, and a
    routing sglang hands to route_radix4 and does not fuse into the routed input's quantization."""
    from sglang.kernels.ops.moe import moe_route_radix4
    from sglang.srt.layers.moe import topk as sglang_topk

    return (
        _front_shared_refuses(moe)
        # where biased_grouped_topk_gpu routes the call through route_radix4: aiter's branch with its opt-in
        or not sglang_topk.envs.SGLANG_K3_RADIX4_TOPK.get()
        or not moe_route_radix4.available()
    )


def _front_shared_aiter_falls_back(moe) -> bool:
    """_front_shared_falls_back for a routing sglang hands to aiter's biased_grouped_topk instead of
    route_radix4 (SGLANG_K3_RADIX4_TOPK off), which the fused front's kernel at FUSED_FRONT_AITER_ROWS computes as
    that does."""
    from sglang.srt.layers.moe import topk as sglang_topk

    return _front_shared_refuses(moe) or bool(sglang_topk.envs.SGLANG_K3_RADIX4_TOPK.get())


def _front_shared_refuses(moe) -> bool:
    """What either router needs of ``moe``: _front_shared_falls_back's conditions but the router's choice."""
    import torch
    from sglang.srt.layers.moe import topk as sglang_topk

    act, config = moe.shared_experts.act_fn, moe.topk.topk_config
    return (
        type(act).__name__ != "SituAndMul"
        or act.linear_beta is None
        or _topk_falls_back(moe.topk)
        or moe_layer(moe).route_quant_fuse_eligible
        # aiter's branch of biased_grouped_topk_gpu, which its opt-in JIT grouped router (any expert-group count on
        # ROCm) comes before
        or not sglang_kimi_k3().topk_uses_aiter
        or (config.num_expert_group and sglang_topk.envs.SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK.get())
        or config.correction_bias.dtype != torch.float32
    )


def _front_shared_scalars(moe) -> dict:
    """The front ops' scalars off ``moe``: its top-k's normalization and scale, its SiTU's soft caps."""
    config, act = moe.topk.topk_config, moe.shared_experts.act_fn
    return {
        "renormalize": bool(config.renormalize),
        "beta": float(act.beta),
        "linear_beta": float(act.linear_beta),
        "routed_scaling_factor": 1.0
        if config.routed_scaling_factor is None
        else float(config.routed_scaling_factor),
    }


def _front_output(gate_up, routed_input):
    """The fused front output [rows, front cols] fp32 gate_up and routed_input are the first and last columns
    of (torch.split's views, the router columns between them), dense rows; None for anything else."""
    import torch

    if not (
        gate_up.dtype == routed_input.dtype == torch.float32
        and gate_up.dim() == routed_input.dim() == 2
        and gate_up.shape[0] == routed_input.shape[0]
        and gate_up.stride(1) == routed_input.stride(1) == 1
        and gate_up.stride(0) == routed_input.stride(0)
        and gate_up.untyped_storage().data_ptr() == routed_input.untyped_storage().data_ptr()
    ):
        return None
    cols = routed_input.storage_offset() + routed_input.shape[1] - gate_up.storage_offset()
    if cols != gate_up.stride(0):
        return None
    return gate_up.as_strided((gate_up.shape[0], cols), (cols, 1), gate_up.storage_offset())


def _router_columns(front, gate_up_cols, n_routed):
    """The router logits' columns of the front output, as _fused_front's split views them."""
    return front[:, gate_up_cols : gate_up_cols + n_routed]


@sglang_route("sglang.srt.models.kimi_k3.KimiK3MLAAttention._compute_output_gate", versions=("1.0.0",))
def _compute_output_gate(self, hidden_states):
    """The output gate's projection: the one the layer's MLA front computed (hand_mla_front), else sglang's g_proj on
    ``hidden_states``."""
    gate = _HANDED_GATE.pop(self, None)
    if gate is None or gate is not hidden_states:
        return FallbackReason.OUT_OF_CONTRACT
    return gate
