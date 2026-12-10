# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import functools
import logging

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route, sglang_version, sglang_version_matches
from aklr.plugins.sglang.layers.mla_decode.api import dcp_target_verify
from aklr.plugins.sglang.models import moe_blocks
from aklr.plugins.sglang.models.kimi_k3.contract import (
    KIMI_K3_LATENT_MOE,
    KIMI_K3_MLA_PREFILL_GATE,
    KIMI_K3_MLA_VC_OUTPUT_GATE,
    KIMI_K3_MLA_VERIFY_Q,
    KIMI_K3_MOE_FRONT_GEMM,
    KIMI_K3_MOE_FRONT_SHARED,
    KIMI_K3_MOE_FRONT_SPLIT,
    KIMI_K3_MOE_FUSED_FRONT,
    KIMI_K3_MOE_FUSED_FRONT_SORTED,
)

_LOGGER = logging.getLogger(__name__)
_SEEN: set[str] = set()
# the sglang releases whose aiter backend the packed verify query was run on
_PACKED_QUERY_VERSIONS = ("0.5.23",)


def _once(reason: str) -> None:
    """Log each distinct reason a route hands a call back to sglang, once per process."""
    if reason not in _SEEN:
        _SEEN.add(reason)
        _LOGGER.warning("aklr kimi_k3 route falls back: %s", reason)


__all__ = [
    "kimi_k3_latent_moe",
    "kimi_k3_mla_prefill_gate",
    "kimi_k3_mla_vc_output_gate",
    "kimi_k3_mla_verify_q",
    "kimi_k3_moe_front_gemm",
    "kimi_k3_moe_front_shared",
    "kimi_k3_moe_front_split",
    "kimi_k3_moe_fused_front",
    "kimi_k3_moe_fused_front_sorted",
    "KimiK3MoeLayer",
    "SglangKimiK3",
    "latent_moe_falls_back",
    "moe_layer",
    "sglang_kimi_k3",
]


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
def kimi_k3_mla_vc_output_gate(latent, vc_weight, gate, output=None): ...


@api(KIMI_K3_MLA_VERIFY_Q)
def kimi_k3_mla_verify_q(q_nope, q_pe, q, storage="row_major"): ...


@api(KIMI_K3_MOE_FRONT_GEMM)
def kimi_k3_moe_front_gemm(x, weight, out_dtype=None, out=None): ...


class KimiK3MoeLayer:
    """sglang 0.5.24's KimiK3MoE as the ROCm MoE routes read it: what the layer keeps under sglang's private
    names, each read from the layer when the route reads it (``moe_layer``)."""

    def __init__(self, moe):
        self.moe = moe

    @property
    def a8w4_moe_min_tokens(self):
        """The fewest tokens sglang's own A8W4 experts take, or None."""
        return self.moe._a8w4_moe_min_tokens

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
    """``moe`` (sglang 0.5.24's KimiK3MoE) as the ROCm MoE routes read it."""
    return KimiK3MoeLayer(moe)


class SglangKimiK3:
    """sglang 0.5.24's module-level names the ROCm MoE routes use, under sglang's private names, each looked up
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

    def k3_bf16_gemm(self, x, weight, out):
        """sglang's bf16 GEMM into ``out`` (with AKLR on, through the route on it)."""
        from sglang.srt.models import kimi_k3

        return kimi_k3._k3_bf16_gemm(x, weight, out=out)


_SGLANG_KIMI_K3 = SglangKimiK3()


def sglang_kimi_k3() -> SglangKimiK3:
    """sglang 0.5.24's module-level names the ROCm MoE routes use."""
    return _SGLANG_KIMI_K3


# KimiK3MoE._fused_front off an fp32 front calls _k3_bf16_gemm(hidden_states, _front_w, out_dtype=torch.float32)
@sglang_route("sglang.srt.models.kimi_k3._k3_bf16_gemm", versions=("0.5.24.dev809",))
def _k3_bf16_gemm(x, weight, out=None, out_dtype=None):
    """Kimi-K3.1's MoE front to fp32: the op at the row counts a kernel of AKLR's serves, each measured against
    what _k3_bf16_gemm runs there (aiter's FlyDSL tile where aiter's table tunes the shape, torch.mm elsewhere);
    any other row count falls back to sglang's own. A bf16 output, an output given (the shared experts' down)
    and the cutedsl backend stay sglang's."""
    import torch

    if (
        out is not None
        or out_dtype != torch.float32
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
    ):
        return FallbackReason.OUT_OF_CONTRACT
    from sglang.srt.layers.quantization.unquant import get_bf16_gemm_backend

    if get_bf16_gemm_backend().is_cutedsl():
        return FallbackReason.OUT_OF_CONTRACT
    return kimi_k3_moe_front_gemm(x=x, weight=weight, out_dtype=torch.float32)


@api(KIMI_K3_MLA_PREFILL_GATE)
def kimi_k3_mla_prefill_gate(q, k, v, gate, qo_indptr, sm_scale=192**-0.5, max_seq_len=8192, output=None): ...


@sglang_route("sglang.srt.models.kimi_k3.KimiK3MoE._forward_fused", versions=("0.5.22", "0.5.23"))
def _forward_fused(self, hidden_states, *, prefix_sum):
    """The front, routing, routed and shared experts as one op writing both partial sums into
    the buffer sglang all-reduces; then sglang's all-reduce, latent norm, up projection and
    tail add, as its single-collective branch runs them."""
    if moe_blocks.runtime_falls_back() or latent_moe_falls_back(self):
        return FallbackReason.OUT_OF_CONTRACT
    from sglang.srt.models import kimi_k3

    num_tokens, hidden_size = hidden_states.shape
    latent_dim = self.moe_hidden_size
    latent_numel = num_tokens * latent_dim
    with kimi_k3.use_symmetric_memory(
        kimi_k3.get_parallel().tp_group, disabled=not kimi_k3.is_allocation_symmetric()
    ):
        buf = hidden_states.new_empty(latent_numel + num_tokens * hidden_size)
    experts = self.experts
    out = kimi_k3_latent_moe(
        hidden_states=hidden_states,
        front_weight=self._front_w,
        correction_bias=self.gate.e_score_correction_bias,
        w1=experts.w13_weight,
        w1_scale=experts.w13_weight_scale,
        w2=experts.w2_weight,
        w2_scale=experts.w2_weight_scale,
        shared_w2=self.shared_experts.down_proj.weight,
        topk=self.topk.topk_config.top_k,
        latent=buf[:latent_numel].view(num_tokens, latent_dim),
        shared=buf[latent_numel:].view(num_tokens, hidden_size),
    )
    if isinstance(out, FallbackReason):
        return out
    buf = self._reduce_latent_and_shared(buf)
    latent = self._latent_norm(buf[:latent_numel].view(num_tokens, latent_dim))
    up, _ = self.routed_expert_up_proj(latent)
    return kimi_k3._add3(up, buf[latent_numel:].view(num_tokens, hidden_size), prefix_sum, prefetch_bc=True)


@sglang_route(
    "sglang.srt.models.kimi_k3_amd.moe.KimiK3MoEHipMixin._forward_fused_hip", versions=("0.5.24.dev809",)
)
def _forward_fused_hip(self, hidden_states, *, prefix_sum):
    """Kimi-K3.1's MoE on sglang 0.5.24's ROCm path, to which KimiK3MoE._forward_fused hands every call: its
    front as one op where one serves the batch (``_fused_front``), then sglang's experts, its all-reduce and
    the tail it takes after it, by its own methods. Every other batch is sglang's own forward, whose front GEMM
    and SiTU launch reach AKLR by their own routes (_k3_bf16_gemm, _forward_shared_casting_routed): a batch of
    sglang's own A8W4 experts (from 2048 tokens) or of its column-split or row-sharded tails, a graph mode or
    config that keeps MoE calls on sglang, and a batch the front op does not take. No op is asked for the whole
    layer."""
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


def _latent_and_shared(moe, hidden_states):
    """The flat buffer sglang all-reduces, as _forward_fused_hip allocates it, and its two halves: (buf, the
    routed experts' latent output rows, the shared experts' output rows)."""
    from sglang.srt.models.kimi_k3_amd import moe as hip_moe

    num_tokens, hidden_size = hidden_states.shape
    latent_numel = num_tokens * moe.moe_hidden_size
    with hip_moe.use_symmetric_memory(
        hip_moe.get_parallel().tp_group, disabled=not hip_moe.is_allocation_symmetric()
    ):
        buf = hidden_states.new_empty(latent_numel + num_tokens * hidden_size)
    return (
        buf,
        buf[:latent_numel].view(num_tokens, moe.moe_hidden_size),
        buf[latent_numel:].view(num_tokens, hidden_size),
    )


def _reduce_and_tail(self, buf, hidden_states, prefix_sum):
    """sglang's all-reduce of both partial sums and the tail it takes after it, by its own methods."""
    from sglang.srt.models.kimi_k3_amd import moe as hip_moe

    layer = moe_layer(self)
    num_tokens, hidden_size = hidden_states.shape
    latent_dim = self.moe_hidden_size
    latent_numel = num_tokens * latent_dim
    buf = layer.reduce_latent_and_shared(buf)
    latent = buf[:latent_numel].view(num_tokens, latent_dim)
    shared = buf[latent_numel:].view(num_tokens, hidden_size)
    if self.next_attn_read is not None:
        stream = layer.column_tail_and_next_read(latent, shared, prefix_sum)
        if stream is not None:
            return stream
    up_weight = self.routed_expert_up_proj.weight
    if layer.fused_latent_tail_eligible and hip_moe.kimi_k3_latent_tail_hip.supports_latent_tail(
        latent, up_weight, shared, prefix_sum
    ):
        norm = self.routed_expert_norm
        return hip_moe.kimi_k3_latent_tail_hip.k3_latent_tail(
            latent, norm.weight, norm.variance_epsilon, up_weight, shared, prefix_sum
        )
    up, _ = self.routed_expert_up_proj(layer.latent_norm(latent))
    return sglang_kimi_k3().add3(up, shared, prefix_sum, prefetch_bc=True)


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


# set where sglang did not ask route_radix4 for a routing the fused front staged: the front is sglang's from then on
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
    route_radix4 call _forward_routed's top-k makes on the logits it is handed (layers.moe_topk), an unwritten
    tensor here, and a call whose top-k did not take it is handed back whole. Where
    kimi_k3_moe_fused_front_sorted takes the call the same launch also sorts the routes for aiter's BM = 16
    experts and zeroes their output: the sort is registered with aiter for the fused_moe call _forward_routed
    makes (aiter.presorted_moe), and nothing stays registered when _forward_routed returns or raises. Where the
    layer is not the op's or no front op takes the batch: why, before anything ran."""
    import torch
    from sglang.kernels.ops.moe import moe_route_radix4
    from sglang.srt.layers.moe import topk as sglang_topk

    from aklr.plugins.sglang.layers.moe_topk import api as moe_topk_api

    rows = hidden_states.shape[0]
    layer = moe_layer(self)
    config, shared = self.topk.topk_config, self.shared_experts
    if (
        _FUSED_FRONT_OFF[0]
        # the branch of _forward_fused_hip the op is of: the merged fp32 front of [shared gate | up, router,
        # latent], then the SiTU launch that casts the routed input (kimi_k3_moe_front_shared with AKLR on)
        or not layer.defer_routed_cast_eligible
        or layer.front_weight is None
        or tuple(layer.front_sizes)
        != (2 * shared.down_proj.weight.shape[1], self.experts.num_experts, self.moe_hidden_size)
        or type(shared.act_fn).__name__ != "SituAndMul"
        or (shared.act_fn.beta, shared.act_fn.linear_beta) != (4.0, 25.0)
        or shared.down_proj.weight.dtype != layer.front_weight.dtype
        or _topk_falls_back(self.topk)
        or layer.route_quant_fuse_eligible
        or not hidden_states.is_contiguous()
        # where biased_grouped_topk_gpu routes the call through route_radix4
        or not (sglang_kimi_k3().topk_uses_aiter and sglang_topk.envs.SGLANG_K3_RADIX4_TOPK.get())
        or config.correction_bias.dtype != torch.float32
        or not moe_route_radix4.available()
    ):
        return FallbackReason.OUT_OF_CONTRACT
    operands = {
        "x": hidden_states,
        "front_weight": layer.front_weight,
        "correction_bias": config.correction_bias,
        "shared_w2": shared.down_proj.weight,
        "renormalize": bool(config.renormalize),
        "beta": float(shared.act_fn.beta),
        "linear_beta": float(shared.act_fn.linear_beta),
        "routed_scaling_factor": 1.0
        if config.routed_scaling_factor is None
        else float(config.routed_scaling_factor),
        # the outputs the op does not allocate: the routed experts' input rows and the routing
        "routed_input": hidden_states.new_empty((rows, self.moe_hidden_size)),
        "topk_weights": torch.empty((rows, config.top_k), dtype=torch.float32, device=hidden_states.device),
        "topk_ids": torch.empty((rows, config.top_k), dtype=torch.int32, device=hidden_states.device),
    }
    # asked first, so that a call no op serves allocates no symmetric buffer
    presort = _front_sort(rows, operands, self.experts.num_experts)
    if presort is None:
        reason = kimi_k3_moe_fused_front.fallback_reason(**operands)
        if reason is not None:
            _front_said(f"stands aside at {rows} rows: {reason.value}")
            return reason
    # the router logits' place: sglang's top-k checks and hands on a tensor of them, which no launch reads
    logits = hidden_states.new_empty((rows, self.experts.num_experts), dtype=torch.float32)
    if not moe_route_radix4.covered(
        logits, config.correction_bias, config.top_k, config.num_expert_group, config.topk_group
    ):
        _front_said(f"stands aside at {rows} rows: sglang's top-k would not route them through route_radix4")
        return FallbackReason.OUT_OF_CONTRACT
    buf, latent, shared_out = _latent_and_shared(self, hidden_states)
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
    moe_topk_api.stage_kimi_k3_routing(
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
            "aklr kimi_k3 fused MoE front: sglang's top-k did not ask route_radix4 for the routing the launch "
            "computed at %d rows; this call and every later one are sglang's own",
            rows,
        )
        return FallbackReason.OUT_OF_CONTRACT
    served = "sglang's front GEMM and kimi_k3_moe_front_shared"
    if presort is not None:
        served = "sglang's front GEMM, kimi_k3_moe_front_shared and aiter's sort of the routes"
    _front_said(f"serves {rows} rows: one launch for {served}")
    return _reduce_and_tail(self, buf, hidden_states, prefix_sum)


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


@sglang_route(
    "sglang.srt.models.kimi_k3.KimiK3MLAAttention.forward_absorb_rocm_core", versions=("0.5.22", "0.5.23")
)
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
    backend (its second branch): the query packed for the fp8 kernel by one op, the rest sglang's."""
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
    # the o_proj wrapper gates only while _gate_hidden_states is set: the op takes the gate
    gate = self._compute_output_gate(self._gate_hidden_states)
    self._gate_hidden_states = None
    gated = kimi_k3_mla_vc_output_gate(latent=latent, vc_weight=vc_weight, gate=gate)
    if isinstance(gated, FallbackReason):
        raise RuntimeError(f"kimi_k3_mla_vc_output_gate declined after the gate: {gated}")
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


def _dcp_verify_core(attn, q_pe, k_pe, q_nope_out, k_nope, forward_batch):
    """forward_absorb_rocm_core's aiter DCP branch for a target verify: the query as the fp8
    kernel reads it (float8_e4m3fn, at the kernel's head count) from one op, where sglang
    concatenates it in bf16 and the backend casts and pads it, and which
    _forward_verify_asm_cprr below hands to the kernel as it is; no verify window, which the
    asm cp round-robin kernel does not read; then sglang's steps as it runs them, the partials
    going to the all-to-all's pack as the backend returns them (it takes any strides)."""
    import torch
    from sglang.srt.layers.dcp import cp_lse_ag_out_rs_mla, dcp_a2a_lse_reduce
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc
    from sglang.srt.model_executor.forward_context import get_token_to_kv_pool
    from sglang.srt.models.deepseek_common.attention_forward_methods import forward_mla, forward_mla_rocm
    from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mha import (
        resolve_attn_backend,
    )
    from sglang.srt.runtime_context import get_parallel

    tokens, heads = q_nope_out.shape[0], q_nope_out.shape[1]
    kernel_heads = resolve_attn_backend(forward_batch).forward_metadata.cprr_kernel_heads or heads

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
    get_token_to_kv_pool().set_mla_kv_buffer(attn.attn_mqa, KVWriteLoc.for_batch(forward_batch), k_nope, k_pe)
    attn_output, lse = attn.attn_mqa_for_dcp_decode(q, None, None, forward_batch, save_kv_cache=False)
    attn_output = attn_output.view(-1, attn.num_local_heads * attn.dcp_size, attn.kv_lora_rank)
    parallel = get_parallel()
    base_e = forward_mla.is_mla_dcp_lse_base_on_e(attn.current_attention_backend)
    if parallel.dcp_comm_backend in ("a2a", "fi_a2a"):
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
    output, _ = attn.o_proj(forward_mla_rocm.rocm_absorb_v_bmm(attn, attn_output))
    return output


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
    "sglang.srt.layers.attention.aiter_backend.AiterAttnBackend._forward_verify_asm_cprr",
    versions=("0.5.22", "0.5.23"),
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
        self.token_to_kv_pool.get_key_buffer(layer.layer_id).view(-1, 1, 1, layer.qk_head_dim),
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
    "sglang.srt.models.kimi_k3.KimiK3MLAAttention.forward_normal_core", versions=("0.5.22", "0.5.23")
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


@api(KIMI_K3_MOE_FRONT_SPLIT)
def kimi_k3_moe_front_split(
    front,
    correction_bias,
    shared_act,
    routed_input,
    topk_weights,
    topk_ids,
    renormalize,
    beta=4.0,
    linear_beta=25.0,
    routed_scaling_factor=1.0,
): ...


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
# hold (Kimi-K3.1's decode at 48 requests of 5 tokens is 240 rows); past them the split alone, then sglang's
# down projection
_FRONT_SHARED_MAX_TOKENS = 256


@sglang_route(
    "sglang.srt.models.kimi_k3_amd.moe.KimiK3MoEHipMixin._forward_shared_casting_routed",
    versions=("0.5.24.dev809",),
)
def _forward_shared_casting_routed(self, gate_up, shared_output, routed_input):
    """Kimi-K3.1's decode MoE between its fp32 front GEMM and its experts on sglang 0.5.24: the SiTU, the
    routed input's cast and the routing as one op on the front output gate_up and routed_input are columns
    of, with the shared down projection in the same op up to 256 tokens (kimi_k3_moe_front_shared) and
    sglang's own after the split past them or where that op declines; the routing is staged for the
    route_radix4 call that _forward_routed makes next on the same router columns (layers.moe_topk), which
    returns it. A layer sglang would not route through route_radix4 stays with sglang."""
    import torch
    from sglang.kernels.ops.moe import moe_route_radix4
    from sglang.srt.layers.moe import topk as sglang_topk

    from aklr.plugins.sglang.layers.moe_topk import api as moe_topk_api

    if moe_blocks.runtime_falls_back():
        return FallbackReason.OUT_OF_CONTRACT
    front = _front_output(gate_up, routed_input)
    shared = self.shared_experts
    config = self.topk.topk_config
    if (
        front is None
        or moe_layer(self).route_quant_fuse_eligible
        or _topk_falls_back(self.topk)
        or type(shared.act_fn).__name__ != "SituAndMul"
        or shared.act_fn.linear_beta is None
        or front.shape[1] != gate_up.shape[1] + self.experts.num_experts + routed_input.shape[1]
        # where biased_grouped_topk_gpu routes the call through route_radix4
        or not (sglang_kimi_k3().topk_uses_aiter and sglang_topk.envs.SGLANG_K3_RADIX4_TOPK.get())
        or config.correction_bias.dtype != torch.float32
        or not moe_route_radix4.available()
        or not moe_route_radix4.covered(
            _router_columns(front, gate_up.shape[1], self.experts.num_experts),
            config.correction_bias,
            config.top_k,
            config.num_expert_group,
            config.topk_group,
        )
    ):
        return FallbackReason.OUT_OF_CONTRACT
    rows, si = gate_up.shape[0], gate_up.shape[1] // 2
    call = {
        "front": front,
        "correction_bias": config.correction_bias,
        "routed_input": torch.empty(routed_input.shape, dtype=shared_output.dtype, device=front.device),
        "topk_weights": torch.empty((rows, config.top_k), dtype=torch.float32, device=front.device),
        "topk_ids": torch.empty((rows, config.top_k), dtype=torch.int32, device=front.device),
        "renormalize": bool(config.renormalize),
        "beta": float(shared.act_fn.beta),
        "linear_beta": float(shared.act_fn.linear_beta),
        "routed_scaling_factor": 1.0
        if config.routed_scaling_factor is None
        else float(config.routed_scaling_factor),
    }
    down = shared.down_proj.weight
    out = FallbackReason.OUT_OF_CONTRACT
    if rows <= _FRONT_SHARED_MAX_TOKENS and shared_output.is_contiguous():
        out = kimi_k3_moe_front_shared(shared_w2=down, shared_out=shared_output, **call)
    if isinstance(out, FallbackReason):
        out = kimi_k3_moe_front_split(
            shared_act=torch.empty((rows, si), dtype=shared_output.dtype, device=front.device), **call
        )
        if isinstance(out, FallbackReason):
            return out
        sglang_kimi_k3().k3_bf16_gemm(out[0], down, out=shared_output)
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
