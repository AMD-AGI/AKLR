# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import functools
import logging
import weakref
from typing import NamedTuple

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route, sglang_version, sglang_version_matches
from aklr.plugins.sglang.layers.mla_decode.api import dcp_target_verify
from aklr.plugins.sglang.models import moe_blocks
from aklr.plugins.sglang.models.kimi_k3 import failstop
from aklr.plugins.sglang.models.kimi_k3.collectives import kimi_k3_all_gather, kimi_k3_reduce_scatter
from aklr.plugins.sglang.models.kimi_k3.contract import (
    KIMI_K3_DCP_VERIFY_EXCHANGE,
    KIMI_K3_LATENT_MOE,
    KIMI_K3_MLA_PREFILL_GATE,
    KIMI_K3_MLA_VC_OUTPUT_GATE,
    KIMI_K3_MLA_VERIFY_Q,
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
    "hand_mla_front",
    "kimi_k3_dcp_verify_exchange",
    "kimi_k3_latent_moe",
    "kimi_k3_mla_prefill_gate",
    "kimi_k3_mla_vc_output_gate",
    "kimi_k3_mla_verify_q",
    "latent_moe_falls_back",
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
def kimi_k3_mla_vc_output_gate(latent, vc_weight, gate, output=None): ...


@api(KIMI_K3_MLA_VERIFY_Q)
def kimi_k3_mla_verify_q(q_nope, q_pe, q, storage="row_major"): ...


@api(KIMI_K3_MLA_PREFILL_GATE)
def kimi_k3_mla_prefill_gate(q, k, v, gate, qo_indptr, sm_scale=192**-0.5, max_seq_len=8192, output=None): ...


@api(KIMI_K3_DCP_VERIFY_EXCHANGE)
def kimi_k3_dcp_verify_exchange(part, lse, empty, gate=None, tp_size=1, base_e=True, out=None): ...


@sglang_route("sglang.srt.models.kimi_k3.KimiK3MoE._forward_fused", versions=("1.0.0",))
def _forward_fused(self, hidden_states, *, prefix_sum):
    """The front, routing, routed and shared experts as one op writing both partial sums into
    the buffer sglang all-reduces; then sglang's all-reduce, latent norm, up projection and
    tail add, as its single-collective branch runs them. A prefill block of
    ``TAIL_ROWS_MIN`` to ``TAIL_ROWS_MAX`` rows whose collectives kimi_k3_reduce_scatter and
    kimi_k3_all_gather serve runs the tail on this rank's eighth of the rows instead
    (``_tail_on_rows``), off the op's partial sums or, where the op does not serve, sglang's."""
    return _latent_moe_block(self, hidden_states, prefix_sum, hip=False)


# Enable after an ops-off/on serving run qualifies the gfx950 tails on SGLang 1.0.0.
HIP_MOE_QUALIFIED = False


@sglang_route("sglang.srt.models.kimi_k3.KimiK3MoE._forward_fused_hip", versions=("1.0.0",))
def _forward_fused_hip(self, hidden_states, *, prefix_sum):
    """_forward_fused as sglang runs it on gfx950 (KimiK3MoEHipMixin): the op's partial sums, then the tail the
    block takes there, sglang's: its row-sharded tail, its column-split up projection, or the single all-reduce
    with the next layer's attention read or the fused latent tail. The tail on this rank's eighth of the rows by
    kimi_k3_reduce_scatter and kimi_k3_all_gather is taken as on _forward_fused, but for a block whose residual
    the decoder layer handed on this rank's rows or whose stream the next layers read on them."""
    if not HIP_MOE_QUALIFIED:
        return FallbackReason.OUT_OF_CONTRACT
    return _latent_moe_block(self, hidden_states, prefix_sum, hip=True)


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
    from sglang.srt.models import kimi_k3

    latent_dim = moe.moe_hidden_size

    def partial_sums(rows):
        with kimi_k3.use_symmetric_memory(
            kimi_k3.get_parallel().tp_group, disabled=not kimi_k3.is_allocation_symmetric()
        ):
            buf = hidden_states.new_empty(rows * (latent_dim + hidden_size))
        return (
            buf,
            buf[: rows * latent_dim].view(rows, latent_dim),
            buf[rows * latent_dim :].view(rows, hidden_size),
        )

    def padded_to(tp_size):
        return num_tokens + -num_tokens % tp_size

    # on a rank's rows the block is padded to a multiple of the TP size with zero rows, which the
    # reduce-scatter carries and the all-gather's slice drops
    padded = padded_to(TAIL_TP_SIZE if on_rows else moe.tp_size if row_sharded else 1)
    buf, latent_all, shared_all = partial_sums(padded)
    tail = _tail_calls(latent_all, shared_all) if on_rows else None
    if tail is not None and not _tail_collectives(*tail):
        # the ranks' first block: the collectives do not serve
        tail, on_rows = None, False
        if op_falls_back:
            return FallbackReason.OUT_OF_CONTRACT
        if padded != padded_to(moe.tp_size if row_sharded else 1):
            padded = padded_to(moe.tp_size if row_sharded else 1)
            buf, latent_all, shared_all = partial_sums(padded)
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
    latent_numel = num_tokens * latent_dim
    buf = moe._reduce_latent_and_shared(buf)
    latent = buf[:latent_numel].view(num_tokens, latent_dim)
    shared = buf[latent_numel:].view(num_tokens, hidden_size)
    if hip:
        stream = _hip_latent_tail(moe, latent, shared, prefix_sum)
        if stream is not None:
            return stream
    up, _ = moe.routed_expert_up_proj(moe._latent_norm(latent))
    return kimi_k3._add3(up, shared, prefix_sum, prefetch_bc=True)


def _hip_latent_tail(moe, latent, shared, prefix_sum):
    """_forward_fused_hip's tail after the single all-reduce where it is not the plain one: the column-parallel tail
    whose all-gather stages the next layer's attention read, or the fused latent tail kernel; else None."""
    if moe.next_attn_read is not None:
        stream = moe._column_tail_and_next_read(latent, shared, prefix_sum)
        if stream is not None:
            return stream
    if not moe._fused_latent_tail_eligible:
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
        output, _ = attn.o_proj(_project_first(attn, attn_output, lse, plan))
        return output
    if plan is not None:
        plan.call["part"].copy_(attn_output)
        plan.call["lse"].copy_(lse)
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
    return weights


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
    vc_weight = attn.w_vc.transpose(1, 2)
    stand_in = latent.new_empty((latent.shape[0], attn.num_local_heads * vc_weight.shape[1]))
    reason = kimi_k3_mla_vc_output_gate.fallback_reason(latent=latent, vc_weight=vc_weight, gate=stand_in)
    if reason is not None:
        _once(
            f"kimi_k3_mla_vc_output_gate in the DCP target verify at {latent.shape[0]} rows: {reason.value}"
        )
        return None
    gate = attn._compute_output_gate(attn._gate_hidden_states)
    attn._gate_hidden_states = None
    gated = kimi_k3_mla_vc_output_gate(latent=latent, vc_weight=vc_weight, gate=gate)
    if isinstance(gated, FallbackReason):
        raise RuntimeError(f"kimi_k3_mla_vc_output_gate declined after the gate: {gated}")
    _serves(f"kimi_k3_mla_vc_output_gate in the DCP target verify at {latent.shape[0]} rows")
    return gated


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


@sglang_route("sglang.srt.models.kimi_k3.KimiK3MLAAttention._compute_output_gate", versions=("1.0.0",))
def _compute_output_gate(self, hidden_states):
    """The output gate's projection: the one the layer's MLA front computed (hand_mla_front), else sglang's g_proj on
    ``hidden_states``."""
    gate = _HANDED_GATE.pop(self, None)
    if gate is None or gate is not hidden_states:
        return FallbackReason.OUT_OF_CONTRACT
    return gate
