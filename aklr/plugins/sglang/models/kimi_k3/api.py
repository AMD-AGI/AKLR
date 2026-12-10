# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import functools
import logging
import sys

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route, sglang_version, sglang_version_matches
from aklr.plugins.sglang.layers.dsa_backend.api import (
    absorb_seen,
    kv_store_operands,
    leave_absorb,
    offer_absorb,
)
from aklr.plugins.sglang.layers.dsa_indexer.api import hand_kv_write
from aklr.plugins.sglang.layers.mla_decode.api import dcp_target_verify
from aklr.plugins.sglang.models import moe_blocks
from aklr.plugins.sglang.models.kimi_k3.contract import (
    KIMI_K3_LATENT_MOE,
    KIMI_K3_MLA_LATENT_GATE,
    KIMI_K3_MLA_LATENT_GATE_INDEX,
    KIMI_K3_MLA_PREFILL_GATE,
    KIMI_K3_MLA_VC_OUTPUT_GATE,
    KIMI_K3_MLA_VERIFY_Q,
)

_LOGGER = logging.getLogger(__name__)
_SEEN: set[str] = set()
# the sglang releases whose aiter backend the packed verify query was run on
_PACKED_QUERY_VERSIONS = ("0.5.23",)
# sglang builds whose forward_absorb_rocm_prepare the absorption route restates
_ABSORB_VERSIONS = ("0.5.24.dev809",)
# the sglang release whose MLA layer the latent | gate routes were read from and run on
_LATENT_GATE_VERSIONS = ("0.5.24.dev809",)
# the most rows the latent | gate op has kernels for: a longer call stays sglang's, with no weight made for it
_LATENT_GATE_ROWS = 256
# the most rows the latent | gate | index op has kernels for; a longer call's indexer projects for itself
_LATENT_GATE_INDEX_ROWS = 32


def _once(reason: str) -> None:
    """Log each distinct reason a route hands a call back to sglang, once per process."""
    if reason not in _SEEN:
        _SEEN.add(reason)
        _LOGGER.warning("aklr kimi_k3 route falls back: %s", reason)


__all__ = [
    "KimiK3MlaAttention",
    "MlaRocmModule",
    "kimi_k3_latent_moe",
    "kimi_k3_mla_latent_gate",
    "kimi_k3_mla_latent_gate_index",
    "kimi_k3_mla_prefill_gate",
    "kimi_k3_mla_vc_output_gate",
    "kimi_k3_mla_verify_q",
    "latent_moe_falls_back",
    "mla_attention",
    "mla_rocm_module",
]


class KimiK3MlaAttention:
    """sglang 0.5.24's KimiK3MLAAttention as the sparse prepare and latent gate routes read it: what the layer
    keeps or runs under sglang's private names, each read when the route reads it (``mla_attention``)."""

    def __init__(self, attn):
        self.attn = attn

    @property
    def mono_pre(self):
        """The monokernel front the layer was given, or None (sgl-amd-mono sets it on the instance)."""
        return self.attn.__dict__.get("_mono_pre")

    def applies_rope_in_prepare(self, forward_batch):
        """Whether the layer's prepare rotates q_pe and k_pe."""
        return self.attn._applies_rope_in_prepare(forward_batch)

    def skip_rope_for_dsa_tilelang_fused(self):
        """Whether the layer leaves the rotation to DSA's tilelang fused kernel."""
        return self.attn._skip_rope_for_dsa_tilelang_fused()

    def split_q_nope_pe(self, q, latent_cache):
        """The layer's split of the queries and the latent cache: (q_nope, q_pe, k_pe)."""
        return self.attn._split_q_nope_pe(q, latent_cache)

    def run_or_reuse_indexer(self, hidden_states, q_lora, positions, forward_batch, prev_topk_indices):
        """The layer's indexer call, or the top-k it reuses: the top-k indices."""
        return self.attn._run_or_reuse_indexer(
            hidden_states, q_lora, positions, forward_batch, prev_topk_indices
        )

    @property
    def gate_hidden_states(self):
        """The input the layer's output gate is to be computed from, or None."""
        return self.attn._gate_hidden_states

    @property
    def gate_alt_stream(self):
        """The side stream the layer's output gate is forked to, or None."""
        return self.attn._gate_alt_stream

    @property
    def use_min_latency_fused_a_gemm(self):
        """The layer's fused-a GEMM choice: None until its first call resolves it."""
        return self.attn._use_min_latency_fused_a_gemm


def mla_attention(attn) -> KimiK3MlaAttention:
    """``attn`` (sglang 0.5.24's KimiK3MLAAttention) as the sparse prepare and latent gate routes read it."""
    return KimiK3MlaAttention(attn)


class MlaRocmModule:
    """sglang 0.5.24's forward_mla_rocm module's private names the sparse prepare route reads, each when the
    route reads it (``mla_rocm_module``)."""

    def __init__(self, module):
        self.module = module

    @property
    def use_aiter(self):
        """Whether sglang's MLA forward takes aiter's path."""
        return self.module._use_aiter

    @property
    def use_aiter_gfx95(self):
        """Whether it takes aiter's gfx95 path."""
        return self.module._use_aiter_gfx95

    def is_block_scale_fp8(self, linear):
        """Whether ``linear`` holds block-scaled FP8 weights."""
        return self.module._is_block_scale_fp8(linear)


def mla_rocm_module(module) -> MlaRocmModule:
    """``module`` (sglang 0.5.24's forward_mla_rocm) as the sparse prepare route reads it."""
    return MlaRocmModule(module)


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


@api(KIMI_K3_MLA_LATENT_GATE)
def kimi_k3_mla_latent_gate(hidden_states, weight, latent, gate): ...


@api(KIMI_K3_MLA_LATENT_GATE_INDEX)
def kimi_k3_mla_latent_gate_index(hidden_states, weight, latent, gate, index): ...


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


@sglang_route(
    "sglang.srt.models.kimi_k3.KimiK3MLAAttention.prepare_qkv_latent", versions=_LATENT_GATE_VERSIONS
)
def _prepare_qkv_latent(self, hidden_states, forward_batch):
    """A gated MLA layer's latent projection and its output gate's, two linears of one input, as one op
    call on the two weights' rows in one tensor. The latent is returned; the gate waits on the layer for
    _compute_output_gate, which sglang calls with the same input before o_proj. Where the layer's indexer
    projects the same input through a merged [wk | weights_proj] weight (its NoPE prologue's), a call of
    few rows makes that projection too, and it waits on the indexer for its prologue."""
    weights = _latent_gate_weight(self, hidden_states)
    if weights is None:
        return FallbackReason.OUT_OF_CONTRACT
    weight, with_index = weights
    tokens, latent_dim = hidden_states.shape[0], self.fused_qkv_a_proj_with_mqa.weight.shape[0]
    latent = hidden_states.new_empty((tokens, latent_dim))
    gate = hidden_states.new_empty((tokens, weight.shape[0] - latent_dim))
    if with_index is not None and tokens <= _LATENT_GATE_INDEX_ROWS:
        index = hidden_states.new_empty((tokens, with_index.shape[0] - weight.shape[0]))
        out = kimi_k3_mla_latent_gate_index(
            hidden_states=hidden_states, weight=with_index, latent=latent, gate=gate, index=index
        )
        if not isinstance(out, FallbackReason):
            self._aklr_gate = (hidden_states, gate)
            self.indexer._aklr_key_gate = (hidden_states, index)
            return latent
    out = kimi_k3_mla_latent_gate(hidden_states=hidden_states, weight=weight, latent=latent, gate=gate)
    if isinstance(out, FallbackReason):
        return out
    self._aklr_gate = (hidden_states, gate)
    return latent


_FORWARD_MLA_ROCM = "sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm"


@sglang_route(
    "sglang.srt.models.kimi_k3.KimiK3MLAAttention.forward_absorb_rocm_prepare",
    versions=_ABSORB_VERSIONS,
    around=True,
)
def _forward_absorb_rocm_prepare(
    orig,
    self,
    positions,
    hidden_states,
    forward_batch,
    zero_allocator,
    llama_4_scaling=None,
    prev_topk_indices=None,
):
    """forward_absorb_rocm_prepare of a sparse layer whose queries every DCP rank computes (decode and target
    verify): its steps as sglang runs them but the last, the queries' absorption (torch.bmm on the replica
    w_kc_qrep), which waits for the layer's decode: forward_triton_dcp_partial's route absorbs and quantizes
    them in one launch (dsa_dcp_decode_absorb_prep), or runs that torch.bmm itself. The first such call of a
    forward mode is sglang's whole, for that route to learn that what prepare returns reaches it."""
    module = sys.modules[_FORWARD_MLA_ROCM]
    if not _absorb_waits(module, self, forward_batch):
        return orig(
            self, positions, hidden_states, forward_batch, zero_allocator, llama_4_scaling, prev_topk_indices
        )
    layer, mode = self.attn_mqa_for_dcp_decode, forward_batch.forward_mode
    if not absorb_seen(mode):
        state = orig(
            self, positions, hidden_states, forward_batch, zero_allocator, llama_4_scaling, prev_topk_indices
        )
        if state[2] is not None:
            leave_absorb(layer, mode, state[2])
        return state
    q, latent_cache = (
        module.get_attn_tp_context()
        .fetch_qkv_latent()
        .split([self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim], dim=-1)
    )
    q, k_nope = module.fused_qk_rmsnorm_bf16(
        q,
        self.q_a_layernorm.weight,
        self.q_a_layernorm.variance_epsilon,
        latent_cache[..., : self.kv_lora_rank],
        self.kv_a_layernorm.weight,
        self.kv_a_layernorm.variance_epsilon,
    )
    q_lora = q
    k_nope = k_nope.unsqueeze(1)
    q = module.a16w16_linear(q, self.q_b_proj_qrep_weight).view(
        -1, self.num_local_heads * self.dcp_size, self.qk_head_dim
    )
    view = mla_attention(self)
    q_nope, q_pe, k_pe = view.split_q_nope_pe(q, latent_cache)
    # the queries before absorption, for the global top-k's route to absorb and quantize in its launch
    offer_absorb(layer, q_nope, q_pe, self.w_kc_qrep)
    # withdrawn however the indexer ends: an offer or a write left behind would be a later call's
    try:
        # The layer's KV write, which the attention backend makes of this key once it is reached: resolved here,
        # for the indexer's prologue route to take into its tail's launch (it then tells the pool's route the
        # write is made); not taken, it is the backend's as ever.
        hand_kv_write(
            self.indexer,
            kv_store_operands(
                lambda: (
                    module.get_kv_layers()
                    .layer(layer.layer_id)
                    .store_mla(layer, forward_batch.out_cache_loc, k_nope, k_pe)
                )
            ),
        )
        topk_indices = view.run_or_reuse_indexer(
            hidden_states, q_lora, positions, forward_batch, prev_topk_indices
        )
    finally:
        hand_kv_write(self.indexer, None)
        offer_absorb(layer)
    q_nope_out = q_nope.new_empty((q_nope.shape[0], q_nope.shape[1], self.w_kc_qrep.shape[-1]))
    leave_absorb(layer, mode, q_nope_out, q_nope, self.w_kc_qrep)
    return (
        q_pe,
        k_pe,
        q_nope_out,
        k_nope,
        forward_batch,
        zero_allocator,
        positions,
        topk_indices,
        llama_4_scaling,
        None,
    )


def _absorb_waits(module, attn, forward_batch) -> bool:
    """Whether forward_absorb_rocm_prepare takes, for this call, the branches _forward_absorb_rocm_prepare
    restates (the replicated bf16 queries of a sparse layer, aiter's fused q and kv norms on sglang's main
    stream, the absorption its buffered torch.bmm) and core hands the queries on as they are."""
    import torch
    from sglang.srt.model_executor.runner import get_is_capture_mode

    replica, view, rocm = attn.w_kc_qrep, mla_attention(attn), mla_rocm_module(module)
    return (
        attn.is_dcp_q_replicate_phase(forward_batch)
        and not attn.use_deep_gemm_bmm
        and replica is not None
        and attn.q_b_proj_qrep_weight is not None
        and view.mono_pre is None
        and attn.q_lora_rank is not None
        and attn.use_dsa
        # the q and kv norms: not forked to a side stream, not a quantized q_b's
        and not (attn.alt_stream is not None and get_is_capture_mode())
        and rocm.use_aiter
        and not (
            rocm.use_aiter_gfx95
            and (attn.q_b_proj.weight.dtype == torch.uint8 or rocm.is_block_scale_fp8(attn.q_b_proj))
        )
        and not module.is_in_tc_piecewise_cuda_graph()
        and replica.dtype == torch.bfloat16
        and not view.applies_rope_in_prepare(forward_batch)
        and attn.is_dcp_mla_decode_phase(forward_batch)
        # core's branch that hands q_nope_out to the backend untouched
        and attn.current_attention_backend in module.FORWARD_ABSORB_CORE_ATTENTION_BACKENDS
        and not (view.skip_rope_for_dsa_tilelang_fused() and attn.rotary_emb is not None)
    )


@sglang_route(
    "sglang.srt.models.kimi_k3.KimiK3MLAAttention._compute_output_gate", versions=_LATENT_GATE_VERSIONS
)
def _compute_output_gate(self, hidden_states):
    """The gate _prepare_qkv_latent computed with this input's latent, where it did; else g_proj's."""
    kept, self._aklr_gate = getattr(self, "_aklr_gate", None), None
    if kept is None or kept[0] is not hidden_states:
        return FallbackReason.OUT_OF_CONTRACT
    return kept[1]


def _latent_gate_weight(attn, hidden_states):
    """[fused_qkv_a_proj_with_mqa's rows | g_proj's] for a call in which both are plain bf16 linears of
    ``hidden_states`` and the gate is g_proj's on sglang's main stream, and that tensor with the layer's
    indexer's merged [wk | weights_proj] rows after them (None where it has none); None for any other call.
    One tensor holds all the rows, the first of the pair its leading rows: a copy made at the layer's first
    such call outside a graph capture and kept on the layer with the weights it was made of and their
    versions, and made again once one of them is another tensor or was written in place since (its version
    moved; an inference tensor has none and a write through ``.data`` moves none, and those are not seen).
    None where the copy is missing or stale inside a capture."""
    import torch
    from sglang.srt.runtime_context import get_forward

    view = mla_attention(attn)
    if (
        not getattr(attn, "use_output_gate", False)
        or view.gate_hidden_states is not hidden_states
        # the gate forked to a side stream, or a monokernel front's
        or view.gate_alt_stream is not None
        or view.mono_pre is not None
        or hidden_states.dim() != 2
        or not 0 < hidden_states.shape[0] <= _LATENT_GATE_ROWS
        or hidden_states.dtype != torch.bfloat16
        # prepare_qkv_latent's other branches: the split projections, and the fused-a GEMM it resolves at
        # the layer's first call (until then the call is sglang's)
        or hasattr(attn, "q_a_proj")
        or view.use_min_latency_fused_a_gemm is not False
        # a column-parallel linear gathers the sequence first
        or get_forward().sp_active
    ):
        return None
    linears = [getattr(attn, name, None) for name in ("fused_qkv_a_proj_with_mqa", "g_proj")]
    sources = [*(getattr(linear, "weight", None) for linear in linears), _indexer_key_gate_weight(attn)]
    versions = [
        None if not isinstance(source, torch.Tensor) or source.is_inference() else source._version
        for source in sources
    ]
    kept = getattr(attn, "_aklr_latent_gate_weight", None)
    if kept is not None and kept[1] == versions and all(a is b for a, b in zip(kept[0], sources)):
        return kept[2]
    if torch.cuda.is_current_stream_capturing():
        return None
    rows = [_plain_bf16_weight(linear) for linear in linears]
    if rows[0] is None or rows[1] is None or rows[0].shape[1] != rows[1].shape[1]:
        return None
    n_rows = rows[0].shape[0] + rows[1].shape[0]
    key_gate = sources[2]
    if key_gate is not None and key_gate.shape[1] == rows[0].shape[1]:
        rows.append(key_gate)
    every = torch.cat(rows)
    if every.is_cuda:
        # filled before it is kept: every stream (a graph capture's too) reads the kept tensor
        torch.cuda.current_stream(every.device).synchronize()
    weights = (every[:n_rows], every if len(rows) == 3 else None)
    attn._aklr_latent_gate_weight = (sources, versions, weights)
    return weights


def _indexer_key_gate_weight(attn):
    """The merged [wk | weights_proj] weight of the layer's indexer's NoPE prologue (bf16, the rows its
    prologue multiplies the layer's input by); None for a layer without one."""
    import torch

    prologue = getattr(getattr(attn, "indexer", None), "rocm_nope_prologue", None)
    weight = getattr(prologue, "k_gate_weight", None)
    if not isinstance(weight, torch.Tensor) or weight.dtype != torch.bfloat16 or weight.dim() != 2:
        return None
    return weight


def _plain_bf16_weight(linear):
    """``linear``'s weight where its forward is UnquantizedLinearMethod.apply on that bf16 tensor without a
    bias and nothing after it; else None."""
    import torch
    from sglang.srt.layers.linear import ColumnParallelLinear, ReplicatedLinear
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    if (
        type(linear) not in (ReplicatedLinear, ColumnParallelLinear)
        or "forward" in vars(linear)
        or type(linear.quant_method) is not UnquantizedLinearMethod
        or linear.bias is not None
        or getattr(linear, "use_intel_amx_backend", False)
        or getattr(linear, "set_lora", False)
        or getattr(linear, "gather_output", False)
        or type(linear.weight.data) is not torch.Tensor
        or linear.weight.dtype != torch.bfloat16
    ):
        return None
    return linear.weight
