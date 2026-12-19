# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A GPU activity's operator class, from its kernel name.

The first matching rule wins, so the order matters: ``gemm1_a4w4`` is a MoE kernel, not a dense GEMM; a Gemma
RMSNorm (``grouped_gemma_rmsnorm``) is a norm although its name contains ``grouped_gemm``; an attention residual
kernel is not attention; quick-reduce and cross-device reduce are communication. Patterns match whole name parts
where a substring would mislead (``prefill`` contains ``fill``). A name no rule matches is ``other`` under its own
name, so a new kernel is never folded into a wrong class silently.
"""

from __future__ import annotations

import functools
import re

RULES: list[tuple[str, str]] = [
    ("memcpy", r"^(Memcpy|memcpy)|^\[memcpy\]|HtoD|DtoH|DtoD"),
    ("memset", r"^(Memset|memset)|^\[memset\]"),
    (
        "communication",
        r"(?i)all_?reduce|allgather|all_gather|reduce_scatter|reducescatter|alltoall|all_to_all|nccl|"
        r"rccl|cross_device|quickreduce|qr_all|custom_ar|msccl|mori|epdispatch|epcombine|dp_gather|"
        r"two_?shot|one_?shot|deepep|mooncake|lamport|dcp_pack_a2a|pull_collectives|slots\d+_shared_stage",
    ),
    # A whole decoder layer (attention, MoE, GEMMs) in one launch: priced by the weights it reads, not split here.
    (
        "fused_decoder_layers",
        r"_layers_s\d+_r\d+|monokernel|mono_k\d|k3_mono|megakernel|latency_specialized|"
        r"k31_kda_layer",
    ),
    # Hierarchical-cache transfers between host and device (KV pages, Mamba/KDA state): cache traffic, not the layer.
    ("kv_cache", r"transfer_mamba|transfer_kernel_impl"),
    (
        "norm",
        r"rmsnorm|RMSNorm|layernorm|LayerNorm|layer_norm|rms_norm|_norm_kernel|NormKernel|l2norm|norm_fwd",
    ),
    # Linear-attention pieces whose names would match a later class (gating, a "_fwd_kernel").
    ("linear_attention", r"gdn_gating|recompute_w_u"),
    (
        "router_topk",
        r"topk_softmax|topkGating|topk_gating|grouped_topk|biased_grouped_topk|topk_sigmoid|topk_reg|"
        r"router|gating|route_radix|route_kernel",
    ),
    (
        "moe",
        r"fused_moe|fmoe|moe_|_moe|moe::|MoeSorting|mfma_moe|opus_moe|flydsl_moe|ck_moe|gemm1_a|gemm2_a|"
        r"grouped_gemm(?!a)|GroupedGemm|expert|moe_align|k3_a8w4::|a8w4_moe|gemm[12]_mxfp4",
    ),
    (
        "linear_attention",
        r"chunk_gated_delta|gated_delta|chunk_gla|chunk_kda|kda_|causal_conv1d|"
        r"verify_conv|conv_depthwise|"
        r"fused_recurrent|recurrent|replayssm|mamba|ssm_|selective_scan|gdn|delta_rule|"
        r"short_conv|linear_attn|chunk_fwd_kernel|chunk_scaled_dot|chunk_local_cumsum|solve_tril",
    ),
    # The indexer scores and selects keys; the sparse attention over the selected keys is attention (with DCP, its
    # per-rank partial outputs are merged by LSE: also attention).
    ("attention", r"sparse_mla|sparse_gqa|dcp_lse_combine|^_merge_kernel$"),
    # A fused latent-MoE tail (RMSNorm, the up-projection, an add): a skinny GEMM streaming its weight.
    ("gemm", r"latent_tail"),
    # Attention residuals are not attention, though their names contain "_attn_".
    ("attention_residual", r"attn_res|_agg_kernel|add3_kernel"),
    (
        "sparse_attention_indexer",
        r"indexer|dsa_gfx950::logits|dsa_gfx950::topk|dsa_topk|dsa_|logits_hist|"
        r"topk_transform|fp8_mqa_logits|mqa_logits|paged_mqa|lightning_indexer|qsa_|fast_topk|"
        r"_compact_kv|dcp_topk|_localize_compact|_index_k_norm|index_score",
    ),
    (
        "attention",
        r"mla|flash_attn|fmha|attn_fwd|attention|paged_attention|decode_attention|unified_attn|"
        r"_fwd_kernel|mha_|mqa|gqa|flash_decoding|fa_fwd|fwd_kernel_stage|reduce_attn|"
        r"_attn_|attn_kernel|_prefill_kv|_fa2_|fa3_",
    ),
    ("hyper_connection", r"hc_combine|hc_split|hc_pre|hc_post|hc_mix|mhc|hyper_conn"),
    # Speculative-decoding bookkeeping between the draft and the verify: trees, cache slots, accepted-token commits.
    (
        "spec_decode_bookkeeping",
        r"chain_tree|VerifyTree|verify_commit|draft_cache_locs|draft_extend_lengths|"
        r"alloc_extend|get_last_loc|ngram_hash|replay_state_indices|accept_",
    ),
    # Inductor's matmul templates fuse an activation into the GEMM: a GEMM.
    (
        "gemm",
        r"Cijk_|gemm|gemv|matmul|bmm|wvSplitK|splitk|hipblaslt|wv_splitk|Gemm|skinny|hgemm|f8f8|a8w8|a4w4|"
        r"a16w16|mm_kernel|triton_tem_fused_.*mm|flydsl_mxfp8_(?!quant)|shared_dense_",
    ),
    ("rope", r"rope|rotary|OpCachedFwd|kn_entry_\w*sbhd"),
    # A DFlash draft model's grouped convolution: draft-model compute, not the target's linear attention.
    ("draft_model", r"dflash_|dspark_|_draft_conv"),
    ("activation", r"silu|gelu|situ|swiglu|act_and_mul|and_mul|relu|sigmoid_mul"),
    ("quantization", r"quant|float8|fp8|fp4|mxfp|e4m3|e8m0|_scale"),
    (
        "sampling",
        r"sampl|softmax|SoftMax|argmax|ArgMax|top_k|top_p|multinomial|rejection|penalt|logit|draft_topk|gumbel",
    ),
    ("embedding", r"embedding|Embedding|lm_head|vocab"),
    (
        "kv_cache",
        r"kv_cache|store_kv|set_kv|reshape_and_cache|cache_kernel|kv_buffer|page_first|hicache|"
        r"write_req_to_token|assign_req|copy_kv|kv_indices",
    ),
    (
        "elementwise_copy",
        r"elementwise|vectorized|unroll|copy|Copy|FillFunctor|fill_kernel|\bfill|_fill\b|cat_|Cat|"
        r"index|scatter|gather|reduce_kernel|arange|where|compare|cumsum|\bsort|_sort|Sort|"
        r"triton_poi|triton_red|triton_per|rocclr|rocprim|scan_innermost|tensor_kernel_scan|"
        r"compute_cuda_kernel",
    ),
]
_COMPILED = [(name, re.compile(pattern)) for name, pattern in RULES]


@functools.lru_cache(maxsize=None)
def op_class(kind: str, name: str) -> str:
    """Operator class of a GPU activity of ``kind`` (kernel, memcpy, memset) named ``name``."""
    if kind in ("memcpy", "memset"):
        return kind
    for cls, pattern in _COMPILED:
        if pattern.search(name):
            return cls
    return "other"
