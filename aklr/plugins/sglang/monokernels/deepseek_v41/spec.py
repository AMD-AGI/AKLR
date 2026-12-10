# SPDX-License-Identifier: Apache-2.0
#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# Adapted from sgl-amd-mono (https://github.com/sgl-project/sgl-amd-mono)
# Source: sgl_amd_mono/deepseek_v41/spec.py at 48b650ef3
# Modified by Advanced Micro Devices, Inc. for the AKLR project.
# Modified for aklr/plugins/sglang/monokernels/deepseek_v41: the launches are AKLR ops (api.py), called on
# the buffers upstream's runner held; their weights by the ops' names; a warm-up of every op a routed width
# takes in place of upstream's precompile; the K2i runner's selection on the ops; the index split left out
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of AKLR (see LICENSE).
"""DeepSeek-V4.1-Flash on gfx950: the monokernel spec and its forward (RFC #43949).

A routed decode or DSpark verify step runs ``_Built.forward``, which takes and returns
what ``DeepseekV4ForCausalLM.forward`` does: SGLang's input preparation, the embedding,
every layer in two launches, the head's combine and norm, and SGLang's logits
processor, with SGLang's own modules where SGLang owns the state.

- Every layer is K1, then K2 (``contract.py``). K1 (``deepseek_v41_attn_front`` and its
  index-source forms) runs the attention seam and front and writes the step's SWA KV
  records and K2's key table; K2 (``deepseek_v41_attn_ffn``, ``deepseek_v41_index_attn_ffn``)
  runs the attention core, wo_a, wo_b, the FFN seam, the MoE and both all-reduces. K1
  folds the previous layer's pending post into the residual; where none is owed (the
  first layer's broadcast embedding; an Engram layer, whose write runs on the settled
  residual) it takes the residual as is, collapsed with the previous pre (copy 0 on the
  first).
- An index source (ratio 1 or 2): K1 also writes its normed input, its qr and, where
  its indexer's chain is reproduced at the step's width, the index query
  (``deepseek_v41_index_query_attn_front``; else SGLang's ``_index_query``). Between the
  launches SGLang's ``forward_low_ratio_sources`` runs a KV source's compressor on
  them, as SGLang does before the attention (in K1 itself where
  ``deepseek_v41_compress_attn_front`` serves the step); ``deepseek_v41_index_logits``
  scores the index keys and SGLang's top-k kernels write the top-512 into SGLang's
  sparse indices as its decode indexer decides (``_select``); K2 builds the key table
  from them.
- A window-only layer (ratio 0) reads no compressed cache.
- DSpark's target layers: K1 also writes the mean of the residual it rebuilds, the
  residual SGLang's loop captures.
- Token parallel (from 12 rows and a multiple of the TP size): a rank's residual and
  mix rows past its own are stale, so after the last layer one all-gather brings every
  row of the residual, the last pre and the DSpark captures from its owner.

A model with a layer of another kind is refused, as is a routed width some op the
step takes does not serve. The launches read SGLang's weights in place except the
copies logged at startup: this rank's shard of each covered layer's FP8 shared expert
(``--enforce-shared-experts-fusion`` converts SGLang's to MXFP4), the E8M0 codes of
the f32 block scales, the f32 router bias, this rank's f32 attention sinks, one RoPE
table per distinct table (layers 0 and 1 have their own), and wo_a as MXFP8 where
SGLang dequantized it to bf16 (K2 widens it back to bf16 in registers and keeps the
attention output in bf16, as the normal path's wo_a does). Pad rows write KV slot 0,
the reserved dummy slot, as the normal path does.
"""

from __future__ import annotations

import functools
import importlib.util
import logging
import os
import re
import struct
from typing import Any

import msgspec
import torch

try:
    from sglang.kernels.plugin_kernels.amd.spec import (
        DeviceLimits,
        Feature,
        MonoSpec,
        Numerics,
        NumericsKind,
        Requirements,
        StepMetadata,
    )
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.monokernels.spec import (
        DeviceLimits,
        Feature,
        MonoSpec,
        Numerics,
        NumericsKind,
        Requirements,
        StepMetadata,
    )

from aklr.plugins.sglang.monokernels.deepseek_v41 import CANDIDATES, HF_CONFIG

logger = logging.getLogger(__name__)

MAX_ROWS = 48  # the rows a launch takes at most
TP_SIZES = (2, 4)
RESIDENT_BLOCKS = 256  # one workgroup a CU on MI355X
HIDDEN = HF_CONFIG["hidden_size"]
HC = HF_CONFIG["hc_mult"]
HEAD_DIM = HF_CONFIG["head_dim"]
Q_RANK = HF_CONFIG["q_lora_rank"]
WINDOW = HF_CONFIG["sliding_window"]
TOPK = HF_CONFIG["index_topk"]
INDEX_HEADS = HF_CONFIG["index_n_heads"]
INDEX_DIM = HF_CONFIG["index_head_dim"]
KEYS = TOPK + WINDOW  # a row's attention keys at most
RECORD = 584  # a V4 record: 576 B of data, then 8 B of scales
PLANE_ROWS = 64  # SGLang's FP4 index plane page (``compressed_page_size``)
TOPK_BLOCKS = CANDIDATES["candidate_topk_blocks"]
BLOCK_ROWS = CANDIDATES["candidate_block_size"]
COMPACT = TOPK_BLOCKS * BLOCK_ROWS  # a REINDEX row's candidate columns
CHUNK = 128  # the columns of a K2i score task
PLAN_CTAS = 256  # the walk plan's workgroups
HF_CONFIG_HEADS = 64  # the attention's heads over the TP group
TOKEN_PAR_FROM = 12  # a target step runs token parallel from this many rows, a multiple of the TP size
INDEX_QUERY_FROM = 5  # K1 computes an index source's index query from this many rows

_SHARED = ("gate_proj", "up_proj", "down_proj")
# the checkpoint's shared expert tensors, as the model loader reads them
_CKPT_SHARED = re.compile(
    r"layers\.(?P<i>\d+)\.ffn\.shared_experts\.(?P<w>w[123])\.(?P<kind>weight|scale)"
)
_CKPT_PROJ = {"w1": "gate_proj", "w3": "up_proj", "w2": "down_proj"}
# (freqs_cis, table) pairs per process, so the target and the draft share equal tables
ROPE_TABLES: list = []

# by file under sglang/ (``f(p)``: a parameter, ``"x"``: a literal); test_contract.py pins them
SGLANG_READS = {
    "kernels/plugin_kernels/amd/spec.py|srt/monokernels/spec.py": (
        "MONOKERNEL_API_VERSION",
        "DeviceLimits",
        "Feature",
        "MonoSpec",
        "Numerics",
        "NumericsKind",
        "Requirements",
        "StepMetadata",
        "tokens_per_request",
        "unread_metadata",
    ),
    # an index source whose rows SGLang's decode indexer does not score
    "kernels/ops/attention/dsv4/__init__.py": ("topk_transform_paged",),
    "kernels/ops/attention/dsv4/topk.py": (
        "topk_transform_paged(scores)",
        "topk_transform_paged(seq_lens)",
        "topk_transform_paged(page_tables)",
        "topk_transform_paged(out_page_indices)",
        "topk_transform_paged(page_size)",
        "topk_transform_paged(out_raw_indices)",
    ),
    # K2i's top-k: SGLang's kernels on its logits
    "kernels/ops/attention/dsv4/candidate_blocks_hip.py": (
        "select_candidate_blocks_hip",
        "topk_transform_paged_hip",
        "select_candidate_blocks_hip(logits)",
        "select_candidate_blocks_hip(seq_lens)",
        "select_candidate_blocks_hip(topk_blocks)",
        "select_candidate_blocks_hip(block_size)",
        "topk_transform_paged_hip(scores)",
        "topk_transform_paged_hip(seq_lens)",
        "topk_transform_paged_hip(page_table)",
        "topk_transform_paged_hip(page_indices)",
        "topk_transform_paged_hip(page_size)",
        "topk_transform_paged_hip(raw_indices)",
        # ``CandidateBlocks.ids``
        "ids",
    ),
    # SGLang's indexer query at decode row counts (``_index_query``)
    "kernels/ops/attention/dsv4/fp4_indexer_hip.py": (
        "index_q_rope_pack_weights_flydsl",
        "index_q_rope_pack_weights_flydsl(q)",
        "index_q_rope_pack_weights_flydsl(freqs_cis)",
        "index_q_rope_pack_weights_flydsl(positions)",
        "index_q_rope_pack_weights_flydsl(rope_dim)",
        "index_q_rope_pack_weights_flydsl(head_weight_partials)",
        "index_q_rope_pack_weights_flydsl(weight_scale)",
        "index_q_rope_pack_weights_flydsl(num_heads)",
    ),
    "kernels/ops/gemm/router_gemv_hip.py": (
        "rocm_router_gemv_split_k",
        "rocm_router_gemv_split_k(x)",
        "rocm_router_gemv_split_k(w)",
    ),
    "srt/layers/attention/dsv4/unified_kv_gate.py": ("is_unified_kv_triton",),
    "kernels/ops/layernorm/mhc.py": ("hc_broadcast", "mhc_combine"),
    "kernels/ops/layernorm/mhc_boundary_hip.py": ("tensors",),
    "srt/arg_groups/fields/*.py": (
        "speculative_num_draft_tokens",
        "kv_cache_dtype",
        "moe_runner_backend",
        "speculative_algorithm",
        "enable_encoder_swa_bounded_replay",
        "fp8_gemm_runner_backend",
        "context_length",
        "expert_distribution_recorder_mode",
        "disaggregation_mode",
        "disaggregation_transfer_backend",
    ),
    "srt/environ.py": (
        "envs",  # aklr
        "SGLANG_DSV4_FP4_EXPERTS",
        "SGLANG_DSV4_FP4_DEQUANT",
        "SGLANG_USE_AITER_MOE_GU_ITLV",
        "SGLANG_DSV4_KV_LAYOUT",
        "SGLANG_DSV4_USE_BF16_KV_QUANT_SOURCE",
        "SGLANG_HIP_DSV41_INDEX_K_PAGE8",
        "SGLANG_SIMULATE_UNIFORM_EXPERTS",
        "SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS",
    ),
    # an index source's compressor, between K1 and K2
    "srt/layers/attention/deepseek_v4_backend.py": (
        "forward_low_ratio_sources(layer)",
        "forward_low_ratio_sources(x)",
        "forward_low_ratio_sources(q_lora)",
        "forward_low_ratio_sources(positions)",
        "forward_low_ratio_sources(forward_batch)",
        "forward_low_ratio_sources(run_indexer)",
        # K1's compressor (``_comp_args``): when SGLang's fused one would run,
        "read_ragged_verify_mode",
        "RaggedVerifyMode",
        "is_dspark_draft",
        "speculative_num_draft_tokens",
        "tail_source_kv_layer_id",
        "core_metadata",
        "low_ratio_req_indices",
        "raw_out_loc",
        "c2_out_loc",
    ),
    "srt/layers/attention/deepseek_v4_backend_hip_radix.py": (
        "forward_low_ratio_sources",
        "forward_metadata",
        "core_attn_metadata",
        "get_swa_out_cache_loc",
        "swa_page_indices",
        "swa_topk_lengths",
        "sparse_page_indices",
        "sparse_topk_lengths",
        # its indexer's inputs and outputs: K2i stands in for its scorer
        "low_ratio_indexer_metadata",
        "sparse_raw_indices",
        "drop_folded_sparse_indices",
    ),
    # SGLang's decode indexer: its per-step decisions
    "srt/layers/attention/dsv4/low_ratio_backend_hip.py": (
        "low_ratio_decode_rows_are_identity",
        "low_ratio_decode_rows_are_identity(backend)",
        "low_ratio_decode_rows_are_identity(forward_batch)",
        "low_ratio_decode_rows_are_identity(ratio)",
        "low_ratio_decode_rows_fit_candidate_span",
        "low_ratio_decode_rows_fit_candidate_span(backend)",
        "low_ratio_decode_rows_fit_candidate_span(forward_batch)",
    ),
    "srt/layers/attention/dsv4/metadata.py": (
        "page_table",
        "compressed_seq_lens",
        "compressed_page_size",
    ),
    "srt/layers/attention/dsv4/dsv41_sparse.py": (
        "is_candidate_source",
        "uses_candidates",
        "candidate_topk_blocks",
        "candidate_block_size",
        "n_heads",
        "wq_b",
        "weights_proj",
        "weights_proj_hip_max_tokens",
        "rope_head_dim",
        "head_weight_scale",
        "use_fused_gate",
        "use_fused_compress",
        "wkv_gate",
        "owns_k",
        "wk",
        "k_norm",
    ),
    "srt/layers/quantization/fp8.py": (
        "aiter_bpreshuffled",
        "w13_weight",
        "w2_weight",
        "w13_weight_scale_inv",
        '"w2_weight_scale_inv"',
        "block_fp8_mxfp8_ready",  # aklr: one key a file (sgl-amd-mono#221 repeats it, dropping these)
    ),
    "srt/layers/quantization/fp8_hip.py": (
        "mxfp8_native_ready",
        "mxfp8_aiter_preshuffled",
        '"weight_scale_mx_e8m0"',
    ),
    "srt/layers/quantization/mxfp4.py": ("is_shuffled",),
    "srt/layers/layer_boundary/adapters/attention.py": (
        "get_attn_tp_context",
        "maybe_input_scattered",
    ),
    "srt/layers/logits_processor.py": ("forward(hidden_states_before_norm)",),
    "srt/mem_cache/deepseek_v4_memory_pool.py": (
        "get_swa_raw_buffer",
        "get_swa_key_page_size",
        "get_extra_key_buffer",
        "get_extra_key_page_size",
        "get_index_k_fp4_payload_buffer",
        "get_index_k_fp4_scale_buffer",
        "low_ratio_index_k_is_split",
        "low_ratio_index_k_page8",  # aklr
        "get_index_k_page_size",
        "get_attention_compress_states",
        "ring_size",
        "uniform_fp8",
        "get_extra_key_layout",
    ),
    "srt/model_executor/forward_context.py": (
        "get_attn_backend",
        "get_token_to_kv_pool",
    ),
    "srt/layers/engram.py": (
        "layer_hash_index",
        "image_token_id",
        "forward(cp_all_tokens)",
        "Engram.forward(input_ids)",
        "engram_gate",
        "engram_gate(input_ids)",
        "engram_gate(image_token_id)",
        "embed",
        "wkv",
        "q_weight",
        "k_weight",
        "eps",
        "clamp_value",
        "_shared",
        "_table_ptrs",
        "row_start",
        "rows",
        "tp_size",
        "dim",
    ),
    "kernels/ops/embeddings/engram_gather.py": ("engram_gather",),
    "kernels/ops/quantization/fp4_fake_quant.py": ("FP8_BLOCK_SIZE",),
    "srt/models/deepseek_common/amd/deepseek_v4_hip.py": ("hc_boundary_fused",),
    "srt/models/deepseek_v2.py": (
        "experts",
        "gate",
        "e_score_correction_bias",
        "is_nextn",
        "is_hash",
        "forward_normal",
    ),
    # DeepseekV4ForCausalLM.forward, which the routed forward stands in for
    "srt/models/deepseek_v4.py": (
        "prepare_language_model_inputs",
        "logits_processor",
        "lm_head",
        "capture_aux_hidden_states",
        "model",
        "forward(input_ids)",
        "forward(positions)",
        "forward(forward_batch)",
        "forward(input_embeds)",
        "embed_tokens",
        "hc_mult",
        "norm",
        "start_layer",
        "end_layer",
        "engram_hasher",
        '"freqs_cis_c4"',
        '"freqs_cis_c128"',
        "layers",
        "config",
        "dspark_layers_to_capture",
        "self_attn",
        "mlp",
        "engram",
        "hc_attn_fn",
        "hc_attn_scale",
        "hc_attn_base",
        "hc_ffn_fn",
        "hc_ffn_scale",
        "hc_ffn_base",
        "input_layernorm",
        "post_attention_layernorm",
        "hc_post",
        "compressor",
        "indexer",
        "q_head_norm",
        "fuse_wqa_wkv",
        "n_local_heads",
        "wqkv_a",
        "wq_b",
        "wo_a",
        "wo_b",
        "q_norm",
        "kv_norm",
        "freqs_cis",
        "attn_sink",
        "compress_ratio",
    ),
    "srt/configs/model_config.py": ("context_len",),
    # SGLANG_AMD_MONO_DSV41_ENGRAM_SPLIT (``_engram_kv``): wkv's column slices on the
    # aiter MXFP8 route, its weight / scales as Fp8LinearMethod leaves them on gfx950
    "kernels/ops/gemm/mxfp8_aiter_gfx95.py": (
        "aiter_mxfp8_blockscaled_linear",
        "aiter_mxfp8_blockscaled_linear(weight_preshuffled)",
        "aiter_preshuffle_supported",
    ),
    # a token-parallel step's rows from their owners (``_gather_rows``)
    "srt/distributed/parallel_state.py": (
        "get_tp_group",
        "all_gather(dim)",
        "inplace_all_reduce",
        "outplace_all_reduce",
        "outplace_all_reduce(outplace_all_reduce_method)",
        "ca_comm",
        "unique_name",
    ),
    "srt/runtime_context.py": (
        "get_parallel",
        '"tp_rank"',
        '"tp_size"',
        '"tp_group"',
        "get_spec",
    ),
    "srt/utils/common.py": ("get_bool_env_var",),
    "kernels/ops/attention/dsv4/kv_layout.py": ("KVLayout", '"v4"'),
    "srt/speculative/ragged_verify.py": ("COMPACT",),
    "srt/mem_cache/deepseek_v4_compress_state.py": ("kv_score_buffer", "kv_score"),
    "srt/model_executor/forward_batch_info.py": ("encoder_swa_replay",),
}

# SGLang reads the kind alone, and wants a bound with it. The contracts bound each launch against its
# reference; a launch and SGLang's own layer, both within those bounds, are this close
NUMERICS = Numerics(NumericsKind.TOLERANCE, {"layer.out.rel": 0.06})


def api_of(name: str):
    from aklr.plugins.sglang.monokernels.deepseek_v41 import api

    return getattr(api, name)


def _covered_layers(config) -> list[int]:
    """The layers K1 and K2 can run: not hash-routed, compress ratio 0, 1 or 2."""
    first = getattr(config, "num_hash_layers", 0) or 0
    return [
        i
        for i in range(first, config.num_hidden_layers)
        if config.compress_ratios[i] in (0, 1, 2)
    ]


def _config_disable_reasons(cfg, hf_config) -> list[str]:
    """What ``SPEC.requires`` cannot state: PD roles other than a MoRI decode server, a
    value SGLang's attention gate must not take, aiter's own flag, and FlyDSL."""
    from sglang.srt.layers.attention.dsv4.unified_kv_gate import is_unified_kv_triton
    from sglang.srt.utils import get_bool_env_var

    reasons = []
    mode = cfg.disaggregation_mode
    if mode not in (None, "null"):
        if mode != "decode":
            reasons.append("PD monokernels support the decode role only")
        elif cfg.disaggregation_transfer_backend != "mori":
            reasons.append("PD monokernels require the mori transfer backend")
    if is_unified_kv_triton():
        reasons.append("needs the paged SWA cache, not unified_kv")
    if get_bool_env_var("AITER_FORCE_A8W4"):
        reasons.append(
            "needs the MXFP4 experts in aiter's gate / up interleaved layout, not "
            "AITER_FORCE_A8W4"
        )
    if importlib.util.find_spec("flydsl") is None:
        reasons.append("needs FlyDSL")
    return reasons


def token_parallel(rows: int, tp_size: int) -> bool:
    """Whether a target step of ``rows`` runs token parallel: each rank's seam, norms and
    qkv on its own share of the rows."""
    return tp_size > 1 and rows >= TOKEN_PAR_FROM and rows % tp_size == 0


def _model_disable_reasons(model, hf_config, copies: dict) -> list[str]:
    from sglang.srt.runtime_context import get_parallel

    heads = HF_CONFIG_HEADS // get_parallel().tp_size
    covered = _covered_layers(hf_config)
    other = sorted(set(range(hf_config.num_hidden_layers)) - set(covered))
    reasons = [f"layers {other}: no kernels (hash-routed, or another compress ratio)"]
    reasons, unseen = reasons if other else [], []
    for i in covered:
        layer = model.model.layers[i]
        a, moe = layer.self_attn, layer.mlp
        if not layer.hc_boundary_fused or moe.is_nextn or moe.is_hash:
            reasons.append(f"layer {i}: needs the fused mHC boundary and a routed MoE")
        if not getattr(moe.experts.w13_weight, "is_shuffled", False):
            reasons.append(f"layer {i}: MoE weights not in aiter's shuffle")
        if any(
            ("shared expert fp8", i, p, k) not in copies
            for p in _SHARED
            for k in ("weight", "scale")
        ):
            unseen.append(i)
        if a.q_head_norm or not a.fuse_wqa_wkv or a.n_local_heads != heads:
            reasons.append(
                f"layer {i}: K1 needs the fused wqkv_a, {heads} local heads and no "
                "q head norm"
            )
        if (a.compressor is not None or a.indexer is not None) and (
            a.compress_ratio not in (1, 2)
        ):
            reasons.append(
                f"layer {i}: a compressor or indexer at compress ratio "
                f"{a.compress_ratio}; SGLang's low-ratio sources serve ratio 1 or 2"
            )
        reasons += _indexer_reasons(i=i, attn=a)
        reasons += attn_layout_reasons(f"layer {i}", a)
    if shuffled_layout(model.model.layers[i].self_attn for i in covered) is None:
        reasons.append(
            "wqkv_a / wq_b / wo_b are aiter-preshuffled on some layers and row-major "
            "on others"
        )
    if unseen:
        reasons.append(
            "the shared expert's FP8 checkpoint tensors were not seen at load "
            f"(layers {unseen})"
        )
    return reasons



def _qkv_linears(attn) -> list:
    return [attn.wqkv_a] if attn.fuse_wqa_wkv else [attn.wq_a, attn.wkv]


def attn_layout_reasons(where: str, attn) -> list[str]:
    """K1 and K2 read wo_a row-major, and wqkv / wq_b / wo_b row-major or in the
    (16, 16) preshuffle of SGLang's MXFP8 aiter route; any other in-place reorder
    of an attention weight is unsupported."""
    linears = _qkv_linears(attn) + [attn.wq_b, attn.wo_a, attn.wo_b]
    if any(
        getattr(lin, "aiter_bpreshuffled", False)
        or getattr(lin, "mxfp8_native_ready", False)
        for lin in linears
    ) or getattr(attn.wo_a, "mxfp8_aiter_preshuffled", False):
        return [
            f"{where}: an FP8 linear method reordered an attention weight in place "
            "into a layout K1 / K2 do not read"
        ]
    return []


def _iq_readable(attn) -> bool:
    """Whether K1 reads the indexer's wq_b for the index query: MXFP8 e4m3 in the
    layout of the layer's own wq_b (row-major or aiter's (16, 16) preshuffle);
    else SGLang's chain computes it (``_index_query``), which reads any layout."""
    w = attn.indexer.wq_b
    return (
        w.weight.dtype == torch.float8_e4m3fn
        and not getattr(w, "aiter_bpreshuffled", False)
        and not getattr(w, "mxfp8_native_ready", False)
        and getattr(w, "mxfp8_aiter_preshuffled", False)
        == getattr(attn.wq_b, "mxfp8_aiter_preshuffled", False)
    )


def shuffled_layout(attns) -> bool | None:
    """Whether wqkv / wq_b / wo_b of these attentions are in aiter's (16, 16)
    preshuffle; None when they mix layouts."""
    seen = {
        bool(getattr(lin, "mxfp8_aiter_preshuffled", False))
        for a in attns
        for lin in _qkv_linears(a) + [a.wq_b, a.wo_b]
    }
    return seen.pop() if len(seen) == 1 else (False if not seen else None)


def _indexer_reasons(*, i: int, attn) -> list[str]:
    """What K2i needs of layer i's indexer past ``HF_CONFIG``: a candidate source's
    blocks (optional HF-config keys, so read off the indexer), and SGLang's
    decode-row query path, which ``_index_query`` runs."""
    ix = attn.indexer
    if ix is None:
        return []
    reasons = []
    if (ix.is_candidate_source or ix.uses_candidates) and (
        ix.candidate_topk_blocks,
        ix.candidate_block_size,
    ) != (TOPK_BLOCKS, BLOCK_ROWS):
        reasons.append(f"layer {i}: K2i scores candidate blocks of {TOPK_BLOCKS} x {BLOCK_ROWS} rows")
    if ix.weights_proj_hip_max_tokens < MAX_ROWS or attn.freqs_cis.dtype != (
        torch.complex64
    ):
        reasons.append(
            f"layer {i}: K2i's query needs SGLang's split-K head-weight GEMV for "
            f"{MAX_ROWS} rows and a complex64 RoPE table"
        )
    return reasons


FULL_EMBEDDING = "_mono_full_embedding"


def embed(module, input_ids: torch.Tensor) -> torch.Tensor:
    """The tokens' embeddings: from the whole table kept at load, else the module."""
    full = module.__dict__.get(FULL_EMBEDDING)
    if full is None:
        return module(input_ids)
    return torch.nn.functional.embedding(input_ids, full)


def _load_tensor(copies: dict, model, name: str, tensor: torch.Tensor) -> None:
    """Keep the whole embedding table, and this rank's shard of each covered
    layer's FP8 shared expert, by its checkpoint name
    (``layers.{i}.ffn.shared_experts.{w1,w2,w3}.{weight,scale}``; the checkpoint's
    ``mtp.*`` layers do not match)."""
    from sglang.srt.runtime_context import get_parallel

    if name == "embed.weight":
        # a whole copy per rank skips the vocab-parallel all-reduce, which only adds zeros
        model.model.embed_tokens.__dict__[FULL_EMBEDDING] = tensor.to(
            torch.cuda.current_device(), copy=True
        )
        return
    m = _CKPT_SHARED.fullmatch(name)
    if m is None or int(m["i"]) not in _covered_layers(model.config):
        return
    i, proj = int(m["i"]), _CKPT_PROJ[m["w"]]
    p = get_parallel()
    dim = 1 if proj == "down_proj" else 0  # the TP-sharded intermediate dimension
    t = tensor.view(torch.uint8)
    n = t.shape[dim] // p.tp_size
    shard = t.narrow(dim, p.tp_rank * n, n).to(torch.cuda.current_device())
    copies["shared expert fp8", i, proj, m["kind"]] = shard.contiguous()


# ---------------------------------------------------------------- weights


def e8m0(scale: torch.Tensor, tag: str) -> torch.Tensor:
    """f32 32 x 32 block scales as E8M0 codes: a power of two's exponent bits."""
    if scale.dtype != torch.float32:
        raise RuntimeError(f"{tag}: needs f32 block scales, got {scale.dtype}")
    bits = scale.contiguous().view(torch.int32)
    if not bool(((bits & 0x807FFFFF) == 0).all()):
        raise RuntimeError(f"{tag}: needs power-of-two (ue8m0) block scales")
    return (bits >> 23).to(torch.uint8)


def mxfp8_exact(w: torch.Tensor, tag: str):
    """A bf16 weight [N, K] as e4m3 with E8M0 32 x 32 block codes, bit for bit: a
    checkpoint FP8 weight that SGLang dequantized with power-of-two block scales."""
    n, k = w.shape
    blocks = w.float().view(n // 32, 32, k // 32, 32)
    amax = blocks.abs().amax(dim=(1, 3))
    # the smallest power of two that keeps each block within e4m3's 448
    e = torch.ceil(torch.log2(amax.clamp_min(2.0**-126) / 448.0)).clamp(-127, 127)
    scale = torch.exp2(e)[:, None, :, None]
    q = (blocks / scale).to(torch.float8_e4m3fn)
    if not torch.equal(
        (q.float() * scale).to(w.dtype), w.view(n // 32, 32, k // 32, 32)
    ):
        raise RuntimeError(f"{tag}: the bf16 weight is not MXFP8 at 32 x 32 blocks")
    return q.view(n, k).contiguous(), (e + 127).to(torch.uint8).contiguous()


def rope_table(freqs_cis: torch.Tensor, tables: list) -> torch.Tensor:
    """K1's and K2's RoPE table [positions, 64] f32 (32 cos, then 32 sin); equal
    tables share one copy (``tables``: the (freqs_cis, table) pairs so far)."""
    for f, t in tables:
        if f.shape == freqs_cis.shape and f.device == freqs_cis.device:
            if torch.equal(f, freqs_cis):
                return t
    t = torch.cat([freqs_cis.real, freqs_cis.imag], -1).float().contiguous()
    tables.append((freqs_cis, t))
    return t


class _Layer(msgspec.Struct):
    """One covered layer: its module, its ops' weights by their names, and its caches
    (bound at the layer's first launch)."""

    i: int
    module: Any
    front: dict  # K1's weights
    ffn: dict  # K2's weights
    query: dict | None = None  # an index source's index-query weights, where K1 reads them
    ratio: int = 0  # the compress ratio: which sparse key table K1 reads (0: none)
    # an index source: SGLang's compressor and indexer run between K1 and K2
    index: bool = False
    swa: Any = None  # the SWA cache, uint8 [pages, page bytes]
    comp: Any = None  # the compressed cache, the same layout
    plane: Any = None  # an indexer's FP4 index plane: (payload, scales, page8)
    # a KV source's ratio-2 compressor, for K1's (``_comp_args``): its tensors, or None
    cw: Any = None


def _keep(copies: dict, t: torch.Tensor, *key) -> torch.Tensor:
    copies[key] = t
    return t


def _codes(copies: dict, i: int, name: str, lin) -> torch.Tensor:
    return _keep(
        copies,
        e8m0(lin.weight_scale_inv, f"layer {i} {name}"),
        "e8m0 scale codes",
        i,
        name,
    )


def _weights(copies: dict, tables: list, layer, i: int, topk: int) -> _Layer:
    """Layer i's tensors as the launches read them."""
    from sglang.srt.runtime_context import get_parallel

    p, a, moe = get_parallel(), layer.self_attn, layer.mlp
    heads, groups = HF_CONFIG_HEADS // p.tp_size, 8 // p.tp_size
    e, u8, e4m3 = moe.experts, torch.uint8, torch.float8_e4m3fn
    n = moe.gate.weight.shape[0]  # the routed experts, before a fused shared one

    def gate_up(kind):
        parts = [copies.pop(("shared expert fp8", i, q, kind)) for q in _SHARED[:2]]
        return _keep(copies, torch.cat(parts), "shared expert fp8", i, "gate_up", kind)

    def down(kind):
        return copies["shared expert fp8", i, "down_proj", kind]

    if a.fuse_wqa_wkv:
        wqkv, wqkv_s = a.wqkv_a.weight, _codes(copies, i, "wqkv_a", a.wqkv_a)
    else:  # the DSpark draft's wq_a and wkv as K1's one weight (a copy)
        u8s = [lin.weight.view(torch.uint8) for lin in (a.wq_a, a.wkv)]
        wqkv = _keep(copies, torch.cat(u8s).view(a.wq_a.weight.dtype), "wqkv fp8", i)
        wqkv_s = _keep(
            copies,
            torch.cat([e8m0(lin.weight_scale_inv, f"layer {i} {n_}") for n_, lin in (("wq_a", a.wq_a), ("wkv", a.wkv))]),
            "e8m0 scale codes",
            i,
            "wqkv",
        )
    cos_sin = rope_table(a.freqs_cis, tables)
    front = {
        "hc_fn": layer.hc_attn_fn,
        "hc_scale": layer.hc_attn_scale,
        "hc_base": layer.hc_attn_base,
        "norm_weight": layer.input_layernorm.weight,
        "wqkv": wqkv,
        "wqkv_scale": wqkv_s,
        "q_norm_weight": a.q_norm.weight,
        "kv_norm_weight": a.kv_norm.weight,
        "wqb": a.wq_b.weight,
        "wqb_scale": _codes(copies, i, "wq_b", a.wq_b),
        "cos_sin": cos_sin,
    }
    ix = getattr(a, "indexer", None)
    query = None
    if ix is not None and _iq_readable(a):
        query = {
            "index_wq_b": ix.wq_b.weight,
            "index_wq_b_scale": _codes(copies, i, "index wq_b", ix.wq_b),
            "index_weights_proj": ix.weights_proj.weight,
            "index_weight_scale": float(ix.head_weight_scale),
        }
    if a.wo_a.weight.dtype == e4m3:
        woa, woa_s = a.wo_a.weight, _codes(copies, i, "wo_a", a.wo_a)
    else:  # SGLang dequantized the checkpoint's FP8 wo_a to bf16 at load
        woa, woa_s = mxfp8_exact(a.wo_a.weight.reshape(groups * 1024, heads // groups * HEAD_DIM), f"layer {i} wo_a")
        _keep(copies, woa, "wo_a mxfp8", i, "weight")
        _keep(copies, woa_s, "wo_a mxfp8", i, "scale")
    sink = a.attn_sink.detach()[p.tp_rank * heads : (p.tp_rank + 1) * heads]
    ffn = {
        "sink": _keep(copies, sink.float().contiguous(), "f32 attention sinks", i),
        "cos_sin": cos_sin,
        "woa": woa,
        "woa_scale": woa_s,
        "wob": a.wo_b.weight,
        "wob_scale": _codes(copies, i, "wo_b", a.wo_b),
        "hc_fn": layer.hc_ffn_fn,
        "hc_scale": layer.hc_ffn_scale,
        "hc_base": layer.hc_ffn_base,
        "norm_weight": layer.post_attention_layernorm.weight,
        "router_weight": moe.gate.weight,
        "correction_bias": _keep(copies, moe.gate.e_score_correction_bias.float(), "f32 router bias", i),
        "w13": e.w13_weight[:n],
        "w13_scale": e.w13_weight_scale_inv.view(u8)[: n * e.w13_weight.shape[1]],
        "w2": e.w2_weight[:n],
        "w2_scale": e.w2_weight_scale_inv.view(u8)[: n * e.w2_weight.shape[1]],
        "shared_gate_up": gate_up("weight").view(e4m3),
        "shared_gate_up_scale": gate_up("scale"),
        "shared_down": down("weight").view(e4m3),
        "shared_down_scale": down("scale"),
        "topk": topk,
    }
    L = _Layer(i, layer, front, ffn, query)
    L.ratio = a.compress_ratio
    # the DSpark draft's window-only attention has neither
    L.index = (
        getattr(a, "compressor", None) is not None
        or getattr(a, "indexer", None) is not None
    )
    L.cw = _comp_weights(a, i)
    return L


def _comp_weights(a, i: int) -> dict | None:
    """A ratio-2 KV source's compressor tensors as K1 reads them (in place), or None
    where K1 cannot run it (SGLang's then runs between K1 and K2)."""
    comp, ix = getattr(a, "compressor", None), getattr(a, "indexer", None)
    if not (
        comp is not None
        and a.compress_ratio == 2
        and getattr(comp, "use_fused_gate", False)
        and getattr(comp, "use_fused_compress", False)
        and ix is not None
        and ix.owns_k
    ):
        return None
    bf = torch.bfloat16
    # the real / imag interleaved view SGLang's c2 reads (a view: freqs_cis is contiguous)
    freqs = torch.view_as_real(a.freqs_cis).flatten(-2)
    out = {
        "comp_weight": comp.wkv_gate.weight,
        "comp_norm_weight": comp.norm.weight,
        "comp_eps": float(comp.norm.eps),
        "comp_freqs": freqs,
        "wk": ix.wk.weight,
        "k_norm_weight": ix.k_norm.weight,
        "k_norm_eps": float(ix.k_norm.eps),
    }
    want = {
        "comp_weight": ((1024, HIDDEN), bf),
        "comp_norm_weight": ((512,), bf),
        "comp_freqs": (None, torch.float32),
        "wk": ((INDEX_DIM, 512), bf),
        "k_norm_weight": ((INDEX_DIM,), bf),
    }
    for name, (shape, dtype) in want.items():
        t = out[name]
        if not (
            t.dtype == dtype
            and t.is_contiguous()
            and (shape is None or tuple(t.shape) == shape)
            and (shape is not None or t.shape[-1] == 64)
        ):
            logger.warning(
                "monokernel: layer %d keeps SGLang's compressor: %s %s %s",
                i, name, tuple(t.shape), t.dtype,
            )  # fmt: skip
            return None
    return out


def _boundary_out(layer, defer_post, x, residual, post, comb, pre):
    """What the fused boundary returns: (hidden_states, pre, pending post); with
    ``defer_post`` this layer's post stays pending for the next layer."""
    post = post.view(post.shape[0], -1)
    if defer_post:
        return None, pre, (x, residual, post, comb)
    return layer.hc_post(x, residual, post, comb), pre, None


# ---------------------------------------------------------------- the launches


def _described(call: dict) -> str:
    """A call's arguments: each tensor's shape, strides, dtype and address mod 16, each scalar's value."""
    return ", ".join(
        f"{k} {tuple(v.shape)} {v.stride()} {v.dtype} @{v.data_ptr() % 16}" if isinstance(v, torch.Tensor) else f"{k}={v}"
        for k, v in call.items()
    )


_UNSERVED: set = set()


def unserved(name: str, got, call: dict) -> bool:
    """Whether ``got``, an op's answer to ``call``, is a fallback; the first of each (op, reason) logged with the
    call that missed: SGLang's code runs instead."""
    from aklr.core.runtime.dispatch import FallbackReason

    if not isinstance(got, FallbackReason):
        return False
    if (name, got) not in _UNSERVED:
        _UNSERVED.add((name, got))
        logger.warning("monokernel: AKLR serves no %s (%s), SGLang's code runs: %s", name, got.value, _described(call))
    return True


def post_combine(layer, pending, pre, hc: int):
    """The streams the owed post ``pending`` (x, residual, post, comb) of ``layer`` settles and their
    mhc_combine by ``pre``: ``deepseek_v41_post_combine`` where AKLR serves the call, else SGLang's
    hc_post and mhc_combine."""
    x, residual, post, comb = pending
    m = residual.shape[0]
    call = {
        "x": x, "residual": residual, "post": post.view(m, hc), "comb": comb, "pre": pre,
        "residual_out": torch.empty_like(residual), "combined": residual.new_empty(m, residual.shape[2]),
    }  # fmt: skip
    if not unserved("deepseek_v41_post_combine", api_of("deepseek_v41_post_combine")(**call), call):
        return call["residual_out"], call["combined"]
    from sglang.kernels.ops.layernorm.mhc import mhc_combine

    streams = layer.hc_post(x, residual, post, comb)
    return streams, mhc_combine(streams.flatten(1), pre, hc, streams.dtype)


def post_combine_norm(layer, pending, pre, hc: int, norm):
    """``post_combine`` and the RMSNorm ``norm`` of its combine in one launch, ``deepseek_v41_post_combine_norm``:
    (streams, combine, normed), or None where AKLR does not serve the call."""
    x, residual, post, comb = pending
    m = residual.shape[0]
    combined = residual.new_empty(m, residual.shape[2])
    call = {
        "x": x, "residual": residual, "post": post.view(m, hc), "comb": comb, "pre": pre, "norm_weight": norm.weight,
        "eps": float(getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6))),
        "residual_out": torch.empty_like(residual), "combined": combined, "normed": torch.empty_like(combined),
    }  # fmt: skip
    if unserved("deepseek_v41_post_combine_norm", api_of("deepseek_v41_post_combine_norm")(**call), call):
        return None
    return call["residual_out"], combined, call["normed"]


def post_gate(engram, layer, pending, kv, input_ids):
    """``engram``'s gate on the streams the owed post ``pending`` (x, residual, post, comb) of ``layer``
    settles: ``deepseek_v41_post_gate`` where AKLR serves the call, else SGLang's hc_post and engram_gate."""
    x, residual, post, comb = pending
    t, hc, _ = residual.shape
    image = engram.image_token_id is not None
    call = {
        "x": x, "residual": residual, "post": post.view(t, hc), "comb": comb, "kv": kv, "q_weight": engram.q_weight,
        "k_weight": engram.k_weight, "image_tokens": image, "input_ids": input_ids if image else None,
        "image_token_id": engram.image_token_id if image else 0, "eps": float(engram.eps),
        "clamp_value": float(engram.clamp_value), "out": torch.empty_like(residual),
    }  # fmt: skip
    if not unserved("deepseek_v41_post_gate", api_of("deepseek_v41_post_gate")(**call), call):
        return call["out"]
    from sglang.srt.layers.engram import engram_gate

    return engram_gate(
        layer.hc_post(x, residual, post, comb), kv, engram.q_weight, engram.k_weight, engram.eps,
        engram.clamp_value, input_ids if image else None, engram.image_token_id,
    )  # fmt: skip


def warm_posts(layer, weight, hc: int, *, norm=None, engram=None, rows: int = 6) -> None:
    """The fused posts' ops on zero rows outside any capture, where they compile: ``post_combine``, and
    ``post_combine_norm`` with ``norm`` or ``post_gate`` with ``engram``."""
    h = weight.shape[0]
    z = functools.partial(torch.zeros, dtype=torch.float32, device=weight.device)
    bf = torch.bfloat16
    pending = (z(rows, h, dtype=bf), z(rows, hc, h, dtype=bf), z(rows, hc), z(rows, hc, hc))
    post_combine(layer, pending, z(rows, hc), hc)
    if norm is not None:
        post_combine_norm(layer, pending, z(rows, hc), hc, norm)
    if engram is not None:
        post_gate(engram, layer, pending, z(rows, (hc + 1) * h, dtype=bf), z(rows, dtype=torch.int64))


def _fell_back(what: str, out, call=None) -> None:
    from aklr.core.runtime.dispatch import FallbackReason

    if isinstance(out, FallbackReason):
        # a captured graph cannot fall back within a step
        args = "" if call is None else "; " + _described(call)
        raise RuntimeError(f"DeepSeek-V4.1 monokernel: {what} fell back: {out.value}{args}")


class _Launches:
    """One rank's launches on one model (the target's, or the DSpark draft's stages): the
    buffers upstream's runner held, which the layers of a step share and a captured graph
    reads at the addresses it recorded, and the calls of the ops on them."""

    def __init__(self, device, tp: int, rank: int, shuffled: bool, *, draft: bool = False):
        self.device, self.tp, self.rank, self.draft = device, tp, rank, draft
        self.heads = HF_CONFIG_HEADS // tp
        # SGLang's V4 pools' padded pages, and its MXFP8 linears as it holds them
        self.layout = "shuffled_16x16" if shuffled else "padded_pages"
        bf, f32, i32 = torch.bfloat16, torch.float32, torch.int32
        z = lambda *shape, dtype=bf: torch.zeros(*shape, dtype=dtype, device=device)  # noqa: E731
        # K1's outputs, K2's inputs
        self.q = z(MAX_ROWS, self.heads, HEAD_DIM)
        self.res_mid = z(MAX_ROWS, HC, HIDDEN)
        self.post_a = z(MAX_ROWS, HC, dtype=f32)
        self.comb_a = z(MAX_ROWS, HC, HC, dtype=f32)
        self.pre_a = z(MAX_ROWS, HC, dtype=f32)
        # K2's key table, by K1 (by K2 on an index source): a slot a key, (kv_len, ntopk) a token
        self.kt = z(MAX_ROWS, KEYS, dtype=i32)
        self.klen = z(2 * MAX_ROWS, dtype=i32)
        # a window-only layer's top-k: none (K1 reads the table, ntopk is 0)
        self.no_topk = z(MAX_ROWS, TOPK, dtype=i32)
        self.no_topk_lens = z(MAX_ROWS, dtype=i32)
        # the first layer's incoming pre mix: copy 0 of the broadcast embedding
        self.first_pre = z(MAX_ROWS, HC, dtype=f32)
        self.first_pre[:, 0] = 1.0
        # a settled residual's unread post: K1 reads none of these
        self.no_x = z(MAX_ROWS, HIDDEN)
        self.no_post = z(MAX_ROWS, HC, dtype=f32)
        self.no_comb = z(MAX_ROWS, HC, HC, dtype=f32)
        # a K1 call's stand-ins for a dispatch check, made once: a check inside a capture records no kernel
        # (the residual apart from residual_out: an output aliasing an input is out of contract)
        self.no_residual = z(MAX_ROWS, HC, HIDDEN)
        self.no_pos = z(MAX_ROWS, dtype=torch.int64)
        self.no_slot = z(MAX_ROWS, dtype=i32)
        # (layer, rows): why AKLR serves no compressor in that layer's K1 at those rows, or None
        self.comp_verdicts: dict = {}
        # the (rows, rows a request or None: any, page8 or None: any) K2i is not served at (``check_served``)
        self.k2i_off: set = set()
        # an index source's K1 outputs, its compressor and indexer's inputs
        self.normed = z(MAX_ROWS, HIDDEN)
        self.qr = z(MAX_ROWS, Q_RANK)
        # K1's index query, in SGLang's index_q_rope_pack_weights_flydsl layout
        self.iq = z(MAX_ROWS, INDEX_HEADS, INDEX_DIM // 2, dtype=torch.int8)
        self.iqs = z(MAX_ROWS, 1, 4, 16, 4, dtype=torch.uint8)
        self.iw = z(MAX_ROWS, INDEX_HEADS)
        # DSpark's captures, [MAX_ROWS, layers * hidden] (``_Built._capture``); a block for none
        self.no_captures = z(MAX_ROWS, HIDDEN)
        # the index sources' indexer (``enable_k2i``): the target's only
        self.ilog = None
        # a KV source's compressor in K1 (``deepseek_v41_compress_attn_front``): the target's only
        self.comp_on = False
        # a request's rows in the steps K2i and the compressor serve
        self.per_reqs = (1,)
        # the compress ratios whose top-k the layers read, and the index sources' (``_step_tensors``)
        self.topk_ratios: list = []
        self.index_ratios: list = []

    def enable_k2i(self, bound_max: int) -> None:
        """K2i's buffers, for column bounds up to ``bound_max`` (the server's longest
        context: a ratio-1 source's compressed length). Sized before SGLang sizes the KV cache."""
        f32 = dict(dtype=torch.float32, device=self.device)
        i32 = dict(dtype=torch.int32, device=self.device)
        self.bound_max = -(-max(bound_max, COMPACT) // CHUNK) * CHUNK
        self.ilog = torch.empty(MAX_ROWS * self.bound_max, **f32)
        # the REINDEX table's outputs: blocks newest last, their index tiles, each row's columns
        self.cand_ids = torch.empty(MAX_ROWS, TOPK_BLOCKS, **i32)
        self.cand_table = torch.empty(MAX_ROWS, TOPK_BLOCKS, **i32)
        self.cand_bound = torch.empty(MAX_ROWS, **i32)
        # the compact top-k as one page at slot 0, so a column is its own slot
        self.compact_pos = torch.empty(MAX_ROWS, TOPK, **i32)
        self.compact_table = torch.zeros(MAX_ROWS, 1, **i32)
        self.plans = {ratio: torch.zeros(PLAN_CTAS, 4, **i32) for ratio in (1, 2)}

    def own(self, rows: int, tok_par: bool) -> slice:
        """This rank's stream rows of a step: its share where token parallel, else all."""
        if not tok_par:
            return slice(0, rows)
        n = rows // self.tp
        return slice(self.rank * n, (self.rank + 1) * n)

    def k1(self, L, x, residual, post, comb, pre, pos, slot, keys, *, tok_par, capture=None, comp=None):
        """K1 of layer ``L``: the previous layer's pending post (x, residual, post, comb) and pre,
        full-row tensors (a token-parallel step's rows past this rank's stale). Returns
        (q, residual, post, comb, pre), views of the buffers; an index source writes ``normed``,
        ``qr`` and its index query where its op takes it, a layer that does not the key table."""
        name, call = self._k1_call(L, x, residual, post, comb, pre, pos, slot, keys, tok_par, capture, comp)
        _fell_back(f"layer {L.i}'s {name}", api_of(name)(**call), call)
        M = residual.shape[0]
        return self.q[:M], self.res_mid[:M], self.post_a[:M], self.comb_a[:M], self.pre_a[:M]

    def _k1_call(self, L, x, residual, post, comb, pre, pos, slot, keys, tok_par, capture=None, comp=None):
        """(the op, its call) of ``k1``."""
        M = residual.shape[0]
        own = self.own(M, tok_par)
        n = own.stop - own.start
        fold = x is not None
        captures, block = (self.no_captures[:M], -1) if capture is None else capture
        call = {
            "x": x[own] if fold else self.no_x[:n],
            "residual": residual[own],
            "post": post.view(M, HC)[own] if fold else self.no_post[:n],
            "comb": comb[own] if fold else self.no_comb[:n],
            "pre": pre[own],
            "positions": pos,
            "slots": slot,
            "swa_cache": L.swa,
            **L.front,
            "q": self.q[:M],
            "residual_out": self.res_mid[own],
            "post_out": self.post_a[own],
            "comb_out": self.comb_a[own],
            "pre_out": self.pre_a[own],
            "fold": fold,
            "tp_size": self.tp,
            "layout": self.layout,
        }
        if not L.index:
            name = "deepseek_v41_attn_front"
            call |= {
                "window_slots": keys[0][:M],
                "window_lens": keys[1][:M],
                "topk_slots": keys[2][:M],
                "topk_lens": keys[3][:M],
                "captures": captures[own],
                "capture": block,
                "key_table": self.kt[:M],
                "key_lens": self.klen[: 2 * M].view(2, M),
                "token_parallel": tok_par,
            }
        else:
            call |= {"normed": self.normed[:M], "qr": self.qr[:M]}
            if self.query_fused(L, M):
                call |= {
                    **L.query,
                    "index_q": self.iq[:M],
                    "index_q_scale": self.iqs[:M],
                    "index_weights": self.iw[:M],
                }
                if comp is not None:
                    name = "deepseek_v41_compress_attn_front"
                    call |= comp
                else:
                    name = "deepseek_v41_index_query_attn_front"
                    call["token_parallel"] = tok_par
            else:
                name = "deepseek_v41_index_attn_front"
                call["token_parallel"] = tok_par
        return name, call

    @staticmethod
    def query_fused(L, rows: int) -> bool:
        """Whether layer ``L``'s K1 computes its index query at ``rows``; else SGLang's chain does."""
        return L.query is not None and rows >= INDEX_QUERY_FROM

    def k2(self, L, M, pos, *, tok_par, slot=None, keys=None):
        """K2 of layer ``L`` on K1's outputs (``k1``): (out, residual, post, comb, pre), full-row
        tensors whose rows past this rank's are stale where token parallel."""
        name, call, outs = self._k2_call(L, M, pos, tok_par, slot, keys)
        _fell_back(f"layer {L.i}'s {name}", api_of(name)(**call), call)
        return outs

    def _k2_call(self, L, M, pos, tok_par, slot=None, keys=None):
        """(the op, its call, its outputs) of ``k2``."""
        own = self.own(M, tok_par)
        outs = (
            torch.empty(M, HIDDEN, dtype=torch.bfloat16, device=self.device),
            torch.empty(M, HC, HIDDEN, dtype=torch.bfloat16, device=self.device),
            torch.empty(M, HC, 1, dtype=torch.float32, device=self.device),
            torch.empty(M, HC, HC, dtype=torch.float32, device=self.device),
            torch.empty(M, HC, dtype=torch.float32, device=self.device),
        )
        call = {
            "q": self.q[:M],
            "swa_cache": L.swa,
            "positions": pos,
            "residual": self.res_mid[own],
            "post": self.post_a[own],
            "comb": self.comb_a[own],
            "pre": self.pre_a[own],
            **L.ffn,
            "token_parallel": tok_par,
            "tp_size": self.tp,
            "layout": self.layout,
            "out": outs[0][own],
            "residual_out": outs[1][own],
            "post_out": outs[2].view(M, HC)[own],
            "comb_out": outs[3][own],
            "pre_out": outs[4][own],
        }
        if L.index:
            name = "deepseek_v41_index_attn_ffn"
            call |= {
                "comp_cache": L.comp,
                "slots": slot,
                "window_slots": keys[0][:M],
                "window_lens": keys[1][:M],
                "topk_slots": keys[2][:M],
                "topk_lens": keys[3][:M],
            }
        else:
            name = "deepseek_v41_attn_ffn"
            call |= {
                "comp_cache": L.comp if L.ratio else None,
                "key_table": self.kt[:M],
                "key_lens": self.klen[: 2 * M].view(2, M),
            }
        return name, call, outs

    # ------------------------------------------------------------ K2i

    def walk_plan(self, *, ratio, bounds, per_req) -> None:
        """The step's FULL walk plan of compress ratio ``ratio`` from device bounds: once a step and
        ratio, before its first FULL or producer layer, which both read it."""
        call = {"seq_lens": bounds, "rows_per_request": per_req, "walk_plan": self.plans[ratio]}
        _fell_back("the index walk plan", api_of("deepseek_v41_index_walk_plan")(**call), call)

    def select(
        self, *, kind, rows, per_req, ratio, query, plane, page_table, bounds, raw_out, page_out,
        candidates=None, reindex_table_built=False, cols=None,
    ):  # fmt: skip
        """An index source's top-512 of each row (``kind``: full, producer or reindex), into SGLang's
        sparse indices ``raw_out`` / ``page_out``. FULL and producer layers read the step's walk plan
        of ``ratio``; a producer returns its candidate blocks for the step's REINDEX layers."""
        from sglang.kernels.ops.attention.dsv4.candidate_blocks_hip import (
            select_candidate_blocks_hip,
            topk_transform_paged_hip,
        )

        payload, scale, page8 = plane
        q_fp4, q_scale, weights = query
        index = {
            "index_q": q_fp4.view(torch.int8).view(rows, INDEX_HEADS, INDEX_DIM // 2),
            "index_q_scale": q_scale.view(torch.uint8).view(rows, 1, 4, 16, 4),
            "index_weights": weights,
            "index_k": payload,
            "index_k_scale": scale,
            "rows_per_request": per_req,
            "page8": page8,
        }
        if kind == "reindex":
            ids, lens = self.cand_ids[:rows], self.cand_bound[:rows]
            table = self.cand_table[:rows]
            if not reindex_table_built:
                call = {
                    "block_ids": _aligned(candidates.ids), "page_table": page_table, "seq_lens": bounds,
                    "rows_per_request": per_req, "block_ids_out": ids, "block_table": table, "block_lens": lens,
                }  # fmt: skip
                _fell_back("the index reindex table", api_of("deepseek_v41_index_reindex_table")(**call), call)
            compact = self.ilog[: rows * COMPACT].view(rows, COMPACT)
            call = {**index, "block_table": table, "block_lens": lens, "logits": compact}
            _fell_back("the index reindex logits", api_of("deepseek_v41_index_reindex_logits")(**call), call)
            pos = self.compact_pos[:rows]
            topk_transform_paged_hip(
                scores=compact,
                seq_lens=lens,
                page_table=self.compact_table[:rows],
                page_indices=pos,
                page_size=COMPACT,
                raw_indices=None,
            )
            # SGLang's sparse indices, through aligned copies where they are not
            raw, page = _aligned(raw_out), _aligned(page_out)
            call = {"compact_cols": pos, "block_ids": ids, "page_table": page_table, "raw_out": raw, "page_out": page}
            _fell_back("the index map compact", api_of("deepseek_v41_index_map_compact")(**call), call)
            for dst, src in ((raw_out, raw), (page_out, page)):
                if src is not dst:
                    dst.copy_(src)
            return None
        # as wide as SGLang's logits for its top-k: the page table's columns, the server's longest bound at most
        width = min(page_table.shape[1] * PLANE_ROWS, self.bound_max)
        logits = self.ilog[: rows * width].view(rows, width)
        call = {**index, "page_table": page_table, "seq_lens": bounds, "walk_plan": self.plans[ratio], "logits": logits}
        _fell_back("the index logits", api_of("deepseek_v41_index_logits")(**call), call)
        published = None
        if kind == "producer":
            published = select_candidate_blocks_hip(
                logits=logits,
                seq_lens=bounds,
                topk_blocks=TOPK_BLOCKS,
                block_size=BLOCK_ROWS,
            )
        # aklr: the bounded width picks SGLang's one-launch top-k; rows keep their stride
        if kind == "full" and cols is not None and cols < logits.shape[1]:
            logits = logits[:, :cols]
        topk_transform_paged_hip(
            scores=logits,
            seq_lens=bounds,
            page_table=page_table,
            page_indices=page_out,
            page_size=PLANE_ROWS,
            raw_indices=raw_out,
        )
        return published

    # ------------------------------------------------------------ warm-up

    def _stand_in(self, M: int, swa_width: int) -> dict:
        """A step's stand-in tensors at ``M`` rows: a pool of its own, every row's slot -1 (a pad row,
        which writes nothing), no keys."""
        i32 = dict(dtype=torch.int32, device=self.device)
        page_bytes = -(-256 * RECORD // 576) * 576
        cache = torch.zeros(1, page_bytes, dtype=torch.uint8, device=self.device)
        return {
            "pos": torch.zeros(M, dtype=torch.int64, device=self.device),
            "slot": torch.full((M,), -1, dtype=torch.int32, device=self.device),
            "keys": (
                torch.full((M, swa_width), -1, **i32),
                torch.zeros(M, **i32),
                torch.full((M, TOPK), -1, **i32),
                torch.zeros(M, **i32),
            ),
            "cache": pages("a stand-in pool", cache, 256),
            "residual": torch.zeros(M, HC, HIDDEN, dtype=torch.bfloat16, device=self.device),
        }

    def _comp_stand_in(self, M: int, per_req: int, ring: int) -> dict:
        """A compressor's stand-in tensors: no row completes a pair or parks one."""
        dev = self.device
        return {
            "req_indices": torch.zeros(M, dtype=torch.int64, device=dev),
            "comp_slots": torch.zeros(M, dtype=torch.int32, device=dev),
            "index_slots": torch.zeros(M, dtype=torch.int64, device=dev),
            "kv_ring": torch.zeros(ring, 1024, dtype=torch.float32, device=dev),
            "comp_cache": pages(
                "a stand-in pool", torch.zeros(1, -(-128 * RECORD // 576) * 576, dtype=torch.uint8, device=dev), 128
            ),
            "index_k": torch.zeros(1, 1, 4, PLANE_ROWS, 16, dtype=torch.uint8, device=dev),
            "index_k_scale": torch.zeros(1, 1, 4, PLANE_ROWS, dtype=torch.uint8, device=dev),
            "rows_per_request": per_req,
            "ring_size": ring,
        }

    def warm(self, layers: dict, widths, *, tok_par_of, swa_width: int, comp_reqs=()) -> None:
        """Every op a routed step takes, once at each of ``widths``, on stand-in tensors and each kind of
        layer's weights: it compiles them outside any capture. Every rank calls them in one order (K1 and
        K2 run collectives). ``comp_reqs``: the (rows a request, ring size) a compressor in K1 takes."""
        kinds = {}
        for L in layers.values():
            kinds.setdefault((L.index, L.ratio > 0, L.query is not None, L.cw is not None), L)
        for M in widths:
            tok = tok_par_of(M)
            s = self._stand_in(M, swa_width)
            for L in kinds.values():
                L0 = msgspec.structs.replace(L, swa=s["cache"], comp=s["cache"])
                for fold in (False, True):
                    x = self.no_x[:M] if fold else None
                    post = self.no_post[:M].unsqueeze(-1) if fold else None
                    comb = self.no_comb[:M] if fold else None
                    self.k1(L0, x, s["residual"], post, comb, self.first_pre[:M], s["pos"], s["slot"], s["keys"], tok_par=tok)
                    if L.cw is not None and self.query_fused(L, M) and not tok:
                        for per_req, ring in comp_reqs:
                            if M % per_req == 0:
                                comp = {**L.cw, **self._comp_stand_in(M, per_req, ring)}
                                if self.comp_served(L0, M, comp):
                                    self.k1(L0, x, s["residual"], post, comb, self.first_pre[:M], s["pos"], s["slot"], s["keys"], tok_par=False, comp=comp)  # fmt: skip
                self.k2(L0, M, s["pos"], tok_par=tok, slot=s["slot"], keys=s["keys"])
            if self.ilog is not None:
                self._warm_k2i(M)
        torch.cuda.synchronize()

    def check_served(self, layers: dict, widths, *, tok_par_of, swa_width: int) -> None:
        """Raise unless AKLR serves every op a routed step takes at each of ``widths``: K1 and K2 of each
        kind of layer, K2i's. A captured graph cannot fall back within a step, nor can a step leave a
        layer to SGLang."""
        kinds = {}
        for L in layers.values():
            kinds.setdefault((L.index, L.ratio > 0, L.query is not None), L)
        unserved, k2i_unserved = {}, {}
        for M in widths:
            tok = tok_par_of(M)
            s = self._stand_in(M, swa_width)
            for L in kinds.values():
                L0 = msgspec.structs.replace(L, swa=s["cache"], comp=s["cache"])
                for fold in (False, True):
                    x = self.no_x[:M] if fold else None
                    post = self.no_post[:M].unsqueeze(-1) if fold else None
                    comb = self.no_comb[:M] if fold else None
                    calls = [self._k1_call(L0, x, s["residual"], post, comb, self.first_pre[:M], s["pos"], s["slot"], s["keys"], tok)]  # fmt: skip
                    if fold:
                        calls.append(self._k2_call(L0, M, s["pos"], tok, s["slot"], s["keys"])[:2])
                    for name, call in calls:
                        reason = api_of(name).fallback_reason(**call)
                        if reason is not None:
                            unserved.setdefault((name, reason.value), []).append(M)
            if self.ilog is not None:
                for name, call in self._k2i_calls(M):
                    reason = api_of(name).fallback_reason(**call)
                    if reason is not None:
                        # SGLang's indexer selects at such a step instead (``_select``)
                        self.k2i_off.add((M, call.get("rows_per_request"), call.get("page8")))
                        k2i_unserved.setdefault((name, reason.value), []).append(M)
        if k2i_unserved:
            logger.warning(
                "monokernel: AKLR serves no kernel of %s: SGLang's indexer selects at those steps",
                "; ".join(f"{name} at {sorted(set(rows))} rows ({why})" for (name, why), rows in k2i_unserved.items()),
            )
        if unserved:
            raise RuntimeError(
                "DeepSeek-V4.1 monokernel: AKLR serves no kernel of "
                + "; ".join(f"{name} at {sorted(set(rows))} rows ({why})" for (name, why), rows in unserved.items())
                + " (AKLR_MIN_SPEEDUP=0 serves unmeasured kernels)"
            )

    def k2i_on(self, M: int, per_req: int, page8: bool) -> bool:
        """Whether AKLR serves every K2i op a step of ``M`` rows, ``per_req`` a request, takes on a plane of
        ``page8``'s layout (``check_served``)."""
        return not any(
            (M, r, p) in self.k2i_off for r in (per_req, None) for p in (page8, None)
        )

    def _k2i_calls(self, M: int) -> list:
        """(op, call) of each K2i op a step of ``M`` rows may take, on stand-in tensors."""
        dev, i32 = self.device, dict(dtype=torch.int32, device=self.device)
        plane = {
            "index_k": torch.zeros(1, 1, 4, PLANE_ROWS, 16, dtype=torch.uint8, device=dev),
            "index_k_scale": torch.zeros(1, 1, 4, PLANE_ROWS, dtype=torch.uint8, device=dev),
        }
        query = {"index_q": self.iq[:M], "index_q_scale": self.iqs[:M], "index_weights": self.iw[:M]}
        page_table = torch.zeros(M, 1, **i32)
        bounds = torch.ones(M, **i32)
        calls = []
        for per_req in self.per_reqs:
            if M % per_req:
                continue
            calls.append(("deepseek_v41_index_walk_plan", {"seq_lens": bounds, "rows_per_request": per_req, "walk_plan": self.plans[1]}))
            calls.append((
                "deepseek_v41_index_reindex_table",
                {"block_ids": torch.full((M, TOPK_BLOCKS), -1, **i32), "page_table": page_table, "seq_lens": bounds,
                 "rows_per_request": per_req,
                 "block_ids_out": self.cand_ids[:M], "block_table": self.cand_table[:M], "block_lens": self.cand_bound[:M]},
            ))  # fmt: skip
            for page8 in (False, True):
                common = {**query, **plane, "rows_per_request": per_req, "page8": page8}
                calls.append((
                    "deepseek_v41_index_logits",
                    {**common, "page_table": page_table, "seq_lens": bounds, "walk_plan": self.plans[1],
                     "logits": self.ilog[: M * PLANE_ROWS].view(M, PLANE_ROWS)},
                ))  # fmt: skip
                calls.append((
                    "deepseek_v41_index_reindex_logits",
                    {**common, "block_table": self.cand_table[:M], "block_lens": self.cand_bound[:M],
                     "logits": self.ilog[: M * COMPACT].view(M, COMPACT)},
                ))  # fmt: skip
        calls.append((
            "deepseek_v41_index_map_compact",
            {"compact_cols": self.compact_pos[:M], "block_ids": self.cand_ids[:M], "page_table": page_table,
             "raw_out": torch.empty(M, TOPK, **i32), "page_out": torch.empty(M, TOPK, **i32)},
        ))  # fmt: skip
        return calls

    def comp_served(self, L, M, comp) -> bool:
        """Whether AKLR serves layer ``L``'s K1 with its compressor at ``M`` rows (``comp``: its tensors)."""
        return self.comp_unserved(L, M, comp) is None

    def comp_unserved(self, L, M, comp):
        """Why AKLR serves no K1 of layer ``L`` with its compressor at ``M`` rows, or None."""
        call = self._front_call_for_check(L, M, comp)
        return api_of("deepseek_v41_compress_attn_front").fallback_reason(**call)

    def _front_call_for_check(self, L, M, comp) -> dict:
        n = M
        return {
            "x": self.no_x[:n], "residual": self.no_residual[:n], "post": self.no_post[:n], "comb": self.no_comb[:n],
            "pre": self.first_pre[:n], "positions": self.no_pos[:M], "slots": self.no_slot[:M], "swa_cache": L.swa,
            **L.front,
            **L.query, **comp, "q": self.q[:M], "residual_out": self.res_mid[:n], "post_out": self.post_a[:n],
            "comb_out": self.comb_a[:n], "pre_out": self.pre_a[:n], "normed": self.normed[:M], "qr": self.qr[:M],
            "index_q": self.iq[:M], "index_q_scale": self.iqs[:M], "index_weights": self.iw[:M], "fold": True,
            "tp_size": self.tp, "layout": self.layout,
        }  # fmt: skip

    def _warm_k2i(self, M: int) -> None:
        """K2i's ops at ``M`` rows, on a stand-in plane and page table: no row sees a column."""
        dev, i32 = self.device, dict(dtype=torch.int32, device=self.device)
        bounds = torch.ones(M, **i32)
        page_table = torch.zeros(M, 1, **i32)
        plane = (
            torch.zeros(1, 1, 4, PLANE_ROWS, 16, dtype=torch.uint8, device=dev),
            torch.zeros(1, 1, 4, PLANE_ROWS, dtype=torch.uint8, device=dev),
        )
        query = (self.iq[:M], self.iqs[:M], self.iw[:M])
        raw = torch.empty(M, TOPK, **i32)
        page = torch.empty(M, TOPK, **i32)
        for per_req in sorted({1, *self.per_reqs}):
            if M % per_req:
                continue
            for page8 in (False, True):
                if not self.k2i_on(M, per_req, page8):
                    continue
                common = dict(rows=M, per_req=per_req, ratio=1, query=query, plane=(*plane, page8),
                              page_table=page_table, bounds=bounds, raw_out=raw, page_out=page)  # fmt: skip
                self.walk_plan(ratio=1, bounds=bounds, per_req=per_req)
                self.select(kind="full", **common)
                ids = torch.full((M, TOPK_BLOCKS), -1, **i32)
                self.select(kind="reindex", candidates=_Candidates(ids), **common)


class _Candidates(msgspec.Struct):
    """A stand-in for SGLang's CandidateBlocks: its ids alone, which the REINDEX table reads."""

    ids: Any


# ---------------------------------------------------------------- the step


def _launch(launches, L, plan, positions, forward_batch, pending_post, prev_pre, capture=None, tok_par=False):
    """K1, then K2, of layer ``L``: the previous layer's pending post (x, residual,
    post, comb) and pre in; K2's (x, residual, post, comb, pre) out, this layer's
    post pending. With no post owed (x None) the residual arrives settled: the
    first layer's broadcast embedding (no pre: copy 0), an Engram layer's
    residual, or a draft stage's input."""
    from sglang.srt.model_executor.forward_context import (
        get_attn_backend,
        get_token_to_kv_pool,
    )

    x, residual, post, comb = pending_post
    if L.swa is None:  # the layer's caches, at its first launch
        pool = get_token_to_kv_pool()
        L.swa = pages(f"layer {L.i}'s SWA cache", pool.get_swa_raw_buffer(L.i), pool.get_swa_key_page_size())
        if L.ratio:
            # SGLang types the compressed cache as e4m3; K2 addresses its records' bytes
            L.comp = pages(
                f"layer {L.i}'s compressed cache",
                pool.get_extra_key_buffer(L.i).view(torch.uint8),
                pool.get_extra_key_page_size(L.i),
            )
    backend, M = get_attn_backend(), residual.shape[0]
    if "k1" not in plan.state:
        _step_tensors(launches, plan, backend, forward_batch, positions, M)
    pos, slot, *window = plan.state["k1"]
    md = backend.forward_metadata.core_attn_metadata

    def keys_now():
        """The window, and the top-k of the layer's index source as it stands (its own: after K1); its
        lengths, which the step's metadata sets (``_step_tensors``)."""
        if not L.ratio:
            return (*window, launches.no_topk, launches.no_topk_lens)
        lens = plan.state.get(("topk lens", L.ratio))
        if lens is None:
            lens = plan.state["topk lens", L.ratio] = _aligned(md.sparse_topk_lengths(L.ratio))
        return (*window, _aligned(md.sparse_page_indices(L.ratio)), lens)

    keys = keys_now()
    if x is None:
        residual = residual.contiguous()  # the broadcast embedding may be a view
        if prev_pre is None:
            prev_pre = launches.first_pre[:M]
    comp = _comp_args(launches, L, plan, backend, forward_batch, M, tok_par)
    launches.k1(
        L, x, residual, post, comb, prev_pre, pos, slot, keys, tok_par=tok_par,
        capture=None if capture is None else capture(L, M), comp=comp,
    )  # fmt: skip
    if L.index:
        _select(
            launches=launches, L=L, plan=plan, backend=backend, positions=positions,
            pos=pos, forward_batch=forward_batch, M=M, comp_done=comp is not None,
        )  # fmt: skip
        keys = keys_now()
    # K2 reads K1's outputs from the launches' buffers
    return launches.k2(L, M, pos, tok_par=tok_par, slot=slot, keys=keys)


_UNALIGNED: set = set()


def _aligned(t: torch.Tensor) -> torch.Tensor:
    """``t``, or a copy of it where it does not start 16-byte aligned: AKLR's dispatch takes aligned
    tensors alone (a graph records the copy)."""
    return _aligned_all([t])[0]


def _aligned_all(tensors: list) -> list:
    """``_aligned`` of each of ``tensors``, the copies in one launch."""
    out, dst, src = list(tensors), [], []
    for i, t in enumerate(tensors):
        if t.data_ptr() % 16 == 0:
            continue
        if (key := (tuple(t.shape), t.dtype)) not in _UNALIGNED:
            _UNALIGNED.add(key)
            logger.info("monokernel: a %s %s tensor of SGLang's starts unaligned: copied", key[0], key[1])
        out[i] = torch.empty(t.shape, dtype=t.dtype, device=t.device)
        dst.append(out[i])
        src.append(t)
    if src:
        torch._foreach_copy_(dst, src)
    return out


def _step_tensors(launches, plan, backend, forward_batch, positions, M: int) -> None:
    """The step's metadata the launches read, which SGLang sets before the forward, into ``plan.state``: the
    positions, SWA slots and window (``"k1"``), each top-k ratio's lengths and each index ratio's bounds and
    page table (``_select``), those not 16-byte aligned copied in one launch (a graph records it)."""
    slot = backend.get_swa_out_cache_loc(forward_batch)[:M]
    if not (slot.dtype == torch.int32 and slot.is_contiguous()):
        slot = slot.to(torch.int32).contiguous()
    fm = backend.forward_metadata
    md = fm.core_attn_metadata
    named = {"pos": positions[:M].long().contiguous(), "slot": slot, "idx": md.swa_page_indices, "lens": md.swa_topk_lengths}
    for r in launches.topk_ratios:
        named["topk lens", r] = md.sparse_topk_lengths(r)
    for r in launches.index_ratios if launches.ilog is not None else ():
        meta = fm.low_ratio_indexer_metadata(r)
        if meta is None:
            continue
        bounds = meta.compressed_seq_lens
        if bounds.dtype != torch.int32 or not bounds.is_contiguous():
            bounds = bounds.to(torch.int32).contiguous()
        named["k2i bounds", r], named["k2i page table", r] = bounds, meta.page_table
    named = dict(zip(named, _aligned_all(list(named.values()))))
    plan.state["k1"] = tuple(named.pop(k) for k in ("pos", "slot", "idx", "lens"))
    plan.state.update(named)


def pages(what: str, cache: torch.Tensor, records: int) -> torch.Tensor:
    """SGLang's V4 pool ``cache``, uint8 [pages, page bytes] of ``records`` records a page padded to 576
    bytes, as the launches take it: a (pages, records, 1, 584) view of its pages (padded_pages)."""
    if not (
        cache.dtype == torch.uint8
        and cache.dim() == 2
        and cache.is_contiguous()
        and cache.shape[1] == -(-records * RECORD // 576) * 576
    ):
        raise RuntimeError(
            f"DeepSeek-V4.1 monokernel: {what}: {cache.dtype} {tuple(cache.shape)} {cache.stride()}, "
            f"want uint8 pages of {records} V4 records padded to 576 bytes"
        )
    return cache.as_strided((cache.shape[0], records, 1, RECORD), (cache.stride(0), RECORD, RECORD, 1))


def _comp_args(launches, L, plan, backend, forward_batch, M, tok_par):
    """K1's compressor of a ratio-2 KV source (``deepseek_v41_compress_attn_front``'s
    tensors), or None where SGLang's runs after K1 -- as ``_low_ratio_compress``
    dispatches, its fused kernels on a decode or a static verify step only."""
    if L.cw is None or tok_par or not launches.comp_on or not launches.query_fused(L, M):
        return None
    from sglang.srt.layers.attention.deepseek_v4_backend import (
        RaggedVerifyMode,
        read_ragged_verify_mode,
    )
    from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

    mode, per_req = forward_batch.forward_mode, plan.key.tokens_per_request
    if mode.is_decode():
        ok = per_req == 1
    else:
        ok = (
            mode.is_target_verify()
            and not backend.is_dspark_draft
            and read_ragged_verify_mode() is not RaggedVerifyMode.COMPACT
            and backend.speculative_num_draft_tokens == per_req > 1
            and M == forward_batch.batch_size * per_req
        )
    meta = backend.forward_metadata
    req = getattr(meta, "low_ratio_req_indices", None)
    if not (
        ok
        and L.i != backend.tail_source_kv_layer_id
        and not forward_batch.encoder_swa_replay
        and req is not None
        and req.shape[0] >= M
        and req.dtype == torch.int64
        and M % per_req == 0
    ):
        return None
    key = ("comp", L.i)
    if key not in plan.state:
        bound = _comp_bind(L, meta, req, get_token_to_kv_pool(), M, per_req)
        if bound is not None:
            verdict = (L.i, M)
            if verdict not in launches.comp_verdicts:
                reason = launches.comp_verdicts[verdict] = launches.comp_unserved(L, M, bound)
                if reason is not None:
                    logger.warning(
                        "monokernel: layer %d keeps SGLang's compressor at %d rows (%s): %s",
                        L.i, M, reason.value, _described(launches._front_call_for_check(L, M, bound)),
                    )  # fmt: skip
            if launches.comp_verdicts[verdict] is not None:
                bound = None
        plan.state[key] = bound
    return plan.state[key]


def _comp_bind(L, meta, req, pool, M, per_req):
    """``_comp_args``' tensors of one step: SGLang's ring, V4 pool, split index plane
    and the step's rows; None where the caches are not the layouts K1 writes."""
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout

    core = meta.core_metadata
    raw, iloc = core.raw_out_loc, core.c2_out_loc
    state = pool.get_attention_compress_states(L.i)
    ring = state.kv_score_buffer.kv_score
    reasons = []
    if pool.uniform_fp8 or pool.get_extra_key_layout(L.i) != KVLayout.V4:
        reasons.append("the compressed cache is not V4")
    if not (ring.dtype == torch.float32 and ring.is_contiguous() and ring.shape[-1] == 1024):
        reasons.append(f"a ring of {tuple(ring.shape)} {ring.dtype}")
    if iloc is None or iloc.dtype != torch.int64 or raw is None or not raw.is_contiguous():
        reasons.append("no int64 c2_out_loc / raw_out_loc")
    if not (
        pool.low_ratio_index_k_is_split(L.i)
        and not pool.low_ratio_index_k_page8(L.i)
        and pool.get_index_k_page_size(L.ratio) == PLANE_ROWS
    ):
        reasons.append(f"the index keys are not in the {PLANE_ROWS}-row split FP4 plane")
    if reasons:
        logger.warning(
            "monokernel: layer %d keeps SGLang's compressor: %s", L.i, "; ".join(reasons)
        )
        return None
    return {
        **L.cw,
        "req_indices": _aligned(req[:M]),
        "comp_slots": _aligned(raw[:M]),
        "index_slots": _aligned(iloc[:M]),
        "kv_ring": ring.view(-1, 1024),
        "comp_cache": L.comp,
        "index_k": pool.get_index_k_fp4_payload_buffer(L.i).view(torch.uint8),
        "index_k_scale": pool.get_index_k_fp4_scale_buffer(L.i),
        "rows_per_request": per_req,
        "ring_size": int(state.ring_size),
    }


def _select(
    *, launches, L, plan, backend, positions, pos, forward_batch, M, comp_done=False
) -> None:
    """An index source between K1 and K2.

    A KV source's compressor runs on K1's normed input, as SGLang's low-ratio path
    runs it before the attention (the other index sources read its keys) -- in K1
    itself where ``comp_done`` (``_comp_args``). The top-512
    then lands in SGLang's sparse indices of the ratio as SGLang's decode indexer
    (``low_ratio_index_topk_hip_decode``) decides, asking SGLang's own functions (a
    captured variant's answer under a graph): every row in order where SGLang scores
    nothing, else SGLang's top-k of K2i's logits (``_Launches.select``) -- every layer
    of a FULL step, or on a two-level step the candidate source (``producer``) and the
    layers after it, inside its blocks (``reindex``)."""
    from sglang.kernels.ops.attention.dsv4 import topk_transform_paged
    from sglang.srt.layers.attention.dsv4.low_ratio_backend_hip import (
        low_ratio_decode_rows_are_identity,
        low_ratio_decode_rows_fit_candidate_span,
        low_ratio_index_topk_hip_decode,
    )
    from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

    attn, r = L.module.self_attn, L.ratio
    if attn.compressor is not None and not comp_done:
        backend.forward_low_ratio_sources(
            layer=attn,
            x=launches.normed[:M],
            q_lora=None,
            positions=positions,
            forward_batch=forward_batch,
            run_indexer=False,
        )
    ix = attn.indexer
    if ix is None:
        return
    fm = backend.forward_metadata
    core, meta = fm.core_attn_metadata, fm.low_ratio_indexer_metadata(r)
    page_idx, raw_idx = core.sparse_page_indices(r), core.sparse_raw_indices(r)
    # as SGLang's indexer: it rewrites this ratio's indices in place
    core.drop_folded_sparse_indices(r)
    page8 = bool(get_token_to_kv_pool().low_ratio_index_k_page8(L.i))
    if not launches.k2i_on(M, plan.key.tokens_per_request, page8):
        # a step AKLR serves no K2i at: SGLang's decode indexer selects, at every index source of it
        low_ratio_index_topk_hip_decode(backend, attn, launches.normed[:M], launches.qr[:M], pos, forward_batch)
        return
    if low_ratio_decode_rows_are_identity(
        backend=backend, forward_batch=forward_batch, ratio=r
    ):
        # every row sees at most index_topk rows: its top-k is every row, in order
        topk_transform_paged(
            scores=torch.empty(
                (page_idx.shape[0], 1), dtype=torch.float32, device=page_idx.device
            ),
            seq_lens=meta.compressed_seq_lens,
            page_tables=meta.page_table,
            out_page_indices=page_idx,
            page_size=meta.compressed_page_size,
            out_raw_indices=raw_idx,
        )
        return
    fits = low_ratio_decode_rows_fit_candidate_span(
        backend=backend, forward_batch=forward_batch
    )
    two_level = (ix.is_candidate_source or ix.uses_candidates) and not fits
    kind = "full" if not two_level else "reindex" if ix.uses_candidates else "producer"
    # aklr: a step whose every context fits the candidate span sees at most span / r columns
    # a row; SGLang's top-k picks its launch from the scores' width, so a FULL layer hands it
    # that bound (``_Launches.select``'s ``cols``) where the bound fits its one-block path
    cols = _topk_cols(backend, r) if fits and kind == "full" else None
    if L.plane is None:  # the layer's index plane, at its first launch (eager)
        L.plane = _index_plane(L=L, M=M, meta=meta, raw_idx=raw_idx)
    # the step's int32 bounds of this ratio, shared by all its index sources
    bounds = plan.state.get(("k2i bounds", r))
    if bounds is None:
        bounds = meta.compressed_seq_lens
        if bounds.dtype != torch.int32 or not bounds.is_contiguous():
            bounds = bounds.to(torch.int32).contiguous()
        bounds = plan.state["k2i bounds", r] = _aligned(bounds)
        plan.state["k2i page table", r] = _aligned(meta.page_table)
    per_req = plan.key.tokens_per_request
    if launches.query_fused(L, M):
        query = (launches.iq[:M], launches.iqs[:M], launches.iw[:M])  # K1 computed it
    else:
        query = _index_query(
            attn=attn, x=launches.normed[:M], q_lora=launches.qr[:M], positions=pos
        )
    if kind != "reindex" and ("k2i plan", r) not in plan.state:
        # the step's walk plan of this ratio: its FULL and producer layers share it
        launches.walk_plan(ratio=r, bounds=bounds[:M], per_req=per_req)
        plan.state["k2i plan", r] = True
    published = launches.select(
        kind=kind,
        rows=M,
        per_req=per_req,
        ratio=r,
        query=query,
        plane=L.plane,
        page_table=plan.state["k2i page table", r][:M],
        bounds=bounds[:M],
        raw_out=raw_idx[:M],
        page_out=page_idx[:M],
        # the candidate source's blocks of this step, for the layers after it
        candidates=plan.state["k2i candidates"] if kind == "reindex" else None,
        # the step's REINDEX layers share one table (same blocks, page table, bounds)
        reindex_table_built=kind == "reindex" and ("k2i reindex", r) in plan.state,
        cols=cols,
    )
    if kind == "reindex":
        plan.state["k2i reindex", r] = True
    if kind == "producer":
        plan.state["k2i candidates"] = published


# aklr: SGLang's one-block top-k (``topk_main_kernel`` at level 1) takes rows up to this many
# columns; wider scores go to its two-launch split path on ROCm
TOPK_ONE_BLOCK_COLS = 16384


def _topk_cols(backend, ratio: int):
    """The scores' width ``_select`` hands SGLang's top-k on a step that fits the candidate span
    (aklr): the one-block path's, where no row of this ratio can be wider; None otherwise."""
    span = getattr(backend, "low_ratio_candidate_span", None)
    if not span or -(-span // ratio) > TOPK_ONE_BLOCK_COLS:
        return None
    return TOPK_ONE_BLOCK_COLS


def _index_query(*, attn, x, q_lora, positions) -> tuple:
    """SGLang's indexer query for decode rows (``low_ratio_backend_hip``'s split-K
    GEMV path, its path at K2i's row counts): the FP4 query, its scales and the
    scaled bf16 head weights."""
    from sglang.kernels.ops.attention.dsv4.fp4_indexer_hip import (
        index_q_rope_pack_weights_flydsl,
    )
    from sglang.kernels.ops.gemm.router_gemv_hip import rocm_router_gemv_split_k

    ix = attn.indexer
    q, _ = ix.wq_b(q_lora)
    return index_q_rope_pack_weights_flydsl(
        q=q,
        freqs_cis=attn.freqs_cis,
        positions=positions,
        rope_dim=ix.rope_head_dim,
        head_weight_partials=rocm_router_gemv_split_k(x=x, w=ix.weights_proj.weight),
        weight_scale=ix.head_weight_scale,
        num_heads=ix.n_heads,
    )


def _index_plane(*, L, M: int, meta, raw_idx) -> tuple:
    """The layer's FP4 index plane (payload, scales, page8), after the checks K2i needs of
    SGLang's index cache (it exists only after the forward's KV sizing, so not at attach)."""
    from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

    pool = get_token_to_kv_pool()
    reasons = []
    if not pool.low_ratio_index_k_is_split(L.i):
        reasons.append("the index keys are not in the split FP4 plane")
    if pool.get_index_k_page_size(L.ratio) != PLANE_ROWS:
        reasons.append(f"index pages of {pool.get_index_k_page_size(L.ratio)} rows")
    if meta.compressed_page_size != PLANE_ROWS or meta.page_table.shape[0] != M:
        reasons.append(
            f"an index page table of {tuple(meta.page_table.shape)} at "
            f"{meta.compressed_page_size} rows a page, for {M} rows"
        )
    if raw_idx is None:
        reasons.append("no sparse_raw_indices for the step")
    payload = pool.get_index_k_fp4_payload_buffer(L.i).view(torch.uint8)
    scale = pool.get_index_k_fp4_scale_buffer(L.i)
    pages = scale.shape[0]
    if not (
        payload.is_contiguous()
        and scale.is_contiguous()
        and scale.dtype == torch.uint8
        and tuple(payload.shape) == (pages, 1, 4, PLANE_ROWS, 16)
        and tuple(scale.shape) == (pages, 1, 4, PLANE_ROWS)
    ):
        reasons.append(
            f"a plane of payload {tuple(payload.shape)} and scales {tuple(scale.shape)} {scale.dtype}"
        )
    if reasons:
        raise RuntimeError(
            f"monokernel: layer {L.i}: K2i needs SGLang's FP4 index plane of "
            f"{PLANE_ROWS}-row pages: " + "; ".join(reasons)
        )
    # aklr: the pool's byte layout, which K2i's key loads are built for (SGLANG_HIP_DSV41_INDEX_K_PAGE8
    # keeps a ratio-1 pool as aiter's row-group 8-slot pages)
    page8 = bool(pool.low_ratio_index_k_page8(L.i))
    return payload, scale, page8


class _Built:
    """One rank's monokernels: the launches, each layer's weights, and the forward."""

    def __init__(self, lm, launches, layers: dict):
        self.lm, self.model, self.launches, self._layers = lm, lm.model, launches, layers
        self._normal_moe = lm.model.layers[min(layers)].mlp
        # DSpark's captures, [MAX_ROWS, layers * hidden]: K1 writes each layer's block
        self._packed: torch.Tensor | None = None

    def forward(
        self, plan, input_ids, positions, forward_batch, input_embeds=None, *_, **__
    ):
        """``DeepseekV4ForCausalLM.forward`` for a routed step: SGLang's input
        preparation and logits processor around the backbone."""
        from sglang.srt.layers.layer_boundary import get_attn_tp_context

        lm = self.lm
        input_ids, input_embeds = lm.prepare_language_model_inputs(
            input_ids, forward_batch, input_embeds
        )
        with get_attn_tp_context().maybe_input_scattered(forward_batch):
            out = self._backbone(
                plan, input_ids, positions, forward_batch, input_embeds
            )
        aux = None
        if lm.capture_aux_hidden_states:
            out, aux = out
        hidden, pre_hc_head = out
        return lm.logits_processor(
            input_ids,
            hidden,
            lm.lm_head,
            forward_batch,
            aux,
            hidden_states_before_norm=None if aux is not None else pre_hc_head,
        )

    def _backbone(self, plan, input_ids, positions, forward_batch, input_embeds):
        """``DeepseekV4Model.forward``: the embedding, each layer as K1 and K2,
        SGLang's Engram writes, then the head's combine and norm."""
        from sglang.kernels.ops.layernorm.mhc import hc_broadcast, mhc_combine

        m = self.model
        self._warm_normal_moe()
        x = (
            input_embeds
            if input_embeds is not None
            else embed(m.embed_tokens, input_ids)
        )
        # the compressor caches each step's rotary tables on the batch
        for attr in ("freqs_cis_c4", "freqs_cis_c128"):
            if hasattr(forward_batch, attr):
                delattr(forward_batch, attr)
        hash_ids = None
        engram_rows = {}
        if m.engram_hasher is not None:
            hash_ids = m.engram_hasher(input_ids, forward_batch)
            engram_rows = self._engram_rows(hash_ids)
        engram_kv = self._engram_kv(engram_rows)
        aux = None if m.dspark_layers_to_capture is None else []
        plan.state["dspark_aux"] = aux
        pending, pre = (None, hc_broadcast(x, m.hc_mult), None, None), None
        plan.state["tok_par"] = token_parallel(x.shape[0], self.launches.tp)
        tok_par = plan.state["tok_par"]
        fuse = True  # the owed post rides in its reader's launch (``post_combine``, ``post_gate``)
        for i in range(m.start_layer, m.end_layer):
            engram = m.layers[i].engram
            if engram is not None:
                # image rows bypass Engram on every step, as in SGLang (its gate keeps
                # them): a graph cannot branch on mm inputs
                pending = (None, self._engram(i, engram, pending, hash_ids, engram_rows,
                                              input_ids, forward_batch,
                                              engram_kv.get(engram.layer_hash_index)),
                           None, None)  # fmt: skip
            nxt = m.layers[i + 1] if i + 1 < m.end_layer else None
            # an Engram layer reads the settled residual: a post owed into it only where
            # its gate's launch takes the post; the last layer's owed to the head's combine
            if nxt is None:
                defer = fuse and not (tok_par and aux is None)
            else:
                defer = nxt.engram is None or fuse
            hidden, pre, post = self._layer(
                self._layers[i], plan, positions, forward_batch, pending, pre, defer
            )
            pending = post if defer else (None, hidden, None, None)
        last = m.layers[m.end_layer - 1]
        if pending[0] is None:
            residual = pending[1]
            if tok_par and aux is None:
                # the head's combine reads every row's residual and pre
                residual, pre = self._gather_rows([residual, pre])
            # mhc_combine widens x on load: no f32 copy first
            combined = mhc_combine(residual.flatten(1), pre, m.hc_mult, residual.dtype)
        else:
            residual, combined = post_combine(last, pending, pre, m.hc_mult)
        pre_hc_head = residual.flatten(1)
        hidden = m.norm(combined)
        if aux is None:
            return hidden, pre_hc_head
        packed = self._packed[: hidden.shape[0]]
        if tok_par:
            # the drafter needs only the head's output and captures, gathered as ROCm/ATOM does
            hidden, packed = self._gather_rows([hidden, packed])
            pre_hc_head = None
        # every captured layer wrote its block: the logits processor reads them packed
        assert len(aux) == len(m.dspark_layers_to_capture)
        return (hidden, pre_hc_head), packed

    def _engram(
        self, i, engram, pending, hash_ids, engram_rows, input_ids, forward_batch,
        kv=None,
    ):  # fmt: skip
        """Layer i's Engram write on the residual ``pending`` (x, residual, post, comb)
        settles to: the previous layer's owed post (x not None) in the gate's launch.
        ``kv``: its wkv projection where ``_engram_kv`` made it."""
        from sglang.srt.layers.engram import engram_gate

        m = self.model
        rows = engram_rows.get(engram.layer_hash_index)
        if rows is None:
            before = pending[1]
            if pending[0] is not None:
                before = m.layers[i - 1].hc_post(*pending)
            return engram(
                before,
                hash_ids[:, engram.layer_hash_index],
                forward_batch,
                input_ids=input_ids,
            )
        # Engram.forward on the staged rows
        if kv is None:
            kv, _ = engram.wkv(rows.flatten(-2))
        elif _ENGRAM_SPLIT_CHECK and not torch.cuda.is_current_stream_capturing():
            _check_engram_kv(kv, engram.wkv(rows.flatten(-2))[0])
        if pending[0] is not None:
            return post_gate(engram, m.layers[i - 1], pending, kv, input_ids)
        return engram_gate(
            pending[1],
            kv,
            engram.q_weight,
            engram.k_weight,
            engram.eps,
            engram.clamp_value,
            input_ids if engram.image_token_id is not None else None,
            engram.image_token_id,
        )

    def _engram_kv(self, engram_rows: dict) -> dict:
        """SGLANG_AMD_MONO_DSV41_ENGRAM_SPLIT=1: every Engram layer's wkv projection of
        the step's staged rows, each rank its 1 / TP of the output columns, one
        all-gather for all layers: ``wkv`` is a ReplicatedLinear, so otherwise every
        rank reads the whole fp8 weight. Up to ``ENGRAM_ONE_GEMM_ROWS`` rows (both layers)
        one GEMM takes every layer's rows against every layer's slice (the blocks across
        layers go unused: the weight bytes are the cost); past it a GEMM a layer. The
        same GEMM on column slices: bitwise. Empty (SGLang's wkv in ``_engram``) past
        ``ENGRAM_SPLIT_ROWS`` rows, where the slices stop paying for the gather."""
        from aklr.plugins.sglang.speculative.dsv41_glue import flag

        # aklr: on by default
        if not engram_rows or not flag("SGLANG_AMD_MONO_DSV41_ENGRAM_SPLIT", "1"):
            return {}
        tp = self.launches.tp
        stack, keys = getattr(self, "_engram_stack", (None, None))
        if stack is None or tp < 2 or stack.shape[1] > ENGRAM_SPLIT_ROWS.get(tp, 0):
            return {}
        slices = self._engram_slices()
        if slices is None:
            return {}
        from sglang.kernels.ops.gemm.mxfp8_aiter_gfx95 import (
            aiter_mxfp8_blockscaled_linear,
        )
        from sglang.srt.distributed import get_tp_group

        L, T = stack.shape[:2]
        rows = stack.view(L * T, -1)
        n = slices[keys[0]][0].shape[0]
        if L * T <= ENGRAM_ONE_GEMM_ROWS.get(tp, 0) and "all" in slices:
            w, sc, shuffled = slices["all"]
            # [L T, L n]: layer j's rows times layer j's slice on the diagonal
            parts = aiter_mxfp8_blockscaled_linear(
                rows, w, sc, weight_preshuffled=shuffled
            )
            every = get_tp_group().all_gather(parts, dim=0).view(tp, L, T, L, n)
            kv = torch.diagonal(every, dim1=1, dim2=3).permute(3, 1, 0, 2)
        else:
            parts = torch.cat(
                [
                    aiter_mxfp8_blockscaled_linear(
                        rows[j * T : (j + 1) * T], *slices[k][:2],
                        weight_preshuffled=slices[k][2],
                    )
                    for j, k in enumerate(keys)
                ],
                1,
            )  # [T, L n]  # fmt: skip
            every = get_tp_group().all_gather(parts, dim=0)  # [tp T, L n], rank-major
            kv = every.view(tp, T, L, n).permute(2, 1, 0, 3)
        kv = kv.contiguous()  # [L, T, tp, n]
        return {k: kv[j].view(T, tp * n) for j, k in enumerate(keys)}

    def _engram_slices(self) -> dict | None:
        """This rank's rows of each Engram layer's wkv weight and scales, by hash layer
        (views, made once), or None where a layer's wkv is not on the aiter MXFP8 route."""
        if hasattr(self, "_engram_slice_views"):
            return self._engram_slice_views
        from sglang.kernels.ops.gemm.mxfp8_aiter_gfx95 import (
            aiter_preshuffle_supported,
        )

        tp, rank, m = self.launches.tp, self.launches.rank, self.model
        out = {}
        for i in range(m.start_layer, m.end_layer):
            e = m.layers[i].engram
            if e is None:
                continue
            lin = e.wkv
            w, s = lin.weight, getattr(lin, "weight_scale_mx_e8m0", None)
            shuffled = bool(getattr(lin, "mxfp8_aiter_preshuffled", False))
            N, K = w.shape
            n = N // tp
            if (
                s is None
                or not getattr(lin, "block_fp8_mxfp8_ready", False)
                or w.dtype != torch.float8_e4m3fn
                or N % (32 * tp)
                or tuple(s.shape) != (N // 32, K // 32)
                or (shuffled and not aiter_preshuffle_supported(n, K))
            ):
                out = None
                break
            lo = rank * n
            out[e.layer_hash_index] = (
                w[lo : lo + n],
                s[lo // 32 : (lo + n) // 32],
                shuffled,
            )
        if out and ENGRAM_ONE_GEMM_ROWS.get(tp, 0):
            if torch.cuda.is_current_stream_capturing():
                return None  # its copies are made on an eager step, never in a graph
            # every layer's slice in one weight, in ``_engram_stack``'s layer order
            parts = [out[k] for k in sorted(out)]
            out["all"] = (
                torch.cat([p[0] for p in parts]).contiguous(),
                torch.cat([p[1] for p in parts]).contiguous(),
                parts[0][2],
            )
        self._engram_slice_views = out
        return out

    def _engram_rows(self, hash_ids) -> dict:
        """Every Engram layer's rows of the step by hash layer, staged ahead of the
        layers as ROCm/ATOM does.

        Each rank gathers its shards' rows (zeros for the rest) and one all-reduce
        reassembles them all, in place of SGLang's all-reduce per Engram layer. Empty
        where SGLang's lookup stays (one rank, a shared host table)."""
        from sglang.kernels.ops.embeddings.engram_gather import engram_gather
        from sglang.kernels.ops.quantization.fp4_fake_quant import FP8_BLOCK_SIZE
        from sglang.srt.distributed.parallel_state import (
            inplace_all_reduce,
            outplace_all_reduce,
        )
        from sglang.srt.runtime_context import get_parallel

        m = self.model
        engrams = [
            m.layers[i].engram
            for i in range(m.start_layer, m.end_layer)
            if m.layers[i].engram is not None
        ]
        embeds = [e.embed for e in engrams]
        if not embeds or hash_ids.shape[0] == 0:
            return {}
        if any(e.tp_size == 1 or e._shared for e in embeds):
            return {}
        dim = embeds[0].dim
        out = torch.empty(
            (len(engrams), *hash_ids.shape[:1], hash_ids.shape[-1], dim),
            dtype=torch.bfloat16,
            device=hash_ids.device,
        )
        from aklr.plugins.sglang.monokernels.deepseek_v41.engram_rows import MAX_LAYERS, engram_rows
        from aklr.plugins.sglang.speculative.dsv41_glue import flag

        # SGLANG_AMD_MONO_DSV41_ENGRAM_ONE=1: every layer's rows in one launch, ids read in place
        if (
            flag("SGLANG_AMD_MONO_DSV41_ENGRAM_ONE", "1")  # aklr: on by default
            and len(engrams) <= MAX_LAYERS
            and all(e.rows > 0 for e in embeds)
            and hash_ids.dim() == 3
        ):
            engram_rows(
                hash_ids, [(e.layer_hash_index, b) for e, b in zip(engrams, embeds)], out,
                FP8_BLOCK_SIZE,
            )  # fmt: skip
            engrams_gathered = True
        else:
            engrams_gathered = False
            # every layer's ids contiguous in one copy: each layer's rows are a view
            by_layer = hash_ids.transpose(0, 1).contiguous()
        for k, (engram, embed_) in enumerate(zip(engrams, embeds)):
            if engrams_gathered:
                break
            rows = out[k].view(-1, dim)
            if embed_.rows == 0:
                rows.zero_()
                continue
            ids = by_layer[engram.layer_hash_index].view(-1)
            engram_gather(
                *embed_._table_ptrs(),
                ids,
                rows,
                dim,
                FP8_BLOCK_SIZE,
                row_lo=embed_.row_start,
                row_hi=embed_.row_start + embed_.rows,
            )
        group = get_parallel().tp_group
        ca = getattr(group, "ca_comm", None)
        if ca is not None and not ca.disabled and ca.should_custom_ar(out):
            # one shard owns each row, the others add zeros: the bf16 sum is the owner's
            # bits (a -0 comes out +0, the same to the wkv GEMM), on the custom all-reduce
            out = outplace_all_reduce(
                out, group_name=group.unique_name, outplace_all_reduce_method="ca"
            )
        else:
            # integer addition keeps every bf16 bit, on NCCL
            inplace_all_reduce(out.view(torch.int32), group_name=group.unique_name)
        # every layer's rows in one [layers, T, cols, dim] buffer (``_engram_kv``)
        self._engram_stack = (out, [e.layer_hash_index for e in engrams])
        return {e.layer_hash_index: out[k] for k, e in enumerate(engrams)}

    def _layer(
        self, L, plan, positions, forward_batch, pending_post, prev_pre, defer_post
    ):
        """One layer: the previous layer's pending post (x, residual, post, comb)
        and pre in; the fused boundary's outputs out."""
        self._warm_normal_moe()
        out = _launch(
            self.launches, L, plan, positions, forward_batch, pending_post, prev_pre,
            capture=lambda L, M: self._capture(plan, L, M),
            tok_par=plan.state["tok_par"],
        )  # fmt: skip
        return _boundary_out(L.module, defer_post, *out)

    def _gather_rows(self, tensors: list) -> list:
        """A token-parallel step's ``tensors``, every row from its owner (each rank
        computed its own rows alone): their bytes as bf16 rows, one all-gather."""
        from sglang.srt.distributed import get_tp_group

        tp, rank = self.launches.tp, self.launches.rank
        n = tensors[0].shape[0] // tp
        rows = slice(rank * n, (rank + 1) * n)
        mine = [t[rows].contiguous().view(n, -1).view(torch.bfloat16) for t in tensors]
        every = get_tp_group().all_gather(torch.cat(mine, 1), dim=0)
        out, at = [], 0
        for t, m in zip(tensors, mine):
            out.append(every[:, at : at + m.shape[1]].contiguous().view(t.dtype))
            at += m.shape[1]
        return [o.view(t.shape) for o, t in zip(out, tensors)]

    def _capture(self, plan, L, M):
        """Where K1 writes layer ``L``'s DSpark capture (its input streams' mean): (the packed
        captures the logits processor reads as they are, its column block), or None for a
        layer DSpark does not read."""
        targets = self.model.dspark_layers_to_capture
        if targets is None or L.i not in targets:
            return None
        order = sorted(targets)
        if self._packed is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("DeepSeek-V4.1 monokernel: DSpark's capture buffer first reached inside a CUDA graph capture")
            self._packed = self.launches.res_mid.new_empty(MAX_ROWS, len(order) * HIDDEN)
        j = order.index(L.i)
        plan.state["dspark_aux"].append(self._packed[:M, j * HIDDEN : (j + 1) * HIDDEN])
        return self._packed[:M], j

    def _warm_normal_moe(self) -> None:
        """At the first eager forward, run the normal MoE at 1 to MAX_ROWS rows: the
        decode graphs run the monokernels instead, so no later extend step compiles
        its kernels (per rank, no collective). aklr: AKLR's own MoE experts route
        stands aside for the block, or the row counts it serves would leave SGLang's
        kernels uncompiled, which is what this warms."""
        # aklr: the route is AKLR's, and only AKLR's warm-up has to step around it
        from aklr.plugins.sglang.layers.moe_topk.dsv4_moe_experts_route import stand_aside

        moe = self._normal_moe
        if moe is None or torch.cuda.is_current_stream_capturing():
            return
        self._normal_moe = None
        x = torch.randn(
            MAX_ROWS,
            HIDDEN,
            dtype=torch.bfloat16,
            device=self.launches.device,
        )
        with stand_aside():  # aklr:
            for m in range(1, MAX_ROWS + 1):
                moe.forward_normal(x[:m], return_moe_output=True)


# SGLANG_AMD_MONO_DSV41_ENGRAM_SPLIT: the widest step (rows) a TP size splits Engram's wkv
# at; past it the slices' GEMMs plus the all-gather cost more than the whole GEMM (MI355X)
ENGRAM_SPLIT_ROWS = {2: 12, 4: 24}
# ... and the widest (rows, all Engram layers) it takes in one GEMM, a TP size
ENGRAM_ONE_GEMM_ROWS = {4: 12}
# SGLANG_AMD_MONO_DSV41_ENGRAM_SPLIT_CHECK=1 (eager steps only): each split kv against
# SGLang's wkv on the same rows, logged every 50 Engram writes
_ENGRAM_SPLIT_CHECK = os.environ.get("SGLANG_AMD_MONO_DSV41_ENGRAM_SPLIT_CHECK") == "1"
_engram_checked = [0, 0, 0.0]


def _check_engram_kv(kv, ref) -> None:
    _engram_checked[0] += 1
    _engram_checked[1] += int(not torch.equal(kv, ref))
    rel = (
        (kv.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-30)
    ).item()
    _engram_checked[2] = max(_engram_checked[2], rel)
    if _engram_checked[0] % 50 == 0:
        logger.info(
            "DSV4.1 Engram split check: %d of %d kv differ from SGLang's wkv (max rel %.3g)",
            _engram_checked[1], _engram_checked[0], _engram_checked[2],
        )  # fmt: skip


def _longest_context(hf_config) -> int:
    """The longest context a request can have, SGLang's ``context_len``; a ratio-1
    index source sees that many compressed rows (plus a verify step's draft rows)."""
    return int(hf_config.context_len) + 2 * MAX_ROWS


def _build(model, hf_config, ctx) -> _Built:
    from sglang.srt.runtime_context import get_parallel, get_spec

    from aklr.plugins.sglang.speculative import dsv41_glue as glue

    glue.install()
    first = len(ROPE_TABLES)
    topk = HF_CONFIG["num_experts_per_tok"]
    layers = {
        i: _weights(ctx.copies, ROPE_TABLES, model.model.layers[i], i, topk)
        for i in _covered_layers(hf_config)
    }
    for n, (_, t) in enumerate(ROPE_TABLES[first:], first):
        ctx.copies["rope table", n] = t
    p = get_parallel()
    device = model.model.layers[0].input_layernorm.weight.device
    launches = _Launches(
        device, p.tp_size, p.tp_rank, bool(shuffled_layout(L.module.self_attn for L in layers.values()))
    )
    if any(L.module.self_attn.indexer is not None for L in layers.values()):
        # the indexer's buffers, sized here: before SGLang sizes the KV cache
        launches.enable_k2i(_longest_context(hf_config))
    launches.topk_ratios = sorted({L.ratio for L in layers.values() if L.ratio})
    launches.index_ratios = sorted({L.ratio for L in layers.values() if L.module.self_attn.indexer is not None})
    # a KV source's compressor in K1: decode steps, and DSpark's static verify blocks
    launches.comp_on = os.environ.get("SGLANG_AMD_MONO_DSV41_FUSED_COMPRESSOR", "1") == "1"  # aklr: on by default
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import resolve_compress_state_ring_size

    spec = get_spec()
    draft_rows = (spec.speculative_num_draft_tokens or 1) if spec.speculative_algorithm is not None else 1
    launches.per_reqs = (1, draft_rows) if draft_rows > 1 else (1,)
    ring = resolve_compress_state_ring_size(2)
    comp_reqs = [(n, ring) for n in launches.per_reqs] if launches.comp_on else []
    launches.check_served(layers, SPEC_WIDTHS, tok_par_of=lambda m: token_parallel(m, p.tp_size), swa_width=WINDOW)
    launches.warm(
        layers,
        list(ctx.widths),
        tok_par_of=lambda m: token_parallel(m, p.tp_size),
        swa_width=WINDOW,
        comp_reqs=comp_reqs,
    )
    glue.prewarm(device)
    m = model.model
    last = m.layers[m.end_layer - 1]
    engrams = [m.layers[i].engram for i in range(m.start_layer + 1, m.end_layer) if m.layers[i].engram is not None]
    warm_posts(last, last.input_layernorm.weight, m.hc_mult, engram=engrams[0] if engrams else None)
    return _Built(model, launches, layers)


SPEC_WIDTHS = tuple(range(1, MAX_ROWS + 1))

SPEC = MonoSpec(
    name="deepseek_v41_aklr",  # aklr
    devices={
        "gfx950": DeviceLimits(
            widths=SPEC_WIDTHS,
            tp_sizes=TP_SIZES,
            resident_blocks=RESIDENT_BLOCKS,
        )
    },
    # MoRI transfers into the same KV, compressor-state and index-key buffers the kernels use
    features=frozenset({Feature.SPECULATIVE_DECODING, Feature.PD_DISAGGREGATION}),
    requires=Requirements(
        dtypes=frozenset({"bfloat16"}),
        attention_backends=frozenset({"dsv4"}),
        server_args={
            "kv_cache_dtype": frozenset({"fp8_e4m3"}),
            "moe_runner_backend": frozenset({"auto", "aiter"}),
            # other backends reorder wqkv_a, wq_b, wo_b in place; K1 and K2 read them row-major
            "fp8_gemm_runner_backend": frozenset({"aiter"}),
            # DSpark's target steps are uniform verify steps; other drafts differ
            "speculative_algorithm": frozenset({None, "DSPARK"}),
            # the paged SWA cache, not a request window
            "enable_encoder_swa_bounded_replay": frozenset({False}),
            # the launches record no expert distribution (SGLang's forward sets it per layer)
            "expert_distribution_recorder_mode": frozenset({None}),
        },
        hf_config={**HF_CONFIG, "model_type": "deepseek_v41"},
        env={
            # the MXFP4 experts in aiter's gate / up interleaved layout
            "SGLANG_DSV4_FP4_EXPERTS": True,
            "SGLANG_DSV4_FP4_DEQUANT": False,
            "SGLANG_USE_AITER_MOE_GU_ITLV": True,
            # fp8 nope and bf16 rope, 584 B a token
            "SGLANG_DSV4_KV_LAYOUT": "v4",
            # K1 quantizes the SWA nope payload from f32, as SGLang's fused writer does
            "SGLANG_DSV4_USE_BF16_KV_QUANT_SOURCE": False,
            # aklr: SGLANG_HIP_DSV41_INDEX_K_PAGE8 is free: K2i reads a ratio-1 index-K pool in
            # either byte layout (``_index_plane``)
            # benchmark routing overrides: K2 routes with the model's own router
            "SGLANG_SIMULATE_UNIFORM_EXPERTS": False,
            "SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS": False,
        },
    ),
    numerics=NUMERICS,
    model_disable_reasons=_model_disable_reasons,
    build=_build,
    api_version=1,  # SGLang's MONOKERNEL_API_VERSION
    config_disable_reasons=_config_disable_reasons,
    load_tensor=_load_tensor,
    # a routed step scores every index source with K2i (_select)
    unread_metadata=frozenset({StepMetadata.LOW_RATIO_DECODE_SCHEDULE}),
)
