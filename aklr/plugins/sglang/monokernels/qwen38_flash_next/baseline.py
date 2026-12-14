# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The Qwen3.8-Flash-Next launches' baselines: what SGLang 1.0.0 runs on gfx950 (SGLANG_USE_AITER=1, the c1/c2
serving recipe: --quantization quark, MXFP4 experts with the shared expert fused, FP8 W8A8 attention and GDN
projections, bf16 KV, a NEXTN target verify of 4 tokens a request, --mamba-ssm-dtype bfloat16, the aiter attention
backend with QSA) for the same rows and layers, call for call as its CUDA graphs hold them.

A decoder layer (Qwen4ExpLinearDecoderLayer / Qwen4ExpAttentionDecoderLayer, TP 1 on ROCm): the attention side's
GatedResidual.mix (its GroupedGemmaRMSNorm, then the mix SGLang's own module takes: since 1.0.0 aiter's FlyDSL
hc_mix on gfx950 up to 128 rows where aiter has it, else fused_hc_mix), the attention, GatedResidual.combine
(hc_combine; on ROCm combine_and_normalize hands no norm on, so each mix norms its own streams), the MLP side's
mix, the MoE (Qwen2MoeSparseMoeBlock._forward_router_experts: ``Qwen2MoeMxfp4RouterExpertsBaseline``) and its
combine.

- GDN (Qwen3_5GatedDeltaNet.forward with qwen4_exp's head ratio 3, which does not take the ROCm packed in_proj):
  in_proj_qkvz and in_proj_ba each a QuarkW8A8Fp8 linear (apply_fp8_linear: per-token FP8 activations, aiter's
  gemm_a8w8_bpreshuffle; in_proj_ba's 96 rows are not a multiple of 64, so SGLang keeps it row-major and runs
  torch._scaled_mm), the fused split of the projections (fused_qkvzba_split_reshape_cat_contiguous, which on
  aiter takes a head ratio of 3 since 1.0.0; 0.5.23 split and joined them in torch),
  GDNAttnBackend.forward_extend's target verify with the Triton verify kernels, its default (causal_conv1d_update
  writing the deduplicated window, the torch split for a 10240-wide qkv, TritonGDNKernel's
  fused_sigmoid_gating_delta_rule_update writing each token's state), the sigmoid-gated RMSNorm (layernorm_fn) and
  out_proj.
- QSA (forward_prepare_fused_gate, the indexer, QwenSparseAttnBackend.forward_extend in a speculative paged mode):
  qkv_proj, the fused Gemma QK norm, the Triton mRoPE (or the draft's native RoPE) and the KV store
  (``QsaPrologueKvStoreBaseline``), the indexer's index_qk_proj, its fused q norm / RoPE / ring store
  (qsa_index_q_norm_rope_store), its graph-mode group compression (qsa_index_k_compress_store), the TileLang
  scoring and top-512 (``QsaIndexerDecodeTopkBaseline``), the sparse attention (``QsaSparseDecodeBaseline``: the
  block expansion, the FA2 packing and the Triton sparse GQA kernel), fused_sigmoid_mul with the output gate as
  the strided view of the projection (the fused norm's gate copy is not kept) and o_proj.
- The prelude (Qwen4ExpModel.forward + _prepare_ple_batch + the PLE's n-gram embedding + _commit_ple_batch's
  verify branch, which SGLang runs at the step's start, in layer 1 and at the step's end: here all in the first
  launch): the token embedding widened to the streams, the verify batch's torch ops (the state slots are the
  step's resolved ones, the GDN metadata's, clamped), fused_qwen4_ngram_hash, the FP8 n-gram table's embedding
  times its scale, and the n-gram history written to the verify scratch.
- Layer 1's PLE (Qwen4ExpPLELayer.forward with SGLANG_ENABLE_QWEN4_PLE_FUSION): key_proj and value_proj (bf16
  ReplicatedLinear on aiter), the grouped Gemma norms, fused_qwen4_gate_reduce and fused_qwen4_verify_conv.
- The MTP draft (Qwen4ExpForCausalLMMTP._fuse_residual_linear_shared: GemmaRMSNorm, nn.Linear fc_embedding /
  fc_hidden), its QSA layer (a draft extend runs the indexer and expands to token indices, then captures each
  request's last row for the decode steps; a draft decode runs no indexer: it looks the selection up,
  QSAMTPSharedSparseIndices.lookup), and the mixer (GatedResidual without combine, as every model-level mixer).
- The draft head: the bf16 lm_head GEMM (F.linear).

What SGLang builds once a step outside the layers (its CUDA graph metadata: the mamba slots, the GDN query starts,
QSA's per-row lengths, page table, ring and write slots, built by its own launch_graph_metadata) is built here
when a call brings step inputs the call before did not, outside a capture, and reused (as the bench times a call
repeating the inputs of the eager call that warmed it). The weights SGLang holds otherwise than the call (the bf16
matrices the call packs in 16 x 64 tiles: hyper-connection mixers, router, PLE, MTP fusion; in_proj_ba row-major;
the RoPE table in float32; the draft's bf16 lm_head) are unpacked or converted once per weight tensor and kept,
keyed by the tensor's (data_ptr, shape). The verify's causal_conv1d_update rolls the committed conv state in place
(SGLang commits the accepted window over it after the step); the call's conv_state is not the op's to write, so it
rolls a kept copy of it, at the same cost."""

from __future__ import annotations

import functools
import math
import weakref
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from aklr.core.contract.baseline import OpBaseline
from aklr.plugins.sglang.layers.dsa_indexer.baseline import replicated_linear
from aklr.plugins.sglang.layers.qsa_indexer.baseline import QsaIndexerDecodeTopkBaseline
from aklr.plugins.sglang.layers.qsa_sparse_decode.baseline import QsaSparseDecodeBaseline
from aklr.plugins.sglang.models.qwen2_moe.baseline import Qwen2MoeMxfp4RouterExpertsBaseline
from aklr.plugins.sglang.models.qwen4_exp.baseline import QsaPrologueKvStoreBaseline
from aklr.plugins.sglang.models.qwen4_exp.reference import MROPE_SECTION, ROTARY_DIM

__all__ = [
    "DraftHeadBaseline",
    "MtpDraftBaseline",
    "VerifyEntryBaseline",
    "VerifyLastLayersBaseline",
    "VerifyLayersBaseline",
    "VerifyPleLayersBaseline",
]

HIDDEN = 2560
HC = 4
HC_LOWRANK = 320
EPS = 1e-6
KEY_DIM = 16 * 128  # GDN q / k: 16 key heads of 128
VALUE_HEADS = 48
VALUE_DIM = VALUE_HEADS * 128
QSA_HEADS, QSA_KV_HEADS, QSA_HEAD_DIM = 24, 2, 256
INDEX_HEADS, INDEX_DIM = 4, 128
RATIO = 4  # QSA's compress ratio: SGLang's pending ring is RATIO slots a request
COMPRESSED_PAGE = 16  # compressed keys a page: SGLang's 64-token KV pages
BLOCK_TOPK = 512
TOKEN_TOPK = 2048
MOE_INTER = 640  # the experts' intermediate size: QuarkW4A4MXFp4MoE stores it as 768, or as is (SGLANG_AITER_K3_OPT=1)
TOPK = 10
PLE_DILATION = 3  # the n-gram size
NGRAM_HEADS = 16
DRAFT_STEPS = 3  # NEXTN's speculative_num_steps


def _shuffled(weight):
    """A layer's expert weight as SGLang's FusedMoE holds it: in aiter's (16, 16) shuffle, flagged ``is_shuffled``
    (the contract's layout; a call carries the flag on its first layer's w13 only), so aiter's fused_moe reads it so."""
    view = weight.view(weight.dtype)
    view.is_shuffled = True
    return view


def _unshuffle(stored: torch.Tensor, tile: tuple[int, int]) -> torch.Tensor:
    """The row-major [N, K] of a ``Preshuffle(tile)`` (aiter shuffle_weight) [N, K]."""
    rows, cols = stored.shape
    tile_rows, tile_cols = tile[0], 2 * tile[1]
    vector = 16 // stored.element_size()
    x = stored.view(torch.uint8) if stored.element_size() == 1 else stored
    x = x.reshape(rows // tile_rows, cols // tile_cols, tile_cols // vector, tile_rows, vector)
    return x.permute(0, 3, 1, 2, 4).reshape(rows, cols).contiguous().view(stored.dtype)


def _fp8_linear(x, weight, scale):
    """QuarkW8A8Fp8.apply_weights (per-channel weights, dynamic per-token activations) of an [N, K] weight SGLang
    holds as the call does (aiter's (16, 16) shuffle): apply_fp8_linear on its [K, N] view."""
    from sglang.srt.layers.quantization.fp8_utils import apply_fp8_linear, cutlass_fp8_supported

    return apply_fp8_linear(
        x,
        weight.t(),
        scale.view(-1, 1),
        input_scale=None,
        cutlass_fp8_supported=cutlass_fp8_supported(),
        use_per_token_if_dynamic=True,
    )


def _grouped_norm(x, weight):
    """GroupedGemmaRMSNorm / Qwen4ExpPLEGroupedNorm over each 2560 of a row: the JIT grouped_gemma_rmsnorm."""
    from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm import grouped_gemma_rmsnorm

    return grouped_gemma_rmsnorm(x, weight, HIDDEN, EPS)


@functools.cache
def _rope_axis_map(device):
    """QSAIndexer._rope_axis_map of Qwen3.8's interleaved MRoPE: the position axis of each rotary pair."""
    half = ROTARY_DIM // 2
    s0, s1, s2 = MROPE_SECTION
    axis_map = torch.zeros(half, dtype=torch.int32)
    pair = torch.arange(half, dtype=torch.int32)
    axis_map[((pair % 3) == 1) & (pair < s1 * 3)] = 1
    axis_map[((pair % 3) == 2) & (pair < s2 * 3)] = 2
    return axis_map.to(device)


class _Width(SimpleNamespace):
    """The out the indexer baseline reads its selection's width from."""


class _LaunchBaseline(OpBaseline):
    """What every launch's baseline holds: the weights SGLang holds otherwise than the call, kept per tensor, and
    the step's metadata, kept per step inputs."""

    def __init__(self):
        self._held = {}
        self._step = {}
        self._moe = Qwen2MoeMxfp4RouterExpertsBaseline()
        self._prologue = QsaPrologueKvStoreBaseline()
        self._topk = QsaIndexerDecodeTopkBaseline()
        self._attend = QsaSparseDecodeBaseline()

    # ---------------------------------------------------------------- held weights and step metadata
    def hold(self, tensor, what, make):
        """``make()``, made once per (``what``, tensor) and kept while the tensor lives."""
        key = (what, tensor.data_ptr(), tuple(tensor.shape), tensor.dtype)
        hit = self._held.get(key)
        if hit is not None:
            return hit[1]
        self._held = {k: v for k, v in self._held.items() if v[0]() is not None}
        value = make()
        self._held[key] = (weakref.ref(tensor), value)
        return value

    def per_step(self, what, inputs, make):
        """``make()`` of the step inputs ``inputs``, made when they change (another tensor, or the same written
        since) and kept, outside a CUDA graph capture: SGLang builds it once a step, before its graph's replay."""
        key = tuple(
            (t.data_ptr(), tuple(t.shape), None if t.is_inference() else t._version)
            if torch.is_tensor(t)
            else t
            for t in inputs
        )
        hit = self._step.get(what)
        if hit is not None and hit[0] == key:
            return hit[1]
        value = make()
        if not torch.cuda.is_current_stream_capturing():
            self._step[what] = (key, value)
        return value

    def rows(self, packed):
        """A bf16 matrix the call packs in the kernels' 16 x 64 tiles, row-major as SGLang holds it."""
        return self.hold(packed, "rows", lambda: _unshuffle(packed, (16, 32)))

    def cos_sin(self, table):
        """The RoPE table as SGLang's rotary embedding holds it on HIP: float32."""
        return self.hold(table, "cos_sin", lambda: table.float().contiguous())

    def mixer(self, norm, down, up, combine=True):
        """The layer side's (or the model's) GatedResidual of SGLang's, bound to the unpacked weights."""

        def make():
            from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig

            config = HyperConnectionConfig(
                hc_count=HC,
                hidden_size=HIDDEN,
                params_dtype=torch.bfloat16,
                hc_lowrank=HC_LOWRANK,
                rms_norm_eps=EPS,
                hc_per_branch_norm=True,
            )
            with torch.device("meta"):
                module = GatedResidual(config, use_mix=True, use_combine=combine)
            rows = self.rows(down)
            param = functools.partial(torch.nn.Parameter, requires_grad=False)
            module.hc_norm.weight = param(norm)
            module.input_mix_weight_down.weight = param(rows[:HC_LOWRANK])
            module.input_mix_weight_up.weight = param(self.rows(up))
            if combine:
                module.block_inject_weight.weight = param(rows[HC_LOWRANK : HC_LOWRANK + HC])
            return module

        return self.hold(down, f"mixer {combine}", make)

    # ---------------------------------------------------------------- the layers
    def gdn_step(self, call, rows):
        """The GDN backend's verify metadata: each request's state slot, the query starts, the scratch rows."""
        req_pool_indices, mamba_map = call["req_pool_indices"], call["mamba_map"]
        requests = req_pool_indices.shape[0]

        def make():
            device = req_pool_indices.device
            return SimpleNamespace(
                cache_indices=mamba_map[req_pool_indices].to(torch.int32),
                query_start_loc=torch.arange(0, rows + 1, rows // requests, dtype=torch.int32, device=device),
                inter_indices=torch.arange(requests, dtype=torch.int32, device=device),
            )

        return self.per_step("gdn", (req_pool_indices, mamba_map, rows), make)

    def gdn(self, call, p, x, step):
        """Qwen3_5GatedDeltaNet.forward in a target verify (TP 1, aiter, no packed in_proj, head ratio 3)."""
        from sglang.kernels.ops.attention.fla.layernorm_gated import layernorm_fn
        from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import (
            fused_sigmoid_gating_delta_rule_update,
        )
        from sglang.kernels.ops.attention.triton_gdn_fused_proj import (
            fused_qkvzba_split_reshape_cat_contiguous,
        )
        from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update

        rows = x.shape[0]
        requests = step.cache_indices.shape[0]
        draft_tokens = rows // requests
        ba_proj, ba_scale = call[p + "ba_proj"], call[p + "ba_proj_scale"]
        # in_proj_ba: 96 rows, which SGLang keeps row-major (N not a multiple of 64)
        ba_weight = self.hold(
            ba_proj, "ba", lambda: _unshuffle(ba_proj, (16, 16))[: 2 * VALUE_HEADS].contiguous()
        )
        projected_qkvz = _fp8_linear(x, call[p + "in_proj"], call[p + "in_proj_scale"])
        projected_ba = _fp8_linear(x, ba_weight, ba_scale[: 2 * VALUE_HEADS])
        # the fused split: Q/K/V joined, Z [rows, heads, 128], B and A, each contiguous
        mixed, z, b, a = fused_qkvzba_split_reshape_cat_contiguous(
            projected_qkvz, projected_ba, KEY_DIM // 128, VALUE_HEADS, 128, 128
        )
        # the verify: the conv update writing the deduplicated window through its overlapping view
        conv_state = call[p + "conv_state"]
        # the update rolls its state in place: a copy kept a tensor, refreshed from the call's every call
        rolled = self.hold(conv_state, "conv_state", conv_state.clone)
        rolled.copy_(conv_state)
        inter_conv = call[p + "inter_conv"]
        window_rows, channels, width = inter_conv.shape
        window = inter_conv.as_strided(
            (window_rows, draft_tokens, channels, width - draft_tokens + 1), (channels * width, 1, width, 1)
        )
        mixed = causal_conv1d_update(
            mixed.view(requests, draft_tokens, -1).transpose(1, 2),
            rolled,
            call[p + "conv_weight"],
            None,
            "silu",
            conv_state_indices=step.cache_indices,
            intermediate_conv_window=window,
            intermediate_state_indices=step.inter_indices,
        )
        mixed = mixed.transpose(1, 2).reshape(rows, -1)
        query, key, value = torch.split(mixed, [KEY_DIM, KEY_DIM, VALUE_DIM], dim=-1)
        core = fused_sigmoid_gating_delta_rule_update(
            A_log=call[p + "a_log"],
            dt_bias=call[p + "dt_bias"],
            q=query.view(1, rows, -1, 128),
            k=key.view(1, rows, -1, 128),
            v=value.view(1, rows, -1, 128),
            a=a,
            b=b,
            initial_state_source=call[p + "ssm_state"],
            initial_state_indices=step.cache_indices,
            cu_seqlens=step.query_start_loc,
            use_qk_l2norm_in_kernel=True,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            is_kda=False,
            disable_state_update=True,
            intermediate_states_buffer=call[p + "inter_ssm"],
            intermediate_state_indices=step.inter_indices,
            cache_steps=draft_tokens,
            retrieve_parent_token=None,
        )
        normed = layernorm_fn(
            core.reshape(-1, 128),
            call[p + "norm_weight"],
            None,
            z=z.reshape(-1, 128),
            eps=EPS,
            group_size=None,
            norm_before_gate=True,
            is_rms_norm=True,
            activation="sigmoid",
        )
        return _fp8_linear(normed.reshape(rows, -1), call[p + "out_proj"], call[p + "out_proj_scale"])

    def qsa_step(self, call, rows, mode):
        """QwenSparseAttnBackend's graph metadata for the step's rows, by launch_graph_metadata (SGLang's own):
        mode 1 a target verify, 2 a draft extend, 0 a draft decode."""
        from sglang.srt.layers.attention.qsa.graph_metadata import launch_graph_metadata

        req_to_token, req_pool_indices = call["req_to_token"], call["req_pool_indices"]
        lengths = call.get("seq_lens", call["positions"])
        requests = req_pool_indices.shape[0]

        def make():
            device = req_to_token.device
            per_request = rows // requests
            if mode == 1:
                seq_lens = lengths
            else:  # the draft: the sequence's length after its rows (a request's rows are consecutive positions)
                seq_lens = lengths.view(requests, per_request)[:, 0] + per_request
            max_pages = max(1, math.ceil(req_to_token.shape[1] / (RATIO * COMPRESSED_PAGE)))

            def zeros(*shape, dtype=torch.int32):
                return torch.zeros(shape, dtype=dtype, device=device)

            indexer = SimpleNamespace(
                graph_compressed_page_table=zeros(rows, max_pages),
                graph_prefix_lengths=zeros(rows),
                graph_compressed_lengths=zeros(rows),
                graph_write_locs=zeros(rows),
                decode_logical_positions=zeros(rows),
                pending_ring_slots=zeros(rows, dtype=torch.int64),
                graph_ring_group_locs=zeros(rows, RATIO),
                compress_ratio=RATIO,
            )
            metadata = SimpleNamespace(
                sequence_lengths=zeros(rows), row_req_pool_indices=zeros(rows), indexer_metadata=indexer
            )
            launch_graph_metadata(
                mode=mode,
                bs=requests,
                num_rows=rows,
                seq_lens=seq_lens,
                req_pool_indices=req_pool_indices,
                extend_lens=zeros(requests).fill_(per_request) if mode == 2 else None,
                extend_len=per_request if mode == 1 else 0,
                num_padding=0,
                metadata=metadata,
                req_to_token=req_to_token,
                pool=SimpleNamespace(qsa_compressed_page_size=COMPRESSED_PAGE),
            )
            last_rows = torch.arange(per_request - 1, rows, per_request, device=device)
            return SimpleNamespace(
                seq_lens=metadata.sequence_lengths,
                row_req=metadata.row_req_pool_indices,
                page_table=indexer.graph_compressed_page_table,
                compressed_lengths=indexer.graph_compressed_lengths,
                write_locs=indexer.graph_write_locs,
                positions=indexer.decode_logical_positions,
                state_slots=indexer.pending_ring_slots,
                group_locs=indexer.graph_ring_group_locs,
                last_rows=last_rows,
                last_seq_lens=metadata.sequence_lengths[last_rows],
                capture_rows=torch.where(req_pool_indices > 0, req_pool_indices, req_to_token.shape[0]),
            )

        return self.per_step("qsa", (req_to_token, req_pool_indices, lengths, rows, mode), make)

    def shared_indices(self, req_to_token):
        """The MTP iteration's shared selection SGLang's eagle worker holds (QSAMTPSharedSparseIndices)."""
        from sglang.srt.layers.attention.qwen_sparse_attn_backend import QSAMTPSharedSparseIndices

        return self.hold(
            req_to_token,
            "mtp shared indices",
            lambda: QSAMTPSharedSparseIndices(
                layer_ids=[0],
                num_requests=req_to_token.shape[0],
                token_topk=TOKEN_TOPK + RATIO - 1,
                tail_width=DRAFT_STEPS + 1,
                device=req_to_token.device,
            ),
        )

    def indexer(self, call, x, step, mode):
        """QSAIndexer._forward_impl in a CUDA graph: the projection, the fused q prep and ring store, the group
        compression, the scoring and top-512 (deferred expansion in a verify; expanded to tokens in a draft
        extend, whose last rows the MTP decode steps reuse)."""
        from sglang.kernels.ops.attention.qsa_indexer import (
            qsa_index_k_compress_store,
            qsa_index_q_norm_rope_store,
        )

        rows = x.shape[0]
        positions = call["positions"]
        index_ring, index_comp, rope_ring = (
            call["qsa_index_ring"],
            call["qsa_index_comp"],
            call["rope_pos_ring"],
        )
        cos_sin = self.cos_sin(call["cos_sin"])
        axis_map = _rope_axis_map(x.device)
        qk = _fp8_linear(x, call["qsa_index_qk_proj"], call["qsa_index_qk_proj_scale"])
        q = qsa_index_q_norm_rope_store(
            qk,
            positions.long(),
            cos_sin,
            axis_map,
            call["qsa_index_q_norm"],
            step.state_slots[:rows].long(),
            index_ring.view(index_ring.shape[0], -1),
            rope_ring,
            INDEX_HEADS,
            ROTARY_DIM,
            EPS,
            True,
            q_heads_padded=(INDEX_HEADS + 7) // 8 * 8,
            out_dtype=index_comp.dtype,
        )
        qsa_index_k_compress_store(
            index_ring.reshape(index_ring.shape[0], -1).contiguous().to(index_ring.dtype),
            step.group_locs.to(torch.int32),
            rope_ring,
            cos_sin,
            axis_map,
            call["qsa_index_k_norm"],
            step.write_locs.to(torch.int32),
            index_comp.view(index_comp.shape[0], -1),
            RATIO,
            ROTARY_DIM,
            EPS,
            True,
        )
        width = BLOCK_TOPK if mode == 1 else TOKEN_TOPK + RATIO - 1
        selected = self._topk.baseline(
            q=q,
            k_cache=index_comp.view(-1, COMPRESSED_PAGE, 1, INDEX_DIM),
            page_table=step.page_table,
            lengths=step.compressed_lengths,
            positions=step.positions,
            seq_lens=step.seq_lens,
            n_index_heads=INDEX_HEADS,
            out=_Width(shape=(rows, width)),
        )["out"]
        if mode == 2:  # capture_mtp_sparse_indices: each request's last row seeds the decode steps
            self.shared_indices(call["req_to_token"]).capture(
                selected.index_select(0, step.last_rows), step.capture_rows, step.last_seq_lens, 0
            )
        return selected

    def qsa(self, call, x, mode):
        """Qwen4ExpAttentionDecoderLayer.self_attention on HIP (no alt stream)."""
        from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul

        rows, positions = x.shape[0], call["positions"]
        step = self.qsa_step(call, rows, mode)
        qkv = _fp8_linear(x, call["qsa_qkv_proj"], call["qsa_qkv_proj_scale"])
        q_gate, key, value = qkv.split(
            [2 * QSA_HEADS * QSA_HEAD_DIM, QSA_KV_HEADS * QSA_HEAD_DIM, QSA_KV_HEADS * QSA_HEAD_DIM], dim=-1
        )
        q_gate = q_gate.view(rows, QSA_HEADS, 2 * QSA_HEAD_DIM)
        query = self._prologue.baseline(
            projected_query_gate=q_gate,
            projected_key=key.view(rows, QSA_KV_HEADS, QSA_HEAD_DIM),
            projected_value=value.view(rows, QSA_KV_HEADS, QSA_HEAD_DIM),
            q_norm_weight=call["qsa_q_norm"],
            k_norm_weight=call["qsa_k_norm"],
            # the prologue takes a draft's positions as one row (the rotary embedding's forward_native)
            positions=positions if positions.ndim == 2 else positions.view(1, -1),
            cos_sin_cache=self.cos_sin(call["cos_sin"]),
            cache_locations=call["out_cache_loc"],
            key_cache=call["qsa_k_cache"],
            value_cache=call["qsa_v_cache"],
            eps=EPS,
        )["rotated_query"]
        if mode == 0:  # a draft decode: the draft extend's selection, its tail the positions drafted since
            selected = self.shared_indices(call["req_to_token"]).lookup(
                call["req_pool_indices"], step.positions, 0
            )
        else:
            selected = self.indexer(call, x, step, mode)
        attended = self._attend.baseline(
            q=query.view(rows, QSA_HEADS, QSA_HEAD_DIM),
            k_cache=call["qsa_k_cache"],
            v_cache=call["qsa_v_cache"],
            req_to_token=call["req_to_token"],
            req_pool_indices=step.row_req,
            topk_indices=selected,
            seq_lens=step.seq_lens,
            sm_scale=QSA_HEAD_DIM**-0.5,
            compress_ratio=RATIO if selected.shape[1] == BLOCK_TOPK else 1,
        )["output"]
        attended = fused_sigmoid_mul(attended.view(rows, -1), q_gate[..., QSA_HEAD_DIM:], inplace=True)
        return _fp8_linear(attended, call["qsa_o_proj"], call["qsa_o_proj_scale"])

    def moe(self, call, p, x):
        """Qwen2MoeSparseMoeBlock._forward_router_experts with the shared expert fused (Quark MXFP4)."""
        router = self.rows(call[p + "router"])
        return self._moe.baseline(
            hidden_states=x,
            router_weight=router[: call[p + "w13"].shape[0] - 1],
            shared_gate_weight=router[call[p + "w13"].shape[0] - 1 :][:1],
            w1=_shuffled(call[p + "w13"]),
            w1_scale=call[p + "w13_scale"],
            w2=_shuffled(call[p + "w2"]),
            w2_scale=call[p + "w2_scale"],
            topk=TOPK,
            intermediate_pad=call[p + "w13"].shape[1] // 2 - MOE_INTER,
        )["out"]

    def layer(self, call, p, kind, h, mode=1):
        """A decoder layer on the streams ``h``: mix, attention, combine, mix, MoE, combine."""
        w = lambda name: call[p + name]  # noqa: E731
        attn_side = self.mixer(w("attn_hc_norm"), w("attn_hc_down"), w("attn_hc_up"))
        x, residuals = attn_side.mix(h)
        if kind == "gdn":
            y = self.gdn(call, p, x, self.gdn_step(call, h.shape[0]))
        else:
            y = self.qsa(call, x, mode)
        h = attn_side.combine(y, residuals)
        mlp_side = self.mixer(w("mlp_hc_norm"), w("mlp_hc_down"), w("mlp_hc_up"))
        x, residuals = mlp_side.mix(h)
        return mlp_side.combine(self.moe(call, p, x), residuals)

    def layers(self, call, h, kinds, mode=1):
        n_gdn = 0
        for kind in kinds:
            p = f"gdn{n_gdn}_" if kind == "gdn" else "qsa_"
            n_gdn += kind == "gdn"
            h = self.layer(call, p, kind, h, mode)
        return h

    def final_mix(self, call, h):
        """The model's (or the draft's) mixer: residual_batch.final_norm's _MixStreams, GatedResidual.mix."""
        mixer = self.mixer(call["final_hc_norm"], call["final_hc_down"], call["final_hc_up"], combine=False)
        return mixer.mix(h)[0]


class VerifyEntryBaseline(_LaunchBaseline):
    def embedding(self, ids, table):
        """F.embedding (UnquantizedEmbeddingMethod.embedding) of an FP8 table, widened exactly to bf16 as
        VocabParallelEmbedding's output_dtype casts it; gathered as bytes where torch has no FP8 gather."""
        if getattr(self, "_fp8_gather", None) is None:
            try:
                F.embedding(ids[:1], table)
                self._fp8_gather = True
            except RuntimeError:
                self._fp8_gather = False
        if self._fp8_gather:
            return F.embedding(ids, table).to(torch.bfloat16)
        return F.embedding(ids, table.view(torch.uint8)).view(table.dtype).to(torch.bfloat16)

    def baseline(self, **call):
        """The token embedding widened to the streams, _prepare_ple_batch's verify branch, the PLE's n-gram
        embedding (Qwen4ExpNGramEmbedding.forward: fused_qwen4_ngram_hash, the FP8 table's rows times its scale),
        _commit_ple_batch's verify branch, then layer 0 (GDN)."""
        from sglang.kernels.ops.embeddings.qwen4_ngram import fused_qwen4_ngram_hash

        input_ids, req_pool_indices = call["input_ids"], call["req_pool_indices"]
        eos = int(call["eos_token_id"])
        meta = call["ngram_meta"]
        rows, requests = input_ids.shape[0], req_pool_indices.shape[0]
        width = rows // requests
        device = input_ids.device
        h = F.embedding(input_ids.long(), call["embed_weight"])
        h = torch.cat([h for _ in range(HC)], dim=-1)
        # _prepare_ple_batch, a target verify of fixed-width rows
        tokens = input_ids
        positions = torch.arange(rows, device=device, dtype=torch.long)
        lengths = torch.full((requests,), width, dtype=torch.long, device=device)
        req_indices = torch.div(positions, width, rounding_mode="floor")
        token_offsets = positions - req_indices * width
        valid_tokens = token_offsets < lengths.index_select(0, req_indices)
        # the step's resolved state slots (forward_state_slots: the GDN metadata's), clamped
        state_indices = self.gdn_step(call, rows).cache_indices.long().clamp(min=0)
        state_indices = torch.where(lengths.ne(0), state_indices, torch.zeros_like(state_indices))
        padded = tokens.new_full((requests, width), eos)
        padded[req_indices, token_offsets] = torch.where(valid_tokens, tokens, tokens.new_full((), eos))
        history = call["ngram_context"].index_select(0, state_indices)
        context = torch.cat([history, padded], dim=1)
        # the n-gram embedding (compute_ngram_ids, _embed_ngram_ids)
        contexts = context.unfold(1, PLE_DILATION, 1)[req_indices, token_offsets].to(torch.long)
        ngram_ids = fused_qwen4_ngram_hash(
            contexts, meta[:3], meta[3 : 3 + NGRAM_HEADS], meta[3 + NGRAM_HEADS : 3 + 2 * NGRAM_HEADS], eos
        )
        embeddings = self.embedding(ngram_ids, call["ngram_table"]) * call["ngram_scale"]
        ple_embedding = embeddings.flatten(start_dim=-2)
        # _commit_ple_batch: each step's two-token history to the verify scratch
        step_contexts = context.unfold(1, PLE_DILATION - 1, 1)[:, 1:]
        valid_steps = valid_tokens.reshape(requests, width)
        scratch = call["ngram_inter_context"]
        scratch[:requests, :width].copy_(
            torch.where(valid_steps.unsqueeze(-1), step_contexts, torch.full_like(step_contexts, eos))
        )
        return {"h_out": self.layers(call, h, ("gdn",)), "ple_embedding": ple_embedding}


class VerifyPleLayersBaseline(_LaunchBaseline):
    def baseline(self, **call):
        """Layer 1's PLE (Qwen4ExpPLELayer.forward's fused verify path) added to the streams, then layers 1, 2
        (GDN) and 3 (QSA)."""
        from sglang.kernels.ops.elementwise.qwen4_gate import fused_qwen4_gate_reduce
        from sglang.kernels.ops.mamba.qwen4_short_conv import fused_qwen4_verify_conv

        h, embeddings = call["h_in"], call["ple_embedding"]
        req_pool_indices, mamba_map = call["req_pool_indices"], call["mamba_map"]
        rows, requests = h.shape[0], req_pool_indices.shape[0]
        width = rows // requests
        # the PLE batch's slots and valid rows, made once a step
        batch = self.per_step(
            "ple",
            (req_pool_indices, mamba_map, rows),
            lambda: SimpleNamespace(
                state_indices=mamba_map[req_pool_indices].long(),
                valid_tokens=torch.ones(rows, dtype=torch.bool, device=h.device),
            ),
        )
        weight = self.rows(call["ple_weight"])
        key = replicated_linear(embeddings, weight[: HC * HIDDEN])
        value = replicated_linear(embeddings, weight[HC * HIDDEN :])
        key_normed = _grouped_norm(key, call["ple_norm_key"]).unflatten(-1, (HC, HIDDEN))
        query_normed = _grouped_norm(h, call["ple_norm_query"]).unflatten(-1, (HC, HIDDEN))
        gated_value = fused_qwen4_gate_reduce(key_normed, query_normed, value)
        gated_value_normed = _grouped_norm(gated_value.flatten(-2), call["ple_norm_conv"])
        conv_weight = call["ple_conv_weight"]
        output = fused_qwen4_verify_conv(
            gated_value_normed,
            gated_value.flatten(-2),
            conv_weight.view(conv_weight.shape[0], 1, -1),
            call["ple_state"],
            batch.state_indices,
            batch.valid_tokens,
            width,
            PLE_DILATION,
            call["ple_inter_state"],
        )
        return {"h_out": self.layers(call, h + output, ("gdn", "gdn", "qsa"))}


class VerifyLayersBaseline(_LaunchBaseline):
    def baseline(self, **call):
        """Three GDN layers and a QSA layer."""
        return {"h_out": self.layers(call, call["h_in"], ("gdn", "gdn", "gdn", "qsa"))}


class VerifyLastLayersBaseline(_LaunchBaseline):
    def baseline(self, **call):
        """Three GDN layers, a QSA layer and the model-level mixer."""
        h = self.layers(call, call["h_in"], ("gdn", "gdn", "gdn", "qsa"))
        return {"h_out": h, "hidden": self.final_mix(call, h)}


class MtpDraftBaseline(_LaunchBaseline):
    def norm(self, weight):
        """A GemmaRMSNorm of SGLang's (the aiter path's ROCm Triton kernel), bound to ``weight``."""

        def make():
            from sglang.srt.layers.layernorm import GemmaRMSNorm

            module = GemmaRMSNorm(weight.shape[0], eps=EPS).to(weight.device)
            module.weight = torch.nn.Parameter(weight, requires_grad=False)
            module.refresh_gemma_weight()
            return module

        return self.hold(weight, "norm", make)

    def baseline(self, **call):
        """Qwen4ExpForCausalLMMTP.forward up to the logits: the token embedding, _fuse_residual_linear_shared,
        the draft's QSA layer (a draft extend of 4 rows a request, or a draft decode of 1) and its mixer."""
        input_ids, hidden = call["input_ids"], call["hidden_in"]
        rows, requests = input_ids.shape[0], call["req_pool_indices"].shape[0]
        embeds = F.embedding(input_ids.long(), call["embed_weight"])
        embeds = F.linear(self.norm(call["mtp_norm_embedding"])(embeds), self.rows(call["mtp_fc_embedding"]))
        hidden = self.norm(call["mtp_norm_hidden"])(hidden).view(rows, HC, HIDDEN)
        h = (embeds.unsqueeze(-2) + F.linear(hidden, self.rows(call["mtp_fc_hidden"]))).view(
            rows, HC * HIDDEN
        )
        h = self.layers(call, h, ("qsa",), mode=2 if rows > requests else 0)
        return {"h_out": h, "hidden": self.final_mix(call, h)}


class DraftHeadBaseline(OpBaseline):
    def __init__(self):
        self._held = {}

    def baseline(self, *, hidden, weight, scale, **_):
        """SGLang's draft lm_head: the bf16 GEMM (F.linear) on its bf16 vocabulary rows, here the FP8 rows
        dequantized once at their scales and kept, keyed by the tensor."""
        key = (weight.data_ptr(), tuple(weight.shape))
        held = self._held.get(key)
        if held is None:
            self._held.clear()
            held = torch.empty(weight.shape, dtype=torch.bfloat16, device=weight.device)
            for start in range(0, weight.shape[0], 16384):
                end = start + 16384
                held[start:end] = (weight[start:end].float() * scale[start:end, None]).to(torch.bfloat16)
            self._held[key] = held
        return {"logits": F.linear(hidden, held)}
