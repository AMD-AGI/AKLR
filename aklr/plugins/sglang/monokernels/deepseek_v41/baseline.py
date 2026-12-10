# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 0.5.23 runs on gfx950 (SGLANG_USE_AITER=1, the dsv4 HIP radix backend, aiter's sparse decode, the
MXFP8 linears on the aiter route in its (16, 16) layout, aiter's MXFP4 MoE with gate and up interleaved) for a
DeepSeek-V4.1-Flash decoder layer in a decode or DSpark verify step, kernel for kernel as its decode graph holds
them where the op's tensors allow: K1 is the layer's mHC boundary and MQALayer's prepare (with an index source's
decode index query and fused compressor), K2 the sparse attention, wo_a and wo_b, the group's sum, the FFN boundary,
the MoE and the group's last sum, K2i the low-ratio HIP indexer's scorer and its per-step tables. Side streams
sglang overlaps are run in order."""

import torch

from aklr.core.contract.baseline import DistOpBaseline, OpBaseline
from aklr.plugins.sglang.monokernels.deepseek_v41.reference import BLOCK_ROWS, DRAFT_STAGES, PLAN_CTAS
from aklr.plugins.sglang.monokernels.glm53.baseline import Glm53MoeLayerBaseline

# keys an FP4 index plane page; the longest compressed context a walk plan's lengths reach
PLANE_PAGE = 64
_MAX_COLUMNS = 2**20

__all__ = [
    "AttnFfnBaseline",
    "AttnFrontBaseline",
    "CompressAttnFrontBaseline",
    "IndexAttnFfnBaseline",
    "IndexAttnFrontBaseline",
    "IndexLogitsBaseline",
    "IndexMapCompactBaseline",
    "IndexQueryAttnFrontBaseline",
    "IndexReindexLogitsBaseline",
    "IndexReindexTableBaseline",
    "IndexWalkPlanBaseline",
    "DraftInjectBaseline",
    "PostCombineBaseline",
    "PostCombineNormBaseline",
    "PostGateBaseline",
]


# the checkpoint's rms_norm_eps (every norm's but the compressor's and k_norm's), hc_eps and hc_sinkhorn_iters
_EPS = 1e-20
_HC_EPS = 1e-6
_SINKHORN = 20
_POST_MULT = 2.0  # MHC_POST_MULT_VALUE
_ROPE = 64  # qk_rope_head_dim


def _linear(x, weight, codes, x_scale=None):
    """A dense MXFP8 linear on the aiter route, weight in aiter's (16, 16) shuffle
    (SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE): aiter_mxfp8_blockscaled_linear."""
    from sglang.kernels.ops.gemm.mxfp8_aiter_gfx95 import aiter_mxfp8_blockscaled_linear

    return aiter_mxfp8_blockscaled_linear(x, weight, codes, input_scale=x_scale, weight_preshuffled=True)


def _pool(cache):
    """sglang's pool buffer [pages, page bytes] under a (pages, page, 1, 584) view of its pages."""
    return cache.as_strided((cache.shape[0], cache.stride(0)), (cache.stride(0), 1))


def _rope_tables(call):
    """(cos [positions, 32], sin, freqs_cis complex64) of the rotary table, as the layer holds them."""
    return _held(
        call["cos_sin"],
        "_aklr_sglang_rope",
        lambda t: (
            t[:, : _ROPE // 2].contiguous(),
            t[:, _ROPE // 2 :].contiguous(),
            torch.complex(t[:, : _ROPE // 2], t[:, _ROPE // 2 :]).contiguous(),
        ),
    )


def _boundary(call, x, fn_transpose):
    """(streams, normed): DeepseekV4 decoder layer's mHC boundary on gfx950. With a post owed,
    apply_mhc_post_pre_boundary (aiter's fused post + pre + RMSNorm); without one (the first layer, after
    an Engram write) hc_pre on the settled streams, then the RMSNorm where hc_pre leaves it."""
    from sglang.kernels.ops.layernorm.mhc import hc_pre
    from sglang.srt.layers.layernorm import rms_norm
    from sglang.srt.models.deepseek_common.amd.deepseek_v4_fused_mhc import apply_mhc_post_pre_boundary

    hc_fn = call["hc_fn"]
    residual, norm_weight = call["residual"], call["norm_weight"]
    if x is not None:
        fused = apply_mhc_post_pre_boundary(
            x, residual, call["post"], call["comb"], hc_fn, call["hc_scale"], call["hc_base"], residual.shape[1],
            _EPS, _HC_EPS, _POST_MULT, _SINKHORN, norm_weight, _EPS, fn_transpose=fn_transpose,
        )  # fmt: skip
        streams, normed, _, _, norm_fused = fused
    else:
        streams = residual
        normed, _, _, norm_fused = hc_pre(
            residual.flatten(1), hc_fn, call["hc_scale"], call["hc_base"], residual.shape[1], _EPS, _HC_EPS,
            _SINKHORN, _POST_MULT, out_norm_weight=norm_weight, out_norm_eps=_EPS,
        )  # fmt: skip
    if not norm_fused:
        normed = rms_norm(normed, norm_weight, _EPS)
    return streams, normed


def _attention_front(call):
    """(normed, q, the q latent's MXFP8): the boundary, then MQALayer's prepare on gfx950: wqkv_a,
    q_norm_fake_quant of q_lora (rmsnorm_fake_quant_fp8: the MXFP8 operand wq_b reads on the 32-block
    route), wq_b, and fused_qk_norm_rope_swa_store (kv_norm, RoPE of q and kv, the V4 record at the
    row's SWA slot)."""
    from sglang.kernels.ops.attention.fused_qk_norm_rope_store import fused_qk_norm_rope_swa_store
    from sglang.kernels.ops.layernorm.rmsnorm_fake_quant_amd_gfx95 import rmsnorm_fake_quant_fp8

    _, normed = _boundary(call, call["x"] if call["fold"] else None, fn_transpose=False)
    qkv = _linear(normed, call["wqkv"], call["wqkv_scale"])
    q_rank = call["q_norm_weight"].shape[0]
    act, _ = rmsnorm_fake_quant_fp8(
        qkv[:, :q_rank], call["q_norm_weight"], _EPS, return_norm=False, emit_fp8=True
    )
    q_quant = (act.q, act.scale)
    q = _linear(q_quant[0], call["wqb"], call["wqb_scale"], q_quant[1])
    cos, sin, _ = _rope_tables(call)
    swa = call["swa_cache"]
    q = fused_qk_norm_rope_swa_store(
        q, qkv[:, q_rank:], None, call["kv_norm_weight"], _EPS, _EPS, _ROPE, cos, sin, call["positions"],
        swa_cache=_pool(swa), swa_loc=call["slots"].int(), swa_page_size=swa.shape[1], dtype=torch.bfloat16,
    )  # fmt: skip
    return normed, q, q_quant


def _index_query(call, normed, q_quant):
    """low_ratio_backend_hip's decode index query: the indexer's wq_b on the q latent's MXFP8, the
    split-K head-weight GEMV (rocm_router_gemv_split_k) and index_q_rope_pack_weights_flydsl."""
    from sglang.kernels.ops.attention.dsv4.fp4_indexer_hip import index_q_rope_pack_weights_flydsl
    from sglang.kernels.ops.gemm.router_gemv_hip import rocm_router_gemv_split_k

    q = _linear(q_quant[0], call["index_wq_b"], call["index_wq_b_scale"], q_quant[1])
    partials = rocm_router_gemv_split_k(normed, call["index_weights_proj"])
    _, _, freqs_cis = _rope_tables(call)
    return index_q_rope_pack_weights_flydsl(
        q, freqs_cis, call["positions"], _ROPE, partials, call["index_weight_scale"],
        num_heads=call["index_weights_proj"].shape[0],
    )  # fmt: skip


def _compress(call, normed):
    """DeepseekV4AttnBackend._low_ratio_compress_fused at ratio 2: the compressor's projection,
    c2_decode_norm_rope_store (the pair pool against the kv ring, RMSNorm, RoPE, the fake-quantized
    record at raw_out_loc // 2) and the index key's wk, then index_k_norm_rope_pack_store_split into the
    split FP4 plane."""
    from sglang.kernels.ops.attention.dsv4.fp4_indexer_rope_hip import index_k_norm_rope_pack_store_split
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.kernels.ops.attention.dsv4.low_ratio_compress import c2_decode_norm_rope_store

    projected = torch.nn.functional.linear(normed, call["comp_weight"]).float()
    cache = call["comp_cache"]
    latent = c2_decode_norm_rope_store(
        projected, call["kv_ring"], call["comp_norm_weight"], call["positions"], call["req_indices"],
        call["comp_slots"], call["comp_eps"], call["comp_freqs"], _pool(cache), page_size=cache.shape[1],
        ring_size=call["ring_size"], draft_len=call["rows_per_request"], layout=KVLayout.V4,
    )  # fmt: skip
    index_k_norm_rope_pack_store_split(
        torch.nn.functional.linear(latent, call["wk"]), call["k_norm_weight"], call["k_norm_eps"],
        call["comp_freqs"], call["positions"], call["index_slots"], call["index_k"], call["index_k_scale"],
        ratio=2, page8=False,
    )  # fmt: skip


class AttnFrontBaseline(DistOpBaseline):
    def baseline(self, **call):
        """q: what sglang runs on gfx950 before a layer's attention (``_attention_front``); sglang
        builds no key table (its attention reads the window and the top-k as they are)."""
        _, q, _ = _attention_front(call)
        return {"q": q}


class IndexAttnFrontBaseline(DistOpBaseline):
    def baseline(self, **call):
        """q, normed: ``_attention_front`` of an index source; sglang's indexer and compressor read the
        normed input and q_lora where they are."""
        normed, q, _ = _attention_front(call)
        return {"q": q, "normed": normed}


class IndexQueryAttnFrontBaseline(DistOpBaseline):
    def baseline(self, **call):
        """q, normed and the index query: ``_attention_front``, then sglang's decode index query
        (``_index_query``)."""
        normed, q, q_quant = _attention_front(call)
        index_q, index_q_scale, weights = _index_query(call, normed, q_quant)
        return {
            "q": q,
            "normed": normed,
            "index_q": index_q,
            "index_q_scale": index_q_scale,
            "index_weights": weights,
        }


class CompressAttnFrontBaseline(DistOpBaseline):
    def baseline(self, **call):
        """IndexQueryAttnFrontBaseline's, and sglang's fused low-ratio compressor (``_compress``)."""
        normed, q, q_quant = _attention_front(call)
        index_q, index_q_scale, weights = _index_query(call, normed, q_quant)
        _compress(call, normed)
        return {
            "q": q,
            "normed": normed,
            "index_q": index_q,
            "index_q_scale": index_q_scale,
            "index_weights": weights,
        }


def _window_indices(call):
    """(window slots, their lengths, top-k slots, their lengths) of a K1 key table, split once as
    sglang's metadata holds them apart: a key with bit 31 set is a compressed row."""

    def split(table):
        keys = table.long()
        is_top = keys < -1
        window = torch.where(is_top, -1, keys).int()
        top = torch.where(is_top, keys & 0x7FFFFFFF, -1).int()
        return window, top

    return _held(call["key_table"], "_aklr_sglang_split", split)


def _attention_out(call, window, window_lens, top, top_lens):
    """The rank's attention output before the group's sum, as MQALayer.forward runs it on gfx950: aiter's
    sparse decode (swapab_attention; the inverse RoPE in the kernel), wo_a (apply_wo_a_fp8_mxscale on
    its 128-block e8m0 scales) and wo_b."""
    from sglang.kernels.ops.attention.dsv4.swapab_gluon_hip import swapab_attention
    from sglang.srt.models.deepseek_common.amd.deepseek_v4_wo_a_fp8 import apply_wo_a_fp8_mxscale

    q = call["q"]
    rows, heads, dim = q.shape
    _, _, freqs_cis = _rope_tables(call)
    inv_rope = (torch.view_as_real(freqs_cis).flatten(-2), call["positions"])
    comp = call.get("comp_cache")
    o = swapab_attention(
        q.unsqueeze(1), call["swa_cache"], window.unsqueeze(1), window_lens, call["sink"],
        comp, None if comp is None else top.unsqueeze(1), None if comp is None else top_lens, inv_rope=inv_rope,
    ).squeeze(1)  # fmt: skip
    groups = call["woa"].shape[0] // 1024
    woa, woa_scale = _held(
        call["woa"],
        "_aklr_sglang_wo_a",
        lambda w: (
            w.view(groups, 1024, -1),
            call["woa_scale"][::4, ::4].reshape(groups, 1024 // 128, -1).contiguous(),
        ),
    )
    o = apply_wo_a_fp8_mxscale(o.view(rows, groups, -1), woa, woa_scale)
    return _linear(o.flatten(1), call["wob"], call["wob_scale"])


def _moe(call, x):
    """DeepseekV4MoE on gfx950: the router's split-K GEMV and its reduce, aiter's topk_gating
    (sqrtsoftplus), aiter's fused_moe on the routed experts (MXFP4, e4m3 activations, gate and up
    interleaved, the clamped SwiGLU), and the shared expert's MXFP8 MLP (DeepseekV2MLP's ROCm route:
    silu_and_mul_clamp_triton emitting the MXFP8 operand of down_proj)."""
    from sglang.kernels.ops.activation.silu_and_mul_clamp_hip import silu_and_mul_clamp_triton
    from sglang.kernels.ops.gemm.router_gemv_hip import rocm_router_gemv_split_k

    from aklr.plugins.aiter.provider.fused_moe.baseline import FusedMoeBaseline
    from aklr.plugins.sglang.layers.moe_topk.baseline import DeepseekV4RouterBaseline

    rows, topk = x.shape[0], call["topk"]
    logits = rocm_router_gemv_split_k(x, call["router_weight"]).sum(0)
    weights = torch.empty(rows, topk, dtype=torch.float32, device=x.device)
    ids = torch.empty(rows, topk, dtype=torch.int32, device=x.device)
    DeepseekV4RouterBaseline().baseline(
        router_logits=logits, correction_bias=call["correction_bias"], topk_weights=weights, topk_ids=ids,
        n_shared=0, renormalize=True, routed_scaling_factor=1.5,
    )  # fmt: skip
    routed = FusedMoeBaseline().baseline(
        hidden_states=x, w1=call["w13"], w2=call["w2"], topk_weights=weights, topk_ids=ids,
        activation="silu", quant_type="per_1x32", w1_scale=call["w13_scale"], w2_scale=call["w2_scale"],
        swiglu_limit=10.0, gate_mode="interleave", out_dtype=torch.bfloat16,
    )["out"]  # fmt: skip
    gate_up = _linear(x, call["shared_gate_up"], call["shared_gate_up_scale"])
    mid = silu_and_mul_clamp_triton(gate_up, 10.0, emit_fp8=True)
    return routed + _linear(mid.q, call["shared_down"], call["shared_down_scale"], mid.scale)


class _FfnBaseline(DistOpBaseline):
    """K2: the attention's output summed over the group (aiter's CustomAllreduce, as glm53's), the FFN
    boundary (apply_mhc_post_pre_boundary, hc_ffn_fn transposed as sglang holds it), the MoE, and its
    sum over the group."""

    setup = Glm53MoeLayerBaseline.setup
    teardown = Glm53MoeLayerBaseline.teardown
    _comm = None

    def _all_reduce(self, x):
        return x if self._comm is None else self._comm.custom_all_reduce(x)

    def _ffn(self, call, attention):
        streams, normed = _boundary(call, self._all_reduce(attention), fn_transpose=True)
        return {"out": self._all_reduce(_moe(call, normed)), "residual_out": streams}


class AttnFfnBaseline(_FfnBaseline):
    def baseline(self, **call):
        """out and residual_out: ``_FfnBaseline``'s on ``_attention_out`` of K1's key table, split as
        sglang's metadata holds it."""
        window, top = _window_indices(call)
        lens = call["key_lens"]
        return self._ffn(call, _attention_out(call, window, lens[0] - lens[1], top, lens[1]))


class IndexAttnFfnBaseline(_FfnBaseline):
    def baseline(self, **call):
        """out and residual_out: ``_FfnBaseline``'s on ``_attention_out`` of the rows' windows and the
        layer's top-k."""
        attention = _attention_out(
            call, call["window_slots"], call["window_lens"], call["topk_slots"], call["topk_lens"]
        )
        return self._ffn(call, attention)


def _held(tensor, name, make):
    """``make(tensor)``, made once per tensor, as sglang holds it for a step's layers."""
    held = getattr(tensor, name, None)
    if held is None:
        held = make(tensor)
        setattr(tensor, name, held)
    return held


def _query(call):
    """The index query as sglang's index_q_rope_pack_weights_flydsl hands it on: the packed E2M1 pairs and
    E8M0 codes in bytes, the head weights."""
    return {
        "q_fp4": call["index_q"].view(torch.uint8),
        "q_scale": call["index_q_scale"],
        "k_payload": call["index_k"],
        "k_scale": call["index_k_scale"],
        "weights": call["index_weights"],
    }


class IndexLogitsBaseline(OpBaseline):
    def baseline(self, **call):
        """logits: low_ratio_index_topk_hip_decode's scorer, aiter_fp4_paged_mqa_logits on AITER's
        row-group kernel over the step's decode workspace (prepare_fp4_rowgroup_decode_workspace,
        built once a step: held), a request's rows_per_request rows one sequence."""
        from sglang.kernels.ops.attention.dsv4.fp4_indexer_hip import (
            LOW_RATIO_PAGE_TABLE_BUCKET,
            aiter_fp4_paged_mqa_logits,
            prepare_fp4_rowgroup_decode_workspace,
        )

        page_table, per_request = call["page_table"], call["rows_per_request"]
        workspace = _held(
            page_table,
            f"_aklr_rowgroup_workspace_{per_request}",
            lambda t: prepare_fp4_rowgroup_decode_workspace(
                t, per_request, page_table_bucket=LOW_RATIO_PAGE_TABLE_BUCKET
            ),
        )
        logits = aiter_fp4_paged_mqa_logits(
            **_query(call),
            page_table=page_table,
            c4_seq_lens=call["seq_lens"],
            weight_scale=1.0,
            is_decode=True,
            decode_workspace=workspace,
            page_table_bucket=LOW_RATIO_PAGE_TABLE_BUCKET,
            page8=call["page8"],
        )
        cols = call["logits"].shape[1] if call.get("logits") is not None else logits.shape[1]
        return {"logits": logits[:, :cols]}


class IndexReindexLogitsBaseline(OpBaseline):
    def baseline(self, **call):
        """logits: topk_within_candidate_blocks_page8's scorer, AITER's row-group kernel
        (rowgroup_paged_mqa_logits) on each row's candidate tiles, an 8-key page each. sglang scores a
        64-row plane's every column instead (aiter_fp4_paged_mqa_logits, which takes the page table this
        op does not): on such a plane the same scorer runs on the tiles as the nearest work."""
        from sglang.kernels.ops.attention.dsv4.fp4_indexer_hip import rowgroup_paged_mqa_logits

        table = call["block_table"]
        rows = table.shape[0]
        starts = _held(
            table,
            "_aklr_query_start_loc",
            lambda t: torch.arange(rows + 1, dtype=torch.int32, device=t.device),
        )
        return {
            "logits": rowgroup_paged_mqa_logits(
                **_query(call),
                weight_scale=1.0,
                block_tables=table,
                query_start_loc=starts,
                row_ends=call["block_lens"],
                max_query_len=1,
                max_seq_len=table.shape[1] * BLOCK_ROWS,
                page8=True,
                pages_per_block=1,
                is_decode=True,
            )
        }


class IndexWalkPlanBaseline(OpBaseline):
    def baseline(self, **call):
        """walk_plan: sglang's decode scheduler over the same lengths, AITER's compute_varctx_schedule
        (build_decode_schedule) into a persistent grid of as many workgroups, the plan its fallback scorer
        reads (the row-group kernel itself takes none)."""
        from sglang.kernels.ops.attention.dsv4.fp4_indexer_schedule_hip import build_decode_schedule

        seq_lens = call["seq_lens"]
        plan = torch.empty(PLAN_CTAS, 4, dtype=torch.int32, device=seq_lens.device)
        build_decode_schedule(seq_lens, cta_info_out=plan, max_seq_len=_MAX_COLUMNS)
        return {"walk_plan": plan}


class IndexReindexTableBaseline(OpBaseline):
    def baseline(self, **call):
        """block_ids_out, block_table and block_lens: sglang's candidate tile table
        (candidate_page8_table) of each row's kept blocks in the page table."""
        from sglang.kernels.ops.attention.dsv4.candidate_blocks_hip import candidate_page8_table

        table = candidate_page8_table(
            call["block_ids"],
            call["seq_lens"],
            call["page_table"],
            block_size=BLOCK_ROWS,
            page_size=PLANE_PAGE,
        )
        return {
            "block_ids_out": table.ids,
            "block_table": table.block_tables,
            "block_lens": table.compact_lens,
        }


class IndexMapCompactBaseline(OpBaseline):
    def baseline(self, **call):
        """raw_out and page_out: the mapping topk_compact_candidate_rows fuses into its top-k, alone: torch
        gathers of each selected column's block and page."""
        cols, ids, page_table = (
            call["compact_cols"].long(),
            call["block_ids"].long(),
            call["page_table"].long(),
        )
        valid = cols >= 0
        col = cols.clamp(min=0)
        pos = ids.gather(1, col // BLOCK_ROWS) * BLOCK_ROWS + col % BLOCK_ROWS
        page = page_table.gather(1, torch.where(valid, pos // PLANE_PAGE, 0))
        return {
            "raw_out": torch.where(valid, pos, -1).int(),
            "page_out": torch.where(valid, page * PLANE_PAGE + pos % PLANE_PAGE, -1).int(),
        }


# ---------------------------------------------------------------- an owed post fused into its reader
def _settle(call):
    """The owed post as the layer settles it: SGLang's hc_post (aiter's mhc_post), [rows, 4, hidden]."""
    from sglang.kernels.ops.layernorm.mhc import hc_post

    r = call["residual"]
    return hc_post(call["x"], r, call["post"], call["comb"], r.shape[1]).view_as(r)


class PostCombineBaseline(OpBaseline):
    def baseline(self, **call):
        """residual_out and combined: SGLang's hc_post, then its mhc_combine (DeepseekV4Model's head)."""
        from sglang.kernels.ops.layernorm.mhc import mhc_combine

        streams = _settle(call)
        combined = mhc_combine(streams.flatten(1), call["pre"], streams.shape[1], streams.dtype)
        return {"residual_out": streams, "combined": combined}


class PostCombineNormBaseline(OpBaseline):
    def baseline(self, **call):
        """residual_out, combined and normed: SGLang's hc_post, mhc_combine and the final RMSNorm (the DSpark
        draft's last stage)."""
        from sglang.kernels.ops.layernorm.mhc import mhc_combine
        from sglang.srt.layers.layernorm import rms_norm

        streams = _settle(call)
        combined = mhc_combine(streams.flatten(1), call["pre"], streams.shape[1], streams.dtype)
        return {
            "residual_out": streams,
            "combined": combined,
            "normed": rms_norm(combined, call["norm_weight"], call["eps"]),
        }


class PostGateBaseline(OpBaseline):
    def baseline(self, **call):
        """out: SGLang's hc_post, then its engram_gate (the Engram layer's write)."""
        from sglang.srt.layers.engram import engram_gate

        image = call.get("image_tokens")
        out = engram_gate(
            _settle(call), call["kv"], call["q_weight"], call["k_weight"], call["eps"], call["clamp_value"],
            call["input_ids"] if image else None, call["image_token_id"] if image else None,
        )  # fmt: skip
        return {"out": out}


# ---------------------------------------------------------------- a verify's committed KV into the draft stages
class DraftInjectBaseline(OpBaseline):
    def baseline(self, **call):
        """Every pool in place: SGLang's committed_swa_locations, then a fused_k_norm_rope_flashmla per stage
        (TargetHiddenKvInjector's commit into the draft)."""
        from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
        from sglang.kernels.ops.attention.dsv4.norm_rope import fused_k_norm_rope_flashmla
        from sglang.kernels.ops.speculative.dspark.commit_swa import committed_swa_locations

        slots = committed_swa_locations(
            call["cache_loc"], call["full_to_swa"], call["commit_lens"], call["rows_per_request"]
        )
        freqs_cis = _held(
            call["freqs"],
            "_aklr_sglang_cis",
            lambda t: torch.view_as_complex(t.view(t.shape[0], -1, 2)).contiguous(),
        )
        for s in range(DRAFT_STAGES):
            cache = call[f"swa_cache_{s}"]
            fused_k_norm_rope_flashmla(
                kv=call["kv"][:, s].contiguous(), kv_weight=call["kv_norm_weight"][s], eps=call["eps"],
                freqs_cis=freqs_cis, positions=call["positions"], out_loc=slots, kvcache=_pool(cache),
                page_size=cache.shape[1], layout=KVLayout.V4,
            )  # fmt: skip
        return {"swa_slots": slots}
