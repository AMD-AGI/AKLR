# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 1.0.0 runs on gfx950 (SGLANG_USE_AITER=1, the dsv4 HIP radix backend, aiter's sparse decode, the
MXFP8 linears on the aiter route in its (16, 16) layout, aiter's MXFP4 MoE with gate and up interleaved) for a
DeepSeek-V4.1-Flash decoder layer in a decode or DSpark verify step, kernel for kernel as its decode graph holds
them where the op's tensors allow: K1 is the layer's mHC boundary and MQALayer's prepare (with an index source's
decode index query and fused compressor), K2 the sparse attention, wo_a and wo_b, the group's sum, the FFN boundary,
the MoE and the group's last sum, K2i the low-ratio HIP indexer's scorer and its per-step tables. Side streams
sglang overlaps are run in order."""

import torch

from aklr.core.contract.baseline import DistOpBaseline, OpBaseline
from aklr.plugins.sglang.monokernels.deepseek_v41_flash.reference import PLAN_CTAS
from aklr.plugins.sglang.monokernels.glm53.baseline import Glm53MoeLayerBaseline

# keys an FP4 index plane page; the longest compressed context a walk plan's lengths reach
PLANE_PAGE = 64
_MAX_COLUMNS = 2**20

__all__ = [
    "AttnFfnBaseline",
    "AttnFrontBaseline",
    "CompressAttnFrontBaseline",
    "CompressIndexLayerBaseline",
    "DraftTailBaseline",
    "EngramKvBaseline",
    "IndexAttnFfnBaseline",
    "IndexLayerBaseline",
    "IndexLogitsBaseline",
    "IndexQueryAttnFrontBaseline",
    "IndexWalkPlanBaseline",
    "LayerBaseline",
    "MarkovBlockBaseline",
    "PostCombineBaseline",
    "PostGateBaseline",
    "TargetEndBaseline",
    "TargetTailBaseline",
    "VerifyHeadBaseline",
    "VerifyStartBaseline",
]


# the checkpoint's rms_norm_eps (every norm's but the compressor's and k_norm's), hc_eps and hc_sinkhorn_iters
_EPS = 1e-20
_HC_EPS = 1e-6
_SINKHORN = 20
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


def _boundary(call, x, *, emit_fp8):
    """(streams, normed, its MXFP8 or None): the DeepSeek-V4.1 decoder layer's mHC boundary on gfx950
    (hc_pre_from_prev_sublayer): hc_boundary_fused_deferred settles the owed post (with one), collapses the
    streams by the previous sublayer's pre and leaves the mix's reduce + sinkhorn pending, which
    rmsnorm_with_sinkhorn runs with the norm in one launch (input_norm_fake_quant, post_attention_norm),
    with ``emit_fp8`` also writing the MXFP8 operand the next projection takes."""
    from sglang.kernels.ops.layernorm.mhc_boundary_hip import (
        hc_boundary_fused_deferred,
        rmsnorm_with_sinkhorn,
    )

    residual = call["residual"]
    owed = x is not None
    streams, collapsed, coefficients = hc_boundary_fused_deferred(
        x, residual, call["post"] if owed else None, call["comb"] if owed else None, call["pre"], call["hc_fn"],
        call["hc_scale"], call["hc_base"], residual.shape[1], _SINKHORN, _EPS, _HC_EPS,
    )  # fmt: skip
    quant, normed = rmsnorm_with_sinkhorn(
        collapsed, call["norm_weight"], _EPS, coefficients, emit_fp8=emit_fp8, fake_quant=emit_fp8
    )
    return residual if streams is None else streams, normed, quant


def _full_rows(call):
    """``call`` with its stream inputs at every row of the step: a token-parallel call holds this rank's
    rows of them, sglang's step (never token parallel) every row on every rank. Tiled from this rank's
    rows, made once: the work, not the values, is what the baseline times."""
    if not call.get("token_parallel"):
        return call
    rows = call["positions"].shape[0]

    def tile(t):
        return t.repeat((-(-rows // t.shape[0]),) + (1,) * (t.dim() - 1))[:rows].contiguous()

    names = ("x", "residual", "post", "comb", "pre")
    return {**call, **{n: _held(call[n], "_aklr_full_rows", tile) for n in names if call.get(n) is not None}}


class _GroupBaseline(DistOpBaseline):
    """A layer op's baseline with the group's sum: aiter's CustomAllreduce, as glm53's."""

    setup = Glm53MoeLayerBaseline.setup
    teardown = Glm53MoeLayerBaseline.teardown
    _comm = None

    def _all_reduce(self, x):
        return x if self._comm is None else self._comm.custom_all_reduce(x)


def _attention_front(call, all_reduce):
    """(normed, q, the q latent's MXFP8): the boundary (on the group's sum of x where the call takes this
    rank's partial: sglang sums the previous layer's MoE output before it), then MQALayer's prepare on gfx950:
    wqkv_a, q_norm_fake_quant of q_lora (rmsnorm_fake_quant_fp8: the MXFP8 operand wq_b reads on the 32-block
    route), wq_b, and fused_qk_norm_rope_swa_store (kv_norm, RoPE of q and kv, the V4 record at the
    row's SWA slot)."""
    from sglang.kernels.ops.attention.fused_qk_norm_rope_store import fused_qk_norm_rope_swa_store
    from sglang.kernels.ops.layernorm.rmsnorm_fake_quant_amd_gfx95 import rmsnorm_fake_quant_fp8

    call = _full_rows(call)
    x = None
    if call["fold"]:
        x = all_reduce(call["x"]) if call.get("x_partial") else call["x"]
    _, normed, quant = _boundary(call, x, emit_fp8=True)
    qkv = _linear(quant.q, call["wqkv"], call["wqkv_scale"], quant.scale)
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
    """DeepseekV4AttnBackend's fused low-ratio compressor: the compressor's projection, c2_decode_norm_rope_store at
    ratio 2 (the pair pool against the kv ring, RMSNorm, RoPE, the fake-quantized record at raw_out_loc // 2) or
    c1_decode_norm_rope_store at ratio 1 (each row's own, at raw_out_loc), and the index key's wk, then
    index_k_norm_rope_pack_store_split into the split FP4 plane."""
    from sglang.kernels.ops.attention.dsv4.fp4_indexer_rope_hip import index_k_norm_rope_pack_store_split
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.kernels.ops.attention.dsv4.low_ratio_compress import (
        c1_decode_norm_rope_store,
        c2_decode_norm_rope_store,
    )

    ratio = call.get("ratio", 2)
    projected = torch.nn.functional.linear(normed, call["comp_weight"])
    cache = call["comp_cache"]
    if ratio == 1:
        latent = c1_decode_norm_rope_store(
            projected, call["comp_norm_weight"], call["positions"], call["comp_slots"], call["comp_eps"],
            call["comp_freqs"], _pool(cache), page_size=cache.shape[1], layout=KVLayout.V4,
        )  # fmt: skip
    else:
        latent = c2_decode_norm_rope_store(
            projected.float(), call["kv_ring"], call["comp_norm_weight"], call["positions"], call["req_indices"],
            call["comp_slots"], call["comp_eps"], call["comp_freqs"], _pool(cache), page_size=cache.shape[1],
            ring_size=call["ring_size"], draft_len=call["rows_per_request"], layout=KVLayout.V4,
        )  # fmt: skip
    index_k_norm_rope_pack_store_split(
        torch.nn.functional.linear(latent, call["wk"]), call["k_norm_weight"], call["k_norm_eps"],
        call["comp_freqs"], call["positions"], call["index_slots"], call["index_k"], call["index_k_scale"],
        ratio=ratio, page8=False,
    )  # fmt: skip


class AttnFrontBaseline(_GroupBaseline):
    def baseline(self, **call):
        """q: what sglang runs on gfx950 before a layer's attention (``_attention_front``); sglang
        builds no key table (its attention reads the window and the top-k as they are)."""
        _, q, _ = _attention_front(call, self._all_reduce)
        return {"q": q}


class IndexQueryAttnFrontBaseline(_GroupBaseline):
    def baseline(self, **call):
        """q, normed and the index query: ``_attention_front``, then sglang's decode index query
        (``_index_query``)."""
        normed, q, q_quant = _attention_front(call, self._all_reduce)
        index_q, index_q_scale, weights = _index_query(call, normed, q_quant)
        return {
            "q": q,
            "normed": normed,
            "index_q": index_q,
            "index_q_scale": index_q_scale,
            "index_weights": weights,
        }


class CompressAttnFrontBaseline(_GroupBaseline):
    def baseline(self, **call):
        """IndexQueryAttnFrontBaseline's, and sglang's fused low-ratio compressor (``_compress``)."""
        normed, q, q_quant = _attention_front(call, self._all_reduce)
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
    """(window slots, top-k slots) of a K1 key table, split once as sglang's metadata holds them apart,
    each from its row's start: a row's top-k rows (bit 31 set) come first, its window slots after them."""

    def split(table):
        keys, lens = table.long(), call["key_lens"].long()
        n_top, n_window = lens[1][:, None], (lens[0] - lens[1])[:, None]
        k = torch.arange(keys.shape[1], device=keys.device)[None]
        window = keys.gather(1, (k + n_top).clamp(max=keys.shape[1] - 1))
        window = torch.where(k < n_window, window, -1).int()
        top = torch.where(keys < -1, keys & 0x7FFFFFFF, -1).int()
        return window, top

    return _held(call["key_table"], "_aklr_sglang_split", split)


def _attention_out(call, window, window_lens, top, top_lens):
    """The rank's attention output before the group's sum, as MQALayer.forward runs it on gfx950: aiter's
    sparse decode as the HIP radix backend picks it (swapab_attention where its rows and heads fit, else
    aiter_sparse_decode_fwd on the index lists with the lengths folded in; the inverse RoPE in the kernel),
    wo_a (apply_wo_a_fp8_mxscale on its 128-block e8m0 scales) and wo_b."""
    from sglang.kernels.ops.attention.dsv4.decode_attention_sm100 import MAX_ROWS, NUM_HEADS, SOFTMAX_SCALE
    from sglang.kernels.ops.attention.dsv4.swapab_gluon_hip import swapab_attention
    from sglang.srt.layers.attention.deepseek_v4_backend_hip_radix import _fold_lengths_into_index_lists
    from sglang.srt.layers.attention.hip_flash_mla import aiter_sparse_decode_fwd
    from sglang.srt.models.deepseek_common.amd.deepseek_v4_wo_a_fp8 import apply_wo_a_fp8_mxscale

    q = call["q"]
    rows, heads, _ = q.shape
    _, _, freqs_cis = _rope_tables(call)
    inv_rope = (torch.view_as_real(freqs_cis).flatten(-2), call["positions"])
    comp = call.get("comp_cache")
    window, top = window.unsqueeze(1), None if comp is None else top.unsqueeze(1)
    top_lens = None if comp is None else top_lens
    if rows <= MAX_ROWS and heads == NUM_HEADS:
        o = swapab_attention(
            q.unsqueeze(1), call["swa_cache"], window, window_lens, call["sink"], comp, top, top_lens,
            inv_rope=inv_rope,
        )  # fmt: skip
    else:
        window, top = _fold_lengths_into_index_lists(window, window_lens, top, top_lens)
        o, _ = aiter_sparse_decode_fwd(
            q.unsqueeze(1), call["swa_cache"], window, call["sink"], SOFTMAX_SCALE, extra_k_cache=comp,
            extra_indices_in_kvcache=top, inv_rope=inv_rope, topk_length=window_lens, extra_topk_length=top_lens,
        )  # fmt: skip
    o = o.squeeze(1)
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


def _mxfp4(w):
    """(E2M1 codes two a byte, low nibble first; E8M0 codes), uint8: ``w`` in MXFP4 as SGLang requantizes an FP8
    shared expert on ROCm (``_quantize_block_fp8_weight_to_mxfp4_rne``): a 32-group at aiter's scale (amax's
    mantissa rounded at 1.75, floor(log2) - 2), each value to the nearest E2M1, ties to even."""
    *lead, k = w.shape
    x = w.float().reshape(-1, 32)
    amax = x.abs().amax(-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
    amax = ((amax.view(torch.int32) + 0x200000) & 0x7F800000).view(torch.float32)
    e = (torch.floor(torch.log2(amax)) - 2).clamp(-127, 127)
    y = (x.abs() / torch.exp2(e)).clamp(max=6.0)
    mag = torch.where(
        y < 2, torch.round(y * 2), torch.where(y < 4, torch.round(y) + 2, torch.round(y / 2) + 4)
    )
    mag = mag.to(torch.uint8)
    codes = (mag | (((x < 0) & (mag != 0)).to(torch.uint8) << 3)).reshape(*lead, k)
    return codes[..., 0::2] | (codes[..., 1::2] << 4), (e + 127).to(torch.uint8).reshape(*lead, k // 32)


def _mx_dequant(weight, codes):
    """An MXFP8 weight in float32 (SGLang's ``block_quant_dequant``): E4M3 times its 32 x 32 block's E8M0 scale."""
    scale = torch.exp2(codes.float() - 127).repeat_interleave(32, 0).repeat_interleave(32, 1)
    return weight.float() * scale[: weight.shape[0], : weight.shape[1]]


def _fused_experts(call):
    """(w13, w13_scale, w2, w2_scale) with the shared expert as one more MXFP4 expert, as SGLang holds them with
    --enforce-shared-experts-fusion (``FusedMoE._maybe_load_fp8_shared_expert_as_fp4``): its MXFP8 weights
    requantized to MXFP4 at the routed experts' padded shapes, in the call's layout (aiter's gate-up interleaved
    shuffle where w13_scale is stored 2-D), made once a weight."""
    from aklr.core.contract.semantics import GateUpInterleavedScales, GateUpInterleavedWeight

    def make(w13):
        # the routed experts' intermediate, padded; SGLang shards the shared one alike
        inter = w13.shape[1] // 2
        shared = _mx_dequant(call["shared_gate_up"], call["shared_gate_up_scale"])
        real = shared.shape[0] // 2
        gate_up = shared.new_zeros(2 * inter, shared.shape[1])
        gate_up[:real], gate_up[inter : inter + real] = shared[:real], shared[real:]
        down = shared.new_zeros(call["shared_down"].shape[0], inter)
        down[:, : call["shared_down"].shape[1]] = _mx_dequant(call["shared_down"], call["shared_down_scale"])
        (w1, s1), (w2, s2) = _mxfp4(gate_up[None]), _mxfp4(down[None])
        if call["w13_scale"].dim() == 2:
            w1, s1 = (
                GateUpInterleavedWeight(gate_up=True).encode(w1),
                GateUpInterleavedScales(gate_up=True).encode(s1),
            )
            w2, s2 = (
                GateUpInterleavedWeight(gate_up=False).encode(w2),
                GateUpInterleavedScales(gate_up=False).encode(s2),
            )
        # one more expert: the bytes appended along the experts (the 2-D scales' rows)
        fused = tuple(
            torch.cat((call[name].view(torch.uint8), extra.reshape(-1, *call[name].shape[1:]))).view(
                call[name].dtype
            )
            for name, extra in (("w13", w1), ("w13_scale", s1), ("w2", w2), ("w2_scale", s2))
        )
        if call["w13_scale"].dim() == 2:
            # marked as SGLang marks its shuffled experts on gfx950 (Fp8MoEMethod): aiter's fused_moe then takes
            # its preshuffled kernels
            fused[0].is_shuffled = fused[2].is_shuffled = True
        return fused

    return _held(call["w13"], "_aklr_sglang_fused_shared", make)


def _moe(call, x):
    """DeepseekV4MoE on gfx950 with the shared expert fused (--enforce-shared-experts-fusion): the router's
    split-K GEMV and its reduce, aiter's topk_gating (sqrtsoftplus) with the shared expert appended at weight 1
    (fused_append_shared_experts), and aiter's fused_moe on the routed experts and the shared one (MXFP4, e4m3
    activations, gate and up interleaved, the clamped SwiGLU)."""
    from sglang.kernels.ops.gemm.router_gemv_hip import rocm_router_gemv_split_k

    from aklr.plugins.aiter.provider.fused_moe.baseline import FusedMoeBaseline
    from aklr.plugins.sglang.layers.moe_topk.baseline import DeepseekV4RouterBaseline

    rows, topk = x.shape[0], call["topk"] + 1
    w13, w13_scale, w2, w2_scale = _fused_experts(call)
    logits = rocm_router_gemv_split_k(x, call["router_weight"]).sum(0)
    weights = torch.empty(rows, topk, dtype=torch.float32, device=x.device)
    ids = torch.empty(rows, topk, dtype=torch.int32, device=x.device)
    DeepseekV4RouterBaseline().baseline(
        router_logits=logits, correction_bias=call["correction_bias"], topk_weights=weights, topk_ids=ids,
        n_shared=1, renormalize=True, routed_scaling_factor=1.5,
    )  # fmt: skip
    return FusedMoeBaseline().baseline(
        hidden_states=x, w1=w13, w2=w2, topk_weights=weights, topk_ids=ids,
        activation="silu", quant_type="per_1x32", w1_scale=w13_scale, w2_scale=w2_scale,
        swiglu_limit=10.0, gate_mode="interleave", out_dtype=torch.bfloat16,
    )["out"]  # fmt: skip


class _FfnBaseline(_GroupBaseline):
    """K2: the attention's output summed over the group, the FFN boundary (``_boundary``), the MoE, and its
    sum over the group -- where the call leaves out as this rank's partial, the next layer's (its x_partial)."""

    def _ffn(self, call, attention):
        call = _full_rows(call)
        # no shared expert of its own to take an MXFP8 operand: the FFN norm emits none (post_attention_norm)
        streams, normed, _ = _boundary(call, self._all_reduce(attention), emit_fp8=False)
        out = _moe(call, normed)
        return {"out": out if call.get("out_partial") else self._all_reduce(out), "residual_out": streams}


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


def _decode_workspace(call):
    """sglang's decode workspace of the step's page table (build_low_ratio_decode_workspaces', the row-group
    kernel's: its padded table, a request's rows one sequence), on a table of the page table's columns (the
    server's rowgroup_table_columns, as wide as its longest context); built once a step, held for its layers."""
    from sglang.kernels.ops.attention.dsv4.fp4_indexer_hip import (
        LOW_RATIO_PAGE_TABLE_BUCKET,
        prepare_fp4_rowgroup_decode_workspace,
    )

    return _held(
        call["page_table"],
        "_aklr_decode_workspace",
        lambda table: prepare_fp4_rowgroup_decode_workspace(
            table,
            call["rows_per_request"],
            page_table_bucket=LOW_RATIO_PAGE_TABLE_BUCKET,
            table_columns=table.shape[1],
        ),
    )


class IndexLogitsBaseline(OpBaseline):
    def baseline(self, **call):
        """logits: low_ratio_index_topk_hip_decode's scorer, aiter_fp4_paged_mqa_logits, on the step's decode
        workspace (``_decode_workspace``)."""
        from sglang.kernels.ops.attention.dsv4.fp4_indexer_hip import (
            LOW_RATIO_PAGE_TABLE_BUCKET,
            aiter_fp4_paged_mqa_logits,
        )

        page_table = call["page_table"]
        logits = aiter_fp4_paged_mqa_logits(
            **_query(call),
            page_table=page_table,
            c4_seq_lens=call["seq_lens"],
            weight_scale=1.0,
            is_decode=True,
            decode_workspace=_decode_workspace(call),
            page_table_bucket=LOW_RATIO_PAGE_TABLE_BUCKET,
            page8=call["page8"],
            rowgroup_table_columns=page_table.shape[1],
        )
        cols = call["logits"].shape[1] if call.get("logits") is not None else logits.shape[1]
        return {"logits": logits[:, :cols]}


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


# ---------------------------------------------------------------- a layer as one launch
def _k2_call(call, q):
    """A fused layer's call as its K2 kernels read it: K1's q, the FFN seam's weights by K2's names."""
    return {
        **call,
        "q": q,
        "hc_fn": call["ffn_hc_fn"],
        "hc_scale": call["ffn_hc_scale"],
        "hc_base": call["ffn_hc_base"],
        "norm_weight": call["ffn_norm_weight"],
    }


def _select(call, index_q, index_q_scale, weights):
    """(topk_slots, topk_raw): low_ratio_backend_hip's decode top-k, aiter_fp4_paged_mqa_logits (as
    ``IndexLogitsBaseline``) then topk_transform_paged_hip into the sparse page and raw indices."""
    from sglang.kernels.ops.attention.dsv4.candidate_blocks_hip import topk_transform_paged_hip
    from sglang.kernels.ops.attention.dsv4.fp4_indexer_hip import (
        LOW_RATIO_PAGE_TABLE_BUCKET,
        aiter_fp4_paged_mqa_logits,
    )

    page_table, seq_lens = call["page_table"], call["seq_lens"]
    logits = aiter_fp4_paged_mqa_logits(
        q_fp4=index_q.view(torch.uint8), q_scale=index_q_scale, k_payload=call["index_k"],
        k_scale=call["index_k_scale"], weights=weights, page_table=page_table, c4_seq_lens=seq_lens,
        weight_scale=1.0, is_decode=True, decode_workspace=_decode_workspace(call),
        page_table_bucket=LOW_RATIO_PAGE_TABLE_BUCKET,
        page8=call["page8"], rowgroup_table_columns=page_table.shape[1],
    )  # fmt: skip
    rows = page_table.shape[0]
    slots, raw = call.get("topk_slots"), call.get("topk_raw")
    if slots is None:
        slots = torch.empty(rows, 512, dtype=torch.int32, device=page_table.device)
        raw = torch.empty_like(slots)
    topk_transform_paged_hip(logits, seq_lens, page_table, slots, PLANE_PAGE, raw)
    return slots, raw


class LayerBaseline(_FfnBaseline):
    def baseline(self, **call):
        """out and residual_out: what sglang runs for the layer, ``AttnFrontBaseline``'s kernels then
        ``IndexAttnFfnBaseline``'s on the rows' windows and top-k as they are."""
        _, q, _ = _attention_front(call, self._all_reduce)
        k2 = _k2_call(call, q)
        attention = _attention_out(
            k2, call["window_slots"], call["window_lens"], call["topk_slots"], call["topk_lens"]
        )
        return self._ffn(k2, attention)


class IndexLayerBaseline(_FfnBaseline):
    def baseline(self, **call):
        """out, residual_out and the top-k: ``IndexQueryAttnFrontBaseline``'s kernels (with the compressor's,
        ``CompressAttnFrontBaseline``'s, where the layer has one), sglang's decode top-k (``_select``), then
        ``IndexAttnFfnBaseline``'s kernels on it."""
        normed, q, q_quant = _attention_front(call, self._all_reduce)
        index_q, index_q_scale, weights = _index_query(call, normed, q_quant)
        if call.get("comp_weight") is not None:
            _compress(call, normed)
        slots, raw = _select(call, index_q, index_q_scale, weights)
        k2 = _k2_call(call, q)
        attention = _attention_out(k2, call["window_slots"], call["window_lens"], slots, call["topk_lens"])
        return self._ffn(k2, attention) | {"topk_slots": slots, "topk_raw": raw}


CompressIndexLayerBaseline = IndexLayerBaseline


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


# ---------------------------------------------------------------- the DSpark draft's Markov block
class _MarkovGroup:
    """SGLang's TP GroupCoordinator as the draft's Markov block reaches it on ROCm: all_gather on aiter's custom
    all-gather (RCCL where it declines the tensor), broadcast (SpecTpSync's, off at its default sites)."""

    def __init__(self, comm):
        import torch.distributed as dist

        self._comm, self._dist = comm, dist
        self.world_size, self.rank_in_group = dist.get_world_size(), dist.get_rank()

    def all_gather(self, local, dim=-1):
        size = self.world_size
        if size == 1:
            return local
        dim %= local.dim()
        out = torch.empty((size * local.shape[0], *local.shape[1:]), dtype=local.dtype, device=local.device)
        if self._comm is not None and local.is_contiguous() and self._comm.should_custom_ag(local):
            self._comm.all_gather_unreg(local, out=out, dim=0)
        else:
            self._dist.all_gather_into_tensor(out, local)
        out = out.reshape(size, *local.shape).movedim(0, dim)
        return out.reshape(*local.shape[:dim], size * local.shape[dim], *local.shape[dim + 1 :])

    def broadcast(self, values, src=0):
        self._dist.broadcast(values, src=src)
        return values


def _markov_head(call, group):
    """SGLang's DSparkV4MarkovHead as a TP4 Flash server holds it (SGLANG_DSPARK_OPT_MARKOV_W2_BF16 and _TP_SHARD,
    SGLang's defaults): its methods on the call's weights, markov_w2 this rank's rows (the shard from
    rank * shard), the step's candidates gathered by NcclVocabGather (make_vocab_gather's on ROCm)."""
    import functools
    import types

    import torch.nn.functional as F
    from sglang.srt.distributed.device_communicators.vocab_gather import NcclVocabGather
    from sglang.srt.models.deepseek_v4_dspark import DSparkV4MarkovHead, MarkovW2ShardGeometry
    from sglang.srt.models.dspark import VocabShard

    w1, w2 = call["markov_w1"], call["markov_w2"]
    width, tp = w2.shape[0], group.world_size
    head = DSparkV4MarkovHead.__new__(DSparkV4MarkovHead)
    torch.nn.Module.__init__(head)
    head.vocab_size, head.markov_rank = w1.shape
    head._is_dsv41, head._opt_markov_w2_bf16, head._opt_markov_w2_tp_shard = True, True, True
    head.markov_w1 = functools.partial(F.embedding, weight=w1)
    head.markov_w2 = types.SimpleNamespace(weight=w2)
    # the call holds this rank's rows: its shard is rows [0, width) of them
    head._tp_shard = MarkovW2ShardGeometry(
        tp_size=tp,
        org_vocab_start=0,
        org_vocab_end=width,
        num_embeddings_per_partition=width,
        num_embeddings_padded=width * tp,
    )
    head._shard_group = group
    head.vocab_shard = VocabShard(
        start=group.rank_in_group * width, width=width, gather=NcclVocabGather(group)
    )
    return head


class MarkovBlockBaseline(_GroupBaseline):
    def baseline(
        self, *, base_logits, markov_w1, markov_w2, draft_block_ids, temperatures, noise_offset, noise_key,
        tp_size, tokens=None, step_logits=None,
    ):  # fmt: skip
        """tokens, step_logits and noise_offset: SGLang's draft_markov_block with the sharded accept as its DSpark
        proposer calls it (sample_draft_block): the head (``_markov_head``), the TP group's SpecTpSync, the block's
        anchors, this rank's step logits kept; its tokens copied into ``tokens``."""
        from sglang.srt.speculative.dspark_components.dspark_draft import DraftNoise, draft_markov_block
        from sglang.srt.speculative.spec_tp_sync import SpecTpSync

        group = _MarkovGroup(self._comm)
        if group.world_size != tp_size:
            raise NotImplementedError(f"a group of {group.world_size} ranks, not {tp_size}")
        draft, logits = draft_markov_block(
            markov_head=_markov_head({"markov_w1": markov_w1, "markov_w2": markov_w2}, group),
            base_logits=base_logits,
            anchor_tokens=draft_block_ids[:, 0],
            draft_hidden=None,
            step_temperatures=temperatures,
            noise=DraftNoise(key=noise_key, offset=noise_offset),
            tp_sync=SpecTpSync(group),
            logits_out=step_logits,
            greedy_draft=False,
            sharded_accept=True,
        )
        if tokens is None:
            tokens = draft
        else:
            tokens.copy_(draft)
        return {"tokens": tokens, "step_logits": logits, "noise_offset": noise_offset}


# ---------------------------------------------------------------- a DSpark verify step's head; the Engram layers' wkv
# spec.py's ENGRAM_ONE_GEMM_ROWS at TP4: rows of both layers that one GEMM over both layers' slices takes
_ENGRAM_ONE_GEMM_ROWS = 12


class VerifyHeadBaseline(OpBaseline):
    def baseline(self, **call):
        """streams and rows: the mono spec's head of a verify step, SGLang's kernels in its order: the embedding
        (F.embedding on the whole table), EngramHasher's engram_hash_ids (MODE_VERIFY), the hash ids by layer
        (one contiguous copy), engram_gather a layer, then hc_broadcast."""
        from sglang.kernels.ops.embeddings.engram_gather import engram_gather
        from sglang.kernels.ops.embeddings.engram_hash import MODE_VERIFY, engram_hash_ids
        from sglang.kernels.ops.layernorm.mhc import hc_broadcast

        x = torch.nn.functional.embedding(call["input_ids"], call["embedding"])
        image = call["image_tokens"]
        hash_ids, _ = engram_hash_ids(
            call["input_ids"], call["positions"], mode=MODE_VERIFY, history=call["history"],
            token_map=call["token_map"], multipliers=call["multipliers"], primes=call["primes"],
            offsets=call["offsets"], pad_id=call["pad_id"], req_slots=call["req_slots"],
            block=call["rows_per_request"], image_token_id=call["image_token_id"] if image else None,
            mm_pad_shift=call["mm_pad_shift"] if image else 0,
        )  # fmt: skip
        tokens, layers, cols = hash_ids.shape
        dim = call["table0"].shape[1]
        rows = torch.empty((layers, tokens, cols, dim), dtype=torch.bfloat16, device=hash_ids.device)
        by_layer = hash_ids.transpose(0, 1).contiguous()
        for k in range(layers):
            table, start = call[f"table{k}"], call[f"row_start{k}"]
            engram_gather(
                table.data_ptr(), call[f"table{k}_scale"].data_ptr(), by_layer[k].view(-1), rows[k].view(-1, dim),
                dim, 32, row_lo=start, row_hi=start + table.shape[0],
            )  # fmt: skip
        return {"streams": hc_broadcast(x, 4), "rows": rows}


class EngramKvBaseline(_GroupBaseline):
    def baseline(self, *, x, w, w_scale, tp_size, layout="row_major", out=None):
        """out: the mono spec's _engram_kv: aiter's MXFP8 GEMM of the rows against this rank's slices (up to 12
        rows of both layers one GEMM over both layers' slices, the blocks across layers unused; else a GEMM a
        layer), SGLang's all-gather on aiter's custom all-gather, then each layer's columns in rank order."""
        from sglang.kernels.ops.gemm.mxfp8_aiter_gfx95 import aiter_mxfp8_blockscaled_linear

        layers, tokens, _ = x.shape
        n = w.shape[0] // layers
        shuffled = layout == "shuffled_16x16"
        rows = x.view(layers * tokens, -1)
        one = layers * tokens <= _ENGRAM_ONE_GEMM_ROWS
        if one:
            local = aiter_mxfp8_blockscaled_linear(rows, w, w_scale, weight_preshuffled=shuffled)
        else:
            local = torch.cat(
                [
                    aiter_mxfp8_blockscaled_linear(
                        rows[j * tokens : (j + 1) * tokens], w[j * n : (j + 1) * n],
                        w_scale[j * n // 32 : (j + 1) * n // 32], weight_preshuffled=shuffled,
                    )
                    for j in range(layers)
                ],
                1,
            )  # fmt: skip
        if tp_size > 1:
            if self._comm is None or not self._comm.should_custom_ag(local):
                raise NotImplementedError("sglang gathers the projection on RCCL here")
            gathered = torch.empty(
                (tp_size * local.shape[0], local.shape[1]), dtype=local.dtype, device=local.device
            )
            self._comm.all_gather_unreg(local, out=gathered, dim=0)
            local = gathered
        if one:
            kv = torch.diagonal(local.view(tp_size, layers, tokens, layers, n), dim1=1, dim2=3).permute(
                3, 1, 0, 2
            )
        else:
            kv = local.view(tp_size, tokens, layers, n).permute(2, 1, 0, 3)
        return {"out": kv.contiguous().view(layers, tokens, tp_size * n)}


# ---------------------------------------------------------------- a DSpark verify step's end
class TargetTailBaseline(DistOpBaseline):
    def baseline(self, **call):
        """What SGLang launches there: its hc_post and mhc_combine, aiter's rmsnorm2d, the LM head's matmul, the
        gather of the ranks' logits and their argmax, then the static epilogue's tail."""
        from aiter import rmsnorm2d_fwd

        from aklr.plugins.sglang.speculative.dspark.baseline import ShardArgmaxBaseline, VerifyTailBaseline

        head = PostCombineBaseline().baseline(**call)
        hidden = rmsnorm2d_fwd(head["combined"], call["norm_weight"], call["norm_eps"])
        shard = torch.matmul(hidden, call["lm_head_weight"].T)
        index = ShardArgmaxBaseline().baseline(shard=shard, pad=call["pad"], tp_size=call["tp_size"])["index"]
        target = index.view_as(call["candidates"])
        tail = VerifyTailBaseline().baseline(**{**call, "target_predict": target})
        return {"residual_out": head["residual_out"], "hidden": hidden, "target_predict": target, **tail}


# ---------------------------------------------------------------- the same with the draft's KV
class TargetEndBaseline(TargetTailBaseline):
    def baseline(self, **call):
        """What SGLang launches there: TargetTailBaseline's kernels, then DraftCommitBaseline's on the rows the accept
        commits."""
        from aklr.plugins.sglang.models.deepseek_v41.baseline import DraftCommitBaseline

        tail = super().baseline(**call)
        commit = {"hidden": call["captured"], "eps": call["kv_eps"], "commit_lens": tail["gated_commit_lens"]}
        return {**tail, **DraftCommitBaseline().baseline(**{**call, **commit})}


# ---------------------------------------------------------------- a DSpark draft step's end
class DraftTailBaseline(MarkovBlockBaseline):
    def baseline(self, **call):
        """What SGLang launches there: its hc_post and mhc_combine, aiter's rmsnorm2d, the LM head's matmul, the
        sampled Markov block, then the ids to verify, one concatenation."""
        from aiter import rmsnorm2d_fwd

        head = PostCombineBaseline().baseline(**call)
        hidden = rmsnorm2d_fwd(head["combined"], call["norm_weight"], call["norm_eps"])
        ids = call["draft_block_ids"]
        shard = torch.matmul(hidden, call["lm_head_weight"].T).view(
            ids.shape[0], -1, call["markov_w2"].shape[0]
        )
        taken = ("markov_w1", "markov_w2", "temperatures", "noise_offset", "noise_key", "tp_size")
        block = super().baseline(
            base_logits=shard,
            draft_block_ids=ids,
            step_logits=call.get("step_logits"),
            **{k: call[k] for k in taken},
        )
        block_ids = torch.cat([ids[:, :1], block["tokens"]], 1)
        return {**head, "hidden": hidden, "block_ids": block_ids, **block}


# ---------------------------------------------------------------- a DSpark verify step's start
class VerifyStartBaseline(EngramKvBaseline):
    def baseline(self, *, w, w_scale, tp_size, layout="row_major", **call):
        """What SGLang launches there: its metadata's kernels, the embedding, the hash and the gathers of the tables'
        rows, the group's sum of those, then the Engram layers' projections and their all-gather."""
        from aklr.plugins.sglang.models.deepseek_v41.baseline import VerifyMetadataBaseline

        meta = VerifyMetadataBaseline().baseline(**call)
        head = VerifyHeadBaseline().baseline(**{**call, "req_slots": call["req_pool_indices"]})
        rows = self._all_reduce(head["rows"])
        kv = super().baseline(x=rows.flatten(2), w=w, w_scale=w_scale, tp_size=tp_size, layout=layout)
        # row_values, row_slots and sparse_indices stay unpacked so the timed path takes no extra stack/pad launch.
        return {**meta, "streams": head["streams"], **kv}
