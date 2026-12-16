# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A DeepSeek-V4.1-Flash decoder layer that does not index, on one rank of the TP group, as vLLM's mono decode runs it
(``DSV41MonoLayer.forward``, ``models/deepseek_v41/amd/mono/runner.py``) on a step of one token tile: the previous
layer's owed mHC post folded in, the attention seam and front, the row's KV record written, the sparse attention over
its window and its top-k compressed rows, wo_a, wo_b and the group's sum, the FFN seam, the MoE and the group's last
sum.

It has ``ranks="tp_size"``: every rank of the group calls it once a layer, on its own inputs, and its sums run over
the group in rank order. vLLM's tensors are its own: the stream as the runner takes it, the window as vLLM's SWA
indices, and a compressed layer's top-k as vLLM's local indices into the request's compressed blocks
(``comp_block_table``), of which a row reads the first ``min((position + 1) // ratio, 512)``."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    Deepseekv4Fp8KvCacheDistribution,
    DType,
    FiniteDistribution,
    GateUpInterleavedScales,
    GateUpInterleavedWeight,
    IntRangeDistribution,
    LecunNormalDistribution,
    LogUniformDistribution,
    Preshuffle,
    SqnrBound,
    StridedPages,
    ToleranceBound,
    tolerance,
)
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    LayoutFact,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    attr,
    axis,
    derived_axis,
)
from aklr.plugins.vllm.models.deepseek_v41.mono_layer.baseline import MonoLayerBaseline
from aklr.plugins.vllm.models.deepseek_v41.mono_layer.reference import (
    HC,
    HIDDEN,
    MAX_ROWS,
    MOE_INTER,
    Q_RANK,
    RECORD,
    SHARD_ROWS,
    TOPK,
    MonoLayerReference,
)

__all__ = ["CONTRACTS", "DEEPSEEK_V41_MONO_LAYER"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FP8 = DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,))
_FP4 = DTypeSpec(any_of=(DType.FLOAT4_E2M1,))
_FP32 = DTypeSpec(any_of=(DType.FLOAT32,))
_U8 = DTypeSpec(any_of=(DType.UINT8,))
_I32 = DTypeSpec(any_of=(DType.INT32,))
_I64 = DTypeSpec(any_of=(DType.INT64,))
_FINITE = FiniteDistribution()
# an E8M0 code of a 32 x 32 block scale, around 2^0 as the checkpoint's are
_E8M0 = IntRangeDistribution(lo=120, hi=127)
# the widest rotary table, and the most slots a pool holds, in a call's contract
_MAX_POSITIONS = 2**21
_MAX_PAGES = 2**24
_EXACT = ToleranceBound(absolute_tolerance=0, relative_tolerance=0)


def _tensor(description, shape, dtype, distribution=_FINITE, *, weight=False, **kwargs):
    return TensorSpec(
        description=description,
        shape=shape,
        dtype=dtype,
        distribution=distribution,
        lifetime="weight" if weight else "per_call",
        **kwargs,
    )


def _step(description, shape, dtype, distribution=_FINITE, **kwargs):
    """A per-call input every rank of the group passes alike (the stream, the step's metadata)."""
    return _tensor(description, shape, dtype, distribution, shared=True, **kwargs)


def _weight(description, shape, dtype, distribution=_FINITE, *, shared=False):
    """A weight; ``shared``: replicated over the TP group, every rank's the same."""
    return _tensor(description, shape, dtype, distribution, weight=True, shared=shared)


def _mxfp8_linear(name, what, rows, cols, row_blocks, col_blocks, *, shared=False):
    """An MXFP8 linear's e4m3 weight [rows, cols] and the E8M0 codes of its 32 x 32 block scales."""
    return {
        name: _weight(
            f"{what}'s weight.", (rows, cols), _FP8, LecunNormalDistribution(fan_in=cols), shared=shared
        ),
        f"{name}_scale": _weight(
            f"{what}'s E8M0 scale code per 32 x 32 block.",
            (row_blocks, col_blocks),
            _U8,
            _E8M0,
            shared=shared,
        ),
    }


def _seam_weights(prefix, what, norm):
    return {
        f"{prefix}hc_fn": _weight(
            f"The {what} seam's mix projection: pre 4 | post 4 | comb 16 rows over the four streams' columns.",
            (HC * (HC + 2), HC * HIDDEN),
            _FP32,
            LecunNormalDistribution(fan_in=HC * HIDDEN),
            shared=True,
        ),
        f"{prefix}hc_scale": _weight(
            f"The {what} seam's mixes' scales: pre, post, comb.",
            (3,),
            _FP32,
            LogUniformDistribution(log2_lo="-1", log2_hi="1"),
            shared=True,
        ),
        f"{prefix}hc_base": _weight(
            f"The {what} seam's mixes' biases.", (HC * (HC + 2),), _FP32, shared=True
        ),
        f"{prefix}norm_weight": _weight(f"{norm}'s weight.", (HIDDEN,), _BF16, shared=True),
    }


def _layout_facts(value):
    return (LayoutFact(location="arg", name="layout", expected_value=value),)


def _mix(description, shape, log2_lo, log2_hi):
    return _step(description, shape, _FP32, LogUniformDistribution(log2_lo=log2_lo, log2_hi=log2_hi))


def _pool(description, pages, page, **kwargs):
    return _tensor(description, (pages, page, 1, RECORD), _U8, Deepseekv4Fp8KvCacheDistribution(), **kwargs)


def _flag(description):
    return ScalarSpec(description=description, dtype=DType.BOOL, values=(False, True), default=False)


# the hand-offs between two layers' launches: the MoE's last sum, and a sharded FFN seam's residual
_HANDOFF = {
    "x_partial": _flag(
        "Whether x is this rank's partial of the previous layer's MoE output, as a call with out_partial leaves it: "
        "the value folded in is the group's x summed in rank order in f32, rounded to bf16. Read where a post is owed "
        "(fold)."
    ),
    "out_partial": _flag(
        "Whether out is this rank's partial of the MoE's output (its routed experts' share of their intermediate "
        "and its shared expert's, summed to bf16), for the next layer's call to fold in as x_partial; else the "
        "group's sum."
    ),
    "shard_in": _flag(
        "Whether the residual's columns outside this rank's slice (hidden / tp_size of them from rank * hidden / "
        "tp_size) are unread, each slice its owner's, as the call before left them with shard_out. Taken with "
        f"x_partial on a call of at most {SHARD_ROWS} rows; else the residual is read whole."
    ),
    "shard_out": _flag(
        "Whether residual_out's columns outside this rank's slice are left unwritten, for the next layer's call to "
        f"take with shard_in. Taken with out_partial on a call of at most {SHARD_ROWS} rows; else residual_out is "
        "written whole."
    ),
}
_STREAM_OUT_BOUND = ((None, tolerance(DType.BFLOAT16)),)
_POOLS = {"swa_cache": StridedPages(), "comp_cache": StridedPages()}
_MOE_SHUFFLED = {
    **_POOLS,
    "w13": GateUpInterleavedWeight(gate_up=True),
    "w13_scale": GateUpInterleavedScales(gate_up=True),
    "w2": GateUpInterleavedWeight(gate_up=False),
    "w2_scale": GateUpInterleavedScales(gate_up=False),
}

DEEPSEEK_V41_MONO_LAYER = OpContract(
    contract_id="deepseek_v41_mono_layer@1.0",
    description=(
        "A DeepSeek-V4.1-Flash decoder layer that does not index, on one rank of the TP group, in one launch, as "
        "vLLM's mono decode runs it on a step of at most 16 rows. With a post owed (fold), each stream k of the "
        "residual first takes ((post_k x + comb_0k r_0) + comb_1k r_1) + comb_2k r_2 + comb_3k r_3 in f32, rounded to "
        "bf16. The attention seam: the mixes are hc_fn times the four streams' columns over their RMS (sum of squares "
        "/ (4 hidden) + 1e-20); pre = sigmoid(mix hc_scale[0] + hc_base) + 1e-6, post = 2 sigmoid(mix hc_scale[1] + "
        "hc_base), comb = 20 Sinkhorn rounds (eps 1e-6) of softmax(mix hc_scale[2] + hc_base); the layer input is the "
        "streams weighted by the call's pre, each product rounded, then RMSNorm (eps 1e-20) by norm_weight to bf16; "
        "wqkv_a's input is the MXFP8 of bf16(bf16(layer input) norm_weight) without the RMSNorm's rstd, which q_norm "
        "and kv_norm cancel. The front: wqkv_a's q_a and latent rounded to bf16, q = q_norm(q_a) to bf16 in MXFP8 "
        "through wq_b to bf16, its rope dims 448.. turned GPT-J style at the row's position; kv = kv_norm(latent), "
        "its rope dims turned, written at the row's slot of swa_cache as a V4 record: the nope dims E4M3 at a "
        "64-block's scale 2^ceil(log2(max(amax, 1e-4) / 448)), the rope dims bf16. Each row's keys: with ratio > 0 "
        "its first min((position + 1) // ratio, 512) top-k indices, each local index i >= 0 the record "
        "comp_block_table[token_to_req, i // comp_page] * comp_page + i % comp_page of comp_cache, then its "
        "window_lens window slots (>= 0) of swa_cache. Each head attends them (scores q . k / sqrt(512), the head's "
        "sink in the softmax's denominator), its output's rope dims turned back; each group's eight heads' outputs "
        "(bf16, then MXFP8) through wo_a in MXFP8 through wo_b, summed over the group in rank order to bf16: the "
        "attention's output. The FFN seam folds it into the streams by the attention seam's post and comb and mixes "
        "them by ffn_hc_fn as the attention seam does, the layer input weighted by its pre, then RMSNorm by "
        "ffn_norm_weight. The MoE on it: router logits in f32, sqrt(softplus) scores, the topk experts by score plus "
        "correction_bias, weights the renormalized scores times 1.5; each expert down(silu(min(gate, 10)) * "
        "clamp(up, -10, 10)) on its MXFP4 weights and MXFP8 activations, the shared expert the same on its MXFP8 "
        "weights at weight 1, the routed and shared outputs summed over the group in rank order (out). The outputs "
        "are the FFN seam's streams (residual_out) and mixes (post_out, comb_out, pre_out), which the next layer "
        "folds out with. A call with out_partial leaves out as this rank's partial for the next layer's call to sum "
        "(x_partial), in place of the group's last sum, and with shard_out its FFN seam by this rank's columns, which "
        "the next call's attention seam takes with shard_in. With capture, the call also writes aux: each row's mean "
        "over the streams its attention seam reads, the hidden state the DSpark draft takes of the layer's input."
    ),
    op_type="mono_layer",
    axes={
        "n_tokens": axis(
            "Rows in this call: the step's tokens, one token tile at most.", 1, MAX_ROWS, is_var=True
        ),
        "n_heads": axis("Attention heads on this rank.", 16, 32, multiple_of=16),
        "q_rows": derived_axis("wq_b's rows: each head's 512 values.", "n_heads * 512"),
        "q_blocks": derived_axis("32-blocks of wq_b's rows.", "n_heads * 16"),
        "o_groups": derived_axis("wo_a's groups on this rank: 8 heads each.", "n_heads // 8"),
        "o_rows": derived_axis("wo_a's rows on this rank: 1024 a group.", "o_groups * 1024"),
        "o_blocks": derived_axis("32-blocks of wo_a's rows.", "o_groups * 32"),
        "n_positions": axis("Rows of the rotary table.", 1, _MAX_POSITIONS, is_var=True, any_size=True),
        "n_swa_pages": axis("Pages of the SWA cache.", 1, _MAX_PAGES, is_var=True, any_size=True),
        "swa_page": axis("Records a SWA page.", 1, 2**12, is_var=True, any_size=True),
        "swa_width": axis(
            "vLLM's SWA indices a row: the window, plus the block's keys for the DSpark draft.", 128, 256
        ),
        "n_comp_pages": axis("Pages of the compressed cache.", 1, _MAX_PAGES, is_var=True, any_size=True),
        "comp_page": axis("Records a compressed page.", 1, 2**12, is_var=True, any_size=True),
        "n_requests": axis("Rows of the compressed block table.", 1, MAX_ROWS, is_var=True, any_size=True),
        "n_table_blocks": axis(
            "Compressed blocks a request's table row holds.", 1, 2**16, is_var=True, any_size=True
        ),
        "n_routed": axis("Routed experts: the router's rows.", 8, 384, multiple_of=8),
        "inter_dim": axis(
            f"A routed expert's intermediate width on this rank, {MOE_INTER} / tp_size padded to 128: the rows of w13's "
            "halves and the columns of w2 past that real width are the loader's zero padding, unread.",
            128,
            2048,
            multiple_of=128,
        ),
        "inter_blocks": derived_axis("32-groups of a routed expert's intermediate.", "inter_dim // 32"),
        "gate_up_rows": derived_axis("w13's rows an expert: gate, then up.", "2 * inter_dim"),
        "shared_dim": axis("The shared expert's intermediate width on this rank.", 32, 2304, multiple_of=32),
        "shared_rows": derived_axis("The shared gate_up's rows: gate, then up.", "2 * shared_dim"),
        "shared_blocks": derived_axis("32-blocks of the shared gate_up's rows.", "shared_dim // 16"),
        "shared_dim_blocks": derived_axis("32-blocks of the shared intermediate.", "shared_dim // 32"),
    },
    attrs={
        "compressed": attr(
            "Whether comp_cache is passed: the layer reads top-k compressed rows, not the window alone.",
            True,
            False,
            default=True,
        ),
        "ratio": attr(
            "The layer's compress ratio: 1 or 2 where it is compressed, else 0.",
            2,
            1,
            0,
            default=2,
            param_name="ratio",
        ),
        "fold": attr(
            "Whether a post is owed: the previous layer's MoE output x folded into the residual by post and comb; "
            "without one (the first layer, after an Engram write) the residual arrives settled and x, post and comb "
            "are unread.",
            True,
            False,
            default=True,
            param_name="fold",
        ),
        "topk": attr("Routed experts a token.", 6, 3, default=6, param_name="topk"),
        "tp_size": attr("Ranks of the TP group.", 4, default=4, param_name="tp_size"),
        "capture": attr(
            "Whether the call also writes aux: the streams its attention seam reads captured as one hidden state, as "
            "the DSpark draft takes a target layer's input.",
            False,
            True,
            default=False,
            param_name="capture",
        ),
    },
    constraints=(
        "compressed == (ratio > 0)",
        "n_heads * tp_size == 64",
        "topk <= n_routed",
        f"inter_dim == ceil_div({MOE_INTER} // tp_size, 128) * 128",
        f"shared_dim * tp_size == {MOE_INTER}",
    ),
    inputs={
        "x": _step(
            "The previous layer's MoE output, the owed post's sublayer output (read when fold).",
            ("n_tokens", HIDDEN),
            _BF16,
        ),
        "residual": _step(
            "The residual's four streams, the owed post not yet folded in.", ("n_tokens", HC, HIDDEN), _BF16
        ),
        "post": _mix(
            "The owed post's mix of x into each stream (read when fold).", ("n_tokens", HC, 1), "-2", "1"
        ),
        "comb": _mix(
            "The owed post's mix of stream j into stream k at [j, k] (read when fold).",
            ("n_tokens", HC, HC),
            "-4",
            "0",
        ),
        "pre": _mix(
            "The previous sublayer's pre: each stream's weight in the layer input.",
            ("n_tokens", HC),
            "-3",
            "0",
        ),
        "positions": _step(
            "Each row's position.", ("n_tokens",), _I64, IntRangeDistribution(lo=0, hi="n_positions - 1")
        ),
        "slots": _step(
            "Each row's SWA cache slot (vLLM's slot_mapping); -1: a pad row, which writes nothing.",
            ("n_tokens",),
            _I64,
            IntRangeDistribution(lo=0, hi="n_swa_pages * swa_page - 1", distinct=True),
        ),
        "swa_cache": _pool(
            f"This layer's SWA cache: pages of swa_page V4 records, a page's bytes its records' data ({RECORD - 8} B: "
            "448 E4M3 nope values and 64 bf16 rope values) then each record's 8 B (7 E8M0 codes, a code a 64-value "
            "block of the nope values, and a pad byte).",
            "n_swa_pages",
            "swa_page",
            mutable=True,
            # the reference's check decodes the records the rows wrote and compares their values
            error_bounds=_EXACT,
            # vLLM's: both pools view the blocks of one buffer, the compressed group's other blocks than the SWA
            # group's, which the rows' slots are in
            same_buffer_as=("comp_cache",),
        ),
        "window_slots": _step(
            "Each row's SWA indices: the window's slots it attends; -1: none.",
            ("n_tokens", "swa_width"),
            _I32,
            IntRangeDistribution(lo=-1, hi="n_swa_pages * swa_page - 1"),
        ),
        "window_lens": _step(
            "The window slots each row attends.",
            ("n_tokens",),
            _I32,
            IntRangeDistribution(lo=0, hi="swa_width"),
        ),
        "token_to_req": _step(
            "Each row's request: its row of comp_block_table.",
            ("n_tokens",),
            _I32,
            IntRangeDistribution(lo=0, hi="n_requests - 1"),
        ),
        "topk_indices": _step(
            f"Each row's top-{TOPK} compressed rows, local to its request's compressed blocks; -1: none. Unread where "
            "the layer is not compressed.",
            ("n_tokens", TOPK),
            _I32,
            (
                ("compressed", IntRangeDistribution(lo=-1, hi="n_table_blocks * comp_page - 1")),
                (None, IntRangeDistribution(lo=-1, hi=-1)),
            ),
        ),
        "comp_cache": _pool(
            "This layer's compressed cache, as swa_cache's.",
            "n_comp_pages",
            "comp_page",
            present_when="compressed",
        ),
        "aux": _step(
            "Written in place with capture (else untouched): each row's mean over the four streams the attention seam "
            "reads (the owed post folded in), the f32 sum of their bf16 values in stream order times 1/4, to bf16; "
            "with shard_in, this rank's columns alone.",
            ("n_tokens", HIDDEN),
            _BF16,
            mutable=True,
            error_bounds=_STREAM_OUT_BOUND,
        ),
        "comp_block_table": _step(
            "Each request's compressed blocks: the pages of comp_cache. Unread where the layer is not compressed.",
            ("n_requests", "n_table_blocks"),
            _I32,
            (
                ("compressed", IntRangeDistribution(lo=0, hi="n_comp_pages - 1")),
                (None, IntRangeDistribution(lo=0, hi=0)),
            ),
        ),
        **_seam_weights("", "attention", "input_layernorm"),
        **_mxfp8_linear(
            "wqkv",
            "wqkv_a (wq_a, then wkv_a)",
            Q_RANK + 512,
            HIDDEN,
            (Q_RANK + 512) // 32,
            HIDDEN // 32,
            shared=True,
        ),
        "q_norm_weight": _weight("q_norm's weight.", (Q_RANK,), _BF16, shared=True),
        "kv_norm_weight": _weight("kv_norm's weight.", (512,), _BF16, shared=True),
        **_mxfp8_linear("wqb", "wq_b", "q_rows", Q_RANK, "q_blocks", Q_RANK // 32),
        "cos_sin": _weight(
            "Per position, the 32 rotary cosines then the sines.", ("n_positions", 64), _FP32, shared=True
        ),
        "sink": _weight("Each head's attention sink on this rank.", ("n_heads",), _FP32),
        **_mxfp8_linear(
            "woa", "wo_a (a group's eight heads' outputs to its 1024 rows)", "o_rows", 4096, "o_blocks", 128
        ),
        **_mxfp8_linear("wob", "wo_b", HIDDEN, "o_rows", HIDDEN // 32, "o_blocks"),
        **_seam_weights("ffn_", "FFN", "post_attention_layernorm"),
        "router_weight": _weight(
            "The router's projection.",
            ("n_routed", HIDDEN),
            _BF16,
            LecunNormalDistribution(fan_in=HIDDEN),
            shared=True,
        ),
        "correction_bias": _weight(
            "Added to the scores to pick experts; never weighs them.", ("n_routed",), _FP32, shared=True
        ),
        "w13": _weight(
            "Each routed expert's gate rows, then its up rows, MXFP4.",
            ("n_routed", "gate_up_rows", HIDDEN),
            _FP4,
        ),
        "w13_scale": _weight(
            "w13's E8M0 code per 32-group.", ("n_routed", "gate_up_rows", HIDDEN // 32), _U8, _E8M0
        ),
        "w2": _weight(
            "Each routed expert's down projection, MXFP4.", ("n_routed", HIDDEN, "inter_dim"), _FP4
        ),
        "w2_scale": _weight("w2's E8M0 code per 32-group.", ("n_routed", HIDDEN, "inter_blocks"), _U8, _E8M0),
        **_mxfp8_linear(
            "shared_gate_up",
            "the shared expert's gate_up (gate rows, then up rows)",
            "shared_rows",
            HIDDEN,
            "shared_blocks",
            HIDDEN // 32,
        ),
        **_mxfp8_linear(
            "shared_down", "the shared expert's down", HIDDEN, "shared_dim", HIDDEN // 32, "shared_dim_blocks"
        ),
        **_HANDOFF,
    },
    outputs={
        "out": TensorSpec(
            description=(
                "The MoE's output, summed over the group (this rank's partial with out_partial): the next layer's "
                "owed post's sublayer output."
            ),
            shape=("n_tokens", HIDDEN),
            dtype=_BF16,
            # the routed experts in MXFP4 summed in the kernel's order, on the whole layer's rounding; a near-tie
            # route moves an expert. Without a post owed (independent streams) vLLM's own runner is 21-25 dB from
            # the reference on some draws
            error_bounds=SqnrBound(min_sqnr_db=20.0),
        ),
        "residual_out": TensorSpec(
            description=(
                "The four streams with the attention's output folded in by the attention seam's post and comb (this "
                "rank's columns alone with shard_out)."
            ),
            shape=("n_tokens", HC, HIDDEN),
            dtype=_BF16,
            # the attention's output (its p in bf16, its sums in other orders) folded in: a value that cancels takes
            # its error relative to the attention's, not to its own
            error_bounds=SqnrBound(min_sqnr_db=35.0),
        ),
        # the mixes of streams with the attention's output folded in: one a bf16 step off moves them by about as much
        "post_out": TensorSpec(
            description="The FFN sublayer's post: 2 sigmoid(mix), its output's weight in each stream.",
            shape=("n_tokens", HC, 1),
            dtype=_FP32,
            error_bounds=_STREAM_OUT_BOUND,
        ),
        "comb_out": TensorSpec(
            description="The FFN sublayer's comb: the Sinkhorn-normalized stream mix.",
            shape=("n_tokens", HC, HC),
            dtype=_FP32,
            error_bounds=_STREAM_OUT_BOUND,
        ),
        "pre_out": TensorSpec(
            description="The FFN sublayer's pre: sigmoid(mix) + 1e-6, each stream's weight in its input.",
            shape=("n_tokens", HC),
            dtype=_FP32,
            error_bounds=_STREAM_OUT_BOUND,
        ),
    },
    # row_major, or vLLM's (moe_shuffled): the dense linears row-major, the routed experts in aiter's gate-up
    # interleaved shuffle, as its MXFP4 MoE keeps them (w13's gate and up tiles alternating; w2 and its scales
    # shuffled as one block), and the pools' pages a block apart in vLLM's KV buffer, which holds every KV cache
    # group's pages of a block (StridedPages); or moe_shuffled's with wqkv, wq_b and wo_b in aiter's (16, 16)
    # preshuffle (preshuffled), the copies vLLM's MXFP8 linears keep for aiter's GEMMs (their scales as they are);
    # the route names the variant (``layout``)
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=_layout_facts("row_major")),
            "moe_shuffled": LayoutVariant(layouts=_MOE_SHUFFLED, detect_facts=_layout_facts("moe_shuffled")),
            "preshuffled": LayoutVariant(
                layouts={**_MOE_SHUFFLED, **{n: Preshuffle(tile=(16, 16)) for n in ("wqkv", "wqb", "wob")}},
                detect_facts=_layout_facts("preshuffled"),
            ),
        }
    ),
    # Bounded, not bitwise: the experts' and the group's sums are in the kernel's order.
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    ranks="tp_size",
    reference=MonoLayerReference(),
    baseline=MonoLayerBaseline(),
)

CONTRACTS = (DEEPSEEK_V41_MONO_LAYER,)
