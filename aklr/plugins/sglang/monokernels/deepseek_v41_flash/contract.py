# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1-Flash's launches on one rank of the TP group, one contract per kind:

- ``deepseek_v41_flash_layer``: a decoder layer that does not index (a window-only one, or one reading an index source's
  top-k) as one launch: the previous layer's owed mHC post, the attention seam and front, the window's KV record of
  each row, the sparse attention, wo_a, wo_b and the group's sum, the FFN seam, the MoE and the group's last sum.
- ``deepseek_v41_flash_index_layer``: an index source without a compressor as one launch: deepseek_v41_flash_layer, its index
  query computed, every column its rows see scored and their top-512 selected between its attention front and its
  attention; ``deepseek_v41_flash_compress_index_layer`` a KV source's, its compressor (ratio 2 or 1) in it too.
- The same layer in two launches, where one does not serve (a token-parallel step, a step of several requests):
  ``deepseek_v41_flash_attn_front``, K1 of a layer that does not index, which writes the key table K2 reads;
  ``deepseek_v41_flash_index_query_attn_front``, K1 of an index source, which writes its normed input, qr and index query
  instead; ``deepseek_v41_flash_compress_attn_front`` also its compressor's writes. ``deepseek_v41_flash_attn_ffn`` is K2 on K1's
  key table; ``deepseek_v41_flash_index_attn_ffn`` builds the key table from the top-k SGLang's top-k selected after K1 of
  the scores ``deepseek_v41_flash_index_logits`` wrote by the step's walk plan (``deepseek_v41_flash_index_walk_plan``).
- ``deepseek_v41_flash_post_combine``, ``deepseek_v41_flash_post_gate``: a layer's owed mHC
  post fused into the launch that reads its streams next (the head's combine, the DSpark draft's last norm, the next
  layer's Engram gate).
- ``deepseek_v41_flash_verify_head``, ``deepseek_v41_flash_engram_kv``, ``deepseek_v41_flash_verify_start``: a DSpark
  verify step's broadcast embeddings and Engram table gathers, the Engram layers' wkv projections over the TP group,
  and a one-request verify graph's metadata, embeddings and Engram projections together in one launch.
- ``deepseek_v41_flash_target_tail``: a one-request DSpark verify graph's owed post, combine, final norm, LM head
  argmax over the TP group and verify tail in one launch.
- ``deepseek_v41_flash_target_end``: the same and the rows' committed KV into the draft stages' SWA caches
  (``deepseek_v41_draft_commit``), in that one launch.
- ``deepseek_v41_flash_markov_block``, ``deepseek_v41_flash_draft_tail``: a sampled DSpark draft's Markov block over
  the TP group, and a captured draft graph's owed post, combine, final norm, base logits, Markov block and verify ids
  in one launch.

The layer contracts have ``ranks="tp_size"``: every rank of the group calls them once a layer, on its own inputs,
and their sums run over the group in rank order. A token-parallel call (12 rows or more, a multiple of the TP size)
takes and writes the stream's rows this rank owns alone (``n_rows``: rows ``rank * n_rows`` on); the rest of a call's
tensors hold every row. A layer's MoE output may pass to the next layer's call as each rank's partial
(``out_partial``, then ``x_partial``), which that call sums as it folds it in, and the residual between two fused
layers as each rank's own columns (``shard_out``, then ``shard_in``).
"""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    Deepseekv4Fp8KvCacheDistribution,
    Deepseekv4KvPages,
    Deepseekv41KeyLensDistribution,
    Deepseekv41KeyTableDistribution,
    Deepseekv41WalkPlanDistribution,
    DrawnIntRangeDistribution,
    DType,
    FiniteDistribution,
    GateUpInterleavedScales,
    GateUpInterleavedWeight,
    IntRangeDistribution,
    LecunNormalDistribution,
    LogUniformDistribution,
    NonnegativeWithZerosDistribution,
    PaddedDistinctIntDistribution,
    Preshuffle,
    RequestBlockIndicesDistribution,
    RequestBlockPositionsDistribution,
    SqnrBound,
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
    ShapeByAttrSpec,
    TensorSpec,
    attr,
    axis,
    derived_axis,
)
from aklr.plugins.sglang.models.deepseek_v41.contract import (
    DEEPSEEK_V41_DRAFT_COMMIT,
    DEEPSEEK_V41_VERIFY_METADATA,
)
from aklr.plugins.sglang.monokernels.deepseek_v41_flash.baseline import (
    AttnFfnBaseline,
    AttnFrontBaseline,
    CompressAttnFrontBaseline,
    CompressIndexLayerBaseline,
    DraftTailBaseline,
    EngramKvBaseline,
    IndexAttnFfnBaseline,
    IndexLayerBaseline,
    IndexLogitsBaseline,
    IndexQueryAttnFrontBaseline,
    IndexWalkPlanBaseline,
    LayerBaseline,
    MarkovBlockBaseline,
    PostCombineBaseline,
    PostGateBaseline,
    TargetEndBaseline,
    TargetTailBaseline,
    VerifyHeadBaseline,
    VerifyStartBaseline,
)
from aklr.plugins.sglang.monokernels.deepseek_v41_flash.reference import (
    ENGRAM_BLOCK,
    ENGRAM_COLS,
    ENGRAM_DIM,
    ENGRAM_HEADS,
    ENGRAM_K,
    ENGRAM_LAYERS,
    ENGRAM_N,
    ENGRAM_NGRAM,
    HC,
    HIDDEN,
    INDEX_DIM,
    INDEX_HEADS,
    KEYS,
    MOE_INTER,
    PLAN_CTAS,
    Q_RANK,
    RECORD,
    TOPK,
    AttnFfnReference,
    AttnFrontReference,
    CompressAttnFrontReference,
    CompressIndexLayerReference,
    DraftTailReference,
    EngramKvReference,
    IndexAttnFfnReference,
    IndexLayerReference,
    IndexLogitsReference,
    IndexQueryAttnFrontReference,
    IndexWalkPlanReference,
    LayerReference,
    MarkovBlockReference,
    PostCombineReference,
    PostGateReference,
    TargetEndReference,
    TargetTailReference,
    VerifyHeadReference,
    VerifyStartReference,
)
from aklr.plugins.sglang.speculative.dspark.contract import (
    DSPARK_SHARD_ARGMAX,
    DSPARK_VERIFY_TAIL,
)

__all__ = [
    "CONTRACTS",
    "DEEPSEEK_V41_FLASH_ATTN_FFN",
    "DEEPSEEK_V41_FLASH_ATTN_FRONT",
    "DEEPSEEK_V41_FLASH_COMPRESS_ATTN_FRONT",
    "DEEPSEEK_V41_FLASH_COMPRESS_INDEX_LAYER",
    "DEEPSEEK_V41_FLASH_DRAFT_TAIL",
    "DEEPSEEK_V41_FLASH_ENGRAM_KV",
    "DEEPSEEK_V41_FLASH_INDEX_ATTN_FFN",
    "DEEPSEEK_V41_FLASH_INDEX_LAYER",
    "DEEPSEEK_V41_FLASH_INDEX_LOGITS",
    "DEEPSEEK_V41_FLASH_INDEX_QUERY_ATTN_FRONT",
    "DEEPSEEK_V41_FLASH_INDEX_WALK_PLAN",
    "DEEPSEEK_V41_FLASH_LAYER",
    "DEEPSEEK_V41_FLASH_MARKOV_BLOCK",
    "DEEPSEEK_V41_FLASH_POST_COMBINE",
    "DEEPSEEK_V41_FLASH_POST_GATE",
    "DEEPSEEK_V41_FLASH_TARGET_END",
    "DEEPSEEK_V41_FLASH_TARGET_TAIL",
    "DEEPSEEK_V41_FLASH_VERIFY_HEAD",
    "DEEPSEEK_V41_FLASH_VERIFY_START",
]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FP8 = DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,))
_FP4 = DTypeSpec(any_of=(DType.FLOAT4_E2M1,))
_FP32 = DTypeSpec(any_of=(DType.FLOAT32,))
_U8 = DTypeSpec(any_of=(DType.UINT8,))
_I8 = DTypeSpec(any_of=(DType.INT8,))
_I32 = DTypeSpec(any_of=(DType.INT32,))
_I64 = DTypeSpec(any_of=(DType.INT64,))
# SGLang's SWA slots and raw KV slots (raw_out_loc), int32 from its V4 decode metadata, or int64
_SWA_SLOT = DTypeSpec(any_of=(DType.INT32, DType.INT64))
_RAW_SLOT = DTypeSpec(any_of=(DType.INT32, DType.INT64))
_FINITE = FiniteDistribution()
# an E8M0 scale code: any finite one (255 is NaN); drawn around 2^0, as the checkpoint's are
_E8M0 = DrawnIntRangeDistribution(lo=0, hi=254, draw_lo=120, draw_hi=127)
# the rows of a call at most: 8 DSpark requests of 6 tokens
MAX_ROWS = 48
# the widest rotary table, and the most slots a pool or an index plane holds, in a call's contract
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


def _layout_facts(value):
    return (LayoutFact(location="arg", name="layout", expected_value=value),)


# aiter's MoE layouts, which SGLang's MXFP4 MoE keeps its routed experts in whatever the rest's
_MOE_LAYOUTS = {
    "w13": GateUpInterleavedWeight(gate_up=True),
    "w13_scale": GateUpInterleavedScales(gate_up=True),
    "w2": GateUpInterleavedWeight(gate_up=False),
    "w2_scale": GateUpInterleavedScales(gate_up=False),
}


def _layout_variants(shuffled, pools, moe=False):
    """row_major; padded_pages: SGLang's V4 pools, each page sliced out of a row padded to 576 bytes; and
    shuffled_16x16: those, and SGLang's MXFP8 linears in aiter's (16, 16) preshuffle
    (SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE). With ``moe``, both of the latter keep the routed experts in aiter's
    gate-up interleaved shuffle."""
    pages = {**dict.fromkeys(pools, Deepseekv4KvPages()), **(_MOE_LAYOUTS if moe else {})}
    return LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=_layout_facts("row_major")),
            "padded_pages": LayoutVariant(layouts=pages, detect_facts=_layout_facts("padded_pages")),
            "shuffled_16x16": LayoutVariant(
                layouts={**dict.fromkeys(shuffled, Preshuffle(tile=(16, 16))), **pages},
                detect_facts=_layout_facts("shuffled_16x16"),
            ),
        }
    )


_TP_SIZE = attr("Ranks of the TP group.", 4, default=4, param_name="tp_size")
_TOKEN_PARALLEL = attr(
    "Whether the call is token parallel: each rank's seam, norms and qkv on the rows it owns, the stream's rows "
    "past them neither read nor written.",
    False,
    True,
    default=False,
    param_name="token_parallel",
)
_FOLD = attr(
    "Whether a post is owed: the previous layer's MoE output x folded into the residual by post and comb; "
    "without one (the first layer, after an Engram write) the residual arrives settled and x, post and comb "
    "are unread.",
    True,
    False,
    default=True,
    param_name="fold",
)

_X_PARTIAL = ScalarSpec(
    description=(
        "Whether x is this rank's partial of the previous layer's MoE output, as a call with out_partial leaves "
        "it: the value folded in is the group's x summed in rank order in f32, rounded to bf16. Read where a post is "
        "owed (fold) on a call that is not token parallel, whose x is the sum."
    ),
    dtype=DType.BOOL,
    values=(False, True),
    default=False,
)
_OUT_PARTIAL = ScalarSpec(
    description=(
        "Whether out is this rank's partial of the MoE's output (over its share of every expert's intermediate, "
        "before the group's sum), for the next layer's call to fold in as x_partial. On a call that is not token "
        "parallel, whose out is the sum."
    ),
    dtype=DType.BOOL,
    values=(False, True),
    default=False,
)
# the column slices a sharded seam takes: a rank's hidden / tp_size columns, on steps of one token tile
SHARD_ROWS = 16
_SHARD_IN = ScalarSpec(
    description=(
        "Whether the residual's columns outside this rank's slice (hidden / tp_size of them from rank * hidden / "
        "tp_size) are unread, each slice its owner's, as the call before left them with shard_out. Taken with "
        f"x_partial on a call of at most {SHARD_ROWS} rows (tp_size > 1); else the residual is read whole."
    ),
    dtype=DType.BOOL,
    values=(False, True),
    default=False,
)
_SHARD_OUT = ScalarSpec(
    description=(
        "Whether residual_out's columns outside this rank's slice are left unwritten, for the next layer's call to "
        f"take with shard_in. Taken with out_partial on a call of at most {SHARD_ROWS} rows (tp_size > 1); else "
        "residual_out is written whole."
    ),
    dtype=DType.BOOL,
    values=(False, True),
    default=False,
)

# ---------------------------------------------------------------- the stream, the window, the attention front
_ROW_AXES = {
    "n_tokens": axis("Rows in this call: the step's tokens.", 1, MAX_ROWS, is_var=True),
    "n_rows": axis(
        "The stream's rows this rank takes and writes: n_tokens, or its own share of them.",
        1,
        MAX_ROWS,
        is_var=True,
    ),
}
_ROW_CONSTRAINTS = (
    "n_rows == (n_tokens // tp_size if token_parallel else n_tokens)",
    "(not token_parallel) or (n_tokens >= 12 and n_tokens % tp_size == 0)",
)
_POOL_AXES = {
    "n_swa_pages": axis("Pages of the SWA cache.", 1, _MAX_PAGES, is_var=True, any_size=True),
    "swa_page": axis("Records a SWA page.", 1, 2**12, is_var=True, any_size=True),
}
_POOL_CONSTRAINTS = ()
_FRONT_AXES = {
    **_ROW_AXES,
    "n_heads": axis("Attention heads on this rank.", 16, 32, multiple_of=16),
    "q_rows": derived_axis("wq_b's rows: each head's 512 values.", "n_heads * 512"),
    "q_blocks": derived_axis("32-blocks of wq_b's rows.", "n_heads * 16"),
    "n_positions": axis("Rows of the rotary table.", 1, _MAX_POSITIONS, is_var=True, any_size=True),
    **_POOL_AXES,
}
_FRONT_CONSTRAINTS = (*_ROW_CONSTRAINTS, *_POOL_CONSTRAINTS, "n_heads * tp_size == 64")
_STREAM = {
    "x": _tensor(
        "The previous layer's MoE output, the owed post's sublayer output (read when fold).",
        ("n_rows", HIDDEN),
        _BF16,
    ),
    "residual": _tensor(
        "The residual's four streams, the owed post not yet folded in.", ("n_rows", HC, HIDDEN), _BF16
    ),
    "post": _tensor(
        "The owed post's mix of x into each stream (read when fold).",
        ("n_rows", HC),
        _FP32,
        LogUniformDistribution(log2_lo="-2", log2_hi="1"),
    ),
    "comb": _tensor(
        "The owed post's mix of stream j into stream k at [j, k] (read when fold).",
        ("n_rows", HC, HC),
        _FP32,
        LogUniformDistribution(log2_lo="-4", log2_hi="0"),
    ),
    "pre": _tensor(
        "The previous sublayer's pre: each settled stream's weight in the layer input.",
        ("n_rows", HC),
        _FP32,
        LogUniformDistribution(log2_lo="-3", log2_hi="0"),
    ),
}
_STEP = {
    "positions": _tensor(
        "Each row's position.",
        ("n_tokens",),
        _I64,
        IntRangeDistribution(lo=0, hi="n_positions - 1"),
        shared=True,
    ),
    "slots": _tensor(
        "Each row's SWA cache slot, distinct but for a pad row's: -1, which writes nothing and reads no keys, or 0, "
        "SGLang's pad slot, which a step's pad rows all write and no row reads. Drawn: a step past a token tile (16 "
        "rows) its last n_tokens // 16 rows pad rows (-1).",
        ("n_tokens",),
        _SWA_SLOT,
        PaddedDistinctIntDistribution(
            lo=1, hi="n_swa_pages * swa_page - 1", pads=(-1, 0), pad_rows="n_tokens // 16"
        ),
        shared=True,
    ),
    "swa_cache": _tensor(
        f"This layer's SWA cache: pages of swa_page V4 records, a page's bytes its records' data ({RECORD - 8} B: 448 "
        "E4M3 nope values and 64 bf16 rope values) then each record's 8 B (7 E8M0 codes, a code a 64-value block of "
        "the nope values, and a pad byte).",
        ("n_swa_pages", "swa_page", 1, RECORD),
        _U8,
        Deepseekv4Fp8KvCacheDistribution(),
        mutable=True,
        # the reference's check decodes the records the rows wrote and compares their values
        error_bounds=_EXACT,
    ),
}
_SEAM_WEIGHTS = {
    "hc_fn": _weight(
        "The attention seam's mix projection: pre 4 | post 4 | comb 16 rows over the four streams' columns.",
        (HC * (HC + 2), HC * HIDDEN),
        _FP32,
        LecunNormalDistribution(fan_in=HC * HIDDEN),
        shared=True,
    ),
    "hc_scale": _weight(
        "The mixes' scales: pre, post, comb.",
        (3,),
        _FP32,
        LogUniformDistribution(log2_lo="-1", log2_hi="1"),
        shared=True,
    ),
    "hc_base": _weight("Each mix's bias.", (HC * (HC + 2),), _FP32, shared=True),
    "norm_weight": _weight("input_layernorm's weight.", (HIDDEN,), _BF16, shared=True),
}
_ATTN_FRONT_WEIGHTS = {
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
}
_STREAM_OUT = {
    "residual_out": TensorSpec(
        description="The four streams with the owed post folded in (the residual itself without one).",
        shape=("n_rows", HC, HIDDEN),
        dtype=_BF16,
        error_bounds=tolerance(DType.BFLOAT16),
    ),
    "post_out": TensorSpec(
        description="This sublayer's post: 2 sigmoid(mix), its output's weight in each stream.",
        shape=("n_rows", HC),
        dtype=_FP32,
        error_bounds=ToleranceBound(absolute_tolerance=1e-5, relative_tolerance=1e-4),
    ),
    "comb_out": TensorSpec(
        description="This sublayer's comb: the Sinkhorn-normalized stream mix.",
        shape=("n_rows", HC, HC),
        dtype=_FP32,
        error_bounds=ToleranceBound(absolute_tolerance=1e-5, relative_tolerance=1e-4),
    ),
    "pre_out": TensorSpec(
        description="This sublayer's pre: sigmoid(mix) + 1e-6, each stream's weight in the sublayer's input.",
        shape=("n_rows", HC),
        dtype=_FP32,
        error_bounds=ToleranceBound(absolute_tolerance=1e-5, relative_tolerance=1e-4),
    ),
}
_Q_OUT = TensorSpec(
    description="Each head's query: wq_b(q_norm(q_a)), the rope dims 448.. turned GPT-J style at the row's position.",
    shape=("n_tokens", "n_heads", 512),
    dtype=_BF16,
    # wq_b and wqkv_a summed in other orders: a value an MXFP8 or bf16 step off
    error_bounds=SqnrBound(min_sqnr_db=35.0),
)
_FRONT_DESCRIPTION = (
    "With a post owed (fold), each stream k of the residual first takes ((post_k x + comb_0k r_0) + comb_1k r_1) + "
    "comb_2k r_2 + comb_3k r_3 in f32, rounded to bf16 (residual_out). The seam: the mixes are hc_fn times the four "
    "streams' columns over their RMS (sum of squares / (4 hidden) + 1e-20); pre = sigmoid(mix hc_scale[0] + "
    "hc_base) + 1e-6, post = 2 sigmoid(mix hc_scale[1] + hc_base), comb = 20 Sinkhorn rounds (eps 1e-6) of "
    "softmax(mix hc_scale[2] + hc_base); the layer input is the streams weighted by the previous pre (the call's "
    "pre), each product rounded, then RMSNorm(eps 1e-20) by norm_weight to bf16. The front: the normed input in "
    "MXFP8 (a 32-group's E8M0 scale ceil(log2(amax / 448))), wqkv_a's q_a and latent rounded to bf16, "
    "q = q_norm(q_a) to bf16 in MXFP8 through wq_b to bf16, its rope dims turned; kv = kv_norm(latent), its rope "
    "dims 448.. turned, written at the row's slot as a V4 record: the nope dims E4M3 at a 64-block's scale "
    "2^ceil(log2(max(amax, 1e-4) / 448)), the rope dims bf16."
)
# the seam's slices hand wqkv_a its input themselves on a step of one token tile (a layer that does not index, or
# one launch): q_norm and kv_norm cancel the rstd
_SX8_DESCRIPTION = (
    "On a step of 16 rows or fewer that is not token parallel, wqkv_a's input is the MXFP8 of bf16(bf16(layer input) "
    "norm_weight), without the RMSNorm's rstd, which q_norm and kv_norm cancel."
)

_CAPTURE = ScalarSpec(
    description="The column block of captures this layer's capture takes (below capture_cols / hidden); -1: none.",
    dtype=DType.INT32,
    values=(-1, 0, 1, 2, 3, 4, 5, 6, 7),
    default=-1,
)
_WINDOW = {
    "window_slots": _tensor(
        "Each row's window: the SWA slots it attends; -1: none.",
        ("n_tokens", "swa_width"),
        _I32,
        IntRangeDistribution(lo=-1, hi="n_swa_pages * swa_page - 1"),
        shared=True,
    ),
    "window_lens": _tensor(
        "The window slots each row attends.",
        ("n_tokens",),
        _I32,
        IntRangeDistribution(lo=0, hi="swa_width"),
        shared=True,
    ),
    "topk_slots": _tensor(
        f"Each row's top-{TOPK} compressed rows (the compressed cache's slots); -1: none.",
        ("n_tokens", TOPK),
        _I32,
        IntRangeDistribution(lo=-1, hi=2**30),
        shared=True,
    ),
    "topk_lens": _tensor(
        "The top-k rows each row attends.",
        ("n_tokens",),
        _I32,
        IntRangeDistribution(lo=0, hi=TOPK),
        shared=True,
    ),
}
_KEY_TABLE_OUT = {
    "key_table": TensorSpec(
        description=(
            f"Each row's {KEYS} keys for K2: its top-k compressed rows (slot | 1 << 31) first, then its window "
            "slots, -1 past them or for a slot under 0."
        ),
        shape=("n_tokens", KEYS),
        dtype=_I32,
        error_bounds=_EXACT,
    ),
    "key_lens": TensorSpec(
        description="Each row's keys (0 for a pad row), then each row's top-k rows: [2, n_tokens].",
        shape=(2, "n_tokens"),
        dtype=_I32,
        error_bounds=_EXACT,
    ),
}

DEEPSEEK_V41_FLASH_ATTN_FRONT = OpContract(
    contract_id="deepseek_v41_flash_attn_front@1.0",
    description=(
        "K1 of a DeepSeek-V4.1-Flash decoder layer that does not index, on one rank of the TP group. "
        + _FRONT_DESCRIPTION
        + " "
        + _SX8_DESCRIPTION
        + " Each row's key table lists its top-k rows then its window (key_table, key_lens). With capture >= 0, the "
        "four streams' mean over a row (the residual DSpark captures) is written at captures' column block capture."
    ),
    op_type="deepseek_v41_flash",
    axes={
        **_FRONT_AXES,
        "swa_width": axis(
            "Window slots a row: the window, plus the block's keys for the DSpark draft.", 128, 256
        ),
        "capture_cols": axis(
            "Columns of the packed captures: a block of the hidden size a captured layer.",
            HIDDEN,
            8 * HIDDEN,
            multiple_of=HIDDEN,
            is_var=True,
            any_size=True,
        ),
    },
    attrs={
        "fold": _FOLD,
        "token_parallel": _TOKEN_PARALLEL,
        "tp_size": _TP_SIZE,
    },
    constraints=_FRONT_CONSTRAINTS,
    inputs={
        **_STREAM,
        **_STEP,
        **_WINDOW,
        "captures": _tensor(
            "The packed captures of the step's captured layers, a column block each (written at block capture).",
            ("n_rows", "capture_cols"),
            _BF16,
            mutable=True,
            error_bounds=tolerance(DType.BFLOAT16),
        ),
        **_SEAM_WEIGHTS,
        **_ATTN_FRONT_WEIGHTS,
        "capture": _CAPTURE,
        "x_partial": _X_PARTIAL,
    },
    outputs={"q": _Q_OUT, **_STREAM_OUT, **_KEY_TABLE_OUT},
    layout_variants=_layout_variants(("wqkv", "wqb"), ("swa_cache",)),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="tp_size",
    reference=AttnFrontReference(),
    baseline=AttnFrontBaseline(),
)

_INDEX_FRONT_OUT = {
    "normed": TensorSpec(
        description="The layer input after input_layernorm, bf16: SGLang's compressor's and indexer's input.",
        shape=("n_tokens", HIDDEN),
        dtype=_BF16,
        error_bounds=tolerance(DType.BFLOAT16),
    ),
    "qr": TensorSpec(
        description="q_norm(q_a), bf16: the indexer's query input.",
        shape=("n_tokens", Q_RANK),
        dtype=_BF16,
        error_bounds=SqnrBound(min_sqnr_db=35.0),
    ),
}

_INDEX_QUERY_WEIGHTS = {
    **_mxfp8_linear(
        "index_wq_b",
        "the indexer's wq_b",
        INDEX_HEADS * INDEX_DIM,
        Q_RANK,
        INDEX_HEADS * INDEX_DIM // 32,
        Q_RANK // 32,
        shared=True,
    ),
    "index_weights_proj": _weight(
        "The indexer's weights_proj: a row per index head.",
        (INDEX_HEADS, HIDDEN),
        _BF16,
        LecunNormalDistribution(fan_in=HIDDEN),
        shared=True,
    ),
    "index_weight_scale": ScalarSpec(
        description="Multiplies every index head weight: n_heads^-0.5 times the index scale.",
        dtype=DType.FLOAT32,
        interval=(2.0**-20, 1.0),
        default=0.0625,
    ),
}
# the index query's inputs and outputs, as SGLang's index_q_rope_pack_weights_flydsl lays them out
_INDEX_QUERY_OUT = {
    "index_q": TensorSpec(
        description=(
            f"Each row's index query: the {INDEX_HEADS} heads of the indexer's wq_b(qr), the rope dims turned, in "
            "FP4 (E2M1 pairs) at a 32-group's E8M0 scale."
        ),
        shape=("n_tokens", INDEX_HEADS, INDEX_DIM // 2),
        dtype=_I8,
        # the reference's check compares the decoded query
        error_bounds=_EXACT,
    ),
    "index_q_scale": TensorSpec(
        description="The index query's E8M0 scale codes, as SGLang's FP4 indexer packs them.",
        shape=("n_tokens", 1, 4, 16, 4),
        dtype=_U8,
        error_bounds=_EXACT,
    ),
    "index_weights": TensorSpec(
        description="Each row's index head weights: weights_proj(normed) times index_weight_scale, bf16.",
        shape=("n_tokens", INDEX_HEADS),
        dtype=_BF16,
        error_bounds=tolerance(DType.BFLOAT16),
    ),
}

DEEPSEEK_V41_FLASH_INDEX_QUERY_ATTN_FRONT = OpContract(
    contract_id="deepseek_v41_flash_index_query_attn_front@1.0",
    description=(
        "K1 of a DeepSeek-V4.1-Flash index source (compress ratio 1 or 2, an indexer or a compressor), on one rank "
        "of the TP group: deepseek_v41_flash_attn_front without a key table (the layer's top-k is selected after K1), its "
        "normed input, qr and index query written instead. The index query as SGLang's FP4 indexer computes it at "
        "decode rows: the indexer's wq_b of qr (MXFP8 at a 32-group's E8M0 scale, the sums in aiter's group-32 GEMM's "
        "chain order) to bf16, its rope dims turned by cos_sin at the row's position, each head's 32-groups in FP4 "
        "at their E8M0 scale; and weights_proj(normed) times index_weight_scale, bf16. From 5 rows. "
        + _FRONT_DESCRIPTION
    ),
    op_type="deepseek_v41_flash",
    axes=_FRONT_AXES,
    attrs={"fold": _FOLD, "token_parallel": _TOKEN_PARALLEL, "tp_size": _TP_SIZE},
    constraints=(*_FRONT_CONSTRAINTS, "n_tokens >= 5"),
    inputs={
        **_STREAM,
        **_STEP,
        **_SEAM_WEIGHTS,
        **_ATTN_FRONT_WEIGHTS,
        **_INDEX_QUERY_WEIGHTS,
        "x_partial": _X_PARTIAL,
    },
    outputs={"q": _Q_OUT, **_STREAM_OUT, **_INDEX_FRONT_OUT, **_INDEX_QUERY_OUT},
    layout_variants=_layout_variants(("wqkv", "wqb", "index_wq_b"), ("swa_cache",)),
    compare=DEEPSEEK_V41_FLASH_ATTN_FRONT.compare,
    ranks="tp_size",
    reference=IndexQueryAttnFrontReference(),
    baseline=IndexQueryAttnFrontBaseline(),
)

_COMP_AXES = {
    "n_comp_positions": axis(
        "Rows of the compressor's rotary table.", 1, _MAX_POSITIONS, is_var=True, any_size=True
    ),
    "n_ring_rows": axis(
        "Rows of the compressor's kv ring: a request's ring_size rows each.",
        1,
        2**20,
        is_var=True,
        any_size=True,
    ),
    "n_comp_pages": axis("Pages of the compressed cache.", 1, _MAX_PAGES, is_var=True, any_size=True),
    "comp_page": axis("Records a compressed page.", 1, 2**12, is_var=True, any_size=True),
    "n_plane_pages": axis(
        "Pages of the FP4 index plane: 64 keys each.", 1, _MAX_PAGES, is_var=True, any_size=True
    ),
}

_COMPRESS_DESCRIPTION = (
    "Ratio 2: each row's kv and score (normed times comp_weight, f32) either park in its request's kv ring (an "
    "even position) or, with the ring's or the previous row's other half, pool by the two-way softmax of their "
    "scores into a compressed row: RMSNorm by comp_norm_weight (comp_eps) to bf16, its rope dims turned by comp_freqs "
    "at position - 1 to bf16, each 16 values on the E2M1 grid at the E4M3 scale of their amax / 6 "
    "(fake_quant_compressed_kv), written as a V4 record at comp_slots >> 1; and, where index_slots > 0, the row's "
    "index key (wk of the normed latent to bf16, RMSNorm by k_norm_weight (k_norm_eps) to bf16, its rope dims 64.. "
    "turned at position & ~1 to bf16, fake-quantized and packed in FP4 as the index query) at index_slots in the "
    "index plane. Ratio 1: each row alone (the kv ring unread), its kv normed times comp_weight to bf16, then RMSNorm "
    "and its rope dims turned at its own position, written at comp_slots itself, its index key's rope at its own "
    "position too. A row whose comp_slots is 0 (a pad row) writes nothing."
)
_COMPRESS_ATTRS = {
    "ratio": attr(
        "The compress ratio: 2, pairs pooled through the kv ring; 1, each row alone.",
        2,
        1,
        default=2,
        param_name="ratio",
    ),
    "rows_per_request": attr(
        "A request's rows in the step.", 1, 2, 3, 4, 5, 6, 7, 8, default=1, param_name="rows_per_request"
    ),
    "ring_size": attr("A request's rows in the kv ring.", 2, 1, 4, 8, default=2, param_name="ring_size"),
}
_COMPRESS_CONSTRAINTS = (
    "n_tokens % rows_per_request == 0",
    # ratio 1 pools no pairs: a row is its own request's
    "ratio == 2 or (rows_per_request == 1 and ring_size == 1)",
    # a row's compressor rope reads comp_freqs at its position (- 1 at ratio 2)
    "n_comp_positions >= n_positions",
)
_COMP_WEIGHT = _weight(
    "The compressor's projection: ratio 2, wkv_gate (kv rows 0 .. 511, then score rows); ratio 1, wkv.",
    ShapeByAttrSpec(attr_name="ratio", cases={"2": (1024, HIDDEN), "1": (512, HIDDEN)}),
    _BF16,
    LecunNormalDistribution(fan_in=HIDDEN),
    shared=True,
)

_COMPRESS_INPUTS = {
    "comp_weight": _COMP_WEIGHT,
    "comp_norm_weight": _weight("The compressor's RMSNorm weight.", (512,), _BF16, shared=True),
    "comp_freqs": _weight(
        "The compressor's rotary table: per position, 32 (cos, sin) pairs interleaved.",
        ("n_comp_positions", 64),
        _FP32,
        shared=True,
    ),
    "comp_eps": ScalarSpec(
        description="The compressor's RMSNorm epsilon.",
        dtype=DType.FLOAT32,
        interval=(0.0, 1.0),
        default=1e-6,
    ),
    "req_indices": _tensor(
        "Each row's request: its kv ring rows from req_indices * ring_size.",
        ("n_tokens",),
        _I64,
        # a verify's rows of a request share its ring
        RequestBlockIndicesDistribution(lo=0, hi="n_ring_rows // ring_size - 1", group="rows_per_request"),
        shared=True,
    ),
    "comp_slots": _tensor(
        "Each row's raw KV slot (SGLang's raw_out_loc): at ratio 2 a row at an odd position completes a pair, its "
        "compressed record at comp_slots >> 1; at ratio 1 its record at comp_slots; 0: a pad row, which writes "
        "nothing.",
        ("n_tokens",),
        _RAW_SLOT,
        IntRangeDistribution(lo=1, hi="ratio * n_comp_pages * comp_page - 1", distinct=True),
        shared=True,
    ),
    "index_slots": _tensor(
        "Each row's index-plane slot (SGLang's c2_out_loc, c1_out_loc at ratio 1) where it writes a key, else 0.",
        ("n_tokens",),
        _I64,
        IntRangeDistribution(lo=0, hi="64 * n_plane_pages - 1", distinct=True),
        shared=True,
    ),
    "kv_ring": _tensor(
        "The compressor's kv ring: a parked row's kv, then its score, f32.",
        ("n_ring_rows", 1024),
        _FP32,
        mutable=True,
        # the projection of a normed input a bf16 step off here and there, summed in another order
        error_bounds=ToleranceBound(absolute_tolerance=2.0**-8, relative_tolerance=2.0**-8),
    ),
    "comp_cache": _tensor(
        "This layer's compressed cache: pages of comp_page V4 records, as swa_cache's.",
        ("n_comp_pages", "comp_page", 1, RECORD),
        _U8,
        Deepseekv4Fp8KvCacheDistribution(),
        mutable=True,
        error_bounds=_EXACT,
    ),
    "wk": _weight(
        "The indexer's wk on the compressed latent.",
        (INDEX_DIM, 512),
        _BF16,
        LecunNormalDistribution(fan_in=512),
        shared=True,
    ),
    "k_norm_weight": _weight("The indexer's k_norm weight.", (INDEX_DIM,), _BF16, shared=True),
    "k_norm_eps": ScalarSpec(
        description="k_norm's epsilon.", dtype=DType.FLOAT32, interval=(0.0, 1.0), default=1e-6
    ),
    "index_k": _tensor(
        "The FP4 index plane's keys: pages of 64 keys, 128 FP4 values a key in 4 groups of 16 bytes.",
        ("n_plane_pages", 1, 4, 64, 16),
        _U8,
        mutable=True,
        error_bounds=_EXACT,
    ),
    "index_k_scale": _tensor(
        "The FP4 index plane's E8M0 scale codes: a key's 4 groups.",
        ("n_plane_pages", 1, 4, 64),
        _U8,
        mutable=True,
        error_bounds=_EXACT,
    ),
}

DEEPSEEK_V41_FLASH_COMPRESS_ATTN_FRONT = OpContract(
    contract_id="deepseek_v41_flash_compress_attn_front@1.0",
    description=(
        "deepseek_v41_flash_index_query_attn_front of a KV source with its compressor in the launch, as SGLang's "
        "_low_ratio_compress_fused runs it on a decode step (rows_per_request 1) or a static verify step (the block's "
        "rows a request). " + _COMPRESS_DESCRIPTION + " Not token parallel."
    ),
    op_type="deepseek_v41_flash",
    axes={**_FRONT_AXES, **_COMP_AXES},
    attrs={"fold": _FOLD, **_COMPRESS_ATTRS, "tp_size": _TP_SIZE},
    constraints=(
        *(c for c in _FRONT_CONSTRAINTS if "token_parallel" not in c),
        "n_rows == n_tokens",
        "n_tokens >= 5",
        *_COMPRESS_CONSTRAINTS,
    ),
    inputs={
        **_STREAM,
        **_STEP,
        "positions": _tensor(
            "Each row's position: a verify's rows of a request at consecutive positions, its ring's pairs.",
            ("n_tokens",),
            _I64,
            RequestBlockPositionsDistribution(lo=0, hi="n_positions - 1", group="rows_per_request"),
            shared=True,
        ),
        **_SEAM_WEIGHTS,
        **_ATTN_FRONT_WEIGHTS,
        **_INDEX_QUERY_WEIGHTS,
        **_COMPRESS_INPUTS,
        "x_partial": _X_PARTIAL,
    },
    outputs={"q": _Q_OUT, **_STREAM_OUT, **_INDEX_FRONT_OUT, **_INDEX_QUERY_OUT},
    layout_variants=_layout_variants(("wqkv", "wqb", "index_wq_b"), ("swa_cache", "comp_cache")),
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    ranks="tp_size",
    reference=CompressAttnFrontReference(),
    baseline=CompressAttnFrontBaseline(),
)

# ---------------------------------------------------------------- K2
_FFN_AXES = {
    **_ROW_AXES,
    "n_heads": _FRONT_AXES["n_heads"],
    "q_rows": _FRONT_AXES["q_rows"],
    "q_blocks": _FRONT_AXES["q_blocks"],
    "o_groups": derived_axis("wo_a's groups on this rank: 8 heads each.", "n_heads // 8"),
    "o_rows": derived_axis("wo_a's rows on this rank: 1024 a group.", "o_groups * 1024"),
    "o_blocks": derived_axis("32-blocks of wo_a's rows.", "o_groups * 32"),
    "n_positions": _FRONT_AXES["n_positions"],
    **_POOL_AXES,
    "n_comp_pages": _COMP_AXES["n_comp_pages"],
    "comp_page": _COMP_AXES["comp_page"],
    "n_routed": axis("Routed experts: the router's rows.", 64, 384, multiple_of=64),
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
}
_FFN_CONSTRAINTS = (
    *_FRONT_CONSTRAINTS,
    "topk <= n_routed",
    f"inter_dim == ceil_div({MOE_INTER} // tp_size, 128) * 128",
    f"shared_dim * tp_size == {MOE_INTER}",
)
_FFN_INPUTS = {
    "q": _tensor("Each row's query heads (K1's q).", ("n_tokens", "n_heads", 512), _BF16),
    "swa_cache": _STEP["swa_cache"].model_copy(update={"mutable": False, "error_bounds": ()}),
    "comp_cache": _tensor(
        "This layer's compressed cache, as swa_cache's (compressed: a layer whose keys include top-k compressed rows).",
        ("n_comp_pages", "comp_page", 1, RECORD),
        _U8,
        Deepseekv4Fp8KvCacheDistribution(),
        present_when="compressed",
    ),
    "positions": _STEP["positions"],
    "sink": _weight("Each head's attention sink on this rank, f32.", ("n_heads",), _FP32),
    "cos_sin": _ATTN_FRONT_WEIGHTS["cos_sin"],
    **_mxfp8_linear(
        "woa", "wo_a (a group's eight heads' outputs to its 1024 rows)", "o_rows", 4096, "o_blocks", 128
    ),
    **_mxfp8_linear("wob", "wo_b", HIDDEN, "o_rows", HIDDEN // 32, "o_blocks"),
    "residual": _tensor("K1's residual_out.", ("n_rows", HC, HIDDEN), _BF16),
    "post": _STREAM["post"].model_copy(
        update={"description": "K1's post_out: the attention output's weight in each stream."}
    ),
    "comb": _STREAM["comb"].model_copy(update={"description": "K1's comb_out."}),
    "pre": _STREAM["pre"].model_copy(update={"description": "K1's pre_out."}),
    "hc_fn": _SEAM_WEIGHTS["hc_fn"].model_copy(
        update={"description": "The FFN seam's mix projection, as K1's."}
    ),
    "hc_scale": _SEAM_WEIGHTS["hc_scale"],
    "hc_base": _SEAM_WEIGHTS["hc_base"],
    "norm_weight": _weight("post_attention_layernorm's weight.", (HIDDEN,), _BF16, shared=True),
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
        "Each routed expert's gate rows, then its up rows, MXFP4.", ("n_routed", "gate_up_rows", HIDDEN), _FP4
    ),
    "w13_scale": _weight(
        "w13's E8M0 code per 32-group.", ("n_routed", "gate_up_rows", HIDDEN // 32), _U8, _E8M0
    ),
    "w2": _weight("Each routed expert's down projection, MXFP4.", ("n_routed", HIDDEN, "inter_dim"), _FP4),
    "w2_scale": _weight("w2's E8M0 code per 32-group.", ("n_routed", HIDDEN, "inter_blocks"), _U8, _E8M0),
    **_mxfp8_linear(
        "shared_gate_up",
        "the shared expert's gate_up (gate rows, then up rows)",
        "shared_rows",
        HIDDEN,
        "shared_blocks",
        HIDDEN // 32,
    ),  # fmt: skip
    **_mxfp8_linear(
        "shared_down", "the shared expert's down", HIDDEN, "shared_dim", HIDDEN // 32, "shared_dim_blocks"
    ),
}
_FFN_OUT = {
    "out": TensorSpec(
        description="The MoE's output, summed over the group: the next layer's owed post's sublayer output.",
        shape=("n_rows", HIDDEN),
        dtype=_BF16,
        # the routed experts in MXFP4 summed in the kernel's order; a near-tie route moves an expert
        error_bounds=SqnrBound(min_sqnr_db=25.0),
    ),
    "residual_out": _STREAM_OUT["residual_out"].model_copy(
        update={
            "description": "The four streams with the attention's output folded in by K1's post and comb.",
            # the attention's output (its p in bf16, its sums in other orders) folded in: a value that
            # cancels takes its error relative to the attention's, not to its own
            "error_bounds": ((None, SqnrBound(min_sqnr_db=35.0)),),
        }
    ),
    # the mixes of streams with the attention's output folded in: one a bf16 step off moves them by about as much
    "post_out": _STREAM_OUT["post_out"].model_copy(
        update={
            "description": "The FFN sublayer's post.",
            "error_bounds": ((None, tolerance(DType.BFLOAT16)),),
        }
    ),
    "comb_out": _STREAM_OUT["comb_out"].model_copy(
        update={
            "description": "The FFN sublayer's comb.",
            "error_bounds": ((None, tolerance(DType.BFLOAT16)),),
        }
    ),
    "pre_out": _STREAM_OUT["pre_out"].model_copy(
        update={
            "description": "The FFN sublayer's pre.",
            "error_bounds": ((None, tolerance(DType.BFLOAT16)),),
        }
    ),
}
_FFN_DESCRIPTION = (
    "Each head attends the keys its row reads (scores q . k / sqrt(512), the head's sink in the softmax's "
    "denominator), the V4 records decoded (E4M3 times the block's E8M0 scale, rope bf16), and the rope dims of its "
    "output turned back; each group's eight heads' outputs (bf16, then MXFP8) through wo_a (MXFP8 weight) in "
    "MXFP8 through wo_b, summed over the group in rank order: the attention's output. The FFN seam folds it into "
    "the streams by K1's post and comb (as K1's fold) and mixes them by hc_fn (as K1's seam), the layer input "
    "weighted by K1's pre, then RMSNorm by norm_weight. The MoE on it: router logits (bf16 GEMV), sqrt(softplus) "
    "scores, the topk experts by score plus correction_bias, weights the renormalized scores times 1.5; each expert "
    "down(silu(min(gate, 10)) * clamp(up, -10, 10)) on its MXFP4 weights and MXFP8 activations, the shared expert "
    "the same on its MXFP8 weights at weight 1, the routed and shared outputs summed over the group in rank order "
    "(out)."
)

DEEPSEEK_V41_FLASH_ATTN_FFN = OpContract(
    contract_id="deepseek_v41_flash_attn_ffn@1.0",
    description=(
        "K2 of a DeepSeek-V4.1-Flash decoder layer on K1's key table, on one rank of the TP group: each row reads its "
        "key_lens[0] keys from key_table, a top-k row (bit 31 set) in comp_cache and a window slot in swa_cache. "
        + _FFN_DESCRIPTION
    ),
    op_type="deepseek_v41_flash",
    axes=_FFN_AXES,
    attrs={
        "compressed": attr(
            "Whether comp_cache is passed: the layer reads top-k compressed rows (compress ratio 1 or 2), not the "
            "window alone.",
            False,
            True,
            default=False,
        ),  # fmt: skip
        "token_parallel": _TOKEN_PARALLEL,
        "topk": attr("Routed experts a token.", 6, 3, default=6, param_name="topk"),
        "tp_size": _TP_SIZE,
    },
    constraints=_FFN_CONSTRAINTS,
    inputs={
        **{k: v for k, v in _FFN_INPUTS.items() if k not in ("positions",)},
        "key_table": _tensor(
            "K1's key table: each row's top-k compressed rows (bit 31 set), then its window slots, -1 after.",
            ("n_tokens", KEYS),
            _I32,
            Deepseekv41KeyTableDistribution(
                top_hi=f"{TOPK} * compressed",
                window_hi=f"{KEYS} - {TOPK} * compressed",
                comp_slots="n_comp_pages * comp_page",
                swa_slots="n_swa_pages * swa_page",
            ),
            shared=True,
        ),
        "key_lens": _tensor(
            "K1's key_lens: each row's keys, then its top-k rows of them.",
            (2, "n_tokens"),
            _I32,
            Deepseekv41KeyLensDistribution(
                top_hi=f"{TOPK} * compressed", window_hi=f"{KEYS} - {TOPK} * compressed", width=KEYS
            ),
            shared=True,
        ),
        "positions": _STEP["positions"],
        "out_partial": _OUT_PARTIAL,
    },
    outputs=_FFN_OUT,
    layout_variants=_layout_variants(("wob",), ("swa_cache", "comp_cache"), moe=True),
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    ranks="tp_size",
    reference=AttnFfnReference(),
    baseline=AttnFfnBaseline(),
)

DEEPSEEK_V41_FLASH_INDEX_ATTN_FFN = OpContract(
    contract_id="deepseek_v41_flash_index_attn_ffn@1.0",
    description=(
        "K2 of a DeepSeek-V4.1-Flash index source, on one rank of the TP group: deepseek_v41_flash_attn_ffn on the key "
        "table it builds first from the rows' slots, windows and top-k compressed rows (as deepseek_v41_flash_attn_front "
        "builds it). " + _FFN_DESCRIPTION
    ),
    op_type="deepseek_v41_flash",
    axes={**_FFN_AXES, "swa_width": DEEPSEEK_V41_FLASH_ATTN_FRONT.axes["swa_width"]},
    attrs={
        "token_parallel": _TOKEN_PARALLEL,
        "topk": DEEPSEEK_V41_FLASH_ATTN_FFN.attrs["topk"],
        "tp_size": _TP_SIZE,
    },
    constraints=tuple(c.replace("(not compressed) or ", "") for c in _FFN_CONSTRAINTS),
    inputs={
        **{k: v for k, v in _FFN_INPUTS.items() if k != "comp_cache"},
        "comp_cache": _FFN_INPUTS["comp_cache"].model_copy(update={"present_when": None}),
        "slots": _STEP["slots"],
        **_WINDOW,
        "topk_slots": _tensor(
            f"Each row's top-{TOPK} compressed rows (the compressed cache's slots); -1: none.",
            ("n_tokens", TOPK),
            _I32,
            IntRangeDistribution(lo=-1, hi="n_comp_pages * comp_page - 1"),
            shared=True,
        ),
        "out_partial": _OUT_PARTIAL,
    },
    outputs=_FFN_OUT,
    layout_variants=_layout_variants(("wob",), ("swa_cache", "comp_cache"), moe=True),
    compare=DEEPSEEK_V41_FLASH_ATTN_FFN.compare,
    ranks="tp_size",
    reference=IndexAttnFfnReference(),
    baseline=IndexAttnFfnBaseline(),
)

# ---------------------------------------------------------------- K2i
# the columns a ratio-1 index source sees on the daily e2e (8k prompt, 1k output): what K2i's timing draws
_SERVED_COLS = 9216
_INDEX_QUERY_IN = {
    "index_q": _tensor(
        "Each row's index query, as deepseek_v41_flash_index_query_attn_front writes it.",
        ("n_tokens", INDEX_HEADS, INDEX_DIM // 2),
        _I8,
    ),
    "index_q_scale": _tensor("Its E8M0 scale codes.", ("n_tokens", 1, 4, 16, 4), _U8, _E8M0),
    "index_weights": _tensor("Each row's index head weights.", ("n_tokens", INDEX_HEADS), _BF16),
    "index_k": _tensor(
        "The FP4 index plane's keys, as deepseek_v41_flash_compress_attn_front writes them.",
        ("n_plane_pages", 1, 4, 64, 16),
        _U8,
    ),
    "index_k_scale": _tensor("The index plane's E8M0 scale codes.", ("n_plane_pages", 1, 4, 64), _U8, _E8M0),
}
_INDEX_ATTRS = {
    "rows_per_request": attr(
        "A request's rows, which share its page table: a request's rows score off one key load.",
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        default=1,
        param_name="rows_per_request",
    ),  # fmt: skip
    "page8": attr(
        "Whether the plane is in aiter's row-group 8-slot pages (SGLANG_HIP_DSV41_INDEX_K_PAGE8), not 64-row pages.",
        False,
        True,
        default=False,
        param_name="page8",
    ),  # fmt: skip
}
_INDEX_LOGITS_DESCRIPTION = (
    "Each row's score of a key: the sum over the 32 heads of its index weight times relu(the FP4 query head . the "
    "FP4 key, each at its E8M0 scales), in f32."
)

DEEPSEEK_V41_FLASH_INDEX_LOGITS = OpContract(
    contract_id="deepseek_v41_flash_index_logits@1.0",
    description=(
        "A DeepSeek-V4.1-Flash index source's FP4 index scores of every column each row sees, by its request's page "
        "table, the first row's of its rows_per_request (column p: key p % 64 of page_table[that row, p // 64]): "
        "logits[row, p] for p < seq_lens[row], where a row sees "
        f"more than {TOPK} columns (SGLang's top-k takes every column of one that does not, and reads no logits). "
        + _INDEX_LOGITS_DESCRIPTION
        + " The step's walk plan (deepseek_v41_flash_index_walk_plan of seq_lens) assigns the work."
    ),
    op_type="deepseek_v41_flash",
    axes={
        "n_tokens": _ROW_AXES["n_tokens"],
        "n_plane_pages": _COMP_AXES["n_plane_pages"],
        "max_pages": axis("The page table's width.", 1, 2**15, is_var=True, any_size=True),
        "n_cols": axis(
            "Columns of the logits: the page table's, or fewer (no row sees past them).",
            64,
            2**21,
            is_var=True,
            any_size=True,
        ),
    },
    attrs=_INDEX_ATTRS,
    constraints=("n_tokens % rows_per_request == 0", "n_cols <= 64 * max_pages"),
    inputs={
        **_INDEX_QUERY_IN,
        "page_table": _tensor(
            "Each row's index pages.",
            ("n_tokens", "max_pages"),
            _I32,
            IntRangeDistribution(lo=0, hi="n_plane_pages - 1"),
        ),
        "seq_lens": _tensor(
            "The columns each row sees: any up to the logits' (a server's longest context); drawn as long as the "
            "daily e2e's contexts.",
            ("n_tokens",),
            _I32,
            DrawnIntRangeDistribution(lo=1, hi="n_cols", draw_lo=1, draw_hi=f"min(n_cols, {_SERVED_COLS})"),
        ),
        "walk_plan": _tensor(
            "The step's walk plan of seq_lens (deepseek_v41_flash_index_walk_plan's), or one of longer lengths: the scorer "
            "stops each row at its seq_lens.",
            (PLAN_CTAS, 4),
            _I32,
            Deepseekv41WalkPlanDistribution(
                rows="n_tokens",
                cols="n_cols",
                draw_cols=f"min(n_cols, {_SERVED_COLS})",
                rows_per_request="rows_per_request",
            ),
        ),
    },
    outputs={
        "logits": TensorSpec(
            description="Each row's scores, valid below its seq_lens and where it sees more than 512 columns.",
            shape=("n_tokens", "n_cols"),
            dtype=_FP32,
            # the reference's check compares the valid columns: the FMA order differs from aiter's
            error_bounds=ToleranceBound(absolute_tolerance=1e-3, relative_tolerance=1e-5),
        )
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=IndexLogitsReference(),
    baseline=IndexLogitsBaseline(),
)

DEEPSEEK_V41_FLASH_INDEX_WALK_PLAN = OpContract(
    contract_id="deepseek_v41_flash_index_walk_plan@1.0",
    description=(
        "The FULL index layers' walk plan of a step: a row (lead, span, ch0, ch1) a workgroup, chunks [ch0, ch1) of "
        "128 columns of a piece -- at most 6 adjacent rows of one request from lead, scored off each key load -- "
        f"split evenly at the smallest width that fits {PLAN_CTAS} workgroups; zeros past the last task. A row seeing "
        f"{TOPK} columns or fewer is not scored."
    ),
    op_type="deepseek_v41_flash",
    axes={"n_tokens": _ROW_AXES["n_tokens"]},
    attrs={"rows_per_request": _INDEX_ATTRS["rows_per_request"]},
    constraints=("n_tokens % rows_per_request == 0",),
    inputs={
        "seq_lens": _tensor(
            "The columns each row sees.", ("n_tokens",), _I32, IntRangeDistribution(lo=1, hi=2**20)
        ),
    },
    outputs={
        "walk_plan": TensorSpec(
            description="The walk plan.", shape=(PLAN_CTAS, 4), dtype=_I32, error_bounds=_EXACT
        )
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=IndexWalkPlanReference(),
    baseline=IndexWalkPlanBaseline(),
)

# ---------------------------------------------------------------- a layer as one launch
_LAYER_FFN_WEIGHTS = {
    **{k: _FFN_INPUTS[k] for k in ("sink", "woa", "woa_scale", "wob", "wob_scale")},
    "ffn_hc_fn": _SEAM_WEIGHTS["hc_fn"].model_copy(update={"description": "The FFN seam's mix projection."}),
    "ffn_hc_scale": _SEAM_WEIGHTS["hc_scale"].model_copy(
        update={"description": "The FFN seam's mixes' scales."}
    ),
    "ffn_hc_base": _SEAM_WEIGHTS["hc_base"].model_copy(
        update={"description": "The FFN seam's mixes' biases."}
    ),
    "ffn_norm_weight": _FFN_INPUTS["norm_weight"],
    **{
        k: _FFN_INPUTS[k]
        for k in (
            "router_weight",
            "correction_bias",
            "w13",
            "w13_scale",
            "w2",
            "w2_scale",
            "shared_gate_up",
            "shared_gate_up_scale",
            "shared_down",
            "shared_down_scale",
        )
    },  # fmt: skip
}
_HANDOFF = {
    "x_partial": _X_PARTIAL,
    "out_partial": _OUT_PARTIAL,
    "shard_in": _SHARD_IN,
    "shard_out": _SHARD_OUT,
}
# a layer's one launch takes a step of one token tile
_LAYER_CONSTRAINTS = (
    *(c for c in _FFN_CONSTRAINTS if "token_parallel" not in c),
    "n_rows == n_tokens",
    f"n_tokens <= {SHARD_ROWS}",
)
_LAYER_DESCRIPTION = (
    "K1 then K2 of the layer in one launch on a step of one token tile (16 rows at most), their hand-offs inside it: "
    "deepseek_v41_flash_attn_front's seam and front on the stream, then deepseek_v41_flash_attn_ffn's attention on the rows' keys, "
    "the FFN seam (ffn_hc_fn, ffn_hc_scale, ffn_hc_base, ffn_norm_weight) and the MoE, the outputs those of K2."
)

DEEPSEEK_V41_FLASH_LAYER = OpContract(
    contract_id="deepseek_v41_flash_layer@1.0",
    description=(
        "A DeepSeek-V4.1-Flash decoder layer that does not index, on one rank of the TP group. "
        + _LAYER_DESCRIPTION
        + " Each row reads its top-k compressed rows (compressed) then its window, as deepseek_v41_flash_attn_front's key "
        "table lists them; with capture >= 0 the attention seam's streams' mean is written at captures' column block "
        "capture. " + _FRONT_DESCRIPTION + " " + _SX8_DESCRIPTION + " " + _FFN_DESCRIPTION
    ),
    op_type="deepseek_v41_flash",
    axes={
        **_FFN_AXES,
        "swa_width": DEEPSEEK_V41_FLASH_ATTN_FRONT.axes["swa_width"],
        "capture_cols": DEEPSEEK_V41_FLASH_ATTN_FRONT.axes["capture_cols"],
    },
    attrs={
        "fold": _FOLD,
        "compressed": DEEPSEEK_V41_FLASH_ATTN_FFN.attrs["compressed"],
        "topk": DEEPSEEK_V41_FLASH_ATTN_FFN.attrs["topk"],
        "tp_size": _TP_SIZE,
    },
    constraints=_LAYER_CONSTRAINTS,
    inputs={
        **_STREAM,
        **_STEP,
        **_WINDOW,
        "topk_slots": DEEPSEEK_V41_FLASH_INDEX_ATTN_FFN.inputs["topk_slots"],
        "topk_lens": _tensor(
            f"The top-k rows each row reads, at most {TOPK}; 0 for a layer without compressed rows.",
            ("n_tokens",),
            _I32,
            IntRangeDistribution(lo=0, hi=f"{TOPK} * compressed"),
            shared=True,
        ),
        "comp_cache": _FFN_INPUTS["comp_cache"],
        "captures": DEEPSEEK_V41_FLASH_ATTN_FRONT.inputs["captures"],
        **_SEAM_WEIGHTS,
        **_ATTN_FRONT_WEIGHTS,
        **_LAYER_FFN_WEIGHTS,
        "capture": _CAPTURE,
        **_HANDOFF,
    },
    outputs=_FFN_OUT,
    layout_variants=_layout_variants(("wqkv", "wqb", "wob"), ("swa_cache", "comp_cache"), moe=True),
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    ranks="tp_size",
    reference=LayerReference(),
    baseline=LayerBaseline(),
)

# the columns an index source's rows see in one launch: SGLang's one-block top-k's (a step within the candidate span)
_SELECT_COLS = 16384
_INDEX_LAYER_AXES = {
    **_FFN_AXES,
    "swa_width": DEEPSEEK_V41_FLASH_ATTN_FRONT.axes["swa_width"],
    "n_plane_pages": _COMP_AXES["n_plane_pages"],
    "max_pages": axis("The index page table's width.", 1, 2**15, is_var=True, any_size=True),
}
_SELECTION_INPUTS = {
    "page_table": _tensor(
        "Each row's index pages, 64 columns a page: a row's scores read its request's first row's, its selected columns'"
        " slots its own row's (a request's rows alike, as SGLang's).",
        ("n_tokens", "max_pages"),
        _I32,
        IntRangeDistribution(lo=0, hi="n_plane_pages - 1"),
        shared=True,
    ),
    "seq_lens": _tensor(
        f"The columns each row sees (its compressed rows), at most {_SELECT_COLS}; drawn as long as the daily e2e's.",
        ("n_tokens",),
        _I32,
        DrawnIntRangeDistribution(
            lo=1,
            hi=f"min(64 * max_pages, {_SELECT_COLS})",
            draw_lo=1,
            draw_hi=f"min(64 * max_pages, {_SERVED_COLS})",
        ),
        shared=True,
    ),
    # the selected columns land in no particular order: a row reads every one it selected
    "topk_lens": _tensor(
        f"The selected rows each row's attention reads: at least its selected columns (SGLang's min(seq_lens, {TOPK})), "
        f"at most {TOPK}.",
        ("n_tokens",),
        _I32,
        IntRangeDistribution(lo=TOPK, hi=TOPK),
        shared=True,
    ),
}
_SELECTION_OUT = {
    "topk_slots": TensorSpec(
        description=(
            f"Each row's top-{TOPK} compressed rows as SGLang's sparse page indices: the slot (page_table[row, col // "
            "64] * 64 + col % 64) of each selected column, -1 past them."
        ),
        shape=("n_tokens", TOPK),
        dtype=_I32,
        # exact, but in any order, and a column whose score is near the row's TOPK-th in place of a taken one
        error_bounds=_EXACT,
    ),
    "topk_raw": TensorSpec(
        description="The selected columns themselves (SGLang's sparse raw indices), in topk_slots' order, -1 past them.",
        shape=("n_tokens", TOPK),
        dtype=_I32,
        error_bounds=_EXACT,
    ),
}
# a fused index source's step: one request's rows, which its scores walk off each key load
_ONE_PIECE_ROWS = attr(
    "The step's rows, one request's (at most 6, one walk piece): they share its page table.",
    1, 2, 3, 4, 5, 6, default=1, param_name="rows_per_request",
)  # fmt: skip
_ONE_PIECE = "n_tokens == rows_per_request"
_SELECTION_DESCRIPTION = (
    "Between the front and the attention, each row's index scores of the columns it sees (seq_lens), "
    "deepseek_v41_flash_index_logits' of the index query the front computed (deepseek_v41_flash_index_query_attn_front's) on "
    "the index plane, then its top-512 columns by score (every column, in order, for a row seeing 512 or fewer) "
    "into topk_raw and their slots into topk_slots, the compressed rows its attention reads (the first topk_lens)."
)

DEEPSEEK_V41_FLASH_INDEX_LAYER = OpContract(
    contract_id="deepseek_v41_flash_index_layer@1.0",
    description=(
        "A DeepSeek-V4.1-Flash index source without a compressor (its keys and compressed rows another layer's), on one "
        "rank of the TP group, as one launch: deepseek_v41_flash_layer with the index query, its top-k selected in it. "
        + _SELECTION_DESCRIPTION
        + " "
        + _SX8_DESCRIPTION
    ),
    op_type="deepseek_v41_flash",
    axes=_INDEX_LAYER_AXES,
    attrs={
        "fold": _FOLD,
        "rows_per_request": _ONE_PIECE_ROWS,
        "page8": _INDEX_ATTRS["page8"],
        "topk": DEEPSEEK_V41_FLASH_ATTN_FFN.attrs["topk"],
        "tp_size": _TP_SIZE,
    },
    constraints=(*_LAYER_CONSTRAINTS, _ONE_PIECE),
    inputs={
        **_STREAM,
        **_STEP,
        "window_slots": _WINDOW["window_slots"],
        "window_lens": _WINDOW["window_lens"],
        "comp_cache": _FFN_INPUTS["comp_cache"].model_copy(update={"present_when": None}),
        **_SEAM_WEIGHTS,
        **_ATTN_FRONT_WEIGHTS,
        **_INDEX_QUERY_WEIGHTS,
        "index_k": _INDEX_QUERY_IN["index_k"],
        "index_k_scale": _INDEX_QUERY_IN["index_k_scale"],
        **_SELECTION_INPUTS,
        **_LAYER_FFN_WEIGHTS,
        **_HANDOFF,
    },
    outputs={**_FFN_OUT, **_SELECTION_OUT},
    layout_variants=_layout_variants(
        ("wqkv", "wqb", "index_wq_b", "wob"), ("swa_cache", "comp_cache"), moe=True
    ),
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    ranks="tp_size",
    reference=IndexLayerReference(),
    baseline=IndexLayerBaseline(),
)

DEEPSEEK_V41_FLASH_COMPRESS_INDEX_LAYER = OpContract(
    contract_id="deepseek_v41_flash_compress_index_layer@1.0",
    description=(
        "A DeepSeek-V4.1-Flash KV source (an index source with its compressor) on one rank of the TP group, as one "
        "launch: deepseek_v41_flash_index_layer, its compressor's writes (deepseek_v41_flash_compress_attn_front's) made before any "
        "key is scored and its attention reads the compressed rows. " + _COMPRESS_DESCRIPTION
    ),
    op_type="deepseek_v41_flash",
    axes={**_INDEX_LAYER_AXES, **_COMP_AXES},
    attrs={
        "fold": _FOLD,
        **_COMPRESS_ATTRS,
        "rows_per_request": _ONE_PIECE_ROWS,
        "page8": _INDEX_ATTRS["page8"],
        "topk": DEEPSEEK_V41_FLASH_ATTN_FFN.attrs["topk"],
        "tp_size": _TP_SIZE,
    },
    # ratio 1 pools no pairs, its rows each their own whatever the request
    constraints=(
        *_LAYER_CONSTRAINTS,
        _ONE_PIECE,
        "ratio == 2 or ring_size == 1",
        "n_comp_positions >= n_positions",
    ),
    inputs={
        **_STREAM,
        **_STEP,
        "positions": DEEPSEEK_V41_FLASH_COMPRESS_ATTN_FRONT.inputs["positions"],
        "window_slots": _WINDOW["window_slots"],
        "window_lens": _WINDOW["window_lens"],
        **_SEAM_WEIGHTS,
        **_ATTN_FRONT_WEIGHTS,
        **_INDEX_QUERY_WEIGHTS,
        **_COMPRESS_INPUTS,
        # the plane is scored: its codes the checkpoint's (a byte of 255 is not a scale)
        "index_k_scale": _tensor(
            "The FP4 index plane's E8M0 scale codes: a key's 4 groups.",
            ("n_plane_pages", 1, 4, 64),
            _U8,
            _E8M0,
            mutable=True,
            error_bounds=_EXACT,
        ),
        **_SELECTION_INPUTS,
        **_LAYER_FFN_WEIGHTS,
        **_HANDOFF,
    },
    outputs={**_FFN_OUT, **_SELECTION_OUT},
    layout_variants=_layout_variants(
        ("wqkv", "wqb", "index_wq_b", "wob"), ("swa_cache", "comp_cache"), moe=True
    ),
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    ranks="tp_size",
    reference=CompressIndexLayerReference(),
    baseline=CompressIndexLayerBaseline(),
)

# ---------------------------------------------------------------- an owed post fused into its reader
_OWED = {
    "x": _STREAM["x"].model_copy(
        update={"description": "The last sublayer's output, the owed post's.", "shape": ("n_tokens", HIDDEN)}
    ),
    "residual": _STREAM["residual"].model_copy(update={"shape": ("n_tokens", HC, HIDDEN)}),
    "post": _STREAM["post"].model_copy(
        update={"description": "The owed post's mix of x into each stream.", "shape": ("n_tokens", HC)}
    ),
    "comb": _STREAM["comb"].model_copy(
        update={
            "description": "The owed post's mix of stream j into stream k at [j, k].",
            "shape": ("n_tokens", HC, HC),
        }
    ),
}
_OWED_DESCRIPTION = (
    "The streams the owed post settles: stream k is ((post_k x + comb_0k r_0) + comb_1k r_1) + ... in f32, each "
    "step an FMA, rounded to bf16 (SGLang's mhc_post)"
)
_SETTLED_OUT = TensorSpec(
    description="The settled streams.",
    shape=("n_tokens", HC, HIDDEN),
    dtype=_BF16,
    error_bounds=tolerance(DType.BFLOAT16),
)
_COMBINED_OUT = TensorSpec(
    description="mhc_combine of the settled streams by pre: sum over k of pre_k times stream k (as rounded), in f32.",
    shape=("n_tokens", HIDDEN),
    dtype=_BF16,
    error_bounds=tolerance(DType.BFLOAT16),
)
_HEAD_PRE = _STREAM["pre"].model_copy(
    update={
        "description": "The head's pre: each settled stream's weight in its combine.",
        "shape": ("n_tokens", HC),
    }
)

DEEPSEEK_V41_FLASH_POST_COMBINE = OpContract(
    contract_id="deepseek_v41_flash_post_combine@1.0",
    description=_OWED_DESCRIPTION
    + "; and their combine by the head's pre (SGLang's mhc_combine), in one launch.",
    op_type="deepseek_v41_flash",
    axes={"n_tokens": _ROW_AXES["n_tokens"]},
    inputs={**_OWED, "pre": _HEAD_PRE},
    outputs={"residual_out": _SETTLED_OUT, "combined": _COMBINED_OUT},
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=PostCombineReference(),
    baseline=PostCombineBaseline(),
)

# DeepSeek-V4.1-Flash's image token (its config's image_token_id)
_IMAGE_TOKEN = 129264
DEEPSEEK_V41_FLASH_POST_GATE = OpContract(
    contract_id="deepseek_v41_flash_post_gate@1.0",
    description=(
        _OWED_DESCRIPTION
        + "; then SGLang's Engram gate on them: each stream k gains its gate times the value "
        "(kv's last block), the gate sigmoid(signed sqrt(max(|dot|, clamp_value))) of dot the scaled dot product of "
        "the RMS-normalized stream, q_weight_k * k_weight_k and the RMS-normalized key k (kv's block k) over "
        "sqrt(5120), in f32; rows whose input id is image_token_id keep their streams (image_tokens)."
    ),
    op_type="deepseek_v41_flash",
    axes={"n_tokens": _ROW_AXES["n_tokens"]},
    attrs={
        "image_tokens": attr(
            "Whether the model has an image token, whose rows bypass the gate.",
            False,
            True,
            default=False,
            param_name="image_tokens",
        ),  # fmt: skip
    },
    inputs={
        **_OWED,
        "kv": _tensor(
            "The Engram's wkv projection of the rows' hashed n-grams: a key per stream, then the value.",
            ("n_tokens", (HC + 1) * HIDDEN),
            _BF16,
        ),
        "q_weight": _weight("The gate's query weight per stream.", (HC, HIDDEN), _BF16),
        "k_weight": _weight("The gate's key weight per stream.", (HC, HIDDEN), _BF16),
        "input_ids": _tensor(
            "Each row's token id; image_token_id's rows keep their streams.",
            ("n_tokens",),
            _I64,
            # drawn about the model's image token (129264, the schema's image_token_id): rows of both kinds
            DrawnIntRangeDistribution(lo=0, hi=2**63 - 1, draw_lo=_IMAGE_TOKEN - 7, draw_hi=_IMAGE_TOKEN),
            present_when="image_tokens",
        ),
        "image_token_id": ScalarSpec(
            description="The image token's id (read when image_tokens).",
            dtype=DType.INT64,
            interval=(0, 2**31),
            default=0,
        ),  # fmt: skip
        "eps": ScalarSpec(
            description="The gate's RMS epsilon.", dtype=DType.FLOAT32, interval=(0.0, 1.0), default=1e-6
        ),
        "clamp_value": ScalarSpec(
            description="The gate's floor on |dot| before its square root.",
            dtype=DType.FLOAT32,
            interval=(0.0, 1.0),
            default=1e-6,
        ),  # fmt: skip
    },
    outputs={
        "out": TensorSpec(
            description="The gated streams.",
            shape=("n_tokens", HC, HIDDEN),
            dtype=_BF16,
            # the norms' and the dot product's sums in other orders, through the gate
            error_bounds=ToleranceBound(absolute_tolerance=2**-7, relative_tolerance=2**-7),
        )
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=PostGateReference(),
    baseline=PostGateBaseline(),
)

CONTRACTS = (
    DEEPSEEK_V41_FLASH_LAYER,
    DEEPSEEK_V41_FLASH_INDEX_LAYER,
    DEEPSEEK_V41_FLASH_COMPRESS_INDEX_LAYER,
    DEEPSEEK_V41_FLASH_ATTN_FRONT,
    DEEPSEEK_V41_FLASH_INDEX_QUERY_ATTN_FRONT,
    DEEPSEEK_V41_FLASH_COMPRESS_ATTN_FRONT,
    DEEPSEEK_V41_FLASH_ATTN_FFN,
    DEEPSEEK_V41_FLASH_INDEX_ATTN_FFN,
    DEEPSEEK_V41_FLASH_INDEX_LOGITS,
    DEEPSEEK_V41_FLASH_INDEX_WALK_PLAN,
    DEEPSEEK_V41_FLASH_POST_COMBINE,
    DEEPSEEK_V41_FLASH_POST_GATE,
)

# ---------------------------------------------------------------- the DSpark draft's Markov block

# DSpark's draft noise key (draft_noise_key of the server's seed 0)
_NOISE_KEY = 0x2D2A9C317E44B1F3

DEEPSEEK_V41_FLASH_MARKOV_BLOCK = OpContract(
    contract_id="deepseek_v41_flash_markov_block@1.0",
    description=(
        "A sampled DSpark draft's Markov block on this rank's shard of the vocabulary (SGLang's draft_markov_block "
        "with the sharded accept), every step of the block in turn. Rank r's columns are the global ids r * shard "
        "on. At step j, sequence s: the bias is this rank's markov_w2 rows times markov_w1's row of the token before "
        "(the anchor, draft_block_ids[s, 0], at step 0), a sum in f32 rounded to bf16 (SGLang's bf16 GEMV); the step "
        "logits are base_logits[s, j] plus it, in f32. A column's key is its step logit where the sequence's "
        "temperature t is 0, else logit / t - log(-log1p(-u)), u = (w + 0.5) * 2^-32 in f32 of the Philox4x32-10 word "
        "w of its global id g: key noise_key (low word first), counter (g // 4, s, j, noise_offset mod 2^32), word "
        "g mod 4. The step's token is the global id of the largest key over every rank's columns (a NaN first, the "
        "lowest id among equals), the same on every rank. noise_offset advances by one a block."
    ),
    op_type="deepseek_v41_flash",
    axes={
        "n_seqs": axis("Sequences in the draft block.", 1, 64, is_var=True),
        "gamma": axis("The block's draft steps.", 1, 16),
        "block": axis(
            "The draft block's ids a sequence: gamma, or gamma + 1 where it does not sample from the anchor.",
            1,
            17,
        ),
        "vocab": axis("The vocabulary: markov_w1's rows.", 4, 2**20),
        "shard": axis("This rank's columns of the vocabulary: vocab / tp_size.", 4, 2**20, multiple_of=4),
        "dim": axis("The Markov rank.", 1, 1024),
    },
    attrs={"tp_size": _TP_SIZE},
    constraints=("block == gamma or block == gamma + 1", "shard * tp_size == vocab"),
    inputs={
        "base_logits": _tensor(
            "The block's base logits on this rank's columns.", ("n_seqs", "gamma", "shard"), _BF16
        ),
        "markov_w1": _weight(
            "The Markov head's embedding of the token before.",
            ("vocab", "dim"),
            _BF16,
            LecunNormalDistribution(fan_in="dim"),
            shared=True,
        ),
        "markov_w2": _weight(
            "This rank's rows of the Markov head's projection: its columns' (markov_w2[rank * shard:][:shard]).",
            ("shard", "dim"),
            _BF16,
            LecunNormalDistribution(fan_in="dim"),
        ),
        "draft_block_ids": _tensor(
            "The draft block's ids: each sequence's anchor (the token step 0 follows) at column 0.",
            ("n_seqs", "block"),
            _I64,
            IntRangeDistribution(lo=0, hi="vocab - 1"),
            shared=True,
        ),
        "temperatures": _tensor(
            "Each sequence's sampling temperature, >= 0; 0 takes the largest step logit.",
            ("n_seqs",),
            _FP32,
            # sampled and greedy sequences both, the greedy ones anywhere; a block of one sequence sampled
            NonnegativeWithZerosDistribution(zeros="n_seqs // 2"),
            shared=True,
        ),
        "noise_offset": _tensor(
            "The draft noise's counter: its low word is the block's; advanced by one.",
            (1,),
            _I64,
            IntRangeDistribution(lo=0, hi=2**40),
            shared=True,
            mutable=True,
            error_bounds=_EXACT,
        ),
        "noise_key": ScalarSpec(
            description="The draft noise's Philox key (DSpark's draft_noise_key).",
            dtype=DType.INT64,
            interval=(0, 2**63 - 1),
            default=_NOISE_KEY,
        ),
    },
    outputs={
        "tokens": TensorSpec(
            description="Each sequence's draft token a step, every rank's alike.",
            shape=("n_seqs", "gamma"),
            dtype=_I64,
            error_bounds=_EXACT,
        ),
        "step_logits": TensorSpec(
            description="The step logits on this rank's columns, f32.",
            shape=("n_seqs", "gamma", "shard"),
            dtype=_FP32,
            # the bias's f32 sum in another order: a bf16 rounding of it apart now and then
            error_bounds=ToleranceBound(absolute_tolerance=2**-8, relative_tolerance=0),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="tp_size",
    reference=MarkovBlockReference(),
    baseline=MarkovBlockBaseline(),
)

CONTRACTS = (*CONTRACTS, DEEPSEEK_V41_FLASH_MARKOV_BLOCK)

# ---------------------------------------------------------------- a DSpark verify step's head; the Engram layers' wkv

# the checkpoint's engram_compressed_vocab_size: EngramHasher's token map's ids are below it, and a multiplier at
# most (2**63 - 1) // it, so a compressed id times a multiplier fits int64 (compute_hash_multipliers bounds them so)
_COMPRESSED_VOCAB = 99092
_MULTIPLIER = (2**63 - 1) // _COMPRESSED_VOCAB
# the hash ids a benchmark draws: primes and offsets up to either shard's rows, two tables' worth of ids, so about
# half of a call's ids fall outside this rank's rows
_TABLE_IDS = "min(table_rows0, table_rows1)"


def _engram_table(k):
    return {
        f"table{k}": _weight(
            f"This rank's rows of hash layer {k}'s Engram table, global rows row_start{k} on: a hash id's row, E4M3. "
            "Its address may be host memory mapped for the device (SGLang's host-placed tables).",
            (f"table_rows{k}", ENGRAM_DIM),
            _FP8,
        ),
        f"table{k}_scale": _weight(
            f"table{k}'s E8M0 scale codes, a code per {ENGRAM_BLOCK} values of a row (0: 2^-127).",
            (f"table_rows{k}", ENGRAM_DIM // ENGRAM_BLOCK),
            _U8,
            _E8M0,
        ),
        f"row_start{k}": ScalarSpec(
            description=f"The global row of table{k}'s first row.",
            dtype=DType.INT64,
            interval=(0, 2**40),
            default=0,
        ),
    }


DEEPSEEK_V41_FLASH_VERIFY_HEAD = OpContract(
    contract_id="deepseek_v41_flash_verify_head@1.0",
    description=(
        "A DSpark verify step's head on one rank of the TP group: each token's embedding row broadcast to the "
        f"{HC} mHC streams (embed, then hc_broadcast), and each Engram hash layer's rows of the token's "
        f"{ENGRAM_COLS} hash columns, SGLang's EngramHasher hash ids in MODE_VERIFY (rows_per_request rows a "
        "request, req_slots its history row, nothing committed), each id's table row where this rank's rows of the "
        "table hold it, dequantized to bf16 (engram_gather), else zeros. Hash layer k reads table k."
    ),
    op_type="deepseek_v41_flash",
    axes={
        "n_tokens": _ROW_AXES["n_tokens"],
        "n_requests": axis("Requests in the step.", 1, MAX_ROWS, is_var=True),
        "vocab": axis(
            "Rows of the embedding table and entries of the token map: the vocabulary.",
            1,
            2**20,
            is_var=True,
            any_size=True,
        ),
        "n_slots": axis("Rows of the hash history: the request slots.", 1, 2**16, is_var=True, any_size=True),
        "table_rows0": axis("Rows of table0.", 1, 2**31, is_var=True, any_size=True),
        "table_rows1": axis("Rows of table1.", 1, 2**31, is_var=True, any_size=True),
    },
    attrs={
        "rows_per_request": attr(
            "A request's rows: DSpark's draft tokens a request (spec_info.draft_token_num).",
            6,
            1,
            2,
            3,
            4,
            5,
            7,
            8,
            default=6,
            param_name="rows_per_request",
        ),  # fmt: skip
        "image_tokens": attr(
            "Whether the model has an image token (EngramHasher.image_token_id), which blocks the hash's look-back.",
            False,
            True,
            default=False,
            param_name="image_tokens",
        ),  # fmt: skip
    },
    constraints=("n_tokens == n_requests * rows_per_request", "n_slots >= n_requests"),
    inputs={
        "input_ids": _tensor(
            "Each row's token id.", ("n_tokens",), _I64, IntRangeDistribution(lo=0, hi="vocab - 1")
        ),
        "positions": _tensor(
            "Each row's position: a request's rows at consecutive positions; a look-back past position 0 is blocked.",
            ("n_tokens",),
            _I64,
            RequestBlockPositionsDistribution(lo=0, hi=2**31 - 1, group="rows_per_request"),
        ),
        "req_slots": _tensor(
            "Each request's slot: its row of the history (req_pool_indices).",
            ("n_requests",),
            _I64,
            IntRangeDistribution(lo=0, hi="n_slots - 1", distinct=True),
        ),
        "history": _tensor(
            f"EngramHasher.history: each slot's {ENGRAM_NGRAM - 1} token ids before the step, oldest first.",
            ("n_slots", ENGRAM_NGRAM - 1),
            _I32,
            IntRangeDistribution(lo=0, hi="vocab - 1"),
        ),
        "token_map": _weight(
            "EngramHasher.token_map: each token id's id in the compressed vocabulary.",
            ("vocab",),
            _I64,
            IntRangeDistribution(lo=0, hi=_COMPRESSED_VOCAB - 1),
        ),
        "multipliers": _weight(
            "EngramHasher.multipliers: each hash layer's multiplier a shift.",
            (ENGRAM_LAYERS, ENGRAM_NGRAM),
            _I64,
            IntRangeDistribution(lo=1, hi=_MULTIPLIER),
        ),
        "primes": _weight(
            "EngramHasher.primes: each hash layer's bucket count an n-gram size (2 .. n) and head.",
            (ENGRAM_LAYERS, ENGRAM_NGRAM - 1, ENGRAM_HEADS),
            _I64,
            DrawnIntRangeDistribution(lo=1, hi=2**40, draw_lo=1, draw_hi=_TABLE_IDS),
        ),
        "offsets": _weight(
            "EngramHasher.offsets: each hash layer's first row a hash column.",
            (ENGRAM_LAYERS, ENGRAM_COLS),
            _I64,
            DrawnIntRangeDistribution(lo=0, hi=2**40, draw_lo=0, draw_hi=_TABLE_IDS),
        ),
        "embedding": _weight("The whole embedding table.", ("vocab", HIDDEN), _BF16),
        **_engram_table(0),
        **_engram_table(1),
        "pad_id": ScalarSpec(
            description="EngramHasher.pad_id: a blocked shift's compressed id.",
            dtype=DType.INT64,
            interval=(0, _COMPRESSED_VOCAB - 1),
            default=0,
        ),
        "image_token_id": ScalarSpec(
            description="The image token's id, below vocab (read when image_tokens).",
            dtype=DType.INT64,
            interval=(0, 2**31),
            default=0,
        ),
        "mm_pad_shift": ScalarSpec(
            description="An id at or past it is a multimodal pad, read as the image token (MM_PAD_SHIFT_VALUE; read "
            "when image_tokens).",
            dtype=DType.INT64,
            interval=(1, 2**31),
            default=1_000_000,
        ),
    },
    outputs={
        "streams": TensorSpec(
            description="Each token's embedding row in each stream.",
            shape=("n_tokens", HC, HIDDEN),
            dtype=_BF16,
            error_bounds=_EXACT,
        ),
        "rows": TensorSpec(
            description="Each hash layer's rows of the tokens' hash columns this rank holds, zeros elsewhere.",
            shape=(ENGRAM_LAYERS, "n_tokens", ENGRAM_COLS, ENGRAM_DIM),
            dtype=_BF16,
            error_bounds=_EXACT,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=VerifyHeadReference(),
    baseline=VerifyHeadBaseline(),
)

DEEPSEEK_V41_FLASH_ENGRAM_KV = OpContract(
    contract_id="deepseek_v41_flash_engram_kv@1.0",
    description=(
        "Every Engram layer's wkv projection of a step's staged rows over the TP group: each rank its rows of each "
        f"layer's wkv (w: layer 0's n_local, then layer 1's), the {ENGRAM_N} output columns of a layer rank r's "
        "n_local from r * n_local; out on every rank every layer's x times its whole wkv, the E4M3 weight at its "
        "32 x 32 block's E8M0 scale, in f32, rounded to bf16. x as it is: the staged rows are dequantized table rows, "
        "which SGLang's MXFP8 quantization of the GEMM's input keeps exactly."
    ),
    op_type="deepseek_v41_flash",
    axes={
        "n_tokens": axis("Rows of the step: its tokens.", 1, 16, is_var=True),
        "n_local": derived_axis("A layer's output columns on a rank.", f"{ENGRAM_N} // tp_size"),
        "w_rows": derived_axis(
            "This rank's rows of the layers' wkv.", f"{ENGRAM_LAYERS * ENGRAM_N} // tp_size"
        ),
        "w_row_blocks": derived_axis(
            "32-blocks of w's rows.", f"{ENGRAM_LAYERS * ENGRAM_N} // tp_size // 32"
        ),
    },
    attrs={"tp_size": _TP_SIZE},
    constraints=(f"{ENGRAM_N} % (64 * tp_size) == 0",),
    inputs={
        "x": _tensor(
            "Each Engram layer's staged rows of the step: a token's hash columns' table rows, flat.",
            (ENGRAM_LAYERS, "n_tokens", ENGRAM_K),
            _BF16,
            shared=True,
        ),
        **_mxfp8_linear(
            "w",
            "This rank's rows of each Engram layer's wkv",
            "w_rows",
            ENGRAM_K,
            "w_row_blocks",
            ENGRAM_K // 32,
        ),
    },
    outputs={
        "out": TensorSpec(
            description="Each layer's projection: a key per stream, then the value.",
            shape=(ENGRAM_LAYERS, "n_tokens", ENGRAM_N),
            dtype=_BF16,
            # the K sums in another order
            error_bounds=tolerance(DType.BFLOAT16),
        )
    },
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=_layout_facts("row_major")),
            "shuffled_16x16": LayoutVariant(
                layouts={"w": Preshuffle(tile=(16, 16))}, detect_facts=_layout_facts("shuffled_16x16")
            ),
        }
    ),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="tp_size",
    reference=EngramKvReference(),
    baseline=EngramKvBaseline(),
)

CONTRACTS = (*CONTRACTS, DEEPSEEK_V41_FLASH_VERIFY_HEAD, DEEPSEEK_V41_FLASH_ENGRAM_KV)

# ---------------------------------------------------------------- a DSpark verify step's end

DEEPSEEK_V41_FLASH_TARGET_TAIL = OpContract(
    contract_id="deepseek_v41_flash_target_tail@1.0",
    description=(
        "The end of a DSpark target verify on this rank of the TP group, from its last layer to the step's accept, in "
        "one launch: deepseek_v41_flash_post_combine's streams and combine; hidden, the combine's RMS norm (combined / "
        "sqrt(mean(combined^2) + norm_eps) in f32 times norm_weight, rounded once to bf16); target_predict, "
        "dspark_shard_argmax's index of the ranks' logits, each hidden * lm_head_weight^T in bf16 (the inner product "
        "in f32, rounded once); then dspark_verify_tail on it. The logits are an argmax's operand alone: the op "
        "writes none. The index is the one of the logits as torch.matmul sums them on the device. The group's calls "
        "are one sequence, as dspark_shard_argmax's."
    ),
    op_type="deepseek_v41_flash",
    axes={
        "n_tokens": _ROW_AXES["n_tokens"],
        "n_cols": DSPARK_SHARD_ARGMAX.axes["n_cols"],
        **DSPARK_VERIFY_TAIL.axes,
    },
    attrs={"tp_size": _TP_SIZE, **DSPARK_VERIFY_TAIL.attrs},
    constraints=("n_tokens == n_reqs * width", *DSPARK_VERIFY_TAIL.constraints),
    inputs={
        # the residual, the captures and the head's inputs are every rank's alike
        **{k: v.model_copy(update={"shared": True}) for k, v in {**_OWED, "pre": _HEAD_PRE}.items()},
        "norm_weight": _weight("The final norm's weight.", (HIDDEN,), _BF16, shared=True),
        "lm_head_weight": _weight(
            "This rank's rows of the LM head: its columns' of the vocabulary, rank * n_cols on.",
            ("n_cols", HIDDEN),
            _BF16,
            LecunNormalDistribution(fan_in=HIDDEN),
        ),
        **{
            k: v.model_copy(update={"shared": True})
            for k, v in DSPARK_VERIFY_TAIL.inputs.items()
            if k != "target_predict"
        },
        "pad": DSPARK_SHARD_ARGMAX.inputs["pad"],
        "norm_eps": ScalarSpec(
            description="The final norm's epsilon.", dtype=DType.FLOAT32, interval=(0.0, 1.0), default=1e-20
        ),
    },
    outputs={
        "residual_out": _SETTLED_OUT,
        "hidden": TensorSpec(
            description="The final norm of the settled streams' combine: the LM head's input.",
            shape=("n_tokens", HIDDEN),
            dtype=_BF16,
            error_bounds=tolerance(DType.BFLOAT16),
        ),
        "target_predict": TensorSpec(
            description="The target's argmax at each verified token, the same on every rank.",
            shape=("n_reqs", "width"),
            dtype=_I64,
            error_bounds=_EXACT,
        ),
        **DSPARK_VERIFY_TAIL.outputs,
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="tp_size",
    reference=TargetTailReference(),
    baseline=TargetTailBaseline(),
)

CONTRACTS = (*CONTRACTS, DEEPSEEK_V41_FLASH_TARGET_TAIL)

# ---------------------------------------------------------------- the same with the draft's KV
_TAIL, _COMMIT = DEEPSEEK_V41_FLASH_TARGET_TAIL, DEEPSEEK_V41_DRAFT_COMMIT
DEEPSEEK_V41_FLASH_TARGET_END = OpContract(
    contract_id="deepseek_v41_flash_target_end@1.0",
    description=(
        "deepseek_v41_flash_target_tail and the draft's KV of the rows its accept commits in one launch on this rank "
        "of the TP group: deepseek_v41_draft_commit with captured as its hidden, kv_eps as its eps and the tail's "
        "gated_commit_lens as its commit_lens. The group's calls are one sequence, as deepseek_v41_flash_target_tail's."
    ),
    op_type="deepseek_v41_flash",
    axes={**{k: v for k, v in _COMMIT.axes.items() if k != "n_requests"}, **_TAIL.axes},
    attrs={**_COMMIT.attrs, **_TAIL.attrs},
    constraints=(*_TAIL.constraints, "rows_per_request == width"),
    inputs={
        **_TAIL.inputs,
        "captured": _COMMIT.inputs["hidden"],
        **{k: v for k, v in _COMMIT.inputs.items() if k not in ("hidden", "commit_lens", "eps")},
        "kv_eps": _COMMIT.inputs["eps"],
    },
    outputs={**_TAIL.outputs, **_COMMIT.outputs},
    layout_variants=_COMMIT.layout_variants,
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="tp_size",
    reference=TargetEndReference(),
    baseline=TargetEndBaseline(),
)

CONTRACTS = (*CONTRACTS, DEEPSEEK_V41_FLASH_TARGET_END)

# ---------------------------------------------------------------- a DSpark draft step's end

_MARKOV = DEEPSEEK_V41_FLASH_MARKOV_BLOCK
DEEPSEEK_V41_FLASH_DRAFT_TAIL = OpContract(
    contract_id="deepseek_v41_flash_draft_tail@1.0",
    description=(
        "The end of a sampled DSpark draft step on this rank of the TP group, from its last stage to the ids to "
        "verify, in one launch: deepseek_v41_flash_post_combine's streams and combine; hidden, the combine's RMS norm "
        "(combined / sqrt(mean(combined^2) + norm_eps) in f32 times norm_weight, rounded once to bf16); then "
        "deepseek_v41_flash_markov_block on this rank's base logits, hidden * lm_head_weight^T in bf16 (the inner "
        "product in f32, rounded once), as torch.matmul sums them on the device; block_ids, each sequence's anchor "
        "and its tokens. The base logits are an operand alone: the op writes none. The step logits are written where "
        "a sequence's temperature is not 0; a greedy sequence's are nobody's to read, and may be left as they were. "
        "The group's calls are one sequence, as deepseek_v41_flash_markov_block's."
    ),
    op_type="deepseek_v41_flash",
    axes={
        "n_tokens": _ROW_AXES["n_tokens"],
        **_MARKOV.axes,
        "width": derived_axis("A sequence's ids to verify: its anchor and its tokens.", "gamma + 1"),
    },
    attrs=_MARKOV.attrs,
    constraints=("n_tokens == n_seqs * gamma", *_MARKOV.constraints),
    inputs={
        # the residual, the captures and the head's inputs are every rank's alike
        **{k: v.model_copy(update={"shared": True}) for k, v in {**_OWED, "pre": _HEAD_PRE}.items()},
        "norm_weight": _weight("The draft's final norm's weight.", (HIDDEN,), _BF16, shared=True),
        "lm_head_weight": _weight(
            "This rank's rows of the LM head: its columns' of the vocabulary, rank * shard on.",
            ("shard", HIDDEN),
            _BF16,
            LecunNormalDistribution(fan_in=HIDDEN),
        ),
        **{k: v for k, v in _MARKOV.inputs.items() if k not in ("base_logits", "temperatures")},
        "temperatures": _tensor(
            "Each sequence's sampling temperature, >= 0; 0 takes the largest step logit.",
            ("n_seqs",),
            _FP32,
            # greedy sequences, a lone one too: the path that bounds the logits in place of computing them
            NonnegativeWithZerosDistribution(zeros="(n_seqs + 1) // 2"),
            shared=True,
        ),
        "norm_eps": ScalarSpec(
            description="The final norm's epsilon.", dtype=DType.FLOAT32, interval=(0.0, 1.0), default=1e-20
        ),
    },
    outputs={
        "residual_out": _SETTLED_OUT,
        "combined": _COMBINED_OUT,
        "hidden": TensorSpec(
            description="The final norm of the settled streams' combine: the LM head's input.",
            shape=("n_tokens", HIDDEN),
            dtype=_BF16,
            error_bounds=tolerance(DType.BFLOAT16),
        ),
        **_MARKOV.outputs,
        "block_ids": TensorSpec(
            description="Each sequence's anchor, then its tokens: the ids the target verifies.",
            shape=("n_seqs", "width"),
            dtype=_I64,
            error_bounds=_EXACT,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="tp_size",
    reference=DraftTailReference(),
    baseline=DraftTailBaseline(),
)

CONTRACTS = (*CONTRACTS, DEEPSEEK_V41_FLASH_DRAFT_TAIL)

# ---------------------------------------------------------------- a DSpark verify step's start

_START_SCALARS = ("row_start0", "row_start1", "pad_id", "image_token_id", "mm_pad_shift")
_META, _HEAD, _KV = DEEPSEEK_V41_VERIFY_METADATA, DEEPSEEK_V41_FLASH_VERIFY_HEAD, DEEPSEEK_V41_FLASH_ENGRAM_KV


def _of_every_rank(specs):
    return {k: v.model_copy(update={"shared": True}) for k, v in specs.items()}


DEEPSEEK_V41_FLASH_VERIFY_START = OpContract(
    contract_id="deepseek_v41_flash_verify_start@1.0",
    description=(
        "The start of a DSpark target verify on this rank of the TP group, up to its first layer, in one launch: "
        "deepseek_v41_verify_metadata's tensors, row_values with row_stride columns, those past the step's rows "
        "zeros; deepseek_v41_flash_verify_head's streams, req_pool_indices its req_slots; and out, "
        "deepseek_v41_flash_engram_kv's projection of the Engram layers' rows, which the op does not write. Of those "
        f"rows hash column j is rank j // ({ENGRAM_COLS} // tp_size)'s to look up, as SGLang shards the tables: its "
        "id's row where that rank's rows of the table hold it, else zeros. The group's calls are one sequence, as "
        "deepseek_v41_flash_engram_kv's."
    ),
    op_type="deepseek_v41_flash",
    axes={
        **_META.axes,
        **_HEAD.axes,
        **_KV.axes,
        "n_tokens": _META.axes["n_tokens"],
        "n_requests": _META.axes["n_requests"],
        "row_stride": axis(
            "Columns of row_values: the step's rows, padded to a multiple of 4, so each of its rows starts on 16 B.",
            4,
            2**13,
            multiple_of=4,
            is_var=True,
            any_size=True,
        ),
    },
    attrs={"image_tokens": _HEAD.attrs["image_tokens"], **_META.attrs, **_KV.attrs},
    constraints=(
        *_META.constraints,
        *_KV.constraints,
        "row_stride == ceil_div(n_tokens, 4) * 4",
        f"{ENGRAM_COLS} % tp_size == 0",
    ),
    inputs={
        **_of_every_rank(_META.inputs),
        "req_pool_indices": _tensor(
            "Each request's slot: its row of req_to_token and of the history.",
            ("n_requests",),
            _I64,
            IntRangeDistribution(lo=0, hi="min(n_req_slots, n_slots) - 1"),
            shared=True,
        ),
        **{
            # the tables are this rank's rows, the rest every rank's
            k: v
            if k.startswith(("table0", "table1")) or k in _START_SCALARS
            else v.model_copy(update={"shared": True})
            for k, v in _HEAD.inputs.items()
            if k != "req_slots"
        },
        **{k: v for k, v in _KV.inputs.items() if k != "x"},
    },
    outputs={
        **_META.outputs,
        "row_values": _META.outputs["row_values"].model_copy(update={"shape": (14, "row_stride")}),
        "streams": _HEAD.outputs["streams"],
        **_KV.outputs,
    },
    layout_variants=_KV.layout_variants,
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="tp_size",
    reference=VerifyStartReference(),
    baseline=VerifyStartBaseline(),
)

CONTRACTS = (*CONTRACTS, DEEPSEEK_V41_FLASH_VERIFY_START)
