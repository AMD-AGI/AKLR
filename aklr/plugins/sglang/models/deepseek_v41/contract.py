# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1's ops on SGLang's HIP path:

- the mHC sublayer boundary, as sglang's ``_hc_boundary_partials`` runs it
  (``kernels/ops/layernorm/mhc_boundary_hip.py``): the pending hc_post of the sublayer output onto the residual
  copies (with post), the collapse of the copies by the previous pre, and the split-K partials of the mixing
  statistics the following norm launch reduces;
- the mHC mixing coefficients, as sglang's ``hc_mix_reduce_sinkhorn_vec`` computes them: the reduce of the
  boundary's partials and the sinkhorn of the copies' mix, which sglang runs inside the next norm's launch or
  alone;
- the grouped output-LoRA projection (wo_a) on gfx950, as sglang's ``wo_a_fp8_grid_matmul`` runs it when wo_b
  takes MXFP8 activations: each group's slice of the attention output times its wo_a block, rounded to bf16, then
  quantized per 32 columns to fp8 e4m3 with a ue8m0 scale, wo_b's operand;
- DeepSeek-V4.1-Flash's DSpark step on the dsv4 HIP radix backend: a verify's and a draft block's attention
  metadata with their SWA write slots, each in one launch where sglang runs tens
  (``make_forward_metadata_from_raw_verify``, ``init_forward_metadata_dspark_draft_block``; for a 5-row draft graph
  with the draft monokernel, ``deepseek_v41_draft_head`` also writes its 16 B-aligned row values and broadcast token
  embeddings in that launch), and a verify's committed KV into the three draft stages' SWA caches in one launch
  (sglang's ``committed_swa_locations`` and a ``fused_k_norm_rope_flashmla`` per stage); on gfx950 also from the
  target hidden itself, main_proj, main_norm and the stages' wkv in that launch, main_proj split over the TP group."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    Deepseekv4Fp8KvCacheDistribution,
    Deepseekv4KvPages,
    DrawnIntRangeDistribution,
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    LecunNormalDistribution,
    LogUniformDistribution,
    Preshuffle,
    SqnrBound,
    StridedRows,
    ToleranceBound,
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
from aklr.plugins.sglang.models.deepseek_v41.baseline import (
    DraftBlockMetadataBaseline,
    DraftCommitBaseline,
    DraftHeadBaseline,
    DraftInjectBaseline,
    HcBoundaryBaseline,
    HcSinkhornBaseline,
    VerifyMetadataBaseline,
    WoAMxfp8Baseline,
)
from aklr.plugins.sglang.models.deepseek_v41.reference import (
    DRAFT_HIDDEN,
    DRAFT_KV,
    DRAFT_STAGES,
    RECORD,
    DraftBlockMetadataReference,
    DraftCommitReference,
    DraftHeadReference,
    DraftInjectReference,
    HcBoundaryReference,
    HcSinkhornReference,
    VerifyMetadataReference,
    WoAMxfp8Reference,
)

__all__ = [
    "CONTRACTS",
    "DEEPSEEK_V41_DRAFT_BLOCK_METADATA",
    "DEEPSEEK_V41_DRAFT_COMMIT",
    "DEEPSEEK_V41_DRAFT_HEAD",
    "DEEPSEEK_V41_DRAFT_INJECT",
    "DEEPSEEK_V41_HC_BOUNDARY",
    "DEEPSEEK_V41_HC_BOUNDARY_POST",
    "DEEPSEEK_V41_HC_SINKHORN",
    "DEEPSEEK_V41_VERIFY_METADATA",
    "DEEPSEEK_V41_WO_A_MXFP8",
]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_F32 = DTypeSpec(any_of=(DType.FLOAT32,))
_FINITE = FiniteDistribution()
_ROW_MAJOR = LayoutVariantsSpec(by_name={"row_major": LayoutVariant()})

# --- mHC boundary ---------------------------------------------------------------------------------------------

_EXACT_BF16 = ToleranceBound(absolute_tolerance=1e-2, relative_tolerance=1e-2)
_PARTIALS = ToleranceBound(absolute_tolerance=1e-3, relative_tolerance=1e-4)

_BOUNDARY_AXES = {
    "n_tokens": axis("Rows in this call.", 1, 65536, is_var=True),
    "hc_mult": axis("Residual copies: 4.", 4, 4),
    "hidden_size": axis("Hidden size, a multiple of the slice width.", 64, 65536, multiple_of=64),
    "n_mix": axis("Mixing coefficients per row: (2 + hc_mult) * hc_mult.", 24, 24),
    "n_slices": axis(
        "Partials per row: hidden columns of every copy in slices of hidden_size // n_slices.", 1, 4096
    ),
    "flat_size": derived_axis("Columns of hc_fn: hc_mult * hidden_size.", "hc_mult * hidden_size"),
}
_RESIDUAL = TensorSpec(
    description="The residual copies.",
    shape=("n_tokens", "hc_mult", "hidden_size"),
    dtype=_BF16,
    distribution=_FINITE,
)
_PRE = TensorSpec(
    description="The previous pre: each copy's collapse weight.",
    shape=("n_tokens", "hc_mult"),
    dtype=_F32,
    distribution=_FINITE,
)
_HC_FN = TensorSpec(
    description="The mixing projection, fp32.",
    shape=("n_mix", "flat_size"),
    dtype=_F32,
    distribution=_FINITE,
    lifetime="weight",
)
_Y = TensorSpec(
    description="The collapse sum_k pre[k] * copy_k (fp32 in copy order), bf16.",
    shape=("n_tokens", "hidden_size"),
    dtype=_BF16,
    error_bounds=_EXACT_BF16,
)
_PART_MIX = TensorSpec(
    description="Per slice s: sum over its columns of every copy of copy * hc_fn, fp32.",
    shape=("n_slices", "n_tokens", "n_mix"),
    dtype=_F32,
    error_bounds=_PARTIALS,
)
_PART_SQ = TensorSpec(
    description="Per slice s: sum over its columns of every copy of copy**2, fp32.",
    shape=("n_slices", "n_tokens"),
    dtype=_F32,
    error_bounds=_PARTIALS,
)

DEEPSEEK_V41_HC_BOUNDARY = OpContract(
    contract_id="deepseek_v41_hc_boundary@1.0",
    description=(
        "With no pending post: y = sum_k pre_prev[k] * residual[:, k] in fp32 (copy order), rounded to bf16; per "
        "slice s of n_slices over the hidden columns, part_mix[s] = sum_k residual[:, k, slice] hc_fn[:, k * H + "
        "slice]^T and part_sq[s] = sum_k sum residual[:, k, slice]**2, fp32."
    ),
    op_type="deepseek_v41",
    axes=_BOUNDARY_AXES,
    constraints=("hidden_size % n_slices == 0",),
    inputs={"residual": _RESIDUAL, "pre_prev": _PRE, "hc_fn": _HC_FN},
    outputs={"y": _Y, "part_mix": _PART_MIX, "part_sq": _PART_SQ},
    layout_variants=_ROW_MAJOR,
    reference=HcBoundaryReference(),
    baseline=HcBoundaryBaseline(),
)

DEEPSEEK_V41_HC_BOUNDARY_POST = OpContract(
    contract_id="deepseek_v41_hc_boundary_post@1.0",
    description=(
        "With the pending post of x: residual_out[:, k] = post[k] * x + sum_j comb[j, k] * residual[:, j] (fp32, "
        "multiplies and adds in that order, none contracted), rounded to bf16; then y, part_mix and part_sq as "
        "deepseek_v41_hc_boundary's on residual_out."
    ),
    op_type="deepseek_v41",
    axes=_BOUNDARY_AXES,
    constraints=("hidden_size % n_slices == 0",),
    inputs={
        "x": TensorSpec(
            description="The sublayer's output rows.",
            shape=("n_tokens", "hidden_size"),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "residual": _RESIDUAL,
        "post": TensorSpec(
            description="The pending post per copy.",
            shape=("n_tokens", "hc_mult"),
            dtype=_F32,
            distribution=_FINITE,
        ),
        "comb": TensorSpec(
            description="The pending comb, [j, k] mixes copy j into copy k.",
            shape=("n_tokens", "hc_mult", "hc_mult"),
            dtype=_F32,
            distribution=_FINITE,
        ),
        "pre_prev": _PRE,
        "hc_fn": _HC_FN,
    },
    outputs={
        "residual_out": TensorSpec(
            description="The residual copies after the post, bf16.",
            shape=("n_tokens", "hc_mult", "hidden_size"),
            dtype=_BF16,
            error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
        ),
        "y": _Y,
        "part_mix": _PART_MIX,
        "part_sq": _PART_SQ,
    },
    layout_variants=_ROW_MAJOR,
    reference=HcBoundaryReference(),
    baseline=HcBoundaryBaseline(),
)

# --- mHC coefficients -----------------------------------------------------------------------------------------

# fp32 against the float64 reference: the sums over the slices and the sinkhorn's normalisations round apart
_COEFFICIENTS = ToleranceBound(absolute_tolerance=1e-5, relative_tolerance=1e-5)

DEEPSEEK_V41_HC_SINKHORN = OpContract(
    contract_id="deepseek_v41_hc_sinkhorn@1.0",
    description=(
        "mix = sum_s part_mix[s], sq = sum_s part_sq[s]; r = 1 / sqrt(sq / k + rms_eps); "
        "pre = sigmoid(mix[:, :hc] * r * hc_scale[0] + hc_base[:hc]) + hc_eps; "
        "post = 2 * sigmoid(mix[:, hc:2hc] * r * hc_scale[1] + hc_base[hc:2hc]); "
        "c = mix[:, 2hc:] * r * hc_scale[2] + hc_base[2hc:] as [hc, hc]; comb = softmax(c) over its last axis + hc_eps, "
        "divided by its column sums + hc_eps; then sinkhorn_iters - 1 times its row sums + hc_eps, then its column "
        "sums + hc_eps, divide it. fp32."
    ),
    op_type="deepseek_v41",
    axes={
        "n_tokens": axis("Rows in this call.", 1, 65536, is_var=True),
        "hc_mult": axis("Residual copies: 4.", 4, 4),
        "n_mix": axis("Mixing statistics per row: (2 + hc_mult) * hc_mult.", 24, 24),
        "n_slices": axis("Partials per row, by hidden slice.", 1, 4096),
    },
    attrs={
        "sinkhorn_iters": attr(
            "Sinkhorn iterations.", 20, default=20, param_name="sinkhorn_iters", abbrev="iters"
        ),
    },
    inputs={
        "part_mix": TensorSpec(
            description="Per slice s: the mixing statistics of its columns of every copy.",
            shape=("n_slices", "n_tokens", "n_mix"),
            dtype=_F32,
            distribution=_FINITE,
        ),
        "part_sq": TensorSpec(
            description="Per slice s: the sum of squares of its columns of every copy.",
            shape=("n_slices", "n_tokens"),
            dtype=_F32,
            distribution=LogUniformDistribution(log2_lo=4, log2_hi=10),
        ),
        "hc_scale": TensorSpec(
            description="The scales of pre, post and comb's statistics.",
            shape=(3,),
            dtype=_F32,
            distribution=LogUniformDistribution(log2_lo=-4, log2_hi=0),
            lifetime="weight",
        ),
        "hc_base": TensorSpec(
            description="The biases of pre, post and comb.",
            shape=("n_mix",),
            dtype=_F32,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "rms_eps": ScalarSpec(
            description="Added to the copies' mean square.",
            dtype=DType.FLOAT32,
            interval=(0.0, 1.0),
            default=1e-6,
        ),
        "hc_eps": ScalarSpec(
            description="Added to pre and to the sinkhorn's sums.",
            dtype=DType.FLOAT32,
            interval=(0.0, 1.0),
            default=1e-6,
        ),
        "k": ScalarSpec(
            description="Columns sq sums over: hc_mult * hidden_size.",
            dtype=DType.INT32,
            interval=(1, 1 << 24),
            default=20480,
        ),
    },
    outputs={
        "pre": TensorSpec(
            description="Each copy's collapse weight.",
            shape=("n_tokens", "hc_mult"),
            dtype=_F32,
            error_bounds=_COEFFICIENTS,
        ),
        "post": TensorSpec(
            description="Each copy's post weight.",
            shape=("n_tokens", "hc_mult"),
            dtype=_F32,
            error_bounds=_COEFFICIENTS,
        ),
        "comb": TensorSpec(
            description="The copies' mix, [j, k] mixing copy j into copy k.",
            shape=("n_tokens", "hc_mult", "hc_mult"),
            dtype=_F32,
            error_bounds=_COEFFICIENTS,
        ),
    },
    layout_variants=_ROW_MAJOR,
    reference=HcSinkhornReference(),
    baseline=HcSinkhornBaseline(),
)

# --- wo_a -----------------------------------------------------------------------------------------------------


def _storage_facts(value: str) -> tuple[LayoutFact, ...]:
    return (LayoutFact(location="arg", name="storage", expected_value=value),)


DEEPSEEK_V41_WO_A_MXFP8 = OpContract(
    contract_id="deepseek_v41_wo_a_mxfp8@1.0",
    description=(
        "y[t, g * o_lora_rank + r] = sum_d o[t, g, d] * wo_a[g, r, d], rounded to bf16, then each 32 "
        "consecutive columns of a row quantized to fp8 e4m3 by the smallest power of two >= their "
        "amax / 448 (amax floored at 1e-10, exponent clamped to [1, 254]): quantized holds y / scale, "
        "clamped to +-448, and scales the scale's ue8m0 exponent byte."
    ),
    op_type="deepseek_v41",
    axes={
        "n_tokens": axis("Tokens in this call.", 1, 65536, is_var=True),
        "n_groups": axis("Output groups on this rank.", 1, 64),
        "o_lora_rank": axis("Columns of a group's projection.", 32, 8192, multiple_of=32),
        "group_dim": axis(
            "The reduction: a group's slice of the attention output.", 128, 65536, multiple_of=128
        ),
        "out_dim": derived_axis("Columns of the output: every group's.", "n_groups * o_lora_rank"),
        "out_blocks": derived_axis(
            "Scales per output row: one per 32 columns.", "n_groups * o_lora_rank // 32"
        ),
    },
    inputs={
        "o": TensorSpec(
            description="The attention output per token, as n_groups slices of group_dim.",
            shape=("n_tokens", "n_groups", "group_dim"),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "wo_a": TensorSpec(
            description="wo_a's weight, one [o_lora_rank, group_dim] block per group.",
            shape=("n_groups", "o_lora_rank", "group_dim"),
            dtype=_BF16,
            distribution=_FINITE,
            lifetime="weight",
        ),
    },
    outputs={
        # Two correct kernels sum in other fp32 orders: a bf16 value can round to its neighbour, and a
        # group's amax can cross a power of two, which halves or doubles its 32 codes. The codes' SQNR
        # bound leaves room for that, a scale may move by one.
        "quantized": TensorSpec(
            description="Each output element over its group's scale, fp8 e4m3.",
            shape=("n_tokens", "out_dim"),
            dtype=DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,)),
            error_bounds=SqnrBound(min_sqnr_db=25.0),
        ),
        "scales": TensorSpec(
            description="The ue8m0 exponent byte of each 32 columns' scale: scale = 2**(byte - 127).",
            shape=("n_tokens", "out_blocks"),
            dtype=DTypeSpec(any_of=(DType.UINT8,)),
            error_bounds=ToleranceBound(absolute_tolerance=1, relative_tolerance=0),
        ),
    },
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=_storage_facts("row_major")),
            # sglang's o: rows that may lie apart in a wider buffer
            "strided_rows": LayoutVariant(
                layouts={"o": StridedRows()}, detect_facts=_storage_facts("strided_rows")
            ),
        }
    ),
    reference=WoAMxfp8Reference(),
    baseline=WoAMxfp8Baseline(),
)

# --- DSpark step metadata -------------------------------------------------------------------------------------

_I32 = DTypeSpec(any_of=(DType.INT32,))
_I64 = DTypeSpec(any_of=(DType.INT64,))
# sglang's request tensors: its graphs' int64 buffers, int32 elsewhere
_REQUEST_INT = DTypeSpec(any_of=(DType.INT64, DType.INT32))
# a step's KV slots: an int32 copy in a graph's raw metadata, int64 elsewhere
_SLOT_INT = DTypeSpec(any_of=(DType.INT32, DType.INT64))
_EXACT = ToleranceBound(absolute_tolerance=0, relative_tolerance=0)


def _rows_per_request(description: str, first: int) -> dict:
    others = [n for n in range(1, 9) if n != first]
    return {
        "rows_per_request": attr(description, first, *others, default=first, param_name="rows_per_request")
    }


_STEP_AXES = {
    "n_requests": axis("Requests in the step.", 1, 2**10, is_var=True),
    "n_tokens": axis("Rows in the step: rows_per_request a request.", 1, 2**13, is_var=True),
    "n_req_slots": axis("Rows of req_to_token: the request slots.", 1, 2**16, is_var=True, any_size=True),
    "max_context": axis(
        "Columns of req_to_token: a request slot's positions.", 1, 2**24, is_var=True, any_size=True
    ),
    "n_full_slots": axis("Slots of the full pool, a SWA slot each.", 1, 2**31, is_var=True, any_size=True),
    "n_pages": axis("Pages of 256 positions in a request slot.", 1, 2**16, is_var=True, any_size=True),
}
_STEP_CONSTRAINTS = (
    "n_tokens == n_requests * rows_per_request",
    "max_context >= rows_per_request",
    "n_pages == ceil_div(max_context, 256)",
)


def _step_inputs(what: str) -> dict:
    return {
        "seq_lens": TensorSpec(
            description=f"Each request's {what}.",
            shape=("n_requests",),
            dtype=_REQUEST_INT,
            distribution=IntRangeDistribution(lo=0, hi="max_context - rows_per_request"),
        ),
        "req_pool_indices": TensorSpec(
            description="Each request's slot: its row of req_to_token.",
            shape=("n_requests",),
            dtype=_REQUEST_INT,
            distribution=IntRangeDistribution(lo=0, hi="n_req_slots - 1"),
        ),
        "out_cache_loc": TensorSpec(
            description="Each row's slot in the full pool, the KV it writes.",
            shape=("n_tokens",),
            dtype=_SLOT_INT,
            distribution=IntRangeDistribution(lo=0, hi="n_full_slots - 1"),
        ),
        "req_to_token": TensorSpec(
            description="sglang's req_to_token: each request slot's full pool slot per position.",
            shape=("n_req_slots", "max_context"),
            dtype=_I32,
            distribution=IntRangeDistribution(lo=0, hi="n_full_slots - 1"),
        ),
        "full_to_swa": TensorSpec(
            description="sglang's full_to_swa_index_mapping: a full pool slot's SWA slot.",
            shape=("n_full_slots",),
            dtype=_I64,
            distribution=IntRangeDistribution(lo=0, hi="n_full_slots - 1"),
        ),
    }


def _exact(description: str, shape: tuple, dtype: DTypeSpec = _I32) -> TensorSpec:
    return TensorSpec(description=description, shape=shape, dtype=dtype, error_bounds=_EXACT)


_PAGE_TABLE = _exact(
    "page_table_from_req_to_token's: each row's request slot at every 256th position, floor-divided by 256.",
    ("n_tokens", "n_pages"),
)

DEEPSEEK_V41_VERIFY_METADATA = OpContract(
    contract_id="deepseek_v41_verify_metadata@1.0",
    description=(
        "A DSpark verify's attention metadata on sglang's dsv4 HIP radix backend for DeepSeek-V4.1-Flash (low "
        "ratios 1 and 2, no c4 or c128 compressor, pages of 256, a SWA window of 128, index-K pages of 64), "
        "make_forward_metadata_from_raw_verify's tensors and the step's SWA write slots and request rows "
        "(translate_loc_from_full_to_swa, token_req_indices) in one launch. Row r of request b = r // "
        "rows_per_request sees casual = seq_lens[b] + r % rows_per_request + 1 positions. row_values[r]: "
        "casual, casual - 1, min(casual, 128), casual // 4 and its max with 1, casual // 128 and its max with 1, "
        "max(casual, 1), max(casual // 2, 1), the min with index_topk of max(casual // 4, 1), of casual // 4, of "
        "max(casual, 1) and of max(casual // 2, 1), and full_to_swa[out_cache_loc[r]]. row_slots[r]: "
        "out_cache_loc[r] // 4 where casual % 4 == 0 else 0, out_cache_loc[r] // 128 where casual % 128 == 0 "
        "else 0, out_cache_loc[r], out_cache_loc[r] >> 1 where casual is even else -1, and req_pool_indices[b]. "
        "sparse_indices is -1. swa_page_indices[r, k] is full_to_swa[req_to_token[req_pool_indices[b], casual - "
        "1 - k]], full_to_swa's last entry where casual - 1 - k < 0 (sglang's -1 indexes it). page_table_c1[r, "
        "p, k] is page_table[r, p] * 4 + k, page_table_c2[r, p, k] page_table[r, p] * 2 + k. "
        "c128_page_indices[r, i] is page_table[r, i // 2] * 2 + i % 2 for i < casual // 128, else -1."
    ),
    op_type="deepseek_v41",
    axes={
        **_STEP_AXES,
        "index_topk": axis("The indexer's top-k: the sparse buffers' width.", 512, 1024, multiple_of=512),
        "c128_cols": axis(
            "The c128 page indices' width: two a page, padded to a multiple of 64.",
            64,
            2**17,
            multiple_of=64,
            is_var=True,
            any_size=True,
        ),
    },
    attrs=_rows_per_request("A request's rows in the verify: its draft block and the token before.", 6),
    constraints=(*_STEP_CONSTRAINTS, "c128_cols == ceil_div(2 * n_pages, 64) * 64"),
    inputs=_step_inputs("committed tokens"),
    outputs={
        "row_values": _exact(
            "Each row's lengths, positions and SWA write slot, by the description's order.", (14, "n_tokens")
        ),
        "row_slots": _exact(
            "Each row's compressed write slots and request slot, by the description's order.",
            (5, "n_tokens"),
            _I64,
        ),
        "sparse_indices": _exact(
            "The top-k buffers -1 filled: c4's, c1's and c2's page indices, then c1's and c2's raw indices.",
            (5, "n_tokens", "index_topk"),
        ),
        "swa_page_indices": _exact("Each row's SWA window, its newest position first.", ("n_tokens", 128)),
        "page_table": _PAGE_TABLE,
        "page_table_c1": _exact(
            "The ratio-1 index-K page table: four pages a page.", ("n_tokens", "n_pages", 4)
        ),
        "page_table_c2": _exact(
            "The ratio-2 index-K page table: two pages a page.", ("n_tokens", "n_pages", 2)
        ),
        "c128_page_indices": _exact("Each row's c128 page indices.", ("n_tokens", "c128_cols")),
    },
    layout_variants=_ROW_MAJOR,
    reference=VerifyMetadataReference(),
    baseline=VerifyMetadataBaseline(),
)

DEEPSEEK_V41_DRAFT_BLOCK_METADATA = OpContract(
    contract_id="deepseek_v41_draft_block_metadata@1.0",
    description=(
        "A DSpark draft block's attention metadata on sglang's dsv4 HIP radix backend for DeepSeek-V4.1-Flash "
        "(paged SWA, pages of 256, a SWA window of 128), init_forward_metadata_dspark_draft_block's tensors and "
        "the block's SWA write slots (translate_loc_from_full_to_swa) in one launch. Request b's w = min(seq_lens[b], "
        "128) newest committed positions then its rows_per_request block rows: row r of request b = r // "
        "rows_per_request sees casual = seq_lens[b] + r % rows_per_request + 1 positions. row_values[r]: casual, "
        "casual - 1, w + rows_per_request and full_to_swa[out_cache_loc[r]]. swa_page_indices[r]: "
        "full_to_swa[req_to_token[req_pool_indices[b], seq_lens[b] - w + k]] for k < w, then "
        "full_to_swa[out_cache_loc[b * rows_per_request + j]] for each block row j, then -1."
    ),
    op_type="deepseek_v41",
    axes={
        **_STEP_AXES,
        "swa_cols": derived_axis(
            "The SWA window's width: the window and the block, padded to a multiple of 64.",
            "ceil_div(128 + rows_per_request, 64) * 64",
        ),
    },
    attrs=_rows_per_request("A request's rows in the draft block.", 5),
    constraints=_STEP_CONSTRAINTS,
    inputs=_step_inputs("committed tokens, the block's prefix"),
    outputs={
        "row_values": _exact(
            "Each row's lengths, position and SWA write slot, by the description's order.", (4, "n_tokens")
        ),
        "swa_page_indices": _exact("Each row's SWA window and block.", ("n_tokens", "swa_cols")),
        "page_table": _PAGE_TABLE,
    },
    layout_variants=_ROW_MAJOR,
    reference=DraftBlockMetadataReference(),
    baseline=DraftBlockMetadataBaseline(),
)

DEEPSEEK_V41_DRAFT_HEAD = OpContract(
    contract_id="deepseek_v41_draft_head@1.0",
    description=(
        "The head of DeepSeek-V4.1-Flash's DSpark draft graph in one launch: deepseek_v41_draft_block_metadata's "
        "row_values (each row zero-padded to row_stride = ceil_div(n_tokens, 4) * 4 so every row begins at a 16-byte "
        "offset), swa_page_indices and page_table, and streams[r, s] = embedding[input_ids[r]] for each of the four "
        "mHC residual streams s in 0..3."
    ),
    op_type="deepseek_v41",
    axes={
        **_STEP_AXES,
        "vocab": axis("Rows of the embedding table: the vocabulary.", 1, 2**20, is_var=True, any_size=True),
        "row_stride": axis(
            "The padded width of row_values: n_tokens rounded up to a multiple of 4 (16 bytes).",
            4,
            2**13,
            multiple_of=4,
            is_var=True,
        ),
        "swa_cols": DEEPSEEK_V41_DRAFT_BLOCK_METADATA.axes["swa_cols"],
    },
    attrs=_rows_per_request("A request's rows in the draft block.", 5),
    constraints=(*_STEP_CONSTRAINTS, "row_stride == ceil_div(n_tokens, 4) * 4"),
    inputs={
        **_step_inputs("committed tokens, the block's prefix"),
        "input_ids": TensorSpec(
            description="Each row's token id.",
            shape=("n_tokens",),
            dtype=_REQUEST_INT,
            distribution=IntRangeDistribution(lo=0, hi="vocab - 1"),
        ),
        "embedding": TensorSpec(
            description="The whole token embedding table.",
            shape=("vocab", DRAFT_HIDDEN),
            dtype=_BF16,
            distribution=_FINITE,
            lifetime="weight",
        ),
    },
    outputs={
        "row_values": _exact(
            "Each row's lengths, position and SWA write slot, by the description's order, zero-padded to row_stride.",
            (4, "row_stride"),
        ),
        "swa_page_indices": _exact("Each row's SWA window and block.", ("n_tokens", "swa_cols")),
        "page_table": _PAGE_TABLE,
        "streams": _exact(
            "Each row's token embedding in each of the four mHC residual streams.",
            ("n_tokens", 4, DRAFT_HIDDEN),
            _BF16,
        ),
    },
    layout_variants=_ROW_MAJOR,
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=DraftHeadReference(),
    baseline=DraftHeadBaseline(),
)

# --- DSpark commit KV inject ----------------------------------------------------------------------------------


def _layout_facts(value: str) -> tuple[LayoutFact, ...]:
    return (LayoutFact(location="arg", name="layout", expected_value=value),)


_DRAFT_KV = TensorSpec(
    description=(
        "A draft stage's wkv projection of the committed target hidden (SGLang's: a column block of every stage's "
        "one projection)."
    ),
    shape=("n_tokens", 512),
    dtype=_BF16,
    distribution=_FINITE,
)
_DRAFT_KV_NORM = TensorSpec(
    description="A draft stage's kv_norm weight.",
    shape=(512,),
    dtype=_BF16,
    distribution=_FINITE,
    lifetime="weight",
)
_DRAFT_SWA = TensorSpec(
    description=(
        f"A draft stage's SWA cache, a page's bytes its records' data ({RECORD - 8} B: 448 E4M3 nope values and 64 "
        "bf16 rope values) then each record's 8 B (7 E8M0 codes, a code a 64-value block of the nope values, and a "
        "pad byte)."
    ),
    shape=("n_swa_pages", "swa_page", 1, RECORD),
    dtype=DTypeSpec(any_of=(DType.UINT8,)),
    distribution=Deepseekv4Fp8KvCacheDistribution(),
    mutable=True,
    # the reference's check decodes the records the rows wrote and compares their values
    error_bounds=_EXACT,
)

_DRAFT_KVS = tuple(f"kv_{s}" for s in range(DRAFT_STAGES))

DEEPSEEK_V41_DRAFT_INJECT = OpContract(
    contract_id="deepseek_v41_draft_inject@1.0",
    description=(
        "A DSpark verify's committed target KV into every draft stage's SWA cache, in one launch (SGLang's "
        "committed_swa_locations and a fused_k_norm_rope_flashmla per stage): row r of request r // "
        "rows_per_request is committed where r % rows_per_request < commit_lens[that request]; its slot is "
        "full_to_swa[cache_loc[r]]. Each stage s writes, at the slot, the V4 record of kv_s[r] RMS-normalized "
        "(over its 512 values, in f32) times kv_norm_weight_s, its last 64 values turned GPT-J style by the "
        "rotary pair (freqs[position, 2i], freqs[position, 2i + 1]) = (cos, sin): the 448 nope values E4M3 at "
        "a 64-block's E8M0 scale ceil(log2(max(amax, 1e-4) / 448)), the rope values bf16. Rows not committed, "
        "or at a position past the table, write nothing."
    ),
    op_type="deepseek_v41",
    axes={
        "n_tokens": axis("Rows in this call: the verify's tokens.", 1, 2**12, is_var=True),
        "n_requests": axis("Requests in the verify.", 1, 2**10, is_var=True),
        "n_positions": axis("Rows of the rotary table.", 1, 2**21, is_var=True, any_size=True),
        "n_swa_pages": axis("Pages of the SWA cache.", 1, 2**24, is_var=True, any_size=True),
        "swa_page": axis("Records a SWA page.", 1, 2**12, is_var=True, any_size=True),
        "n_full_slots": axis(
            "Slots of the full pool, a SWA slot each.", 1, 2**31, is_var=True, any_size=True
        ),
    },
    attrs=_rows_per_request("A request's rows in the verify (its draft tokens).", 6),
    constraints=("n_tokens == n_requests * rows_per_request",),
    inputs={
        **{f"kv_{s}": _DRAFT_KV for s in range(DRAFT_STAGES)},
        **{f"kv_norm_weight_{s}": _DRAFT_KV_NORM for s in range(DRAFT_STAGES)},
        "freqs": TensorSpec(
            description="Per position, the 32 rotary (cos, sin) pairs, every stage's table alike.",
            shape=("n_positions", 64),
            dtype=_F32,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "positions": TensorSpec(
            description="Each row's position.",
            shape=("n_tokens",),
            dtype=_I64,
            distribution=IntRangeDistribution(lo=0, hi="n_positions - 1"),
        ),
        "cache_loc": TensorSpec(
            description="Each row's slot in the full pool, one the mapping holds a SWA slot for.",
            shape=("n_tokens",),
            dtype=_I64,
            distribution=IntRangeDistribution(
                lo=0, hi="min(n_full_slots, n_swa_pages * swa_page - 1) - 1", distinct=True
            ),
        ),
        "full_to_swa": TensorSpec(
            description=(
                "SGLang's full_to_swa_index_mapping: a full pool slot's SWA slot, distinct but for 0 (unmapped); "
                "drawn distinct, 0 at most once, so a drawn workload holds at most n_swa_pages * swa_page slots."
            ),
            shape=("n_full_slots",),
            dtype=_I64,
            distribution=IntRangeDistribution(lo=0, hi="n_swa_pages * swa_page - 1", distinct=True),
        ),
        "commit_lens": TensorSpec(
            description="Each request's committed rows.",
            shape=("n_requests",),
            dtype=_I32,
            distribution=IntRangeDistribution(lo=0, hi="rows_per_request"),
        ),
        **{f"swa_cache_{s}": _DRAFT_SWA for s in range(DRAFT_STAGES)},
        "eps": ScalarSpec(
            description="The kv_norms' epsilon.", dtype=DType.FLOAT32, interval=(0.0, 1.0), default=1e-6
        ),
    },
    outputs={
        "swa_slots": TensorSpec(
            description="Each row's SWA slot it wrote (committed_swa_locations'), -1 where it wrote none.",
            shape=("n_tokens",),
            dtype=_I32,
            error_bounds=_EXACT,
        )
    },
    # SGLang's pools: padded_pages, the stages' kv rows apart in one projection (row_major for a contract's first)
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=_layout_facts("row_major")),
            "padded_pages": LayoutVariant(
                layouts={
                    **{f"kv_{s}": StridedRows() for s in range(DRAFT_STAGES)},
                    **{f"swa_cache_{s}": Deepseekv4KvPages() for s in range(DRAFT_STAGES)},
                },
                detect_facts=_layout_facts("padded_pages"),
            ),
        }
    ),
    reference=DraftInjectReference(),
    baseline=DraftInjectBaseline(),
)

# --- DSpark commit: the target hidden into the stages' KV -----------------------------------------------------

_FP8 = DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,))
_CODES = DTypeSpec(any_of=(DType.UINT8,))
# an E8M0 scale code: any finite one (255 is NaN); drawn around 2^0, as the checkpoint's are
_E8M0 = DrawnIntRangeDistribution(lo=0, hi=254, draw_lo=120, draw_hi=127)


def _mxfp8_weight(name: str, what: str, rows: int, cols: int) -> dict[str, TensorSpec]:
    """A replicated MXFP8 linear's E4M3 weight and the E8M0 codes of its 32 x 32 blocks."""
    return {
        name: TensorSpec(
            description=f"{what}'s weight.",
            shape=(rows, cols),
            dtype=_FP8,
            distribution=LecunNormalDistribution(fan_in=cols),
            lifetime="weight",
            shared=True,
        ),
        f"{name}_scale": TensorSpec(
            description=f"{what}'s E8M0 scale code per 32 x 32 block.",
            shape=(rows // 32, cols // 32),
            dtype=_CODES,
            distribution=_E8M0,
            lifetime="weight",
            shared=True,
        ),
    }


DEEPSEEK_V41_DRAFT_COMMIT = OpContract(
    contract_id="deepseek_v41_draft_commit@1.0",
    description=(
        "A DSpark verify's committed target hidden into every draft stage's SWA cache, in one launch on each rank "
        "of the TP group: main_x = main_norm(main_proj(hidden)), kv = wkv(main_x), a stage's kv_s its 512 columns "
        "from s * 512, then deepseek_v41_draft_inject on them. main_proj and wkv are MXFP8 linears: the input to "
        "E4M3 at a 32-group's E8M0 scale ceil(log2(max(amax, 1e-30) / 448)), times the E4M3 weight at its 32 x 32 "
        "block's scale, summed in f32, rounded once to bf16. main_norm is the RMS norm over the row times its "
        "weight, bf16. Every rank holds the whole weights and writes every record; the ranks may share main_proj."
    ),
    op_type="deepseek_v41",
    axes={
        "n_tokens": axis("Rows in this call: the verify's tokens.", 1, 16, is_var=True),
        "n_requests": DEEPSEEK_V41_DRAFT_INJECT.axes["n_requests"],
        "n_positions": DEEPSEEK_V41_DRAFT_INJECT.axes["n_positions"],
        "n_swa_pages": DEEPSEEK_V41_DRAFT_INJECT.axes["n_swa_pages"],
        "swa_page": DEEPSEEK_V41_DRAFT_INJECT.axes["swa_page"],
        "n_full_slots": DEEPSEEK_V41_DRAFT_INJECT.axes["n_full_slots"],
    },
    attrs={
        **DEEPSEEK_V41_DRAFT_INJECT.attrs,
        "tp_size": attr("Ranks of the TP group.", 4, default=4, param_name="tp_size"),
    },
    constraints=DEEPSEEK_V41_DRAFT_INJECT.constraints,
    inputs={
        "hidden": TensorSpec(
            description="Each row's captured hidden states of the target's layers the draft reads, one after another.",
            shape=("n_tokens", DRAFT_STAGES * DRAFT_HIDDEN),
            dtype=_BF16,
            distribution=_FINITE,
            shared=True,
        ),
        **_mxfp8_weight("main_proj", "main_proj", DRAFT_HIDDEN, DRAFT_STAGES * DRAFT_HIDDEN),
        "main_norm_weight": TensorSpec(
            description="main_norm's weight.",
            shape=(DRAFT_HIDDEN,),
            dtype=_BF16,
            distribution=_FINITE,
            lifetime="weight",
            shared=True,
        ),
        **_mxfp8_weight(
            "wkv", "The stages' wkv, one stage's rows after another", DRAFT_STAGES * DRAFT_KV, DRAFT_HIDDEN
        ),
        **{k: v for k, v in DEEPSEEK_V41_DRAFT_INJECT.inputs.items() if k not in _DRAFT_KVS},
        "main_eps": ScalarSpec(
            description="main_norm's epsilon.", dtype=DType.FLOAT32, interval=(0.0, 1.0), default=1e-20
        ),
    },
    outputs=DEEPSEEK_V41_DRAFT_INJECT.outputs,
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=_layout_facts("row_major")),
            "shuffled_16x16": LayoutVariant(
                layouts={
                    "main_proj": Preshuffle(tile=(16, 16)),
                    "wkv": Preshuffle(tile=(16, 16)),
                    **{f"swa_cache_{s}": Deepseekv4KvPages() for s in range(DRAFT_STAGES)},
                },
                detect_facts=_layout_facts("shuffled_16x16"),
            ),
        }
    ),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="tp_size",
    reference=DraftCommitReference(),
    baseline=DraftCommitBaseline(),
)

CONTRACTS = (
    DEEPSEEK_V41_HC_BOUNDARY,
    DEEPSEEK_V41_HC_BOUNDARY_POST,
    DEEPSEEK_V41_HC_SINKHORN,
    DEEPSEEK_V41_WO_A_MXFP8,
    DEEPSEEK_V41_VERIFY_METADATA,
    DEEPSEEK_V41_DRAFT_BLOCK_METADATA,
    DEEPSEEK_V41_DRAFT_HEAD,
    DEEPSEEK_V41_DRAFT_INJECT,
    DEEPSEEK_V41_DRAFT_COMMIT,
)
