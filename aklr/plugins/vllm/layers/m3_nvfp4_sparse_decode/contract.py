# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's sparse decode attention over NVFP4 KV pages, its output as MXFP8 for the o_proj: vLLM's
minimax_m3_nvfp4_sparse_decode_fly as forward_decode_mxfp8 calls it (8 verify rows a request, each attending to the
tokens of its top-k blocks up to its position), as one op."""

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    LogUniformDistribution,
    SqnrBound,
    ToleranceBound,
)
from aklr.core.contract.spec import (
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    TensorSpec,
    axis,
    derived_axis,
)
from aklr.plugins.vllm.layers.m3_nvfp4_sparse_decode.baseline import M3Nvfp4SparseDecodeBaseline
from aklr.plugins.vllm.layers.m3_nvfp4_sparse_decode.reference import M3Nvfp4SparseDecodeReference

__all__ = ["CONTRACTS", "M3_NVFP4_SPARSE_DECODE"]

# an MX pair's values, decoded with their scales, against the reference's unquantized rows (reference.py's check):
# a correct kernel's error is its own MX rounding (about 30 dB for e4m3 values); the author's to set from the format
MX_VALUES_SNR = SqnrBound(min_sqnr_db=25.0)

M3_NVFP4_SPARSE_DECODE = OpContract(
    contract_id="m3_nvfp4_sparse_decode@1.0",
    description=(
        "Sparse decode attention of 8 verify rows a request over NVFP4 KV pages (E2M1 codes, E4M3 block scales a 16 "
        "dims, a global scale a side), each row its top-k blocks up to its position; the output as MXFP8"
    ),
    op_type="m3_nvfp4_sparse_decode",
    axes={
        "n_tokens": axis("Rows of the call: 8 verify rows a request.", 8, 65536, is_var=True, multiple_of=8),
        "num_heads": axis("Query heads of a rank.", 1, 65536),
        "head_dim": axis("Dims a head.", 128, 128),
        "kv_cache_0": axis(
            "KV pages: the pool, any size (a schema serving one serves them all).",
            1,
            1 << 24,
            is_var=True,
            any_size=True,
        ),
        "kv_cache_1": axis(
            "KV heads of a rank, times their two sides (K, V): the page is read flat.",
            2,
            65536,
            multiple_of=2,
        ),
        "kv_cache_2": axis("Tokens a page.", 128, 128),
        "kv_cache_3": axis(
            "72 bytes a token: its E2M1 codes and E4M3 scales, in the page's own layout.", 72, 72
        ),
        "topk_idx_0": axis("KV heads of a rank.", 1, 65536),
        "topk_idx_2": axis("Top-k blocks a row.", 1, 65536),
        "block_table_0": axis("Requests: n_tokens over the 8 verify rows a request.", 1, 65536, is_var=True),
        "block_table_1": axis("Logical blocks a request's table holds.", 1, 65536),
        "out_q_1": derived_axis("The output's dims: num_heads * head_dim.", "num_heads * head_dim"),
        "out_scale_columns": derived_axis(
            "out_scale's columns: an E8M0 scale a 32 output dims.", "ceil_div(num_heads * head_dim, 32)"
        ),
    },
    inputs={
        "q": TensorSpec(
            description="The query rows: request r's verify row j at row 8 r + j.",
            shape=("n_tokens", "num_heads", "head_dim"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=FiniteDistribution(),
        ),
        "kv_cache": TensorSpec(
            description="The paged NVFP4 KV pool: [pages, 2 KV heads, tokens, 72 bytes], each page K then V (reference.py).",
            shape=("kv_cache_0", "kv_cache_1", "kv_cache_2", "kv_cache_3"),
            dtype=DTypeSpec(any_of=(DType.UINT8,)),
            # packed NVFP4 pages; no AKLR distribution draws the format, so bytes below 64: E4M3 scales up to 1.875
            # and E2M1 codes whose upper nibble is a positive value up to 1.5, every value finite
            distribution=IntRangeDistribution(lo=0, hi=63),
            lifetime="weight",
        ),
        "topk_idx": TensorSpec(
            description="Each row's top-k logical blocks of its request, -1 none.",
            shape=("topk_idx_0", "n_tokens", "topk_idx_2"),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            # a row's top-k logical blocks, distinct: the blocks of the served 8K context (the first 64 are the kernel's
            # table window; the row's own block, 64-71 at these lengths, is always among the served selection, so a
            # block past the window is drawn) and -1, which pads a row. Block 64 is visible at every length drawn
            # below. Served rows of one request share most of theirs (23-30 distinct of 8 x 16), which no AKLR
            # distribution draws: time a kernel that shares them on the captured calls
            distribution=IntRangeDistribution(lo=-1, hi=64, distinct=True),
        ),
        "block_table": TensorSpec(
            description="Each request's pages by logical block.",
            shape=("block_table_0", "block_table_1"),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            # a request's pages: any of the pool's
            distribution=IntRangeDistribution(lo=0, hi="kv_cache_0 - 1"),
            lifetime="weight",
        ),
        "seq_lens": TensorSpec(
            description="Each request's tokens, its 8 verify rows the last.",
            shape=("block_table_0",),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            # a request's tokens: the daily 8K prompt and up to 1K generated
            distribution=IntRangeDistribution(lo=8200, hi=9216),
            lifetime="weight",
        ),
        "k_scale": TensorSpec(
            description="K's global scale.",
            shape=(1,),  # vLLM holds it 0-dim: the route views it as one value
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            # positive, as NVFP4's global scale is (amax / (448 * 6)): the kernel keeps its softmax maximum as
            # max(raw scores) * sm_scale * log2(e) * k_scale, which a masked -inf makes +inf or NaN where it is not
            distribution=LogUniformDistribution(log2_lo=-8, log2_hi=1),
            lifetime="weight",
        ),
        "v_scale": TensorSpec(
            description="V's global scale.",
            shape=(1,),  # vLLM holds it 0-dim: the route views it as one value
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            distribution=FiniteDistribution(),
            lifetime="weight",
        ),
    },
    outputs={
        "out_q": TensorSpec(
            description="The output rows as E4M3 values.",
            shape=("n_tokens", "out_q_1"),
            dtype=DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,)),
            error_bounds=MX_VALUES_SNR,
        ),
        "out_scale": TensorSpec(
            description="The output's E8M0 scales, one a 32 dims.",
            shape=("n_tokens", "out_scale_columns"),
            dtype=DTypeSpec(any_of=(DType.UINT8,)),
            error_bounds=ToleranceBound(absolute_tolerance=1, relative_tolerance=0),
        ),
    },
    constraints=(
        "block_table_0 == ceil_div(n_tokens, 8)",
        "kv_cache_1 == 2 * topk_idx_0",
        "num_heads % topk_idx_0 == 0",
    ),
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=M3Nvfp4SparseDecodeReference(),
    baseline=M3Nvfp4SparseDecodeBaseline(),
)

CONTRACTS = (M3_NVFP4_SPARSE_DECODE,)
