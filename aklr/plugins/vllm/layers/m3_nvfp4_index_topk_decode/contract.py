# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's sparse-attention indexer on decode, scored over NVFP4 index pages and cut to each row's top 16
blocks: vLLM's minimax_m3_nvfp4_index_score_decode and then minimax_m3_index_topk_decode_indices as its indexer's
forward calls them (8 verify rows a request, one index head a rank), as one op. The scores between them are the
op's own."""

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import DType, FiniteDistribution, IntRangeDistribution, ToleranceBound
from aklr.core.contract.spec import DTypeSpec, LayoutVariant, LayoutVariantsSpec, ScalarSpec, TensorSpec, axis
from aklr.plugins.vllm.layers.m3_nvfp4_index_topk_decode.baseline import M3Nvfp4IndexTopkDecodeBaseline
from aklr.plugins.vllm.layers.m3_nvfp4_index_topk_decode.reference import M3Nvfp4IndexTopkDecodeReference

__all__ = ["CONTRACTS", "M3_NVFP4_INDEX_TOPK_DECODE"]

M3_NVFP4_INDEX_TOPK_DECODE = OpContract(
    contract_id="m3_nvfp4_index_topk_decode@1.0",
    description=(
        "Each decode row's 16 highest-scoring KV blocks of its request, in AITER's order: a block's score the max over "
        "the row's visible tokens of its index query dotted with the NVFP4 index keys, with AITER's sentinels on the "
        "init and local blocks"
    ),
    op_type="m3_nvfp4_index_topk_decode",
    axes={
        "n_tokens": axis("Rows of the call: 8 verify rows a request.", 8, 65536, is_var=True, multiple_of=8),
        "num_heads": axis("Index heads of a rank.", 1, 4),
        "head_dim": axis("Dims an index head.", 128, 128),
        "index_cache_0": axis(
            "Index pages: the pool, any size (a schema serving one serves them all).",
            1,
            1 << 24,
            is_var=True,
            any_size=True,
        ),
        "index_cache_1": axis("Tokens a page.", 128, 128),
        "index_cache_2": axis("72 bytes a token: its E2M1 codes, then its E4M3 scales.", 72, 72),
        "block_table_0": axis("Requests: n_tokens over the 8 verify rows a request.", 1, 65536, is_var=True),
        "block_table_1": axis("Logical blocks a request's table holds.", 1, 65536),
        "topk": axis("Blocks a row selects.", 16, 16),
    },
    inputs={
        "q": TensorSpec(
            description="The index query rows: request r's verify row j at row 8 r + j.",
            shape=("n_tokens", "num_heads", "head_dim"),
            dtype=DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,)),
            distribution=FiniteDistribution(),
        ),
        "index_cache": TensorSpec(
            description=(
                "The paged NVFP4 index keys: [pages, 128 tokens, 72 bytes], a page its tokens' E2M1 codes "
                "(64 bytes a token, the lower nibble the even dim) and then their E4M3 scales (8 a token, one a 16 dims)"
            ),
            shape=("index_cache_0", "index_cache_1", "index_cache_2"),
            dtype=DTypeSpec(any_of=(DType.UINT8,)),
            # packed NVFP4 pages; no AKLR distribution draws the format, so bytes below 64: E4M3 scales up to 1.875
            # and E2M1 codes whose upper nibble is a positive value up to 1.5, every key finite
            distribution=IntRangeDistribution(lo=0, hi=63),
            lifetime="weight",
        ),
        "block_table": TensorSpec(
            description="Each request's pages by logical block.",
            shape=("block_table_0", "block_table_1"),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            # a request's pages: any of the pool's
            distribution=IntRangeDistribution(lo=0, hi="index_cache_0 - 1"),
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
        "init_blocks": ScalarSpec(
            description="Leading blocks every row selects (AITER's init sentinel; the model's sparse_init_block).",
            dtype=DType.INT32,
            interval=(0, 64),
            default=0,
        ),
        "local_blocks": ScalarSpec(
            description="Trailing blocks every row selects (AITER's local sentinel; the model's sparse_local_block).",
            dtype=DType.INT32,
            interval=(0, 64),
            default=1,
        ),
        "max_seq_len": ScalarSpec(
            description=(
                "The longest request's tokens, as the framework's metadata holds it on the host (0: read from "
                "seq_lens, a device sync): what sizes the call's grid and the scores' width, never its answer. vLLM's "
                "graph capture passes the model's max_model_len (1M in the daily recipe); up to 1 << 20, the top-k's "
                "128 slots of 64 blocks of 128 tokens."
            ),
            dtype=DType.INT32,
            interval=(0, 1 << 20),
            default=0,
        ),
    },
    outputs={
        "topk_idx": TensorSpec(
            description="Each row's top 16 logical blocks, highest (score, block) first, -1 past the row's blocks.",
            shape=("num_heads", "n_tokens", "topk"),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            # the blocks themselves: reference.py's check reads a swap of two blocks whose scores tie within the
            # scores' rounding as right
            error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
        ),
    },
    constraints=("block_table_0 == ceil_div(n_tokens, 8)", "block_table_1 >= 72"),
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=M3Nvfp4IndexTopkDecodeReference(),
    baseline=M3Nvfp4IndexTopkDecodeBaseline(),
)

CONTRACTS = (M3_NVFP4_INDEX_TOPK_DECODE,)
