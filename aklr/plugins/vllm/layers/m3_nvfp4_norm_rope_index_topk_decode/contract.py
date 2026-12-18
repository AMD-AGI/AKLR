# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's attention prologue on a decode step and its indexer's selection, as one op: vLLM's
_norm_rope_nvfp4_insert (each token's Gemma RMSNorm and partial NeoX RoPE of q, k, the index q and the index k out of
the fused qkv projection, k and v written into the NVFP4 KV pages, the index k into the NVFP4 index pages) and then
m3_nvfp4_index_topk_decode's stretch (each verify row's index query scored over its request's index pages, the
step's own keys among them, and cut to its top 16 blocks)."""

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    ToleranceBound,
    tolerance,
)
from aklr.core.contract.spec import (
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    axis,
    derived_axis,
)
from aklr.plugins.vllm.layers.m3_nvfp4_norm_rope_index_topk_decode.baseline import (
    M3Nvfp4NormRopeIndexTopkDecodeBaseline,
)
from aklr.plugins.vllm.layers.m3_nvfp4_norm_rope_index_topk_decode.reference import (
    M3Nvfp4NormRopeIndexTopkDecodeReference,
)

__all__ = ["CONTRACTS", "M3_NVFP4_NORM_ROPE_INDEX_TOPK_DECODE"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_EXACT = ToleranceBound(absolute_tolerance=0, relative_tolerance=0)
# a page byte holds two E2M1 codes or an E4M3 scale. Where torch's rsqrt (the kernel's is v_rsq_f32) puts a value on
# the other side of a rounding boundary the byte is a code away: 0x11 at the most, one step in each nibble, or a
# negative zero for a zero. An unwritten byte is the input's, and a byte written wrong is further off. The reference's
# `check` compares the pages by code (`_within_a_code`), which this bound states in bytes
_PAGE_BYTES = ToleranceBound(absolute_tolerance=17, relative_tolerance=0)


def _weight(description, shape, dtype=_BF16):
    return TensorSpec(
        description=description,
        shape=shape,
        dtype=dtype,
        distribution=FiniteDistribution(),
        lifetime="weight",
    )


M3_NVFP4_NORM_ROPE_INDEX_TOPK_DECODE = OpContract(
    contract_id="m3_nvfp4_norm_rope_index_topk_decode@1.0",
    description=(
        "Each token's q, k, index q and index k Gemma-normed and partially NeoX-rotated out of the fused qkv rows; k "
        "and v inserted into the NVFP4 KV pages and the index k into the NVFP4 index pages at their slots; then each "
        "decode row's 16 highest-scoring KV blocks of its request, as m3_nvfp4_index_topk_decode scores them over the "
        "index pages with this step's keys inserted"
    ),
    op_type="m3_nvfp4_norm_rope_index_topk_decode",
    axes={
        "n_tokens": axis("Rows of the call: 8 verify rows a request.", 8, 65536, is_var=True, multiple_of=8),
        "num_heads": axis("Query heads of a rank.", 1, 64),
        "num_index_heads": axis("Index heads of a rank.", 1, 4),
        "head_dim": axis("Dims a head.", 128, 128),
        "qkv_dim": derived_axis(
            "The fused projection's row: q, k, v, the index q heads and the one index k head, 128 dims each.",
            "(num_heads + kv_cache_1 + num_index_heads + 1) * head_dim",
        ),
        "max_positions": axis(
            "Rows of the rotary cache: the model's positions, any count (a schema serving one serves them all).",
            1,
            1 << 24,
            is_var=True,
            any_size=True,
        ),
        "rotary_dim": axis("Rotated dims a head (cos then sin halves).", 2, 128, multiple_of=2),
        "kv_cache_0": axis(
            "KV pages: the pool, any size (a schema serving one serves them all).",
            1,
            1 << 24,
            is_var=True,
            any_size=True,
        ),
        "kv_cache_1": axis("KV heads of a rank, times their two sides (K, V).", 2, 16, multiple_of=2),
        "index_cache_0": axis(
            "Index pages: the pool, any size (a schema serving one serves them all).",
            1,
            1 << 24,
            is_var=True,
            any_size=True,
        ),
        "page_tokens": axis("Tokens a page.", 128, 128),
        "page_bytes": axis(
            "72 bytes a token: its E2M1 codes and E4M3 scales, in the page's own layout.", 72, 72
        ),
        "block_table_0": axis("Requests: n_tokens over the 8 verify rows a request.", 1, 65536, is_var=True),
        "block_table_1": axis("Logical blocks a request's table holds.", 1, 65536),
        "topk": axis("Blocks a row selects.", 16, 16),
    },
    inputs={
        "qkv": TensorSpec(
            description="The fused projection's rows [q | k | v | index q | index k], request r's verify row j at 8 r + j.",
            shape=("n_tokens", "qkv_dim"),
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
        "q_norm_weight": _weight("q's RMSNorm weight (applied as 1 + w).", ("head_dim",)),
        "k_norm_weight": _weight("k's RMSNorm weight (applied as 1 + w).", ("head_dim",)),
        "index_q_norm_weight": _weight("The index q's RMSNorm weight (applied as 1 + w).", ("head_dim",)),
        "index_k_norm_weight": _weight("The index k's RMSNorm weight (applied as 1 + w).", ("head_dim",)),
        "cos_sin_cache": _weight(
            "The rotary cache: a position's cos then sin halves.", ("max_positions", "rotary_dim")
        ),
        "positions": TensorSpec(
            description=(
                "Each row's position, its rotary cache row (served: request r's row j at seq_lens[r] - 8 + j; "
                "only the RoPE reads it)."
            ),
            shape=("n_tokens",),
            dtype=DTypeSpec(any_of=(DType.INT64,)),
            distribution=IntRangeDistribution(lo=0, hi="max_positions - 1"),
        ),
        "slot_mapping": TensorSpec(
            description=(
                "Each row's KV slot, page * 128 + offset (-1 skips): distinct, the KV group's own table's (only "
                "written here, never read). Rows whose slots share an 8-slot group of a page are consecutive rows at "
                "consecutive slots, as vLLM's batched V write takes them: served, a request's rows take its next "
                "slots and -1 only pads the step's tail."
            ),
            shape=("n_tokens",),
            dtype=DTypeSpec(any_of=(DType.INT64,)),
            distribution=IntRangeDistribution(lo=-1, hi="kv_cache_0 * 128 - 1", distinct=True),
        ),
        "index_slot_mapping": TensorSpec(
            description=(
                "Each row's index slot, page * 128 + offset (-1 skips): served, request r's row j at its position "
                "seq_lens[r] - 8 + j through block_table, so a step crossing a block boundary scores the keys it "
                "writes; -1 only on padding rows, whose requests score no block."
            ),
            shape=("n_tokens",),
            dtype=DTypeSpec(any_of=(DType.INT64,)),
            # TODO(contract): drawn through block_table and seq_lens. No distribution draws one tensor from
            # another's draw, so these draws keep the step's keys off every scored page: the last page, which
            # block_table never holds, and lengths that cross no block boundary. The crossing path is the card
            # check's.
            distribution=IntRangeDistribution(
                lo="index_cache_0 * 128 - 128", hi="index_cache_0 * 128 - 1", distinct=True
            ),
        ),
        "kv_cache": TensorSpec(
            description="The paged NVFP4 KV pool: [pages, 2 KV heads, tokens, 72 bytes], each page K then V.",
            shape=("kv_cache_0", "kv_cache_1", "page_tokens", "page_bytes"),
            dtype=DTypeSpec(any_of=(DType.UINT8,)),
            distribution=IntRangeDistribution(lo=0, hi=63),
            mutable=True,
            error_bounds=_PAGE_BYTES,
        ),
        "index_cache": TensorSpec(
            description="The paged NVFP4 index keys: [pages, 128 tokens, 72 bytes], codes then scales a token.",
            shape=("index_cache_0", "page_tokens", "page_bytes"),
            dtype=DTypeSpec(any_of=(DType.UINT8,)),
            distribution=IntRangeDistribution(lo=0, hi=63),
            mutable=True,
            error_bounds=_PAGE_BYTES,
        ),
        "k_scale": _weight("K's global scale.", (1,), DTypeSpec(any_of=(DType.FLOAT32,))),
        "v_scale": _weight("V's global scale.", (1,), DTypeSpec(any_of=(DType.FLOAT32,))),
        "block_table": TensorSpec(
            description="Each request's index pages by logical block.",
            shape=("block_table_0", "block_table_1"),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            distribution=IntRangeDistribution(
                lo=0, hi="index_cache_0 - 2"
            ),  # the last page: index_slot_mapping
            lifetime="weight",
        ),
        "seq_lens": TensorSpec(
            description="Each request's tokens, its 8 verify rows the last.",
            shape=("block_table_0",),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            # 8200 % 128 = 8, 8312 % 128 = 120: the 8 rows in one block (see index_slot_mapping)
            distribution=IntRangeDistribution(lo=8200, hi=8312),
            lifetime="weight",
        ),
        "init_blocks": ScalarSpec(
            description="Leading blocks every row selects.", dtype=DType.INT32, interval=(0, 64), default=0
        ),
        "local_blocks": ScalarSpec(
            description="Trailing blocks every row selects.",
            dtype=DType.INT32,
            # at least 1: the block of a row's own token is pinned, which is what lets the patch cover the last tile
            # of the block before it alone (vLLM's own scorer asserts the same)
            interval=(1, 64),
            default=1,
        ),
        "max_seq_len": ScalarSpec(
            description=(
                "The longest request's tokens as the framework's metadata holds it (0: read seq_lens). vLLM's graph "
                "capture passes the model's max_model_len (1M in the daily recipe); up to 1 << 20, the top-k's 128 "
                "slots of 64 blocks of 128 tokens."
            ),
            dtype=DType.INT32,
            interval=(0, 1 << 20),
            default=0,
        ),
        "eps": ScalarSpec(
            description="The RMSNorms' epsilon.", dtype=DType.FLOAT32, interval=(1e-12, 1e-3), default=1e-6
        ),
    },
    outputs={
        "q_out": TensorSpec(
            description="q, normed and rotated, bf16.",
            shape=("n_tokens", "num_heads", "head_dim"),
            dtype=_BF16,
            error_bounds=tolerance(
                DType.BFLOAT16
            ),  # the kernel's v_rsq_f32 against torch's rsqrt: a bf16 step
        ),
        "index_q_out": TensorSpec(
            description="The index q, normed and rotated, E4M3.",
            shape=("n_tokens", "num_index_heads", "head_dim"),
            dtype=DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,)),
            error_bounds=tolerance(DType.FLOAT8_E4M3FN),
        ),
        "topk_idx": TensorSpec(
            description="Each row's top 16 logical blocks, highest (score, block) first, -1 past the row's blocks.",
            shape=("num_index_heads", "n_tokens", "topk"),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            error_bounds=_EXACT,
        ),
    },
    constraints=("block_table_0 == ceil_div(n_tokens, 8)", "block_table_1 >= 72"),
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=M3Nvfp4NormRopeIndexTopkDecodeReference(),
    baseline=M3Nvfp4NormRopeIndexTopkDecodeBaseline(),
)

CONTRACTS = (M3_NVFP4_NORM_ROPE_INDEX_TOPK_DECODE,)
