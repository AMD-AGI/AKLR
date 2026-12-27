# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DTYPE_TRAITS,
    Deepseekv4Fp8KvCacheDistribution,
    Deepseekv4KvPages,
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    SqnrBound,
)
from aklr.core.contract.spec import (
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
from aklr.plugins.sglang.layers.dsa_backend.reference import ROPE_DIM, DsaSparseMlaReference
from aklr.plugins.sglang.layers.sparse_mla.baseline import Dsv4SparseDecodeBaseline, SparseMlaVerifyBaseline
from aklr.plugins.sglang.layers.sparse_mla.reference import Dsv4SparseDecodeReference

__all__ = ["CONTRACTS", "DSV4_SPARSE_DECODE", "NATIVES", "ROPE_DIM", "ROPE_DIMS", "SPARSE_MLA_VERIFY"]

_FP8 = DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,))
_FINITE = FiniteDistribution()
_POSITIVE_FLOAT32 = (2.0**-149, DTYPE_TRAITS["float32"].largest_finite_value)
# The KV pool's bytes that 32-bit buffer offsets address: a pool of rows with a RoPE part past them
# stays on sglang (its kernels are not measured there); rows without one come in pools of any size
# (GLM-5.3-Flash's is 10.9 GB at TP4), which their kernels read through 64-bit addresses.
_POOL_BYTES = 2**31 - 2
# The RoPE part of a query head and of a KV row: GLM-5's 64 values after the latent, or none
# (GLM-5.3-Flash: qk_rope_head_dim 0, the whole row is the latent)
ROPE_DIMS = (ROPE_DIM, 0)
# GLM-5's softmax scale, 1 / sqrt(nope_dim + rope_dim): the default bench's inputs take
_SM_SCALE = 0.0625
# The sglang kernels a call replaces: DeepseekSparseAttnBackend's tilelang sparse MLA, or
# triton_sparse_mla_fwd (its "triton" DSA backend)
NATIVES = ("tilelang", "triton")

SPARSE_MLA_VERIFY = OpContract(
    contract_id="sparse_mla_verify@1.0",
    description=(
        "sglang's DSA sparse MLA on one rank, kv_b_proj absorbed, as its speculative "
        "decoding's target_verify, draft_extend and draft decode steps run it through "
        "tilelang_sparse_fwd or triton_sparse_mla_fwd: each head of each token attends the KV "
        "pool rows its top-k slots name (-1: none) with scores q . row * sm_scale, q and the "
        "rows the fp8 values sglang holds, unscaled; the output is the softmax-weighted sum of "
        "the rows' latent parts, 0 for a token that reads no row."
    ),
    op_type="sparse_mla",
    axes={
        "n_tokens": axis("Tokens in this call, one query each.", 1, 65536, is_var=True),
        "n_heads": axis("Query heads on this rank.", 1, 128),
        # the committed schemas hold these descriptions: with rope_dim 0 there is no RoPE part, and the
        # latent is the whole row
        "kv_dim": axis("A query head and a KV row: the latent, then 64 RoPE values.", 192, 576),
        "topk": axis("Top-k entries per token.", 1, 65536),
        "n_slots": axis("Rows of the KV pool.", 1, 2**31 - 1, is_var=True, any_size=True),
        "kv_lora_rank": derived_axis(
            "The latent's width: a row's first part, and the output's.",
            "kv_dim - rope_dim",
        ),
    },
    attrs={
        "native": attr(
            "The sglang kernel the call replaces, the baseline: tilelang_sparse_fwd or triton_sparse_mla_fwd.",
            *NATIVES,
            default=NATIVES[0],
            param_name="native",
        ),
        "rope_dim": attr(
            "The RoPE values that end a query head and a KV row: GLM-5's 64, or 0: no RoPE part, the row is the latent.",
            *ROPE_DIMS,
            default=ROPE_DIM,
            param_name="rope_dim",
            optional=True,
        ),
    },
    constraints=(
        "kv_lora_rank % 128 == 0",
        # distinct top-k entries, -1 among them
        "topk <= n_slots + 1",
        f"rope_dim == 0 or n_slots * kv_dim <= {_POOL_BYTES}",
        # without a RoPE part only tilelang_sparse_fwd was read (GLM-5.3-Flash's rows of 512)
        f"rope_dim == {ROPE_DIM} or native == 'tilelang'",
    ),
    inputs={
        "q": TensorSpec(
            description=(
                "Each token's query per head: q_nope times W_UK (the latent's basis), then the RoPE'd q_pe."
            ),
            shape=("n_tokens", "n_heads", "kv_dim"),
            dtype=_FP8,
            distribution=_FINITE,
        ),
        "kv_cache": TensorSpec(
            description="This layer's KV pool: a row per slot, the latent then the RoPE part.",
            shape=("n_slots", "kv_dim"),
            dtype=_FP8,
            distribution=_FINITE,
        ),
        "topk_indices": TensorSpec(
            description="The slots each token attends; -1: none.",
            shape=("n_tokens", "topk"),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            distribution=IntRangeDistribution(lo=-1, hi="n_slots - 1", distinct=True),
        ),
        "sm_scale": ScalarSpec(
            description="Multiplies every score.",
            dtype=DType.FLOAT32,
            interval=_POSITIVE_FLOAT32,
            default=_SM_SCALE,
        ),
    },
    outputs={
        "output": TensorSpec(
            description=(
                "Each head's output in the latent's basis: the rows' latent parts "
                "weighed by the softmax of their scores."
            ),
            shape=("n_tokens", "n_heads", "kv_lora_rank"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            # sglang's kernels round the softmax weights to bf16 or fp8: about 33 dB on these inputs
            error_bounds=SqnrBound(min_sqnr_db=20.0),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=DsaSparseMlaReference(),
    baseline=SparseMlaVerifyBaseline(),
)

_INT32 = DTypeSpec(any_of=(DType.INT32,))
_FLOAT32 = DTypeSpec(any_of=(DType.FLOAT32,))
_SLOT_LIMIT = 2**31  # slots are int32 indices
# a pool page's 576-byte payloads, then its 8-byte exponent slots
_PAGE_SIZES = (
    "{0} == 2 or {0} == 4 or {0} == 8 or {0} == 16 or {0} == 32 or {0} == 64 or {0} == 128 or {0} == 256"
)


def _kv_cache_layout(value: str) -> tuple[LayoutFact, ...]:
    return (LayoutFact(location="arg", name="kv_cache_layout", expected_value=value),)


def _pool(description: str, pages: str, page_size: str) -> TensorSpec:
    return TensorSpec(
        description=description,
        shape=(pages, page_size, 1, 584),
        dtype=DTypeSpec(any_of=(DType.UINT8,)),
        distribution=Deepseekv4Fp8KvCacheDistribution(),
        lifetime="weight",
    )


def _slots(description: str, width: str, pages: str, page_size: str) -> TensorSpec:
    return TensorSpec(
        description=description,
        shape=("n_tokens", width),
        dtype=_INT32,
        distribution=IntRangeDistribution(lo="-1", hi=f"{pages} * {page_size} - 1"),
    )


DSV4_SPARSE_DECODE = OpContract(
    contract_id="dsv4_sparse_decode@1.0",
    description=(
        "DeepSeek-V4's sparse decode attention as sglang's aiter_sparse_decode_fwd runs it on gfx950 for the "
        "decode, target_verify and draft steps on the V4 KV pool: each head of each token attends the slots its "
        "sliding-window list names in the SWA pool and the slots its compressed list names in the compressed "
        "pool (-1: none), keys and values the slots' 512 decoded values (448 fp8 codes times their ue8m0 "
        "scale, then 64 bf16 RoPE values), scores q . key * sm_scale, the head's sink in the softmax's "
        "denominator only; with freqs the last 64 values of each head are then rotated back by the token's "
        "position (the inverse RoPE sglang folds into the call)."
    ),
    op_type="sparse_mla",
    axes={
        "n_tokens": axis("Query rows in this call, one token each.", 1, 65536, is_var=True),
        "n_heads": axis("Query heads on this rank.", 1, 128),
        "n_pages": axis("Pages of the SWA pool.", 1, _SLOT_LIMIT, is_var=True, any_size=True),
        "page_size": axis("Slots per page of the SWA pool.", 2, 256),
        "n_indices": axis("SWA slots per token.", 64, 65536, multiple_of=64),
        "n_extra_pages": axis("Pages of the compressed pool.", 1, _SLOT_LIMIT, is_var=True, any_size=True),
        "extra_page_size": axis("Slots per page of the compressed pool.", 2, 256),
        "n_extra_indices": axis("Compressed slots per token.", 64, 65536, multiple_of=64),
        "n_positions": axis("Rows of the RoPE table.", 1, _SLOT_LIMIT, is_var=True, any_size=True),
    },
    attrs={
        # the inverse RoPE: freqs and positions come together
        "has_freqs": attr("Whether freqs is passed.", False, True, default=False, abbrev="inv_rope"),
        "has_positions": attr("Whether positions is passed.", False, True, default=False, abbrev="pos"),
    },
    constraints=(
        "has_freqs == has_positions",
        _PAGE_SIZES.format("page_size"),
        _PAGE_SIZES.format("extra_page_size"),
        f"n_pages * page_size <= {_SLOT_LIMIT}",
        f"n_extra_pages * extra_page_size <= {_SLOT_LIMIT}",
        # the gfx950 kernel's head blocks: 16, 32 or 64 heads a program
        "n_heads == 16 or n_heads == 32 or n_heads == 64",
    ),
    inputs={
        "q": TensorSpec(
            description="Each token's query per head: the latent's 448 values, then 64 RoPE'd values.",
            shape=("n_tokens", "n_heads", 512),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=_FINITE,
        ),
        "kv_cache": _pool("This layer's SWA pool, sglang's V4 pages.", "n_pages", "page_size"),
        "indices": _slots("The SWA slots each token reads; -1: none.", "n_indices", "n_pages", "page_size"),
        "extra_kv_cache": _pool(
            "This layer's compressed pool, sglang's V4 pages.", "n_extra_pages", "extra_page_size"
        ),
        "extra_indices": _slots(
            "The compressed slots each token reads; -1: none.",
            "n_extra_indices",
            "n_extra_pages",
            "extra_page_size",
        ),
        "attn_sink": TensorSpec(
            description="Per-head logit in each softmax's denominator only.",
            shape=("n_heads",),
            dtype=_FLOAT32,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "sm_scale": ScalarSpec(
            description="Multiplies every score; DeepSeek-V4's is 512 ** -0.5.",
            dtype=DType.FLOAT32,
            interval=_POSITIVE_FLOAT32,
            default=512**-0.5,
        ),
        "freqs": TensorSpec(
            description=(
                "The model's RoPE table as sglang holds it, view_as_real(freqs_cis) flattened: per position 32 "
                "(cos, sin) pairs."
            ),
            shape=("n_positions", 64),
            dtype=_FLOAT32,
            present_when="has_freqs",
            distribution=_FINITE,
            lifetime="weight",
        ),
        "positions": TensorSpec(
            description="Each token's position, a row of freqs.",
            shape=("n_tokens",),
            dtype=DTypeSpec(any_of=(DType.INT64,)),
            present_when="has_positions",
            distribution=IntRangeDistribution(lo="0", hi="n_positions - 1"),
        ),
    },
    outputs={
        "output": TensorSpec(
            description="Each head's softmax-weighted sum of the keys it reads, 0 for a token that reads none.",
            shape=("n_tokens", "n_heads", 512),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            # the kernels weigh bf16 values with bf16-rounded probabilities and may merge split-K partials
            # held in bf16; the inverse RoPE rounds the output once more
            error_bounds=SqnrBound(min_sqnr_db=25.0),
        ),
    },
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=_kv_cache_layout("row_major")),
            # sglang slices each pool page out of a row padded to 576 bytes
            "padded_pages": LayoutVariant(
                layouts={"kv_cache": Deepseekv4KvPages(), "extra_kv_cache": Deepseekv4KvPages()},
                detect_facts=_kv_cache_layout("padded_pages"),
            ),
        }
    ),
    reference=Dsv4SparseDecodeReference(),
    baseline=Dsv4SparseDecodeBaseline(),
)

CONTRACTS = (SPARSE_MLA_VERIFY, DSV4_SPARSE_DECODE)
