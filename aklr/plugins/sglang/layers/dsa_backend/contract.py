# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    ATTENTION_FP8_SNR,
    DTYPE_TRAITS,
    CausalTopkDistribution,
    CuSeqlensDistribution,
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    PermutationDistribution,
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
from aklr.plugins.sglang.layers.dsa_backend.baseline import (
    DsaKvStoreFp8Baseline,
    DsaSparseMlaDecodeBaseline,
    DsaSparseMlaPrefillBaseline,
    DsaTopkTransformBaseline,
)
from aklr.plugins.sglang.layers.dsa_backend.reference import (
    KV_ROW_BYTES,
    ROPE_DIM,
    DsaKvStoreFp8Reference,
    DsaSparseMlaReference,
    DsaTopkTransformReference,
)

__all__ = [
    "CONTRACTS",
    "DSA_KV_STORE_FP8",
    "DSA_SPARSE_MLA_DECODE",
    "DSA_SPARSE_MLA_PREFILL",
    "DSA_TOPK_TRANSFORM",
    "NATIVES",
]

_FP8 = DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,))
_INT32 = DTypeSpec(any_of=(DType.INT32,))
_FINITE = FiniteDistribution()
_POSITIVE_FLOAT32 = (2.0**-149, DTYPE_TRAITS["float32"].largest_finite_value)
# The KV pool bytes the kernels address: the decode's FlyDSL kernels' buffer descriptors hold the
# pool's size and its offsets as unsigned 32-bit values, so 4 GiB; the decode's and the prefill's
# Triton kernels take 64-bit offsets past 2 GiB.
_POOL_BYTES = 2**32 - 1
# The DSA models' context, 2^20 tokens, and room for the draft tokens sglang's tables add past it
_CONTEXT_LIMIT = 2**20 + 4096
# GLM-5's softmax scale, 1 / sqrt(nope_dim + rope_dim): the default bench's inputs take
_SM_SCALE = 0.0625
# The sglang kernel a call replaces, the baseline: the triton DSA backend's (decode:
# _forward_triton_decode's split-K kernel, prefill: triton_sparse_mla_fwd), or the tilelang DSA
# backend's tilelang_sparse_fwd (DeepseekSparseAttnBackend._forward_tilelang)
NATIVES = ("triton", "tilelang")
_NATIVE = {
    "native": attr(
        "The sglang kernel the call replaces, the baseline: the triton DSA backend's or tilelang_sparse_fwd.",
        *NATIVES,
        default=NATIVES[0],
        param_name="native",
        optional=True,
    ),
}

DSA_SPARSE_MLA_DECODE = OpContract(
    contract_id="dsa_sparse_mla_decode@1.0",
    description=(
        "sglang's DSA backend's sparse MLA decode on one rank, kv_b_proj absorbed "
        "(DeepseekSparseAttnBackend._forward_triton_decode): each head of each token attends "
        "the KV pool rows its top-k slots name (-1: none) with scores q . row * sm_scale, q "
        "and the rows the fp8 values sglang holds, unscaled; the output is the "
        "softmax-weighted sum of the rows' latent parts, 0 for a token that reads no row."
    ),
    op_type="dsa_backend",
    axes={
        "n_tokens": axis("Tokens in this call, one query each.", 1, 65536, is_var=True),
        "n_heads": axis("Query heads on this rank.", 1, 128),
        "kv_dim": axis("A query head and a KV row: the latent, then 64 RoPE values.", 192, 576),
        "topk": axis("Top-k entries per token.", 1, 65536),
        "n_slots": axis("Rows of the KV pool.", 1, 2**31 - 1, is_var=True, any_size=True),
        "kv_lora_rank": derived_axis(
            "The latent's width: a row's first part, and the output's.",
            f"kv_dim - {ROPE_DIM}",
        ),
    },
    attrs=_NATIVE,
    constraints=(
        "kv_lora_rank % 128 == 0",
        # distinct top-k entries, -1 among them
        "topk <= n_slots + 1",
        f"n_slots * kv_dim <= {_POOL_BYTES}",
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
            description=("This layer's KV pool: a row per slot, the latent then the RoPE part."),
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
            # sglang's own kernel, which rounds the softmax weights to fp8, comes to about
            # 33 dB on these inputs
            error_bounds=ATTENTION_FP8_SNR,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=DsaSparseMlaReference(),
    baseline=DsaSparseMlaDecodeBaseline(),
)

DSA_SPARSE_MLA_PREFILL = OpContract(
    contract_id="dsa_sparse_mla_prefill@1.0",
    description=(
        "sglang's DSA backend's sparse MLA prefill on one rank, kv_b_proj absorbed "
        "(DeepseekSparseAttnBackend.forward_extend's triton_sparse_mla_fwd): each head of each "
        "token attends the KV pool rows its top-k slots name (-1: none) with scores q . row * "
        "sm_scale, q and the rows the fp8 values sglang holds, unscaled; the output is the "
        "softmax-weighted sum of the rows' latent parts, 0 for a token that reads no row. Benched "
        "as a new sequence's tokens: token i names min(i + 1, topk) slots, then -1."
    ),
    op_type="dsa_backend",
    axes=DSA_SPARSE_MLA_DECODE.axes,
    attrs=_NATIVE,
    constraints=DSA_SPARSE_MLA_DECODE.constraints,
    inputs={
        **DSA_SPARSE_MLA_DECODE.inputs,
        "topk_indices": TensorSpec(
            description=(
                "The slots each token attends; -1: none. Drawn as sglang's indexer picks them for "
                "a new sequence: a token's positions while it has at most topk, else topk of them."
            ),
            shape=("n_tokens", "topk"),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            distribution=CausalTopkDistribution(hi="n_slots - 1"),
        ),
    },
    outputs=DSA_SPARSE_MLA_DECODE.outputs,
    layout_variants=DSA_SPARSE_MLA_DECODE.layout_variants,
    reference=DsaSparseMlaReference(),
    baseline=DsaSparseMlaPrefillBaseline(),
)

DSA_TOPK_TRANSFORM = OpContract(
    contract_id="dsa_topk_transform@1.0",
    description=(
        "sglang's DSA indexer top-k on HIP (sgl_kernel.fast_topk_transform_fused): each row "
        "selects the topk highest of its first lengths scores and writes their slots in the "
        "page_size=1 page table of its sequence, the cu_seqlens_q range holding the row; a row "
        "of at most topk scores writes all of its slots in order, then -1."
    ),
    op_type="dsa_backend",
    axes={
        "n_tokens": axis("Rows, one per token.", 1, 65536, is_var=True),
        "n_candidates": axis("Scores per row.", 1, _CONTEXT_LIMIT, is_var=True, any_size=True),
        "n_seqs": axis("Sequences.", 1, 65536, is_var=True, any_size=True),
        "n_starts": axis("Sequence boundaries: n_seqs + 1.", 2, 65537, is_var=True, any_size=True),
        "n_slots": axis("Page table columns.", 1, _CONTEXT_LIMIT, is_var=True, any_size=True),
        "topk": axis("Slots per row, 2048: all sglang's kernel takes.", 2048, 2048),
    },
    constraints=("n_starts == n_seqs + 1", "n_seqs <= n_tokens"),
    inputs={
        "score": TensorSpec(
            description="Candidate scores per row.",
            shape=("n_tokens", "n_candidates"),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            distribution=PermutationDistribution(),
        ),
        "lengths": TensorSpec(
            description="Valid candidates per row, a prefix its page table covers.",
            shape=("n_tokens",),
            dtype=_INT32,
            distribution=IntRangeDistribution(lo="0", hi="min(n_candidates, n_slots)"),
        ),
        "page_table_size_1": TensorSpec(
            description="Each sequence's slot of each candidate position, distinct within a row.",
            shape=("n_seqs", "n_slots"),
            dtype=_INT32,
            distribution=IntRangeDistribution(lo="0", hi="n_slots - 1", distinct=True),
        ),
        "cu_seqlens_q": TensorSpec(
            description="Each sequence's first row, then n_tokens.",
            shape=("n_starts",),
            dtype=_INT32,
            distribution=CuSeqlensDistribution(min_seqlen=1, total="n_tokens"),
        ),
    },
    outputs={
        "out_page_indices": TensorSpec(
            description="Selected slots; -1 after a short row's entries.",
            shape=("n_tokens", "topk"),
            dtype=_INT32,
            error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
        )
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    # Ties and a full row's order are the kernel's choice (the reference's check).
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    reference=DsaTopkTransformReference(),
    baseline=DsaTopkTransformBaseline(),
)


_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))


def _storage_facts(value: str) -> tuple[LayoutFact, ...]:
    return (LayoutFact(location="arg", name="storage", expected_value=value),)


_UINT8 = DTypeSpec(any_of=(DType.UINT8,))
_INT64 = DTypeSpec(any_of=(DType.INT64,))

DSA_KV_STORE_FP8 = OpContract(
    contract_id="dsa_kv_store_fp8@1.0",
    description=(
        "A DSA model's MLA KV-cache write in the fp8_ds_mla row format under decode context parallelism, in one call "
        "where sglang 1.0.0 makes two (quantize_k_cache_separate, then the DCP-sharded set_mla_kv_buffer scatter): a "
        "token's row is its k_nope per 128 values as fp8 at the scale 2^ceil(log2(max(amax / 448, 1e-4))) (Kimi-K3.1's "
        "power-of-two tile scales), those four scales in float32, then its k_rope in bf16. A token's widened slot s is "
        "rank s % cp_world_size's, at row s // cp_world_size of kv_buffer: this rank's tokens' rows are stored there; "
        "slot 0 (sglang's graph padding) and the other ranks' tokens write nothing."
    ),
    op_type="dsa_backend",
    axes={
        "n_tokens": axis("Tokens in this call, padding rows included.", 1, 65536, is_var=True),
        "n_slots": axis("Rows of this rank's KV buffer.", 1, 2**26, is_var=True, any_size=True),
    },
    attrs={
        "cp_world_size": attr(
            "Ranks of the decode context parallel group the KV cache is sharded over by token.",
            8,
            1,
            2,
            4,
            param_name="cp_world_size",
            abbrev="cp",
        ),
    },
    inputs={
        "k_nope": TensorSpec(
            description="Each token's compressed key, 512 values (rows any distance apart; the 1 a heads dimension).",
            shape=("n_tokens", 1, 512),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "k_rope": TensorSpec(
            description=f"Each token's RoPE key, {ROPE_DIM} values (rows any distance apart).",
            shape=("n_tokens", 1, ROPE_DIM),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "loc": TensorSpec(
            description="Each token's widened slot; 0 is not written.",
            shape=("n_tokens",),
            dtype=_INT64,
            distribution=IntRangeDistribution(lo=0, hi="cp_world_size * n_slots - 1", distinct=True),
        ),
        "kv_buffer": TensorSpec(
            description=(
                f"This rank's KV rows of the layer, {KV_ROW_BYTES} bytes each: 512 fp8 values, four float32 scales, "
                f"{ROPE_DIM} bf16 values. The tokens' rows are stored into it."
            ),
            shape=("n_slots", KV_ROW_BYTES),
            dtype=_UINT8,
            distribution=_FINITE,
            mutable=True,
            # a value at a rounding tie may land on the next fp8 code of the reference's
            error_bounds=ToleranceBound(absolute_tolerance=1, relative_tolerance=0),
        ),
        "rank": ScalarSpec(
            description="This rank in the decode context parallel group.",
            dtype=DType.INT32,
            interval=(0, 7),
            default=0,
        ),
    },
    outputs={
        "no_values": TensorSpec(
            description="No values: the op's one result is kv_buffer, and a contract declares an output.",
            shape=(0,),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            error_bounds=SqnrBound(min_sqnr_db=0.0),
        ),
    },
    constraints=("n_tokens <= cp_world_size * n_slots",),
    layout_variants=LayoutVariantsSpec(
        by_name={
            # a registered contract's first variant; the route names strided_rows, dense rows too
            "row_major": LayoutVariant(detect_facts=_storage_facts("row_major")),
            # sglang's: k_nope and k_rope column slices of the kv_a projection's output
            "strided_rows": LayoutVariant(
                layouts={"k_nope": StridedRows(), "k_rope": StridedRows()},
                detect_facts=_storage_facts("strided_rows"),
            ),
        }
    ),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=DsaKvStoreFp8Reference(),
    baseline=DsaKvStoreFp8Baseline(),
)

CONTRACTS = (
    DSA_SPARSE_MLA_DECODE,
    DSA_SPARSE_MLA_PREFILL,
    DSA_TOPK_TRANSFORM,
    DSA_KV_STORE_FP8,
)
