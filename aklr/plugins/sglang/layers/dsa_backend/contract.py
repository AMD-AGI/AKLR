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
    LecunNormalDistribution,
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
    DsaDcpDecodeAbsorbPrepBaseline,
    DsaDcpDecodePrepBaseline,
    DsaDcpGlobalTopkAbsorbPrepBaseline,
    DsaKvStoreFp8Baseline,
    DsaSparseMlaDecodeBaseline,
    DsaSparseMlaPrefillBaseline,
    DsaTopkTransformBaseline,
)
from aklr.plugins.sglang.layers.dsa_backend.reference import (
    KV_ROW_BYTES,
    ROPE_DIM,
    DsaDcpDecodeAbsorbPrepReference,
    DsaDcpDecodePrepReference,
    DsaDcpGlobalTopkAbsorbPrepReference,
    DsaKvStoreFp8Reference,
    DsaSparseMlaReference,
    DsaTopkTransformReference,
)

__all__ = [
    "CONTRACTS",
    "DSA_DCP_DECODE_ABSORB_PREP",
    "DSA_DCP_DECODE_PREP",
    "DSA_DCP_GLOBAL_TOPK_ABSORB_PREP",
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
# MXFP8 q: a value one fp8 step off where the reference's log2 and the kernel's round a block's scale apart
_DECODE_Q_BOUND = SqnrBound(min_sqnr_db=40.0)

DSA_DCP_DECODE_PREP = OpContract(
    contract_id="dsa_dcp_decode_prep@1.0",
    description=(
        "What a DSA sparse MLA decode or target verify under decode context parallelism runs before its attention "
        "kernel on sglang 0.5.24's ROCm path (forward_triton_dcp_partial with sparse_mla_decode_gfx950), in one call "
        "where sglang makes two: slots, the global top-k as KV slots (-1: none), to this rank's (slot >= 0, slot % "
        "cp_world_size == rank) as local rows slot // cp_world_size at the front of local_slots in order, -1 after, "
        "and lengths their count (dcp_localize_compact); q_nope to MXFP8 per 32 values, e = clamp(ceil(log2(max(amax, "
        "1e-30) / 448)), -127, 127), q_scale e + 127, q_fp8 = fp8(x * 2^-e); q_rope repacked dense."
    ),
    op_type="dsa_backend",
    axes={
        "n_rows": axis("Query rows: tokens.", 1, 65536, is_var=True),
        "n_heads": axis("Query heads every DCP rank attends.", 16, 128, multiple_of=16),
        "n_queries": axis("Query heads of every row: the rows of q_nope and q_rope.", 16, 2**23, is_var=True),
        "topk": axis("Slots per row, 2048: all the kernel takes.", 2048, 2048),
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
    constraints=("n_queries == n_rows * n_heads",),
    inputs={
        "slots": TensorSpec(
            description="Each row's global top-k as KV slots, -1 where a slot is not selected.",
            shape=("n_rows", "topk"),
            dtype=_INT32,
            distribution=IntRangeDistribution(lo=-1, hi=2**24),
        ),
        "q_nope": TensorSpec(
            description=(
                "Each row's absorbed queries, 512 values a head, a head after a head: head h of row r at "
                "r * n_heads + h (heads any distance apart: sglang's are the first columns of [nope | rope] heads)."
            ),
            shape=("n_queries", 1, 512),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "q_rope": TensorSpec(
            description=f"Each row's RoPE queries, {ROPE_DIM} values a head, laid out as q_nope's.",
            shape=("n_queries", 1, ROPE_DIM),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "rank": ScalarSpec(
            description="This rank in the decode context parallel group.",
            dtype=DType.INT32,
            interval=(0, 7),
            default=0,
        ),
    },
    outputs={
        "local_slots": TensorSpec(
            description="This rank's slots as local rows at the front of each row, in order; -1 after.",
            shape=("n_rows", "topk"),
            dtype=_INT32,
            error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
        ),
        "lengths": TensorSpec(
            description="This rank's slot count per row.",
            shape=("n_rows",),
            dtype=_INT32,
            error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
        ),
        "q_fp8": TensorSpec(
            description="q_nope in fp8 at its MXFP8 block scales.",
            shape=("n_rows", "n_heads", 512),
            dtype=_FP8,
            error_bounds=_DECODE_Q_BOUND,
        ),
        "q_scale": TensorSpec(
            description="The MXFP8 block scales' exponents plus 127, 16 a head.",
            shape=("n_rows", "n_heads", 16),
            dtype=_UINT8,
            error_bounds=ToleranceBound(absolute_tolerance=1, relative_tolerance=0),
        ),
        "q_rope_out": TensorSpec(
            description="q_rope packed dense.",
            shape=("n_rows", "n_heads", ROPE_DIM),
            dtype=_BF16,
            error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
        ),
    },
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=_storage_facts("row_major")),
            # sglang's: q_nope and q_rope the column halves of the absorbed [nope | rope] query heads
            "strided_rows": LayoutVariant(
                layouts={"q_nope": StridedRows(), "q_rope": StridedRows()},
                detect_facts=_storage_facts("strided_rows"),
            ),
        }
    ),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=DsaDcpDecodePrepReference(),
    baseline=DsaDcpDecodePrepBaseline(),
)

# Not dsa_dcp_decode_prep@1.0 with another q_nope: its baseline is sglang's three launches, the bmm among them
DSA_DCP_DECODE_ABSORB_PREP = OpContract(
    contract_id="dsa_dcp_decode_absorb_prep@1.0",
    description=(
        "dsa_dcp_decode_prep with the queries' absorption in the same call, where sglang 0.5.24's ROCm path makes "
        "three (forward_absorb_rocm_prepare's torch.bmm of the replicated queries on bf16 weights at unit scale, then "
        "dsa_dcp_decode_prep's two): q_nope is the queries before absorption, 128 values a head, and what is "
        "quantized to MXFP8 is their absorbed form, bf16(q_nope . w_kc^T) per head, 512 values; slots, q_rope and "
        "every output as dsa_dcp_decode_prep's."
    ),
    op_type="dsa_backend",
    axes=DSA_DCP_DECODE_PREP.axes,
    attrs=DSA_DCP_DECODE_PREP.attrs,
    constraints=DSA_DCP_DECODE_PREP.constraints,
    inputs={
        "slots": DSA_DCP_DECODE_PREP.inputs["slots"],
        "q_nope": TensorSpec(
            description=(
                "Each row's queries before absorption, 128 values a head, a head after a head: head h of row r at "
                "r * n_heads + h (heads any distance apart: sglang's are the first columns of q_b's [nope | rope] "
                "heads)."
            ),
            shape=("n_queries", 1, 128),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "w_kc": TensorSpec(
            description=(
                "Per head, kv_b_proj's key rows as the absorption's weights: 512 rows of 128 values (sglang holds "
                "a DCP replica of them as their (heads, 128, 512) transpose, contiguous)."
            ),
            shape=("n_heads", 512, 128),
            dtype=_BF16,
            distribution=LecunNormalDistribution(fan_in=128),
            lifetime="weight",
        ),
        "q_rope": DSA_DCP_DECODE_PREP.inputs["q_rope"],
        "rank": DSA_DCP_DECODE_PREP.inputs["rank"],
    },
    outputs={
        **DSA_DCP_DECODE_PREP.outputs,
        "q_fp8": TensorSpec(
            description="The absorbed queries in fp8 at their MXFP8 block scales.",
            shape=("n_rows", "n_heads", 512),
            dtype=_FP8,
            error_bounds=_DECODE_Q_BOUND,
        ),
    },
    layout_variants=DSA_DCP_DECODE_PREP.layout_variants,
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=DsaDcpDecodeAbsorbPrepReference(),
    baseline=DsaDcpDecodeAbsorbPrepBaseline(),
)

# The decode context parallel group of sglang's top-k kernel the op takes: 8 ranks (its template has 2, 4 and 8)
_DCP_WORLD = 8

DSA_DCP_GLOBAL_TOPK_ABSORB_PREP = OpContract(
    contract_id="dsa_dcp_global_topk_absorb_prep@1.0",
    description=(
        "What a DSA layer's decode or target verify under decode context parallelism over 8 ranks runs on sglang "
        "0.5.24's ROCm path from the all-gathered candidate scores to its attention kernel, in one call where "
        "sglang makes up to four. out is dcp_global_slots_hip's: row r's candidates are rank k's first "
        "min((global_lens[r] + 7 - k) // 8, topk) scores of gathered[k * n_rows + r]; out[r] holds its topk highest "
        "(all of them when fewer), page_table[r, p // span] * span + p % span for one of this rank's (p: positions[r] "
        "at its entry), -1 for another rank's, then -1. Scores rank by their float32 bits as numbers (-0 under +0); "
        "of equal ones at the cut, the first in sglang's order are taken; a row's order is the kernel's (the "
        "reference's check). The other outputs are dsa_dcp_decode_absorb_prep's with out as its slots."
    ),
    op_type="dsa_backend",
    axes={
        "n_rows": DSA_DCP_DECODE_PREP.axes["n_rows"],
        "n_gathered": axis("Rows of the gathered scores: 8 a query row.", 8, 8 * 65536, is_var=True),
        "n_pages": axis("Page table columns.", 1, _CONTEXT_LIMIT, is_var=True, any_size=True),
        "n_heads": DSA_DCP_DECODE_PREP.axes["n_heads"],
        "n_queries": DSA_DCP_DECODE_PREP.axes["n_queries"],
        "topk": DSA_DCP_DECODE_PREP.axes["topk"],
    },
    constraints=(f"n_gathered == {_DCP_WORLD} * n_rows", "n_queries == n_rows * n_heads"),
    inputs={
        "gathered": TensorSpec(
            description="Each rank's candidate scores, rank-major: rank k's of row r at k * n_rows + r.",
            shape=("n_gathered", "topk"),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            distribution=_FINITE,
        ),
        "positions": TensorSpec(
            description="This rank's candidates' positions in their sequence.",
            shape=("n_rows", "topk"),
            dtype=_INT32,
            distribution=IntRangeDistribution(lo=0, hi="512 * n_pages - 1"),
        ),
        "global_lens": TensorSpec(
            description="Each row's visible keys over the whole group.",
            shape=("n_rows",),
            dtype=_INT32,
            distribution=IntRangeDistribution(lo="448 * n_pages", hi="512 * n_pages"),
        ),
        "page_table": TensorSpec(
            description="This rank's physical pages of each row's request.",
            shape=("n_rows", "n_pages"),
            dtype=_INT32,
            distribution=IntRangeDistribution(lo=0, hi=2**20),
        ),
        "q_nope": DSA_DCP_DECODE_ABSORB_PREP.inputs["q_nope"],
        "w_kc": DSA_DCP_DECODE_ABSORB_PREP.inputs["w_kc"],
        "q_rope": DSA_DCP_DECODE_ABSORB_PREP.inputs["q_rope"],
        "span": ScalarSpec(
            description="Positions a page holds over the group: the page size times 8.",
            dtype=DType.INT32,
            # from 512, sglang's own: positions run up to 512 * n_pages - 1, which a narrower page carries
            # past page_table, where the reference (clamps the page), the op's kernel (-1) and sglang's
            # (reads on) differ
            interval=(512, 2**20),
            default=512,
        ),
        "rank": DSA_DCP_DECODE_PREP.inputs["rank"],
    },
    outputs={
        "out": TensorSpec(
            description="Each row's winners as this rank's slots, -1 for another rank's, then -1.",
            shape=("n_rows", "topk"),
            dtype=_INT32,
            error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
        ),
        **DSA_DCP_DECODE_ABSORB_PREP.outputs,
    },
    layout_variants=DSA_DCP_DECODE_PREP.layout_variants,
    # a row's order in out and in local_slots is the kernel's (the reference's check)
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    reference=DsaDcpGlobalTopkAbsorbPrepReference(),
    baseline=DsaDcpGlobalTopkAbsorbPrepBaseline(),
)

_INT64 = DTypeSpec(any_of=(DType.INT64,))

DSA_KV_STORE_FP8 = OpContract(
    contract_id="dsa_kv_store_fp8@1.0",
    description=(
        "A DSA model's MLA KV-cache write in the fp8_ds_mla row format under decode context parallelism, in one call "
        "where sglang 0.5.24 makes two (quantize_k_cache_separate, then the DCP-sharded set_mla_kv_buffer scatter): a "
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
            # a value at a rounding tie may land on the next fp8 code of the reference's; the scales, the
            # RoPE part and the rows not written are held byte for byte (the reference's check)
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
    DSA_DCP_DECODE_PREP,
    DSA_DCP_DECODE_ABSORB_PREP,
    DSA_KV_STORE_FP8,
    DSA_DCP_GLOBAL_TOPK_ABSORB_PREP,
)
