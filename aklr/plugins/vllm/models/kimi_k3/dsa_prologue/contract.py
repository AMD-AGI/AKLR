# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's DSA decode prologue on one rank, as vLLM runs it on ROCm between a DSA layer's qkv_a projection and its
query gather (``models/kimi_k3/amd/dsa.py``, a multi-stream decode step): the q and kv RMS norms of the projection's
row, the kv row's fp8_ds_mla record into the KV cache, and the index key's LayerNorm. vLLM extends the qkv_a weight
with the index key and head-weight rows where its amd_kernels prologue may take the layer, so a row is [q | kv | k_pe
| index key | head weights]; where that prologue declines the step (it takes KV blocks of 64 tokens only) vLLM runs
the launches apart, the key's after two more GEMMs of the same rows. This op is the four in one, on the extended row,
and hands the normalized key and the head weights on as rows of their own: the index's key store and query
preparation take them (``kimi_k3_fp4_indexer_decode_prep``).

vLLM packs every DSA layer's MLA and index pages into a block row, so a KV block is any number of tokens and any
distance from the next (``strided_rows``). The index pages lie in the same block rows: an op that wrote both would
take two tensors that share their bytes' range, which no AKLR op does, so the key store is not this op's."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    LogUniformDistribution,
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
    axis,
    derived_axis,
)
from aklr.plugins.vllm.models.kimi_k3.dsa_prologue.baseline import KimiK3DsaPrologueBaseline
from aklr.plugins.vllm.models.kimi_k3.dsa_prologue.reference import (
    FP8_LARGEST,
    KV_LORA_RANK,
    RECORD_BYTES,
    ROPE_DIM,
    SCALE_FLOOR,
    TILE,
    KimiK3DsaPrologueReference,
)
from aklr.plugins.vllm.models.kimi_k3.fp4_indexer_decode_prep.reference import HEAD_DIM

__all__ = ["CONTRACTS", "KIMI_K3_DSA_PROLOGUE"]

# Kimi-K3.1's rms_norm_eps
_EPS = 1e-5
# a row's columns past q: kv, k_pe and the index key, before the head weights
_FIXED_COLS = KV_LORA_RANK + ROPE_DIM + HEAD_DIM

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_UINT8 = DTypeSpec(any_of=(DType.UINT8,))
_INT64 = DTypeSpec(any_of=(DType.INT64,))
_FINITE = FiniteDistribution()
# about [0.5, 1.5]
_NORM_WEIGHT = LogUniformDistribution(log2_lo="-1", log2_hi="0.58")
# A norm's output against the float32 rule rounded once: a kernel's sums, in its own order, and its rsqrt put a
# value at a rounding tie on the other side, one bf16 step (at most 2**-7 of the value) away. A CPU model of the
# kernel's arithmetic has 0.9998 or more of the values bit-equal in each of 47 draws of 5 to 240 rows, the rest
# one step off.
_BF16_STEP = ToleranceBound(absolute_tolerance=0, relative_tolerance=2**-7)
# The key's LayerNorm output is a sum, w * (rstd * c) + b, and two float32 evaluations of it (the kernel's sums and
# rsqrt, the reference's, torch's own kernel's) put the product a few float32 steps apart. Where
# product and bias cancel that is many bf16 steps of the small sum, which no bound relative to it holds: of the
# bench's draws (weight up to 1.5, a standardized key and a bias under 5: products and biases under 8) a CPU model
# of the kernel's arithmetic has 9 of 5.8 million values past one bf16 step, each a sum under 5e-5 of a product and
# a bias of 0.1 to 2, in 8 of the 47 workloads' 376 input sets (the GPU's first run: one of 18). The two float32
# values lie at most 2**-19.4 apart over all of them; the bound allows 2**-17, 16 float32 steps of a product under
# 8, besides the bf16 step. A value two bf16 steps off at an ordinary magnitude, a key without its bias, with its mean left in
# or its variance over 127 values is past it.
_KEY_STEP = ToleranceBound(absolute_tolerance=2**-17, relative_tolerance=2**-7)
_EXACT = ToleranceBound(absolute_tolerance=0, relative_tolerance=0)


def _storage_facts(value: str) -> tuple[LayoutFact, ...]:
    return (LayoutFact(location="arg", name="storage", expected_value=value),)


KIMI_K3_DSA_PROLOGUE = OpContract(
    contract_id="kimi_k3_dsa_prologue@1.0",
    description=(
        "vLLM's Kimi-K3.1 DSA decode prologue on one rank. A row of qkv is [q (q_lora_rank) | kv (512) | k_pe (64) | "
        "index key (128) | head weights (n_heads)]. In float32, q_c = bf16(q * rsqrt(mean(q**2) + eps) * "
        "q_norm_weight) and kv_c the same of kv with kv_norm_weight (aiter's rms_norm); index_key = "
        "bf16(key_norm_weight * (rsqrt(mean(c**2) + eps) * c) + key_norm_bias), c the index key less its mean "
        "(F.layer_norm); index_weights is the head weights as they are. Row r < min(n_rows, n_kv_slots) with s = "
        f"kv_slots[r] in [0, n_blocks * block_size) stores its fp8_ds_mla record ({RECORD_BYTES} bytes) at "
        f"kv_cache[s // block_size, s % block_size]: per {TILE} columns of kv_c the scale "
        f"2^ceil(log2(max(amax / {FP8_LARGEST:g}, {SCALE_FLOOR:g}))) in float32, the columns' e4m3 codes of value / "
        "scale (to nearest, ties to even), then the four float32 scales, then k_pe's bf16 bytes "
        "(concat_and_cache_mla). A row with another slot stores nothing; every other byte of the cache is left as "
        "it is."
    ),
    op_type="dsa_prologue",
    axes={
        "n_rows": axis("Rows of the step: its decode tokens, graph padding included.", 1, 65536, is_var=True),
        "q_lora_rank": axis("Columns of q: whole 512s.", 512, 8192, multiple_of=512),
        "qkv_cols": axis(
            "Columns of a row of the extended qkv_a projection: whole 16 bytes.",
            512 + _FIXED_COLS + 8,
            8192 + _FIXED_COLS + 64,
            multiple_of=8,
        ),
        "n_heads": derived_axis(
            "Index heads: the row's last columns.", f"qkv_cols - q_lora_rank - {_FIXED_COLS}"
        ),
        # the kernel reads as many slots as there are, and reaches its records through them: any count and any
        # cache size serve
        "n_kv_slots": axis("Slots of vLLM's KV slot mapping.", 1, 65536, is_var=True, any_size=True),
        "n_blocks": axis("Blocks of the KV cache.", 1, 2**24, is_var=True, any_size=True),
        "block_size": axis("Tokens of a block of the KV cache.", 1, 65536, is_var=True, any_size=True),
    },
    constraints=(
        # 8 to 64 index heads
        f"qkv_cols - q_lora_rank >= {_FIXED_COLS + 8}",
        f"qkv_cols - q_lora_rank <= {_FIXED_COLS + 64}",
        # a slot is 31 bits; the drawn slots are distinct
        "n_blocks * block_size <= 2147483647",
        "n_kv_slots <= n_blocks * block_size",
    ),
    inputs={
        "qkv": TensorSpec(
            description="The extended qkv_a projection of the step's rows (fused_qkv_a_proj's output).",
            shape=("n_rows", "qkv_cols"),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "q_norm_weight": TensorSpec(
            description="q_a_layernorm's weight.",
            shape=("q_lora_rank",),
            dtype=_BF16,
            distribution=_NORM_WEIGHT,
            lifetime="weight",
        ),
        "kv_norm_weight": TensorSpec(
            description="kv_a_layernorm's weight.",
            shape=(KV_LORA_RANK,),
            dtype=_BF16,
            distribution=_NORM_WEIGHT,
            lifetime="weight",
        ),
        "key_norm_weight": TensorSpec(
            description="The index key LayerNorm's weight, in bf16 as vLLM applies it.",
            shape=(HEAD_DIM,),
            dtype=_BF16,
            distribution=_NORM_WEIGHT,
            lifetime="weight",
        ),
        "key_norm_bias": TensorSpec(
            description="The index key LayerNorm's bias, in bf16 as vLLM applies it.",
            shape=(HEAD_DIM,),
            dtype=_BF16,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "kv_cache": TensorSpec(
            description=(
                f"This layer's KV cache, as vLLM views it: blocks of block_size tokens, a token's {RECORD_BYTES} "
                "bytes its fp8_ds_mla record. The rows' records are stored into it."
            ),
            shape=("n_blocks", "block_size", RECORD_BYTES),
            dtype=_UINT8,
            # the bytes before the call: any
            distribution=IntRangeDistribution(lo=0, hi=255),
            mutable=True,
            # The records' values in the reference's tile scales (the reference's check): a code one e4m3 step
            # (2**-3 of a value, 2**-9 below 2**-6) off where kv_c's value is a bf16 step off at a rounding
            # boundary; a tile whose largest value is a step off at a power of two holds every value at twice or
            # half the scale, half a coarser step more. The check also holds every byte outside the records and
            # k_pe's bytes to the reference's, the scales to one power of two with one in a hundred off at most,
            # and 0.99 of the codes under an equal scale equal (the CPU model: every byte the reference's in 47
            # draws).
            error_bounds=ToleranceBound(absolute_tolerance=2**-8, relative_tolerance=2**-3 + 2**-5),
        ),
        "kv_slots": TensorSpec(
            description=(
                "Each row's slot of the KV cache (block slot // block_size, token slot % block_size), the ones "
                "stored distinct; negative for a token another rank owns and for padding."
            ),
            shape=("n_kv_slots",),
            dtype=_INT64,
            # drawn in the cache, so that every timed row is stored: the skipped slots are the unit tests'
            distribution=IntRangeDistribution(lo=0, hi="n_blocks * block_size - 1", distinct=True),
        ),
        "eps": ScalarSpec(
            description="Added to the mean square of the two RMS norms and to the LayerNorm's variance.",
            dtype=DType.FLOAT32,
            interval=(2.0**-60, 1.0),
            default=_EPS,
        ),
    },
    outputs={
        "q_c": TensorSpec(
            description="Each row's normalized q: the query projections' input.",
            shape=("n_rows", "q_lora_rank"),
            dtype=_BF16,
            error_bounds=_BF16_STEP,
        ),
        "kv_c": TensorSpec(
            description="Each row's normalized kv: the latent its record holds.",
            shape=("n_rows", KV_LORA_RANK),
            dtype=_BF16,
            error_bounds=_BF16_STEP,
        ),
        "index_key": TensorSpec(
            description="Each row's index key after its LayerNorm (k_index_norm's output): what the key store takes.",
            shape=("n_rows", HEAD_DIM),
            dtype=_BF16,
            error_bounds=_KEY_STEP,
        ),
        "index_weights": TensorSpec(
            description="Each row's index head weights (wv_index's output), the row's last columns as they are.",
            shape=("n_rows", "n_heads"),
            dtype=_BF16,
            error_bounds=_EXACT,
        ),
    },
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=_storage_facts("row_major")),
            # vLLM's: a block a dense run of the packed block row, the next a row's bytes on
            "strided_rows": LayoutVariant(
                layouts={"kv_cache": StridedRows()},
                detect_facts=_storage_facts("strided_rows"),
            ),
        }
    ),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=KimiK3DsaPrologueReference(),
    baseline=KimiK3DsaPrologueBaseline(),
)

CONTRACTS = (KIMI_K3_DSA_PROLOGUE,)
