# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A Kimi-K3.1 DSA layer from the stream entering it to what its attention takes on one rank, in a decode step, as
vLLM runs it on ROCm (``KimiDecoderLayer.forward_attn_residual`` and ``KimiK3DSAMultiStreamMLAWrapper.forward``,
``models/kimi_k3/amd``): the attention side's attention-residual read (``_apply_attn_res``), the extended qkv_a
projection (``fused_qkv_a_proj``, whose weight vLLM extends with the index key and head-weight rows where its
prologue path may take the layer), the prologue (``_ms_prologue``: the q and kv RMS norms, the kv row's fp8_ds_mla
record into the KV cache, the index key's LayerNorm) and the output gate's projection (``g_proj``, which vLLM
runs on its auxiliary stream and whose sigmoid its combine takes). Four launches of vLLM's, the first and the
third AKLR's own ops there (``kimi_k3_attn_res``, ``kimi_k3_dsa_prologue``); what lies between and behind them
in vLLM's forward (the query gather, the index's query projection and preparation, the scores, the sparse
attention, the combine) stays vLLM's and reads this op's outputs.

A layer's place in the bank is a scenario (the rows written before it, whether it starts a block), as
``kimi_k3_kda_pre``'s: a launch is built for it. Kimi-K3.1's 24 DSA layers read 1 to 8 rows and start no block.

The KV cache is ``kimi_k3_dsa_prologue``'s: a KV block of any number of tokens, any distance from the next
(``strided_rows``). The index pages lie in the same block rows, so the index key's store is not this op's
either: the normalized key and the head weights go on as rows of their own
(``kimi_k3_fp4_indexer_decode_prep``)."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    LecunNormalDistribution,
    LogUniformDistribution,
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
from aklr.plugins.vllm.models.kimi_k3.dsa_pre.baseline import KimiK3DsaPreBaseline
from aklr.plugins.vllm.models.kimi_k3.dsa_pre.reference import KimiK3DsaPreReference
from aklr.plugins.vllm.models.kimi_k3.dsa_prologue.reference import (
    FP8_LARGEST,
    KV_LORA_RANK,
    RECORD_BYTES,
    ROPE_DIM,
    SCALE_FLOOR,
    TILE,
)
from aklr.plugins.vllm.models.kimi_k3.fp4_indexer_decode_prep.reference import HEAD_DIM

__all__ = ["CONTRACTS", "KIMI_K3_DSA_PRE"]

# a row's columns past q: kv, k_pe and the index key, before the head weights
_FIXED_COLS = KV_LORA_RANK + ROPE_DIM + HEAD_DIM

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_UINT8 = DTypeSpec(any_of=(DType.UINT8,))
_INT64 = DTypeSpec(any_of=(DType.INT64,))
_FINITE = FiniteDistribution()
# an RMSNorm's weight: about [0.5, 1.5]
_NORM_WEIGHT = LogUniformDistribution(log2_lo="-1", log2_hi="0.58")
_EXACT = ToleranceBound(absolute_tolerance=0, relative_tolerance=0)
# A projection's row as a kernel sums it against the reference's: each value is a sum of model_dim products rounded
# once to bf16, of an x that is itself one rounding of a mix. A kernel's sums, in its own order, put some values
# of x and of the row a bf16 step from the reference's (a rounding tie taken the other way), and a sum that
# cancels is small beside its step, so no bound relative to an element holds: the row is held as a signal, at a
# bf16 GEMM's SQNR. The same bound holds what the row's norms make of it: q_c, kv_c and the index key each take
# one more rounding of a row that is a step off in places. A CPU model of another right implementation (every
# stage in float64 from its own inputs, each float32 value off by 1e-5 of itself before its rounding: one value
# of x in 700 a step off, one of the row's in ten) reads 56 dB at the least over 24 draws of 5 and 10 rows at
# Kimi-K3.1's widths, and 62 dB with the values 1e-7 off. A norm's weight left out, a mix of equal weights, the
# key's mean left in or its bias out, kv's columns 16 on, the gate's sigmoid and scaled head weights read 28 dB
# at the most. (An epsilon of 1e-3 for 1e-5 reads 56 dB: on rows of unit size no bound tells the two.)
_ROW = SqnrBound(min_sqnr_db=45.0)


def _tensor(description, shape, dtype=_BF16, distribution=_FINITE, *, weight=False, **kwargs):
    return TensorSpec(
        description=description,
        shape=shape,
        dtype=dtype,
        distribution=distribution,
        lifetime="weight" if weight else "per_call",
        **kwargs,
    )


def _output(description, shape, bound=_ROW):
    return TensorSpec(description=description, shape=shape, dtype=_BF16, error_bounds=bound)


def _storage_facts(value: str) -> tuple[LayoutFact, ...]:
    return (LayoutFact(location="arg", name="storage", expected_value=value),)


KIMI_K3_DSA_PRE = OpContract(
    contract_id="kimi_k3_dsa_pre@1.0",
    description=(
        "A Kimi-K3.1 DSA layer from the stream entering it to its attention's inputs on one rank, in a decode "
        "step, as vLLM's KimiDecoderLayer and its multi-stream DSA wrapper run it. p = prefix + delta rounded to "
        "bf16, stored back to prefix; with write_bank, bank[:, n_blocks] = p. x: the rows bank[:, :n_blocks] and "
        "p, each row r scoring (r . (res_proj_weight * res_norm_weight)) * rsqrt(mean(r**2) + eps), mixed by the "
        "softmax of the scores, the mix normalized by rsqrt(mean(mix**2) + eps) * in_norm_weight, rounded to bf16 "
        "(kimi_k3_attn_res). The extended qkv_a projection x qkv_weight^T, rounded to bf16: a row is [q "
        "(q_lora_rank) | kv (512) | k_pe (64) | index key (128) | head weights (n_heads)]. In float32, q_c = "
        "bf16(q * rsqrt(mean(q**2) + eps) * q_norm_weight) and kv_c the same of kv with kv_norm_weight; index_key "
        "= bf16(key_norm_weight * (rsqrt(mean(c**2) + eps) * c) + key_norm_bias), c the index key less its mean; "
        "index_weights is the head weights as they are. Row r < min(n_tokens, n_kv_slots) with s = kv_slots[r] in "
        f"[0, n_kv_blocks * kv_block_size) stores its fp8_ds_mla record ({RECORD_BYTES} bytes) at kv_cache[s // "
        f"kv_block_size, s % kv_block_size]: per {TILE} columns of kv_c the scale 2^ceil(log2(max(amax / "
        f"{FP8_LARGEST:g}, {SCALE_FLOOR:g}))) in float32, the columns' e4m3 codes of value / scale (to nearest, "
        "ties to even), then the four float32 scales, then k_pe's bf16 bytes (kimi_k3_dsa_prologue); a row with "
        "another slot stores nothing, and every other byte of the cache is left as it is. gate = x gate_weight^T "
        "rounded to bf16, as it is: the output gate before its sigmoid."
    ),
    op_type="dsa_pre",
    axes={
        "n_tokens": axis(
            "Rows of the step: its decode tokens, graph padding included.", 1, 65536, is_var=True
        ),
        "model_dim": axis("Hidden size.", 256, 8192, multiple_of=256),
        "n_bank_rows": axis("Rows the bank holds per token.", 2, 16),
        "q_lora_rank": axis("Columns of q: whole 512s.", 512, 8192, multiple_of=512),
        "qkv_rows": axis(
            "qkv_weight's rows, the columns of a row of the extended qkv_a projection: whole 16 bytes.",
            512 + _FIXED_COLS + 8,
            8192 + _FIXED_COLS + 64,
            multiple_of=8,
        ),
        "n_heads": derived_axis(
            "Index heads: the projection's last columns.", f"qkv_rows - q_lora_rank - {_FIXED_COLS}"
        ),
        "gate_dim": axis(
            "gate_weight's rows: the attention's output width on this rank.", 16, 8192, multiple_of=16
        ),
        # the kernel reads as many slots as there are, and reaches its records through them: any count and any
        # cache size serve
        "n_kv_slots": axis("Slots of vLLM's KV slot mapping.", 1, 65536, is_var=True, any_size=True),
        "n_kv_blocks": axis("Blocks of the KV cache.", 1, 2**24, is_var=True, any_size=True),
        "kv_block_size": axis("Tokens of a block of the KV cache.", 1, 65536, is_var=True, any_size=True),
    },
    attrs={
        "n_blocks": attr(
            "Bank rows written so far, all of which the mix reads.",
            8,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            default=8,
            param_name="n_blocks",
            abbrev="blocks",
        ),
        "write_bank": attr(
            "Whether p also becomes bank row n_blocks: the layer starts a block.",
            False,
            True,
            default=False,
            param_name="write_bank",
            abbrev="write",
        ),
    },
    constraints=(
        "n_blocks <= n_bank_rows",
        "(not write_bank) or n_blocks < n_bank_rows",
        # 8 to 64 index heads
        f"qkv_rows - q_lora_rank >= {_FIXED_COLS + 8}",
        f"qkv_rows - q_lora_rank <= {_FIXED_COLS + 64}",
        # a slot is 31 bits; the drawn slots are distinct
        "n_kv_blocks * kv_block_size <= 2147483647",
        "n_kv_slots <= n_kv_blocks * kv_block_size",
    ),
    inputs={
        "prefix": _tensor(
            "The stream entering the layer: this block's layer outputs so far; p is stored back to it.",
            ("n_tokens", "model_dim"),
            mutable=True,
            error_bounds=_EXACT,
        ),
        "delta": _tensor("The layer before's output, not yet in the prefix.", ("n_tokens", "model_dim")),
        "bank": _tensor(
            "Each token's bank: the embedding, then the sum of each block of layers' outputs.",
            ("n_tokens", "n_bank_rows", "model_dim"),
            mutable=True,
            error_bounds=_EXACT,
        ),
        "res_proj_weight": _tensor(
            "self_attention_res_proj's weight: the score projection.",
            ("model_dim",),
            distribution=LecunNormalDistribution(fan_in="model_dim"),
            weight=True,
        ),
        "res_norm_weight": _tensor(
            "self_attention_res_norm's weight.", ("model_dim",), distribution=_NORM_WEIGHT, weight=True
        ),
        "in_norm_weight": _tensor(
            "input_layernorm's weight.", ("model_dim",), distribution=_NORM_WEIGHT, weight=True
        ),
        "qkv_weight": _tensor(
            "fused_qkv_a_proj's weight as vLLM extends it: the rows of q, kv, k_pe, the index key (wk_index) and "
            "the head weights (wv_index).",
            ("qkv_rows", "model_dim"),
            distribution=LecunNormalDistribution(fan_in="model_dim"),
            weight=True,
        ),
        "gate_weight": _tensor(
            "g_proj's weight on this rank.",
            ("gate_dim", "model_dim"),
            distribution=LecunNormalDistribution(fan_in="model_dim"),
            weight=True,
        ),
        "q_norm_weight": _tensor(
            "q_a_layernorm's weight.", ("q_lora_rank",), distribution=_NORM_WEIGHT, weight=True
        ),
        "kv_norm_weight": _tensor(
            "kv_a_layernorm's weight.", (KV_LORA_RANK,), distribution=_NORM_WEIGHT, weight=True
        ),
        "key_norm_weight": _tensor(
            "The index key LayerNorm's weight, in bf16 as vLLM applies it.",
            (HEAD_DIM,),
            distribution=_NORM_WEIGHT,
            weight=True,
        ),
        "key_norm_bias": _tensor(
            "The index key LayerNorm's bias, in bf16 as vLLM applies it.", (HEAD_DIM,), weight=True
        ),
        "kv_cache": _tensor(
            f"This layer's KV cache, as vLLM views it: blocks of kv_block_size tokens, a token's {RECORD_BYTES} "
            "bytes its fp8_ds_mla record. The rows' records are stored into it.",
            ("n_kv_blocks", "kv_block_size", RECORD_BYTES),
            _UINT8,
            # the bytes before the call: any
            IntRangeDistribution(lo=0, hi=255),
            mutable=True,
            # The reference's check reads the cache in three parts: every byte outside the rows' records as it
            # was; each record, bit for bit, vLLM's record of the kernel's own kv_c row (which this contract
            # bounds as an output); and the records' RoPE part, k_pe's bf16 values, under this bound: they are
            # the projection's columns as the kernel summed them.
            error_bounds=_ROW,
        ),
        "kv_slots": _tensor(
            "Each row's slot of the KV cache (block slot // kv_block_size, token slot % kv_block_size), the ones "
            "stored distinct; negative for a token another rank owns and for padding.",
            ("n_kv_slots",),
            _INT64,
            # drawn in the cache, so that every timed row is stored: the skipped slots are the unit tests'
            IntRangeDistribution(lo=0, hi="n_kv_blocks * kv_block_size - 1", distinct=True),
        ),
        "eps": ScalarSpec(
            description=(
                "Added to every mean square (the scored rows', the mix's, q's and kv's) and to the LayerNorm's "
                "variance."
            ),
            dtype=DType.FLOAT32,
            interval=(9.999999747378752e-06, 1e-5),
            default=1e-5,
        ),
    },
    outputs={
        "q_c": _output("Each row's normalized q: the query projections' input.", ("n_tokens", "q_lora_rank")),
        "kv_c": _output("Each row's normalized kv: the latent its record holds.", ("n_tokens", KV_LORA_RANK)),
        "index_key": _output(
            "Each row's index key after its LayerNorm (k_index_norm's output): what the key store takes.",
            ("n_tokens", HEAD_DIM),
        ),
        "index_weights": _output(
            "Each row's index head weights (wv_index's output), the projection's last columns as they are.",
            ("n_tokens", "n_heads"),
        ),
        "gate": _output(
            "Each row's output gate before its sigmoid (g_proj's output), which vLLM's combine applies.",
            ("n_tokens", "gate_dim"),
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
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    reference=KimiK3DsaPreReference(),
    baseline=KimiK3DsaPreBaseline(),
)

CONTRACTS = (KIMI_K3_DSA_PRE,)
