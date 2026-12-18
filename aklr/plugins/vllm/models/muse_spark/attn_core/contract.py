# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's attention core as vLLM runs it on ROCm for a multi-token decode (a speculative verify step),
between ``MuseSparkAttention``'s QKV projection and its output gate.

vLLM makes two calls there: ``fused_muse_spark_qknorm_rope_kv_insert`` (its own op: the weightless QK-norm,
RoPE and the KV-cache insert of the new tokens, one launch) and, through its ROCM_AITER_FA backend, aiter's
Triton ``unified_attention`` over the paged cache. This contract is the two as one op, so that a kernel can
attend over the new tokens' keys and values as it makes them and the insert needs no launch of its own.

vLLM's op also rewrites the q and k columns of ``qkv`` in place; ``MuseSparkAttention.forward`` reads neither
after the attention (only the output gate's columns), and this op leaves ``qkv`` as it is."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DTYPE_TRAITS,
    BoundedCuSeqlensDistribution,
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    PagedBlocksDistribution,
    PagedSlotsDistribution,
    SqnrBound,
    tolerance,
)
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    attr,
    axis,
    derived_axis,
)
from aklr.plugins.vllm.models.muse_spark.attn_core.baseline import MuseSparkAttnCoreBaseline
from aklr.plugins.vllm.models.muse_spark.attn_core.reference import MuseSparkAttnCoreReference

__all__ = ["CONTRACTS", "MUSE_SPARK_ATTN_CORE"]

_FINITE = FiniteDistribution()
_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_INT32 = DTypeSpec(any_of=(DType.INT32,))
_INT64 = DTypeSpec(any_of=(DType.INT64,))
_POSITIVE_FLOAT32 = (2.0**-149, DTYPE_TRAITS["float32"].largest_finite_value)
_SLOT_LIMIT = 2**31  # slots are int32 indices in a block table's terms

# The output's bound is on the whole tensor, not on each element. A normalized query against keys at Muse Spark's
# scale gives logits several units apart, so a few tokens carry a query's weight, and aiter's kernel holds each
# weight in bf16 (truncated) for the product with the values, as a kernel of this op may: an element's error is
# up to 2**-8 of the values read, whatever the element's own size, and where those cancel it is outside the
# common bf16 tolerance. vLLM's two calls are outside it on one draw in seven of the sliding-window layers (1 to 6
# elements in a million, to 1.6 times the tolerance) and at 49 to 50 dB from the reference on every draw. 45 dB
# is the floor of the bf16 GEMMs. Over the whole tensor one wrong head of one token in a batch of 128 requests is
# at 39 to 42 dB only when the whole head is wrong, so the reference's check also bounds each query row on its
# own (reference.py).
_OUT_SNR = SqnrBound(min_sqnr_db=45.0)

MUSE_SPARK_ATTN_CORE = OpContract(
    contract_id="muse_spark_attn_core@1.0",
    description=(
        "A batch of requests' new tokens, on one tensor-parallel rank. A row of qkv holds a token's "
        "n_heads query heads, then its n_kv_heads key heads, then its value heads, then the output "
        "gate's n_heads heads (not read), head_dim values each. Each query and key head h is "
        "normalized, n = h * rsqrt(mean(h**2) + eps), and with rope rotated: its pair (n[2p], n[2p + 1]) "
        "by the angle whose cos is cos_sin[position, p] and sin cos_sin[position, head_dim / 2 + p], "
        "position the token's; then rounded once to bf16. Each new token's keys and its values are "
        "written into kv_cache at its slot of slot_mapping: block slot // block_size, token slot % "
        "block_size, a KV head's key in the first head_dim values of its row and its value in the last; "
        "a negative slot is a padded row and is not written. Then the attention over the cache: request "
        "i owns query rows cu_seqlens_q[i] to cu_seqlens_q[i + 1] and the first seqused_k[i] tokens its "
        "block_table row names, block_size tokens a block, its new tokens last. Query j of a request of "
        "L new tokens sits at position seqused_k - L + j and reads the tokens at or before it; with "
        "window_size[0] >= 0 only those at most window_size[0] before it (causal: window_size[1] is not "
        "read). Query head h reads KV head h // (n_heads / n_kv_heads); logits are q . k * softmax_scale. "
        "A block_table row names a slot the call writes at no position but that of the new token written "
        "there (vLLM's own: a new token's slot is its position's, and requests share no block): no token "
        "before a request's new ones is read from a slot the call writes."
    ),
    op_type="attn_core",
    axes={
        "total_q": axis("Rows of qkv: the new tokens of every request.", 1, 2**20, is_var=True),
        "batch": axis("Requests.", 1, 65536, is_var=True),
        "n_offsets": axis("Offsets in cu_seqlens_q: batch + 1.", 2, 65537, is_var=True),
        "qkv_width": axis("Values of a qkv row: q | k | v | o-gate.", 256, 2**16, multiple_of=64),
        "n_kv_heads": axis("KV heads on this rank.", 1, 128),
        "kv_dim": axis("Values of a cached token's KV head: its key, then its value.", 128, 128),
        "head_dim": derived_axis("Values per head.", "kv_dim // 2"),
        "n_heads": derived_axis("Query heads on this rank.", "(qkv_width // head_dim - 2 * n_kv_heads) // 2"),
        # the kernel reads the cache, the tables and the rotary table through indices: any size serves
        "n_blocks": axis("Blocks of the KV cache.", 2, _SLOT_LIMIT, is_var=True, any_size=True),
        "block_size": axis("Tokens per block.", 16, 64),
        "max_blocks": axis(
            "Blocks per request in the block table.", 1, _SLOT_LIMIT, is_var=True, any_size=True
        ),
        "n_positions": axis("Rows of the rotary table.", 1, 2**24, is_var=True, any_size=True),
    },
    attrs={
        # vLLM's decode_max_query_len: 1 + the speculative tokens
        "max_seqlen_q": attr(
            "The longest request's new tokens.",
            *range(1, 9),
            param_name="max_seqlen_q",
            abbrev="max_q",
        ),
        # vLLM's (sliding_window - 1, 0), or (-1, -1) without one
        "window_size": attr(
            "Earlier tokens a query reads beyond itself, then later ones; -1 is all.",
            (-1, -1),
            (2047, 0),
            param_name="window_size",
            abbrev="window",
        ),
        # Muse Spark's full-attention layers have no RoPE (layer_rope_theta 0)
        "rope": attr(
            "Whether q and k are rotated.", True, False, default=True, param_name="rope", abbrev="rope"
        ),
    },
    constraints=(
        "n_offsets == batch + 1",
        "batch <= total_q",
        "total_q <= batch * max_seqlen_q",
        "qkv_width == (2 * n_heads + 2 * n_kv_heads) * head_dim",
        "n_heads >= n_kv_heads",
        "n_heads % n_kv_heads == 0",
        "n_heads // n_kv_heads <= 16",
        "block_size == 16 or block_size == 32 or block_size == 64",
        f"n_blocks * block_size <= {_SLOT_LIMIT}",
        "max_seqlen_q <= max_blocks * block_size",
    ),
    inputs={
        "qkv": TensorSpec(
            description="The new tokens' QKV projection on this rank, request after request.",
            shape=("total_q", "qkv_width"),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "kv_cache": TensorSpec(
            description=(
                "vLLM's paged cache of the layer on this rank: a block's tokens, KV head by KV head; the new "
                "tokens' rows written in place."
            ),
            shape=("n_blocks", "n_kv_heads", "block_size", "kv_dim"),
            dtype=_BF16,
            distribution=_FINITE,
            mutable=True,
            # the rows the call leaves are equal; the keys it writes are one bf16 rounding of a float32 value
            error_bounds=tolerance(DType.BFLOAT16),
        ),
        "cu_seqlens_q": TensorSpec(
            description="Where each request's query rows start, then total_q.",
            shape=("n_offsets",),
            dtype=_INT32,
            distribution=BoundedCuSeqlensDistribution(total="total_q", max_seqlen="max_seqlen_q"),
        ),
        "seqused_k": TensorSpec(
            description="Tokens of each request's context, its new tokens included.",
            shape=("batch",),
            dtype=_INT32,
            distribution=IntRangeDistribution(lo="max_seqlen_q", hi="max_blocks * block_size"),
        ),
        "block_table": TensorSpec(
            description="The blocks of each request, in context order.",
            shape=("batch", "max_blocks"),
            dtype=_INT32,
            # drawn as vLLM hands blocks out: no block twice in the table
            distribution=PagedBlocksDistribution(hi="n_blocks - 1"),
        ),
        "slot_mapping": TensorSpec(
            description="Each new token's slot in kv_cache; negative on a padded row.",
            shape=("total_q",),
            dtype=_INT64,
            # drawn against the step's tables as vLLM fills it: a new token's slot is the one its request's
            # block table names at its position, so the attention reads the keys and values the call has just
            # written (every served call); one row in eight is padded and one in eight written to a block no
            # table names, so its position is read from the row the cache held
            distribution=PagedSlotsDistribution(
                block_table="block_table",
                seqused="seqused_k",
                cu_seqlens="cu_seqlens_q",
                block_size="block_size",
                hi="n_blocks * block_size - 1",
            ),
        ),
        "positions": TensorSpec(
            description="Each new token's position: its row of cos_sin.",
            shape=("total_q",),
            dtype=_INT64,
            distribution=IntRangeDistribution(lo="0", hi="n_positions - 1"),
        ),
        "cos_sin": TensorSpec(
            description="cos, then sin, of each position's head_dim / 2 rotation angles; read with rope.",
            shape=("n_positions", "head_dim"),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            distribution=_FINITE,
            lifetime="weight",
        ),
        "softmax_scale": ScalarSpec(
            description="Multiplies every logit.",
            dtype=DType.FLOAT32,
            interval=_POSITIVE_FLOAT32,
        ),
        "eps": ScalarSpec(
            description="Added to the mean square of each normalized head.",
            dtype=DType.FLOAT32,
            interval=_POSITIVE_FLOAT32,
            default=1e-5,
        ),
    },
    outputs={
        "out": TensorSpec(
            description="Softmax-weighted sum of the read values, per query row and head.",
            shape=("total_q", "n_heads", "head_dim"),
            dtype=_BF16.model_copy(update={"param_name": "out_dtype"}),
            error_bounds=_OUT_SNR,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    reference=MuseSparkAttnCoreReference(),
    baseline=MuseSparkAttnCoreBaseline(),
)

CONTRACTS = (MUSE_SPARK_ATTN_CORE,)
