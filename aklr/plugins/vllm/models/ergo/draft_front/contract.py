# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's DSpark draft (a Qwen3 decoder of five layers) before its attention: the input residual add
and RMSNorm, the qkv projection of one TP rank, the per-head q / k RMSNorm and NeoX RoPE, and the
write of the rows' k and v into the layer's paged KV cache, as one call.

vLLM runs it as five launches a layer, each step at the draft's query rows (6 a request: c1 6, c8 48,
c48 288): AITER's fused add + RMSNorm (``input_layernorm``), the qkv GEMM (hipBLASLt), two Inductor
kernels of q / k RMSNorm and RoPE, and the Triton ``reshape_and_cache_flash``. The attention after it
(amd_kernels' ``swa_draft_block``) stays vLLM's and reads the cache this call wrote."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    LecunNormalDistribution,
    LogUniformDistribution,
    ToleranceBound,
)
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    axis,
)
from aklr.plugins.vllm.models.ergo.draft_front.baseline import ErgoDraftFrontBaseline
from aklr.plugins.vllm.models.ergo.draft_front.reference import ErgoDraftFrontReference

__all__ = ["CONTRACTS", "ERGO_DRAFT_FRONT"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_I64 = DTypeSpec(any_of=(DType.INT64,))
_FINITE = FiniteDistribution()
# an RMSNorm's weight: about [0.5, 1.5]
_NORM_WEIGHT = LogUniformDistribution(log2_lo="-1", log2_hi="0.58")
# qkv, x and the head norms rounded to bf16 or not (2**-9 each), RoPE's two products adding up to
# |cos| + |sin| of them, then the output's own rounding: under 2e-2 + 2**-6 |y| on the contract's draws
# (|q| and |k| about 1; vLLM's bf16 rounding of qkv and the norms peaks at 0.64 of it)
_ROWS_BOUND = ToleranceBound(absolute_tolerance=2e-2, relative_tolerance=2**-6)


def _tensor(
    description, shape, dtype=_BF16, distribution=_FINITE, *, weight=False, mutable=False, bound=None
):
    return TensorSpec(
        description=description,
        shape=shape,
        dtype=dtype,
        distribution=distribution,
        lifetime="weight" if weight else "per_call",
        mutable=mutable,
        error_bounds=bound if bound is not None else (),
    )


ERGO_DRAFT_FRONT = OpContract(
    contract_id="ergo_draft_front@1.0",
    description=(
        "Per row: residual_out = bf16(branch + residual), the sum in float32; x = bf16(s * rsqrt(mean(s**2) + "
        "eps) * norm_weight) in float32, s the float32 sum; qkv = x @ qkv_weight^T summed in float32: q its "
        "first heads * head_dim columns, k the next kv_heads * head_dim, v the last. Each head of q and k: y = "
        "h * rsqrt(mean(h**2) + eps) * (q_norm_weight or k_norm_weight), then NeoX RoPE at the row's position: "
        "cos, sin = cos_sin_cache[position] halves; y1, y2 = y halves; out = (y1 cos - y2 sin, y2 cos + y1 sin). "
        "q = bf16 of q's; where slot_mapping[row] >= 0, kv_cache[slot // block_size, kv head, slot % "
        "block_size] = (bf16 k, bf16 v), every other entry of kv_cache as it was. qkv, the norms and RoPE may be "
        "kept in float32 or rounded to bf16 (vLLM rounds qkv and the norms)."
    ),
    op_type="draft_front",
    axes={
        "n_rows": axis("Rows in this call: the draft's query rows of the step.", 1, 4096, is_var=True),
        "hidden": axis("Hidden size.", 256, 16384, multiple_of=256),
        "heads": axis("Query heads on this rank.", 1, 64),
        "kv_heads": axis("KV heads on this rank.", 1, 8),
        "head_dim": axis("A head's channels.", 64, 256, multiple_of=64),
        "qkv": axis("qkv_weight's rows: (heads + 2 kv_heads) * head_dim.", 192, 16384, multiple_of=64),
        "kv_width": axis("A cache entry's channels: k's head_dim, then v's.", 128, 512, multiple_of=128),
        # the kernel reaches the cache and the RoPE table through the rows' slots and positions
        "n_blocks": axis("Blocks of the layer's KV cache.", 1, 1 << 22, is_var=True, any_size=True),
        "block_size": axis("Tokens a cache block.", 16, 1024, multiple_of=16),
        "max_pos": axis("Rows of the RoPE table.", 1, 1 << 22, is_var=True, any_size=True),
    },
    constraints=(
        "qkv == (heads + 2 * kv_heads) * head_dim",
        "kv_width == 2 * head_dim",
        "heads % kv_heads == 0",
        # drawn slots are distinct, -1 at most once
        "n_rows <= n_blocks * block_size",
    ),
    inputs={
        "branch": _tensor(
            "The down projection's output, all-reduced over the TP group.", ("n_rows", "hidden")
        ),
        "residual": _tensor(
            "The bf16 residual stream entering the input norm (zeros at the first layer).",
            ("n_rows", "hidden"),
        ),
        "norm_weight": _tensor(
            "input_layernorm's weight.", ("hidden",), distribution=_NORM_WEIGHT, weight=True
        ),
        "qkv_weight": _tensor(
            "qkv_proj's weight on this rank, row-major: q's heads, then k's, then v's.",
            ("qkv", "hidden"),
            distribution=LecunNormalDistribution(fan_in="hidden"),
            weight=True,
        ),
        "q_norm_weight": _tensor("q_norm's weight.", ("head_dim",), distribution=_NORM_WEIGHT, weight=True),
        "k_norm_weight": _tensor("k_norm's weight.", ("head_dim",), distribution=_NORM_WEIGHT, weight=True),
        # cosines and sines lie in [-1, 1]: the bounds hold there (a table of N(0, 1) draws scales the error
        # of a bf16 qkv and head norm past them); drawn in [2**-8, 1]
        "cos_sin_cache": _tensor(
            "rotary_emb's table: a position's head_dim / 2 cosines, then its sines.",
            ("max_pos", "head_dim"),
            distribution=LogUniformDistribution(log2_lo="-8", log2_hi="0"),
            weight=True,
        ),
        "positions": _tensor(
            "Each row's position.", ("n_rows",), _I64, IntRangeDistribution(lo=0, hi="max_pos - 1")
        ),
        "slot_mapping": _tensor(
            "Each row's cache slot, block * block_size + offset; -1 (vLLM's padding) writes nothing.",
            ("n_rows",),
            _I64,
            IntRangeDistribution(lo=-1, hi="n_blocks * block_size - 1", distinct=True),
        ),
        "kv_cache": _tensor(
            "The layer's KV cache: each block's kv heads, each its block_size entries of k then v.",
            ("n_blocks", "kv_heads", "block_size", "kv_width"),
            mutable=True,
            bound=_ROWS_BOUND,
        ),
        "eps": ScalarSpec(
            description="Added to every mean square (Ergo's DSpark draft: 1e-12).",
            dtype=DType.FLOAT32,
            interval=(0.0, 1e-5),
            default=1e-12,
        ),
    },
    outputs={
        # two bf16 values summed in float32 are exact; the rounding to bf16 is round-to-nearest-even
        "residual_out": TensorSpec(
            description="The new residual stream: what the post-attention norm adds o_proj's all-reduce to.",
            shape=("n_rows", "hidden"),
            dtype=_BF16,
            error_bounds=ToleranceBound(absolute_tolerance=0.0, relative_tolerance=0.0),
        ),
        "q": TensorSpec(
            description="The rows' queries after their norm and RoPE, the attention's input.",
            shape=("n_rows", "heads", "head_dim"),
            dtype=_BF16,
            error_bounds=_ROWS_BOUND,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    # bounded: the norms' and the GEMM's float32 sums are in the kernel's order
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    reference=ErgoDraftFrontReference(),
    baseline=ErgoDraftFrontBaseline(),
)

CONTRACTS = (ERGO_DRAFT_FRONT,)
