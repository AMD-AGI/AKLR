# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's KDA prefill convolution on one rank as sglang's ``_convolve_prefill`` takes it: its
``causal_conv1d_fn`` over the fused in-projection's q|k|v columns, written as the three planes its KDA prefill
kernel reads."""

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    CuSeqlensDistribution,
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    StridedRows,
    ToleranceBound,
)
from aklr.core.contract.spec import (
    CompareSpec,
    DTypeSpec,
    LayoutFact,
    LayoutVariant,
    LayoutVariantsSpec,
    TensorSpec,
    axis,
    derived_axis,
)
from aklr.plugins.sglang.layers.kda_prefill_conv.baseline import KimiK3SglKdaPrefillConvBaseline
from aklr.plugins.sglang.layers.kda_prefill_conv.reference import KimiK3SglKdaPrefillConvReference

__all__ = ["CONTRACTS", "KIMI_K3_SGL_KDA_PREFILL_CONV"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_INT32 = DTypeSpec(any_of=(DType.INT32,))
_FINITE = FiniteDistribution()
_EXACT = ToleranceBound(absolute_tolerance=0, relative_tolerance=0)


def _storage_facts(value: str) -> tuple[LayoutFact, ...]:
    return (LayoutFact(location="arg", name="storage", expected_value=value),)


KIMI_K3_SGL_KDA_PREFILL_CONV = OpContract(
    contract_id="kimi_k3_sgl_kda_prefill_conv@1.0",
    op_type="kda_prefill_conv",
    description=(
        "Kimi-K3's KDA prefill convolution on one rank, every sequence's tokens back to back: sequence s owns rows "
        "query_start_loc[s]:query_start_loc[s + 1] of mixed_qkv and line l = cache_indices[s] of conv_state (a "
        "sequence whose line is -1, sglang's pad slot, changes nothing and its rows stay unwritten). Per channel c, "
        "the window is conv_state[l]'s three rows, oldest first, when has_initial_state[s], else three zeros, then "
        "the sequence's inputs; token t's value is SiLU, x / (1 + exp(-x)), of the float32 sum of the four window "
        "inputs ending at it times conv_weight[c], oldest first, rounded to bf16; the window's last three inputs are "
        "written back to conv_state[l]. Plane p of output (q, k, v) holds channels p * qkv_dim to "
        "(p + 1) * qkv_dim - 1. Other lines are left unchanged."
    ),
    axes={
        "n_tokens": axis("Tokens of every sequence, back to back.", 1, 131072, is_var=True),
        "n_seqs": axis("Sequences.", 1, 1024, is_var=True),
        "n_offsets": axis("Sequence offsets: sequences + 1.", 2, 1025, is_var=True),
        # reached through cache_indices: any pool size serves
        "n_lines": axis("Lines of the state pool.", 1, 65536, is_var=True, any_size=True),
        "qkv_dim": axis("Channels of each of q, k and v on this rank.", 1, 8192),
        "conv_dim": derived_axis("Channels of q, then k, then v.", "3 * qkv_dim"),
    },
    constraints=("n_offsets == n_seqs + 1", "n_seqs <= n_tokens", "n_seqs <= n_lines"),
    inputs={
        "mixed_qkv": TensorSpec(
            description=(
                "Each token's convolution input, q's channels then k's then v's. In sglang a column slice of its "
                "fused in-projection: rows dense, apart by more than a row."
            ),
            shape=("n_tokens", "conv_dim"),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "conv_weight": TensorSpec(
            description="Each channel's four causal taps, the oldest input's first.",
            shape=("conv_dim", 4),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            distribution=_FINITE,
            lifetime="weight",
        ),
        "conv_state": TensorSpec(
            description="The state pool: per line its last three inputs, oldest first.",
            shape=("n_lines", 3, "conv_dim"),
            dtype=_BF16,
            distribution=_FINITE,
            mutable=True,
            error_bounds=_EXACT,  # copies of inputs
        ),
        "cache_indices": TensorSpec(
            description="Each sequence's line, distinct.",
            shape=("n_seqs",),
            dtype=_INT32,
            distribution=IntRangeDistribution(lo=0, hi="n_lines - 1", distinct=True),
        ),
        "query_start_loc": TensorSpec(
            description="Where each sequence's tokens start, then where the last ends.",
            shape=("n_offsets",),
            dtype=_INT32,
            distribution=CuSeqlensDistribution(min_seqlen=1, total="n_tokens"),
        ),
        "has_initial_state": TensorSpec(
            description="Whether each sequence resumes from its line's state, else from zeros.",
            shape=("n_seqs",),
            dtype=DTypeSpec(any_of=(DType.BOOL,)),
            distribution=_FINITE,
        ),
    },
    outputs={
        "output": TensorSpec(
            description="The q, k and v planes.",
            shape=(3, "n_tokens", "qkv_dim"),
            dtype=_BF16,
            # the reference's own exp and divide: a value beside a rounding midpoint lands one ulp away
            error_bounds=ToleranceBound(absolute_tolerance=2**-16, relative_tolerance=2**-6),
        ),
    },
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=_storage_facts("row_major")),
            "strided_rows": LayoutVariant(
                layouts={"mixed_qkv": StridedRows()}, detect_facts=_storage_facts("strided_rows")
            ),
        }
    ),
    compare=CompareSpec(determinism="bitwise"),
    reference=KimiK3SglKdaPrefillConvReference(),
    baseline=KimiK3SglKdaPrefillConvBaseline(),
)

CONTRACTS = (KIMI_K3_SGL_KDA_PREFILL_CONV,)
