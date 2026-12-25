# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The MLA absorb steps sglang runs on ROCm for DeepSeek-style models
(srt/models/deepseek_common/attention_forward_methods/forward_mla_rocm.py), in sglang's own layouts: a
scenario is a rank's heads and value head size, Kimi-K3.1-Pro's 12 and 128 at TP8."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    GEMM_BF16_SNR,
    DType,
    FiniteDistribution,
    LecunNormalDistribution,
    StridedRows,
    ToleranceBound,
)
from aklr.core.contract.spec import DTypeSpec, LayoutFact, LayoutVariant, LayoutVariantsSpec, TensorSpec, axis
from aklr.plugins.sglang.models.forward_mla_rocm.baseline import (
    MlaVAbsorbBaseline,
    MlaVProjectBaseline,
    MlaVProjectLseBaseline,
)
from aklr.plugins.sglang.models.forward_mla_rocm.reference import MlaVAbsorbReference, MlaVProjectLseReference

__all__ = ["CONTRACTS", "MLA_V_ABSORB", "MLA_V_PROJECT", "MLA_V_PROJECT_LSE"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))


def _storage_facts(value: str) -> tuple[LayoutFact, ...]:
    return (LayoutFact(location="arg", name="storage", expected_value=value),)


# Not bmm@1.0: its row-major (batch, m, k) operands would take two transposing copies of sglang's (tokens,
# heads, ...) tensors, and its trans_b baseline is aiter's, not the torch.bmm sglang runs here.
MLA_V_ABSORB = OpContract(
    contract_id="mla_v_absorb@1.0",
    description=(
        "sglang's MLA value absorption on bf16 weights at unit scale (rocm_absorb_v_bmm's torch.bmm): "
        "per token and head, attn_output . w_vc^T, the latent attention output times the head's "
        "kv_b_proj value rows, with sglang's (tokens, heads, ...) layouts in and out"
    ),
    op_type="forward_mla_rocm",
    axes={
        "n_tokens": axis("Tokens in this call.", 1, 65536, is_var=True),
        "n_heads": axis("Query heads on this rank.", 1, 128),
        "v_head_dim": axis("Value head size: w_vc's rows per head.", 32, 512, multiple_of=32),
    },
    inputs={
        "attn_output": TensorSpec(
            description="The attention output per head: 512 latent values.",
            shape=("n_tokens", "n_heads", 512),
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
        "w_vc": TensorSpec(
            description=(
                "Per head, kv_b_proj's value rows: v_head_dim rows of 512 latent values, the storage "
                "whose (heads, 512, v_head_dim) view sglang holds as w_vc."
            ),
            shape=("n_heads", "v_head_dim", 512),
            dtype=_BF16,
            distribution=LecunNormalDistribution(fan_in=512),
            lifetime="weight",
        ),
    },
    outputs={
        "output": TensorSpec(
            description="Per token and head, attn_output . w_vc^T: o_proj's input before its flatten.",
            shape=("n_tokens", "n_heads", "v_head_dim"),
            dtype=_BF16,
            error_bounds=GEMM_BF16_SNR,
        )
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=MlaVAbsorbReference(),
    baseline=MlaVAbsorbBaseline(),
)

# Not mla_v_absorb@1.0: there sglang multiplies by a view of w_vc's rows, here by a contiguous replica of every
# head of the DCP group, which torch.bmm takes as it is; the op's operands are the same, its baseline is not.
MLA_V_PROJECT = OpContract(
    contract_id="mla_v_project@1.0",
    description=(
        "sglang's MLA value projection of the partial attention outputs under DCP, before their LSE merge "
        "(_dcp_project_partials' torch.bmm on the replicated bf16 weights w_vc_qrep at unit scale): per token "
        "and head of the DCP group, attn_output . w_vc^T, with sglang's (tokens, heads, ...) layouts in and out. "
        "w_vc is the replica's rows per head, v_head_dim rows of 512 latent values; sglang holds the replica as "
        "their (heads, 512, v_head_dim) transpose, contiguous."
    ),
    op_type="forward_mla_rocm",
    axes={
        "n_tokens": axis("Tokens in this call.", 1, 65536, is_var=True),
        "n_heads": axis("Query heads of the DCP group.", 1, 512),
        "v_head_dim": axis("Value head size: w_vc's rows per head.", 32, 512, multiple_of=32),
    },
    inputs={
        "attn_output": MLA_V_ABSORB.inputs["attn_output"],
        "w_vc": TensorSpec(
            description="Per head, the replica's value rows: v_head_dim rows of 512 latent values.",
            shape=("n_heads", "v_head_dim", 512),
            dtype=_BF16,
            distribution=LecunNormalDistribution(fan_in=512),
            lifetime="weight",
        ),
    },
    outputs={
        "output": TensorSpec(
            description="Per token and head, attn_output . w_vc^T: what the ranks exchange and merge by LSE.",
            shape=("n_tokens", "n_heads", "v_head_dim"),
            dtype=_BF16,
            error_bounds=GEMM_BF16_SNR,
        )
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=MlaVAbsorbReference(),
    baseline=MlaVProjectBaseline(),
)

# mla_v_project and the hand-off of the verify's LSEs to the head exchange, which wants them dense.
MLA_V_PROJECT_LSE = OpContract(
    contract_id="mla_v_project_lse@1.0",
    description=(
        "mla_v_project and the copy of the verify's LSEs into the head exchange's buffer, in one op: per token "
        "and head of the DCP group, output = attn_output . w_vc^T (sglang's _dcp_project_partials' torch.bmm on "
        "the replicated bf16 weights, one bf16 rounding), and lse_out = lse bit for bit. attn_output's and lse's "
        "rows are any distance apart, as sglang's verify slices them from a padded head count; the outputs are "
        "dense."
    ),
    op_type="forward_mla_rocm",
    axes=MLA_V_PROJECT.axes,
    inputs={
        "attn_output": MLA_V_PROJECT.inputs["attn_output"],
        "w_vc": MLA_V_PROJECT.inputs["w_vc"],
        "lse": TensorSpec(
            description="This rank's log-sum-exp of every head's partial over its shard.",
            shape=("n_tokens", "n_heads"),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            distribution=FiniteDistribution(),
        ),
    },
    outputs={
        "output": MLA_V_PROJECT.outputs["output"],
        "lse_out": TensorSpec(
            description="lse, bit for bit, dense.",
            shape=("n_tokens", "n_heads"),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
        ),
    },
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=_storage_facts("row_major")),
            # attn_output and lse the leading heads of wider rows, as a padded verify output is sliced
            "strided_rows": LayoutVariant(
                layouts={"attn_output": StridedRows(), "lse": StridedRows()},
                detect_facts=_storage_facts("strided_rows"),
            ),
        }
    ),
    reference=MlaVProjectLseReference(),
    baseline=MlaVProjectLseBaseline(),
)

CONTRACTS = (MLA_V_ABSORB, MLA_V_PROJECT, MLA_V_PROJECT_LSE)
