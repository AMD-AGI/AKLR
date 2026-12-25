# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's KDA input projection on one rank as sglang runs it in separate launches (its merged in-projection off, or past that projection's token limit): the stretch of KimiK3DeltaAttention.forward_qkvbfg_fused that AKLR runs as one op."""

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    GEMM_BF16_SNR,
    DType,
    FiniteDistribution,
)
from aklr.core.contract.spec import (
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    TensorSpec,
    axis,
)
from aklr.plugins.sglang.layers.kda_in_proj.baseline import KimiK3KdaInProjBaseline, KimiK3KdaInProjFaBaseline
from aklr.plugins.sglang.layers.kda_in_proj.reference import (
    KimiK3KdaInProjFaReference,
    KimiK3KdaInProjReference,
)

__all__ = ["CONTRACTS", "KIMI_K3_KDA_IN_PROJ", "KIMI_K3_KDA_IN_PROJ_FA"]

KIMI_K3_KDA_IN_PROJ = OpContract(
    contract_id="kimi_k3_kda_in_proj@1.0",
    description="Kimi-K3's KDA input projection on one rank as sglang runs it in separate launches (its merged in-projection off, or past that projection's token limit): qkvg = x @ w_qkvg^T and bfa = x @ w_bfa^T, each rounded to bf16 (w_bfa is [f_a | b | zero pad]), and forget_gate = bfa[:, :fa_dim] @ w_fb^T rounded to bf16 (f_b applied to the bf16 f_a).",
    op_type="kda_in_proj",
    axes={
        "n_tokens": axis("Rows of x.", 1, 384, is_var=True),
        "model_dim": axis("Hidden size (7168 on Kimi-K3).", 64, 16384, multiple_of=64),
        "qkvg_dim": axis("This rank's q, k, v and g columns (6144 at TP8).", 16, 32768, multiple_of=16),
        "bfa_dim": axis(
            "w_bfa rows: f_a, then b, then zero pad to a multiple of 8 (144 at TP8).", 8, 1024, multiple_of=8
        ),
        "fa_dim": axis("f_a columns, the head size (128).", 8, 1024, multiple_of=8),
        "fb_dim": axis("This rank's forget-gate columns (1536 at TP8).", 16, 32768, multiple_of=16),
    },
    constraints=("fa_dim <= bfa_dim",),
    inputs={
        "x": TensorSpec(
            description="The layer's normalized input rows.",
            shape=("n_tokens", "model_dim"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=FiniteDistribution(),
        ),
        "w_qkvg": TensorSpec(
            description="fused_qkvg_proj.weight.",
            shape=("qkvg_dim", "model_dim"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=FiniteDistribution(),
            lifetime="weight",
        ),
        "w_bfa": TensorSpec(
            description="The merged [f_a | b] weight sglang builds at load (_bfa_w).",
            shape=("bfa_dim", "model_dim"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=FiniteDistribution(),
            lifetime="weight",
        ),
        "w_fb": TensorSpec(
            description="f_b_proj.weight.",
            shape=("fb_dim", "fa_dim"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=FiniteDistribution(),
            lifetime="weight",
        ),
    },
    outputs={
        "qkvg": TensorSpec(
            description="x @ w_qkvg^T.",
            shape=("n_tokens", "qkvg_dim"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            error_bounds=GEMM_BF16_SNR,
        ),
        "bfa": TensorSpec(
            description="x @ w_bfa^T.",
            shape=("n_tokens", "bfa_dim"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            error_bounds=GEMM_BF16_SNR,
        ),
        "forget_gate": TensorSpec(
            description="bfa[:, :fa_dim] @ w_fb^T.",
            shape=("n_tokens", "fb_dim"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            error_bounds=GEMM_BF16_SNR,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=KimiK3KdaInProjReference(),
    baseline=KimiK3KdaInProjBaseline(),
)

# the same projections without f_b, for a layer whose verify applies f_b to f_a itself
KIMI_K3_KDA_IN_PROJ_FA = OpContract(
    contract_id="kimi_k3_kda_in_proj_fa@1.0",
    description=(
        "kimi_k3_kda_in_proj@1.0 without f_b: qkvg = x @ w_qkvg^T and bfa = x @ w_bfa^T, each rounded to bf16, for a "
        "KDA layer whose verify applies f_b to bfa's f_a columns itself (kimi_k3_sgl_kda_verify_gated@1.0)."
    ),
    op_type="kda_in_proj",
    axes={name: KIMI_K3_KDA_IN_PROJ.axes[name] for name in ("n_tokens", "model_dim", "qkvg_dim", "bfa_dim")},
    inputs={name: KIMI_K3_KDA_IN_PROJ.inputs[name] for name in ("x", "w_qkvg", "w_bfa")},
    outputs={name: KIMI_K3_KDA_IN_PROJ.outputs[name] for name in ("qkvg", "bfa")},
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=KimiK3KdaInProjFaReference(),
    baseline=KimiK3KdaInProjFaBaseline(),
)

CONTRACTS = (KIMI_K3_KDA_IN_PROJ, KIMI_K3_KDA_IN_PROJ_FA)
