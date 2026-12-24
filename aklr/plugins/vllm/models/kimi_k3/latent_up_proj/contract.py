# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's latent-MoE tail between its two all-reduces, on one rank (``ROCmLatentMoERunner._shard_up_proj_tail``,
``models/kimi_k3/amd/latent_moe_runner.py``): vLLM normalizes the all-reduced latent (the latent RMSNorm) and adds
this rank's up-projection shard into its own columns of the shared output (``hidden_shard.addmm_``, in place); the
all-reduces before and after stay vLLM's. The op is those two launches as one."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    GEMM_BF16_SNR,
    DType,
    FiniteDistribution,
    LecunNormalDistribution,
    StridedRows,
    tolerance,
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
)
from aklr.plugins.vllm.models.kimi_k3.latent_up_proj.baseline import KimiK3LatentUpProjBaseline
from aklr.plugins.vllm.models.kimi_k3.latent_up_proj.reference import KimiK3LatentUpProjReference

__all__ = ["CONTRACTS", "KIMI_K3_LATENT_UP_PROJ"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FINITE = FiniteDistribution()


def _storage_facts(value: str) -> tuple[LayoutFact, ...]:
    return (LayoutFact(location="arg", name="storage", expected_value=value),)


KIMI_K3_LATENT_UP_PROJ = OpContract(
    contract_id="kimi_k3_latent_up_proj@1.0",
    description=(
        "normed = bf16(latent * rsqrt(mean(latent**2) + eps) * norm_weight), the mean over the latent axis (vLLM's "
        "latent RMSNorm, one rounding); shared becomes bf16(shared + normed @ up_weight.T), in place (vLLM's addmm "
        "into this rank's columns of the shared output, its epilogue adding the shared partial in float32)."
    ),
    op_type="latent_up_proj",
    axes={
        "n_tokens": axis("Rows of the step.", 1, 65536, is_var=True),
        "latent_size": axis("Width of the latent rows.", 128, 8192, multiple_of=128),
        "hidden_shard": axis("Hidden columns this rank up-projects.", 16, 16384, multiple_of=16),
    },
    inputs={
        "latent": TensorSpec(
            description="The all-reduced latent rows (the first all-reduce's output).",
            shape=("n_tokens", "latent_size"),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "norm_weight": TensorSpec(
            description="The latent RMSNorm's weight (vLLM's routed_expert_norm).",
            shape=("latent_size",),
            dtype=_BF16,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "up_weight": TensorSpec(
            description="This rank's rows of the routed up-projection.",
            shape=("hidden_shard", "latent_size"),
            dtype=_BF16,
            distribution=LecunNormalDistribution(fan_in="latent_size"),
            lifetime="weight",
        ),
        "shared": TensorSpec(
            description=(
                "This rank's columns of the shared experts' output partial, in place: a column slice of vLLM's "
                "shared_output, its rows hidden_size apart."
            ),
            shape=("n_tokens", "hidden_shard"),
            dtype=_BF16,
            distribution=_FINITE,
            mutable=True,
            # one bf16 rounding of shared + normed @ up_weight.T, whose normalized latent a kernel may round apart
            # from the reference's: the GEMM's common SQNR bound (bf16) holds it whatever the terms' size
            error_bounds=GEMM_BF16_SNR,
        ),
        "eps": ScalarSpec(
            description="The latent RMSNorm's epsilon (vLLM's variance_epsilon).",
            dtype=DType.FLOAT32,
            interval=(2.0**-126, 1.0),
            default=1e-5,
        ),
    },
    outputs={
        "normed": TensorSpec(
            description="The latent RMSNorm's output, what vLLM's norm layer returns.",
            shape=("n_tokens", "latent_size"),
            dtype=_BF16,
            error_bounds=tolerance(DType.BFLOAT16),
        ),
    },
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=_storage_facts("row_major")),
            # vLLM's: shared a column slice of the shared output, its rows hidden_size apart
            "strided_rows": LayoutVariant(
                layouts={"shared": StridedRows()},
                detect_facts=_storage_facts("strided_rows"),
            ),
        }
    ),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=KimiK3LatentUpProjReference(),
    baseline=KimiK3LatentUpProjBaseline(),
)

CONTRACTS = (KIMI_K3_LATENT_UP_PROJ,)
