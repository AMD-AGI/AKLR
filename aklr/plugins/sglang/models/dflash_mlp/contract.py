# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A DFLASH draft MLP's gate_up projection and SiLU x up (DFlashMLP.forward before down_proj): the stretch of DFlashMLP.forward that AKLR runs as one op."""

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
    derived_axis,
)
from aklr.plugins.sglang.models.dflash_mlp.baseline import DflashMlpGateUpSiluBaseline
from aklr.plugins.sglang.models.dflash_mlp.reference import DflashMlpGateUpSiluReference

__all__ = ["CONTRACTS", "DFLASH_MLP_GATE_UP_SILU"]

DFLASH_MLP_GATE_UP_SILU = OpContract(
    contract_id="dflash_mlp_gate_up_silu@1.0",
    description="A DFLASH draft MLP's gate_up projection and SiLU x up (DFlashMLP.forward before down_proj): silu(x . gate^T) * (x . up^T) of one rank's shard of the merged gate | up weight, unbiased bf16.",
    op_type="dflash_mlp",
    axes={
        "n_tokens": axis("Draft rows in this call.", 1, 65536, is_var=True),
        "hidden_size": axis("The draft's hidden size (K).", 128, 16384, multiple_of=64),
        "inter_size": axis("The MLP's intermediate size on this rank.", 16, 16384, multiple_of=16),
        "gate_up_rows": derived_axis("gate_up_proj's rows on this rank: gate then up.", "2 * inter_size"),
    },
    inputs={
        "x": TensorSpec(
            description="The MLP's input rows (the convolved, normalized hidden states).",
            shape=("n_tokens", "hidden_size"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=FiniteDistribution(),
        ),
        "weight": TensorSpec(
            description="gate_up_proj's weight on this rank: inter_size gate rows, then inter_size up rows.",
            shape=("gate_up_rows", "hidden_size"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=FiniteDistribution(),
            lifetime="weight",
        ),
    },
    outputs={
        "out": TensorSpec(
            description="silu(x . gate^T) * (x . up^T), the down projection's input.",
            shape=("n_tokens", "inter_size"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            error_bounds=GEMM_BF16_SNR,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=DflashMlpGateUpSiluReference(),
    baseline=DflashMlpGateUpSiluBaseline(),
)

CONTRACTS = (DFLASH_MLP_GATE_UP_SILU,)
