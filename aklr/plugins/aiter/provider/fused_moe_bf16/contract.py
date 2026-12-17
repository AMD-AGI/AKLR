# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    Preshuffle,
    SqnrBound,
)
from aklr.core.contract.spec import (
    DTypeSpec,
    LayoutFact,
    LayoutVariant,
    LayoutVariantsSpec,
    TensorSpec,
    axis,
    derived_axis,
)
from aklr.plugins.aiter.provider.fused_moe_bf16.baseline import FusedMoeBf16Baseline
from aklr.plugins.aiter.provider.fused_moe_bf16.reference import FusedMoeBf16Reference

__all__ = ["CONTRACTS", "FUSED_MOE_BF16"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FINITE = FiniteDistribution()
_PRESHUFFLE = Preshuffle(tile=(16, 16))


def _facts(shuffled: bool) -> tuple[LayoutFact, ...]:
    return tuple(
        LayoutFact(location="tensor_attr", name=f"{weight}.is_shuffled", expected_value=shuffled)
        for weight in ("w1", "w2")
    )


FUSED_MOE_BF16 = OpContract(
    contract_id="fused_moe_bf16@1.0",
    description=(
        "aiter's fused MoE on unquantized 16-bit experts (QuantType.No, SiLU), as sglang runs Qwen3.5-35B-A3B's: "
        "each token through its top-k experts, down(silu(gate(x)) * up(x)), weighted by its routing weight, "
        "summed. w1 keeps the gate rows before the up rows. The weights are sglang's own parameters, which it "
        "overwrites in place at an online weight update: a kernel reads them at every call."
    ),
    op_type="fused_moe_bf16",
    axes={
        "n_tokens": axis("Tokens routed in this call.", 1, 65536, is_var=True),
        "model_dim": axis("Hidden size.", 128, 16384, multiple_of=128),
        "n_experts": axis("Experts.", 1, 1024),
        "topk": axis("Experts per token.", 1, 32),
        "inter_dim": axis("Expert intermediate size.", 128, 16384, multiple_of=128),
        "gate_up_rows": derived_axis("w1 rows: gate and up concatenated.", "2 * inter_dim"),
    },
    constraints=("topk <= n_experts",),
    inputs={
        "hidden_states": TensorSpec(
            description="Token activations.",
            shape=("n_tokens", "model_dim"),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "w1": TensorSpec(
            description="Gate-up projection per expert: gate rows, then up rows.",
            shape=("n_experts", "gate_up_rows", "model_dim"),
            dtype=_BF16,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "w2": TensorSpec(
            description="Down projection per expert.",
            shape=("n_experts", "model_dim", "inter_dim"),
            dtype=_BF16,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "topk_weights": TensorSpec(
            description="Routing weight of each chosen expert.",
            shape=("n_tokens", "topk"),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            distribution=_FINITE,
        ),
        "topk_ids": TensorSpec(
            description="Chosen experts per token, distinct within a row.",
            shape=("n_tokens", "topk"),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            distribution=IntRangeDistribution(lo="0", hi="n_experts - 1", distinct=True),
        ),
    },
    outputs={
        "out": TensorSpec(
            description="Routing-weighted sum of the chosen experts' outputs.",
            shape=("n_tokens", "model_dim"),
            dtype=DTypeSpec(same_as_tensor="hidden_states", param_name="out_dtype"),
            # aiter's own two CK stages read 46.2-47.7 dB against the reference at this op's first shape (model_dim
            # 2048, inter_dim 512, 256 experts, top-8; 1-128 tokens; uniform, concentrated and skewed routing, MI355X,
            # aiter 1bba3f6f): the shared bf16 bound, 45 dB, is within 1.2 dB of the baseline's own rounding
            error_bounds=SqnrBound(min_sqnr_db=40.0),
        )
    },
    # as sglang holds unquantized experts for aiter: shuffle_weight's 16 x 16 tiles, marked is_shuffled
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(layouts={}, detect_facts=_facts(False)),
            "shuffled_16x16": LayoutVariant(
                layouts={"w1": _PRESHUFFLE, "w2": _PRESHUFFLE}, detect_facts=_facts(True)
            ),
        }
    ),
    reference=FusedMoeBf16Reference(),
    baseline=FusedMoeBf16Baseline(),
)

CONTRACTS = (FUSED_MOE_BF16,)
