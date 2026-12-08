# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The front of Kimi-K3.1's latent MoE layer up to amd_kernels' 192 rows together with the layer's shared experts,
as vLLM's Kimi-K3.1 image runs them (``akr_moe.forward``, ``models/kimi_k3/amd/akr_moe.py``).

The layer's first two kernels read its input rows: amd_kernels' router and its latent down projection, which are
``kimi_k3_latent_moe_front_small``. So do the shared experts (vLLM's ``KimiMLP`` on the rank's shards: the gate | up
projection, SiTU, the down projection), which vLLM forks onto an auxiliary stream beside the routed experts and
joins before the layer's tail. The op is all of them: the small front's outputs, in the same layouts and to the same
bits, and the rank's shared partial, which ``akr_moe.forward`` hands the tail."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import DType, LecunNormalDistribution, SqnrBound
from aklr.core.contract.spec import DTypeSpec, TensorSpec, axis, derived_axis
from aklr.plugins.vllm.models.kimi_k3.latent_moe_front_shared.baseline import (
    KimiK3LatentMoeFrontSharedBaseline,
)
from aklr.plugins.vllm.models.kimi_k3.latent_moe_front_shared.reference import (
    KimiK3LatentMoeFrontSharedReference,
)
from aklr.plugins.vllm.models.kimi_k3.latent_moe_front_small.contract import KIMI_K3_LATENT_MOE_FRONT_SMALL

__all__ = ["CONTRACTS", "KIMI_K3_LATENT_MOE_FRONT_SHARED"]

_FRONT = KIMI_K3_LATENT_MOE_FRONT_SMALL
_SAME_AS_X = DTypeSpec(same_as_tensor="x")
_SCALARS = ("routed_scaling_factor",)

KIMI_K3_LATENT_MOE_FRONT_SHARED = OpContract(
    contract_id="kimi_k3_latent_moe_front_shared@1.0",
    description=(
        f"{_FRONT.description} shared = bf16(h @ shared_down_weight.T), h = bf16(situ(g, u)), g | u = bf16(x @ "
        "shared_gate_up_weight.T) (the gate rows, then the up rows), situ(g, u) = 4 tanh(g / 4) sigmoid(g) * 25 "
        "tanh(u / 25): the rank's shared experts as vLLM's KimiMLP computes them, each step rounded to bf16."
    ),
    op_type="latent_moe_front_shared",
    axes={
        **_FRONT.axes,
        "shared_size": axis(
            "Width of the shared experts' intermediate rows on this rank.", 32, 8192, multiple_of=32
        ),
        "shared_gate_up_rows": derived_axis(
            "shared_gate_up_weight's rows: gate, then up.", "2 * shared_size"
        ),
    },
    constraints=_FRONT.constraints,
    inputs={
        **{name: spec for name, spec in _FRONT.inputs.items() if name not in _SCALARS},
        "shared_gate_up_weight": TensorSpec(
            description="The shared experts' gate_up_proj on this rank: gate rows, then up rows.",
            shape=("shared_gate_up_rows", "hidden_size"),
            dtype=_SAME_AS_X,
            distribution=LecunNormalDistribution(fan_in="hidden_size"),
            lifetime="weight",
        ),
        "shared_down_weight": TensorSpec(
            description="The shared experts' down projection on this rank.",
            shape=("hidden_size", "shared_size"),
            dtype=_SAME_AS_X,
            distribution=LecunNormalDistribution(fan_in="shared_size"),
            lifetime="weight",
        ),
        **{name: _FRONT.inputs[name] for name in _SCALARS},
    },
    outputs={
        **_FRONT.outputs,
        "shared": TensorSpec(
            description="The rank's shared partial: its shared experts' output on the rows.",
            shape=("n_tokens", "hidden_size"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            # two bf16 GEMMs with an activation rounded to bf16 between them, each sum in the kernel's own order
            # (a bf16 GEMM alone is held to 45 dB: GEMM_BF16_SNR)
            error_bounds=SqnrBound(min_sqnr_db=40.0),
        ),
    },
    layout_variants=_FRONT.layout_variants,
    reference=KimiK3LatentMoeFrontSharedReference(),
    baseline=KimiK3LatentMoeFrontSharedBaseline(),
)

CONTRACTS = (KIMI_K3_LATENT_MOE_FRONT_SHARED,)
