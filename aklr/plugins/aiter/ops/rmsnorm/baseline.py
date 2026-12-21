# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Baseline


class RmsNormBaseline(Baseline):
    """aiter's rmsnorm2d_fwd uses the same dispatch as rms_norm."""

    def run(
        self,
        input: torch.Tensor,  # noqa: A002 - aiter's parameter name
        weight: torch.Tensor,
        epsilon: float,
        use_model_sensitive_rmsnorm: int = 0,
    ) -> torch.Tensor:
        from aiter.ops.rmsnorm import rmsnorm2d_fwd

        return rmsnorm2d_fwd(input, weight, epsilon, use_model_sensitive_rmsnorm)


class RmsNormWithAddBaseline(Baseline):
    """aiter's fused residual add and RMSNorm."""

    def run(
        self,
        out: torch.Tensor,
        input: torch.Tensor,  # noqa: A002 - aiter's parameter name
        residual_in: torch.Tensor,
        residual_out: torch.Tensor,
        weight: torch.Tensor,
        epsilon: float,
        gemma_norm: bool = False,
        use_model_sensitive_rmsnorm: int = 0,
    ) -> None:
        from aiter.ops.rmsnorm import rmsnorm2d_fwd_with_add

        rmsnorm2d_fwd_with_add(
            out, input, residual_in, residual_out, weight, epsilon, gemma_norm, use_model_sensitive_rmsnorm
        )
