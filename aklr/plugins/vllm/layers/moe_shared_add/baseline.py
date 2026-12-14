# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""What vLLM 0.34.0 and 0.35.0 run (``MoERunner.forward`` and ``_maybe_apply_routed_scale_to_output``): the routed output
multiplied by the factor, then added to the shared output, two elementwise launches. vLLM multiplies in place; the
baseline multiplies into a new tensor, the same traffic, so that the call's routed input stays as it was."""

from aklr.core.contract.baseline import OpBaseline

__all__ = ["MoeSharedAddBaseline"]


class MoeSharedAddBaseline(OpBaseline):
    def baseline(self, *, shared, routed, routed_scaling_factor=1.0, out=None):
        """vLLM skips the multiply at a factor of 1."""
        import torch

        if routed_scaling_factor != 1.0:
            routed = routed * routed_scaling_factor
        if out is None:
            return {"out": shared + routed}
        return {"out": torch.add(shared, routed, out=out)}
