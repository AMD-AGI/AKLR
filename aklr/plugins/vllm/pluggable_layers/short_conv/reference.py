# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Correctness, EqualCriterion, Reference
from aklr.core.operator.criteria import BF16_TOLERANCE


def _linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    """x @ weight.T + bias in float32, rounded once to x's dtype."""
    out = x.float() @ weight.float().T
    if bias is not None:
        out = out + bias.float()
    return out.to(x.dtype)


class ShortConvDecodeReference(Reference):
    """The step in float32, rounded where vLLM's ShortConv.forward_cuda stores a tensor."""

    # No upstream test checks the whole step. The convolution and the state update are
    # causal_conv1d_update_ref of vLLM's tests/kernels/mamba/test_causal_conv1d.py. A row of slot 0, vLLM's
    # null block, is one causal_conv1d_update skips: its conv is Bx unchanged and no slot is written for it.

    criteria = {"output": {torch.bfloat16: BF16_TOLERANCE}, "conv_state": {torch.bfloat16: BF16_TOLERANCE}}

    def run(
        self,
        hidden_states: torch.Tensor,
        output: torch.Tensor,
        conv_state: torch.Tensor,
        state_indices: torch.Tensor,
        in_proj_weight: torch.Tensor,
        conv_weight: torch.Tensor,
        out_proj_weight: torch.Tensor,
        in_proj_bias: torch.Tensor | None = None,
        conv_bias: torch.Tensor | None = None,
        out_proj_bias: torch.Tensor | None = None,
    ) -> None:
        decodes = state_indices.shape[0]
        b, c, x = _linear(hidden_states[:decodes], in_proj_weight, in_proj_bias).chunk(3, dim=-1)
        bx = b * x
        slots = state_indices.long()
        live = slots != 0
        window = torch.cat([conv_state[slots], bx.unsqueeze(1)], dim=1)  # decodes, width, dim
        conv = (window.float() * conv_weight.float().T).sum(dim=1)
        if conv_bias is not None:
            conv = conv + conv_bias.float()
        y = c * torch.where(live.unsqueeze(1), conv.to(bx.dtype), bx)
        output[:decodes] = _linear(y, out_proj_weight, out_proj_bias)
        conv_state[slots[live]] = window[live, 1:]

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """Reference's criteria on the rows and slots the step writes, and equality on the rest."""
        decodes = expected["state_indices"].shape[0]
        written_slots = torch.zeros(
            expected["conv_state"].shape[0], dtype=torch.bool, device=expected["conv_state"].device
        )
        written_slots[expected["state_indices"].long()] = True
        written_slots[0] = False  # vLLM's null block, never written
        written = super().check(
            actual
            | {"output": actual["output"][:decodes], "conv_state": actual["conv_state"][written_slots]},
            expected
            | {"output": expected["output"][:decodes], "conv_state": expected["conv_state"][written_slots]},
        )
        metrics = dict(written.metrics)
        failures = dict(written.failures)
        untouched = {
            "output_untouched": (actual["output"][decodes:], expected["output"][decodes:]),
            "conv_state_untouched": (
                actual["conv_state"][~written_slots],
                expected["conv_state"][~written_slots],
            ),
        }
        for name, (got, want) in untouched.items():
            value, failure = EqualCriterion().compare(got, want)
            if value is not None:
                metrics[name] = value
            if failure:
                failures[name] = failure
        return Correctness(metrics=metrics, failures=failures)
