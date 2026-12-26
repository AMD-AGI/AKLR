# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Correctness, EqualCriterion, Reference, ToleranceCriterion


class MambaMixer2DecodeReference(Reference):
    """Torch decode based on vLLM 0.35 tests/kernels/mamba/test_causal_conv1d.py and utils.py.
    Use test_causal_conv1d_update and test_selective_state_update_with_heads_with_batch_indices
    BF16 bounds. The latter compares a rounded state; Triton projects the accumulator before storing.
    """

    criteria = {
        "conv_state": {torch.bfloat16: EqualCriterion()},
        "projected_states": {torch.bfloat16: ToleranceCriterion(atol=0.05, rtol=0.01)},
        "ssm_state": {torch.bfloat16: ToleranceCriterion(atol=0.1, rtol=0.1)},
        "output": {torch.bfloat16: ToleranceCriterion(atol=0.1, rtol=0.1)},
    }

    def run(
        self,
        projected_states: torch.Tensor,
        output: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        indices: torch.Tensor,
        conv_weight: torch.Tensor,
        a: torch.Tensor,
        d: torch.Tensor,
        dt_bias: torch.Tensor,
        conv_bias: torch.Tensor | None = None,
    ) -> None:
        _, heads, dim, size = ssm_state.shape
        hidden = heads * dim
        channels = conv_weight.shape[0]
        slots = indices[:, 0].long()
        active = slots != 0
        selected = slots[active]
        xbc = projected_states[:, hidden : hidden + channels]
        window = torch.cat((conv_state[selected], xbc[active].unsqueeze(-1)), dim=-1)
        conv_state[selected] = window[:, :, 1:]
        # causal_conv1d.py adds BF16 products to an FP32 accumulator in tap order.
        # The intermediate is consumed by SSU, so a single FP32 convolution differs.
        products = window * conv_weight
        convolved = products[:, :, 0].float()
        if conv_bias is not None:
            convolved += conv_bias.float()
        for tap in range(1, products.shape[-1]):
            convolved += products[:, :, tap].float()
        xbc[active] = torch.nn.functional.silu(convolved).to(xbc.dtype)

        group_width = (channels - hidden) // 2
        x, b, c = xbc.float().split((hidden, group_width, group_width), dim=-1)
        x = x.unflatten(-1, (heads, dim))
        repeats = heads // (group_width // size)
        b = b.unflatten(-1, (-1, size)).repeat_interleave(repeats, dim=1)
        c = c.unflatten(-1, (-1, size)).repeat_interleave(repeats, dim=1)
        dt = torch.nn.functional.softplus(projected_states[:, -heads:].float() + dt_bias.float())
        previous = ssm_state[slots].float().masked_fill(~active[:, None, None, None], 0)
        updated = previous * torch.exp(dt * a)[:, :, None, None]
        updated += (dt.unsqueeze(-1) * b).unsqueeze(2) * x.unsqueeze(-1)
        ssm_state[selected] = updated[active].to(ssm_state.dtype)
        y = (updated * c.unsqueeze(2)).sum(-1) + x * d.float()[:, None]
        output.copy_(y.flatten(1))

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        result = super().check(actual, expected)
        if not result.passed:
            return result
        slots = expected["indices"][:, 0].long()
        untouched = torch.ones(expected["ssm_state"].shape[0], dtype=torch.bool, device=slots.device)
        untouched[slots] = False
        untouched[0] = True
        failures = {}
        if not torch.equal(actual["ssm_state"][untouched], expected["ssm_state"][untouched]):
            failures["ssm_state"] = "wrote an inactive state"
        mask = torch.ones_like(expected["projected_states"], dtype=torch.bool)
        offset = expected["output"].shape[1]
        mask[slots != 0, offset : offset + expected["conv_weight"].shape[0]] = False
        if not torch.equal(actual["projected_states"][mask], expected["projected_states"][mask]):
            failures["projected_states"] = "changed gate, dt or inactive projection"
        return Correctness(metrics=result.metrics, failures=failures)
