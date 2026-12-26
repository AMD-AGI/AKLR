# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Correctness, Criterion, EqualCriterion, Reference
from aklr.core.operator.criteria import BF16_TOLERANCE, FP32_TOLERANCE, SNRCriterion

# vLLM's PAD_SLOT_ID (vllm/v1/attention/backends/utils.py): a request a CUDA graph pads the batch with
PAD_SLOT_ID = -1
# out's floor: on the CPU, a float32 emulation of vLLM's kernel scores 137 to 140 dB against the original
# double-precision calculation on the development workloads. Reading the state after rounding it to the bf16
# cache instead gives about 55 dB.
_OUTPUT = SNRCriterion(min_db=90)
_STATE: dict[torch.dtype, Criterion] = {torch.bfloat16: BF16_TOLERANCE, torch.float32: FP32_TOLERANCE}
_EXACT = EqualCriterion()
# the inputs the step only reads
_READ_ONLY = ("q", "k", "v", "slope_rate", "state_indices_tensor_d")


class BailingLinearAttentionDecodeReference(Reference):
    """The decode step in torch, in float32 but where vLLM rounds: the states stored in kv_cache's dtype and
    the output in float32. A padded token's output row is zero.

    check takes the tolerances only where the step writes a value: out's rows of decoded tokens and the
    states of their slots. A padded token's output row is unspecified, as vLLM leaves it uninitialized.
    Every other slot of kv_cache and every input the step only reads must be left exactly as it was.
    """

    criteria = {"out": {torch.float32: _OUTPUT}, "kv_cache": _STATE}

    def run(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        kv_cache: torch.Tensor,
        slope_rate: torch.Tensor,
        state_indices_tensor_d: torch.Tensor,
        num_decode_tokens: int,
        num_decodes: int,
    ) -> torch.Tensor:
        slot_ids = state_indices_tensor_d[:num_decodes].long()
        decoded = (slot_ids != PAD_SLOT_ID).nonzero().squeeze(1)
        slot_ids = slot_ids[decoded]
        decay = torch.exp(-slope_rate.float())
        state = k[decoded].float().unsqueeze(-1) * v[decoded].float().unsqueeze(-2)
        state = state + decay * kv_cache[slot_ids].float()
        out = torch.zeros(num_decode_tokens, q.shape[1] * q.shape[2], dtype=torch.float32, device=q.device)
        out[decoded] = torch.einsum("bhd,bhde->bhe", q[decoded].float(), state).flatten(1)
        kv_cache[slot_ids] = state.to(kv_cache.dtype)
        return out

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """out's decoded rows within _OUTPUT; kv_cache's written slots within _STATE, its other slots exact;
        the inputs the step only reads exact. The slots come from the reference's copy of the inputs.
        """
        # out and kv_cache are indexed by rows and slots below, so their layout is checked first
        failures = {
            name: f"{_layout(actual[name])}, expected {_layout(expected[name])}"
            for name in self.criteria
            if _layout(actual[name]) != _layout(expected[name])
        }
        if failures:
            return Correctness(metrics={}, failures=failures)
        slot_ids = expected["state_indices_tensor_d"][: expected["num_decodes"]].long()
        decoded = slot_ids != PAD_SLOT_ID
        written = torch.zeros(expected["kv_cache"].shape[0], dtype=torch.bool, device=slot_ids.device)
        written[slot_ids[decoded]] = True
        comparisons: dict[str, tuple[Criterion, torch.Tensor, torch.Tensor]] = {
            "out": (_OUTPUT, actual["out"][decoded], expected["out"][decoded]),
            "kv_cache": (
                _STATE[expected["kv_cache"].dtype],
                actual["kv_cache"][written],
                expected["kv_cache"][written],
            ),
            "kv_cache untouched": (_EXACT, actual["kv_cache"][~written], expected["kv_cache"][~written]),
        }
        comparisons |= {name: (_EXACT, actual[name], expected[name]) for name in _READ_ONLY}
        metrics: dict[str, float] = {}
        for name, (criterion, got, want) in comparisons.items():
            value, failure = criterion.compare(got, want)
            if value is not None:
                metrics[name] = value
            if failure:
                failures[name] = failure
        return Correctness(metrics=metrics, failures=failures)


def _layout(value: Any) -> tuple[Any, ...]:
    """What a tensor must match before its values are compared; anything else by its type."""
    if isinstance(value, torch.Tensor):
        return (tuple(value.shape), value.dtype, value.device)
    return (type(value).__name__,)
