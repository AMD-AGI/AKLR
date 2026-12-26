# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Correctness, EqualCriterion, Reference, ToleranceCriterion

NULL_BLOCK_ID = 0  # vLLM's NULL_BLOCK_ID (vllm/v1/attention/backends/utils.py)
L2NORM_EPS = 1e-6  # fused_recurrent_kda_packed_decode's, under the root
SOFTPLUS_THRESHOLD = 20.0  # fused_recurrent_kda_packed_decode's
# tests/models/kimi_k3/test_amd_kda_decode.py: the fused ROCm decode against the Triton chain this layer
# runs, out within 3e-2, the conv state exact and the recurrent state within 2e-3; untouched slots exact and
# the rows of null-block padding exactly zero
OUTPUT = ToleranceCriterion(atol=3e-2, rtol=3e-2)
STATE = ToleranceCriterion(atol=2e-3, rtol=2e-3)
EXACT = EqualCriterion()


class KimiDeltaAttentionDecodeReference(Reference):
    """The decode step in torch: the conv taps summed in order in float32 and rounded to the activations'
    dtype, the delta rule in float32 in the kernel's order, its output rounded before the gated norm, as
    test_amd_kda_decode.py's _gated_rmsnorm computes the norm. Only rows before num_actual_tokens are checked.
    """

    criteria = {
        "core_attn_out": {torch.bfloat16: OUTPUT, torch.float16: OUTPUT},
        "conv_state": {torch.bfloat16: EXACT, torch.float16: EXACT},
        "recurrent_state": {torch.bfloat16: STATE, torch.float32: STATE},
    }

    def run(
        self,
        mixed_qkv: torch.Tensor,
        g1: torch.Tensor,
        g2: torch.Tensor,
        beta: torch.Tensor,
        core_attn_out: torch.Tensor,
        conv_state: torch.Tensor,
        conv_weight: torch.Tensor,
        recurrent_state: torch.Tensor,
        A_log: torch.Tensor,  # vLLM's name
        dt_bias: torch.Tensor,
        norm_weight: torch.Tensor,
        state_indices: torch.Tensor,
        num_actual_tokens: int,
        num_decodes: int,
        norm_eps: float,
        gate_lower_bound: float | None = None,
    ) -> None:
        heads, d = recurrent_state.shape[1], recurrent_state.shape[3]
        slot_ids = state_indices[:num_actual_tokens].long()
        rows = (slot_ids != NULL_BLOCK_ID).nonzero().squeeze(1)
        live = slot_ids[rows]

        window = torch.cat((conv_state[live], mixed_qkv[rows].to(conv_state.dtype).unsqueeze(-1)), dim=-1)
        conv_state[live] = window[:, :, 1:]
        accumulated = torch.zeros(window.shape[:2], dtype=torch.float32, device=window.device)
        for tap in range(window.shape[-1]):
            accumulated = accumulated + window[:, :, tap].float() * conv_weight[:, tap]
        convolved = (accumulated / (1 + torch.exp(-accumulated))).to(mixed_qkv.dtype)
        q, k, v = convolved.float().unflatten(-1, (3, heads, d)).unbind(1)
        q = q / torch.sqrt(q.square().sum(-1, keepdim=True) + L2NORM_EPS) * d**-0.5
        k = k / torch.sqrt(k.square().sum(-1, keepdim=True) + L2NORM_EPS)

        raw_gate = g1[0, rows].float() + dt_bias.view(heads, d)
        decay_rate = torch.exp(A_log)[:, None]
        if gate_lower_bound is None:
            softplus = torch.where(
                raw_gate > SOFTPLUS_THRESHOLD, raw_gate, torch.log(1 + torch.exp(raw_gate))
            )
            gate = -decay_rate * softplus
        else:
            gate = gate_lower_bound * torch.sigmoid(decay_rate * raw_gate)
        state = recurrent_state[live].float() * torch.exp(gate)[:, :, None, :]
        v = v - (state * k[:, :, None, :]).sum(-1)
        v = v * torch.sigmoid(beta[0, rows].float())[:, :, None]
        state = state + v[:, :, :, None] * k[:, :, None, :]
        recurrent_state[live] = state.to(recurrent_state.dtype)

        attended = torch.zeros(num_actual_tokens, heads, d, dtype=mixed_qkv.dtype, device=mixed_qkv.device)
        attended[rows] = (state * q[:, :, None, :]).sum(-1).to(mixed_qkv.dtype)
        values = attended.float()
        normed = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + norm_eps) * norm_weight.float()
        gated = normed * torch.sigmoid(g2[:num_actual_tokens].float())
        core_attn_out[0, :num_actual_tokens] = gated.to(core_attn_out.dtype)

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """core_attn_out's rows before num_actual_tokens within OUTPUT, those of null slots exactly zero;
        the conv state exact; the recurrent state of the written slots within STATE, the others exact.
        """
        count = expected["num_actual_tokens"]
        slot_ids = expected["state_indices"][:count].long()
        written = torch.zeros(expected["recurrent_state"].shape[0], dtype=torch.bool, device=slot_ids.device)
        written[slot_ids[slot_ids != NULL_BLOCK_ID]] = True
        null_rows = actual["core_attn_out"][0, :count][slot_ids == NULL_BLOCK_ID]
        comparisons = {
            "core_attn_out": (
                OUTPUT,
                actual["core_attn_out"][0, :count],
                expected["core_attn_out"][0, :count],
            ),
            "core_attn_out null rows": (EXACT, null_rows, torch.zeros_like(null_rows)),
            "conv_state": (EXACT, actual["conv_state"], expected["conv_state"]),
            "recurrent_state": (
                STATE,
                actual["recurrent_state"][written],
                expected["recurrent_state"][written],
            ),
            "recurrent_state untouched": (
                EXACT,
                actual["recurrent_state"][~written],
                expected["recurrent_state"][~written],
            ),
        }
        metrics: dict[str, float] = {}
        failures: dict[str, str] = {}
        for name, (criterion, got, want) in comparisons.items():
            value, failure = criterion.compare(got, want)
            if value is not None:
                metrics[name] = value
            if failure:
                failures[name] = failure
        return Correctness(metrics=metrics, failures=failures)
