# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import SNRCriterion
from aklr.core.operator.reference import Correctness

L2_EPS = 1e-6  # under the root of q's and k's norms
HISTORY = 3  # the convolution's inputs before a token's own
STATE_SNR = SNRCriterion(min_db=60)  # a step's float32 updates of the recurrent states


# g rounded to bf16 moves a decay by up to 2 ** -8 of it: vLLM's own test of the step asks 37 dB
OUT_SNR = SNRCriterion(min_db=35)


class _KDAReference(Reference):
    """The step in float32, token by token, rounded to bf16 where vLLM rounds: g and out."""

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """The states are judged one by one: the convolution's inputs are copies, equal to the bit, as is
        every slot the step does not write; the recurrent states it writes are judged as float32.
        """
        judged = super().check(actual | {"states": expected["states"]}, expected)
        failures = dict(judged.failures)
        heads = len(expected["a_log"])
        (conv, recurrent), (conv_right, recurrent_right) = (
            split_states(made["states"], heads) for made in (actual, expected)
        )
        if not torch.equal(conv, conv_right):
            failures["states"] = "the convolution's inputs differ"
        accepted = expected["num_accepted_tokens"].long()
        indices = expected["state_indices"].view(len(accepted), -1).long()
        is_live = indices.gather(1, accepted[:, None] - 1).flatten() > 0
        written = indices[is_live].flatten()
        written = written[written > 0]
        kept = torch.ones(len(recurrent), dtype=torch.bool, device=written.device).index_fill(
            0, written, False
        )
        if not torch.equal(recurrent[kept], recurrent_right[kept]):
            failures["states"] = "a slot the step does not write changed"
        if len(written):
            error = recurrent[written] - recurrent_right[written]
            noise = error.double().square().sum()
            ratio = recurrent_right[written].double().square().sum() / noise if noise else torch.inf
            if not float(ratio) >= 10 ** (STATE_SNR.min_db / 10):
                failures["states"] = f"the recurrent states are under {STATE_SNR.min_db} dB"
        return Correctness(metrics=judged.metrics, failures=failures)


class KimiK3KDACoreReference(_KDAReference):
    criteria = {"out": {torch.bfloat16: OUT_SNR}, "states": {torch.bfloat16: STATE_SNR}}

    def run(
        self,
        projected: torch.Tensor,
        f_b_weight: torch.Tensor,
        states: torch.Tensor,
        conv_weight: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        norm_weight: torch.Tensor,
        state_indices: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        lower_bound: float,
        norm_eps: float,
    ) -> torch.Tensor:
        heads, projection, d = len(a_log), len(f_b_weight), f_b_weight.shape[1]
        mixed_qkv, output_gate, f_a, beta = projected[:, : 4 * projection + d + heads].split(
            (3 * projection, projection, d, heads), dim=-1
        )
        g = (f_a.float() @ f_b_weight.float().T).to(torch.bfloat16)
        held = (states, conv_weight, a_log, dt_bias, norm_weight, state_indices, num_accepted_tokens)
        return _step(mixed_qkv, g, beta, output_gate, *held, lower_bound, norm_eps)


class KimiK3KDAVerifyReference(_KDAReference):
    criteria = {"core_attn_out": {torch.bfloat16: OUT_SNR}, "states": {torch.bfloat16: STATE_SNR}}

    def run(
        self,
        mixed_qkv: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        output_gate: torch.Tensor,
        core_attn_out: torch.Tensor,
        states: torch.Tensor,
        conv_weight: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        norm_weight: torch.Tensor,
        state_indices: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        lower_bound: float,
        norm_eps: float,
    ) -> None:
        held = (states, conv_weight, a_log, dt_bias, norm_weight, state_indices, num_accepted_tokens)
        core_attn_out.copy_(_step(mixed_qkv, g, beta, output_gate, *held, lower_bound, norm_eps))


def split_states(states: torch.Tensor, heads: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Views of the two states: the convolution's inputs (slot, input, channel) in bf16 and the recurrent
    states (slot, head, value, key) in float32.
    """
    count, rows, d = states.shape
    pitch, start = states.stride(0), states.storage_offset()
    channels = 3 * heads * d
    inputs = (rows - 2 * heads * d) // (3 * heads)
    conv = states.as_strided((count, inputs, channels), (pitch, channels, 1), start)
    words = states.as_strided((count, heads * d, 2 * d), (pitch, 2 * d, 1), start + inputs * channels)
    return conv, words.view(torch.float32).unflatten(1, (heads, d))


def _step(
    mixed_qkv: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    output_gate: torch.Tensor,
    states: torch.Tensor,
    conv_weight: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    lower_bound: float,
    norm_eps: float,
) -> torch.Tensor:
    heads, d = len(a_log), len(norm_weight)
    conv, recurrent = split_states(states, heads)
    out = torch.zeros((len(mixed_qkv), heads, d), dtype=torch.float32, device=mixed_qkv.device)
    decay = (
        lower_bound * (a_log.exp()[:, None] * (g.float() + dt_bias).unflatten(-1, (heads, d))).sigmoid()
    ).exp()
    strength = beta.float().sigmoid()
    window = len(mixed_qkv) // len(num_accepted_tokens)
    slots = state_indices.view(-1, window).tolist()
    for request, accepted in enumerate(num_accepted_tokens.tolist()):
        mine, first = slots[request], request * window
        if mine[accepted - 1] <= 0:
            continue
        tokens = mixed_qkv[first : first + window]
        inputs = torch.cat((conv[max(mine[0], 0), accepted - 1 : accepted - 1 + HISTORY], tokens))
        state = recurrent[mine[accepted - 1]].clone()
        if mine[0] > 0:
            conv[mine[0]] = inputs[1:]
        x = torch.nn.functional.silu((inputs.float().unfold(0, HISTORY + 1, 1) * conv_weight).sum(-1))
        q, k, v = x.unflatten(-1, (3, heads, d)).unbind(1)
        q, k = (y * (y.square().sum(-1, keepdim=True) + L2_EPS).rsqrt() for y in (q, k))
        q = q * d**-0.5
        for token in range(window):
            row = first + token
            state = state * decay[row][:, None, :]
            delta = strength[row][:, None] * (v[token] - (state @ k[token][..., None])[..., 0])
            state = state + delta[..., None] * k[token][:, None, :]
            out[row] = (state @ q[token][..., None])[..., 0]
            if mine[token] > 0:
                recurrent[mine[token]] = state
    out = out * (out.square().mean(-1, keepdim=True) + norm_eps).rsqrt() * norm_weight.float()
    return (out.flatten(1) * output_gate.float().sigmoid()).to(torch.bfloat16)
