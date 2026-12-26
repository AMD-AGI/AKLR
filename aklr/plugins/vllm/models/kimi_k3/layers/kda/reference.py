# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from collections.abc import Iterator
from typing import Any

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import BF16_SNR, SNRCriterion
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


class _RecurrenceReference(Reference):
    """The recurrence in float32, token by token, out rounded to bf16."""

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """Only the slots the call writes are judged by the criterion; the others are equal to the bit."""
        judged = super().check(actual | {"recurrent": expected["recurrent"]}, expected)
        failures = dict(judged.failures)
        made, right = actual["recurrent"], expected["recurrent"]
        written = self._written(expected).unique()
        kept = torch.ones(len(right), dtype=torch.bool, device=right.device).index_fill(0, written, False)
        if not torch.equal(made[kept], right[kept]):
            failures["recurrent"] = "a slot the step does not write changed"
        states = super().check(
            {name: value for name, value in expected.items() if name != "recurrent"}
            | {"recurrent": made[written]},
            expected | {"recurrent": right[written]},
        )
        return Correctness(metrics=judged.metrics | states.metrics, failures=failures | dict(states.failures))

    def _written(self, call: dict[str, Any]) -> torch.Tensor:
        """The slots the call writes."""
        raise NotImplementedError


class KimiK3KDAWindowsReference(_RecurrenceReference):
    criteria = {"out": {torch.bfloat16: BF16_SNR}, "recurrent": {torch.float32: STATE_SNR}}

    def run(
        self,
        convolved: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        recurrent: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        state_indices: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        lower_bound: float,
    ) -> torch.Tensor:
        heads, d = len(a_log), recurrent.shape[2]
        out = torch.zeros((len(g), heads, d), dtype=torch.float32, device=g.device)
        q, k, v = convolved.float().unflatten(1, (3, heads, d)).unbind(1)
        decay, strength = _gates(g, beta, a_log, dt_bias, lower_bound)
        states = recurrent.unflatten(1, (heads, d))
        window = len(g) // len(num_accepted_tokens)
        slots = state_indices.view(-1, window).tolist()
        for request, accepted in enumerate(num_accepted_tokens.tolist()):
            mine, rows = slots[request], slice(request * window, (request + 1) * window)
            if mine[accepted - 1] <= 0:
                continue
            state = states[mine[accepted - 1]].clone()
            tokens = _walk(q[rows], k[rows], v[rows], decay[rows], strength[rows], state)
            for token, (result, state) in enumerate(tokens):
                out[rows.start + token] = result
                if mine[token] > 0:
                    states[mine[token]] = state
        return out.flatten(1).to(torch.bfloat16)

    def _written(self, call: dict[str, Any]) -> torch.Tensor:
        accepted = call["num_accepted_tokens"].long()
        indices = call["state_indices"].view(len(accepted), -1).long()
        is_live = indices.gather(1, accepted[:, None] - 1).flatten() > 0
        written = indices[is_live].flatten()
        return written[written > 0]


class KimiK3KDAPrefillReference(_RecurrenceReference):
    # the kernels, as vLLM's, take the tokens in chunks: their operands and the maps between are bf16
    criteria = {
        "out": {torch.bfloat16: SNRCriterion(min_db=40)},
        "recurrent": {torch.float32: SNRCriterion(min_db=40)},
    }

    def run(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        recurrent: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        state_indices: torch.Tensor,
        has_initial_state: torch.Tensor,
        starts: torch.Tensor,
        lower_bound: float,
        out: torch.Tensor,
        checkpoint_offsets: torch.Tensor | None = None,
        checkpoint_indices: torch.Tensor | None = None,
    ) -> None:
        states = recurrent.unflatten(1, q.shape[1:])
        q, k, v = q.float(), k.float(), v.float()
        decay, strength = _gates(g.flatten(1), beta, a_log, dt_bias, lower_bound)
        slots, edges = state_indices.tolist(), starts.tolist()
        kept = _checkpoints(checkpoint_offsets, checkpoint_indices, starts)
        for request, (slot, resumes) in enumerate(zip(slots, has_initial_state.tolist(), strict=True)):
            rows = slice(edges[request], edges[request + 1])
            state = states[slot].clone() if resumes else torch.zeros_like(states[slot])
            tokens = _walk(q[rows], k[rows], v[rows], decay[rows], strength[rows], state)
            for token, (result, state) in enumerate(tokens, 1):
                out[rows.start + token - 1] = result
                if (request, token) in kept:
                    states[kept[request, token]] = state
            states[slot] = state

    def _written(self, call: dict[str, Any]) -> torch.Tensor:
        kept = _checkpoints(call["checkpoint_offsets"], call["checkpoint_indices"], call["starts"])
        own = call["state_indices"].long()
        return torch.cat((own, torch.tensor(list(kept.values()), dtype=torch.int64, device=own.device)))


CHUNK = 64  # tokens: vLLM keeps a state at a multiple of these


def _checkpoints(
    offsets: torch.Tensor | None, indices: torch.Tensor | None, starts: torch.Tensor
) -> dict[tuple[int, int], int]:
    """The slot of each state to keep, by its request and the tokens before it."""
    if offsets is None or indices is None:
        return {}
    each = zip(offsets.tolist(), indices.tolist(), starts.diff().tolist(), strict=True)
    return {
        (request, offset): slot
        for request, (offset, slot, length) in enumerate(each)
        if 0 < offset < length and offset % CHUNK == 0 and slot > 0
    }


def _gates(
    g: torch.Tensor, beta: torch.Tensor, a_log: torch.Tensor, dt_bias: torch.Tensor, lower_bound: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """What a token leaves of the state along the keys, and the strength it writes with."""
    raw = (g.float() + dt_bias).unflatten(-1, (len(a_log), -1))
    return (lower_bound * (a_log.exp()[:, None] * raw).sigmoid()).exp(), beta.float().sigmoid()


def _walk(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    strength: torch.Tensor,
    state: torch.Tensor,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Each token's S @ q and the state after it, from the state before the first."""
    q, k = (y * (y.square().sum(-1, keepdim=True) + L2_EPS).rsqrt() for y in (q, k))
    q = q * q.shape[-1] ** -0.5
    for token in range(len(q)):
        state = state * decay[token][:, None, :]
        delta = strength[token][:, None] * (v[token] - (state @ k[token][..., None])[..., 0])
        state = state + delta[..., None] * k[token][:, None, :]
        yield (state @ q[token][..., None])[..., 0], state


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
    decay, strength = _gates(g, beta, a_log, dt_bias, lower_bound)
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
        rows = slice(first, first + window)
        for token, (result, after) in enumerate(_walk(q, k, v, decay[rows], strength[rows], state)):
            out[first + token] = result
            if mine[token] > 0:
                recurrent[mine[token]] = after
    out = out * (out.square().mean(-1, keepdim=True) + norm_eps).rsqrt() * norm_weight.float()
    return (out.flatten(1) * output_gate.float().sigmoid()).to(torch.bfloat16)
