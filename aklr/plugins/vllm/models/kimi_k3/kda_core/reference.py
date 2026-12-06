# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the contract says, in torch, in float32: nothing rounded in between but what the contract rounds (f_b's
output, as its GEMM writes it to bf16, and the output). It is the stretch of vLLM's layer aiter's fused kernel runs
after f_b: the causal convolution on each request's window with its state update, SiLU kept in float32, the gated delta
rule (``kimi_k3_kda_decode_spec``'s reference on float32 operands) and the gated output norm on its float32 output.

The two states are read and written in the one tensor the op takes them in, the rows of vLLM's pool, and checked each
in its own type, the slots the call does not write word for word: ``kimi_k3_kda_pre``'s ``state_views`` and check."""

import torch

from aklr.core.contract.semantics import rounded_to_bfloat16
from aklr.plugins.vllm.models.kimi_k3.kda_decode.reference import KimiK3KdaDecodeSpecReference
from aklr.plugins.vllm.models.kimi_k3.kda_pre.reference import HEAD_DIM, KimiK3KdaPreReference, state_views

__all__ = ["HEAD_DIM", "KimiK3KdaCoreReference"]

_TAPS = 4  # the causal convolution's width


def _convolved(mixed, conv_weight, conv_state, slots, accepted, steps, live):
    """(the tokens' convolved channels in float32; the convolution's state as the call leaves it): each live
    request's window is the three inputs up to its accepted token, then its tokens'; a positive first slot keeps the
    last two of those three, then the tokens'. A request that is not live gives zeros and writes nothing."""
    out = torch.zeros_like(mixed)
    state = conv_state.clone()
    taps = conv_weight.float()  # (channels, taps), the oldest input's first
    for r, n in enumerate(accepted):
        if not live[r]:
            continue
        slot = slots[r * steps]
        rows = mixed[r * steps : (r + 1) * steps]
        held = conv_state[max(slot, 0)].float()
        inputs = torch.cat((held[n - 1 : n + _TAPS - 2], rows))
        windows = inputs.unfold(0, _TAPS, 1)  # (steps, channels, taps)
        out[r * steps : (r + 1) * steps] = torch.nn.functional.silu((windows * taps).sum(-1))
        if slot > 0:
            state[slot] = torch.cat((held[n : n + _TAPS - 2], rows)).to(state.dtype)
    return out, state


def _written_slots(slots, accepted, steps, n_slots):
    """The slots of the pool the call writes, a row a state of a flag a slot: where a request's start slot (its
    token n - 1's) is positive, the convolution inputs at its first token's slot, where that is positive, and the
    recurrent states at its tokens' positive slots."""
    written = torch.zeros((2, n_slots), dtype=torch.bool)
    for r, n in enumerate(accepted):
        mine = slots[r * steps : (r + 1) * steps]
        if mine[n - 1] <= 0:
            continue
        if mine[0] > 0:
            written[0, mine[0]] = True
        written[1, [slot for slot in mine if slot > 0]] = True
    return written


class KimiK3KdaCoreReference(KimiK3KdaPreReference):
    def reference(
        self,
        *,
        projected,
        fb_weight,
        conv_weight,
        states,
        a_log,
        dt_bias,
        onorm_weight,
        state_indices,
        num_accepted_tokens,
        eps,
        lower_bound,
        **_,
    ):
        """core and the states as the call leaves them; and which slots of each state the call writes, which the
        check reads."""
        heads = a_log.shape[0]
        width = heads * HEAD_DIM
        conv_state, state_cache = state_views(states, heads)
        steps = projected.shape[0] // num_accepted_tokens.shape[0]
        rows = projected.float()
        mixed, gate = rows[:, : 3 * width], rows[:, 3 * width : 4 * width]
        f_a = rows[:, 4 * width : 4 * width + HEAD_DIM]
        b = rows[:, 4 * width + HEAD_DIM : 4 * width + HEAD_DIM + heads]
        a = rounded_to_bfloat16(f_a @ fb_weight.float().T)
        slots, accepted = state_indices.tolist(), num_accepted_tokens.tolist()
        live = [slots[r * steps + n - 1] > 0 for r, n in enumerate(accepted)]
        qkv, conv_left = _convolved(mixed, conv_weight, conv_state, slots, accepted, steps, live)
        stepped = KimiK3KdaDecodeSpecReference().reference(
            qkv=qkv.view(-1, 3 * heads, HEAD_DIM),
            raw_g=a.view(-1, heads, HEAD_DIM),
            raw_beta=b.unsqueeze(-1),
            a_log=a_log,
            g_bias=dt_bias,
            state_cache=state_cache,
            state_indices=state_indices,
            num_accepted_tokens=num_accepted_tokens,
            scale=HEAD_DIM**-0.5,
            lower_bound=lower_bound,
        )
        o = stepped["out"].float()
        normed = o * (o.square().mean(dim=-1, keepdim=True) + eps).rsqrt() * onorm_weight.float()
        core = normed * torch.sigmoid(gate.view(-1, heads, HEAD_DIM))
        # .clone(): the call's states are not written
        left = states.clone(memory_format=torch.contiguous_format)
        for view, written in zip(state_views(left, heads), (conv_left, stepped["state_cache"])):
            view.copy_(written.reshape(view.shape))
        return {
            "core": core.flatten(1).to(projected.dtype),
            "states": left,
            "written_slots": _written_slots(slots, accepted, steps, states.shape[0]).to(states.device),
        }
