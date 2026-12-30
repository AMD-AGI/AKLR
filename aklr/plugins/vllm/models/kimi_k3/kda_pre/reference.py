# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the contract says, in torch, in float32: nothing rounded in between but what the contract rounds. It is
vLLM's layer up to o_proj, composed of the references of the ops vLLM runs there: the attention residual
(``kimi_k3_attn_res``), the in-projection and f_b each rounded to bf16, the causal convolution on each request's
window with its state update (vLLM's ``causal_conv1d_update`` of a speculative batch), the gated delta rule
(``kimi_k3_kda_decode_spec``) and the gated output norm.

The two states are read and written in the one tensor the op takes them in, the rows of vLLM's pool
(``state_views``). That tensor is declared as what it is stored as, rows of bf16 words, but only its convolution
inputs are bf16 values: a recurrent state is a float32 in two words, and its low word read as bf16 is noise, one
in 256 not even finite. Whatever reads the values reads each state in its own type (``typed``): the check holds
each to its bound so, and the slots the call does not write (``written_slots``) to their words as they were.

kimi_k3_kda_pre_fp8's in-projection is vLLM's fp8_per_channel linear (``KimiK3KdaPreFp8Reference``): the mixed
rows quantized per token as vLLM's attention residual quantizes them for it (``kimi_k3_attn_res_fp8``), their
fp8 product with the weight's summed in float32, times the token's scale, then the row's, rounded to bf16."""

import torch
import torch.nn.functional as F

from aklr.core.contract.reference import OpReference
from aklr.core.contract.semantics import rounded_to_bfloat16
from aklr.plugins.vllm.models.kimi_k3.attn_res.reference import (
    KimiK3AttnResFp8Reference,
    KimiK3AttnResReference,
)
from aklr.plugins.vllm.models.kimi_k3.kda_decode.reference import KimiK3KdaDecodeSpecReference

__all__ = ["HEAD_DIM", "KimiK3KdaPreFp8Reference", "KimiK3KdaPreReference", "state_views"]

HEAD_DIM = 128  # every KDA head's width
_TAPS = 4  # the causal convolution's width
_STATES = ("the convolution inputs", "the recurrent states")
# a state's values as the integer words that hold them
_WORDS = {torch.bfloat16: torch.int16, torch.float32: torch.int32}


def state_views(states, heads: int):
    """The two states a slot's rows of ``states`` hold, as views at its slots' pitch: (the convolution inputs,
    (slots, state_len, 3 * heads * 128) bf16; the recurrent states, (slots, heads * 128, 128) float32, two of the
    rows' bf16 words a value). The slots are a whole number of float32 apart."""
    slots, slot_rows, width = states.shape
    state_len, left = divmod(slot_rows - 2 * heads * HEAD_DIM, 3 * heads)
    if states.dtype != torch.bfloat16 or width != HEAD_DIM or states.stride()[1:] != (HEAD_DIM, 1):
        raise ValueError(
            f"states {tuple(states.shape)}/{states.stride()} {states.dtype}: not rows of 128 bf16 words"
        )
    if left or state_len < 1:
        raise ValueError(
            f"{slot_rows} rows a slot: not a convolution state and {heads} heads' recurrent states"
        )
    channels, pitch, first = 3 * heads * HEAD_DIM, states.stride(0), states.storage_offset()
    if pitch % 2 or (first + state_len * channels) % 2:
        raise ValueError(
            f"slots {pitch} words apart from word {first}: the recurrent states are not on float32"
        )
    conv = states.as_strided((slots, state_len, channels), (pitch, channels, 1), first)
    recurrent = states.as_strided(
        (slots, heads * HEAD_DIM, 2 * HEAD_DIM), (pitch, 2 * HEAD_DIM, 1), first + state_len * channels
    )
    return conv, recurrent.view(torch.float32)


def _convolved(mixed, conv_weight, conv_state, slots, accepted, steps):
    """(the tokens' convolved channels, in float32; the convolution's state as the call leaves it): each
    request's window is the three inputs up to its accepted token, then its tokens'; a positive first slot keeps
    the last two of those three, then the tokens'."""
    out = torch.empty_like(mixed)
    state = conv_state.clone()
    taps = conv_weight.float().T  # (taps, channels), the oldest input's first
    for r, n in enumerate(accepted):
        slot = slots[r * steps]
        rows = mixed[r * steps : (r + 1) * steps]
        held = conv_state[max(slot, 0)].float()
        inputs = torch.cat((held[n - 1 : n + _TAPS - 2], rows))
        windows = inputs.unfold(0, _TAPS, 1)  # (steps, channels, taps)
        out[r * steps : (r + 1) * steps] = F.silu((windows * taps.T).sum(-1))
        if slot > 0:
            state[slot] = torch.cat((held[n : n + _TAPS - 2], rows)).to(state.dtype)
    return out, state


def _written_slots(slots, accepted, steps, n_slots):
    """The slots of the pool the call writes, a row a state (``_STATES``) of a flag a slot: the convolution inputs
    at a request's first token's slot, where that is positive; the recurrent states at its tokens' positive slots,
    where its start slot (its token n - 1's) is positive."""
    written = torch.zeros((len(_STATES), n_slots), dtype=torch.bool)
    for r, n in enumerate(accepted):
        mine = slots[r * steps : (r + 1) * steps]
        if mine[0] > 0:
            written[0, mine[0]] = True
        if mine[n - 1] > 0:
            written[1, [slot for slot in mine if slot > 0]] = True
    return written


class KimiK3KdaPreReference(OpReference):
    # the attention residual in front of the in-projection
    seam = KimiK3AttnResReference

    def projected(self, seam, in_weight, **_):
        """The in-projection of the attention residual's ``seam``, rounded to bf16: x in_weight^T."""
        return rounded_to_bfloat16(seam["out"].float() @ in_weight.float().T)

    def reference(
        self,
        *,
        prefix,
        delta,
        bank,
        res_proj_weight,
        res_norm_weight,
        in_norm_weight,
        in_weight,
        fb_weight,
        conv_weight,
        states,
        a_log,
        dt_bias,
        onorm_weight,
        state_indices,
        num_accepted_tokens,
        n_blocks,
        write_bank,
        eps,
        lower_bound,
        in_scale=None,
        **_,
    ):
        """core, then the prefix, the bank and the states as the call leaves them; and which slots of each state
        the call writes (``written_slots``), which the check reads."""
        heads = a_log.shape[0]
        proj = heads * HEAD_DIM
        conv_state, state_cache = state_views(states, heads)
        steps = prefix.shape[0] // num_accepted_tokens.shape[0]
        seam = self.seam().reference(
            prefix=prefix,
            addend=delta,
            bank=bank,
            score_norm_weight=res_norm_weight,
            score_proj_weight=res_proj_weight,
            norm_weight=in_norm_weight,
            n_valid_rows=n_blocks,
            write_bank=write_bank,
            score_eps=eps,
            norm_eps=eps,
        )
        projected = self.projected(seam, in_weight, in_scale=in_scale)
        mixed, gate = projected[:, : 3 * proj], projected[:, 3 * proj : 4 * proj]
        f_a = projected[:, 4 * proj : 4 * proj + HEAD_DIM]
        b = projected[:, 4 * proj + HEAD_DIM : 4 * proj + HEAD_DIM + heads]
        a = rounded_to_bfloat16(f_a @ fb_weight.float().T)
        slots, accepted = state_indices.tolist(), num_accepted_tokens.tolist()
        qkv, state = _convolved(mixed, conv_weight, conv_state, slots, accepted, steps)
        stepped = KimiK3KdaDecodeSpecReference().reference(
            # float32: the convolution's output into the recurrence, and the recurrence's into the gated norm,
            # unrounded, as aiter's fused decode keeps them
            qkv=qkv.view(-1, 3 * heads, HEAD_DIM),
            raw_g=a.view(-1, heads, HEAD_DIM).to(prefix.dtype),
            raw_beta=b.unsqueeze(-1).to(prefix.dtype),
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
        for view, written in zip(state_views(left, heads), (state, stepped["state_cache"])):
            view.copy_(written.reshape(view.shape))
        return {
            "core": core.flatten(1).to(prefix.dtype),
            "prefix": seam["prefix"],
            "bank": seam["bank"],
            "states": left,
            "written_slots": _written_slots(slots, accepted, steps, states.shape[0]).to(states.device),
        }

    def typed(self, outputs, heads=None):
        """``outputs``' tensors as the values they hold, each in its own type: by name, ((what, values), ...). A
        tensor of one type is itself, ((None, tensor),). ``states`` is its two states (``state_views``): the
        convolution inputs as bf16 and the recurrent states as float32. ``heads`` where ``outputs`` has no core
        to read them off."""
        if heads is None:
            heads = outputs["core"].shape[1] // HEAD_DIM
        return {
            name: tuple(zip(_STATES, state_views(tensor, heads))) if name == "states" else ((None, tensor),)
            for name, tensor in outputs.items()
        }

    def check(self, outputs, expected, schema):
        """The outputs under their bounds, each value in its own type (``typed``); of each state the slots the
        call does not write (``written_slots``) also word for word as they were."""
        failures = {}
        heads = expected["core"].shape[1] // HEAD_DIM
        ours, theirs = self.typed(outputs, heads), self.typed(expected, heads)
        for name, spec in schema.tensors().items():
            if not spec.error_bounds:
                continue
            bound = spec.error_bounds[0][1]
            for i, ((what, actual), (_, wanted)) in enumerate(zip(ours[name], theirs[name])):
                is_passed, why = bound.compare(actual, wanted)
                if is_passed and name == "states":
                    kept = ~expected["written_slots"][i]
                    words = _WORDS[actual.dtype]
                    changed = int((actual[kept].view(words) != wanted[kept].view(words)).sum())
                    is_passed = not changed
                    why = f"{changed} values of the {int(kept.sum())} slots no token writes changed"
                if not is_passed:
                    failures.setdefault(name, why if what is None else f"{what}: {why}")
        return failures


class KimiK3KdaPreFp8Reference(KimiK3KdaPreReference):
    """kimi_k3_kda_pre_fp8: vLLM's fp8_per_channel in-projection on the per-token fp8 rows of its attention
    residual (``KimiK3AttnResFp8Reference``, whose quantization is the operation itself, not an error)."""

    seam = KimiK3AttnResFp8Reference

    def projected(self, seam, in_weight, *, in_scale, **_):
        """(the quantized rows' product with in_weight in float32, each product exact, * their scale) * in_scale,
        both products rounded to float32 in that order, then to bf16: aiter's gemm_a8w8_bpreshuffle's epilogue."""
        summed = seam["quantized"].float() @ in_weight.float().T
        return rounded_to_bfloat16(summed * seam["scale"] * in_scale.float().view(1, -1))
