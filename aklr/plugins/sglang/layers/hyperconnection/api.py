# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import weakref

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.hyperconnection.contract import (
    HC_COMBINE_NORM,
    HC_COMBINE_NORM_DOWN,
    HC_COMBINE_NORM_LOGITS_PREFILL,
    HC_COMBINE_NORM_PREFILL,
    HC_MIX,
    HC_MIX_INJECT_PREFILL,
    HC_MIX_PREFILL,
    HC_MIX_UP,
)

__all__ = [
    "hc_combine_norm",
    "hc_combine_norm_down",
    "hc_combine_norm_logits_prefill",
    "hc_combine_norm_prefill",
    "hc_mix",
    "hc_mix_inject_prefill",
    "hc_mix_prefill",
    "hc_mix_up",
]

_GATED_RESIDUAL = "sglang.srt.layers.hyperconnection.GatedResidual"
# The mixer each grouped norm belongs to (its hc_norm), recorded as each mixer's mix runs: a write-back handed a
# next norm finds there the mix that reads the norm's output, whose down projection it can then take over.
_MIXER_OF_NORM: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
# The attribute of a normed tensor carrying its next mix's down projection: (weakref to the mixer, t).
_PENDING_T = "_aklr_hc_t"
# The attribute of the normalized streams a prefill chunk's mix read, carrying the injection logits of that mixer's
# write-back, which the mix took on the same read: (weakref to the mixer, logits).
_PENDING_LOGITS = "_aklr_hc_inject_logits"


@api(HC_MIX)
def hc_mix(x, w_down, w_up, hc_count=4, out=None): ...


@api(HC_MIX_PREFILL)
def hc_mix_prefill(x, w_down, w_up, hc_count=4, out=None): ...


@api(HC_COMBINE_NORM)
def hc_combine_norm(
    residual,
    block_output,
    x_normed,
    w_inject,
    norm_weight,
    eps=1e-6,
    hc_count=4,
    residual_out=None,
    normed_out=None,
): ...


@api(HC_MIX_UP)
def hc_mix_up(x, t, w_up, hc_count=4, out=None): ...


@api(HC_MIX_INJECT_PREFILL)
def hc_mix_inject_prefill(x, w_down, w_inject, w_up, hc_count=4, out=None, inject_logits=None): ...


@api(HC_COMBINE_NORM_LOGITS_PREFILL)
def hc_combine_norm_logits_prefill(
    residual,
    block_output,
    inject_logits,
    norm_weight,
    eps=1e-6,
    hc_count=4,
    residual_out=None,
    normed_out=None,
): ...


@api(HC_COMBINE_NORM_DOWN)
def hc_combine_norm_down(
    residual,
    block_output,
    x_normed,
    w_inject,
    norm_weight,
    w_down,
    eps=1e-6,
    hc_count=4,
    residual_out=None,
    normed_out=None,
    t_out=None,
): ...


@api(HC_COMBINE_NORM_PREFILL)
def hc_combine_norm_prefill(
    residual,
    block_output,
    x_normed,
    w_inject,
    norm_weight,
    eps=1e-6,
    hc_count=4,
    residual_out=None,
    normed_out=None,
): ...


def _first_served(ops, *args, **kwargs):
    """The op of ``ops`` that takes the call (decode and prefill token counts are separate ops), else the first
    op's reason."""
    first = None
    for op in ops:
        reason = op.fallback_reason(*args, **kwargs)
        if reason is None:
            return op
        first = first or reason
    return first


@sglang_route(f"{_GATED_RESIDUAL}.mix", versions=("0.5.23", "1.0.0"))
def _mix(self, hyper_input, normalized_input=None):
    # a gate stream (sglang's CUDA decode path) prepares partials no contract states; a mixer
    # without the mix weights, or norms over the whole width, are not this op
    if (
        self._gate_stream is not None
        or not self.config.hc_per_branch_norm
        or not hasattr(self, "input_mix_weight_down")
        or hyper_input.shape[0] == 0
    ):
        return FallbackReason.OUT_OF_CONTRACT
    down, up = self.input_mix_weight_down.weight, self.input_mix_weight_up.weight
    if self.hc_norm not in _MIXER_OF_NORM:
        _MIXER_OF_NORM[self.hc_norm] = weakref.ref(self)
    # the write-back before already took this mix's down projection: only its up projection is left
    pending = getattr(normalized_input, _PENDING_T, None)
    if pending is not None and pending[0]() is self and normalized_input.shape == hyper_input.shape:
        mixed = hc_mix_up(normalized_input, pending[1], up, hc_count=self.hc_count)
        if not isinstance(mixed, FallbackReason):
            return mixed, (hyper_input, normalized_input, None)
    # a prefill chunk: the mix also takes the injection logits of this mixer's write-back
    inject = getattr(self, "block_inject_weight", None)
    if (
        inject is not None
        and hc_mix_inject_prefill.fallback_reason(
            hyper_input, down, inject.weight, up, hc_count=self.hc_count
        )
        is None
    ):
        if normalized_input is None:
            normalized_input = self.hc_norm(hyper_input)
        result = hc_mix_inject_prefill(normalized_input, down, inject.weight, up, hc_count=self.hc_count)
        if not isinstance(result, FallbackReason):
            mixed, logits = result
            setattr(normalized_input, _PENDING_LOGITS, (weakref.ref(self), logits))
            return mixed, (hyper_input, normalized_input, None)
    # confirm an op takes the call before the norm's launch
    op = _first_served((hc_mix, hc_mix_prefill), hyper_input, down, up, hc_count=self.hc_count)
    if isinstance(op, FallbackReason):
        return op
    if normalized_input is None:
        normalized_input = self.hc_norm(hyper_input)
    mixed = op(normalized_input, down, up, hc_count=self.hc_count)
    if isinstance(mixed, FallbackReason):
        return mixed
    return mixed, (hyper_input, normalized_input, None)


@sglang_route(f"{_GATED_RESIDUAL}.combine_and_normalize", versions=("0.5.23", "1.0.0"))
def _combine_and_normalize(self, block_output, residuals, next_norm):
    hyper_input, normed, partials = residuals
    # sglang's own fused write-back (CUDA, with partials) or no next norm to fuse: sglang's code
    if (
        partials is not None
        or normed is None
        or next_norm is None
        or next_norm.group_size != self.hidden_size
    ):
        return FallbackReason.OUT_OF_CONTRACT
    args = (
        hyper_input,
        block_output,
        normed,
        self.block_inject_weight.weight,
        next_norm.weight,
        next_norm.variance_epsilon,
    )
    across = _combine_norm_down(self, next_norm, args)
    if across is not None:
        return across
    # the logits this mixer's mix took for a prefill chunk: the write-back does not read the normalized streams
    pending = getattr(normed, _PENDING_LOGITS, None)
    if pending is not None and pending[0]() is self and pending[1].shape[0] == hyper_input.shape[0]:
        result = hc_combine_norm_logits_prefill(
            hyper_input,
            block_output,
            pending[1],
            next_norm.weight,
            next_norm.variance_epsilon,
            hc_count=self.hc_count,
        )
        if not isinstance(result, FallbackReason):
            return result
    op = _first_served((hc_combine_norm, hc_combine_norm_prefill), *args, hc_count=self.hc_count)
    if isinstance(op, FallbackReason):
        return op
    result = op(*args, hc_count=self.hc_count)
    if isinstance(result, FallbackReason):
        return result
    # sglang's function returns the written-back streams and their next norm
    return result


def _combine_norm_down(self, next_norm, args):
    """The write-back and next norm with the next mix's down projection, its t left on the normed tensor for that
    mix, if both ops serve; else None (the write-back and norm alone)."""
    owner = _MIXER_OF_NORM.get(next_norm)
    mixer = owner() if owner is not None else None
    if (
        mixer is None
        or mixer.hc_count != self.hc_count
        or mixer._gate_stream is not None
        or not mixer.config.hc_per_branch_norm
        or not hasattr(mixer, "input_mix_weight_down")
    ):
        return None
    down, up = mixer.input_mix_weight_down.weight, mixer.input_mix_weight_up.weight
    hyper_input = args[0]
    # a count the logits pair takes: the next mix projects the streams it reads itself, down and injection together,
    # and its write-back reads the logits in place of the streams
    inject = getattr(mixer, "block_inject_weight", None)
    if (
        inject is not None
        and hc_mix_inject_prefill.fallback_reason(
            hyper_input, down, inject.weight, up, hc_count=self.hc_count
        )
        is None
    ):
        logits = torch.empty(
            (hyper_input.shape[0], self.hc_count), dtype=torch.float32, device=hyper_input.device
        )
        if (
            hc_combine_norm_logits_prefill.fallback_reason(
                *args[:2], logits, *args[4:], hc_count=self.hc_count
            )
            is None
        ):
            return None
    call = (*args[:5], down, args[5])
    # asked without t: a write-back the op does not take (a prefill chunk, the op turned off) allocates none
    if hc_combine_norm_down.fallback_reason(*call, hc_count=self.hc_count) is not None:
        return None
    t = torch.empty((hyper_input.shape[0], down.shape[0]), dtype=hyper_input.dtype, device=hyper_input.device)
    # the mix must take t, or the down projection is spent for nothing
    if hc_mix_up.fallback_reason(hyper_input, t, up, hc_count=self.hc_count) is not None:
        return None
    result = hc_combine_norm_down(*call, hc_count=self.hc_count, t_out=t)
    if isinstance(result, FallbackReason):
        return None
    residual_out, normed_out, t = result
    setattr(normed_out, _PENDING_T, (owner, t))
    return residual_out, normed_out
