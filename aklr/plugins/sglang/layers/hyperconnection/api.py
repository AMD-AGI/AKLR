# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.hyperconnection.contract import (
    HC_COMBINE_NORM,
    HC_COMBINE_NORM_PREFILL,
    HC_MIX,
    HC_MIX_PREFILL,
)

__all__ = ["hc_combine_norm", "hc_combine_norm_prefill", "hc_mix", "hc_mix_prefill"]

_GATED_RESIDUAL = "sglang.srt.layers.hyperconnection.GatedResidual"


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


@sglang_route(f"{_GATED_RESIDUAL}.mix", versions=("0.5.23",))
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


@sglang_route(f"{_GATED_RESIDUAL}.combine_and_normalize", versions=("0.5.23",))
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
    op = _first_served((hc_combine_norm, hc_combine_norm_prefill), *args, hc_count=self.hc_count)
    if isinstance(op, FallbackReason):
        return op
    result = op(*args, hc_count=self.hc_count)
    if isinstance(result, FallbackReason):
        return result
    # sglang's function returns the written-back streams and their next norm
    return result
