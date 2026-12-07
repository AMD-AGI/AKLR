# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The small latent-MoE front's api and its vLLM routes.

Up to 192 rows vLLM's Kimi-K3.1 image runs a MoE layer on amd_kernels' chain (``akr_moe.forward``, ``models/kimi_k3/
amd/akr_moe.py``): the router's entry, which fills the experts' sort, then the down projection's, which returns the
experts' codes and scales, then the shared experts, amd_kernels' experts and its tail. The op is the first two, so
three routes hand them over and leave ``akr_moe.forward`` as it is:

- ``akr_moe.forward`` itself, which runs vLLM's own forward and only says, while it runs, which layer's weights the
  two entries are called with: the router's entry is not given the down projection's weight;
- the router's entry, which runs the op on the layer's two weights where the call is that layer's, fills the
  caller's sort, and keeps the op's codes and scales for the call that follows;
- the down projection's entry, which hands the kept codes and scales over where it is called with the rows and the
  weight they were made of.

Each entry leaves any other call to amd_kernels' own kernel: a call from elsewhere than ``akr_moe.forward`` (its
warm-ups of the capture streams, its load-time checks), another layout or output than ``akr_moe.forward`` asks for,
a call the op declines. What the op kept is dropped at the next router call and when the layer's forward returns,
so codes never outlive the rows they were made of. ``AKLR_DISABLE=kimi_k3_latent_moe_front_small@1.0`` runs
amd_kernels' two kernels.

A vLLM callee has one route, so an op that computes this front and more of the layer in the same launch is asked
through these: ``kimi_k3_latent_moe_front_shared`` (``latent_moe_front_shared/api.py``: the front and the layer's
shared experts) is told which layer runs and is asked at the router's entry before this op, which runs wherever
that one does not serve."""

from __future__ import annotations

import threading

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.models.kimi_k3.latent_moe_front_shared import api as with_shared
from aklr.plugins.vllm.models.kimi_k3.latent_moe_front_small.contract import KIMI_K3_LATENT_MOE_FRONT_SMALL

__all__ = ["kimi_k3_latent_moe_front_small"]

_VERSIONS = ("0.0.0+kk31.020490a.rocm100.rocm100",)
_GROUP = "kimi_k3.latent_moe_front_small"
_AKR_MOE = "vllm.models.kimi_k3.amd.akr_moe"
_SORT = (
    "sorted_token_ids",
    "sorted_weights",
    "sorted_expert_ids",
    "num_valid_ids",
    "m_indices",
    "reverse_sorted",
)


class _Call(threading.local):
    """The layer ``akr_moe.forward`` is running (its gate weight, correction bias and down-projection weight), and
    what the router's entry kept for the down projection's: the rows and weight the codes and scales are of. A
    thread's own (micro-batches may run their layers on threads of their own)."""

    layer: tuple | None = None
    kept: tuple | None = None


_CALL = _Call()


@api(KIMI_K3_LATENT_MOE_FRONT_SMALL)
def kimi_k3_latent_moe_front_small(
    x,
    gate_weight,
    correction_bias,
    down_weight,
    topk_weights,
    topk_ids,
    sorted_token_ids,
    sorted_weights,
    sorted_expert_ids,
    num_valid_ids,
    m_indices,
    reverse_sorted,
    routed_scaling_factor=1.0,
    codes=None,
    scales=None,
): ...


def image_chain(moe):
    """The state of amd_kernels' chain the Kimi-K3.1 image set up on the KimiMoE layer ``moe`` (its ``_akr_state``,
    read here alone): whether the chain calls the router's entry (``router_ok``) and the down projection's
    (``down_ok``); None where the image set none up."""
    return getattr(moe, "_akr_state", None)


@vllm_route(
    "vllm.models.kimi_k3.amd.linear.KimiMoE.forward", f"{_AKR_MOE}.forward", versions=_VERSIONS, group=_GROUP
)
def _forward(moe, x):
    """vLLM's own ``akr_moe.forward``, with the layer's weights known to the two entries' routes while it runs. A
    layer whose chain does not call both entries (``router_ok`` and ``down_ok``), and a step split into
    micro-batches (each one's layer would run the op beside the other's), are left to vLLM untouched."""
    state = image_chain(moe)
    if state is None or not (state.router_ok and state.down_ok) or _micro_batched():
        return FallbackReason.OUT_OF_CONTRACT
    # the parameters' plain tensors, as akr_moe.forward hands them to the entries
    _CALL.layer = (
        moe.gate.weight.data,
        moe.gate.e_score_correction_bias.data,
        moe.experts.routed_input_transform.weight.data,
    )
    _CALL.kept = None
    with_shared.entered(moe)
    try:
        return original(_forward)(moe, x)
    finally:
        _CALL.layer = _CALL.kept = None
        with_shared.left()


@vllm_route(
    f"{_AKR_MOE}.forward",
    "amd_kernels.moe.latent_moe_common.router_sigmoid_bias_topk",
    versions=_VERSIONS,
    group=_GROUP,
)
def _router(x, w, bias, routed_scaling_factor=1.0, out=None, *, topk=16, shuffled=False, aux=None):
    """The router's entry as ``akr_moe.forward`` calls it for the layer it runs: the op on the layer's gate and
    down projection, the sort into the caller's ``aux``, the codes and scales kept for the down projection's entry.
    Returns what the entry does: (topk_weights, topk_ids)."""
    _CALL.kept = None
    with_shared.dropped()
    layer = _CALL.layer
    if layer is None:
        return FallbackReason.OUT_OF_CONTRACT
    gate_weight, correction_bias, down_weight = layer
    if (
        not (_same(w, gate_weight) and _same(bias, correction_bias))
        or shuffled
        or out is not None
        or aux is None
        or aux.get("moe_buf")
        is not None  # the zeroed buffer aiter's atomic experts take: akr_moe asks for none
        or any(aux.get(name) is None for name in _SORT)
    ):
        return FallbackReason.OUT_OF_CONTRACT
    n = x.shape[0]
    topk_weights = torch.empty((n, topk), dtype=torch.float32, device=x.device)
    topk_ids = torch.empty((n, topk), dtype=torch.int32, device=x.device)
    sort, scale = tuple(aux[name] for name in _SORT), float(routed_scaling_factor)
    # the front and the layer's shared experts in one launch where that op serves the layer, else this op
    front = with_shared.front(x, w, bias, down_weight, topk_weights, topk_ids, sort, scale)
    if isinstance(front, FallbackReason):
        front = kimi_k3_latent_moe_front_small(
            x, w, bias, down_weight, topk_weights, topk_ids, *sort, routed_scaling_factor=scale
        )
    if isinstance(front, FallbackReason):
        return front
    _CALL.kept = (x.data_ptr(), tuple(x.shape), down_weight, front[-2], front[-1])
    return topk_weights, topk_ids


@vllm_route(
    f"{_AKR_MOE}.forward",
    "amd_kernels.gemm.bf16_common.bf16_latent_down_mxfp4_quant",
    versions=_VERSIONS,
    group=_GROUP,
)
def _down_quant(x, w, out=None, *, shuffled=False, out_bf16=None):
    """The down projection's entry: the codes and scales the router's route kept, where this call is of the same
    rows and the layer's down projection and asks for what ``akr_moe.forward`` does (the entry's own outputs, the
    checkpoint's layout, no bf16 copy). What was kept is dropped either way."""
    kept, _CALL.kept = _CALL.kept, None
    if kept is None:
        return FallbackReason.OUT_OF_CONTRACT
    x_ptr, shape, down_weight, codes, scales = kept
    if (
        (x.data_ptr(), tuple(x.shape)) != (x_ptr, shape)
        or not _same(w, down_weight)
        or out is not None
        or shuffled
        or out_bf16 is not None
    ):
        return FallbackReason.OUT_OF_CONTRACT
    return codes, scales


def _micro_batched() -> bool:
    """Whether the step runs as micro-batches (dual-batch overlap or vLLM's ubatching)."""
    try:
        from vllm.forward_context import get_forward_context, is_forward_context_available
    except ImportError:
        return False
    return is_forward_context_available() and get_forward_context().ubatch_slices is not None


def _same(a, b) -> bool:
    """Whether ``a`` is ``b``'s bytes: a parameter's ``.data`` is a new tensor at each read."""
    return a.data_ptr() == b.data_ptr() and a.shape == b.shape and a.dtype == b.dtype
