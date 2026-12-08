# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The small latent-MoE front with the shared experts: the op's api and its place in vLLM's chain.

Up to 192 rows vLLM's Kimi-K3.1 image runs a MoE layer on amd_kernels' chain (``akr_moe.forward``, ``models/kimi_k3/
amd/akr_moe.py``): the router's entry, the down projection's, then ``akr_moe._shared``, which starts the layer's
shared experts on an auxiliary stream beside amd_kernels' experts (``akr_switch.shared_mode()`` "experts", the
default), the experts, the join of the shared experts and the tail, which adds its columns to their output. The op
is the two entries and the shared experts in one launch, so the auxiliary stream has nothing left of the layer.

A vLLM callee has one route, and the two entries and ``akr_moe.forward`` have the small front's
(``latent_moe_front_small/api.py``). So this op has no route on them: the small front's routes ask it first.

- its ``akr_moe.forward`` route tells this module which layer runs (``entered``) and that it returned (``left``);
- its router's route drops what an earlier call kept (``dropped``) and asks ``front`` before the small front's own
  op: where the layer's forward would start the shared experts after the down projection, the op runs on the
  layer's four weights, its codes and scales go back for the down projection's entry as the small front's do, and
  its shared partial is kept here;
- ``akr_moe._shared``, this module's one route, hands the kept partial over where it is called for the rows it was
  made of: ``(the runner's shared experts, partial)``, as vLLM's own ``_shared`` returns them once the shared
  experts have run inline, so ``akr_moe.forward`` neither starts them nor waits for them.

Everything else is what runs today: the small front's op where this one does not serve (a row count without a
workload, a disabled op), then amd_kernels' kernels; vLLM's own ``_shared`` wherever nothing was kept for the call
(another ``shared_mode``: "start" calls ``_shared`` before the router, "inline" is vLLM's own choice of its three
launches; a layer whose shared experts are not the runner's ``KimiMLP`` of two plain bf16 weights around SiTU 4 /
25 with its partial unreduced; a call from elsewhere). What was kept is
dropped at the next router call, at the next call of ``_shared`` (whether it is for those rows or not) and when
the layer's forward returns.
``AKLR_DISABLE=kimi_k3_latent_moe_front_shared@1.0`` runs the small front's op and vLLM's shared experts, as
before this op.

Each worker's log says what the route does, at warning level, each line once: ``aklr latent-MoE front with shared
experts serves: first at <rows> rows`` when ``akr_moe._shared`` first hands a partial of that row count over (a
line a row count); ``... stands aside: <why>, first at <rows> rows`` for each distinct reason the op was not asked
or declined."""

from __future__ import annotations

import logging
import threading

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.kimi_k3.latent_moe_front_shared.contract import KIMI_K3_LATENT_MOE_FRONT_SHARED
from aklr.plugins.vllm.models.kimi_k3.latent_moe_front_shared.reference import SITU_BETA, SITU_LINEAR_BETA

__all__ = ["dropped", "entered", "front", "kimi_k3_latent_moe_front_shared", "left"]

_LOGGER = logging.getLogger(__name__)
# what the route has said in this process: each line once
_SEEN: set[str] = set()
_VERSIONS = ("0.0.0+kk31.020490a.rocm100.rocm100",)
# hooked with the small front's routes, which ask this op: with them or not at all
_GROUP = "kimi_k3.latent_moe_front_small"
_AKR_MOE = "vllm.models.kimi_k3.amd.akr_moe"


class _Call(threading.local):
    """The layer ``akr_moe.forward`` is running, and what the op kept at its router's entry for ``akr_moe._shared``:
    the rows the shared partial is of, and the partial. A thread's own (micro-batches may run their layers on
    threads of their own)."""

    moe: object | None = None
    kept: tuple | None = None


_CALL = _Call()


@api(KIMI_K3_LATENT_MOE_FRONT_SHARED)
def kimi_k3_latent_moe_front_shared(
    x,
    gate_weight,
    correction_bias,
    down_weight,
    shared_gate_up_weight,
    shared_down_weight,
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
    shared=None,
): ...


def entered(moe) -> None:
    """``akr_moe.forward`` runs ``moe``: the small front's route says so before vLLM's forward."""
    _CALL.moe, _CALL.kept = moe, None


def left() -> None:
    """The layer's forward has returned (or raised): nothing of it is kept."""
    _CALL.moe = _CALL.kept = None


def dropped() -> None:
    """A router call has come: a partial an earlier one kept is of rows that are gone."""
    _CALL.kept = None


def front(x, gate_weight, correction_bias, down_weight, topk_weights, topk_ids, sort, routed_scaling_factor):
    """The op at the router's entry of the layer ``akr_moe.forward`` runs, where that forward will call
    ``akr_moe._shared`` after the down projection and start the shared experts there: the small front's ten outputs
    (as its own op returns them, the codes and scales last), the shared partial kept for ``_shared``'s route. A
    ``FallbackReason`` wherever the op is not asked or declines: the small front's own op is next."""
    dropped()
    moe = _CALL.moe
    if moe is None:
        return FallbackReason.OUT_OF_CONTRACT
    rows = x.shape[0]
    weights = _shared_weights(moe, x)
    if weights is None:
        return _stands_aside(
            "the layer's shared experts are not two plain bf16 weights around SiTU 4 / 25, unreduced", rows
        )
    mode = _shared_mode()
    if mode is None:
        return _stands_aside("vLLM has no akr_switch to say where its shared experts start", rows)
    if mode != "experts":
        return _stands_aside(f"vLLM's shared experts start at {mode!r}, not after the down projection", rows)
    out = kimi_k3_latent_moe_front_shared(
        x,
        gate_weight,
        correction_bias,
        down_weight,
        *weights,
        topk_weights,
        topk_ids,
        *sort,
        routed_scaling_factor=routed_scaling_factor,
    )
    if isinstance(out, FallbackReason):
        return _stands_aside(f"the op declines ({out.value})", rows, out)
    _CALL.kept = (x.data_ptr(), tuple(x.shape), out[-1])
    return out[:-1]


@vllm_route(f"{_AKR_MOE}.forward", f"{_AKR_MOE}._shared", versions=_VERSIONS, group=_GROUP)
def _shared(moe, x):
    """``akr_moe._shared`` as ``akr_moe.forward`` calls it after the down projection: the runner's shared experts
    and the partial the op made of these rows at the router's entry, so that vLLM neither starts them nor waits for
    them. What was kept is dropped either way; any other call is vLLM's own."""
    kept, _CALL.kept = _CALL.kept, None
    if kept is None or moe is not _CALL.moe:
        return FallbackReason.OUT_OF_CONTRACT
    x_ptr, shape, shared = kept
    if (x.data_ptr(), tuple(x.shape)) != (x_ptr, shape):
        return FallbackReason.OUT_OF_CONTRACT
    _said(f"serves: first at {shape[0]} rows")
    return moe.experts._shared_experts, shared


def _shared_weights(moe, x):
    """The layer's shared experts' two weights as the op takes them (the parameters' plain tensors), or None for a
    layer whose shared experts are not the op's: vLLM's ``KimiMLP`` behind the runner's shared experts (the ones
    ``_shared``'s route hands back), two bf16 weights of the rows' device without a bias, the rank's partial left
    unreduced, SiTU with the contract's constants."""
    mlp = getattr(moe, "shared_experts", None)
    gate_up, down = getattr(mlp, "gate_up_proj", None), getattr(mlp, "down_proj", None)
    act = getattr(mlp, "act_fn", None)
    runner_shared = getattr(getattr(moe, "experts", None), "_shared_experts", None)
    if gate_up is None or down is None or getattr(runner_shared, "_layer", None) is not mlp:
        return None
    if getattr(gate_up, "bias", None) is not None or getattr(down, "bias", None) is not None:
        return None
    if getattr(down, "reduce_results", False):
        return None
    if (getattr(act, "beta", None), getattr(act, "linear_beta", None)) != (SITU_BETA, SITU_LINEAR_BETA):
        return None
    weights = gate_up.weight.data, down.weight.data
    if any(w.dtype != torch.bfloat16 or w.device != x.device or w.dim() != 2 for w in weights):
        return None
    return weights


def _shared_mode() -> str | None:
    """Where ``akr_moe.forward`` starts the shared experts: vLLM's own switch, None where it is not there."""
    try:
        from vllm.models.kimi_k3.amd import akr_switch
    except ImportError:
        return None
    return akr_switch.shared_mode()


def _stands_aside(why, rows, reason=FallbackReason.OUT_OF_CONTRACT):
    _said(f"stands aside: {why}, first at {rows} rows", key=why)
    return reason


def _said(line, key=None) -> None:
    """One line of the route's in this worker's log, at warning level (it shows at any vLLM log level), once."""
    if (key or line) not in _SEEN:
        _SEEN.add(key or line)
        _LOGGER.warning("aklr latent-MoE front with shared experts %s", line)
