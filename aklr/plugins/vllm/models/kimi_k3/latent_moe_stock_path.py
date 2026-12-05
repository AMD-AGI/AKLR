# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The three calls of ``KimiMoE.forward``'s stock path that two ops' routes answer, one route a callee.

vLLM runs a Kimi-K3 MoE layer's stock path through three functions of its fused-MoE layer: the gate's forward
(``KimiMoE.forward`` calls it), the runner's ``apply_routed_input_transform`` (the latent down projection, from
``ROCmLatentMoERunner._fused_forward``) and the router's ``select_experts`` (from
``MoERunner._apply_quant_method``). Two ops hand their work to vLLM through these calls, each on the vLLM it was
tested on:

- on vLLM 0.34.0 the latent-MoE front (``latent_moe_front``): the op ran where the layer started, and each call
  returns one of its outputs;
- on vLLM's Kimi-K3.1 image the routed latent-MoE op with the layer's shared experts
  (``latent_moe_routed_shared``): each call returns a tensor nobody wrote, which the experts' route fills.

A callee has one route whatever the version, so the three are declared here for both, and each hands its call to
the function of the package that answers on the installed vLLM. That function is the package's own, as it was
when it was the route: it decides whether the call is its layer's or vLLM's, says what it says in the log, and
its op's ``AKLR_DISABLE`` name is the op's.

Neither package imports the other. Each tells this module what answers on its versions (``answers``); the routed
op's late path asks ``hook.original`` of these routes for vLLM's own callables. The routes are a group of their
own: each package's group holds routes of its versions alone, and a group with a member untested on the installed
vLLM is not installed. A version here that neither package's other routes are declared on is harmless: without
its layer's route (``KimiMoE.forward``'s on 0.34.0, ``akr_moe.eligible``'s on the image) a package's function
answers no call."""

from __future__ import annotations

import functools
from collections.abc import Callable

from aklr.plugins.vllm.hook import vllm_route, vllm_version

__all__ = ["VERSIONS", "answers", "gate", "installed_vllm", "routed_input", "select_experts"]

# vLLM 0.34.0 (the Kimi-K3 recipe's) and vLLM's Kimi-K3.1-Pro image
VERSIONS = ("0.34.0", "0.0.0+kk31.020490a.rocm100.rocm100")
_GROUP = "kimi_k3.latent_moe_stock_path"
_KIMI = "vllm.models.kimi_k3.amd"
_FUSED_MOE = "vllm.model_executor.layers.fused_moe"
# version -> the functions that answer the three calls on it
_ANSWERS: dict[str, dict[str, Callable]] = {}


def answers(*versions: str, gate: Callable, routed_input: Callable, select_experts: Callable) -> None:
    """Declare the functions that answer the three calls on ``versions``: each takes its callee's arguments and
    returns what a route returns (a ``FallbackReason`` where the call is vLLM's)."""
    for version in versions:
        if version not in VERSIONS:
            raise ValueError(f"{version}: the stock path's routes are declared on {', '.join(VERSIONS)}")
        if version in _ANSWERS:
            raise ValueError(f"{version}: the stock path's calls are answered already")
        _ANSWERS[version] = {"gate": gate, "routed_input": routed_input, "select_experts": select_experts}


@functools.cache
def installed_vllm() -> str:
    """The installed vLLM's version, looked up once: these routes run at every eager call of a layer."""
    return vllm_version()


@vllm_route(
    f"{_KIMI}.linear.KimiMoE.forward",
    f"{_FUSED_MOE}.router.gate_linear.GateLinear.forward",
    versions=VERSIONS,
    group=_GROUP,
)
def gate(self, x):
    """The gate's forward as ``KimiMoE.forward`` calls it (``self.gate(hidden_states)``): the installed vLLM's
    package's answer. No function of vLLM's names ``forward`` where it calls the gate (the call goes through
    ``Module.__call__``): the hook's check of the caller passes on ``forward(`` in ``KimiMoE.forward``'s own
    definition."""
    return _ANSWERS[installed_vllm()]["gate"](self, x)


@vllm_route(
    f"{_KIMI}.latent_moe_runner.ROCmLatentMoERunner._fused_forward",
    f"{_FUSED_MOE}.runner.moe_runner.MoERunner.apply_routed_input_transform",
    versions=VERSIONS,
    group=_GROUP,
)
def routed_input(self, hidden_states):
    """The runner's latent down projection: the installed vLLM's package's answer."""
    return _ANSWERS[installed_vllm()]["routed_input"](self, hidden_states)


@vllm_route(
    f"{_FUSED_MOE}.runner.moe_runner.MoERunner._apply_quant_method",
    f"{_FUSED_MOE}.router.fused_moe_router.FusedMoERouter.select_experts",
    versions=VERSIONS,
    group=_GROUP,
)
def select_experts(self, hidden_states, router_logits, topk_indices_dtype=None, *, input_ids=None):
    """The router's choice: the installed vLLM's package's answer."""
    return _ANSWERS[installed_vllm()]["select_experts"](
        self, hidden_states, router_logits, topk_indices_dtype, input_ids=input_ids
    )
