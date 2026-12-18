# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
# Created by OpenAI
# Applies to the route's hand-over, workspace reservation and all-reduce, adapted from the vLLM binding of kernels
# created by OpenAI.

"""MiniMax-M3's MoE block's api and its vLLM route.

vLLM 0.35.0 runs each of MiniMax-M3's MoE layers (``MiniMaxM3MoE.forward``, ``models/minimax_m3/amd/model.py``),
with the shared expert fused into the experts on gfx950 (``VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1``), as the
gate's GEMM, aiter's biased grouped top-k, which appends the shared expert, aiter's fused MoE and the runner's
all-reduce over the TP group. The route hands the first three to ``minimax_m3_mxfp4_moe``, which returns this rank's
share, and all-reduces it as vLLM's runner does; where vLLM's layer computes anything else, or the op declines, the
route returns a ``FallbackReason`` and vLLM's forward runs. vLLM 0.35.0's MiniMax-M3 TP4 glue paths
(``models/minimax_m3/amd/glue``), which take a decoder layer's MoE half before it calls this forward, refuse a model
whose shared expert is fused, and TP8 has none, so with it fused every MoE layer comes here at TP4 and TP8 alike.

vLLM sizes its MoE workspace by what its experts ask for before it captures the decode graphs, and locks it then: a
call the op serves asks for nothing, so until the lock each call first asks vLLM's workspace for what vLLM's own
experts would at its rows. A later call at rows the op does not serve then finds the workspace as large as vLLM made
it without the route.

Each worker's log says what the route does, at warning level, each line once: ``aklr MiniMax-M3 MoE route serves:
first at <rows> rows`` at the first call the op serves; ``aklr MiniMax-M3 MoE route falls back: <what>, first at
<rows> rows`` for each distinct reason the route leaves a layer to vLLM. ``AKLR_DISABLE=minimax_m3_mxfp4_moe@1.0``
runs vLLM's forward."""

from __future__ import annotations

import logging

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.minimax_m3.block_sparse_moe.contract import MINIMAX_M3_MXFP4_MOE

__all__ = ["minimax_m3_mxfp4_moe"]

_LOGGER = logging.getLogger(__name__)
_M3 = "0.35.0"
_MODEL = "vllm.models.minimax_m3.amd.model"
# the activation, the backend and the SwiGLU the op computes, as vLLM names them
_ACTIVATION = "swigluoai_uninterleave"
_BACKEND = "AITER_MXFP4_MXFP4"
_SWIGLU_ALPHA, _SWIGLU_BETA = 1.702, 1.0
_SAID: set[str] = set()


@api(MINIMAX_M3_MXFP4_MOE)
def minimax_m3_mxfp4_moe(
    hidden_states,
    router_weight,
    correction_bias,
    w1,
    w1_scale,
    w2,
    w2_scale,
    topk,
    routed_scaling_factor=2.0,
    swiglu_limit=7.0,
    out_dtype=None,
    out=None,
): ...


@vllm_route(f"{_MODEL}.MiniMaxM3DecoderLayer.forward", f"{_MODEL}.MiniMaxM3MoE.forward", versions=(_M3,))
def _moe_forward(self, hidden_states, shared_prequant=None):
    """The layer's gate, routing and experts on this rank as one op call, then vLLM's all-reduce of the rank's
    share. The decoder layer calls it as ``ffn(hidden_states)``: the hook's check of the caller passes on
    ``forward(`` in ``MiniMaxM3DecoderLayer.forward``'s own definition."""
    num_tokens, hidden_dim = hidden_states.shape
    rows = hidden_states.view(-1, hidden_dim)
    other = _not_the_ops(self, rows, shared_prequant)
    if other is not None:
        _falls_back(other, num_tokens)
        return FallbackReason.OUT_OF_CONTRACT
    runner = self.experts
    experts, router = runner.routed_experts, runner.router
    _reserve_workspace(rows)
    served = minimax_m3_mxfp4_moe(
        rows,
        self.gate.weight.data,
        self.e_score_correction_bias.data,
        experts.w13_weight,
        experts.w13_weight_scale,
        experts.w2_weight,
        experts.w2_weight_scale,
        router.top_k,
        routed_scaling_factor=float(router.routed_scaling_factor),
        swiglu_limit=float(runner.moe_config.swiglu_limit),
    )
    if isinstance(served, FallbackReason):
        _falls_back(f"the op declines ({served.value})", num_tokens)
        return served
    _serves(num_tokens)
    if runner.moe_config.tp_size > 1:
        from vllm.distributed import tensor_model_parallel_all_reduce

        served = tensor_model_parallel_all_reduce(served)
    return served.view(num_tokens, hidden_dim)


def _not_the_ops(moe, rows, shared_prequant=None) -> str | None:
    """What keeps vLLM's ``MiniMaxM3MoE.forward`` of ``moe`` on ``rows`` from computing the op's out and then
    all-reducing it over the TP group, in the route's log's words (the first that applies), or None:

    - the shared expert fused into the experts' call, appended by aiter's grouped top-k (no MXFP8 input of its own);
    - a runner that hands the gate's logits and the rows to the router and the experts as they are: no gate,
      transform or shared experts of its own, no padding of the rows, no routed scale on the output;
    - one TP group alone (no data, context, expert or sequence parallelism), whose all-reduce of the experts' output
      the runner makes itself;
    - aiter's W4A4 MXFP4 experts with gpt-oss's SwiGLU, gate and up rows apart, no bias and no LoRA;
    - vLLM's grouped top-k router of one group with this layer's correction bias, sigmoid scores, renormalized, the
      one shared expert appended, nothing done to the ids after (no EPLB, no routing capture or replay);
    - not batch-invariant (vLLM's gate is then another GEMM).

    Shapes, dtypes, the row count, the layout and the constants the op states (top-k, routed scale, SwiGLU limit)
    are the op's dispatcher's to judge."""
    try:
        runner = moe.experts
        config, router = runner.moe_config, runner.router
        method = runner.routed_experts.quant_method
    except AttributeError:
        return "a MoE layer of another vLLM"
    kernel = getattr(method, "moe_kernel", None)
    checks = (
        ("an MXFP8 input of the shared expert", lambda: shared_prequant is not None),
        ("a shared expert outside the experts' call", lambda: not moe.is_fused_shared_expert_enabled),
        ("the shared expert appended by vLLM's router", lambda: not moe.use_aiter_moe_fse),
        ("a gate inside the runner", lambda: runner.gate is not None),
        (
            "a transform of the routed rows",
            lambda: runner.routed_input_transform is not None or runner.routed_output_transform is not None,
        ),
        ("shared experts beside the fused one", lambda: runner.shared_experts is not None),
        ("the routed scale applied to the output", lambda: runner.routed_scaling_factor != 1.0),
        ("rows padded to the experts' width", lambda: config.hidden_dim != rows.shape[-1]),
        (
            "data, context, expert or sequence parallelism",
            lambda: (
                config.dp_size != 1
                or config.pcp_size != 1
                or config.ep_size != 1
                or config.is_sequence_parallel
            ),
        ),
        ("an all-reduce left to the caller", lambda: config.skip_final_all_reduce),
        ("experts that reduce their own output", lambda: kernel is not None and kernel.output_is_reduced()),
        ("monolithic experts", lambda: method.is_monolithic),
        ("experts that are not aiter's W4A4 MXFP4", lambda: method.mxfp4_backend.value != _BACKEND),
        ("expert biases", lambda: config.has_bias),
        ("LoRA", lambda: config.is_lora_enabled),
        ("another activation", lambda: runner.activation.value != _ACTIVATION),
        (
            "another SwiGLU",
            lambda: (
                config.swiglu_alpha != _SWIGLU_ALPHA
                or config.swiglu_beta != _SWIGLU_BETA
                or config.swiglu_limit is None
            ),
        ),
        (f"another router ({type(router).__name__})", lambda: type(router).__name__ != "GroupedTopKRouter"),
        ("scores that are not sigmoid", lambda: router.scoring_func != "sigmoid"),
        ("weights that are not renormalized", lambda: not router.renormalize),
        ("expert groups", lambda: router.num_expert_group != 1 or router.topk_group != 1),
        (
            "another correction bias than the layer's",
            lambda: (
                router.e_score_correction_bias is None
                or router.e_score_correction_bias.data_ptr() != moe.e_score_correction_bias.data_ptr()
            ),
        ),
        ("another number of fused shared experts", lambda: router.num_fused_shared_experts != 1),
        ("padding rows skipped", lambda: getattr(router, "skip_padding", False)),
        ("EPLB", lambda: getattr(router, "eplb_state", None) is not None),
        ("a routing capture", lambda: getattr(router, "capture_fn", None) is not None),
        ("a routing replay", lambda: getattr(router, "_routing_replay_out", None) is not None),
        ("batch-invariant mode", lambda: _vllm_flag("VLLM_BATCH_INVARIANT")),
    )
    return next((what for what, applies in checks if _applies(applies)), None)


def _reserve_workspace(rows: torch.Tensor) -> None:
    """Until vLLM locks its workspace, what vLLM's experts ask of it for these rows (the modular kernel's fused
    output, ``[rows, hidden]`` in the rows' dtype, beside an empty second buffer): a call the op serves asks for
    nothing."""
    try:
        from vllm.v1.worker.workspace import current_workspace_manager, is_workspace_manager_initialized
    except ImportError:
        return
    if not is_workspace_manager_initialized():
        return
    manager = current_workspace_manager()
    if not manager.is_locked():
        manager.get_simultaneous(((rows.numel(),), rows.dtype), ((0,), rows.dtype))


def _vllm_flag(name: str) -> bool:
    """vLLM's environment switch ``name``; off where there is no vLLM."""
    try:
        from vllm import envs
    except ImportError:
        return False
    return bool(getattr(envs, name, False))


def _applies(check) -> bool:
    """Whether ``check()`` holds; a check that cannot be read (an attribute this vLLM does not have) holds, so that
    the layer stays on vLLM's path."""
    try:
        return bool(check())
    except Exception:  # noqa: BLE001 -- what an object of another vLLM lacks
        return True


def _falls_back(reason: str, rows: int) -> None:
    """One line for each distinct reason the route leaves a layer to vLLM, once per process (the first call's row
    count is not part of the reason): a warning, so that it shows at any vLLM log level."""
    if reason not in _SAID:
        _SAID.add(reason)
        _LOGGER.warning("aklr MiniMax-M3 MoE route falls back: %s, first at %d rows", reason, rows)


def _serves(rows: int) -> None:
    """The route's line on the op's first served call."""
    if "serves" not in _SAID:
        _SAID.add("serves")
        _LOGGER.warning("aklr MiniMax-M3 MoE route serves: first at %d rows", rows)
