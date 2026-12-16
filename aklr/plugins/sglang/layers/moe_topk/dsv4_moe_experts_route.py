# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Route: sglang's aiter MoE runner. DeepSeek-V4.1's MoE experts as one ``fused_moe`` call of
AKLR's own, and GLM-5.3-Flash's fp8 experts on a rank of an expert-parallel group as one
``fp8_moe_experts_ep`` call, or one ``fp8_moe_experts_ep_shared`` call where the MoE block offers
its shard of the shared expert for the call to add.

``fused_moe@1.0`` is an op of the AITER provider, which AKLR serves through ``aiter.plugin``. The
AITER the DeepSeek-V4.1 recipes serve on (the SGLang image's) has no such plugin, so no call of
aiter's fused MoE reaches AKLR there, and the layer that weighs most in a decode step runs on
aiter alone. This route takes the call on SGLang's side instead: ``AiterRunnerCore.run`` hands its
expert weights, routing and tokens to the same op, and returns what it returns.

Of DeepSeek-V4.1 only the plain call is taken: MXFP4 experts with gate and up rows interleaved, a
clamped SwiGLU, bf16 tokens aiter quantizes to MXFP8, no bias, no activation scale from a
dispatcher, and no output buffer of a peer's arena. Either every expert is on this rank, or, under
expert parallelism over four ranks with SGLang's standard dispatcher, the target's 96 of 384 routed
experts, which the call names by SGLang's expert mask and the op takes with it. SGLang fuses the
shared expert only without expert parallelism (``shared_experts_fusion_disable_reason`` of
``DeepseekV4ForCausalLM``), so each rank's call holds the routed experts alone, top 6 of the global
ids. MORI's EP fields (a dispatcher's activation scale, the rows it received), other
expert-parallel sizes, DSpark's draft experts under expert parallelism, SiTUv2 and gpt-oss's
separated gate stay on sglang.

A call that is not DeepSeek-V4.1's is offered to ``fp8_moe_experts_ep``
(``layers/moe_fp8_experts/api.py``, which says which call is its own): fp8 experts with a scale
per 128x128 block, separated gate and up rows, and the expert mask of one rank's block of an
expert-parallel group. A target takes one route, so both ops' calls are told apart here. No call
is both: DeepSeek-V4.1's has MXFP4 experts (a scale per 1x32) and interleaved rows, expert-parallel
or not.

SGLang pads each rank's intermediate size up to a multiple of 128 for the fp4 kernels (``fp8.py``,
``layer.intermediate_pad``) and zeroes both the padded weights and their scales, then tells aiter
the real size so it can skip those columns. The op takes the padded weights as they are: a padded
column's gate and up are zero, so SwiGLU gives zero, and w2's padded column is zero as well, so
every padded column adds zero to the result. The op computes them, which aiter does not; the
schema's measurements decide whether it still pays at a row count.

An AITER with the plugin offers the same op to AKLR from its own side, but not for this call:
SGLang pads this model's intermediate size and names the activation dtype, and the provider's
selector declines a call with either (``aiter/provider/fused_moe/selector.py``). Standing back
there would leave the call to aiter alone, so the route takes it whether or not the plugin is
installed; a call it declines still reaches aiter, and the selector with it.

Deterministic inference asks for a fixed order of the top-k sums, which this op's is not, so the
route declines there as the provider's selector and the model's other ops do.
"""

from __future__ import annotations

import contextlib
from contextvars import ContextVar

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.aiter.provider.fused_moe.api import fused_moe
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.moe_fp8_experts import api as moe_fp8_experts

__all__ = ["stand_aside"]


_aside: ContextVar[bool] = ContextVar("aklr_dsv4_moe_experts_aside", default=False)


@contextlib.contextmanager
def stand_aside():
    """Leave every call of the block to SGLang, so that the kernels it runs are the ones compiled.
    The monokernel's warm-up (``monokernels/deepseek_v41/spec.py``) asks for this: it runs SGLang's
    own MoE once per row count so that no later step compiles those kernels, and a row count this
    route served would leave SGLang's uncompiled for it."""
    token = _aside.set(True)
    try:
        yield
    finally:
        _aside.reset(token)


def _deterministic() -> bool:
    """Whether the server was asked for batch-invariant results. The op sums the top-k in the
    order its kernel reaches them, which a row count can change."""
    from sglang.srt.runtime_context import get_exec

    return bool(get_exec().deterministic.enable_deterministic_inference)


def _drop_presort() -> None:
    """A sort a caller registered for aiter's next fused MoE: this call does not reach aiter, and
    the next one aiter computes often holds this call's routing buffers."""
    try:
        from aiter.presorted_moe import pop_presorted_moe
    except ImportError:
        return
    pop_presorted_moe()


def _interleaved(config) -> bool:
    """Whether sglang would hand aiter gate and up rows interleaved, as its gfx95 weights are."""
    from sglang.srt.environ import envs
    from sglang.srt.utils import is_gfx95_supported

    return bool(
        is_gfx95_supported() and config.gate_up_interleaved and envs.SGLANG_USE_AITER_MOE_GU_ITLV.get()
    )


# DeepSeek-V4.1-Flash: hidden 5120, 384 routed experts top 6 for the target and 128 top 3 for
# DSpark's draft, each with the shared expert fused in. Another model's MoE reaches this runner too,
# and its call is for its own kernels to measure, not this route's.
_SHAPES = frozenset({(5120, 385, 7), (5120, 129, 4)})
# Under expert parallelism over four ranks: the target's 96 local routed experts top 6, masked out of
# the 384 global ones; the shared expert stays apart.
_EP_SHAPES = frozenset({(5120, 96, 6)})
_EP_GLOBAL_EXPERTS = 384


def _falls_back(self, runner_input, quant_info, hooks) -> bool:
    import torch
    from sglang.srt.layers.moe.moe_runner.aiter import AiterQuantType

    hidden = runner_input.hidden_states
    w1 = quant_info.w13_weight
    shape = (
        (hidden.shape[-1], w1.shape[0], runner_input.topk_ids.shape[-1])
        if hidden.dim() == 2 and w1.dim() == 3 and runner_input.topk_ids.dim() == 2
        else None
    )
    mask = quant_info.expert_mask
    if mask is None:
        if shape not in _SHAPES:
            return True
    elif (
        shape not in _EP_SHAPES
        or mask.dtype != torch.int32
        or mask.dim() != 1
        or mask.numel() != _EP_GLOBAL_EXPERTS
    ):
        return True
    return (
        hooks is not None
        or self.config.no_combine
        or self.config.activation != "silu"
        or runner_input.quant_type != AiterQuantType.PER_1X32
        or not quant_info.fp8_activations
        or not (quant_info.swiglu_limit > 0)
        or not _interleaved(self.config)
        # the call's own tensors: a plain rank-local call, bf16 rows aiter quantizes itself
        or hidden.dtype != torch.bfloat16
        or hidden.shape[0] == 0
        or quant_info.b13 is not None
        or quant_info.b2 is not None
        or quant_info.a13_scale is not None
        or quant_info.a2_scale is not None
        or quant_info.hidden_pad
        or quant_info.fused_moe_kwargs
        or runner_input.a1_scale is not None
        or runner_input.num_local_tokens is not None
        or runner_input.output is not None
        or runner_input.output_dtype is not None
        or quant_info.w13_scale is None
        or quant_info.w2_scale is None
    )


@sglang_route("sglang.srt.layers.moe.moe_runner.aiter.AiterRunnerCore.run", versions=("0.5.23", "1.0.0"))
def _aiter_runner_run(self, runner_input, quant_info, running_state, hooks=None):
    """DeepSeek-V4.1's MoE experts as one ``fused_moe`` op call, rank-local or under expert
    parallelism, and GLM-5.3-Flash's as one ``fp8_moe_experts_ep`` call (``fp8_moe_experts_ep_shared``
    with a shared expert's shard its block offers), returned as an ``AiterRunnerOutput``; every
    other call of sglang's aiter runner stays on sglang."""
    from sglang.srt.layers.moe.moe_runner.aiter import AiterRunnerOutput

    if _aside.get() or _deterministic():
        return FallbackReason.OUT_OF_CONTRACT
    offer = None
    if not _falls_back(self, runner_input, quant_info, hooks):
        op, arguments = (
            fused_moe,
            {
                "hidden_states": runner_input.hidden_states,
                "w1": quant_info.w13_weight,
                "w2": quant_info.w2_weight,
                "topk_weights": runner_input.topk_weights,
                "topk_ids": runner_input.topk_ids,
                "activation": "silu",
                "quant_type": "per_1x32",
                "doweight_stage1": quant_info.doweight_stage1,
                "w1_scale": quant_info.w13_scale,
                "w2_scale": quant_info.w2_scale,
                "swiglu_limit": quant_info.swiglu_limit,
                "gate_mode": "interleave",
            },
        )
        if quant_info.expert_mask is not None:
            arguments["expert_mask"] = quant_info.expert_mask
    else:
        op = moe_fp8_experts.fp8_moe_experts_ep
        arguments = moe_fp8_experts.aiter_runner_arguments(self, runner_input, quant_info, hooks)
        if arguments is None:
            return FallbackReason.OUT_OF_CONTRACT
        offered = moe_fp8_experts.shared_expert_arguments(arguments)
        if offered is not None:
            with_shard = moe_fp8_experts.fp8_moe_experts_ep_shared
            # a shard the op does not add stays the block's to add: the experts go alone
            if with_shard.fallback_reason(**offered[1]) is None:
                offer, (op, arguments) = offered[0], (with_shard, offered[1])
    reason = op.fallback_reason(**arguments)
    if reason is not None:
        return reason
    # first, so that no failure below leaves it registered for aiter's next call
    _drop_presort()
    out = op(**arguments)
    if isinstance(out, FallbackReason):
        return out
    if offer is not None:
        offer.taken = True
    return AiterRunnerOutput(hidden_states=out)
