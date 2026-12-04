# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Route: DeepSeek-V4.1's MoE experts as one ``fused_moe`` call of AKLR's own.

``fused_moe@1.0`` is an op of the AITER provider, which AKLR serves through ``aiter.plugin``. The
AITER the DeepSeek-V4.1 recipes serve on (the SGLang image's) has no such plugin, so no call of
aiter's fused MoE reaches AKLR there, and the layer that weighs most in a decode step runs on
aiter alone. This route takes the call on SGLang's side instead: ``AiterRunnerCore.run`` hands its
expert weights, routing and tokens to the same op, and returns what it returns.

Only the plain DeepSeek-V4.1 call is taken: MXFP4 experts with gate and up rows interleaved, a
clamped SwiGLU, bf16 tokens aiter quantizes to MXFP8, no bias, no activation scale from a
dispatcher, and no output buffer of a peer's arena. Either every expert is on this rank, or, under
expert parallelism over four ranks with SGLang's standard dispatcher, the target's 96 of 384 routed
experts, which the call names by SGLang's expert mask and the op takes with it. SGLang fuses the
shared expert only without expert parallelism (``shared_experts_fusion_disable_reason`` of
``DeepseekV4ForCausalLM``), so each rank's call holds the routed experts alone, top 6 of the global
ids. MORI's EP fields (a dispatcher's activation scale, the rows it received), other
expert-parallel sizes, DSpark's draft experts under expert parallelism, SiTUv2 and gpt-oss's
separated gate stay on sglang.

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
``AKLR_DSV4_MOE_EXPERTS=0`` turns the route off.
"""

from __future__ import annotations

import contextlib
from contextvars import ContextVar

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.aiter.provider.fused_moe.api import fused_moe
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers import switch

__all__ = ["ENV_MOE_EXPERTS", "stand_aside"]

ENV_MOE_EXPERTS = "AKLR_DSV4_MOE_EXPERTS"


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


@sglang_route("sglang.srt.layers.moe.moe_runner.aiter.AiterRunnerCore.run", versions=("0.5.23",))
def _aiter_runner_run(self, runner_input, quant_info, running_state, hooks=None):
    """DeepSeek-V4.1's MoE experts as one ``fused_moe`` op call, rank-local or under expert
    parallelism, returned as an ``AiterRunnerOutput``; every other call of sglang's aiter runner stays
    on sglang."""
    from sglang.srt.layers.moe.moe_runner.aiter import AiterRunnerOutput

    if switch(ENV_MOE_EXPERTS, "0", "1") == "0" or _aside.get() or _deterministic():
        return FallbackReason.OUT_OF_CONTRACT
    if _falls_back(self, runner_input, quant_info, hooks):
        return FallbackReason.OUT_OF_CONTRACT
    arguments = {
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
    }
    if quant_info.expert_mask is not None:
        arguments["expert_mask"] = quant_info.expert_mask
    reason = fused_moe.fallback_reason(**arguments)
    if reason is not None:
        return reason
    # first, so that no failure below leaves it registered for aiter's next call
    _drop_presort()
    out = fused_moe(**arguments)
    if isinstance(out, FallbackReason):
        return out
    return AiterRunnerOutput(hidden_states=out)
