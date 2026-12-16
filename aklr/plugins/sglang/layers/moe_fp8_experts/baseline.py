# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 0.5.23 runs on aiter on gfx950 for the experts of a block-fp8 MoE with a clamped
SwiGLU under expert parallelism (GLM-5.3-Flash): AiterRunnerCore.run's fused_moe call, with the
expert mask sglang's dispatcher builds; and, for the op that adds the shared expert's shard, what
sglang 1.0.0's DeepseekV2MoE.forward_normal runs around that call: DeepseekV2MLP on the same rows
and the add."""

import functools

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = ["Fp8MoeExpertsEpBaseline", "Fp8MoeExpertsEpSharedBaseline"]


def _check_aiter_path():
    """Raise unless sglang takes the aiter MoE path the baseline replays: it is chosen at import,
    from SGLANG_USE_AITER=1 on HIP."""
    from sglang.srt.layers.quantization import unquant

    if not unquant._use_aiter:
        raise RuntimeError("sglang's aiter path is off: SGLANG_USE_AITER=1 on HIP")


@functools.cache
def _expert_mask(device, n_global, first, n_held):
    """sglang's StandardDispatcher.expert_mask_gpu for an expert-parallel rank: 1 for the experts
    it holds, built once per rank as sglang builds it."""
    mask = torch.zeros(n_global, dtype=torch.int32, device=device)
    mask[first : first + n_held] = 1
    return mask


class Fp8MoeExpertsEpBaseline(OpBaseline):
    def baseline(
        self,
        *,
        hidden_states,
        topk_weights,
        topk_ids,
        w1,
        w1_scale,
        w2,
        w2_scale,
        swiglu_limit=10.0,
        expert_offset=0,
        ep_size=1,
        out_dtype=None,
        out=None,
    ):
        """AiterRunnerCore.run for Fp8MoEMethod's block-quant experts whose gate and up rows sglang
        holds apart and whose runner config has a swiglu_limit: fused_moe at per_128x128 (it
        quantizes the activations per 1 x 128) with gate_mode 'separated', the limit, sglang's
        sorting dispatch policy and its expert mask under expert parallelism, no padding. Not
        replayed: the small-batch sort patch sglang's runner installs into aiter (process-wide,
        so it would change other ops' baselines too)."""
        _check_aiter_path()
        from aiter import ActivationType, QuantType
        from aiter.fused_moe import fused_moe
        from aiter.ops.flydsl.moe_common import GateMode
        from sglang.srt.layers.moe.moe_runner.aiter import _MOE_SORTING_DISPATCH_POLICY

        n_held = w1.shape[0]
        mask = (
            None
            if ep_size == 1
            else _expert_mask(hidden_states.device, ep_size * n_held, expert_offset, n_held)
        )
        return {
            "out": fused_moe(
                hidden_states=hidden_states,
                w1=w1,
                w2=w2,
                topk_weight=topk_weights,
                topk_ids=topk_ids,
                quant_type=QuantType.per_128x128,
                activation=ActivationType.Silu,
                w1_scale=w1_scale,
                w2_scale=w2_scale,
                expert_mask=mask,
                doweight_stage1=False,
                hidden_pad=0,
                intermediate_pad=0,
                gate_mode=GateMode.SEPARATED.value,
                swiglu_limit=swiglu_limit,
                moe_sorting_dispatch_policy=_MOE_SORTING_DISPATCH_POLICY,
            )
        }


def _shared_expert(x, w1, w1_scale, w2, w2_scale, swiglu_limit):
    """DeepseekV2MLP.forward for a block-fp8 shared expert with a swiglu_limit on gfx950, its down
    projection not reduced over the ranks: the gate-up fp8 linear (aiter quantizes the rows per
    1 x 128), aiter's fused clamp, SiLU, multiply and fp8 quant, and the down fp8 linear on that
    fp8 input."""
    from aiter import dtypes
    from aiter.ops.triton.fusions.fused_clamp_act_mul import fused_clamp_act_mul
    from sglang.srt.layers.quantization import fp8_utils

    on_bpreshuffle = fp8_utils._use_aiter_bpreshuffle_gfx95
    gate_up = fp8_utils.aiter_w8a8_block_fp8_linear(x, w1, [128, 128], w1_scale)
    transposed = fp8_utils.emit_transposed_bpreshuffle_scale(
        gate_up.shape[0], on_bpreshuffle_gfx95=on_bpreshuffle
    )
    activated, scale = fused_clamp_act_mul(
        gate_up,
        swiglu_limit=swiglu_limit,
        activation="silu",
        dtype_quant=dtypes.fp8,
        transpose_scale=transposed,
    )
    if transposed:
        scale = fp8_utils.view_aiter_fused_rms_transposed_fp8_scale(scale)
    elif on_bpreshuffle:
        scale = fp8_utils.materialize_bpreshuffle_fp8_scale(scale)
    return fp8_utils.aiter_w8a8_block_fp8_linear(activated, w2, [128, 128], w2_scale, input_scale=scale)


class Fp8MoeExpertsEpSharedBaseline(OpBaseline):
    def baseline(
        self,
        *,
        hidden_states,
        topk_weights,
        topk_ids,
        w1,
        w1_scale,
        w2,
        w2_scale,
        shared_w1,
        shared_w1_scale,
        shared_w2,
        shared_w2_scale,
        swiglu_limit=10.0,
        expert_offset=0,
        ep_size=1,
        out_dtype=None,
        out=None,
    ):
        """forward_normal's launches from the shared expert to the add, the router and top-k apart:
        the shared expert's shard (_shared_expert), Fp8MoeExpertsEpBaseline's fused_moe, and the
        shard added to its output in place."""
        shared = _shared_expert(
            hidden_states, shared_w1, shared_w1_scale, shared_w2, shared_w2_scale, swiglu_limit
        )
        routed = Fp8MoeExpertsEpBaseline().baseline(
            hidden_states=hidden_states,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            w1=w1,
            w1_scale=w1_scale,
            w2=w2,
            w2_scale=w2_scale,
            swiglu_limit=swiglu_limit,
            expert_offset=expert_offset,
            ep_size=ep_size,
        )["out"]
        routed += shared
        return {"out": routed}
