# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 0.5.23 runs on aiter on gfx950 for the experts of a block-fp8 MoE with a clamped
SwiGLU under expert parallelism (GLM-5.3-Flash): AiterRunnerCore.run's fused_moe call, with the
expert mask sglang's dispatcher builds."""

import functools

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = ["Fp8MoeExpertsEpBaseline"]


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
