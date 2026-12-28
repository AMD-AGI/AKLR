# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from contextlib import ExitStack
from types import SimpleNamespace

import torch

from aklr.core.operator import Baseline

# the setting of the servers the operators are defined for, which vLLM reads from the environment
SETTINGS = {"VLLM_ROCM_USE_AITER": "1"}


class MuseSparkExpertsBaseline(Baseline):
    """vLLM's fused_rmsnorm_expand and the apply of its MuseSparkAiterExperts, as a step runs them where its
    experts take a row a route: aiter's fused_moe, with zeros for the routes to experts of other GPUs.
    """

    def run(
        self,
        hidden_states: torch.Tensor,
        norm_weight: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_mask: torch.Tensor,
        w1: torch.Tensor,
        w1_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
        eps: float,
        gain_center: float,
    ) -> torch.Tensor:
        # on use: AKLR also loads without vLLM
        from vllm.models.muse_spark.amd.ops.fused_norm_expand import fused_rmsnorm_expand

        rows = fused_rmsnorm_expand(hidden_states, norm_weight, eps, gain_center, False, topk_ids.shape[1])
        return _vllm_experts(rows, topk_ids, expert_mask, w1, w1_scale, w2, w2_scale)


class MuseSparkOwnedExpertsMxfp4Baseline(Baseline):
    """The apply of vLLM's MuseSparkAiterExperts on rows attached as its Ulysses step attaches them: aiter's
    stages on the routes themselves where it has them for the call, else a copy of each row a route.
    """

    def run(
        self,
        a1: torch.Tensor,
        a1_scale: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_mask: torch.Tensor,
        w1: torch.Tensor,
        w1_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
    ) -> torch.Tensor:
        # on use: AKLR also loads without vLLM
        from vllm.models.muse_spark.amd.ulysses_sp import attach_prequant

        # as _gather_mxfp4's placeholder: its values are not read
        rows = torch.empty((a1.shape[0], 2 * a1.shape[1]), dtype=torch.bfloat16)
        attach_prequant(rows, a1, a1_scale)
        return _vllm_experts(rows, topk_ids, expert_mask, w1, w1_scale, w2, w2_scale)


def _vllm_experts(
    rows: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_mask: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
) -> torch.Tensor:
    """The apply of vLLM's MuseSparkAiterExperts on rows, and the buffer it leaves for the finalize."""
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.models.muse_spark.amd.muse_moe_runner import MuseSparkAiterExperts
    from vllm.utils.system_utils import set_env_var

    # Its constructor takes a server's config: these are the fields apply reads, as a Muse Spark server of
    # MXFP4 experts has them.
    experts = MuseSparkAiterExperts.__new__(MuseSparkAiterExperts)
    experts.quant_config = SimpleNamespace(
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        a1_scale=None,
        a2_scale=None,
        use_mxfp4_w4a4=True,
        use_mxfp4_w4a16=False,
    )
    inner = w1.shape[1] // 2
    experts.moe_config = SimpleNamespace(
        hidden_dim_unpadded=rows.shape[1],
        intermediate_size_per_partition=inner,
        intermediate_size_per_partition_unpadded=inner,
        intermediate_pad=None,
        tp_size=1,
        swiglu_limit=None,
        activation_situ_beta=None,
        activation_situ_linear_beta=None,
    )
    # vLLM caches what it reads: restore the environment, then refresh the cache
    with ExitStack() as stack:
        stack.callback(rocm_aiter_ops.refresh_env_variables)
        for name, value in SETTINGS.items():
            stack.enter_context(set_env_var(name, value))
        rocm_aiter_ops.refresh_env_variables()
        experts.apply(
            output=torch.empty((*topk_ids.shape, rows.shape[1]), dtype=torch.bfloat16, device="meta"),
            hidden_states=rows,
            w1=w1,
            w2=w2,
            topk_weights=None,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=expert_mask.shape[0] - 1,
            expert_map=expert_mask,
            a1q_scale=None,
            a2_scale=None,
            workspace13=None,
            workspace2=None,
            expert_tokens_meta=None,
            apply_router_weight_on_input=False,
        )
    return experts._take_route_output()
