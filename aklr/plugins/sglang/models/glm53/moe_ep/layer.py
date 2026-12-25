# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The MoE of a GLM-5.3 decoder layer: AKLR's in the place of sglang's DeepseekV2MoE, in a server whose GPUs
each have requests and experts of their own (data-parallel attention, expert parallelism).
"""

import functools
from typing import Any

import torch
from aiter.ops.shuffle import shuffle_weight
from aiter.utility.fp4_utils import e8m0_shuffle
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import require_mlp_tp_gather
from sglang.srt.layers.moe import get_moe_a2a_backend
from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, check_cuda_graph_backend
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
from sglang.srt.models.deepseek_v2 import DeepseekV2MoE
from sglang.srt.runtime_context import get_disagg, get_parallel
from sglang.srt.utils import is_gfx95_supported

from aklr.core.logger import logger
from aklr.core.operator import DistOperator
from aklr.core.runtime import select
from aklr.plugins.sglang.models.glm53.moe.layer import routing_disable_reasons
from aklr.plugins.sglang.models.glm53.moe_ep.operator import Glm53MoEEpPrefill, Glm53MoEEpVerify
from aklr.plugins.sglang.models.glm53.moe_ep.window import PREFILL_BYTES, VERIFY_BYTES, open_windows

GPUS = 8  # of a machine


def take_over(moe: DeepseekV2MoE) -> None:
    """Makes a MoE that sglang has built AKLR's, unless the operators do not fit it. Its weights and settings
    stay as they are.
    """
    reasons = _disable_reasons(moe)
    if reasons:
        logger.info("the MoE of GLM-5.3 is sglang's: %s", "; ".join(reasons), once=True, rank=0)
        return
    moe.__class__ = AklrGlm53MoEEp
    _windows()  # now, before sglang gives the KV cache the memory that is left


class AklrGlm53MoEEp(DeepseekV2MoE):  # type: ignore[misc]  # sglang's class, not installed where lint runs
    """sglang's MoE whose forward_deepep is by AKLR's kernel for the call, which exchanges the rows and the
    results with the other GPUs itself, or by sglang's code if there is none.

    A kernel waits for the other GPUs' kernels, so all GPUs must take the same one. They do: whether a step
    runs in a CUDA graph, and the graph's number of rows, are the same on all of them, and in a prefill the
    choice does not hang on a GPU's own number of rows (Glm53MoEEpPrefill).
    """

    def forward_deepep(
        self,
        hidden_states: torch.Tensor,
        forward_batch: Any,
        input_ids_global: torch.Tensor | None = None,
    ) -> torch.Tensor:
        verify_windows, prefill_windows = _windows()
        operator: type[DistOperator]
        if get_is_capture_mode():
            operator, windows = Glm53MoEEpVerify, verify_windows
            num_tokens = forward_batch.num_token_non_padded
            if num_tokens is None:  # in the draft model's steps, where every row counts
                num_tokens = hidden_states.new_full((1,), len(hidden_states), dtype=torch.int32)
        else:
            operator, windows = Glm53MoEEpPrefill, prefill_windows
            num_tokens = torch.tensor(forward_batch.global_num_tokens_cpu, device="cpu")
        operands = (
            hidden_states,
            num_tokens,
            self.gate.weight,
            self.gate.e_score_correction_bias,
            *self._experts_held,
            self.top_k,
            self.routed_scaling_factor,
            windows,
            get_parallel().moe_ep_rank,
        )
        choice = select(operator, operands, {})
        if choice is None:
            return super().forward_deepep(hidden_states, forward_batch, input_ids_global)
        return choice.run(*operands)

    @functools.cached_property
    def _experts_held(self) -> tuple[torch.Tensor, ...]:
        """The weights and scales of this GPU's experts, then the shared expert's, shuffled as the others
        are.
        """
        experts, shared = self.experts, self.shared_experts
        return (
            experts.w13_weight,
            experts.w13_weight_scale,
            experts.w2_weight,
            experts.w2_weight_scale,
            shuffle_weight(shared.gate_up_proj.weight),
            e8m0_shuffle(shared.gate_up_proj.weight_scale),
            shuffle_weight(shared.down_proj.weight),
            e8m0_shuffle(shared.down_proj.weight_scale),
        )


@functools.cache
def _windows() -> tuple[torch.Tensor, torch.Tensor]:
    """The windows of verify and those of prefill, which all layers and the draft model share."""
    group = get_parallel().moe_ep_group.cpu_group
    return open_windows(VERIFY_BYTES, group), open_windows(PREFILL_BYTES, group)


def _disable_reasons(moe: DeepseekV2MoE) -> list[str]:
    """Why the operators do not fit a MoE as sglang built it in this server."""
    reasons = routing_disable_reasons(moe.config)
    parallel = get_parallel()
    sizes = torch.distributed.get_world_size(), parallel.attn_dp_size, parallel.moe_ep_size
    if sizes != (GPUS,) * 3 or parallel.nnodes != 1:
        reasons.append(f"it is not on {GPUS} GPUs of one machine, each with requests and experts of its own")
    if not get_moe_a2a_backend().is_mori():
        reasons.append("the GPUs do not exchange rows by MoRI")
    if not require_mlp_tp_gather():
        reasons.append("a GPU does not know the others' numbers of rows")
    if not check_cuda_graph_backend(Phase.PREFILL, Backend.DISABLED):
        reasons.append("prefills run in CUDA graphs")
    if get_disagg().disaggregation_mode != "null":
        reasons.append("prefill and decode are two servers")
    if not is_gfx95_supported():
        reasons.append("the GPU is not gfx950")
    if type(getattr(moe.experts, "scheme", None)).__name__ != "QuarkW4A4MXFp4MoE":
        reasons.append("the experts' weights are not Quark's MXFP4")
    if envs.SGLANG_ROCM_USE_AITER_FP4_ASM_GEMM.get():
        reasons.append("the shared expert's weights are held for aiter's assembly kernels")
    return reasons
