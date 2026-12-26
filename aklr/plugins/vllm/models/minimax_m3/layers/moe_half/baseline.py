# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from contextlib import ExitStack
from types import SimpleNamespace
from typing import Any

import torch

from aklr.core.operator import Baseline

# the setting of the servers the operator is defined for, which vLLM reads from the environment
SETTINGS = {"VLLM_ROCM_USE_AITER": "1"}


class MiniMaxM3MoEHalfBaseline(Baseline):
    """What vLLM's DecodeGlue.run runs between its launch and its all-reduce: the shared expert's two GEMMs
    and aiter's fused MoE on the sorted routes, beside each other on two streams up to 64 rows and one after
    the other past them, then their sum.
    """

    def run(
        self,
        hidden_states: torch.Tensor,
        x_q: torch.Tensor,
        x_scale: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        sorted_ids: torch.Tensor,
        sorted_weights: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        num_valid_ids: torch.Tensor,
        moe_buf: torch.Tensor,
        w1: torch.Tensor,
        w1_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
        shared_w1: torch.Tensor,
        shared_w1_scale: torch.Tensor,
        shared_w2: torch.Tensor,
        shared_w2_scale: torch.Tensor,
        swiglu_limit: float,
    ) -> torch.Tensor:
        # on use: AKLR also loads without vLLM
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.models.minimax_m3.amd.glue.aiter_moe import AiterMoe
        from vllm.models.minimax_m3.amd.glue.decode import SIDE_STREAM_MAX_ROWS
        from vllm.models.minimax_m3.amd.glue.shared import SharedWeights, shared_decode
        from vllm.utils.system_utils import set_env_var

        # vLLM caches what it reads: restore the environment, then refresh the cache
        with ExitStack() as stack:
            stack.callback(rocm_aiter_ops.refresh_env_variables)
            for name, value in SETTINGS.items():
                stack.enter_context(set_env_var(name, value))
            rocm_aiter_ops.refresh_env_variables()

            rows = hidden_states.shape[0]
            moe = AiterMoe(
                w1=w1,
                w2=w2,
                w1_scale=w1_scale,
                w2_scale=w2_scale,
                topk=topk_ids.shape[1],
                swiglu_limit=swiglu_limit,
            )
            moe._md, moe._tokens = _tuned_rows(w1.shape, w2.shape, topk_ids.shape[1], swiglu_limit)
            tuned, q_dtype_a = moe.metadata(rows, exact=True)
            shared = SharedWeights(
                gu=shared_w1, gu_s=shared_w1_scale, dn=shared_w2, dn_s=shared_w2_scale, dn_triton=False
            )
            # the fields shared_decode reads of the shared expert's module
            mlp = SimpleNamespace(
                swiglu_alpha=1.702, swiglu_beta=1.0, swiglu_limit=swiglu_limit, down_proj=None
            )
            entries = (sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, moe_buf, None, None)
            routed_call = (tuned, q_dtype_a, hidden_states, entries, topk_ids, topk_weights)
            if rows > SIDE_STREAM_MAX_ROWS:
                shared_out = shared_decode(shared, mlp, x_q, x_scale)
                return moe.run_sorted(*routed_call) + shared_out
            main, side = torch.cuda.current_stream(), _side_stream()
            fork, join = torch.cuda.Event(), torch.cuda.Event()
            fork.record(main)
            with torch.cuda.stream(side):
                fork.wait(side)
                shared_out = shared_decode(shared, mlp, x_q, x_scale)
                join.record(side)
            routed = moe.run_sorted(*routed_call)
            join.wait(main)
            return routed + shared_out

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """TFLOPS of the experts' projections, padding left out."""
        rows, routes = inputs["topk_ids"].shape
        gate_up, down = inputs["shared_w1"].numel(), inputs["shared_w2"].numel()
        return {"TFLOPS": 2 * rows * (routes + 1) * (gate_up + down) / ms / 1e9}


@functools.cache
def _tuned_rows(*layer: Any) -> tuple[dict[Any, Any], dict[Any, Any]]:
    """The caches an AiterMoe of the layer keeps of aiter's tuned table: a server makes one AiterMoe a
    layer.
    """
    return {}, {}


@functools.cache
def _side_stream() -> torch.cuda.Stream:
    return torch.cuda.Stream()
