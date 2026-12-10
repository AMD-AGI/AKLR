# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM runs: its TP group's all-reduce (``GroupCoordinator.all_reduce``), on the deployment's communicators: RCCL
past aiter's custom all-reduce's size, aiter's below it. The codec is the op's: vLLM's all-reduce is bf16 whatever it
is. vLLM's TP group is set up over the caller's process group on the first call."""

from aklr.core.contract.baseline import DistOpBaseline
from aklr.plugins.vllm.models.kimi_k3.latent_moe.baseline import _captures_in_vllm_graph_capture, _vllm_tp

__all__ = ["KimiK3AllReduceBaseline"]


class KimiK3AllReduceBaseline(DistOpBaseline):
    """vLLM's all-reduce needs no setup of its own: vLLM's TP group is set up at the first call (``_vllm_tp``)."""

    def profile(self, fn):
        """DistOpBaseline's, its graphs captured as vLLM captures them (``_captures_in_vllm_graph_capture``): aiter's
        custom all-reduce registers a graph's buffers as that context ends."""
        with _captures_in_vllm_graph_capture():
            return super().profile(fn)

    def baseline(self, *, inp, tp_size=8, codec="bf16", out=None):
        """vLLM's out [n_tokens, hidden_size], the same on every rank."""
        all_reduce, _ = _vllm_tp(tp_size, inp.device)
        result = all_reduce(inp)
        return {"out": result if out is None else out.copy_(result)}
