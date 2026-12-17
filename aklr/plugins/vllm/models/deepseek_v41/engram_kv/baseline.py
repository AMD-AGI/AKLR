# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM 0.35.0 runs for the two layers' projections in a decode step, with its own functions: each layer's
``Engram.embed`` (the TP all-gather of the staged rows along the hash columns, on vLLM's TP group as the deployment
sets it up) and its ``wkv`` (``rocm_mxfp8_block32_gemm_quant`` on the rank's shard, the activation quant fused at
tiny M). vLLM's output is the rank's slice of each key and of the value: it gathers nothing more until the layer's
gate, whose exchange is not timed here, so the baseline does less than the op."""

import torch

from aklr.plugins.vllm.models.muse_spark.tp_baseline import VllmTpBaseline, vllm_tp

__all__ = ["EngramKvBaseline"]


class EngramKvBaseline(VllmTpBaseline):
    def baseline(self, *, rows0, rows1, wkv0, wkv0_scale, wkv1, wkv1_scale, tp_size=4, kv=None):
        """Each layer's shard of vLLM's wkv output."""
        vllm_tp(tp_size, rows0.device, "deepseek_v41_engram_kv's baseline")
        try:
            from vllm.distributed import tensor_model_parallel_all_gather
            from vllm.model_executor.kernels.linear.mxfp8.rocm_block32_gemm import (
                rocm_mxfp8_block32_gemm_quant,
            )
        except ImportError as e:
            raise NotImplementedError("vLLM's MXFP8 block-scaled GEMM needs vLLM on ROCm") from e
        outs = []
        for rows, weight, scale in ((rows0, wkv0, wkv0_scale), (rows1, wkv1, wkv1_scale)):
            x = tensor_model_parallel_all_gather(rows, dim=1).flatten(-2)
            outs.append(rocm_mxfp8_block32_gemm_quant(x, weight, scale, torch.bfloat16, None))
        return outs
