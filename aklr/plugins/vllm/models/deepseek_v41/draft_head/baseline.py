# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM 0.35.0 runs on ROCm for the same work in a served step, with its own functions: the speculator's
``head_hidden[sample_indices]``, the draft's final RMSNorm as vLLM's IR op dispatches it under the recipe's
VLLM_ROCM_USE_AITER (aiter's ``rms_norm``), then the LM head's bf16 GEMM, as aiter's tuned GEMM (``tgemm.mm``) at
every row count the op serves: vLLM's ``rocm_unquantized_gemm`` reaches it there directly (1 < rows <= 5 past the
skinny guard on a 331 MB head shard, 6 to 9 rows) or through its skinny kernels, which AKLR's routes hand to aiter's
GEMM (``plugins/vllm/layers/utils``). The norm's weight is in the op's head rows: here the norm runs with a weight of
ones (the same launch) and the GEMM on those rows dequantized once at their scales and kept, keyed by the tensor.
Rows on the CPU run torch's float32 steps, for the CPU tests only."""

import torch
import torch.nn.functional as F

from aklr.core.contract.baseline import OpBaseline

__all__ = ["DraftHeadBaseline"]

_CHUNK = 16384  # rows dequantized at a time


class DraftHeadBaseline(OpBaseline):
    def __init__(self):
        self._held = {}

    def baseline(self, *, hidden, rows, weight, scale, eps=1e-6, logits=None):
        key = (weight.data_ptr(), tuple(weight.shape))
        held = self._held.get(key)
        if held is None:
            self._held.clear()
            head = torch.empty(weight.shape, dtype=torch.bfloat16, device=weight.device)
            for start in range(0, weight.shape[0], _CHUNK):
                end = start + _CHUNK
                head[start:end] = (weight[start:end].float() * scale[start:end, None]).to(torch.bfloat16)
            ones = torch.ones(weight.shape[1], dtype=torch.bfloat16, device=weight.device)
            held = self._held[key] = (head, ones)
        head, ones = held
        x = hidden[rows]
        if not x.is_cuda:
            x = x.float()
            normed = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)).bfloat16()
            return {"logits": F.linear(normed.float(), head.float()).bfloat16()}
        try:
            from aiter import rms_norm
            from aiter.tuned_gemm import tgemm
        except ImportError as e:
            raise NotImplementedError("the draft head's served chain needs aiter") from e
        return {"logits": tgemm.mm(rms_norm(x, ones, eps), head, None)}
