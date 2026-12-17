# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM runs on ROCm for the same rows, with its own kernel: its rejection sampler's greedy
statistics, a largest logit and its token for every 8192 columns of a draft row
(``_compute_local_logits_stats_kernel``). vLLM runs it on every rank over the whole vocabulary,
after gathering it; here on the call's columns alone. The reduction of the blocks is inside its
rejection kernel, which the route still runs: the baseline keeps no best."""

import functools

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = ["ErgoVerifyBestBaseline"]

# vLLM's VOCAB_BLOCK_SIZE of rejection_sample
_BLOCK = 8192


@functools.cache
def _rows(n_rows, n_blocks, device):
    """The kernel's other operands for n_rows draft rows of one greedy request: no row is a bonus
    row (each next row's local position is not 0), the request's temperature is 0, and the sums
    a sampled row would write."""
    local_pos = torch.ones(n_rows + 1, dtype=torch.int32, device=device)
    idx_mapping = torch.zeros(n_rows, dtype=torch.int32, device=device)
    temperature = torch.zeros(1, dtype=torch.float32, device=device)
    sums = torch.empty((3, n_rows, n_blocks), dtype=torch.float32, device=device)
    return local_pos, idx_mapping, temperature, sums


class ErgoVerifyBestBaseline(OpBaseline):
    def baseline(self, *, logits, first_token=0, best=None):
        """vLLM's per-block greedy statistics of these rows on these columns."""
        from vllm.triton_utils import triton
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import _compute_local_logits_stats_kernel

        n_rows, n_cols = logits.shape
        n_blocks = triton.cdiv(n_cols, _BLOCK)
        local_pos, idx_mapping, temperature, sums = _rows(n_rows, n_blocks, logits.device)
        local_argmax = torch.empty((n_rows, n_blocks), dtype=torch.int64, device=logits.device)
        local_max = torch.empty((n_rows, n_blocks), dtype=torch.float32, device=logits.device)
        _compute_local_logits_stats_kernel[(n_rows, n_blocks)](
            local_argmax,
            local_argmax.stride(0),
            local_max,
            local_max.stride(0),
            sums[0],
            sums.stride(1),
            sums[1],
            sums.stride(1),
            sums[2],
            sums.stride(1),
            logits,
            logits.stride(0),
            None,
            0,
            0,
            n_cols,
            None,
            idx_mapping,
            local_pos,
            temperature,
            n_cols,
            n_rows + 1,
            BLOCK_SIZE=_BLOCK,
            HAS_DRAFT_LOGITS=False,
            draft_temp_ptr=temperature,
        )
        return {}
