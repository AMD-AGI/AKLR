###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright contributors to the vLLM project
#
# Adapted from vLLM (https://github.com/vllm-project/vllm)
# Source: vllm/v1/attention/backends/utils.py in vLLM's Kimi-K3.1-Pro image
# (vllm/vllm-openai-rocm:kimi-k31-020490a, vllm 0.0.0+kk31.020490a; not in a vLLM release)
# Modified by Advanced Micro Devices, Inc. for the AKLR project.
# Modified for aklr/plugins/vllm/models/kimi_k3/kda_spec_meta: the aligned block-table gather's kernel as it is
# (its comments shortened) and its launcher with the block size and the window's slots passed in (vLLM reads
# them from the KV cache spec), for the "align" cache mode only
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of AKLR (see LICENSE).
###############################################################################

"""vLLM's aligned block-table gather for a Mamba group's state indices, for the baseline to run without vLLM."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

__all__ = ["mamba_get_block_table_tensor"]


@triton.jit(do_not_specialize_on_alignment=["out_ptr", "block_table_ptr", "seq_lens_ptr"])
def _mamba_align_block_table_kernel(
    out_ptr,
    block_table_ptr,
    block_table_stride_0: tl.int64,
    block_table_stride_1,
    seq_lens_ptr,
    seq_lens_stride,
    block_size,
    n_out,
    BLOCK: tl.constexpr,
):
    """Gather the last ``n_out`` block-table entries of each request, one program per request."""
    req_idx = tl.program_id(0)
    seq_len = tl.load(seq_lens_ptr + req_idx * seq_lens_stride)
    # A zero-length request in a CUDA graph has an invalid block table; clamp to 0 so it reads a valid row.
    start = tl.maximum((seq_len - 1) // block_size, 0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_out
    vals = tl.load(
        block_table_ptr + req_idx * block_table_stride_0 + (start + offs) * block_table_stride_1,
        mask=mask,
        other=0,
    )
    # `out` is freshly allocated by the caller and therefore contiguous, so its row stride is exactly n_out.
    tl.store(out_ptr + req_idx * n_out + offs, vals, mask=mask)


def mamba_get_block_table_tensor(
    block_table: torch.Tensor, seq_lens: torch.Tensor, block_size: int, n_out: int
) -> torch.Tensor:
    """The ``n_out`` block-table entries of each request from the block of its last token on (vLLM's "align" Mamba
    cache mode): (#requests, n_out). One Triton launch on the device; plain torch on the CPU, as vLLM's."""
    num_reqs = block_table.shape[0]
    assert seq_lens.shape[0] == num_reqs, f"seq_lens has {seq_lens.shape[0]} rows, block_table has {num_reqs}"
    assert seq_lens.device == block_table.device, (
        f"seq_lens is on {seq_lens.device}, block_table on {block_table.device}"
    )
    if not block_table.is_cuda:
        start_indices = (seq_lens - 1) // block_size
        start_indices = start_indices.clamp(min=0)
        offsets = torch.arange(n_out, device=block_table.device, dtype=torch.int32)
        return torch.gather(block_table, 1, (start_indices.unsqueeze(1) + offsets).to(torch.int64))
    out = block_table.new_empty((num_reqs, n_out))
    if num_reqs == 0:
        return out
    _mamba_align_block_table_kernel[(num_reqs,)](
        out,
        block_table,
        block_table.stride(0),
        block_table.stride(1),
        seq_lens,
        seq_lens.stride(0),
        block_size,
        n_out,
        BLOCK=triton.next_power_of_2(n_out),
    )
    return out
