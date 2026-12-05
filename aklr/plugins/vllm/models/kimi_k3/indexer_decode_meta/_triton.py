###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright contributors to the vLLM project
#
# Adapted from vLLM (https://github.com/vllm-project/vllm)
# Source: vllm/v1/attention/backends/mla/indexer.py (PrepareUniformDecodeKernel) in vLLM's Kimi-K3.1-Pro image
# (vllm/vllm-openai-rocm:kimi-k31-020490a, vllm 0.0.0+kk31.020490a; not in a vLLM release)
# Modified by Advanced Micro Devices, Inc. for the AKLR project.
# Modified for aklr/plugins/vllm/models/kimi_k3/indexer_decode_meta: the kernel as it is, with a plain launcher in
# place of vLLM's warm-up wrapper (VllmTritonJitKernel) and the same statement in torch for a CPU call
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of AKLR (see LICENSE).
###############################################################################

"""vLLM's uniform decode preparation of the DSA indexer, for the baseline to run without vLLM."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

__all__ = ["prepare_uniform_decode"]

_BLOCK_SIZE = 1024


@triton.jit
def _prepare_uniform_decode_kernel(
    seq_lens_ptr,
    decode_seq_lens_ptr,
    block_table_ptr,
    block_table_stride,
    expanded_block_table_ptr,
    expanded_bt_stride,
    decode_lens_ptr,
    max_decode_len,
    BLOCK_SIZE: tl.constexpr,
):
    idx = tl.program_id(0)
    req_id = idx // max_decode_len
    local_idx = idx % max_decode_len

    # Compute number of KVs attended to by this token. Padding requests have
    # seq_len == 0, which would otherwise make the first token of each padded
    # request negative (e.g. next_n=2 gives 0-2+0+1 = -1). Downstream kernels
    # read these as uint32, turning -1 into ~4e9.
    seq_len = tl.load(seq_lens_ptr + req_id)
    per_token_seq_len = tl.maximum(seq_len - max_decode_len + local_idx + 1, 0)
    tl.store(decode_seq_lens_ptr + idx, per_token_seq_len)

    # Copy block table row.
    src = block_table_ptr + req_id * block_table_stride
    dst = expanded_block_table_ptr + idx * expanded_bt_stride
    for i in tl.range(0, expanded_bt_stride, BLOCK_SIZE):
        off = i + tl.arange(0, BLOCK_SIZE)
        mask = off < expanded_bt_stride
        src_block = tl.load(src + off, mask=mask)
        tl.store(dst + off, src_block, mask=mask)

    # All reqs now have decode_len = 1.
    tl.store(decode_lens_ptr + idx, 1)


def prepare_uniform_decode(
    seq_lens: torch.Tensor,
    decode_seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    expanded_block_table: torch.Tensor,
    decode_lens: torch.Tensor,
    num_decode_tokens: int,
    max_decode_len: int,
) -> None:
    """Each token of a step of uniform requests: its context length, its request's block-table row and a decode
    length of 1. One Triton launch on the device; the same in torch on the CPU, where vLLM has none."""
    if not seq_lens.is_cuda:
        token = torch.arange(num_decode_tokens)
        request = token // max_decode_len
        lens = seq_lens[request] - max_decode_len + token % max_decode_len + 1
        decode_seq_lens[:num_decode_tokens] = lens.clamp(min=0)
        expanded_block_table[:num_decode_tokens] = block_table[request]
        decode_lens[:num_decode_tokens] = 1
        return
    _prepare_uniform_decode_kernel[(num_decode_tokens,)](
        seq_lens,
        decode_seq_lens,
        block_table,
        block_table.stride(0),
        expanded_block_table,
        expanded_block_table.stride(0),
        decode_lens,
        max_decode_len,
        BLOCK_SIZE=_BLOCK_SIZE,
    )
