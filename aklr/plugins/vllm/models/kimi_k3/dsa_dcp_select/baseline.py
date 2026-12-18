# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM 0.35 runs for the selection (``rocm_aiter_mla_sparse.merge_dcp_scores`` up to its CSR packing): aiter's
decode top-k of each row (``rocm_aiter_ops.indexer_top_k_decode``, its values only read) and vLLM's Triton
``_select_owned_slots``."""

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = ["KimiK3DsaDcpSelectBaseline"]

# the row widths aiter's top-k reads, by (device, width): made once, as vLLM keeps them
_WIDTHS: dict = {}


class KimiK3DsaDcpSelectBaseline(OpBaseline):
    def baseline(
        self,
        *,
        scores,
        local_indices,
        page_table,
        rank,
        block_stride_rows,
        page_size,
        staging=None,
        counts=None,
    ):
        try:
            from vllm._aiter_ops import rocm_aiter_ops
            from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import _select_owned_slots
        except ImportError as e:
            raise NotImplementedError("vLLM's DCP selection needs vLLM 0.35's ROCm sparse MLA backend") from e
        rows, topk = local_indices.shape
        scores = scores.reshape(rows, -1)
        width = scores.shape[1]
        ends = _WIDTHS.get((scores.device, width))
        if ends is None or ends.numel() < rows:
            ends = _WIDTHS[scores.device, width] = torch.full(
                (max(rows, 1024),), width, dtype=torch.int32, device=scores.device
            )
        top = torch.empty(local_indices.shape, dtype=torch.float32, device=scores.device)
        rocm_aiter_ops.indexer_top_k_decode(
            scores, 1, ends, torch.empty_like(local_indices), topk, values=top
        )
        staging = torch.empty_like(local_indices) if staging is None else staging
        counts = torch.empty(rows, dtype=torch.int32, device=scores.device) if counts is None else counts
        _select_owned_slots[(rows,)](
            scores, top, local_indices, page_table, staging, counts, rank, scores.stride(0), top.stride(0),
            local_indices.stride(0), page_table.stride(0), topk, page_size, block_stride_rows, num_warps=8,
        )  # fmt: skip
        return {"staging": staging, "counts": counts}
