# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from typing import Any

import torch

from aklr.core.operator import Baseline


class KimiK3DSADCPSelectBaseline(Baseline):
    """What vLLM's merge_dcp_scores runs before it packs the rows."""

    def run(
        self,
        scores: torch.Tensor,
        local_indices: torch.Tensor,
        page_table: torch.Tensor,
        rank: int,
        page_size: int,
        block_stride_rows: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with _aiter_on():
            # on use: AKLR also loads without vLLM
            from vllm._aiter_ops import rocm_aiter_ops
            from vllm.v1.attention.backends.mla import rocm_aiter_mla_sparse as sparse

            rows, topk = local_indices.shape
            flat = scores.flatten(1)
            top = torch.empty_like(local_indices, dtype=torch.float32)
            ends = self._row_ends(rows, flat.shape[1], scores.device)
            rocm_aiter_ops.indexer_top_k_decode(
                flat, 1, ends, torch.empty_like(local_indices), topk, values=top
            )
            staging = torch.empty_like(local_indices)
            counts = torch.empty(rows, dtype=torch.int32, device=scores.device)
            sparse._select_owned_slots[(rows,)](
                flat,
                top,
                local_indices,
                page_table,
                staging,
                counts,
                rank,
                flat.stride(0),
                top.stride(0),
                local_indices.stride(0),
                page_table.stride(0),
                topk,
                page_size,
                block_stride_rows,
                num_warps=8,
            )
            return staging, counts

    def _row_ends(self, rows: int, width: int, device: torch.device) -> torch.Tensor:
        """Every row's width, made once, as vLLM's _score_widths are."""
        ends: dict[tuple[int, int], torch.Tensor] = self.__dict__.setdefault("_ends", {})
        if (rows, width) not in ends:
            ends[rows, width] = torch.full((rows,), width, dtype=torch.int32, device=device)
        return ends[rows, width]

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """Scores chosen from, in billions a second."""
        return {"Gscores/s": inputs["scores"].numel() / ms / 1e6}


@contextmanager
def _aiter_on() -> Iterator[None]:
    """AITER on in vLLM, as in the servers the operators are for; the environment is put back after."""
    # on use: AKLR also loads without vLLM
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.utils.system_utils import set_env_var

    # vLLM caches what it reads: restore the environment, then refresh the cache
    with ExitStack() as stack:
        stack.callback(rocm_aiter_ops.refresh_env_variables)
        stack.enter_context(set_env_var("VLLM_ROCM_USE_AITER", "1"))
        rocm_aiter_ops.refresh_env_variables()
        yield
