# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM's Kimi-K3.1 image runs (``akr_dsa.gather_merge``): amd_kernels' one-launch score gather and merge
(``collectives.topk_gather_merge_common``), its communicator made collectively over a gloo group of every rank at
setup, where amd_kernels serves the call; else vLLM's stock pair, the score all-gather and ``merge_dcp_scores``."""

import torch
import torch.distributed as dist

from aklr.core.contract.baseline import DistOpBaseline

__all__ = ["KimiK3DcpTopkMergeBaseline"]


class KimiK3DcpTopkMergeBaseline(DistOpBaseline):
    def __init__(self) -> None:
        # amd_kernels' communicator by top-k, made at setup (a collective), None where amd_kernels is not there
        self._comms: dict[int, object] = {}

    def setup(self) -> None:
        """amd_kernels' communicator over a gloo group of the default group's ranks, as vLLM makes it at its first DSA
        layer (``akr_dsa.init_comms``), warmed before any capture; nothing where amd_kernels is not importable."""
        self._comms = {}
        try:
            from amd_kernels.collectives import topk_gather_merge_common as gm
        except ImportError:
            return
        if not dist.is_initialized() or not gm.available():
            return
        group = dist.new_group(backend="gloo")
        device = torch.device("cuda", torch.cuda.current_device())
        rank = dist.get_rank()
        if gm.topk_gather_merge_comm_unsupported_reason(rank, group, device, topk=2048) is None:
            comm = gm.topk_gather_merge_comm(rank, group, device, topk=2048)
            comm.warmup()
            self._comms[2048] = comm

    def teardown(self) -> None:
        for comm in self._comms.values():
            comm.close()
        self._comms = {}

    def baseline(self, *, scores, local_idx, block_table, page_size=1152, block_stride=64, dcp_size=8, slots=None,
                 indptr=None):  # fmt: skip
        rows, topk = scores.shape
        slots = torch.empty(rows, topk, dtype=torch.int32, device=scores.device) if slots is None else slots
        indptr = torch.empty(rows + 1, dtype=torch.int32, device=scores.device) if indptr is None else indptr
        comm = self._comms.get(topk)
        if comm is not None:
            from amd_kernels.collectives.topk_gather_merge_common import topk_gather_merge_unsupported_reason

            args = (scores, local_idx, block_table, slots.view(-1), indptr, page_size, block_stride)
            if topk_gather_merge_unsupported_reason(comm, *args) is None:
                comm(*args)
                return {"slots": slots, "indptr": indptr}
        return self._stock(scores, local_idx, block_table, page_size, block_stride, dcp_size, slots, indptr)

    @staticmethod
    def _stock(scores, local_idx, block_table, page_size, block_stride, dcp_size, slots, indptr):
        """vLLM's stock pair: every rank's scores gathered side by side, then ``merge_dcp_scores``."""
        try:
            from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import merge_dcp_scores
        except ImportError as e:
            raise NotImplementedError("the DCP top-k merge's baseline needs amd_kernels or vLLM") from e
        if dcp_size == 1:
            gathered = scores.contiguous()
        else:
            parts = [torch.empty_like(scores) for _ in range(dcp_size)]
            dist.all_gather(parts, scores.contiguous())
            gathered = torch.cat(parts, dim=1)
        rank = dist.get_rank() if dist.is_initialized() else 0
        packed, pointer = merge_dcp_scores(
            gathered, local_idx, block_table, rank, dcp_size, page_size, block_stride
        )
        slots.view(-1)[: packed.numel()].copy_(packed)
        indptr.copy_(pointer)
        return {"slots": slots, "indptr": indptr}
