# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM runs: its context-parallel decode indexer's two statements on the indexer's decode branch, the push
(``IndexCP.score_push``, its buffers mapped by every rank of vLLM's TP group) and then the top-k on the rank's own
head. vLLM's TP group is set up over the caller's process group on the first call; the push's buffers are made the
first time a score width is called, as vLLM makes them once for its longest context."""

import functools

from aklr.plugins.vllm.models.minimax_m3.tp_store import vllm_tp
from aklr.plugins.vllm.models.muse_spark.tp_baseline import VllmTpBaseline

__all__ = ["M3Nvfp4IndexTopkDecodeCpBaseline"]

_WHAT = "vLLM's context-parallel decode indexer"
_QUERY_LEN = 8  # DSpark's 7 drafts and the verified token


@functools.cache
def _index_cp(device, width):
    """vLLM's IndexCP on vLLM's TP group for scores ``width`` wide (collective: every rank, the same widths in the
    same order)."""
    from vllm.distributed import get_tp_group
    from vllm.models.minimax_m3.amd.ops.index_cp.host import IndexCP
    from vllm.models.minimax_m3.amd.ops.nvfp4_index_decode.kernel_cp_push import MAX_ROWS

    tp = get_tp_group()
    return IndexCP(tp.rank_in_group, tp.cpu_group, device, MAX_ROWS, width)


class M3Nvfp4IndexTopkDecodeCpBaseline(VllmTpBaseline):
    def baseline(
        self,
        *,
        q,
        index_cache,
        block_table,
        seq_lens,
        init_blocks=0,
        local_blocks=1,
        max_seq_len=0,
        tp_size=4,
        topk_idx=None,
    ):
        """vLLM's code for the stretch, copied from MiniMaxM3IndexerRocmNvfp4Impl.forward's context-parallel
        branch: the push into the rank's receive buffer, a score width wide as the forward gives it, then the top
        16 of the rank's head. Nothing reimplemented, nothing added; without vLLM's MiniMax-M3 this raises
        NotImplementedError."""
        import torch

        try:
            from vllm.models.minimax_m3.amd.indexer_msa import _score_width
            from vllm.models.minimax_m3.amd.ops.index_topk_decode.host import (
                minimax_m3_index_topk_decode_indices,
            )
        except ImportError as e:
            raise NotImplementedError(f"{_WHAT} needs vLLM's MiniMax-M3") from e
        vllm_tp(tp_size, q.device, _WHAT)
        max_seq_len = max_seq_len or int(seq_lens.max())
        width = _score_width(max_seq_len, 128)
        score = _index_cp(q.device, width).score_push(
            q, index_cache, block_table, seq_lens, init_blocks, local_blocks, width, query_len=_QUERY_LEN
        )
        if topk_idx is None:
            topk_idx = torch.empty((1, q.shape[0], 16), dtype=torch.int32, device=q.device)
        minimax_m3_index_topk_decode_indices(
            score, topk_idx, seq_lens, max_seq_len=max_seq_len, query_len=_QUERY_LEN
        )
        return {"topk_idx": topk_idx}
