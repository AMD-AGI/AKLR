# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import copy
import functools
import math
import statistics
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from typing import Any, ClassVar

import torch
import torch.distributed as dist

from aklr.core.operator import Baseline, DistBaseline, Performance
from aklr.core.operator.baseline import MAX_ROTATED_COPIES, REPLAYS, ROTATING_BUFFER_MB, WARMUP_CALLS

BLOCK = 128  # tokens of a block
KEPT = 16  # blocks a row attends to


class MiniMaxM3Nvfp4IndexTopkBaseline(Baseline):
    """vLLM's NVFP4 block scores, then its top-k."""

    def run(
        self,
        index_q: torch.Tensor,
        index_cache: torch.Tensor,
        index_block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        query_len: int,
        init_blocks: int,
        local_blocks: int,
    ) -> torch.Tensor:
        return _index_topk(
            index_q, index_cache, index_block_table, seq_lens, query_len, init_blocks, local_blocks
        )

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s of the index's keys read."""
        return {"GB/s": _index_bytes(inputs["seq_lens"]) / ms / 1e6}


class MiniMaxM3Nvfp4IndexTopkCpBaseline(DistBaseline):
    """vLLM's NVFP4 block scores shared among the ranks, then its top-k."""

    group: ClassVar[Any] = None  # vLLM's GroupCoordinator of the ranks

    @classmethod
    def setup(cls) -> None:
        with _aiter_on():
            # on use: AKLR also loads without vLLM
            from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
            from vllm.distributed import parallel_state

            ranks = dist.get_world_size()
            config = VllmConfig(parallel_config=ParallelConfig(tensor_parallel_size=ranks))
            with torch.device("cpu"), set_current_vllm_config(config):
                parallel_state.init_distributed_environment(
                    ranks, dist.get_rank(), local_rank=torch.cuda.current_device()
                )
                parallel_state.initialize_model_parallel(ranks)
            cls.group = parallel_state.get_tp_group()
        from vllm.models.minimax_m3.amd.indexer_msa import _score_width
        from vllm.models.minimax_m3.amd.ops.index_cp import host

        # the longest context the workloads' block tables have room for
        host.init(torch.device("cuda", torch.cuda.current_device()), _score_width(8192 * BLOCK, BLOCK))

    @classmethod
    def teardown(cls) -> None:
        from vllm.distributed import parallel_state
        from vllm.models.minimax_m3.amd.ops.index_cp import host

        host._CP = None  # vLLM has no function that ends it
        parallel_state.destroy_model_parallel()
        # what destroy_distributed_environment does, but torch.distributed's own group is kept
        parallel_state._WORLD.destroy()
        parallel_state._WORLD = None
        parallel_state._NODE_COUNT = None
        cls.group = None

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As DistBaseline's, but captured inside the TP group's graph_capture, as a server captures."""
        # vLLM's all-reduce registers a graph's buffers in graph_capture; a graph captured outside faults.
        # Every copy is run once before, so that what vLLM derives from a weight at loading is not captured.
        from vllm.distributed.parallel_state import GraphCaptureContext

        size = sum(v.nbytes for v in inputs.values() if isinstance(v, torch.Tensor))
        count = min(math.ceil(ROTATING_BUFFER_MB * 2**20 / size), MAX_ROTATED_COPIES)
        copies = [copy.deepcopy(inputs) for _ in range(count)]
        stream = _capture_stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for i in range(max(WARMUP_CALLS, count)):
                fn(**copies[i % count])
        graph = torch.cuda.CUDAGraph()
        with (
            type(self).group.graph_capture(GraphCaptureContext(stream)),
            torch.cuda.graph(graph, stream=stream),
        ):
            results = [fn(**c) for c in copies]
        del results
        dist.barrier()
        graph.replay()
        events = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(REPLAYS)
        ]
        for start, end in events:
            start.record()
            graph.replay()
            end.record()
        torch.cuda.synchronize()
        ms = statistics.median(start.elapsed_time(end) for start, end in events) / count
        return Performance(ms=ms, metrics=self.metrics(inputs, ms))

    def run(
        self,
        index_q: torch.Tensor,
        index_cache: torch.Tensor,
        index_block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        query_len: int,
        init_blocks: int,
        local_blocks: int,
    ) -> torch.Tensor:
        # on use: AKLR also loads without vLLM
        from vllm.models.minimax_m3.amd.indexer_msa import _score_width
        from vllm.models.minimax_m3.amd.ops.index_cp import host
        from vllm.models.minimax_m3.amd.ops.index_topk_decode.host import (
            minimax_m3_index_topk_decode_indices,
        )

        max_seq_len = index_block_table.shape[1] * BLOCK
        score = host.get().score_push(
            index_q[:, 0],
            index_cache,
            index_block_table,
            seq_lens,
            init_blocks,
            local_blocks,
            _score_width(max_seq_len, BLOCK),
            query_len=query_len,
        )
        topk_ids = torch.empty((1, len(index_q), KEPT), dtype=torch.int32, device=index_q.device)
        minimax_m3_index_topk_decode_indices(
            score, topk_ids, seq_lens, max_seq_len=max_seq_len, query_len=query_len
        )
        return topk_ids

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s of the index's keys read, those of the head of this rank."""
        return {"GB/s": _index_bytes(inputs["seq_lens"]) / ms / 1e6}


class MiniMaxM3Nvfp4AttentionFrontBaseline(Baseline):
    """vLLM's norm, rotation and insert into the caches in one launch, then its block scores and top-k."""

    def run(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor,
        slot_mapping: torch.Tensor,
        index_slot_mapping: torch.Tensor,
        index_block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        q_norm_weight: torch.Tensor,
        k_norm_weight: torch.Tensor,
        index_q_norm_weight: torch.Tensor,
        index_k_norm_weight: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        kv_cache: torch.Tensor,
        index_cache: torch.Tensor,
        k_scale: torch.Tensor,
        v_scale: torch.Tensor,
        num_heads: int,
        num_index_heads: int,
        query_len: int,
        init_blocks: int,
        local_blocks: int,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # on use: AKLR also loads without vLLM
        from vllm.models.minimax_m3.amd.ops.norm_rope_nvfp4_insert.host import (
            minimax_m3_norm_rope_nvfp4_insert,
        )

        rows, width = len(qkv), len(q_norm_weight)
        q = qkv.new_empty((rows, num_heads * width))
        index_q = qkv.new_empty((rows, num_index_heads * width), dtype=torch.float8_e4m3fn)
        minimax_m3_norm_rope_nvfp4_insert(
            qkv,
            q_norm_weight,
            k_norm_weight,
            index_q_norm_weight,
            index_k_norm_weight,
            cos_sin_cache,
            positions,
            slot_mapping,
            index_slot_mapping,
            kv_cache,
            index_cache,
            k_scale,
            v_scale,
            q,
            index_q,
            num_heads=num_heads,
            num_kv_heads=kv_cache.shape[1] // 2,
            num_index_heads=num_index_heads,
            eps=eps,
        )
        topk_ids = _index_topk(
            index_q.view(rows, num_index_heads, width),
            index_cache,
            index_block_table,
            seq_lens,
            query_len,
            init_blocks,
            local_blocks,
        )
        return q.view(rows, num_heads, width), topk_ids

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s of the index's keys read."""
        return {"GB/s": _index_bytes(inputs["seq_lens"]) / ms / 1e6}


class MiniMaxM3Nvfp4SparseDecodeBaseline(Baseline):
    """vLLM's attention over the NVFP4 cache, its output in MXFP8."""

    def run(
        self,
        q: torch.Tensor,
        topk_ids: torch.Tensor,
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        k_scale: torch.Tensor,
        v_scale: torch.Tensor,
        query_len: int,
        sm_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # on use: AKLR also loads without vLLM
        from vllm.models.minimax_m3.amd.ops.nvfp4_sparse_decode.host import (
            minimax_m3_nvfp4_sparse_decode_fly,
        )

        rows, heads, width = q.shape
        out_q = q.new_empty((rows, heads * width), dtype=torch.float8_e4m3fn)
        out_scale = q.new_empty((rows, heads * width // 32), dtype=torch.uint8)
        minimax_m3_nvfp4_sparse_decode_fly(
            q,
            kv_cache,
            topk_ids,
            block_table,
            seq_lens,
            sm_scale,
            None,
            k_scale=k_scale,
            v_scale=v_scale,
            decode_query_len=query_len,
            out_q=out_q,
            out_scale=out_scale,
        )
        return out_q, out_scale

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s of the cached keys and values read."""
        block_bytes = inputs["kv_cache"][0].numel()
        return {"GB/s": int((inputs["topk_ids"][0] >= 0).sum()) * block_bytes / ms / 1e6}


def _index_topk(
    index_q: torch.Tensor,
    index_cache: torch.Tensor,
    index_block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    query_len: int,
    init_blocks: int,
    local_blocks: int,
) -> torch.Tensor:
    # on use: AKLR also loads without vLLM
    from vllm.models.minimax_m3.amd.indexer_msa import _score_width
    from vllm.models.minimax_m3.amd.ops.index_topk_decode.host import (
        minimax_m3_index_topk_decode_indices,
    )
    from vllm.models.minimax_m3.amd.ops.nvfp4_index_decode.host import minimax_m3_nvfp4_index_score_decode

    rows, heads = index_q.shape[:2]
    # a server captures its decode graphs at its longest context
    max_seq_len = index_block_table.shape[1] * BLOCK
    score = torch.empty(
        (heads, rows, _score_width(max_seq_len, BLOCK)), dtype=torch.float32, device=index_q.device
    )
    minimax_m3_nvfp4_index_score_decode(
        index_q,
        index_cache,
        score,
        index_block_table,
        seq_lens,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        query_len=query_len,
        max_seq_len=max_seq_len,
    )
    topk_ids = torch.empty((heads, rows, KEPT), dtype=torch.int32, device=index_q.device)
    minimax_m3_index_topk_decode_indices(
        score, topk_ids, seq_lens, max_seq_len=max_seq_len, query_len=query_len
    )
    return topk_ids


def _index_bytes(seq_lens: torch.Tensor) -> int:
    return int((-(-seq_lens // BLOCK)).sum()) * BLOCK * 72  # a token's 128 columns in NVFP4


@functools.cache
def _capture_stream() -> torch.cuda.Stream:
    """The one stream every graph of the process is captured on."""
    # vLLM's wvSplitKrc keeps a workspace for each stream a graph is captured on and raises at the ninth.
    return torch.cuda.Stream()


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
