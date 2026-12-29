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

LATENT = 512  # the e4m3 values of an fp8_ds_mla record


class KimiK3DSASparseMLABaseline(Baseline):
    """What vLLM's ROCMAiterMLASparseImpl.forward_mqa runs in a step with prefills."""

    def run(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        req_id: torch.Tensor,
        block_table: torch.Tensor,
        ranks: int,
        dcp_rank: int,
        interleave: int,
        block_size: int,
        block_stride_rows: int,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with _aiter_on():
            return _attend(
                q,
                kv_cache,
                topk_indices,
                req_id,
                block_table,
                ranks,
                dcp_rank,
                interleave,
                block_size,
                block_stride_rows,
                scale,
            )

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """TFLOPS of the scores and the sums over the tokens this rank holds, 1 in ranks of a row's."""
        m, heads, width = inputs["q"].shape
        tokens = inputs["topk_indices"].shape[1] / inputs["ranks"]
        return {"TFLOPS": 2 * m * heads * tokens * (width + LATENT) / ms / 1e9}


class KimiK3DSATokenShardBaseline(DistBaseline):
    """What vLLM's MLAAttention.forward_impl runs in such a step."""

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

    @classmethod
    def teardown(cls) -> None:
        from vllm.distributed import parallel_state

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
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        req_id: torch.Tensor,
        seq_lens: torch.Tensor,
        block_table: torch.Tensor,
        w_uv: torch.Tensor,
        block_size: int,
        block_stride_rows: int,
        scale: float,
        out: torch.Tensor,
    ) -> None:
        with _aiter_on():
            # on use: AKLR also loads without vLLM
            from vllm.v1.attention.ops.dcp import dcp_a2a_v_up_proj_lse_reduce

            group = type(self).group
            partials, lse = _attend(
                group.all_gather(q.contiguous(), dim=1),
                kv_cache,
                topk_indices,
                req_id,
                block_table,
                group.world_size,
                group.rank_in_group,
                1,
                block_size,
                block_stride_rows,
                scale,
            )
            requests = torch.arange(len(seq_lens) + 1, dtype=req_id.dtype, device=req_id.device)
            dcp_a2a_v_up_proj_lse_reduce(
                partials,
                lse,
                w_uv,
                out.view(len(out), -1),
                group,
                seq_lens=seq_lens,
                query_start_loc=torch.searchsorted(req_id, requests, out_int32=True),
            )

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """TFLOPS of a rank's heads: the scores and the sums over a row's tokens, and the projection."""
        m, heads, width = inputs["q"].shape
        tokens, w_uv = inputs["topk_indices"].shape[1], inputs["w_uv"]
        attention = 2 * m * heads * tokens * (width + LATENT)
        return {"TFLOPS": (attention + 2 * m * w_uv.numel() / dist.get_world_size()) / ms / 1e9}


def _attend(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_indices: torch.Tensor,
    req_id: torch.Tensor,
    block_table: torch.Tensor,
    ranks: int,
    dcp_rank: int,
    interleave: int,
    block_size: int,
    block_stride_rows: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    # on use: AKLR also loads without vLLM
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.v1.attention.backends.mla.sparse_utils import triton_filter_and_convert_dcp_index

    m, topk = topk_indices.shape
    indices = triton_filter_and_convert_dcp_index(
        req_id,
        block_table,
        topk_indices,
        ranks,
        dcp_rank,
        interleave,
        BLOCK_SIZE=block_size,
        BLOCK_STRIDE_ROWS=block_stride_rows,
        NUM_TOPK_TOKENS=topk,
        compact_valid_to_front=False,
    )
    out = q.new_empty((m, q.shape[1], LATENT))
    lse = rocm_aiter_ops.triton_sparse_mla_fwd(
        q,
        kv_cache.unsqueeze(1),
        out,
        scale,
        torch.arange(m + 1, dtype=torch.int32, device=q.device) * topk,
        indices.flatten(),
        kv_lora_rank=LATENT,
        qk_rope_head_dim=q.shape[2] - LATENT,
        has_invalid=True,
        return_lse=True,
    )
    return out, lse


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
