# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import copy
import math
import statistics
from collections.abc import Callable
from contextlib import ExitStack
from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import DistBaseline
from aklr.core.operator.baseline import REPLAYS, ROTATING_BUFFER_MB, WARMUP_CALLS, Performance


class Glm53EmbedBaseline(DistBaseline):
    """vLLM's embed_tokens: a VocabParallelEmbedding as a server of several ranks builds it, its forward run
    on this rank's rows of the table, which ends in its TP group's all_reduce. setup makes the group as a
    server makes its own, with the communicators a server's has.
    """

    group: Any = None  # vLLM's GroupCoordinator of the ranks
    layer: Any = None  # the VocabParallelEmbedding, built at the first call: its sizes are the call's

    @classmethod
    def setup(cls) -> None:
        # on use: AKLR also loads without vLLM
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.utils.system_utils import set_env_var

        # vLLM caches what it reads: restore the environment, then refresh the cache
        with ExitStack() as stack:
            stack.callback(rocm_aiter_ops.refresh_env_variables)
            stack.enter_context(set_env_var("VLLM_ROCM_USE_AITER", "1"))
            rocm_aiter_ops.refresh_env_variables()
            from vllm.distributed.parallel_state import init_model_parallel_group

            ranks = list(range(dist.get_world_size()))
            cls.group = init_model_parallel_group(
                [ranks], torch.cuda.current_device(), "nccl", group_name="tp"
            )

    @classmethod
    def teardown(cls) -> None:
        cls.group.destroy()
        cls.group = cls.layer = None

    def run(self, input_ids: torch.Tensor, embed_weight: torch.Tensor) -> torch.Tensor:
        # on use: AKLR also loads without vLLM
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.utils.system_utils import set_env_var

        # vLLM caches what it reads: restore the environment, then refresh the cache
        with ExitStack() as stack:
            stack.callback(rocm_aiter_ops.refresh_env_variables)
            stack.enter_context(set_env_var("VLLM_ROCM_USE_AITER", "1"))
            rocm_aiter_ops.refresh_env_variables()
            cls = type(self)
            if cls.layer is None:
                from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding

                vocab_rows, d_model = embed_weight.shape
                cls.layer = VocabParallelEmbedding(
                    dist.get_world_size() * vocab_rows,
                    d_model,
                    params_dtype=embed_weight.dtype,
                    parallel_group=cls.group,
                )
            cls.layer.weight.data = embed_weight  # the layer's own table is this call's, not copied
            return cls.layer(input_ids)

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As DistBaseline's, but the graph is captured as a server captures its own, inside its group's
        graph_capture: one captured outside it faults when replayed.
        """
        from vllm.distributed.parallel_state import GraphCaptureContext

        size = sum(v.nbytes for v in inputs.values() if isinstance(v, torch.Tensor))
        copies = [copy.deepcopy(inputs) for _ in range(math.ceil(ROTATING_BUFFER_MB * 2**20 / size))]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for i in range(WARMUP_CALLS):
                fn(**copies[i % len(copies)])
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
        ms = statistics.median(start.elapsed_time(end) for start, end in events) / len(copies)
        return Performance(ms=ms, metrics=self.metrics(inputs, ms))
