# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import copy
import statistics
from collections.abc import Callable
from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import DistBaseline, Performance
from aklr.core.operator.baseline import REPLAYS, WARMUP_CALLS
from aklr.plugins.sglang.monokernels.deepseek_v41_flash.embed.reference import STREAMS

COPIES = 4  # of the inputs, which the calls timed take in turn: a table is 330 MB, the GPU caches 256
CALLS = 32  # in the graph timed: so many that what starts the graph counts little


class DeepseekV41EmbedBaseline(DistBaseline):
    """sglang's embed_tokens, as VocabParallelEmbedding.forward runs it on a server of several ranks, then
    hc_broadcast: its lookup kernel on this rank's rows of the table, its TP group's all_reduce, and the copy
    of the sum into each stream. The draft model's forward_embed is the same but for the copy, which torch's
    repeat makes there, in as long a launch. setup makes the group as a server makes its own.
    """

    group: Any = None

    @classmethod
    def setup(cls) -> None:
        # on use: AKLR also loads without sglang
        from sglang.srt.distributed.parallel_state import init_model_parallel_group

        ranks = list(range(dist.get_world_size()))
        cls.group = init_model_parallel_group([ranks], torch.cuda.current_device(), "nccl", group_name="tp")

    @classmethod
    def teardown(cls) -> None:
        cls.group.destroy()
        cls.group = None

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As DistBaseline's, of CALLS calls on COPIES copies of the inputs, but that the graph is captured in
        the scope of the group's communicator, as sglang captures its own: at its end the ranks tell each
        other the addresses its collectives read.
        """
        copies = [copy.deepcopy(inputs) for _ in range(COPIES)]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for i in range(WARMUP_CALLS):
                fn(**copies[i % COPIES])
        graph = torch.cuda.CUDAGraph()
        with self.group.ca_comm.capture(), torch.cuda.graph(graph, stream=stream):
            results = [fn(**copies[i % COPIES]) for i in range(CALLS)]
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
        del results
        ms = statistics.median(start.elapsed_time(end) for start, end in events) / CALLS
        return Performance(ms=ms, metrics=self.metrics(inputs, ms))

    def run(self, input_ids: torch.Tensor, embed_weight: torch.Tensor) -> torch.Tensor:
        from sglang.kernels.ops.embeddings.vocab_parallel_embedding import vocab_parallel_embedding
        from sglang.kernels.ops.layernorm.mhc import hc_broadcast

        vocab_rows = embed_weight.shape[0]
        start = dist.get_rank() * vocab_rows
        vocab = dist.get_world_size() * vocab_rows  # the model has no added tokens: their range is empty
        own = vocab_parallel_embedding(input_ids, embed_weight, start, start + vocab_rows, 0, vocab, vocab)
        return hc_broadcast(self.group.all_reduce(own), STREAMS)
