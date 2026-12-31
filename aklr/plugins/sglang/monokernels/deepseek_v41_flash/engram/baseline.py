# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import statistics
from collections.abc import Callable
from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import DistBaseline, Performance
from aklr.core.operator.baseline import REPLAYS, WARMUP_CALLS
from aklr.plugins.sglang.monokernels.deepseek_v41_flash.engram.reference import EPS, LEAST_DOT, MX_GROUP

SUM_AND_ADD_ROWS = 8  # up to so many rows sglang sums the ranks and adds to the streams in one launch
CALLS = 16  # in the graph timed: a kernel may read a quarter of wkv a call, 39 MB, and the GPU caches 256
TABLE = ("table_weight", "table_codes")


class DeepseekV41EngramBaseline(DistBaseline):
    """Engram.forward as sglang 1.0.0 runs it in a graph of a decode or verify step on gfx950 with its
    defaults, and before it the sum the layer before left: the functions sglang calls, in their order. The
    table is on the GPUs, each rank with its rows, and the ranks' lookups are summed.
    """

    group: Any = None

    @classmethod
    def setup(cls) -> None:
        # on use: AKLR also loads without sglang
        from sglang.srt.distributed.parallel_state import init_model_parallel_group
        from sglang.srt.models.deepseek_common.amd.aiter_intree_tune import install_aiter_intree_tune
        from sglang.srt.utils.aiter_tuned_tables import install_aiter_tuned_tables

        # which kernels a server has the model take
        install_aiter_tuned_tables()
        install_aiter_intree_tune()
        ranks = list(range(dist.get_world_size()))
        cls.group = init_model_parallel_group([ranks], torch.cuda.current_device(), "nccl", group_name="tp")

    @classmethod
    def teardown(cls) -> None:
        cls.group.destroy()
        cls.group = None

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As DistBaseline's, of CALLS copies of the inputs which share the table: it is too large to copy.
        The graph is captured in the scope of the group's communicator, as sglang captures its own: at its end
        the ranks tell each other the addresses its collectives read.
        """
        copies = [
            {
                name: value.clone() if isinstance(value, torch.Tensor) and name not in TABLE else value
                for name, value in inputs.items()
            }
            for _ in range(CALLS)
        ]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for i in range(WARMUP_CALLS):
                fn(**copies[i % CALLS])
        graph = torch.cuda.CUDAGraph()
        with self.group.ca_comm.capture(), torch.cuda.graph(graph, stream=stream):
            results = [fn(**each) for each in copies]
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

    def run(self, **c: Any) -> torch.Tensor:
        from sglang.kernels.ops.embeddings.engram_gather import engram_gather
        from sglang.kernels.ops.gemm.mxfp8_aiter_gfx95 import aiter_mxfp8_blockscaled_linear
        from sglang.srt.distributed.parallel_state import inplace_all_reduce
        from sglang.srt.layers.engram import engram_gate

        streams = self._streams(c)
        table, ids, start = c["table_weight"], c["hash_ids"], c["row_start"]
        found = torch.empty(*ids.shape, table.shape[1], dtype=torch.bfloat16, device=ids.device)
        engram_gather(
            table.data_ptr(),
            c["table_codes"].data_ptr(),
            ids.reshape(-1),
            found.view(-1, table.shape[1]),
            table.shape[1],
            MX_GROUP,
            row_lo=start,
            row_hi=start + len(table),
        )
        inplace_all_reduce(found.view(torch.int32), group_name=self.group.unique_name)
        kv = aiter_mxfp8_blockscaled_linear(
            found.flatten(-2), c["wkv_weight"], c["wkv_codes"], weight_preshuffled=c["shuffled"]
        )
        image = c["image_token_id"]
        ids = None if image is None else c["input_ids"]
        return engram_gate(streams, kv, c["q_weight"], c["k_weight"], EPS, LEAST_DOT, ids, image)

    def _streams(self, c: dict[str, Any]) -> torch.Tensor:
        """The streams with the MoE's output of the layer before added."""
        own, owed = c["mlp_out"], (c["residual"], c["post"], c["comb"])
        if len(own) <= SUM_AND_ADD_ROWS:
            from sglang.kernels.ops.communication.all_reduce_mhc_hip import all_reduce_mhc_post

            return all_reduce_mhc_post(own, *owed, self.group.ca_comm)
        from aiter.ops.mhc import mhc_post

        out = torch.empty_like(c["residual"])
        mhc_post(out, self.group.all_reduce(own), *owed)
        return out
