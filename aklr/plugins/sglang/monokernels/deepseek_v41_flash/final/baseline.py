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
from aklr.plugins.sglang.monokernels.deepseek_v41_flash.final.reference import EPS

SUM_AND_ADD_ROWS = 8  # up to so many rows sglang sums the ranks and adds to the streams in one launch
CALLS = 32  # in the graph timed, each on tensors of its own: so many that what starts the graph counts little


class DeepseekV41FinalBaseline(DistBaseline):
    """What sglang 1.0.0 runs from the last layer's all-reduce to the end of the backbone, on a server of
    several ranks on gfx950: the sum over the ranks and hc_post, mhc_combine, and of the target the norm. The
    draft model, told by no norm_weight, sums the ranks in a launch of its own whatever the rows. setup makes
    the group as a server makes its own.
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
        """As DistBaseline's, of CALLS copies of the inputs, which stay in the cache, as what a server's last
        layer has just written does. The graph is captured in the scope of the group's communicator, as sglang
        captures its own: at its end the ranks tell each other the addresses its collectives read.
        """
        copies = [copy.deepcopy(inputs) for _ in range(CALLS)]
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

    def run(
        self,
        mlp_out: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        pre: torch.Tensor,
        norm_weight: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from sglang.kernels.ops.layernorm.mhc import mhc_combine
        from sglang.srt.layers.layernorm import rms_norm

        rows, streams = post.shape
        if norm_weight is not None and rows <= SUM_AND_ADD_ROWS:
            from sglang.kernels.ops.communication.all_reduce_mhc_hip import all_reduce_mhc_post

            residual = all_reduce_mhc_post(mlp_out, residual, post, comb, self.group.ca_comm)
        else:
            residual = _hc_post(self.group.all_reduce(mlp_out), residual, post, comb)
        side_by_side = residual.flatten(1)
        x = mhc_combine(side_by_side, pre, streams, residual.dtype)
        return x if norm_weight is None else rms_norm(x, norm_weight, EPS), side_by_side


def _hc_post(x: torch.Tensor, streams: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
    from aiter.ops.mhc import mhc_post

    out = torch.empty_like(streams)
    mhc_post(out, x, streams, post, comb)
    return out
