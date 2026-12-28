# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import math
import statistics
from collections.abc import Callable
from typing import Any

import torch

from aklr.core.operator import Baseline
from aklr.core.operator.baseline import REPLAYS, ROTATING_BUFFER_MB, WARMUP_CALLS, Performance

MAX_COPIES = 1024  # calls in the graph timed: enough where a call reads little KV, and fills no buffer


class MlaDecodeFwdBaseline(Baseline):
    """aiter's mla_decode_fwd, as vLLM calls it."""

    def run(self, **inputs: Any) -> tuple[None, torch.Tensor | None]:
        from aiter.mla import mla_decode_fwd  # on use: AKLR also loads without aiter

        # where return_logits is False, the first it returns is its scratch, no result
        _, lse = mla_decode_fwd(**inputs)
        return None, lse

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """fn(**inputs) timed as Baseline.profile times it, but on rotated's copies, not on copies of the
        inputs whole: with the KV cache copied there would be one or two, read from the GPU's cache every
        time, and a replay of so few calls is mostly the replay's own cost.
        """
        copies = self.rotated(inputs)
        count = len(copies)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for i in range(WARMUP_CALLS):
                fn(**copies[i % count])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            results = [fn(**copy) for copy in copies]
        del results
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

    def rotated(self, inputs: dict[str, Any]) -> list[dict[str, Any]]:
        """The inputs as many times as it takes for the KV entries the calls read to fill
        ROTATING_BUFFER_MB, each time reading entries no other does: a call then finds none of its entries
        in the GPU's cache, as a layer's call does in serving, the other layers having run in between. What
        matters is how much KV a call reads, not how large the cache is: the entries it lists, counted
        once where rows list the same, as the tokens of a request do. The cache is the server's one, so all
        share it; q, o and kv_indices are a step's own, so each has its own, kv_indices the same rows
        listing the same entries as given, but other entries: a stretch of one shuffling of the cache's. No
        more times than the cache has entries for; a cache with fewer than one call reads gives one copy,
        reading the entries given.
        """
        cache = inputs["kv_buffer"]
        listed = int(inputs["kv_indptr"][-1])
        given, which = torch.unique(inputs["kv_indices"][:listed], return_inverse=True)
        entries = given.shape[0]  # a call reads
        own = cache.shape[0] // entries  # calls the cache has entries for, each its own
        fill = math.ceil(ROTATING_BUFFER_MB * 2**20 / (entries * cache[0].nbytes))
        count = min(MAX_COPIES, fill, max(own, 1))
        generator = torch.Generator(device=cache.device).manual_seed(0)
        shuffled = torch.randperm(cache.shape[0], generator=generator, device=cache.device, dtype=torch.int32)
        copies = []
        for i in range(count):
            kv_indices = inputs["kv_indices"].clone()
            if i < own:
                kv_indices[:listed] = shuffled[i * entries : (i + 1) * entries][which]
            copies.append(
                inputs | {"q": inputs["q"].clone(), "o": inputs["o"].clone(), "kv_indices": kv_indices}
            )
        return copies


class MlaDecodeFwdV4NmBaseline(Baseline):
    """aiter's mla_decode_fwd_v4_nm."""

    def run(self, **inputs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        from aiter.mla import mla_decode_fwd_v4_nm  # on use: AKLR also loads without aiter

        return mla_decode_fwd_v4_nm(**inputs)

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As Baseline's. Where the inputs have no split of the KV, it is the one aiter picks for the longest
        request, as aiter tells a caller that captures a CUDA graph to pick it.
        """
        from aiter.mla import get_mla_v4_nm_num_kv_splits  # on use: AKLR also loads without aiter

        if inputs["num_kv_splits"] is None:
            requests = inputs["qo_indptr"].shape[0] - 1
            longest = int(inputs["kv_indptr"].diff().max())
            parts = get_mla_v4_nm_num_kv_splits(requests, inputs["q"].shape[1], longest)
            offsets = torch.arange(requests + 1, dtype=torch.int32, device=inputs["q"].device) * parts
            inputs = inputs | {"num_kv_splits": parts, "split_indptr": offsets}
        return super().profile(fn, inputs)


class MlaDecodeFwdV4NmPsBaseline(Baseline):
    """aiter's mla_decode_fwd_v4_nm_ps, with a workspace of its own where the inputs have none."""

    def run(self, **inputs: Any) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # on use: AKLR also loads without aiter
        from aiter.mla import get_mla_v4_nm_ps_workspace, mla_decode_fwd_v4_nm_ps

        if inputs["workspace"] is None:
            inputs = inputs | {"workspace": get_mla_v4_nm_ps_workspace(inputs["q_packed"].device)}
        return mla_decode_fwd_v4_nm_ps(**inputs)

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As Baseline's, with one workspace for every call where the inputs have none, as an engine has: the
        calls of a graph run one after another, and none is made while a CUDA graph is captured.
        """
        from aiter.mla import get_mla_v4_nm_ps_workspace  # on use: AKLR also loads without aiter

        if inputs["workspace"] is not None:
            return super().profile(fn, inputs)
        workspace = get_mla_v4_nm_ps_workspace(inputs["q_packed"].device)
        return super().profile(lambda **call: fn(**call | {"workspace": workspace}), inputs)
