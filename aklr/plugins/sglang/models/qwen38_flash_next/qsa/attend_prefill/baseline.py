# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import math
import statistics
from collections.abc import Callable
from typing import Any

import torch

from aklr.core.operator import Baseline, Performance
from aklr.core.operator.baseline import REPLAYS, ROTATING_BUFFER_MB, WARMUP_CALLS

MAX_COPIES = 16


class Qwen38QsaAttendPrefillBaseline(Baseline):
    """What sglang runs in a prefill after it stored the new K and V. QwenSparseAttnBackend.forward_extend:
    without a cached prefix the attention over the batch's own K and V, else every request's K and V packed
    out of the pool in bf16 and the attention over those, given the most new tokens a request has, which
    forward_extend reads back from the GPU at each call. Then the gate by fused_sigmoid_mul, and the FP8
    linear as Quark's scheme calls it, on aiter.
    """

    def run(
        self,
        q: torch.Tensor,
        gate: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        topk_indices: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        seq_lens: torch.Tensor,
        o_proj_weight: torch.Tensor,
        o_proj_weight_scale: torch.Tensor,
        scaling: float,
        max_extend_len: int,
        max_seq_len: int,
        total_seq_len: int,
        token_slot_table: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # on use: AKLR also loads without sglang
        from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul
        from sglang.srt.layers.attention.qsa.sparse_attn import (
            pack_qsa_prefill_kv,
            sparse_gqa_fwd_interface_triton,
            sparse_gqa_fwd_interface_triton_ck,
        )
        from sglang.srt.layers.quantization.fp8_utils import apply_fp8_linear

        if token_slot_table is None:
            attention = sparse_gqa_fwd_interface_triton(
                q, k, v, max_seq_len, topk_indices, cu_seqlens_q, scaling
            )
        else:
            cu_seqlens_k = torch.nn.functional.pad(seq_lens.cumsum(0), (1, 0)).contiguous()
            packed_k, packed_v = pack_qsa_prefill_kv(
                k=k,
                v=v,
                req_to_token=token_slot_table,
                req_indices=torch.arange(len(seq_lens), device=q.device),
                cu_k=cu_seqlens_k,
                total_k=total_seq_len,
                max_k=max_seq_len,
                output_dtype=q.dtype,
            )
            attention = sparse_gqa_fwd_interface_triton_ck(
                q,
                packed_k,
                packed_v,
                topk_indices,
                cu_seqlens_q,
                cu_seqlens_k,
                seq_lens,
                scaling,
                max_q=max_extend_len,
            )
        return apply_fp8_linear(
            fused_sigmoid_mul(attention.flatten(1), gate, inplace=True),
            o_proj_weight.T,
            o_proj_weight_scale,
            use_per_token_if_dynamic=True,
        )

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As Baseline's, but the copies share the KV pool, each with its requests in other rows of it, as far
        as the pool has room: a pool is too large to copy.
        """
        table = inputs["token_slot_table"]
        own = ["q", "gate", "topk_indices", "o_proj_weight", *(("k", "v") if table is None else ())]
        read = sum(inputs[name].nbytes for name in own)
        if table is not None:
            read += 2 * inputs["total_seq_len"] * inputs["k"][0].nbytes
        count = min(MAX_COPIES, math.ceil(ROTATING_BUFFER_MB * 2**20 / read))
        copies = []
        for turn in range(count):
            copy = inputs | {name: inputs[name].clone() for name in own}
            if table is not None:
                copy["token_slot_table"] = _moved(table, turn, count, inputs["k"].shape[0])
            copies.append(copy)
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


def _moved(table: torch.Tensor, turn: int, turns: int, pool_rows: int) -> torch.Tensor:
    """The table with every token turn / turns of the pool further on, by whole pages of 64 tokens."""
    pages = pool_rows // 64
    return (table + pages * turn // turns * 64) % (pages * 64)
