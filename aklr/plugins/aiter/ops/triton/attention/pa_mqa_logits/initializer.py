# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, TensorValue, Workload

# the shortest and the longest request, as shares of the room there is: all short, mixed, all long
LENGTHS = ((1 / 32, 1 / 8), (1 / 32, 1), (1 / 2, 1))


def _read_points(workload: Workload) -> list[dict[str, Any]]:
    """What the workload writes as one value, by name, with each point of its traces."""
    written: dict[str, Any] = {
        name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)
    }
    written |= {
        name: value.value for name, value in workload.inputs.items() if isinstance(value, ScalarValue)
    }
    if not workload.traces:
        return [written]
    traces = [json.loads((Path(__file__).parent / trace).read_text()) for trace in workload.traces]
    return [written | point for trace in traces for point in trace]


def _persistent_schedule(inputs: dict[str, Any]) -> torch.Tensor:
    """aiter's schedule for these inputs, made as the engine makes it: on the GPU, wherever the inputs are."""
    # on use: AKLR also loads without aiter
    from aiter.ops.triton.attention.pa_mqa_logits import deepgemm_fp8_paged_mqa_logits_persistent_schedule

    batch, queries = inputs["q_fp8"].shape[:2]
    lengths = inputs["context_lens"].cuda()
    chunk = inputs.get("ChunkK", 256)  # aiter's default, for the scores too
    return deepgemm_fp8_paged_mqa_logits_persistent_schedule(
        batch, queries, lengths, inputs["max_model_len"], ChunkK=chunk
    )


class Fp8PagedMqaLogitsInitializer(Initializer):
    """Three groups of inputs a point, one for each of LENGTHS, each request of a length of its own. Every
    request has a full page table, and a separate weight per row and head. PersistentSchedule is made where
    the workload names its dtype.

    A trace is a JSON list of points, each an object that names every axis and scalar the workload leaves
    open, as the sizes of the pool, the page table and the logits, which follow the server's memory.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        tensors = {name: v.dtype for name, v in workload.inputs.items() if isinstance(v, TensorValue)}
        groups = []
        for point in _read_points(workload):
            batch, queries, heads, rows = (point[name] for name in ("batch", "next_n", "n_heads", "rows"))
            pages, blocks, width = (point[name] for name in ("n_pages", "max_blocks", "max_seq_len"))
            query = torch.randn(batch, queries, heads, point["head_dim"], generator=generator)
            made = {
                "q_fp8": query.to(torch.float8_e4m3fn),
                # Bytes below 0x40 keep both the FP8 codes and their packed FP32 scales finite.
                "kv_cache": torch.randint(
                    64,
                    (pages, point["page_size"], point["kv_heads"], point["key_bytes"]),
                    generator=generator,
                    dtype=torch.uint8,
                ),
                "weights": torch.randn(rows, heads, generator=generator),
                "kv_indices": torch.randint(
                    max(1, pages * point["kv_heads"]),
                    (batch, blocks),
                    generator=generator,
                    dtype=torch.int32,
                ),
            }
            room = max(0, min(blocks * point["page_size"], width, point["max_model_len"]))
            for low, high in LENGTHS:
                lengths = room * low * (high / low) ** torch.rand(batch, generator=generator)
                group = made | {
                    "out_logits": torch.full((rows, width), -torch.inf),
                    "context_lens": lengths.to(torch.int32).clamp(min(queries, room), room),
                }
                group |= {name: v for name, v in point.items() if name in self.definition.inputs}
                group |= {name: None for name, dtype in tensors.items() if dtype is None}
                if tensors.get("PersistentSchedule") is not None:
                    group["PersistentSchedule"] = _persistent_schedule(group)
                groups.append(group)
        return groups
