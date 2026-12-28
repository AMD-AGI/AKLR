# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, TensorValue, Workload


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


class Fp8PagedMqaLogitsInitializer(Initializer):
    """Full page tables, each request as long as its table, the logits buffer and max_model_len allow, and a
    separate weight per row and head.

    A trace is a JSON list of points, each an object that names every axis and scalar the workload leaves
    open, such as n_pages, the pages a server's KV pool has.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        absent = {
            k: None for k, v in workload.inputs.items() if isinstance(v, TensorValue) and v.dtype is None
        }
        return [self._make_group(point, absent, generator) for point in _read_points(workload)]

    def _make_group(
        self, point: dict[str, Any], absent: dict[str, None], generator: torch.Generator
    ) -> dict[str, Any]:
        inputs = {name: value for name, value in point.items() if name in self.definition.inputs} | absent
        batch, queries, heads = point["batch"], point["next_n"], point["n_heads"]
        pages, length, rows = point["n_pages"], point["max_seq_len"], point["rows"]
        inputs["q_fp8"] = torch.randn(batch, queries, heads, point["head_dim"], generator=generator).to(
            torch.float8_e4m3fn
        )
        # Bytes below 0x40 keep both the FP8 codes and their packed FP32 scales finite.
        inputs["kv_cache"] = torch.randint(
            64,
            (pages, point["page_size"], point["kv_heads"], point["key_bytes"]),
            generator=generator,
            dtype=torch.uint8,
        )
        inputs["weights"] = torch.randn(rows, heads, generator=generator)
        inputs["out_logits"] = torch.full((rows, length), -torch.inf, dtype=torch.float32)
        capacity = point["max_blocks"] * point["page_size"]
        context = max(0, min(capacity, length, inputs["max_model_len"]))
        inputs["context_lens"] = torch.full((batch,), context, dtype=torch.int32)
        inputs["kv_indices"] = torch.randint(
            max(1, pages * point["kv_heads"]),
            (batch, point["max_blocks"]),
            generator=generator,
            dtype=torch.int32,
        )
        return inputs
