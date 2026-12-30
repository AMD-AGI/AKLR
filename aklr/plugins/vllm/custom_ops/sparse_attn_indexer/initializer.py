# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, RangeValue, ScalarValue, TensorValue, Workload
from aklr.plugins.vllm.custom_ops.sparse_attn_indexer.reference import TILE

SPARE_BLOCKS = 1024  # blocks holding other requests' keys beside the step's own
DRAW_BLOCKS = 4096  # cache blocks drawn at once
AMAX_FLOOR = 1e-4  # vLLM's _fp8_ue8m0_quantize


class SparseAttnIndexerInitializer(Initializer):
    """Inputs for each decode step in the workload's traces."""

    # A trace's first line is metadata. Each later line is a step, [[1, keys], ...], one request a row. Keys
    # and queries are synthetic N(0, 1) values quantized as vLLM's fused_norm_rope and fused_q do: per vector,
    # power-of-two scale from max(amax, 1e-4) / FP8 max, E4M3 values, fp32 scale. Keys are stored in vLLM's 16
    # x 16 ROCm tile layout. Head gates are N(0, 1) times their query scale, dim ** -0.5 and heads ** -0.5.
    # Block 0 is vLLM's null block. Blocks are drawn without reuse, and spare blocks hold unrelated keys. Each
    # step starts from stale top-k rows.

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        q_value = workload.inputs["q_fp8"]
        model_len = workload.inputs["max_model_len"]
        if not isinstance(q_value, TensorValue) or q_value.dtype is None:
            raise ValueError("q_fp8 must name its FP8 dtype")
        if not isinstance(model_len, ScalarValue):
            raise ValueError("max_model_len must be fixed by the workload")
        steps = _steps(workload)
        block_size, heads, head_dim = sizes["block_size"], sizes["heads"], sizes["dim"]
        max_model_len = model_len.value
        width = -(-max_model_len // block_size)
        most_pages = max(sum(-(-keys // block_size) for keys in step) for step in steps)
        blocks = sizes.get("blocks", 1 + most_pages + SPARE_BLOCKS)
        if blocks <= most_pages:
            raise ValueError(f"{blocks} blocks hold no step of {most_pages} pages and the null block")
        device = torch.get_default_device()
        generator = torch.Generator(device=device).manual_seed(seed)
        fp8 = q_value.dtype
        cache = _cache(blocks, block_size, head_dim, fp8, generator)
        groups = []
        for step in steps:
            reqs = len(step)
            q = torch.randn(reqs, heads, head_dim, generator=generator, device=device)
            q_fp8, q_scale = _quantized(q, fp8)
            gates = torch.randn(reqs, heads, generator=generator, device=device)
            block_table = torch.zeros(reqs, width, dtype=torch.int32, device=device)
            pool = 1 + torch.randperm(blocks - 1, generator=generator, device=device)
            first = 0
            for row, keys in enumerate(step):
                pages = -(-keys // block_size)
                block_table[row, :pages] = pool[first : first + pages].to(torch.int32)
                first += pages
            groups.append(
                {
                    "q_fp8": q_fp8,
                    "weights": gates * q_scale * head_dim**-0.5 * heads**-0.5,
                    "index_k_cache": cache,
                    "seq_lens": torch.tensor(step, dtype=torch.int32, device=device),
                    "block_table": block_table,
                    "topk_indices": torch.randint(
                        -1, max_model_len, (reqs, sizes["topk"]), generator=generator, device=device
                    ).to(torch.int32),
                    "max_model_len": max_model_len,
                }
            )
        return groups


def _quantized(values: torch.Tensor, fp8: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """(E4M3 values, power-of-two scales) of each vector in the last dimension."""
    fp8_max = 224.0 if fp8 == torch.float8_e4m3fnuz else 448.0
    scale = torch.exp2(torch.ceil(torch.log2(values.abs().amax(-1).clamp(min=AMAX_FLOOR) / fp8_max)))
    return (values / scale[..., None]).to(fp8), scale


def _cache(
    blocks: int, block_size: int, head_dim: int, fp8: torch.dtype, generator: torch.Generator
) -> torch.Tensor:
    """The indexer K cache [blocks, block_size, head_dim + 4], each block's values in tiles then scales."""
    device = generator.device
    cache = torch.empty(blocks, block_size * (head_dim + 4), dtype=torch.uint8, device=device)
    value_bytes = block_size * head_dim
    for start in range(0, blocks, DRAW_BLOCKS):
        stop = min(start + DRAW_BLOCKS, blocks)
        keys = torch.randn(stop - start, block_size, head_dim, generator=generator, device=device)
        values, scales = _quantized(keys, fp8)
        tiles = values.view(torch.uint8).view(-1, block_size // TILE, TILE, head_dim // TILE, TILE)
        cache[start:stop, :value_bytes] = tiles.transpose(2, 3).reshape(stop - start, value_bytes)
        cache[start:stop, value_bytes:] = scales.view(torch.uint8).reshape(stop - start, -1)
    return cache.view(blocks, block_size, head_dim + 4)


def _steps(workload: Workload) -> list[list[int]]:
    """The request key counts of every trace step, checked against the workload's rows."""
    if not workload.traces:
        raise NotImplementedError("decode steps and key counts come from a trace")
    rows = workload.axes["rows"]
    if isinstance(rows, FixedValue):
        least, most = rows.size, rows.size
    elif isinstance(rows, RangeValue):
        least, most = rows.min, rows.max
    else:
        raise ValueError(f"rows {rows} is neither a size nor a range of sizes")
    steps = []
    for trace in workload.traces:
        lines = (Path(__file__).parent / trace).read_text().splitlines()
        _, *trace_steps = (json.loads(line) for line in lines if line.strip())
        for step in trace_steps:
            if any(query_rows != 1 or keys < 1 for query_rows, keys in step):
                raise ValueError(f"{trace}: {step}: each request needs one query row and one key")
            if not least <= len(step) <= most:
                raise ValueError(f"{trace}: {step}: {len(step)} rows outside {least} to {most}")
            steps.append([keys for _, keys in step])
    return steps
