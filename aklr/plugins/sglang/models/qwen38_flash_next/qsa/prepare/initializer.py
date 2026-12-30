# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, TensorValue, Workload

TILE = 16  # the rows, and the bytes, of a tile of aiter's shuffle_weight
THETA = 1e7  # rope_theta
PLACES = 262144  # max_position_embeddings: of the rotary table
AT_ONCE = 2**18  # tokens of the KV cache drawn at a time


class Qwen38QsaPrepareInitializer(Initializer):
    """Verify steps of the workload's traces, files beside this one such as

        {"server": {"slots": 3827008, "requests": 33, ...},
         "steps": [{"m": 16, "requests": [[4, 70116], [4, 135]]}]}

    server has what a workload leaves open, the sizes the server's memory settings gave its caches: slots
    tokens of keys and values, an index key for each 4 of them, and a ring of 8 for each of requests, two
    blocks, as layer.py has it. A request of a step is [q, kv]: its rows, and the tokens of its context with
    them. m is the rows of the graph the step runs in: the rows past the requests' are the padding sglang
    fills a graph with, of request 0, at position 0, writing at slot 0.

    A request writes at blocks of slots of its own in the KV cache, and completes a block of the index where
    its count of tokens is a multiple of a block's. A row's positions are apart on the three axes, as after an
    image. Hidden states, weights and what the caches hold are normal; the norms' weights, to which 1 is
    added, are small.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        size = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        layer = _layer(workload, size, generator)
        cached = workload.inputs["key_cache"]
        assert isinstance(cached, TensorValue)
        assert cached.dtype is not None
        groups = []
        for name in workload.traces:
            trace = json.loads((Path(__file__).parent / name).read_text())
            slots, requests = trace["server"]["slots"], trace["server"]["requests"]
            ratio = size["ratio"]
            shape = (slots, size["kv"], size["d"])
            caches = {
                "key_cache": _cache(shape, cached.dtype, generator),
                "value_cache": _cache(shape, cached.dtype, generator),
                "index_ring": _normal(generator, 2 * ratio * requests, 1, size["e"]),
                "index_ring_positions": torch.randint(PLACES, (2 * ratio * requests, 3), generator=generator),
                "index_keys": _normal(generator, slots // ratio, 1, size["e"]),
            }
            for step in trace["steps"]:
                hidden_states = _normal(generator, step["m"], size["n"])
                rows = _rows(step, slots, ratio, generator)
                inputs = layer | caches | rows | {"hidden_states": hidden_states}
                groups.append({name: inputs[name] for name in self.definition.inputs})
        return groups


class Qwen38QsaPreparePrefillInitializer(Initializer):
    """The rows of prefill steps, of the workload's traces, files beside this one such as
    {"steps": [{"m": 6144}, {"m": 8192}]}, or m where the workload fixes it.

    The rows are of one request, from a random place in it on. The rest is as Qwen38QsaPrepareInitializer has
    it. How the rows are spread over requests, and how long their contexts are, is nothing the operator sees.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        size = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        kv_heads = workload.inputs["kv_heads"]
        assert isinstance(kv_heads, ScalarValue)
        counts = [
            step["m"]
            for name in workload.traces
            for step in json.loads((Path(__file__).parent / name).read_text())["steps"]
        ] or [size["m"]]
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        layer = _layer(workload, size, generator)
        groups = []
        for m in counts:
            first = torch.randint(13, PLACES - m, (1,), generator=generator)
            inputs = layer | {
                "hidden_states": _normal(generator, m, size["n"]),
                "positions": first + torch.arange(m) - torch.tensor([[0], [7], [13]]),
                "kv_heads": kv_heads.value,
            }
            groups.append({name: inputs[name] for name in self.definition.inputs})
        return groups


def _normal(generator: torch.Generator, *shape: int, scale: float = 1.0) -> torch.Tensor:
    return (torch.randn(shape, generator=generator) * scale).bfloat16()


def _layer(workload: Workload, size: dict[str, int], generator: torch.Generator) -> dict[str, Any]:
    """What a layer holds: its weights, their norms' epsilon and the rotary table."""
    eps = workload.inputs["eps"]
    assert isinstance(eps, ScalarValue)
    frequencies = THETA ** -(torch.arange(0, size["rotary"], 2) / size["rotary"])
    angles = torch.arange(PLACES)[:, None] * frequencies
    return {
        **_fp8_linear("qkv_proj", size["qkv"], size["n"], generator),
        **_fp8_linear("index_qk_proj", size["iqk"], size["n"], generator),
        "q_norm_weight": _normal(generator, size["d"], scale=0.1),
        "k_norm_weight": _normal(generator, size["d"], scale=0.1),
        "index_q_norm_weight": _normal(generator, size["e"], scale=0.1),
        "index_k_norm_weight": _normal(generator, size["e"], scale=0.1),
        "eps": eps.value,
        "cos_sin_cache": torch.cat((angles.cos(), angles.sin()), dim=1),
    }


def _rows(
    step: dict[str, Any], slots: int, ratio: int, generator: torch.Generator
) -> dict[str, torch.Tensor]:
    """Where the step's rows are and write."""
    m = step["m"]
    requests, tokens = torch.zeros(2, m, dtype=torch.int64)  # a row's, and its token's place in the context
    row = 0
    for request, (q, kv) in enumerate(step["requests"], start=1):
        requests[row : row + q], tokens[row : row + q] = request, torch.arange(kv - q, kv)
        row += q
    written = requests > 0
    _, block = torch.unique(requests * PLACES + tokens // ratio, return_inverse=True)
    blocks = torch.randperm(slots // ratio - 1, generator=generator)[: m + 1] + 1
    locations = (blocks[block] * ratio + tokens % ratio) * written
    ring = 2 * ratio  # of each request
    group = (tokens[:, None] - torch.arange(ratio - 1, -1, -1)) % ring
    completed = written & ((tokens + 1) % ratio == 0)
    return {
        "positions": (tokens - torch.tensor([[0], [7], [13]])).clamp(min=0),
        "cache_locations": locations,
        "index_ring_slots": requests * ring + tokens % ring,
        "index_group_slots": (requests[:, None] * ring + group).to(torch.int32),
        "index_write_slots": (locations // ratio * completed).to(torch.int32),
    }


def _cache(shape: tuple[int, ...], dtype: torch.dtype, generator: torch.Generator) -> torch.Tensor:
    cache = torch.empty(shape, dtype=dtype)
    if not torch.cuda.is_available():  # compiling ahead, without one, reads no values
        return cache
    for part in cache.split(AT_ONCE):
        part.copy_(torch.randn(part.shape, generator=generator))
    return cache


def _fp8_linear(name: str, outputs: int, n: int, generator: torch.Generator) -> dict[str, torch.Tensor]:
    """An FP8 weight with a scale a row, a row's largest magnitude at 448, as Quark quantizes N(0, 1 / n)."""
    weight = torch.randn(outputs, n, generator=generator) * n**-0.5
    scale = weight.abs().amax(1, keepdim=True) / 448
    codes = (weight / scale).to(torch.float8_e4m3fn)
    tiles = codes.reshape(outputs // TILE, TILE, n // TILE, TILE).transpose(1, 2)
    return {f"{name}_weight": tiles.reshape(outputs, n).contiguous(), f"{name}_weight_scale": scale}
