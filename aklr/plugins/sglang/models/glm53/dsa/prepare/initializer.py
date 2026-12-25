# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Workload
from aklr.plugins.sglang.models.glm53.dsa.layout import FP8, FP8_MAX, PAGE, fp8_weight

THETA = 8e6  # rope_theta
PLACES = 1048576  # max_position_embeddings
ENTRIES_AT_ONCE = 2**20  # of the KV cache, drawn at a time


class Glm53DsaPrepareInitializer(Initializer):
    """Steps of the workload's traces, which are files beside this one:

        {"description": "...", "slots": 3120768, "steps": [{"rows": 24, "requests": [[6, 70116], [6, 135]]}]}

    slots is the size of the server's KV cache. A request [q, kv] has q rows, the last tokens of its context
    of kv. rows is the size of the CUDA graph the step runs in, if it runs in one. The rows past the requests'
    are then what sglang pads a graph with: they are at position 0 and write slot 0.

    A request writes to pages of its own, never to page 0, as in sglang's pool. Hidden states are N(0, 1). A
    linear's weights are N(0, 1 / inputs), and a block's are up to 8 times smaller, so that a block at another
    one's scale shows. What the caches hold before is random.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        layer: dict[str, Any] = {
            name: value.value for name, value in workload.inputs.items() if isinstance(value, ScalarValue)
        }
        layer |= _rotary_tables(sizes["pairs"]) | _weights(sizes, generator)
        if "index_dim" in sizes:
            layer |= _index_weights(sizes, generator)
        groups = []
        for name in workload.traces:
            trace = json.loads((Path(__file__).parent / name).read_text())
            layer |= _caches(trace["slots"], sizes, generator)
            for step in trace["steps"]:
                hidden_states = torch.randn(step["rows"], sizes["n"], generator=generator).bfloat16()
                inputs = layer | _places(step, trace["slots"], generator) | {"hidden_states": hidden_states}
                groups.append({name: inputs[name] for name in self.definition.inputs})
        return groups


def _rotary_tables(pairs: int) -> dict[str, torch.Tensor]:
    angles = torch.arange(PLACES)[:, None, None, None] * THETA ** -(torch.arange(pairs) / pairs)
    return {"cos_cache": angles.cos().bfloat16(), "sin_cache": angles.sin().bfloat16()}


def _weights(sizes: dict[str, int], generator: torch.Generator) -> dict[str, torch.Tensor]:
    heads, nope, latent = (sizes[name] for name in ("heads", "nope", "latent"))
    w_kc = torch.randn(heads, latent, nope, generator=generator) * nope**-0.5
    w_scale = w_kc.abs().amax() / FP8_MAX
    return {
        **_linear("qkv_a_proj", sizes["qkv_a"], sizes["n"], generator),
        "q_a_layernorm_weight": _around(1, sizes["q_lora"], generator),
        "kv_a_layernorm_weight": _around(1, latent, generator),
        **_linear("q_b_proj", sizes["q_b"], sizes["q_lora"], generator),
        "w_kc": (w_kc / w_scale).to(FP8).transpose(1, 2),
        "w_scale": w_scale,
    }


def _index_weights(sizes: dict[str, int], generator: torch.Generator) -> dict[str, torch.Tensor]:
    n = sizes["n"]
    return {
        **_linear("wq_b", sizes["wq_b"], sizes["q_lora"], generator),
        **_linear("wk", sizes["index_dim"], n, generator),
        "weights_proj_weight": (
            torch.randn(sizes["index_heads"], n, generator=generator) * n**-0.5
        ).bfloat16(),
        "k_norm_weight": _around(1, sizes["index_dim"], generator),
        "k_norm_bias": _around(0, sizes["index_dim"], generator),
    }


def _linear(name: str, outputs: int, inputs: int, generator: torch.Generator) -> dict[str, torch.Tensor]:
    """The weight and the scales of an FP8 linear, by the names the operators have for them."""
    weight, scale = fp8_weight(torch.randn(outputs, inputs, generator=generator) * inputs**-0.5)
    scale *= torch.exp2(-3 * torch.rand(scale.shape, generator=generator))
    return {f"{name}_weight": weight, f"{name}_weight_scale_inv": scale}


def _around(mean: float, size: int, generator: torch.Generator) -> torch.Tensor:
    """The weight or the bias of a norm."""
    return (mean + 0.1 * torch.randn(size, generator=generator)).bfloat16()


def _caches(slots: int, sizes: dict[str, int], generator: torch.Generator) -> dict[str, torch.Tensor]:
    kv_cache = torch.empty(slots, 1, sizes["d_kv"], dtype=FP8)
    for entries in kv_cache.split(ENTRIES_AT_ONCE):
        entries.copy_(torch.randn(entries.shape, generator=generator))
    if "page_bytes" not in sizes:
        return {"kv_cache": kv_cache}
    shape = (slots // PAGE, sizes["page_bytes"])
    index = torch.randint(256, shape, dtype=torch.uint8, generator=generator)
    return {"kv_cache": kv_cache, "index_k_cache": index}


def _places(step: dict[str, Any], slots: int, generator: torch.Generator) -> dict[str, torch.Tensor]:
    """Each row's position in its context, and the slot it writes."""
    positions, written = torch.zeros(2, step["rows"], dtype=torch.int64)
    pages = torch.randperm(slots // PAGE - 1, generator=generator) + 1
    row = 0
    for q, kv in step["requests"]:
        tokens = torch.arange(kv - q, kv)
        own, pages = pages[: q // PAGE + 2], pages[q // PAGE + 2 :]
        positions[row : row + q] = tokens
        written[row : row + q] = own[tokens // PAGE - tokens[0] // PAGE] * PAGE + tokens % PAGE
        row += q
    return {"positions": positions, "out_cache_loc": written}
