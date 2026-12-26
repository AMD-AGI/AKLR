# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, TensorValue, Workload

ALIGNMENT = 16  # vLLM pads the input projection's rows to a multiple of this
TILE = 16  # the rows and columns of a tile of AITER's shuffle_weight
CHUNK = 64  # tokens: vLLM keeps a state at a multiple of these


class KimiK3KDACoreInitializer(Initializer):
    """One group of inputs a pool of the workload's traces, which say how many slots a pool has past the null
    slot and the tokens' own, and how many bf16 words a slot has past its states. Those of Kimi-K3.1's pool,
    which the DSA layers share, put the states half a row of 128 float32 off whole rows, as 128 words do:

        {"spare_slots": 1, "gap": 128}

    Every token's slot is its own, drawn from 1 on, and the accepted counts are drawn from 1 to a request's
    tokens. The rows, the states, the bias and the taps are N(0, 1), the weight of f_b_proj N(0, 1 / fan-in),
    A_log the log of 1 to 16 drawn evenly, as KDA starts from, and the norm's weight 1 + N(0, 0.1).
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if not workload.traces:
            raise NotImplementedError("how many slots a state pool has is in a trace")
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        draw = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        scalars = {name: v.value for name, v in workload.inputs.items() if isinstance(v, ScalarValue)}
        groups = []
        for trace in workload.traces:
            for line in (Path(__file__).parent / trace).read_text().splitlines():
                made = self._projections(sizes, draw) | _held(sizes, json.loads(line), draw) | scalars
                groups.append({name: made[name] for name in self.definition.inputs})
        return groups

    def _projections(self, sizes: dict[str, int], draw: torch.Generator) -> dict[str, torch.Tensor]:
        projection, d = sizes["projection"], sizes["d"]
        weight = torch.randn(projection, d, generator=draw) / d**0.5
        return {
            "projected": torch.randn(sizes["m"], sizes["columns"], generator=draw).to(torch.bfloat16),
            "f_b_weight": weight.to(torch.bfloat16),
        }


class KimiK3KDAPreInitializer(KimiK3KDACoreInitializer):
    """As KimiK3KDACoreInitializer's; the rows of the residual are N(0, 1) too, its scores' weight and the
    input projection's N(0, 1 / fan-in), and its norms' weights 1 + N(0, 0.1).
    """

    def _projections(self, sizes: dict[str, int], draw: torch.Generator) -> dict[str, torch.Tensor]:
        m, h, projection, d = (sizes[name] for name in ("m", "h", "projection", "d"))
        made = {
            "prefix": torch.randn(m, h, generator=draw),
            "delta": torch.randn(m, h, generator=draw),
            "blocks": torch.randn(m, sizes["b"], h, generator=draw),
            "res_norm_weight": 1 + 0.1 * torch.randn(h, generator=draw),
            "res_qk_weight": torch.randn(h, generator=draw) / h**0.5,
            "input_norm_weight": 1 + 0.1 * torch.randn(h, generator=draw),
            "f_b_weight": torch.randn(projection, d, generator=draw) / d**0.5,
        }
        in_weight = torch.randn(sizes["columns"], h, generator=draw) / h**0.5
        return {name: values.to(torch.bfloat16) for name, values in made.items()} | self._in(in_weight)

    def _in(self, weight: torch.Tensor) -> dict[str, torch.Tensor]:
        """The input projection's inputs."""
        return {"in_weight": weight.to(torch.bfloat16)}


class KimiK3KDAPreFp8Initializer(KimiK3KDAPreInitializer):
    """As KimiK3KDAPreInitializer's, the input projection's weight quantized as vLLM does it at loading: each
    row by its largest magnitude, then in the tiles of AITER's shuffle_weight.
    """

    def _in(self, weight: torch.Tensor) -> dict[str, torch.Tensor]:
        rows, columns = weight.shape
        scale = weight.abs().amax(-1, keepdim=True) / torch.finfo(torch.float8_e4m3fn).max
        tiles = (weight / scale).to(torch.float8_e4m3fn).view(rows // TILE, TILE, columns // TILE, TILE)
        return {"in_weight": tiles.transpose(1, 2).reshape(rows, columns), "in_scale": scale}


class KimiK3KDAVerifyInitializer(KimiK3KDACoreInitializer):
    """As KimiK3KDACoreInitializer's: q, k and v, the output gate and beta are columns of one projection's
    rows, and g is as wide as f_b_proj makes it of rows and a weight like that one's.
    core_attn_out starts as NaN.
    """

    def _projections(self, sizes: dict[str, int], draw: torch.Generator) -> dict[str, torch.Tensor]:
        rows, projection, heads, d = (sizes[name] for name in ("m", "projection", "heads", "d"))
        columns = -(-(4 * projection + d + heads) // ALIGNMENT) * ALIGNMENT
        projected = torch.randn(rows, columns, generator=draw).to(torch.bfloat16)
        used = projected[:, : 4 * projection + d + heads]
        mixed_qkv, output_gate, _, beta = used.split((3 * projection, projection, d, heads), dim=-1)
        g = torch.randn(rows, projection, generator=draw).to(torch.bfloat16)
        return {
            "mixed_qkv": mixed_qkv,
            "g": g,
            "beta": beta,
            "output_gate": output_gate,
            "core_attn_out": torch.full((rows, projection), torch.nan, dtype=torch.bfloat16),
        }


class KimiK3KDAWindowsInitializer(Initializer):
    """The drawing of KimiK3KDACoreInitializer: g as what f_b_proj makes, small, so that dt_bias and A_log set
    how long a channel keeps its state. A trace's line is a call: its axes, and the float32 words between the
    recurrent states of two slots, which are the convolution's.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        return [self._call(point, seed) for point in _points(workload)]

    def _call(self, point: dict[str, Any], seed: int) -> dict[str, Any]:
        draw = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        m, requests = point["m"], point["requests"]
        order = torch.randperm(point["slots"] - 1, generator=draw) + 1
        call = _recurrence(point, draw) | {
            "state_indices": order[:m].int(),
            "num_accepted_tokens": torch.randint(1, m // requests + 1, (requests,), generator=draw).int(),
            "convolved": torch.randn(m, 3 * point["projection"], generator=draw).to(torch.bfloat16),
            "lower_bound": point["lower_bound"],
        }
        return {name: call[name] for name in self.definition.inputs}


class KimiK3KDAPrefillInitializer(KimiK3KDAWindowsInitializer):
    """As the windows'. The requests share the tokens evenly, and every second one starts from its slot's
    state. With checkpoints, each request keeps its state at the last multiple of 64 inside it.
    """

    def _call(self, point: dict[str, Any], seed: int) -> dict[str, Any]:
        draw = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        m, requests, heads = point["m"], point["requests"], point["heads"]
        order = (torch.randperm(point["slots"] - 1, generator=draw) + 1).int()
        starts = torch.arange(requests + 1) * m // requests
        made = _recurrence(point, draw)
        q, k, v = (torch.randn(m, heads, point["d"], generator=draw).to(torch.bfloat16) for _ in "qkv")
        call = made | {
            "q": q,
            "k": k,
            "v": v,
            "g": made["g"].view(q.shape),
            "state_indices": order[:requests],
            "has_initial_state": torch.arange(requests) % 2 == 0,
            "starts": starts.int(),
            "lower_bound": point["lower_bound"],
            "out": torch.zeros_like(q),
            "checkpoint_offsets": None,
            "checkpoint_indices": None,
        }
        if point["checkpoint_offsets"] is not None:
            call["checkpoint_offsets"] = ((starts.diff() - 1) // CHUNK * CHUNK).int()
            call["checkpoint_indices"] = order[requests : 2 * requests]
        return {name: call[name] for name in self.definition.inputs}


def _recurrence(point: dict[str, Any], draw: torch.Generator) -> dict[str, torch.Tensor]:
    """The gates, their weights and the recurrent states."""
    m, heads, projection, d = (point[name] for name in ("m", "heads", "projection", "d"))
    pool = torch.randn(point["slots"], projection * d + point["gap"], generator=draw)
    beta = torch.randn(m, heads + ALIGNMENT, generator=draw).to(torch.bfloat16)
    return {
        "g": (torch.randn(m, projection, generator=draw) / d**0.5).to(torch.bfloat16),
        "beta": beta[:, :heads],  # columns of the input projection's rows
        "recurrent": pool[:, : projection * d].unflatten(1, (projection, d)),
        "a_log": (1 + 15 * torch.rand(heads, generator=draw)).log(),
        "dt_bias": torch.randn(projection, generator=draw),
    }


def _points(workload: Workload) -> list[dict[str, Any]]:
    """The axes and the scalars of each test call, and the dtypes of its tensors: the workload's, with the
    axes of a line of its traces.
    """
    fixed: dict[str, Any] = {n: v.size for n, v in workload.axes.items() if isinstance(v, FixedValue)}
    fixed |= {name: v.value for name, v in workload.inputs.items() if isinstance(v, ScalarValue)}
    fixed |= {name: v.dtype for name, v in workload.inputs.items() if isinstance(v, TensorValue)}
    lines = [
        line for trace in workload.traces for line in (Path(__file__).parent / trace).read_text().splitlines()
    ]
    return [json.loads(line) | fixed for line in lines]


def _held(sizes: dict[str, int], pool: dict[str, int], draw: torch.Generator) -> dict[str, torch.Tensor]:
    """The states, the weights and each token's slot."""
    rows, requests, heads, d = (sizes[name] for name in ("m", "requests", "heads", "d"))
    slots, slot_rows = 1 + rows + pool["spare_slots"], sizes["slot_rows"]
    conv_words = (slot_rows - 2 * heads * d) * d
    conv = torch.randn(slots, conv_words, generator=draw).to(torch.bfloat16)
    recurrent = torch.randn(slots, heads * d * d, generator=draw).view(torch.bfloat16)
    states = torch.cat((conv, recurrent, conv.new_zeros(slots, pool["gap"])), dim=-1)
    order = torch.randperm(slots - 1, generator=draw, device=draw.device) + 1
    return {
        "states": states[:, : slot_rows * d].unflatten(-1, (slot_rows, d)),
        "conv_weight": torch.randn(sizes["qkv"], sizes["taps"], generator=draw),
        "a_log": (1 + 15 * torch.rand(heads, generator=draw)).log(),
        "dt_bias": torch.randn(sizes["projection"], generator=draw),
        "norm_weight": (1 + 0.1 * torch.randn(d, generator=draw)).to(torch.bfloat16),
        "state_indices": order[:rows].int(),
        "num_accepted_tokens": torch.randint(1, rows // requests + 1, (requests,), generator=draw).int(),
    }
