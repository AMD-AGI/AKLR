# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, RangeValue, Tensor, Workload

# the size of an axis a workload gives as a range, the nearest to it the range holds: a server's pools are as
# large as its flags make them, and a step reads and writes one slot and one line of them
POOL_SIZES = {"slots": 6, "lines": 4, "ring_len": 16}
GATE_SPREAD = 0.5  # of a_log and dt_bias about 0: the forget gate's decay then spans most of (e^-5, 1)


class KimiK3KdaInitializer(Initializer):
    """A group for each step of the workload's traces (_steps), shaped as sglang's tensors are.

    A trace is of a model's layers, files beside this one: its first line what it is of, then a line per
    kind of layer, n_blocks, the bank's rows the layer's attention-side read takes.

        {"model": "Kimi-K3", "layers": "..."}
        1
        2

    The weights and the pools are the same in every group; the stream, the bank and the requests' slots and
    lines are each group's own.

    The stream and every bank row are normal, and so is the read's score of each, about: no row takes the
    whole mix. The in-projection's outputs are about normal, its padding rows zero, as sglang pads the
    merged weight. Every slot and line of the pools holds normal values, those a step is to write too, so a
    read of another slot or a write left out shows. A request's slot and line are drawn, each request its
    own.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        names = self.definition.inputs
        axes = {axis.name for arg in names.values() if isinstance(arg, Tensor) for axis in arg.shape}
        n = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        for name, size in POOL_SIZES.items():
            value = workload.axes.get(name)
            if isinstance(value, RangeValue):
                n[name] = min(max(size, value.min), value.max)
        if axes - n.keys():
            raise NotImplementedError(f"a workload that fixes no size of {sorted(axes - n.keys())}")
        if n["requests"] > min(n["slots"], n["lines"]):
            raise ValueError(f"{n}: the pools hold fewer slots or lines than the step has requests")
        # the weights first, then the pools, then the steps in turn: another order gives a seed other groups
        draw = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        held = _weights(n, draw) | _pools(n, draw)
        groups = []
        for n_blocks in _steps(workload):
            group = _step_inputs(n, draw, n_blocks) | held
            groups.append({name: group[name] for name in names})
        return groups


def _normal(draw: torch.Generator, *shape: int) -> torch.Tensor:
    return torch.randn(*shape, generator=draw, device=draw.device)


def _norm_weight(draw: torch.Generator, size: int) -> torch.Tensor:
    return (1 + 0.1 * _normal(draw, size)).to(torch.bfloat16)


def _some(draw: torch.Generator, count: int, among: int) -> torch.Tensor:
    """count different indices below among, int32."""
    return torch.randperm(among, generator=draw, device=draw.device)[:count].to(torch.int32)


def _weights(n: dict[str, int], draw: torch.Generator) -> dict[str, Any]:
    """A layer's weights, the same in every group: n are the sizes of the axes."""
    d_model, d_proj, d_head, heads = n["d_model"], n["d_proj"], n["d_head"], n["heads"]
    weights: dict[str, Any] = {}
    weights["res_proj_weight"] = (_normal(draw, n["one"], d_model) * d_model**-0.5).to(torch.bfloat16)
    weights["res_norm_weight"] = _norm_weight(draw, d_model)
    weights["in_norm_weight"] = _norm_weight(draw, d_model)
    in_proj = _normal(draw, n["in_proj_rows"], d_model) * d_model**-0.5
    in_proj[4 * d_proj + d_head + heads :] = 0
    weights["in_proj_weight"] = in_proj.to(torch.bfloat16)
    weights["fb_weight"] = (_normal(draw, d_proj, d_head) * d_head**-0.5).to(torch.bfloat16)
    weights["conv_weight"] = _normal(draw, n["conv_dim"], n["conv_taps"]) * n["conv_taps"] ** -0.5
    weights["a_log"] = GATE_SPREAD * _normal(draw, n["one"], n["one"], heads, n["one"])
    weights["dt_bias"] = GATE_SPREAD * _normal(draw, d_proj)
    weights["o_norm_weight"] = _norm_weight(draw, d_head)
    return weights


def _pools(n: dict[str, int], draw: torch.Generator) -> dict[str, Any]:
    """The KDA state pools, the same in every group: the committed convolution state and memory of every
    slot, and the windows and rings a step writes a part of, every entry set.
    """
    slots, heads, d_head, ring_len = n["slots"], n["heads"], n["d_head"], n["ring_len"]
    window = _normal(draw, n["lines"], n["steps"], n["conv_hist"], n["conv_dim"])
    return {
        "conv_state": _normal(draw, slots, n["conv_hist"], n["conv_dim"]).to(torch.bfloat16),
        "conv_window": window.to(torch.bfloat16),
        "ssm_state": _normal(draw, slots, heads, d_head, d_head),
        "ring_k": _normal(draw, slots, heads, ring_len, d_head).to(torch.bfloat16),
        "ring_v": _normal(draw, slots, heads, ring_len, d_head).to(torch.bfloat16),
        "ring_g": _normal(draw, slots, heads, ring_len, d_head),
        "ring_beta": _normal(draw, slots, heads, ring_len),
    }


def _step_inputs(n: dict[str, int], draw: torch.Generator, n_blocks: int) -> dict[str, Any]:
    """What a step gives the layer: the stream, the bank and how much of it is set, and each request's slot
    of the state pools and line of the windows.
    """
    return {
        "prefix": _normal(draw, n["rows"], n["d_model"]).to(torch.bfloat16),
        "bank": _normal(draw, n["rows"], n["bank_rows"], n["d_model"]).to(torch.bfloat16),
        "n_blocks": n_blocks,
        "cache_indices": _some(draw, n["requests"], n["slots"]),
        "window_indices": _some(draw, n["requests"], n["lines"]),
    }


def _steps(workload: Workload) -> list[int]:
    """The steps the workload is made at, each its n_blocks: every step of its traces, files beside this."""
    if not workload.traces:
        raise NotImplementedError("each kind of layer, its n_blocks, is in a trace")
    steps: list[int] = []
    for trace in workload.traces:
        lines = (Path(__file__).parent / trace).read_text().splitlines()
        _, *its_steps = (json.loads(line) for line in lines if line.strip())
        steps += [int(n_blocks) for n_blocks in its_steps]
    return steps
