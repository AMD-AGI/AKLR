# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
import math
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, Scalar, ScalarValue, TensorValue, Workload


def _cast(values: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """The values in the dtype. Raises ValueError for a dtype that loses them: N(0, 1) values are mostly
    zeros in one of integers, which would pass a wrong kernel, and an index may be too large for its own.
    """
    cast = values.to(dtype)
    if values.is_floating_point():
        kept = dtype.is_floating_point
    else:
        kept = torch.equal(cast.to(values.dtype), values)
    if not kept:
        raise ValueError(f"{dtype} does not hold the values made for it")
    return cast


def _pack(parts: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The tensors as views of one row a token, each after the one before; as they are where their dtypes
    differ.
    """
    if len({part.dtype for part in parts.values()}) > 1:
        return parts
    rows = torch.cat([part.flatten(2) for part in parts.values()], dim=2)
    _, tokens, width = rows.shape
    views, offset = {}, 0
    for name, part in parts.items():
        # not a split: with one token a batch, its stride from token to token would not be the row's
        strides = (tokens * width, width, part.shape[3], 1)
        views[name] = rows.as_strided(part.shape, strides, offset)
        offset += part.shape[2] * part.shape[3]
    return views


def _make_parameters(
    sizes: dict[str, Any], heads: int, generator: torch.Generator
) -> dict[str, torch.Tensor]:
    """The weights of the gate, the convolution and the norm; those whose axes are not given left out."""
    parameters = {"A_log": torch.randn(heads, generator=generator) / 10}
    if "bias_values" in sizes:
        parameters["dt_bias"] = torch.randn(sizes["bias_values"], generator=generator) / 10
    if "taps" in sizes:
        shape = (sizes["conv_parts"], sizes["taps"], sizes["part_channels"])
        parameters["conv_weight"] = torch.randn(shape, generator=generator) / math.sqrt(sizes["taps"])
    parameters["norm_weight"] = 0.5 + torch.rand(sizes["v_dim"], generator=generator)
    return parameters


def _make_states(sizes: dict[str, Any], generator: torch.Generator) -> dict[str, torch.Tensor]:
    """The states whose axes are given, those of the convolution stored an input after another."""
    state = (sizes["v_heads"], *(sizes.get(name, 0) for name in ("state_rows", "state_columns")))
    states = {}
    if "n_slots" in sizes:
        states["initial_state"] = torch.randn(sizes["n_slots"], *state, generator=generator) / 10
    if "out_slots" in sizes:
        states["state_out"] = torch.zeros(sizes["out_slots"], *state)
    if "conv_slots" in sizes:
        shape = (sizes["conv_slots"], sizes["conv_columns"], sizes["channels"])
        states["conv_state"] = torch.randn(shape, generator=generator).transpose(1, 2)
    return states


def _make_table(sizes: dict[str, Any], generator: torch.Generator) -> torch.Tensor:
    """The slot of each token of each sequence, none twice; the same for a sequence's tokens where there are
    too few slots for that. Slot 0 is left for padding. Without a state there are slots enough.
    """
    rows, columns = sizes["index_rows"], sizes["index_columns"]
    held = [sizes[name] for name in ("n_slots", "conv_slots") if name in sizes]
    slots = min(held, default=1 + rows * columns)
    order = 1 + torch.randperm(slots - 1, generator=generator, device=generator.device)
    if slots > rows * columns:
        return order[: rows * columns].view(rows, columns)
    if slots <= rows:
        raise ValueError(f"{rows} sequences need a slot each past slot 0, of {slots}")
    return order[:rows, None].repeat(1, columns)


def _add_padded_group(group: dict[str, Any], guarded: bool) -> list[dict[str, Any]]:
    """The group, and where slots of padding are looked for one with its first sequence padded."""
    if not guarded or group["ssm_state_indices"].shape[0] < 2:
        return [group]
    padded = group["ssm_state_indices"].clone()
    padded[0] = 0
    return [group, group | {"ssm_state_indices": padded}]


def _complete_inputs(
    initializer: Initializer, group: dict[str, Any], point: dict[str, Any]
) -> dict[str, Any]:
    """The group with every input in order: what the point writes, what was made, then the defaults."""
    inputs = initializer.definition.inputs
    written = {name: value for name, value in point.items() if isinstance(inputs.get(name), Scalar)}
    return {name: (group | written).get(name, getattr(arg, "default", None)) for name, arg in inputs.items()}


def _make_sequence_lengths(total: int, parts: int, most: int) -> list[int]:
    """total in parts, the first some twice as large as the others, but no more than most where it can be."""
    first = total if parts == 1 else min(total, -(-2 * total // (parts + 1)), most)
    each, larger = divmod(total - first, max(parts - 1, 1))
    return [first, *(each + (i < larger) for i in range(parts - 1))]


def _read_dtypes(workload: Workload) -> dict[str, torch.dtype | None]:
    return {name: value.dtype for name, value in workload.inputs.items() if isinstance(value, TensorValue)}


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


class FusedRecurrentKdaInitializer(Initializer):
    """N(0, 1) tokens, q, k and v views of rows of all three where they go through the convolution. What a
    switch of the kernel would do is done here where it is off: q and k are of norm 1, g the log of a
    sigmoid and beta one. Sequences of cu_seqlens are of uneven lengths, as far as ssm_state_indices has a
    column for each token; each has slots of its own past slot 0, one a token where there are enough. With
    pad_slot_guard and more than one sequence, a second group has its first sequence padded.

    A trace is a JSON list of points, each an object that names every axis the workload leaves open and the
    scalars that are not at their default. An optional tensor that the workload does not name is not passed;
    the dtype of one that it does not name is else bf16.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        dtypes = _read_dtypes(workload)
        groups = []
        for point in _read_points(workload):
            batch, tokens, value_heads = (point[name] for name in ("batch", "n_tokens", "v_heads"))
            query = (point["heads"], point["k_dim"])
            sizes: dict[str, tuple[int, ...]] = {"q": query, "k": query, "v": (value_heads, point["v_dim"])}
            sizes |= {"g": (value_heads, point["k_dim"]), "beta": (point["beta_values"],)}
            values = {
                name: torch.randn(batch, tokens, *size, generator=generator) for name, size in sizes.items()
            }
            if not point.get("use_qk_l2norm_in_kernel"):
                values |= {name: torch.nn.functional.normalize(values[name], dim=-1) for name in ("q", "k")}
            if not point.get("use_gate_in_kernel"):
                values["g"] = torch.nn.functional.logsigmoid(values["g"])
            if not point.get("use_beta_sigmoid_in_kernel"):
                values["beta"] = values["beta"].sigmoid()
            group: dict[str, Any] = {
                name: _cast(value, dtypes.get(name) or torch.bfloat16) for name, value in values.items()
            }
            if dtypes.get("conv_state") is not None:
                group |= _pack({name: group[name] for name in ("q", "k", "v")})
            lengths = [tokens] * batch
            if (dtype := dtypes.get("cu_seqlens")) is not None:
                lengths = _make_sequence_lengths(
                    tokens, point["n_offsets"] - 1, point.get("index_columns", tokens)
                )
                offsets = torch.tensor([0, *lengths]).cumsum(0)
                group["cu_seqlens"] = _cast(offsets, dtype)
            optional = _make_parameters(point, value_heads, generator) | _make_states(point, generator)
            if dtypes.get("ssm_state_indices") is not None:
                if max(lengths) > point["index_columns"]:
                    raise ValueError(f"{max(lengths)} tokens need a slot each, of {point['index_columns']}")
                optional["ssm_state_indices"] = _make_table(point, generator)
            if dtypes.get("num_accepted_tokens") is not None:
                most = point["index_columns"]
                optional["num_accepted_tokens"] = torch.randint(
                    1, most + 1, (point["accepted_rows"],), generator=generator
                )
            shape = (batch, tokens, value_heads, point["v_dim"])
            optional |= {"out": torch.zeros(shape), "out_gate": torch.randn(shape, generator=generator)}
            group |= {
                name: _cast(value, dtype)
                for name, value in optional.items()
                if (dtype := dtypes.get(name)) is not None
            }
            groups += _add_padded_group(
                _complete_inputs(self, group, point), bool(point.get("pad_slot_guard"))
            )
        return groups


class FusedRecurrentKdaPackedDecodeInitializer(Initializer):
    """N(0, 1) rows, each with a slot of its own past slot 0. Where there is more than one row, a second
    group has its first one padded.

    A trace is a JSON list of points, each an object that names every axis the workload leaves open;
    lower_bound may be left out of both, and is then None, and norm_eps, then 1e-5. The dtypes the workload
    does not name are bf16 for the tokens and conv_state, int32 for the slots and fp32 for the others.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        dtypes = _read_dtypes(workload)
        groups = []
        for point in _read_points(workload):
            rows, heads, columns = (point[name] for name in ("n_rows", "heads", "k_dim"))
            tokens = {
                "mixed_qkv": torch.randn(rows, point["row_values"], generator=generator),
                "g": torch.randn(rows, heads, columns, generator=generator),
                "beta": torch.randn(rows, point["beta_values"], generator=generator),
                "out_gate": torch.randn(rows, heads, columns, generator=generator),
                "out": torch.zeros(rows, heads, columns),
            }
            square = point | {"state_rows": columns, "state_columns": columns, "v_heads": heads}
            made = _make_parameters(point | {"v_dim": columns}, heads, generator)
            made |= _make_states(square, generator)
            tokens["conv_state"] = made.pop("conv_state")
            table = _make_table(point | {"index_rows": rows, "index_columns": 1}, generator)
            group: dict[str, Any] = {
                name: _cast(value, dtypes.get(name) or torch.bfloat16) for name, value in tokens.items()
            }
            group |= {
                name: _cast(value, dtype)
                for name, value in made.items()
                if (dtype := dtypes.get(name, torch.float32)) is not None
            }
            group["ssm_state_indices"] = _cast(table[:, 0], dtypes.get("ssm_state_indices") or torch.int32)
            group["norm_eps"] = 1e-5
            groups += _add_padded_group(_complete_inputs(self, group, point), guarded=True)
        return groups
