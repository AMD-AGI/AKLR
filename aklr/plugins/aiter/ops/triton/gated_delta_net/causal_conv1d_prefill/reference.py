# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Correctness, Reference
from aklr.core.operator.criteria import (
    BF16_TOLERANCE,
    FP16_TOLERANCE,
    FP32_TOLERANCE,
    Criterion,
    EqualCriterion,
)

_FLOATS: dict[torch.dtype, Criterion] = {
    torch.bfloat16: BF16_TOLERANCE,
    torch.float16: FP16_TOLERANCE,
    torch.float32: FP32_TOLERANCE,
    torch.float64: FP32_TOLERANCE,  # computed in float32
}
_COPIED: dict[torch.dtype, Criterion] = dict.fromkeys(_FLOATS, EqualCriterion())


def _read_sequences(
    query_start_loc: torch.Tensor, cache_indices: torch.Tensor | None, pad_slot_id: int | None
) -> list[tuple[int, int, int, int]]:
    """Each sequence that is not empty or skipped: its number, first token, end and state line."""
    offsets = query_start_loc.tolist()
    count = len(offsets) - 1
    lines = list(range(count)) if cache_indices is None else cache_indices.tolist()
    return [
        (sequence, offsets[sequence], offsets[sequence + 1], lines[sequence])
        for sequence in range(count)
        if offsets[sequence] < offsets[sequence + 1] and lines[sequence] != pad_slot_id
    ]


class CausalConv1dSplitQkvReference(Reference):
    """The convolution from its definition, sequence by sequence, in float32."""

    criteria = {
        "conv_states": _COPIED,  # inputs, moved
        "q": _FLOATS,
        "k": _FLOATS,
        "v": _FLOATS,
    }

    def run(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        conv_states: torch.Tensor,
        query_start_loc: torch.Tensor,
        k_dim: int,
        v_dim: int,
        cache_indices: torch.Tensor | None = None,
        has_initial_state: torch.Tensor | None = None,
        activation: str | None = "silu",
        pad_slot_id: int | None = -1,
        block_m: int = 64,
        block_n: int = 32,
        num_warps: int = 4,
        metadata: object = None,
        preserve_input_dtype: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out_dtype = x.dtype if preserve_input_dtype else conv_states.dtype
        inputs = x.to(conv_states.dtype)
        convolved = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
        lookback = weight.shape[1] - 1
        resumes = None if has_initial_state is None else has_initial_state.tolist()
        for sequence, start, end, line in _read_sequences(query_start_loc, cache_indices, pad_slot_id):
            state = conv_states[line, :, :lookback]
            if state.shape[1] < lookback:
                raise ValueError(f"a state line has room for {state.shape[1]} inputs, it needs {lookback}")
            before = state if resumes is not None and resumes[sequence] else torch.zeros_like(state)
            window = torch.cat((before, inputs[:, start:end]), dim=1)
            taps = window.float().unfold(1, lookback + 1, 1)
            convolved[:, start:end] = (taps * weight.float()[:, None]).sum(dim=-1)
            state.copy_(window[:, -lookback:])
        if bias is not None:
            convolved += bias.float()[:, None]
        if activation in ("silu", "swish"):
            convolved = torch.nn.functional.silu(convolved)
        rows = convolved.T.to(conv_states.dtype).to(out_dtype)
        q, k, v = rows.split((k_dim, k_dim, v_dim), dim=1)
        return q.contiguous(), k.contiguous(), v.contiguous()

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference's, without the rows of skipped sequences, which are not written. q, k and v are
        rounded to conv_states' dtype before they are returned, so in a finer one they are judged as in it.
        """
        sequences = _read_sequences(
            expected["query_start_loc"], expected["cache_indices"], expected["pad_slot_id"]
        )
        written = torch.zeros(expected["x"].shape[1], dtype=torch.bool, device=expected["x"].device)
        for _, start, end, _ in sequences:
            written[start:end] = True
        actual, expected = dict(actual), dict(expected)
        for name in ("q", "k", "v"):
            got, want = actual[name], expected[name]
            if (got.shape, got.dtype, got.device) != (want.shape, want.dtype, want.device):
                continue  # wrong whatever its values, as Reference's check then says
            coarser = max(want.dtype, expected["conv_states"].dtype, key=lambda dtype: torch.finfo(dtype).eps)
            actual[name], expected[name] = (
                rows.where(written[:, None], 0).to(coarser) for rows in (got, want)
            )
        return super().check(actual, expected)
