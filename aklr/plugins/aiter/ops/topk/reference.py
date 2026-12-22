# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from collections.abc import Iterator
from typing import Any

import torch

from aklr.core.operator import Correctness, EqualCriterion, Reference


def _rows(
    logits: torch.Tensor,
    next_n: int,
    seq_lens: torch.Tensor,
    num_rows: int,
    stride0: int,
    stride1: int,
    row_starts: torch.Tensor | None,
) -> Iterator[torch.Tensor]:
    lengths = seq_lens.tolist()
    if row_starts is None:
        plane = logits.as_strided((num_rows, logits.shape[1]), (stride0, stride1))
    else:
        flat = logits.view(-1)
        starts = row_starts.tolist()
    for row in range(num_rows):
        request, offset = divmod(row, next_n)
        length = max(0, lengths[request] - next_n + offset + 1)
        if row_starts is None:
            yield plane[row, :length]
        else:
            yield flat[starts[row] : starts[row] + length]


def _keys(scores: torch.Tensor) -> torch.Tensor:
    """Ascending radix keys rank larger FP32 scores first, including +0 before -0."""
    bits = scores.view(torch.int32).long() & 0xFFFFFFFF
    return torch.where(bits >> 31 == 1, bits, bits ^ 0x7FFFFFFF)


def _output_rows(buffer: torch.Tensor, num_rows: int, k: int) -> torch.Tensor:
    """Each query writes k consecutive entries, leaving any spare capacity untouched."""
    return buffer.view(-1)[: num_rows * k].view(num_rows, k)


class TopKPerRowDecodeReference(Reference):
    """Rank valid columns only; stable results choose smaller indices on ties and emit in index order."""

    criteria = {"indices": {torch.int32: EqualCriterion()}, "values": {torch.float32: EqualCriterion()}}

    def run(
        self,
        logits: torch.Tensor,
        next_n: int,
        seqLens: torch.Tensor,
        indices: torch.Tensor,
        numRows: int,
        stride0: int,
        stride1: int,
        k: int = 2048,
        stable: bool = False,
        values: torch.Tensor | None = None,
        *,
        row_starts: torch.Tensor | None = None,
        plane_width: int | None = None,
    ) -> None:
        if numRows <= 0:
            return
        index_buffer = indices.contiguous()
        value_buffer = values.contiguous() if values is not None else None
        output = _output_rows(index_buffer, numRows, k).fill_(-1)
        scores_out = None
        if value_buffer is not None:
            scores_out = _output_rows(value_buffer, numRows, k).fill_(-torch.inf)
        rows = _rows(logits, next_n, seqLens, numRows, stride0, stride1, row_starts)
        for row, scores in enumerate(rows):
            selected = _keys(scores).argsort(stable=True)[:k]
            if stable:
                selected = selected.sort().values
            output[row, : len(selected)] = selected
            if scores_out is not None:
                scores_out[row, : len(selected)] = scores[selected]
        if index_buffer is not indices:
            indices.copy_(index_buffer)
        if values is not None and value_buffer is not None and value_buffer is not values:
            values.copy_(value_buffer)

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """Unstable top-k may permute the result and choose different columns tied at the cutoff."""
        got, want = actual["indices"], expected["indices"]
        num_rows, k = expected["numRows"], expected["k"]
        if (
            expected["stable"]
            or num_rows <= 0
            or not isinstance(got, torch.Tensor)
            or got.shape != want.shape
            or got.dtype != want.dtype
            or got.device != want.device
        ):
            return super().check(actual, expected)
        rows = _rows(
            expected["logits"],
            expected["next_n"],
            expected["seqLens"],
            num_rows,
            expected["stride0"],
            expected["stride1"],
            expected["row_starts"],
        )
        got_rows = _output_rows(got.contiguous(), num_rows, k)
        indices = want.clone(memory_format=torch.contiguous_format)
        index_rows = _output_rows(indices, num_rows, k)
        values = expected["values"]
        if values is not None:
            values = values.clone(memory_format=torch.contiguous_format)
            value_rows = _output_rows(values, num_rows, k)
        for row, scores in enumerate(rows):
            count = min(len(scores), k)
            chosen = got_rows[row, :count].long()
            if (chosen < 0).any() or (chosen >= len(scores)).any() or chosen.unique().numel() != count:
                continue
            selected = scores[chosen]
            ranked = scores[index_rows[row, :count].long()]
            if torch.equal(_keys(selected).sort().values, _keys(ranked)):
                index_rows[row, :count] = chosen
                if values is not None:
                    value_rows[row, :count] = selected
        return super().check(actual, expected | {"indices": indices, "values": values})
