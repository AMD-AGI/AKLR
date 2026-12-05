# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""How a serving trace's steps become ``dsa_topk_transform`` calls (``aklr.core.validation.traces``)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from aklr.core.validation.traces import TraceOp

if TYPE_CHECKING:
    import torch


def row_kv(call: dict[str, Any]) -> list[int]:
    """Each row's keys: row t of a request's T sees kv - T + 1 + t."""
    t = call["rows_per_request"]
    return [k - t + 1 + r for k in call["kv"] for r in range(t)]


class DsaTopkTransformTrace(TraceOp, name="dsa_topk_transform"):
    """sglang's DSA indexer top-k in a target verify, a step whose every request is ``draft_tokens`` rows:
    its scores and page table are as wide as the server's page table."""

    def calls(self, header, steps) -> Iterator[dict[str, Any]]:
        t, width = header["draft_tokens"], header["table_pages"] * header["page_size"]
        for seqs in steps:
            if all(q == t for q, _ in seqs):
                if max(k for _, k in seqs) > width:
                    raise ValueError(
                        f"a request of {max(k for _, k in seqs)} keys, the page table {width} wide"
                    )
                n = len(seqs)
                axes = {
                    "n_tokens": n * t,
                    "n_seqs": n,
                    "n_starts": n + 1,
                    "n_candidates": width,
                    "n_slots": width,
                }
                yield {"axes": axes, "rows_per_request": t, "kv": [k for _, k in seqs]}

    def work(self, call) -> int:
        """Keys attended, summed over rows: the scores the top-k reads."""
        return sum(row_kv(call))

    def tensors(self, call, generator: torch.Generator) -> dict[str, torch.Tensor]:
        import torch

        n, t, width = len(call["kv"]), call["rows_per_request"], call["axes"]["n_slots"]
        return {
            "lengths": torch.tensor(row_kv(call), dtype=torch.int32),
            "cu_seqlens_q": torch.arange(0, n * t + 1, t, dtype=torch.int32),
            "page_table_size_1": torch.stack(
                [torch.randperm(width, generator=generator, dtype=torch.int32) for _ in range(n)]
            ),
        }

    def describe(self, call) -> str:
        return f"{len(call['kv'])} requests x {call['rows_per_request']} rows, kv {' '.join(map(str, call['kv']))}"
