# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's large-batch gate-up at the routes a server made (``aklr.core.validation.traces``). The trace's header
lists captures, one a layer's prefill step: how many rows each routed expert got. A call is aiter's sort of such a
step, as SGLang's ``_gateup`` receives it: each expert's rows together, its tokens ascending, padded to whole blocks
of 64 rows, in buffers of the size moe_sorting allocates for the batch."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from aklr.core.validation.traces import TraceOp

if TYPE_CHECKING:
    import torch

BLOCK_M, TOPK = 64, 16


class KimiK3A8w4GateupTrace(TraceOp, name="kimi_k3_a8w4_gateup"):
    """``header["expert_rows"]``: ``{"n_tokens": T, "rows": [rows of expert 0, of expert 1, ...]}`` a capture."""

    def calls(self, header, steps) -> Iterator[dict[str, Any]]:
        for capture in header["expert_rows"]:
            tokens, rows = capture["n_tokens"], capture["rows"]
            if sum(rows) != tokens * TOPK or max(rows) > tokens:
                raise ValueError(
                    f"a capture of {sum(rows)} routes, not {TOPK} distinct experts a token of {tokens}"
                )
            entries = tokens * TOPK + len(rows) * BLOCK_M - TOPK
            sort_rows = -(-entries // BLOCK_M) * BLOCK_M
            axes = {"n_tokens": tokens, "sort_rows": sort_rows, "sort_blocks": sort_rows // BLOCK_M}
            yield {"axes": axes, "rows": rows}

    def work(self, call) -> int:
        """Blocks in use: what the gate-up multiplies."""
        return sum(-(-r // BLOCK_M) for r in call["rows"])

    def tensors(self, call, generator: torch.Generator) -> dict[str, torch.Tensor]:
        """The sorted arrays. The capture holds how many tokens each expert took, not which: those are drawn."""
        import torch

        tokens, sort_rows = call["axes"]["n_tokens"], call["axes"]["sort_rows"]
        sorted_ids = torch.zeros(sort_rows, dtype=torch.int32)
        expert_ids = torch.zeros(sort_rows // BLOCK_M, dtype=torch.int32)
        at = 0
        for expert, count in enumerate(call["rows"]):
            if not count:
                continue
            padded = -(-count // BLOCK_M) * BLOCK_M
            sorted_ids[at : at + padded] = TOPK << 24 | tokens  # padding entries, as moe_sorting writes them
            sorted_ids[at : at + count] = torch.randperm(tokens, generator=generator)[:count].sort().values
            expert_ids[at // BLOCK_M : (at + padded) // BLOCK_M] = expert
            at += padded
        num_valid = torch.tensor([at, tokens], dtype=torch.int32)
        return {"sorted_ids": sorted_ids, "expert_ids": expert_ids, "num_valid": num_valid}

    def describe(self, call) -> str:
        used = [r for r in call["rows"] if r]
        return f"{len(used)} experts, {self.work(call)} blocks, busiest {max(used)} rows"
