# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""How a serving trace's captured routes become ``ergo_routed_experts`` calls (``aklr.core.validation.traces``).

The op's time is the weights its rank reads: the experts a step's routes activate on it, which a trace's steps do not
say and the contract's draw (each row's 8 experts distinct and uniform over 256) overstates: serving's draft rows of a
request share most of their experts. So this op's traces carry the routes: the header's ``routes``, by a step's row
count, each a captured call's ``topk_ids`` over the ``experts`` global experts of an EP group of ``ranks``. A call is
one of them as one rank sees it: its ids rotated so that the rank's experts are ``0 .. experts / ranks - 1``, the
ones ``expert_offset`` 0 takes."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from aklr.core.validation.traces import TraceOp

if TYPE_CHECKING:
    import torch


def _local(call: dict[str, Any]) -> list[int]:
    """The call's ids as its rank sees them: the rank's experts first."""
    return [(e - call["shift"]) % call["experts"] for e in call["ids"]]


class ErgoRoutedExpertsTrace(TraceOp, name="ergo_routed_experts"):
    """A decode or prefill step's routes on one EP rank."""

    def calls(self, header, steps) -> Iterator[dict[str, Any]]:
        experts, ranks = header["experts"], header["ranks"]
        local = experts // ranks
        for rows, captured in header["routes"].items():
            for ids in captured:
                for rank in range(ranks):
                    yield {"axes": {"n_tokens": int(rows)}, "topk": header["topk"], "experts": experts, "local": local,
                           "shift": local * rank, "ids": ids}  # fmt: skip

    def work(self, call) -> int:
        """The experts the call activates on its rank: the weights it reads."""
        return len({e for e in _local(call) if e < call["local"]})

    def tensors(self, call, generator: torch.Generator) -> dict[str, torch.Tensor]:
        import torch

        return {"topk_ids": torch.tensor(_local(call), dtype=torch.int32).view(-1, call["topk"])}

    def describe(self, call) -> str:
        return f"rank {call['shift'] // call['local']}, {self.work(call)} experts active"
