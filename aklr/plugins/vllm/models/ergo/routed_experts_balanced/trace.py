# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""How a serving trace's captured routes become ``ergo_routed_experts_balanced`` calls (``aklr.core.validation.
traces``): the header's ``routes`` (``ergo_routed_experts``' trace.py), each captured call one call of the group, its
``topk_ids`` the group's ids as every rank gets them, its replica table its layer's (the header's ``layers``:
``heat4.py``'s table of that decoder layer)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from aklr.core.validation.traces import TraceOp
from aklr.plugins.vllm.models.ergo.routed_experts import balance, heat4

if TYPE_CHECKING:
    import torch


class ErgoRoutedExpertsBalancedTrace(TraceOp, name="ergo_routed_experts_balanced"):
    """A decode step's routes over the EP group."""

    def calls(self, header, steps) -> Iterator[dict[str, Any]]:
        for rows, captured in header["routes"].items():
            for ids, layer in zip(captured, header["layers"][rows], strict=True):
                rep_ids = heat4.REP_IDS[layer - 1]
                yield {
                    "axes": {"n_tokens": int(rows)},
                    "topk": header["topk"],
                    "ids": ids,
                    "rep_ids": rep_ids,
                }

    def work(self, call) -> int:
        """The experts the slowest rank reads once balance.assign has split the step: the group's time."""
        import torch

        assigned = balance.assign(torch.tensor(call["ids"]).view(-1, call["topk"]), call["rep_ids"])
        return int(torch.bincount(assigned[assigned >= 0].long(), minlength=balance.RANKS).max())

    def tensors(self, call, generator: torch.Generator) -> dict[str, torch.Tensor]:
        import torch

        return {
            "topk_ids": torch.tensor(call["ids"], dtype=torch.int32).view(-1, call["topk"]),
            "rep_ids": torch.tensor(call["rep_ids"], dtype=torch.int32),
        }

    def describe(self, call) -> str:
        return f"the slowest rank reads {self.work(call)} experts"
