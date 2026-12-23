# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""How a routes trace's MoE calls become ``minimax_m3_moe_wide`` calls (``aklr.core.validation.traces``): a routes
trace has a line per decode MoE call, each row's top-k experts as serving chose them."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from aklr.core.validation.traces import TraceOp
from aklr.plugins.vllm.models.minimax_m3.moe_half.trace import GLUE_ROWS
from aklr.plugins.vllm.models.minimax_m3.trace_inputs import active_bias, mxfp8_copy

if TYPE_CHECKING:
    import torch


class MinimaxM3MoeWideTrace(TraceOp, name="minimax_m3_moe_wide"):
    """The MoE block on a served call's experts, at a width past vLLM's decode glue: the op routes for itself, so
    the call sets the router's correction bias that keeps every row's top-k on the experts the call read
    (``active_bias``); the rows and their MXFP8 copy drawn."""

    def calls(self, header, steps) -> Iterator[dict[str, Any]]:
        for ids in steps:
            if len(ids) > GLUE_ROWS:
                active = sorted({e for row in ids for e in row})
                yield {
                    "axes": {"n_tokens": len(ids)},
                    "experts": header["experts"],
                    "model_dim": header["model_dim"],
                    "active": active,
                }

    def work(self, call) -> int:
        """The experts the call reads: their weights are most of what the op loads."""
        return len(call["active"])

    def tensors(self, call, generator: torch.Generator) -> dict[str, torch.Tensor]:
        import torch

        rows = torch.randn((call["axes"]["n_tokens"], call["model_dim"]), generator=generator).to(
            torch.bfloat16
        )
        x_q, x_scale = mxfp8_copy(rows)
        bias = active_bias(call["experts"], call["active"], generator)
        return {"hidden_states": rows, "x_q": x_q, "x_scale": x_scale, "correction_bias": bias}

    def describe(self, call) -> str:
        return f"{call['axes']['n_tokens']} rows on {self.work(call)} of {call['experts']} experts"
