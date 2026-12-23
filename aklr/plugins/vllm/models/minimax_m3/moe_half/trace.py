# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""How a routes trace's MoE calls become ``minimax_m3_routed_shared_moe`` calls (``aklr.core.validation.traces``): a
routes trace has a line per decode MoE call, each row's top-k experts as serving chose them."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from aklr.core.validation.traces import TraceOp
from aklr.plugins.vllm.models.minimax_m3.trace_inputs import BLOCK_M, mxfp8_copy, routes, sorted_rows

if TYPE_CHECKING:
    import torch

# vLLM's decode glue takes a step of fewer rows than this (its AITER_MAX_ROWS); a wider one, its stock MoE
GLUE_ROWS = 256


class MinimaxM3RoutedSharedMoeTrace(TraceOp, name="minimax_m3_routed_shared_moe"):
    """The decode MoE half on a served call's routes, at a width vLLM's decode glue takes: the routes and their
    sorted layout from the call's experts, the rows and their MXFP8 copy drawn, the routing weights uniform in
    [0.25, 0.75]."""

    def calls(self, header, steps) -> Iterator[dict[str, Any]]:
        experts, topk = header["experts"], header["topk"]
        for ids in steps:
            if len(ids) < GLUE_ROWS:
                entries = sorted_rows(len(ids), experts, topk)
                axes = {"n_tokens": len(ids), "sorted_rows": entries, "sorted_blocks": entries // BLOCK_M}
                yield {"axes": axes, "experts": experts, "model_dim": header["model_dim"], "ids": ids}

    def work(self, call) -> int:
        """The experts the call reads: their weights are most of what the op loads."""
        return len({e for row in call["ids"] for e in row})

    def tensors(self, call, generator: torch.Generator) -> dict[str, torch.Tensor]:
        import torch

        ids = torch.tensor(call["ids"], dtype=torch.int64)
        weights = torch.rand(ids.shape, generator=generator) * 0.5 + 0.25
        rows = torch.randn((len(ids), call["model_dim"]), generator=generator).to(torch.bfloat16)
        x_q, x_scale = mxfp8_copy(rows)
        return {
            "hidden_states": rows,
            "x_q": x_q,
            "x_scale": x_scale,
            **routes(ids, weights, call["experts"]),
        }

    def describe(self, call) -> str:
        return f"{len(call['ids'])} rows on {self.work(call)} of {call['experts']} experts"
