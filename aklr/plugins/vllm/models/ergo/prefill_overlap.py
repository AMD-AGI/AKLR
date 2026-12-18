# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's decoder layer on a prefill step in row blocks on two streams, a route with no op behind it.

vLLM's Ergo AMD path (``models/ergo/amd``) ends each sublayer in ``AllReduceBoundary``: the TP all-reduce of the branch's
partial (and of the shared expert's, after the MoE) and the boundary after it as one amd_kernels launch on the main
stream, after the whole branch and before the next one. On a prefill step those launches are about half the step and
nothing runs beside them. Every row of a boundary, of the ``wo`` projection and of the MoE is its own: the route runs a
step of at least ``MIN_ROWS`` rows as vLLM's attention on all of them (the attention needs every row), then ``BLOCKS``
equal row blocks: each block's ``wo`` and MoE on the main stream as vLLM runs them, each block's two boundaries on a
second stream as soon as its input is ready, so block i's boundary runs beside block i + 1's ``wo`` or MoE. The main
stream waits for the second before the layer returns. Each boundary is amd_kernels' ``ErgoBoundaryComm``
(``allreduce_residual_norm``) on the route's own communicator, the comm's rule being one per stream; the outputs are
the step's tensors, each block writing its rows, so the layer allocates what vLLM's does.

A step vLLM runs another way is vLLM's: one captured in a graph, one DBO splits into micro-batches, the mono kernel's,
a layer whose boundaries vLLM left on RCCL, an MoE whose experts amd_kernels does not serve, a block the boundary's
entry declines. ``AKLR_DISABLE=ergo_prefill_overlap@1.0`` turns the route off (it has no contract: the id names it for
that alone)."""

from __future__ import annotations

import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.hook import vllm_route

__all__ = ["BLOCKS", "MIN_ROWS", "ROUTE_ID", "blocks"]

# what AKLR_DISABLE names the route by
ROUTE_ID = "ergo_prefill_overlap@1.0"
# a step of fewer rows is vLLM's (the measured break-even, p1_overlap.py)
MIN_ROWS = 8192
# the row blocks of a step
BLOCKS = 4
_MODEL = "vllm.models.ergo.amd.model"
# the ROCm nightly 44d15cc4 with Ergo's AMD path (vllm/vllm-openai-rocm:amazon-fmr-ergo-36a9c105)
_ERGO_NIGHTLY = "0.35.0rc1.dev928"
# per device: (the second stream, its communicator)
_SECOND: dict[torch.device, tuple[torch.cuda.Stream, object]] = {}


def blocks(rows: int) -> list[slice]:
    """A step's rows as BLOCKS equal blocks, in order."""
    size = -(-rows // BLOCKS)
    return [slice(start, min(start + size, rows)) for start in range(0, rows, size)]


def _second(device: torch.device, hidden: int):
    """The second stream and its communicator, made on the first step that takes the route (collective: every TP rank
    runs the same step)."""
    if device not in _SECOND:
        from amd_kernels.norm import prepare_ergo_boundary_comm
        from vllm.distributed import get_tp_group

        tp = get_tp_group()
        comm = prepare_ergo_boundary_comm(tp.rank_in_group, tp.cpu_group, device, hidden=hidden)
        _SECOND[device] = (torch.cuda.Stream(device), None if isinstance(comm, str) else comm)
    return _SECOND[device]


def _declines(layer, x: torch.Tensor) -> bool:
    from vllm.models.ergo.amd.moe import ErgoMoE
    from vllm.v1.worker.ubatching import dbo_enabled

    ffn = layer.feed_forward
    return (
        x.shape[0] < MIN_ROWS
        or ROUTE_ID in env.disabled_contracts()
        or torch.cuda.is_current_stream_capturing()
        or dbo_enabled()
        or layer.mono is not None
        or not (layer.attn_boundary and layer.attn_boundary.comms)
        or not (layer.ffn_boundary and layer.ffn_boundary.comms)
        or not isinstance(ffn, ErgoMoE)
        or ffn.akr_experts is None
        or not ffn.akr_experts.serves(x[blocks(x.shape[0])[0]])
    )


@vllm_route(f"{_MODEL}.ErgoModel.forward", f"{_MODEL}.ErgoDecoderLayer.forward", versions=(_ERGO_NIGHTLY,))
def _layer(self, positions, residual, attention_input, next_norm, next_input=None):
    """vLLM's layer on a prefill step of at least MIN_ROWS rows: (the new residual, the next projection's input)."""
    from amd_kernels.norm import allreduce_residual_norm_blocker

    if _declines(self, attention_input):
        return FallbackReason.OUT_OF_CONTRACT
    stream, comm = _second(attention_input.device, attention_input.shape[1])
    if comm is None:
        return FallbackReason.OUT_OF_CONTRACT
    attention, ffn = self.attention, self.feed_forward
    attn_args = (self.post_attention_norm.weight, self.post_attention_residual.branch_coefficient,
                 self.post_attention_residual.residual_coefficient, self.ffn_norm.weight,
                 self.post_attention_norm.variance_epsilon)  # fmt: skip
    ffn_args = (self.post_ffn_norm.weight, self.post_ffn_residual.branch_coefficient,
                self.post_ffn_residual.residual_coefficient, next_norm.weight,
                self.post_ffn_norm.variance_epsilon)  # fmt: skip
    rows = blocks(attention_input.shape[0])
    probe = attention_input[rows[0]]
    if allreduce_residual_norm_blocker(comm, probe, residual[rows[0]], *attn_args) is not None:
        return FallbackReason.OUT_OF_CONTRACT
    # vLLM's ErgoAttention.forward up to wo: its qkv, norm, RoPE, KV insert and attention on every row
    core = attention.core(positions, attention_input)
    mid, ffn_input = torch.empty_like(residual), torch.empty_like(attention_input)
    out = torch.empty_like(residual)
    if next_input is None:
        next_input = torch.empty_like(attention_input)
    main = torch.cuda.current_stream()
    stream.wait_stream(main)
    attended = []
    for block in rows:
        partial = attention.akr.wo_proj(attention, core[block])
        ready = main.record_event()
        with torch.cuda.stream(stream):
            stream.wait_event(ready)
            comm.allreduce_residual_norm(partial, residual[block], *attn_args, residual_out=mid[block],
                                         next_input=ffn_input[block])  # fmt: skip
            partial.record_stream(stream)
            attended.append(stream.record_event())
    shared_scale = ffn.shared_expert_output_norm.scale
    for block, done in zip(rows, attended, strict=True):
        main.wait_event(done)
        routed, shared = ffn(ffn_input[block])
        ready = main.record_event()
        with torch.cuda.stream(stream):
            stream.wait_event(ready)
            comm.allreduce_residual_norm(routed, mid[block], *ffn_args, shared=shared, shared_scale=shared_scale,
                                         residual_out=out[block], next_input=next_input[block])  # fmt: skip
            routed.record_stream(stream)
            shared.record_stream(stream)
    main.wait_stream(stream)
    return out, next_input
