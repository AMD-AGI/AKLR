# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's decoder layer on a prefill step in row blocks, its boundaries on CUs of their own, a route with no op behind it.

vLLM's Ergo AMD path (``models/ergo/amd``) ends each sublayer in ``AllReduceBoundary``: the TP all-reduce of the branch's
partial (and of the shared expert's, after the MoE) and the boundary after it as one amd_kernels launch on the main
stream, after the whole branch and before the next one. On a prefill step those launches are about half the step and
nothing runs beside them. Every row of a boundary, of the ``wo`` projection and of the MoE is its own: the route runs a
step of at least ``MIN_ROWS`` rows as vLLM's attention on all of them (the attention needs every row), then equal row
blocks (``blocks``): each block's ``wo`` and MoE as vLLM runs them, each block's two boundaries as soon as its input is
ready, so block i's boundaries run beside block i + 1's ``wo`` or MoE. Side by side on all the CUs the two hide little
of each other (the boundary's workgroups queue behind the experts'), so the boundaries run on a stream of
``BOUNDARY_CUS`` of the CUs and the ``wo`` and the MoE (its shared expert's aux stream too) on a stream of the others:
the boundary's all-reduce runs at nearly its full speed on 96 of MI355X's 256 CUs (p1_cumask.py, 12-18: a layer of
32768 rows 10.91 -> 8.51 ms, of 16384 rows 5.43 -> 4.58 ms, of 8192 rows 2.87 -> 2.76 ms). vLLM's stream waits for both
before the layer returns. Each boundary is amd_kernels' ``ErgoBoundaryComm`` (``allreduce_residual_norm``) on the
route's own communicator, the comm's rule being one per stream; the outputs are the step's tensors, each block writing
its rows, so the layer allocates what vLLM's does. The streams are made once a device and kept: while rocprofiler-sdk
intercepts the queues, a destroyed CU-masked stream's hardware queue is never released (ROCm/rocm-systems#17284).

A stream's CU mask holds only where rocprofiler-sdk intercepts the queues inline: torch registers as its tool in every
process, and the legacy intercept the image's ``ROCPROFILER_QUEUE_INTERPOSITION=0`` selects drops the mask. The route
serves a process started with ``ROCPROFILER_QUEUE_INTERPOSITION=1`` (or ``ROCPROFILER_REGISTER_ENABLED=0``): it reads
them and sets neither. A step vLLM runs another way is vLLM's: one captured in a graph, one DBO splits into
micro-batches, the mono kernel's, a layer whose boundaries vLLM left on RCCL, an MoE whose experts amd_kernels does not
serve, a block the boundary's entry declines. ``AKLR_DISABLE=ergo_prefill_overlap@1.0`` turns the route off (it has no
contract: the id names it for that alone)."""

from __future__ import annotations

import ctypes
import logging
import os

import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.hook import vllm_route

__all__ = ["BOUNDARY_CUS", "FOUR_BLOCKS_ROWS", "MIN_ROWS", "ROUTE_ID", "blocks", "boundary_cus"]

_LOGGER = logging.getLogger(__name__)

# what AKLR_DISABLE names the route by
ROUTE_ID = "ergo_prefill_overlap@1.0"
# a step of fewer rows is vLLM's (p1_cumask.py: 8192 rows in 2 blocks gain 4%)
MIN_ROWS = 8192
# a step of at least this many rows in 4 blocks, a smaller one in 2 (p1_cumask.py: 4 blocks lose to 2 at 8192 rows)
FOUR_BLOCKS_ROWS = 16384
# the boundaries' CUs (p1_cumask.py, 32768 rows: 80 / 96 / 112 of 256 -> 1.08 / 1.28 / 1.22x)
BOUNDARY_CUS = 96
_MODEL = "vllm.models.ergo.amd.model"
_MOE = "vllm.models.ergo.amd.moe"
# the ROCm nightly 44d15cc4 with Ergo's AMD path (vllm/vllm-openai-rocm:amazon-fmr-ergo-36a9c105)
_ERGO_NIGHTLY = "0.35.0rc1.dev928"
# per device: (the boundaries' stream, their communicator, the compute's stream, the compute's aux stream)
_STREAMS: dict[torch.device, tuple] = {}
# the compute's aux stream while the route runs a block's MoE, which asks aux_stream() for its shared expert's
_AUX: list[torch.cuda.Stream] = []


def blocks(rows: int) -> list[slice]:
    """A step's rows as equal blocks, in order: 4 from FOUR_BLOCKS_ROWS rows, else 2."""
    size = -(-rows // (4 if rows >= FOUR_BLOCKS_ROWS else 2))
    return [slice(start, min(start + size, rows)) for start in range(0, rows, size)]


def boundary_cus(total: int, n: int = BOUNDARY_CUS) -> set[int]:
    """n of a device's total CUs, n / 8 on each of its 8 XCDs whether HIP numbers the CUs by XCD (id // (total / 8))
    or interleaved (id % 8): XCD x's span takes four CUs of each residue x, x + 1, ... (mod 8)."""
    per = total // 8
    four = per // 8
    return {x * per + (x + j // four) % 8 + 8 * (j % four) for x in range(8) for j in range(n // 8)}


def _masked_stream(device: torch.device, cus: set[int], total: int) -> torch.cuda.ExternalStream:
    """A stream on the given CUs (hipExtStreamCreateWithCUMask), never destroyed."""
    hip = ctypes.CDLL(next(line.split()[-1] for line in open("/proc/self/maps") if "libamdhip64.so" in line))
    hip.hipExtStreamCreateWithCUMask.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32,
                                                 ctypes.POINTER(ctypes.c_uint32)]  # fmt: skip
    words = (ctypes.c_uint32 * ((total + 31) // 32))()
    for cu in cus:
        words[cu // 32] |= 1 << (cu % 32)
    handle = ctypes.c_void_p()
    with torch.cuda.device(device):
        status = hip.hipExtStreamCreateWithCUMask(ctypes.byref(handle), len(words), words)
    if status != 0:
        raise RuntimeError(f"aklr: hipExtStreamCreateWithCUMask returned {status}")
    return torch.cuda.ExternalStream(handle.value, device=device)


def _streams(device: torch.device, hidden: int) -> tuple:
    """The boundaries' stream and communicator, the compute's stream and aux stream, made on the first step that takes
    the route (the communicator collectively: every TP rank runs the same step)."""
    if device not in _STREAMS:
        from amd_kernels.norm import prepare_ergo_boundary_comm
        from vllm.distributed import get_tp_group

        tp = get_tp_group()
        comm = prepare_ergo_boundary_comm(tp.rank_in_group, tp.cpu_group, device, hidden=hidden)
        total = torch.cuda.get_device_properties(device).multi_processor_count
        mine = boundary_cus(total)
        rest = set(range(total)) - mine
        _STREAMS[device] = (_masked_stream(device, mine, total), None if isinstance(comm, str) else comm,
                            _masked_stream(device, rest, total), _masked_stream(device, rest, total))  # fmt: skip
        # a warning, so that the line shows at any vLLM log level: the CU split this process serves with
        _LOGGER.warning("aklr Ergo prefill overlap on %s: the boundaries on %d of %d CUs, wo and the MoE on the other %d",
                        device, len(mine), total, len(rest))  # fmt: skip
    return _STREAMS[device]


def _masks_hold() -> bool:
    """Whether this process's streams keep their CU masks: rocprofiler-sdk's inline intercept, or no tool at all."""
    inline = os.environ.get("ROCPROFILER_QUEUE_INTERPOSITION", "").lower() in ("1", "true")
    return inline or os.environ.get("ROCPROFILER_REGISTER_ENABLED") == "0"


def _declines(layer, x: torch.Tensor) -> bool:
    from vllm.models.ergo.amd.moe import ErgoMoE
    from vllm.v1.worker.ubatching import dbo_enabled

    ffn = layer.feed_forward
    return (
        x.shape[0] < MIN_ROWS
        or ROUTE_ID in env.disabled_contracts()
        or not _masks_hold()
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
    boundary, comm, compute, aux = _streams(attention_input.device, attention_input.shape[1])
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
    # vLLM's ErgoAttention.forward up to wo, on vLLM's stream: its qkv, norm, RoPE, KV insert and attention on every row
    core = attention.core(positions, attention_input)
    mid, ffn_input = torch.empty_like(residual), torch.empty_like(attention_input)
    out = torch.empty_like(residual)
    if next_input is None:
        next_input = torch.empty_like(attention_input)
    main = torch.cuda.current_stream()
    compute.wait_stream(main)
    boundary.wait_stream(main)
    attended = []
    # the blocks' tensors another stream reads, freed once vLLM's stream has waited for both (below), not by
    # record_stream: the host queues all the layers ahead of the GPU, so a record_stream block is reused by no later
    # block of the step (12-18, s2: 3 tensors x 4 blocks x 63 layers, 85 GiB more of torch's reservation than vLLM's
    # 15 at warm-up); freed here, the compute's stream reuses them in its own order after its wait on vLLM's stream
    held = []
    with torch.cuda.stream(compute):
        for block in rows:
            partial = attention.akr.wo_proj(attention, core[block])
            ready = compute.record_event()
            with torch.cuda.stream(boundary):
                boundary.wait_event(ready)
                comm.allreduce_residual_norm(partial, residual[block], *attn_args, residual_out=mid[block],
                                             next_input=ffn_input[block])  # fmt: skip
                attended.append(boundary.record_event())
            held.append(partial)
        shared_scale = ffn.shared_expert_output_norm.scale
        _AUX.append(aux)
        try:
            for block, done in zip(rows, attended, strict=True):
                compute.wait_event(done)
                routed, shared = ffn(ffn_input[block])
                ready = compute.record_event()
                with torch.cuda.stream(boundary):
                    boundary.wait_event(ready)
                    comm.allreduce_residual_norm(routed, mid[block], *ffn_args, shared=shared,
                                                 shared_scale=shared_scale, residual_out=out[block],
                                                 next_input=next_input[block])  # fmt: skip
                held += (routed, shared)
        finally:
            _AUX.pop()
    main.wait_stream(compute)
    main.wait_stream(boundary)
    held.clear()
    return out, next_input


@vllm_route(f"{_MOE}.ErgoMoE._forward_amd_kernels", f"{_MOE}.aux_stream", versions=(_ERGO_NIGHTLY,))
def _aux_stream():
    """vLLM's aux stream for the shared expert, except in a block's MoE the route runs: the stream of the compute's
    CUs beside the compute's."""
    return _AUX[-1] if _AUX else FallbackReason.OUT_OF_CONTRACT
