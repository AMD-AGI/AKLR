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

PyTorch registers as rocprofiler-sdk's tool in every process, and the legacy queue intercept the image's
``ROCPROFILER_QUEUE_INTERPOSITION=0`` selects hands HIP a queue made without the stream's CU mask (rocprofiler-sdk's
known limit). Its queue still forwards a mask set on it to the hardware queue, and HIP writes the stream's queue into
every kernel's ``hidden_queue_ptr``: under that intercept the route reads it back with a one-thread probe on each new
stream, sets the mask again (``hsa_amd_queue_cu_set_mask``) and counts the CUs a grid of the probe then runs on
(``hsa_amd_queue_cu_get_mask`` reads back every CU whatever the mask). Where any stream of any TP rank runs on more CUs
than its mask, the route serves no step of the process and warns once. Under the inline intercept
(``ROCPROFILER_QUEUE_INTERPOSITION=1``) or with no tool (``ROCPROFILER_REGISTER_ENABLED=0``) the masks hold as made. The
probes run once a device, when the streams are made, eagerly. A step vLLM runs another way is vLLM's: one captured in a
graph, one DBO splits into micro-batches, the mono kernel's, a layer whose boundaries vLLM left on RCCL, an MoE whose
experts amd_kernels does not serve, a block the boundary's entry declines. ``AKLR_DISABLE=ergo_prefill_overlap@1.0``
turns the route off (it has no contract: the id names it for that alone)."""

from __future__ import annotations

import ctypes
import functools
import glob
import logging
import os

import torch
import torch.distributed as dist

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.hook import vllm_route

__all__ = [
    "BOUNDARY_CUS",
    "FOUR_BLOCKS_ROWS",
    "MIN_ROWS",
    "ROUTE_ID",
    "blocks",
    "boundary_cus",
    "forget",
    "mask_again",
    "masked_stream",
    "streams",
]

_LOGGER = logging.getLogger(__name__)

# what AKLR_DISABLE names the route by
ROUTE_ID = "ergo_prefill_overlap@1.0"
# a step of fewer rows is vLLM's. p1_cumask.py: 8192 rows in 2 blocks gain 4% against amd_kernels' experts, but the
# 4096-row blocks leave ergo_routed_experts_bf16's domain (8192 and up; its kernel is 0.88x amd_kernels' at 4096), so
# on V1 the 8k-row steps of c1 / c2 / c8 would trade its 1.086x on the whole step for about 2% of the layer: vLLM's
MIN_ROWS = 16384
# a step of at least this many rows in 4 blocks, a smaller one in 2 (p1_cumask.py: 4 blocks lose to 2 at 8192 rows)
FOUR_BLOCKS_ROWS = 16384
# the boundaries' CUs (p1_cumask.py, 32768 rows: 80 / 96 / 112 of 256 -> 1.08 / 1.28 / 1.22x)
BOUNDARY_CUS = 96
_MODEL = "vllm.models.ergo.amd.model"
_MOE = "vllm.models.ergo.amd.moe"
# the ROCm nightly 44d15cc4 with Ergo's AMD path (vllm/vllm-openai-rocm:amazon-fmr-ergo-36a9c105)
_ERGO_NIGHTLY = "0.35.0rc1.dev928"
# per device: (the boundaries' stream, their communicator, the compute's stream, the compute's aux stream), or None where
# the streams' CU masks do not hold
_STREAMS: dict[torch.device, tuple | None] = {}
# the probes: a stream's hsa_queue_t* as HIP passes it (code object v5's hidden_queue_ptr, implicit argument 200), and
# where each workgroup of a grid runs (XCC_ID, then HW_ID's SE / SH / CU bits), after a spin that spreads the grid over
# every CU the queue may use
_PROBES = rb"""
extern "C" __global__ void aklr_queue_ptr(unsigned long long* out) {
  *out = *(const unsigned long long*)((const char*)__builtin_amdgcn_implicitarg_ptr() + 200);
}
extern "C" __global__ void aklr_where(unsigned int* out, int spin) {
  unsigned int hw, xcc;
  asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID)" : "=s"(hw));
  asm volatile("s_getreg_b32 %0, hwreg(HW_REG_XCC_ID)" : "=s"(xcc));
  for (int i = 0; i < spin; ++i) __builtin_amdgcn_s_sleep(2);
  if (threadIdx.x == 0) out[blockIdx.x] = ((xcc & 0xF) << 16) | ((hw >> 8) & 0xFF);
}
"""
# the placement probe's grid: one-wave workgroups, each spinning about 20 us (cumask_reapply.py, 12-19: 16 / 96 / 256
# distinct CUs on 16- / 96-CU and unmasked streams)
_WHERE_GROUPS, _WHERE_SPIN = 2048, 400
# the compute's aux stream while the route runs a block's MoE, which asks aux_stream() for its shared expert's
_AUX: list[torch.cuda.Stream] = []


def blocks(rows: int) -> list[slice]:
    """A step's rows as equal blocks, in order: 4 from FOUR_BLOCKS_ROWS rows, else 2."""
    size = -(-rows // (4 if rows >= FOUR_BLOCKS_ROWS else 2))
    return [slice(start, min(start + size, rows)) for start in range(0, rows, size)]


def forget() -> None:
    """Forget the streams made in this process, as in a new process. For tests, never under a running model: a
    CU-masked stream is never destroyed (see the module's doc), so the streams forgotten stay made."""
    _STREAMS.clear()


def boundary_cus(total: int, n: int = BOUNDARY_CUS) -> set[int]:
    """n of a device's total CUs, n / 8 on each of its 8 XCDs whether HIP numbers the CUs by XCD (id // (total / 8))
    or interleaved (id % 8): XCD x's span takes four CUs of each residue x, x + 1, ... (mod 8)."""
    per = total // 8
    four = per // 8
    return {x * per + (x + j // four) % 8 + 8 * (j % four) for x in range(8) for j in range(n // 8)}


def _mapped(name: str) -> str:
    """The path of a library this process has loaded."""
    return next(line.split()[-1] for line in open("/proc/self/maps") if name in line)


def _words(cus: set[int], total: int) -> ctypes.Array:
    words = (ctypes.c_uint32 * ((total + 31) // 32))()
    for cu in cus:
        words[cu // 32] |= 1 << (cu % 32)
    return words


def masked_stream(device: torch.device, cus: set[int], total: int) -> torch.cuda.ExternalStream:
    """A stream on the given CUs (hipExtStreamCreateWithCUMask), never destroyed."""
    hip = ctypes.CDLL(_mapped("libamdhip64.so"))
    hip.hipExtStreamCreateWithCUMask.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32,
                                                 ctypes.POINTER(ctypes.c_uint32)]  # fmt: skip
    words = _words(cus, total)
    handle = ctypes.c_void_p()
    with torch.cuda.device(device):
        status = hip.hipExtStreamCreateWithCUMask(ctypes.byref(handle), len(words), words)
    if status != 0:
        raise RuntimeError(f"aklr: hipExtStreamCreateWithCUMask returned {status}")
    return torch.cuda.ExternalStream(handle.value, device=device)


def _masks_hold_as_made() -> bool:
    """Whether a stream keeps the CU mask it is made with: rocprofiler-sdk's inline intercept, or no tool at all."""
    inline = os.environ.get("ROCPROFILER_QUEUE_INTERPOSITION", "").lower() in ("1", "true")
    return inline or os.environ.get("ROCPROFILER_REGISTER_ENABLED") == "0"


@functools.cache
def _probes(arch: str) -> tuple:
    """(HIP, the probes' functions by name), the probes compiled for arch with hiprtc once a process."""
    hip = ctypes.CDLL(_mapped("libamdhip64.so"))
    found = sorted(glob.glob(os.path.join(os.path.dirname(_mapped("libamdhip64.so")), "libhiprtc.so*")))
    rtc = ctypes.CDLL((found or sorted(glob.glob("/opt/rocm/lib/libhiprtc.so*")))[0])
    prog = ctypes.c_void_p()
    if rtc.hiprtcCreateProgram(ctypes.byref(prog), _PROBES, b"aklr_probes.hip", 0, None, None) != 0:
        raise RuntimeError("aklr: hiprtcCreateProgram failed")
    opts = (ctypes.c_char_p * 2)(f"--offload-arch={arch}".encode(), b"-O3")
    if rtc.hiprtcCompileProgram(prog, len(opts), opts) != 0:
        raise RuntimeError("aklr: hiprtc could not compile the CU-mask probes")
    size = ctypes.c_size_t()
    rtc.hiprtcGetCodeSize(prog, ctypes.byref(size))
    code = ctypes.create_string_buffer(size.value)
    rtc.hiprtcGetCode(prog, code)
    module = ctypes.c_void_p()
    if hip.hipModuleLoadData(ctypes.byref(module), code) != 0:
        raise RuntimeError("aklr: hipModuleLoadData failed on the CU-mask probes")
    fns = {}
    for name in ("aklr_queue_ptr", "aklr_where"):
        fns[name] = ctypes.c_void_p()
        if hip.hipModuleGetFunction(ctypes.byref(fns[name]), module, name.encode()) != 0:
            raise RuntimeError(f"aklr: hipModuleGetFunction {name} failed")
    hip.hipModuleLaunchKernel.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * 7 + [ctypes.c_void_p] * 3
    return hip, fns


def _launch(
    device: torch.device, stream: torch.cuda.Stream, name: str, groups: int, threads: int, *args
) -> None:
    """One probe on the stream, args its arguments as ctypes values, then the device synchronized."""
    hip, fns = _probes(torch.cuda.get_device_properties(device).gcnArchName.split(":")[0])
    params = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
    with torch.cuda.device(device):
        status = hip.hipModuleLaunchKernel(fns[name], groups, 1, 1, threads, 1, 1, 0, stream.cuda_stream,
                                           ctypes.cast(params, ctypes.c_void_p), None)  # fmt: skip
        if status != 0:
            raise RuntimeError(f"aklr: launching the probe {name} returned {status}")
        torch.cuda.synchronize(device)


def mask_again(device: torch.device, stream: torch.cuda.Stream, cus: set[int], total: int) -> int:
    """The stream's CU mask set again on the queue HIP holds for it; the CUs a grid of the placement probe then runs on."""
    queue = torch.zeros(1, dtype=torch.int64, device=device)
    _launch(device, stream, "aklr_queue_ptr", 1, 1, ctypes.c_void_p(queue.data_ptr()))
    hsa = ctypes.CDLL(_mapped("libhsa-runtime64.so"))
    hsa.hsa_amd_queue_cu_set_mask.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    words = _words(cus, total)
    status = hsa.hsa_amd_queue_cu_set_mask(int(queue.item()) & (2**64 - 1), 32 * len(words), words)
    if status != 0:
        raise RuntimeError(f"aklr: hsa_amd_queue_cu_set_mask returned {status:#x}")
    where = torch.zeros(_WHERE_GROUPS, dtype=torch.int32, device=device)
    _launch(device, stream, "aklr_where", _WHERE_GROUPS, 64, ctypes.c_void_p(where.data_ptr()),
            ctypes.c_int(_WHERE_SPIN))  # fmt: skip
    return len(set(where.tolist()))


def streams(device: torch.device, hidden: int) -> tuple | None:
    """The boundaries' stream and communicator, the compute's stream and aux stream, made on the first step that takes
    the route (collectively: every TP rank runs the same step); None where their CU masks do not hold on every rank."""
    if device not in _STREAMS:
        from amd_kernels.norm import prepare_ergo_boundary_comm
        from vllm.distributed import get_tp_group

        tp = get_tp_group()
        comm = prepare_ergo_boundary_comm(tp.rank_in_group, tp.cpu_group, device, hidden=hidden)
        total = torch.cuda.get_device_properties(device).multi_processor_count
        mine = boundary_cus(total)
        rest = set(range(total)) - mine
        made = [(masked_stream(device, cus, total), cus) for cus in (mine, rest, rest)]
        failed = None
        if not _masks_hold_as_made():
            try:
                for stream, cus in made:
                    used = mask_again(device, stream, cus, total)
                    if used > len(cus):
                        failed = f"a stream of {len(cus)} CUs ran on {used}"
                        break
            except RuntimeError as err:
                failed = str(err)
        failures = [None] * dist.get_world_size(tp.cpu_group)
        dist.all_gather_object(failures, failed, group=tp.cpu_group)
        failed = next((f for f in failures if f is not None), None)
        if failed is not None:
            _LOGGER.warning(
                "aklr Ergo prefill overlap off on %s: the CU masks do not hold (%s)", device, failed
            )
            _STREAMS[device] = None
        else:
            (boundary, _), (compute, _), (aux, _) = made
            _STREAMS[device] = (boundary, None if isinstance(comm, str) else comm, compute, aux)
            # a warning, so that the line shows at any vLLM log level: the CU split this process serves with
            _LOGGER.warning("aklr Ergo prefill overlap on %s: the boundaries on %d of %d CUs, wo and the MoE on the "
                            "other %d", device, len(mine), total, len(rest))  # fmt: skip
    return _STREAMS[device]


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


def _layer(self, positions, residual, attention_input, next_norm, next_input=None):
    """vLLM's layer on a prefill step of at least MIN_ROWS rows: (the new residual, the next projection's input)."""
    from amd_kernels.norm import allreduce_residual_norm_blocker

    if _declines(self, attention_input):
        return FallbackReason.OUT_OF_CONTRACT
    made = streams(attention_input.device, attention_input.shape[1])
    if made is None or made[1] is None:
        return FallbackReason.OUT_OF_CONTRACT
    boundary, comm, compute, aux = made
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
