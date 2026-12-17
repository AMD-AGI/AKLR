# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The target's uploads of a step's batch in one launch that reads them from host memory (vLLM's
``GPUModelRunner.prepare_inputs``).

``prepare_inputs`` uploads three arrays of the batch with ``async_tensor_h2d``, one after the other with no launch
between that reads them: the requests' rows (``idx_mapping``, into a new int64 tensor), the logits' offsets when drafts
are scheduled (``cu_num_logits``, into a new tensor of the array's dtype), and the query offsets
(``query_start_loc``, into the buffer the CUDA graphs read). Each is a copy from pinned host memory; on MI355X such a
copy holds the stream for about 11 us (its 3 us blit, then 8 us until the next launch starts), where a launch of a
small kernel takes 4 us. The route stages each array as vLLM does (converted to the tensor's dtype) in host memory
the GPU reads in place (vLLM's ``UvaBufferPool``, which vLLM sizes to the steps in flight), hands vLLM the new tensors
at once, and at the upload into ``query_start_loc`` writes the held tensors and that one with one launch
(``kernels.uploads``).

What the route leaves to vLLM, each held array then copied into its tensor as vLLM copies it and in vLLM's order (the
held ones first):

- a process without DeepSeek-V4.1's DSpark speculator, or a call inside a CUDA graph capture;
- an upload of anything but a one-dimensional integer array, into anything but int32 or int64, or a third array
  before the upload into a buffer;
- an upload into a buffer of another shape than the array's, or not contiguous, or on another device than the held;
- a set of uploads (their dtypes and sizes) whose first launch did not leave every byte of every tensor as vLLM's
  copies do (``checks.same_writes``).

``AKLR_DISABLE=deepseek_v41_target_uploads@1.0`` turns the route off."""

from __future__ import annotations

import numpy as np
import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.models.deepseek_v41.step_prep.checks import same_writes, verdict
from aklr.plugins.vllm.models.deepseek_v41.step_prep.speculators import draft_speculators

__all__ = ["ROUTE_ID"]

# what AKLR_DISABLE names the route by
ROUTE_ID = "deepseek_v41_target_uploads@1.0"
_RUNNER = "vllm.v1.worker.gpu.model_runner"
_DTYPES = (torch.int32, torch.int64)
# the most arrays held before the upload into a buffer
_HOLDS = 2
# the uploads held so far, in order: (the array as vLLM stages it, a copy; the array; the tensor it lands in)
_HELD: list[tuple[torch.Tensor, np.ndarray, torch.Tensor]] = []
# by device: vLLM's pool of host buffers the device reads, as int32 words
_POOLS: dict[torch.device, object] = {}


def _release() -> None:
    """Copy the held arrays (as staged at their calls) into their tensors as vLLM does, in their order."""
    held = list(_HELD)
    _HELD.clear()
    for staged, _, dst in held:
        original(_upload)(staged, out=dst)


def _staged(data: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
    """``data`` as ``async_tensor_h2d`` stages it for a tensor of ``dtype``: a host tensor of that dtype it is copied
    into."""
    return torch.empty(data.shape, dtype=dtype).copy_(torch.from_numpy(data))


def _uploaded(held: list[tuple[torch.Tensor, np.ndarray, torch.Tensor]]) -> None:
    """The held uploads in one launch from host memory where every byte of their set's first was vLLM's, else as
    vLLM copies them."""
    from vllm.v1.worker.gpu.buffer_utils import UvaBufferPool

    from aklr.plugins.vllm.models.deepseek_v41.step_prep import kernels

    device = held[-1][2].device
    words = [staged.view(torch.int32).numpy() for staged, _, _ in held]
    if device not in _POOLS:
        _POOLS[device] = UvaBufferPool(max(1024, sum(map(len, words))), torch.int32)
    host = _POOLS[device].copy_to_uva(np.concatenate(words))
    entries, offset = [], 0
    for (_, _, dst), each in zip(held, words, strict=True):
        entries.append((offset, dst.view(torch.int32), len(each)))
        offset += len(each)

    def vllms() -> None:
        _HELD.extend(held)
        _release()

    def ours() -> None:
        kernels.uploads(host, entries)

    key = ("deepseek_v41_target_uploads", tuple((dst.dtype, dst.numel()) for _, _, dst in held))
    outputs = [dst for _, _, dst in held]
    if verdict(key, lambda: same_writes(outputs, vllms, ours), "DeepSeek-V4.1 target uploads in one launch"):
        ours()
    else:
        vllms()


@vllm_route(f"{_RUNNER}.GPUModelRunner.prepare_inputs", f"{_RUNNER}.async_tensor_h2d", versions=("0.35.0",))
def _upload(data, device=None, dtype=None, out=None):
    if ROUTE_ID in env.disabled_contracts():
        _release()
        return FallbackReason.DISABLED
    if (
        torch.cuda.is_current_stream_capturing()
        or not draft_speculators()
        or not isinstance(data, np.ndarray)
        or data.ndim != 1
        or data.dtype.kind not in "iu"
    ):
        _release()
        return FallbackReason.OUT_OF_CONTRACT
    if out is None:
        dtype = torch.from_numpy(data).dtype if dtype is None else dtype
        if device is None or dtype not in _DTYPES or len(_HELD) == _HOLDS:
            _release()
            return FallbackReason.OUT_OF_CONTRACT
        dst = torch.empty(data.shape, dtype=dtype, device=device)
        if _HELD and dst.device != _HELD[0][2].device:
            _release()
            return FallbackReason.OUT_OF_CONTRACT
        _HELD.append((_staged(data, dtype), data, dst))
        return dst
    if (
        out.dtype not in _DTYPES
        or (dtype is not None and dtype != out.dtype)
        or tuple(out.shape) != data.shape
        or not out.is_contiguous()
        or any(dst.device != out.device for _, _, dst in _HELD)
    ):
        _release()
        return FallbackReason.OUT_OF_CONTRACT
    held = [*_HELD, (_staged(data, out.dtype), data, out)]
    _HELD.clear()
    _uploaded(held)
    return out
