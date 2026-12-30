# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's prefill all-reduces on vLLM 0.35.0 in a quantized wire format, through ``kimi_k3_all_reduce``.

c16's and c48's daily loads come in waves: a wave's 8K prompts fill 32K-token steps, which vLLM's dual-batch overlap
(DBO) splits into two microbatches. Each layer of such a step all-reduces two partial sums over the TP group, the
attention's o_proj and the MoE's output, 16384 rows of 6144 bf16 (201 MB) each. Past aiter's custom all-reduce's
64 MiB they go to RCCL (1.95 ms each on MI355X TP4, the links' rate), and the step waits on them: one of them runs
through 93% of its span.

The route takes those all-reduces where vLLM's TP group hands them to its device communicator
(``GroupCoordinator._all_reduce_out_place`` -> ``CudaCommunicator.all_reduce``), inside DBO's hand-off, which stays
vLLM's, and runs them through ``kimi_k3_all_reduce`` at ``CODEC``: the rows cross in its 8- or 4-bit wire format,
summed in float32 in rank order, the same bits on every rank. That contract states MiniMax-M3's rows too (any
width to 16384, TP 2, 4 or 8); its kernel and its group set-up (``kimi_k3.prefill_ar.kernel_group``: the ranks agree
on the dispatcher's verdict, then the kernel's runtime sets the group up over vLLM's TP group and its FAILED word
is watched after every step) are Kimi-K3's own.

A call is taken only where it is MiniMax-M3's (the forward context's attention layers are vLLM's
``models.minimax_m3``), on the TP group of 4 ranks, bf16 rows 6144 wide, contiguous, at least ``MIN_BYTES`` and no more
rows than the op takes, eager, vLLM not batch-invariant;
every decision reads what every rank has alike, so the ranks take the same path. Every other all-reduce, any model's,
is vLLM's. ``AKLR_DISABLE=kimi_k3_all_reduce@1.0`` turns it off."""

from __future__ import annotations

import logging

import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.kimi_k3.all_reduce.contract import KIMI_K3_ALL_REDUCE

__all__ = ["CODEC", "MIN_BYTES", "WIDTH", "takes"]

_LOGGER = logging.getLogger(__name__)
# the wire format: ROCm/ATOM's MiniMax-M3 recipe quantizes its all-reduces to int4 (AITER's quick reduce)
CODEC = "int4"
# aiter's custom all-reduce takes the TP group's calls under 64 MiB; RCCL the rest
MIN_BYTES = 64 << 20
WIDTH = 6144  # MiniMax-M3's hidden size
# the most rows kimi_k3_all_reduce's contract takes: more stay vLLM's (the ranks agree on that alike)
_MAX_ROWS = KIMI_K3_ALL_REDUCE.axes["n_tokens"].hi
_TP = 4
_MODEL = "vllm.models.minimax_m3."
# whether a forward context's attention layers are MiniMax-M3's, by the layers' table (vLLM's static forward context,
# the same object every step), the table kept with its verdict so that its id names it alone
_SERVES: dict[int, tuple[dict, bool]] = {}
_SEEN: set[int] = set()


def _minimax() -> bool:
    """Whether the forward running is MiniMax-M3's: its attention layers are vLLM's ``models.minimax_m3``; False
    outside a forward."""
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if not is_forward_context_available():
        return False
    layers = get_forward_context().no_compile_layers
    key = id(layers)
    if key not in _SERVES:
        _SERVES[key] = (layers, any(type(layer).__module__.startswith(_MODEL) for layer in layers.values()))
    return _SERVES[key][1]


def _batch_invariant() -> bool:
    """Whether vLLM runs batch-invariant (``VLLM_BATCH_INVARIANT``): its all-reduce then must not depend on the
    batch, and this route's size cutoff and rank-owned shares do, so the call stays vLLM's."""
    try:
        from vllm import envs
    except ImportError:
        return False
    return bool(envs.VLLM_BATCH_INVARIANT)


def takes(inp: torch.Tensor, world: int) -> bool:
    """Whether an all-reduce of ``inp`` over ``world`` ranks is the route's (MiniMax-M3 aside): bf16 rows 6144 wide,
    contiguous, ``MIN_BYTES`` or more and no more rows than the op takes, eager, the contract on, vLLM not
    batch-invariant. The same on every rank of a step."""
    return (
        world == _TP
        and inp.dtype == torch.bfloat16
        and inp.dim() == 2
        and inp.shape[1] == WIDTH
        and inp.shape[0] <= _MAX_ROWS
        and inp.is_contiguous()
        and inp.numel() * inp.element_size() >= MIN_BYTES
        and KIMI_K3_ALL_REDUCE.contract_id not in env.disabled_contracts()
        and not torch.cuda.is_current_stream_capturing()
        and not _batch_invariant()
    )


@vllm_route(
    "vllm.distributed.parallel_state.GroupCoordinator._all_reduce_out_place",
    "vllm.distributed.device_communicators.cuda_communicator.CudaCommunicator.all_reduce",
    versions=("0.35.0", "0.36.0"),
)
def _all_reduce(self, input_):
    """The TP group's all-reduce of a MiniMax-M3 prefill step's rows through ``kimi_k3_all_reduce`` at ``CODEC``,
    a new tensor; every other call is vLLM's."""
    from vllm.distributed import get_tp_group

    from aklr.plugins.vllm.models.kimi_k3.all_reduce import kimi_k3_all_reduce
    from aklr.plugins.vllm.models.kimi_k3.prefill_ar import _AGREED, kernel_group

    tp = get_tp_group()
    if self is not tp.device_communicator or not takes(input_, tp.world_size) or not _minimax():
        return FallbackReason.OUT_OF_CONTRACT
    # the width's first call is kernel_group's probe: while exporting, its own rows (the export counts the real calls)
    first = (input_.device, WIDTH, CODEC) not in _AGREED
    if kernel_group(input_.device, WIDTH, CODEC, rows=input_.shape[0] if env.AKLR_EXPORT else 1) is None:
        if env.AKLR_EXPORT and not first:
            # a width the TP group declined: the dispatcher still sees the call, so the export counts it
            kimi_k3_all_reduce.serving(input_, tp_size=tp.world_size, codec=CODEC)
        return FallbackReason.NO_WORKLOAD
    x = input_ if input_.data_ptr() % 16 == 0 else input_.clone()
    out = kimi_k3_all_reduce(x, tp_size=tp.world_size, codec=CODEC)
    if isinstance(out, FallbackReason):
        # the other ranks have launched it and wait in it for this one
        raise RuntimeError(
            f"aklr minimax_m3 prefill all-reduce: this rank's dispatcher declines ({out.value}) the {CODEC} "
            f"all-reduce every TP rank's agreed to serve ({KIMI_K3_ALL_REDUCE.contract_id} in AKLR_DISABLE runs "
            "vLLM's)"
        )
    if x.shape[0] not in _SEEN:
        _SEEN.add(x.shape[0])
        _LOGGER.warning("aklr minimax_m3 prefill all-reduce: %s rows of %s, %s", x.shape[0], WIDTH, CODEC)
    return out
