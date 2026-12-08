# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's prefill all-reduces on vLLM 0.34.0, through one codec entry (``all_reduce``).

A layer of a prefill step all-reduces three partial sums over the TP group: o_proj's (the attention's output, 7168
wide) and the latent-MoE tail's two (the routed latent, 3584 wide; the layer's MoE output, 7168 wide). The daily
recipe sets VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE, which turns vLLM's quick reduce off altogether: at a prefill
step's sizes the 7168-wide sums go to RCCL and the latent one to aiter's two-stage custom all-reduce (its 64 MB
cap). On MI355X TP8 at 6721 rows those take about 500 and 300 us, some 39% of the step.

An eager call of at least ``MIN_BYTES`` (16 MiB: the recipe's quick-reduce floor) of bf16 rows goes through
``all_reduce``, which runs ``CODEC``'s path:

- ``"bf16"``: the TP group's own all-reduce, what vLLM runs there now;
- ``"int8"`` / ``"int4"``: AKLR's ``kimi_k3_all_reduce`` at that codec, a FlyDSL kernel whose ranks wait on each
  other over peer memory: at a width's first call, every rank's at the same point, the TP group agrees on the
  dispatcher's verdict and sets the kernel's group state up through its runtime (once a kernel package: int4's is
  its own), its FAILED word watched after every step (the latent-MoE tail's ``failstop``); a width any rank's
  dispatcher declines stays with the TP group's own.

A call under ``MIN_BYTES``, of another dtype or layout, or inside a graph capture stays vLLM's. Every decision reads
only what every rank has alike (the shapes, the dtype, whether a graph is being captured), so the ranks take the
same path. ``AKLR_DISABLE=vllm_kimi_k3_prefill_all_reduce@1.0`` turns the entry off. The sites: o_proj's through
the route below on the decoder layer's attention call, the tail's two through the latent-MoE tail's route
(``latent_moe/api.py``)."""

from __future__ import annotations

import functools
import importlib
import logging

import torch
import torch.distributed as dist

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.models.kimi_k3.latent_moe import failstop

__all__ = [
    "CODEC",
    "CODECS",
    "MIN_BYTES",
    "ROUTE_ID",
    "all_reduce",
    "kernel_group",
    "takes",
]

_LOGGER = logging.getLogger(__name__)
# what AKLR_DISABLE names the entry by (it has no contract: the id names it for that alone)
ROUTE_ID = "vllm_kimi_k3_prefill_all_reduce@1.0"
CODECS = ("bf16", "int8", "int4")
# the codec of the prefill all-reduces: on the daily recipe less its synthetic acceptance, int4 kept GSM8K (1319:
# 0.950, int8 0.949, off 0.941) and the 8K long-context set (100, as int8 and off)
CODEC = "int4"
# the recipe's quick-reduce floor (VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB=16)
MIN_BYTES = 16 << 20
_LINEAR = "vllm.models.kimi_k3.amd.linear"
_SEEN: set[tuple[str, str]] = set()
# the bytes kimi_k3_all_reduce's dispatcher takes an operand's address on, alike on every rank
_ALIGN = 16
# kimi_k3_all_reduce's kernels' group state by (device, the kernel's package), None where it could not be set up
_GROUPS: dict[tuple[torch.device, str], object | None] = {}
_PATHS = {
    "int8": "AKLR's kimi_k3_all_reduce (int8)",
    "int4": "AKLR's kimi_k3_all_reduce (int4)",
    "bf16": "the TP group's own all-reduce (bf16)",
}


@functools.cache
def _enabled() -> bool:
    """Whether AKLR_DISABLE leaves the entry on, read once."""
    return ROUTE_ID not in env.disabled_contracts()


def takes(rows: int, width: int, dtype: torch.dtype) -> bool:
    """Whether an all-reduce of ``rows`` x ``width`` ``dtype`` is the entry's: on, eager, bf16, ``MIN_BYTES`` or
    more. The same on every rank of a step."""
    return (
        _enabled()
        and dtype == torch.bfloat16
        and rows * width * 2 >= MIN_BYTES
        and not torch.cuda.is_current_stream_capturing()
    )


def all_reduce(x: torch.Tensor, site: str) -> torch.Tensor:
    """The sum of ``x`` over vLLM's TP group by ``CODEC``'s path, a new tensor; ``x`` is a call ``takes``."""
    from vllm.distributed import tensor_model_parallel_all_reduce

    out, codec = None, "bf16"
    if (
        CODEC != "bf16"
        and x.dtype == torch.bfloat16
        and kernel_group(x.device, x.shape[-1], CODEC) is not None
    ):
        out, codec = _aklr(x, CODEC), CODEC
    if (site, codec) not in _SEEN:
        _SEEN.add((site, codec))
        _LOGGER.warning(
            "aklr kimi_k3 prefill all-reduce: %s, %s rows of %s, on %s",
            site,
            x.shape[0],
            x.shape[-1],
            _PATHS[codec],
        )
    return tensor_model_parallel_all_reduce(x) if out is None else out


def _aklr(x: torch.Tensor, codec: str) -> torch.Tensor:
    """``x``'s sum by kimi_k3_all_reduce at ``codec``, a width every rank's dispatcher serves: ``x`` contiguous
    and on its alignment (else a copy, aligned as every allocation), as on every rank."""
    from vllm.distributed import get_tp_group

    from aklr.plugins.vllm.models.kimi_k3.all_reduce import kimi_k3_all_reduce

    x = x.contiguous()
    if x.data_ptr() % _ALIGN:
        x = x.clone()
    out = kimi_k3_all_reduce(x, tp_size=get_tp_group().world_size, codec=codec)
    if isinstance(out, FallbackReason):
        # the other ranks have launched it and wait in it for this one
        raise RuntimeError(
            f"aklr kimi_k3 prefill all-reduce: this rank's dispatcher declines ({out.value}) the {codec} all-reduce "
            f"every TP rank's agreed to serve ({ROUTE_ID} in AKLR_DISABLE runs vLLM's)"
        )
    return out


@functools.cache
def kernel_group(device: torch.device, width: int, codec: str):
    """kimi_k3_all_reduce's ``codec`` kernel's group state on ``device`` for rows ``width`` wide, or None where any TP
    rank's dispatcher declines them or the group could not be set up; every rank calls it at the same point (the
    width's first prefill all-reduce), and it is kept for the process (``cache_clear`` forgets it).

    The ranks agree on the dispatcher's verdict (its rows are any size: one row asks for all), then the serving
    kernel's runtime sets its group up over vLLM's TP group (``setup(cpu_group, rank, world, device)``, once a kernel
    package and device). Its waits give up no sooner than vLLM gives up on the step, and its FAILED word is checked
    after every step (``failstop``), which stops vLLM before such a step's output leaves the worker. Pipeline
    parallelism stays vLLM's: only its last stage's output passes that check."""
    from vllm.distributed import get_pp_group, get_tp_group

    from aklr.plugins.vllm.models.kimi_k3.all_reduce import kimi_k3_all_reduce

    tp = get_tp_group()
    probe = torch.empty((1, width), dtype=torch.bfloat16, device=device)
    served = kimi_k3_all_reduce.serving(probe, tp_size=tp.world_size, codec=codec)
    reason = served.value if isinstance(served, FallbackReason) else None
    if reason is None and get_pp_group().world_size != 1:
        reason = "pipeline parallel"
    reasons = [reason]
    if tp.cpu_group is not None:
        reasons = [None] * tp.world_size
        dist.all_gather_object(reasons, reason, group=tp.cpu_group)
    if any(r is not None for r in reasons):
        _LOGGER.warning(
            "aklr kimi_k3 prefill all-reduce: no %s all-reduce for %s columns (%s)",
            codec,
            width,
            next(r for r in reasons if r is not None),
        )
        return None
    # the kernel's module (aklr's Python builders' metadata): its package holds the kernel's runtime
    package = served.misc["module_name"].rpartition(".")[0]
    if (device, package) not in _GROUPS:
        runtime = importlib.import_module(f"{package}.runtime")
        group = runtime.setup(tp.cpu_group, tp.rank_in_group, tp.world_size, device)
        if group is not None:
            group.wait_seconds = max(group.wait_seconds, _step_seconds())
            failstop.watch(group)
        _GROUPS[device, package] = group
    return _GROUPS[device, package]


def _step_seconds() -> int:
    """How long vLLM lets a step run: its executor's timeout on a worker's execute_model."""
    from vllm import envs

    return int(envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS)


def _rows(hidden_states) -> int:
    """Rows of the attention input: a tensor, or vLLM's QuantizedActivation (its original shape)."""
    shape = getattr(hidden_states, "orig_shape", None)
    return int(shape[0] if shape is not None else hidden_states.shape[0])


@vllm_route(
    f"{_LINEAR}.KimiDecoderLayer.forward_attn_residual",
    f"{_LINEAR}.KimiDecoderLayer._run_self_attn",
    versions=("0.34.0",),
)
def _run_self_attn(self, positions, hidden_states):
    """A decoder layer's attention whose o_proj all-reduce is the entry's: vLLM's attention as it is, its o_proj
    left unreduced for the length of the call, then that partial sum through ``all_reduce``. Every other call is
    vLLM's."""
    o_proj = getattr(self.self_attn, "o_proj", None)
    if (
        o_proj is None
        or not getattr(o_proj, "reduce_results", False)
        or getattr(o_proj, "tp_size", 1) == 1
        or getattr(o_proj, "skip_bias_add", False)
        or getattr(o_proj, "bias", None) is not None
    ):
        return FallbackReason.OUT_OF_CONTRACT
    if not takes(_rows(hidden_states), o_proj.output_size, o_proj.params_dtype):
        return FallbackReason.NO_WORKLOAD
    o_proj.reduce_results = False
    try:
        partial = original(_run_self_attn)(self, positions, hidden_states)
    finally:
        o_proj.reduce_results = True
    return all_reduce(partial, "o_proj")
