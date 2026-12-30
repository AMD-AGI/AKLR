# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's prefill all-reduces on vLLM 0.34.0 and 0.35.0, through one codec entry (``all_reduce``).

A layer of a prefill step all-reduces three partial sums over the TP group: o_proj's (the attention's output, 7168
wide) and the latent-MoE tail's two (the routed latent, 3584 wide; the layer's MoE output, 7168 wide). The daily
recipe sets VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE, which turns vLLM's quick reduce off altogether: at a prefill
step's sizes the 7168-wide sums go to RCCL and the latent one to aiter's two-stage custom all-reduce (its 64 MB
cap). On MI355X TP8 at 6721 rows those take about 500 and 300 us, some 39% of the step.

A call of at least ``MIN_BYTES`` (16 MiB: the recipe's quick-reduce floor) of bf16 rows goes through
``all_reduce``, which runs ``CODEC``'s path:

- ``"bf16"``, the default: the TP group's own all-reduce. The entry takes no call (``takes``), so vLLM runs its own;
- ``"int8"`` / ``"int4"``: AKLR's ``kimi_k3_all_reduce`` at that codec, a FlyDSL kernel whose ranks wait on each
  other over peer memory: at a width's first call, every rank's at the same point, the TP group agrees on the
  dispatcher's verdict and sets the kernel's group state up through its runtime (once a kernel package: int4's is
  its own), its FAILED word watched after every step (the latent-MoE tail's ``failstop``); a width any rank's
  dispatcher declines stays with the TP group's own.

A call under ``MIN_BYTES`` or over kimi_k3_all_reduce's rows, or of another dtype or layout, stays vLLM's. On vLLM
0.35.0 a prefill step replays graph segments (``VLLM_USE_BREAKABLE_CUDAGRAPH``, the recipe's capture sizes reaching
its token budget), so the entry takes a call inside a graph capture too, but only of a width the TP group agreed on
and set up at an eager call before (vLLM runs each capture's step eagerly before capturing it): a capture asks the
group nothing, and the kernel's launch, recorded into the graph, reads its operands at the graph's own addresses
and reaches the other ranks through the group's peer buffer, its rounds counted on the device, so every replay is a
call. kimi_k3_all_reduce's rows are any size, one Point a width, so the eager call that agreed a width warmed the
Point of every later call of it, and the dispatcher serves such a call inside a capture as on every rank. Every
decision reads only what every rank has alike (the shapes, the dtype, whether a graph is being captured, the
group's verdicts), so the ranks take the same path.
``AKLR_DISABLE=kimi_k3_all_reduce@1.0`` turns the entry off, whatever its codec. While exporting (``AKLR_EXPORT``)
the dispatcher sees each eager call of a width it declined too, so the export counts every all-reduce the model
makes outside a capture. The sites: o_proj's through the route below on the decoder layer's
attention call, the tail's two through the latent-MoE tail's route (``latent_moe/api.py``).

At bf16, on vLLM 0.35.0, a large prefill step's o_proj and MoE out are instead reduce-scattered over its rows
(``row_shard``), which these two sites leave unreduced for it."""

from __future__ import annotations

import importlib
import logging

import torch
import torch.distributed as dist

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import ranks
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.models.kimi_k3 import row_shard
from aklr.plugins.vllm.models.kimi_k3.all_reduce.contract import KIMI_K3_ALL_REDUCE

__all__ = [
    "CODEC",
    "CODECS",
    "MIN_BYTES",
    "all_reduce",
    "kernel_group",
    "row_sharding",
    "takes",
]

_LOGGER = logging.getLogger(__name__)
CODECS = ("bf16", "int8", "int4")
# the codec of the prefill all-reduces: bf16, the model's own precision, so AKLR on sums what vLLM alone sums. int4
# and int8 put quantized partial sums on the wire: not the default, whatever they save
CODEC = "bf16"
# the recipe's quick-reduce floor (VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB=16)
MIN_BYTES = 16 << 20
# kimi_k3_all_reduce's most rows: a longer call is not the contract's, whatever its width
_MAX_ROWS = KIMI_K3_ALL_REDUCE.axes["n_tokens"].hi
_LINEAR = "vllm.models.kimi_k3.amd.linear"
_SEEN: set[tuple[str, str]] = set()
# the bytes kimi_k3_all_reduce's dispatcher takes an operand's address on, alike on every rank
_ALIGN = 16
# kimi_k3_all_reduce's kernels' group state by (device, the kernel's package), None where it could not be set up
_GROUPS: dict[tuple[torch.device, str], object | None] = {}
# the TP group's verdict on a width (kernel_group): its kernel's group state by (device, width, codec), or None
_AGREED: dict[tuple[torch.device, int, str], object | None] = {}
_PATHS = {
    "int8": "AKLR's kimi_k3_all_reduce (int8)",
    "int4": "AKLR's kimi_k3_all_reduce (int4)",
    "bf16": "the TP group's own all-reduce (bf16)",
}


def _enabled() -> bool:
    """Whether the entry is on: at a codec of AKLR's (at bf16 every all-reduce stays vLLM's, on vLLM's own path),
    unless AKLR_DISABLE (as ``env`` read it) names kimi_k3_all_reduce's contract."""
    return CODEC != "bf16" and KIMI_K3_ALL_REDUCE.contract_id not in env.disabled_contracts()


def row_sharding() -> bool:
    """Whether a large prefill step may be row-sharded (``row_shard``): at bf16, whose sums its reduce-scatters are,
    unless AKLR_DISABLE names kimi_k3_all_reduce's contract."""
    return CODEC == "bf16" and KIMI_K3_ALL_REDUCE.contract_id not in env.disabled_contracts()


def takes(rows: int, width: int, dtype: torch.dtype) -> bool:
    """Whether an all-reduce of ``rows`` x ``width`` ``dtype`` is the entry's: on, bf16, ``MIN_BYTES`` or more, no
    more rows than kimi_k3_all_reduce takes, and outside a graph capture or of a width the TP group agreed to serve
    before it (``_agreed``). The same on every rank of a step. Its callers ask it in the capture state of the
    ``all_reduce`` they make next, so inside a capture ``all_reduce`` gets only an agreed width's call: it asks the
    group nothing there, and the dispatcher serves the call (the width's one Point, warmed at the eager call that
    agreed it)."""
    return (
        _enabled()
        and dtype == torch.bfloat16
        and rows <= _MAX_ROWS
        and rows * width * 2 >= MIN_BYTES
        and (not torch.cuda.is_current_stream_capturing() or _agreed(width))
    )


def _agreed(width: int) -> bool:
    """Whether the TP group agreed, at an eager call before, to serve rows ``width`` wide at ``CODEC`` (a worker
    process has one device): inside a capture the entry asks the group nothing, so only such a width is its."""
    return any(w == width and c == CODEC and group is not None for (_, w, c), group in _AGREED.items())


def all_reduce(x: torch.Tensor, site: str) -> torch.Tensor:
    """The sum of ``x`` over vLLM's TP group by ``CODEC``'s path, a new tensor; ``x`` is a call ``takes``."""
    from vllm.distributed import tensor_model_parallel_all_reduce

    out, codec = None, "bf16"
    if CODEC != "bf16" and x.dtype == torch.bfloat16:
        key = (x.device, x.shape[-1], CODEC)
        # the width's first call: kernel_group's probe is this call while exporting
        first = key not in _AGREED
        if kernel_group(*key, rows=x.shape[0] if env.AKLR_EXPORT else 1) is not None:
            out, codec = _aklr(x, CODEC), CODEC
        elif env.AKLR_EXPORT and not first:
            # a width the TP group declined: the dispatcher still sees the call, so the export counts it
            from vllm.distributed import get_tp_group

            from aklr.plugins.vllm.models.kimi_k3.all_reduce import kimi_k3_all_reduce

            kimi_k3_all_reduce.serving(x, tp_size=get_tp_group().world_size, codec=CODEC)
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
            f"every TP rank's agreed to serve ({KIMI_K3_ALL_REDUCE.contract_id} in AKLR_DISABLE runs vLLM's)"
        )
    return out


def kernel_group(device: torch.device, width: int, codec: str, rows: int = 1):
    """kimi_k3_all_reduce's ``codec`` kernel's group state on ``device`` for rows ``width`` wide, or None where any TP
    rank's dispatcher declines them or the group could not be set up; every rank calls it at the same point (the
    width's first prefill all-reduce), and it is kept for the process (``kernel_group.cache_clear`` forgets it).

    The ranks agree on the dispatcher's verdict on a probe of ``rows`` rows (its rows are any size: one row asks for
    all; the entry's probe while exporting is the call's own rows, so a probe the dispatcher declines is counted as
    that call, not as a call of one row), then the serving
    kernel's runtime sets its group up over vLLM's TP group (``setup(cpu_group, rank, world, device)``, once a kernel
    package and device). Its waits give up no sooner than vLLM gives up on the step, and its FAILED word is checked
    after every step (``failstop``), which stops vLLM before such a step's output leaves the worker. Pipeline
    parallelism stays vLLM's: only its last stage's output passes that check."""
    key = (device, width, codec)
    if key not in _AGREED:
        _AGREED[key] = _agreed_group(device, width, codec, rows)
    return _AGREED[key]


kernel_group.cache_clear = _AGREED.clear


def _agreed_group(device: torch.device, width: int, codec: str, rows: int):
    """``kernel_group``'s verdict, asked once a width."""
    from vllm.distributed import get_pp_group, get_tp_group

    from aklr.plugins.vllm.models.kimi_k3.all_reduce import kimi_k3_all_reduce

    tp = get_tp_group()
    probe = torch.empty((rows, width), dtype=torch.bfloat16, device=device)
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
            ranks.watch(
                group, "Kimi-K3 prefill all-reduce (kimi_k3_all_reduce)", KIMI_K3_ALL_REDUCE.contract_id
            )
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
    versions=("0.34.0", "0.35.0", "0.36.0"),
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
    sharded = row_shard.sharding(_rows(hidden_states))
    if not sharded and not takes(_rows(hidden_states), o_proj.output_size, o_proj.params_dtype):
        return FallbackReason.NO_WORKLOAD
    o_proj.reduce_results = False
    try:
        partial = original(_run_self_attn)(self, positions, hidden_states)
    finally:
        o_proj.reduce_results = True
    return row_shard.partial(partial) if sharded else all_reduce(partial, "o_proj")
