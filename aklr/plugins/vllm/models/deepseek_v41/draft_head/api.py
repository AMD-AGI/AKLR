# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The draft head's api, and the draft's base logits by it for the draft Markov split's route.

The draft Markov split's route (``draft_markov_split``) asks ``logits`` for this rank's columns of the draft's base
logits of a step, which vLLM computes as ``logits_processor(lm_head, norm(head_hidden[rows]), skip_gather=True)``.
``logits`` answers from a copy of the rank's LM head rows times the draft's final norm weight in FP8 E4M3, at a
float32 scale a row, which it makes at the first eager call the dispatcher serves and keeps with the draft; and None,
for vLLM's head, where the head or the norm is not what the op computes (``_judge``), where the dispatcher declines
the call on some rank (``ranks.agreed``, asked before the copy exists on views of the head's own bytes), where a
graph is being captured before the copy is made, or where the copy cannot be made on some TP rank (memory). The ranks
agree only so that they draft alike: the op waits on no other rank.

The draft's proposals change, not what is served: the target verifies them with its own bf16 head, and the Markov
steps draw a sampled request's tokens from the very logits its draft logits cache keeps for the rejection sampler.
The copy is of the weights at that first call: weights loaded again into the same modules later in the process
leave it stale, which lowers the acceptance only, until ``forget``."""

from __future__ import annotations

import logging
import weakref
from types import SimpleNamespace

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm import ranks
from aklr.plugins.vllm.models.deepseek_v41.draft_head.contract import DEEPSEEK_V41_DRAFT_HEAD

__all__ = ["deepseek_v41_draft_head", "forget", "logits"]

_LOGGER = logging.getLogger(__name__)
_FP8_MAX = 448.0  # E4M3's largest finite value
_CHUNK = 4096  # head rows quantized at a time: a float32 chunk of 80 MB at width 5120
_SEEN: set[str] = set()
# a draft model -> its FP8 head (weight, scale, eps; until made, views of the head's bytes), or why the op does not
# take its head
_COPIES: weakref.WeakKeyDictionary[torch.nn.Module, SimpleNamespace | str] = weakref.WeakKeyDictionary()
# the dispatcher's agreed verdict by (device, capturing, rows)
_VERDICTS: dict[tuple, tuple[FallbackReason | None, str | None]] = {}


@api(DEEPSEEK_V41_DRAFT_HEAD)
def deepseek_v41_draft_head(hidden, rows, weight, scale, eps=1e-6, logits=None): ...


def forget() -> None:
    """Forget the copies and verdicts of this process: the next call makes and agrees them anew. For weights
    loaded again and for tests, never under a running step."""
    _COPIES.clear()
    _VERDICTS.clear()
    _SEEN.clear()


def _once(reason: str) -> None:
    if reason not in _SEEN:
        _SEEN.add(reason)
        _LOGGER.debug("aklr DeepSeek-V4.1 draft head runs vLLM's head: %s", reason)


def _judge(model) -> str | None:
    """Why the op does not take ``model``'s head, else None: from its modules alone, the same on every rank."""
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

    head, norm, processor = model.lm_head, model.model.norm, model.logits_processor
    weight = head.weight
    checks = (
        ("a quantized LM head", not isinstance(head.quant_method, UnquantizedEmbeddingMethod)),
        (
            "an LM head not of bf16 rows",
            weight.dtype != torch.bfloat16 or weight.dim() != 2 or not weight.is_contiguous(),
        ),
        ("an LM head with a bias", getattr(head, "bias", None) is not None),
        ("logits in another dtype", processor.head_dtype not in (None, torch.bfloat16)),
        (
            "a final norm other than vLLM's weighted RMSNorm",
            type(norm) is not RMSNorm
            or not norm.has_weight
            or norm.variance_size_override is not None
            or tuple(norm.weight.shape) != (weight.shape[-1],)
            or norm.weight.dtype != torch.bfloat16,
        ),
    )
    failed = [name for name, bad in checks if bad]
    return ", ".join(failed) or None


def _quantize(weight: torch.Tensor, norm_weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The rows of ``weight`` times ``norm_weight`` in FP8 E4M3, each at the float32 scale of its largest magnitude
    over 448 (1 for a row of zeros)."""
    q = torch.empty(weight.shape, dtype=torch.float8_e4m3fn, device=weight.device)
    scale = torch.empty(weight.shape[0], dtype=torch.float32, device=weight.device)
    g = norm_weight.float()
    for start in range(0, weight.shape[0], _CHUNK):
        end = start + _CHUNK
        rows = weight[start:end].float() * g
        s = rows.abs().amax(dim=1) / _FP8_MAX
        s = torch.where(s > 0, s, torch.ones_like(s))
        q[start:end] = (rows / s[:, None]).clamp_(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
        scale[start:end] = s
    return q, scale


def _held(model) -> SimpleNamespace | str:
    """What ``logits`` keeps of ``model``'s head: until the copy is made, views of the bf16 head's own bytes with the
    copy's shapes, dtypes and strides, on which the dispatcher's verdict is asked without a byte allocated (it reads
    no value); else why the op does not take the head. From its modules alone, the same on every rank."""
    why = _judge(model)
    if why is not None:
        return why
    head = model.lm_head.weight
    flat = head.view(-1)
    return SimpleNamespace(
        weight=flat.view(torch.uint8)[: head.numel()].view(head.shape).view(torch.float8_e4m3fn),
        scale=flat[: 2 * head.shape[0]].view(torch.float32),
        eps=float(model.model.norm.variance_epsilon),
        made=False,
    )


def _make(model, held: SimpleNamespace, cpu_group) -> bool:
    """``model``'s FP8 head into ``held``, made on every rank or on none (memory)."""
    try:
        weight, scale = _quantize(model.lm_head.weight, model.model.norm.weight)
    except torch.OutOfMemoryError:
        weight = scale = None
    if not ranks.all_ranks(weight is not None, cpu_group):
        return False
    held.weight, held.scale, held.made = weight, scale, True
    # every rank made its copy: TP rank 0 says so, as a warning so that it shows at any vLLM log level
    if cpu_group is None or torch.distributed.get_rank(cpu_group) == 0:
        _LOGGER.warning(
            "aklr DeepSeek-V4.1 draft head: the draft's base logits from an FP8 copy of the LM head (%d x %d a rank)",
            *weight.shape,
        )
    return True


def logits(model, hidden: torch.Tensor, rows: torch.Tensor, cpu_group) -> torch.Tensor | None:
    """This rank's columns of the draft's base logits of ``hidden[rows]`` (the draft head's hidden states before the
    final norm) by the op, from ``model``'s FP8 head, made at the first eager call the dispatcher serves; None where
    vLLM's head runs. Every rank of ``cpu_group`` (the TP group's) calls it at the same point."""
    held = _COPIES.get(model)
    if held is None:
        held = _COPIES[model] = _held(model)
    if isinstance(held, str):
        _once(held)
        return None
    capturing = torch.cuda.is_current_stream_capturing()
    args, kwargs = (hidden, rows, held.weight, held.scale), {"eps": held.eps}
    reason, _ = ranks.agreed(
        deepseek_v41_draft_head, args, kwargs, (hidden.device, capturing, rows.shape[0]), cpu_group, _VERDICTS
    )
    if reason is not None:
        _once(f"the dispatcher's verdict at {rows.shape[0]} rows: {reason.value}")
        return None
    if not held.made:
        if capturing:
            _once("the FP8 copy is made at an eager call, not in a graph's capture")
            return None
        if not _make(model, held, cpu_group):
            held = _COPIES[model] = "no memory for the FP8 copy of the LM head on some TP rank"
            _once(held)
            return None
        args = (hidden, rows, held.weight, held.scale)
    out = deepseek_v41_draft_head(*args, **kwargs)
    return None if isinstance(out, FallbackReason) else out
