# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The target's FULL CUDA graph writes its outputs into vLLM's persistent rows itself (vLLM's
``ModelCudaGraphManager``).

A captured graph's outputs live in the graph's memory pool, so vLLM's capture copies them into rows that outlive the
replay (``store_capture_output``: ``hidden_states`` and each DSpark capture of ``aux_hidden_states``), four copies
at the end of the target's graph on DeepSeek-V4.1-Flash, about 4 us each. The route has their producers write those
rows: the model's final norm (``RMSNorm``, AITER's rmsnorm) writes the hidden-state rows, and the mono layers, which
write each DSpark capture into a tensor they are handed (``mono_layer``), are handed the capture's rows
(``capture_rows``). The capture's copies are then of rows onto themselves, which PyTorch does without a launch, so
the graph has none. vLLM makes the rows at the first warmup of its capture, from the first outputs, before any graph
is captured; the route writes them only inside the capture of a FULL graph, where vLLM's copy would write the same
rows after the model's last launch (nothing in the graph reads them between). The runner's graph manager and model
are recorded as vLLM's runner starts its captures (``GPUModelRunner.capture_model``).

Where vLLM's copies stay: a process without DeepSeek-V4.1's DSpark speculator; a model other than DeepSeek-V4.1's
target, or with sequence parallelism; PIECEWISE graphs and graphs of micro-batches (whose outputs are not the norm's
rows); outputs of another shape or dtype than the rows; rows that vLLM's dispatch does not norm with AITER's HIP
rmsnorm or whose norm by it differed from vLLM's at their count's first call outside a capture.

``AKLR_DISABLE=deepseek_v41_target_head_rows@1.0`` turns the route off."""

from __future__ import annotations

import weakref

import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.models.deepseek_v41.step_prep.checks import verdict
from aklr.plugins.vllm.models.deepseek_v41.step_prep.speculators import draft_speculators

__all__ = ["ROUTE_ID", "capture_rows"]

# what AKLR_DISABLE names the route by
ROUTE_ID = "deepseek_v41_target_head_rows@1.0"
_VERSIONS = ("0.35.0",)
_GROUP = "deepseek_v41.target_head_rows"
_RUNNER = "vllm.v1.worker.gpu.model_runner.GPUModelRunner"
_NORM = "vllm.model_executor.layers.layernorm.RMSNorm"
_TARGET = ("vllm.models.deepseek_v41.amd.model", "DeepseekV4Model")
# by DeepSeek-V4.1 target model (DeepseekV4Model): the graph manager capturing it
_MANAGERS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
# by the target model's final norm: the model
_HEADS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
# whether vLLM's runner is capturing its graphs (their warmups included), where alone the final norm's route serves
_CAPTURING = [False]


def _target(model):
    """The DeepSeek-V4.1 target (``DeepseekV4Model``) of the model vLLM captures, or None."""
    for inner in (
        getattr(getattr(model, "language_model", None), "model", None),
        getattr(model, "model", None),
    ):
        kind = type(inner)
        if (kind.__module__, kind.__qualname__) == _TARGET:
            return inner
    return None


def _full_graph() -> bool:
    """Whether the forward being captured is of a FULL graph."""
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context, is_forward_context_available

    return (
        is_forward_context_available() and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL
    )


def _manager(model):
    """The graph manager capturing ``model`` (a DeepseekV4Model) now, where the route serves; else None."""
    held = _MANAGERS.get(model)
    manager = held() if held is not None else None
    if (
        manager is None
        or ROUTE_ID in env.disabled_contracts()
        or not torch.cuda.is_current_stream_capturing()
        or not draft_speculators()
        or getattr(model, "use_sequence_parallel", False)
        or getattr(manager, "ubatch_runner", None) is not None
        or not _full_graph()
    ):
        return None
    return manager


def capture_rows(model, index: int, rows: int, width: int, like: torch.Tensor) -> torch.Tensor | None:
    """vLLM's persistent rows of the target's ``index``-th DSpark capture, ``rows`` by ``width`` of ``like``'s dtype
    and device, for the mono layers to write the capture into inside a capture; else None (vLLM's copy stays)."""
    manager = _manager(model)
    if manager is None or not manager.use_aux_hidden_state_outputs or index >= len(manager.aux_hidden_states):
        return None
    held = manager.aux_hidden_states[index]
    if (
        held.dim() != 2
        or held.dtype != like.dtype
        or held.device != like.device
        or held.shape[0] < rows
        or held.shape[1] != width
    ):
        return None
    return held[:rows]


@vllm_route("vllm.v1.worker.gpu_worker.Worker._compile_or_warm_up_model", f"{_RUNNER}.capture_model", versions=_VERSIONS, group=_GROUP)  # fmt: skip
def _capture_model(self, *, profile_only=False):
    """vLLM's captures of the runner's graphs, its graph manager recorded with the DeepSeek-V4.1 target it captures
    and that model's final norm."""
    target = _target(getattr(self, "model", None))
    manager = getattr(self, "cudagraph_manager", None)
    if target is not None and manager is not None:
        _MANAGERS[target] = weakref.ref(manager)
        norm = getattr(target, "norm", None)
        if norm is not None:
            _HEADS[norm] = target
    _CAPTURING[0] = True
    try:
        return original(_capture_model)(self, profile_only=profile_only)
    finally:
        _CAPTURING[0] = False


def _norms_alike(norm, x: torch.Tensor) -> bool:
    """Whether AITER's ``rmsnorm`` of ``x`` into rows of its own is ``norm(x)``: what vLLM's dispatch runs for ``x``,
    and at ``x``'s row count's first call outside a capture (the warmup before the capture) the same bytes on random
    rows."""
    import vllm.envs as envs
    from aiter.ops.rmsnorm import rmsnorm
    from vllm import ir

    if envs.VLLM_BATCH_INVARIANT or norm.variance_size_override is not None or not norm.has_weight:
        return False
    weight = norm.weight.data
    if (
        x.dim() != 2
        or x.element_size() != 2
        or x.shape[-1] > 8192
        or x.shape[-1] % 8
        or not x.is_contiguous()
        or ir.ops.rms_norm.dispatch(x, weight, norm.variance_epsilon, None).provider != "aiter"
    ):
        return False

    def same() -> bool:
        rows = torch.randn_like(x)
        theirs = torch.empty_like(rows)
        rmsnorm(theirs, rows, weight, norm.variance_epsilon)
        return torch.equal(original(_norm)(norm, rows), theirs)

    return bool(
        verdict(("deepseek_v41_target_final_norm", id(norm), x.shape[0]), same, "DeepSeek-V4.1 final norm")
    )


@vllm_route(f"{_NORM}.forward_cuda", f"{_NORM}.forward_native", versions=_VERSIONS, group=_GROUP)
def _norm(self, x, residual=None):
    """The target's final norm of ``x`` into vLLM's persistent hidden-state rows, inside a capture."""
    if ROUTE_ID in env.disabled_contracts():
        return FallbackReason.DISABLED
    model = _HEADS.get(self)
    # a served step's norm (eager, as a prompt's: rows of a count no capture ran) is vLLM's: its check would wait for
    # the device
    if (
        model is None
        or not _CAPTURING[0]
        or residual is not None
        or not isinstance(x, torch.Tensor)
        or not _norms_alike(self, x)
    ):
        return FallbackReason.OUT_OF_CONTRACT
    manager = _manager(model)
    held = None if manager is None else manager.hidden_states
    if (
        held is None
        or held.dim() != 2
        or held.dtype != x.dtype
        or held.device != x.device
        or held.shape[1] != x.shape[1]
        or held.shape[0] < x.shape[0]
    ):
        return FallbackReason.OUT_OF_CONTRACT
    from aiter.ops.rmsnorm import rmsnorm

    out = held[: x.shape[0]]
    rmsnorm(out, x, self.weight.data, self.variance_epsilon)
    return out
