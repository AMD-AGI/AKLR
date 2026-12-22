# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The boundary router's api and its vLLM routes.

At the decode rows Ergo's ``amd_kernels`` routes leave to the stock path (more than
``ROUTER_MAX_ROWS``, 288: c48's 336), vLLM runs a MoE layer's attention boundary and router as
seven launches: ``AllReduceBoundary``'s fallback (the all-reduce, then the Triton
``residual_norm``), then in ``ErgoMoE._routing`` the gate GEMM, AITER's biased top-k, the routed
scaling and the padding mask. Two routes make the stretch after the all-reduce one op call:

- ``_layer`` (through ``ergo.layer``'s route, which the prefill overlap shares) replaces
  ``ErgoDecoderLayer.forward`` with the layer's own body, vLLM's calls in
  vLLM's order: the attention, the all-reduce of its partial where the attention boundary route
  left it unreduced (the stock fallback's own all-reduce), the op, then ``self.feed_forward`` and
  the FFN boundary as vLLM calls them;
- ``_routing`` hands ``ErgoMoE._forward_amd_kernels`` the op's routing of the rows the layer just
  gave it (the MXFP8 rows, top-8 weights and ids, as ``moe_router`` does at fewer rows) instead of
  the stock gate and router; any other call is vLLM's.

The op is not collective and its inputs are the same on every rank (the all-reduced branch, the
replicated residual stream and router), so its outputs are too. Whether a layer is served is
decided only from what every rank has alike (the layer's modules, the step's rows) and from the
dispatcher's verdict, which the ranks agree on over the TP group at a row count's first eager
call; a row count without a verdict is not captured into a graph with the op. Each distinct reason
a layer stays vLLM's is logged once on rank 0, at warning level. ``AKLR_DISABLE=ergo_boundary_router@1.0``
hands every call to vLLM."""

from __future__ import annotations

import functools
import importlib
import json
import logging

import torch
import torch.distributed as dist

from aklr.core.contract.locate import committed_schema_paths, op_dir
from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.ergo.boundary_router.contract import ERGO_BOUNDARY_ROUTER

__all__ = ["ergo_boundary_router"]

_LOGGER = logging.getLogger(__name__)
# the ROCm nightly 44d15cc4 with Ergo's AMD path (vllm/vllm-openai-rocm:amazon-fmr-ergo-36a9c105)
_VERSIONS = ("0.35.0rc1.dev928",)
_GROUP = "ergo_boundary_router"
_MODEL = "vllm.models.ergo.amd.model"
_MOE = "vllm.models.ergo.amd.moe"
_SEEN: set[str] = set()
# what keeps a layer from being the op's, by the layer (its id): its modules do not change once loaded
_LAYERS: dict[int, tuple[str, ...]] = {}
# the ranks' agreed dispatcher verdict by (device, rows)
_VERDICTS: dict[tuple[torch.device, int], FallbackReason | None] = {}
# a MoE (its id) -> (the rows the layer hands it, the op's routing of them), for its next _routing
_PENDING: dict[int, tuple[torch.Tensor, tuple[torch.Tensor, ...]]] = {}


@api(ERGO_BOUNDARY_ROUTER)
def ergo_boundary_router(
    branch,
    residual,
    post_weight,
    branch_coef,
    residual_coef,
    next_weight,
    gate_weight,
    router_bias,
    is_padding,
    eps=1e-12,
    routed_scaling_factor=2.8284271247461903,
    residual_out=None,
    ffn_input=None,
    codes=None,
    scales=None,
    topk_weights=None,
    topk_ids=None,
): ...


def _is_rank0() -> bool:
    try:
        from vllm.distributed import get_tp_group

        return get_tp_group().rank_in_group == 0
    except (ImportError, AssertionError, RuntimeError):
        return not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0


def _once(reason: str) -> None:
    if reason not in _SEEN:
        _SEEN.add(reason)
        if _is_rank0():
            _LOGGER.warning("aklr Ergo boundary router stays vLLM's: %s", reason)


@functools.cache
def _committed_rows() -> frozenset[int]:
    """The row counts the committed schemas of the op serve: a step of any other is vLLM's before
    the dispatcher's verdict, which the ranks agree on with a collective at each new row count."""
    paths = committed_schema_paths(op_dir(ERGO_BOUNDARY_ROUTER.op_package))
    return frozenset(w["axes"]["n_rows"] for path in paths for w in json.loads(path.read_text())["workloads"])


def _out_of_contract(layer) -> tuple[str, ...]:
    """What keeps the layer from being the op's, if anything, from its modules alone (the same on
    every rank); shapes and dtypes are the op's to judge."""
    key = id(layer)
    if key not in _LAYERS:
        moe = importlib.import_module(_MOE)
        ffn = layer.feed_forward
        is_moe = isinstance(ffn, moe.ErgoMoE)
        wo = layer.attention.wo
        checks = (
            ("the monokernel serves the layer", layer.mono is not None),
            ("a dense FFN", not is_moe),
            ("the experts are not amd_kernels' (moe_experts)", is_moe and ffn.akr_experts is None),
            ("TP-sharded or sequence-parallel experts", is_moe and (ffn.tp_experts or ffn.is_sequence_parallel)),
            ("a quantized or biased gate", is_moe and (ffn.gate.weight.dtype != torch.bfloat16 or ffn.gate.bias is not None)),
            # the boundary route defers wo's reduction to the boundary; without it wo reduces itself
            ("wo's partial without a boundary to reduce it", not wo.reduce_results and layer.attn_boundary is None),
        )  # fmt: skip
        _LAYERS[key] = tuple(name for name, bad in checks if bad)
    return _LAYERS[key]


@functools.cache
def _no_padding(device: torch.device, n_rows: int) -> torch.Tensor:
    return torch.zeros(n_rows, dtype=torch.bool, device=device)


def _padding(n_rows: int, device: torch.device) -> torch.Tensor:
    """vLLM's MoE padding mask of the step's rows, or none padded where vLLM marks none."""
    from vllm.model_executor.layers.fused_moe.router.base_router import get_moe_padding_mask

    mask = get_moe_padding_mask(n_rows)
    return _no_padding(device, n_rows) if mask is None else mask


def _args(layer, branch, residual, is_padding):
    ffn, attn_res = layer.feed_forward, layer.post_attention_residual
    return dict(
        branch=branch,
        residual=residual,
        post_weight=layer.post_attention_norm.weight,
        branch_coef=attn_res.branch_coefficient,
        residual_coef=attn_res.residual_coefficient,
        next_weight=layer.ffn_norm.weight,
        gate_weight=ffn.gate.weight,
        router_bias=ffn.router_bias,
        is_padding=is_padding,
        eps=float(layer.post_attention_norm.variance_epsilon),
        routed_scaling_factor=float(ffn.routed_scaling_factor),
    )


def _outputs(residual: torch.Tensor, topk: int) -> dict[str, torch.Tensor]:
    """The op's outputs for the rows of ``residual`` (the call's key reads topk and the scales'
    width from them)."""
    n_rows, hidden = residual.shape
    new = functools.partial(torch.empty, device=residual.device)
    return dict(
        residual_out=torch.empty_like(residual),
        ffn_input=new((n_rows, hidden), dtype=torch.bfloat16),
        codes=new((n_rows, hidden), dtype=torch.uint8),
        scales=new((n_rows, hidden // 32), dtype=torch.uint8),
        topk_weights=new((n_rows, topk), dtype=torch.float32),
        topk_ids=new((n_rows, topk), dtype=torch.int32),
    )


def _verdict(layer, residual) -> FallbackReason | None:
    """The ranks' agreed dispatcher verdict for the step's rows, asked at the row count's first
    eager call (every rank reaches it at the same layer of the same step); a row count it serves
    is called once on zeros there, before any graph capture."""
    n_rows, device = residual.shape[0], residual.device
    key = (device, n_rows)
    if key not in _VERDICTS:
        if torch.cuda.is_current_stream_capturing():
            _once(f"{n_rows} rows: {FallbackReason.NOT_WARMED.value}")
            return FallbackReason.NOT_WARMED
        ffn = layer.feed_forward
        branch = torch.empty(residual.shape, dtype=torch.bfloat16, device=device)
        if not ffn.akr_experts.serves(branch):
            # vLLM's stock MoE path would not take the op's routing
            declined = FallbackReason.OUT_OF_CONTRACT
        else:
            args = _args(layer, branch.zero_(), residual, _padding(n_rows, device))
            declined = ergo_boundary_router.fallback_reason(**args, **_outputs(residual, ffn.top_k))
            if declined is None:
                # one eager call: the kernel compiles and makes its workspaces before any graph capture
                ergo_boundary_router(**args, **_outputs(residual, ffn.top_k))
        from vllm.distributed import get_tp_group

        group = get_tp_group().cpu_group
        reasons = [None] * dist.get_world_size(group)
        dist.all_gather_object(reasons, None if declined is None else declined.value, group=group)
        _VERDICTS[key] = next((FallbackReason(r) for r in reasons if r is not None), None)
    return _VERDICTS[key]


def _layer(self, positions, residual, attention_input, next_norm, next_input=None):
    """An Ergo MoE layer of a step whose boundary router the op may serve: vLLM's attention as it
    is, the all-reduce of its partial as the stock boundary does it, the op, then vLLM's MoE block
    (handed the op's routing) and FFN boundary. Returns what vLLM's forward does."""
    if residual.shape[0] not in _committed_rows():
        _once("a row count the committed schemas have no workload for")
        return FallbackReason.NO_WORKLOAD
    failed = _out_of_contract(self)
    if failed:
        _once(f"out of contract ({', '.join(failed)})")
        return FallbackReason.OUT_OF_CONTRACT
    declined = _verdict(self, residual)
    if declined is not None:
        _once(f"{residual.shape[0]} rows: {declined.value}")
        return declined
    from vllm.distributed import tensor_model_parallel_all_reduce

    # vLLM's model module as its own forward looks its callees up, another route's replacement included
    vllm_model = importlib.import_module(_MODEL)
    branch = self.attention(positions, attention_input)
    if self.attn_boundary is not None:
        # AllReduceBoundary's stock path at these rows: the all-reduce of wo's partial
        branch = tensor_model_parallel_all_reduce(branch)
    args = _args(self, branch, residual, _padding(residual.shape[0], residual.device))
    out = ergo_boundary_router(**args, **_outputs(residual, self.feed_forward.top_k))
    if isinstance(out, FallbackReason):
        # the attention already ran: the ranks agreed the op serves these rows
        raise RuntimeError(f"aklr: Ergo's boundary router declined after its verdict ({out})")
    residual, ffn_input, codes, scales, topk_weights, topk_ids = out
    ffn = self.feed_forward
    _PENDING[id(ffn)] = (ffn_input, (codes, scales, topk_weights, topk_ids))
    try:
        ffn_output, shared = ffn(ffn_input)
    finally:
        _PENDING.pop(id(ffn), None)
    return (self.ffn_boundary or vllm_model.residual_norm)(
        ffn_output,
        residual,
        self.post_ffn_norm.weight,
        self.post_ffn_residual.branch_coefficient,
        self.post_ffn_residual.residual_coefficient,
        next_norm.weight,
        self.post_ffn_norm.variance_epsilon,
        shared=shared,
        shared_scale=ffn.shared_expert_output_norm.scale,
        next_input=next_input,
    )


@vllm_route(
    f"{_MOE}.ErgoMoE._forward_amd_kernels", f"{_MOE}.ErgoMoE._routing", versions=_VERSIONS, group=_GROUP
)
def _routing(self, x):
    """The op's routing of the rows ``_layer`` just handed this MoE, as ``moe_router`` gives it:
    (MXFP8 codes, their scales, top-8 weights, global ids). Any other call is vLLM's."""
    pending = _PENDING.get(id(self))
    if pending is None or pending[0] is not x:
        return FallbackReason.OUT_OF_CONTRACT
    return pending[1]
