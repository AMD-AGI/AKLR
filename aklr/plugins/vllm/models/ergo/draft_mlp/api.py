# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The draft MLP's api and its vLLM route.

vLLM compiles the DSpark draft's backbone (``DFlashQwen3Model``, ``@support_torch_compile``), so
no route reaches inside it. ``DSparkSpeculator._generate_draft``, which vLLM runs eagerly at every
draft step that is not a graph replay (each CUDA graph capture included), runs it in
``DFlashSpeculator._run_model``; ``_run_model`` replaces that with vLLM's own body (the forward
context, the step's input buffers) around ``_backbone``: the backbone's forward run on vLLM's
modules in vLLM's order (the embedding, each layer's input norm and attention, the final norm),
with the op in place of each layer's post-attention norm and MLP, then vLLM's all-reduce of the
op's ``partial`` as ``down_proj`` does it.

The op is not collective and its inputs are the same on every rank but its weights' shards, so a
layer is served only from what every rank has alike (the layers' modules, the step's rows) and the
dispatcher's verdict, which the ranks agree on over the TP group at a row count's first eager call;
a row count without a verdict is not captured into a graph with the op. Each distinct reason the
draft stays vLLM's is logged once, at debug level. ``AKLR_DISABLE=ergo_draft_mlp@1.0`` hands every
call to vLLM."""

from __future__ import annotations

import functools
import json
import logging

import torch
import torch.distributed as dist

from aklr.core.contract.locate import committed_schema_paths, op_dir
from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.ergo.draft_mlp.contract import ERGO_DRAFT_MLP

__all__ = ["ergo_draft_mlp"]

_LOGGER = logging.getLogger(__name__)
# the ROCm nightly 44d15cc4 with Ergo's AMD path (vllm/vllm-openai-rocm:amazon-fmr-ergo-36a9c105)
_VERSIONS = ("0.35.0rc1.dev928",)
_GROUP = "ergo_draft_mlp"
_SPECULATOR = "vllm.v1.worker.gpu.spec_decode.dflash.speculator.DFlashSpeculator"
_DSPARK = "vllm.v1.worker.gpu.spec_decode.dspark.speculator.DSparkSpeculator"
_SEEN: set[str] = set()
# what keeps the draft from being the op's, by the backbone (its id): its modules do not change once loaded
_MODELS: dict[int, tuple[str, ...]] = {}
# the ranks' agreed dispatcher verdict by (device, rows)
_VERDICTS: dict[tuple[torch.device, int], FallbackReason | None] = {}


@api(ERGO_DRAFT_MLP)
def ergo_draft_mlp(
    branch, residual, norm_weight, gate_up_weight, down_weight, eps=1e-12, residual_out=None, partial=None
): ...


def _once(reason: str) -> None:
    if reason not in _SEEN:
        _SEEN.add(reason)
        _LOGGER.debug("aklr Ergo draft MLP stays vLLM's: %s", reason)


@functools.cache
def _committed_rows() -> frozenset[int]:
    """The row counts the committed schemas of the op serve: a step of any other is vLLM's before
    the dispatcher's verdict, which the ranks agree on with a collective at each new row count."""
    paths = committed_schema_paths(op_dir(ERGO_DRAFT_MLP.op_package))
    return frozenset(w["axes"]["n_rows"] for path in paths for w in json.loads(path.read_text())["workloads"])


def _out_of_contract(model) -> tuple[str, ...]:
    """What keeps the backbone from being the op's, if anything, from its modules alone (the same
    on every rank); shapes and dtypes are the op's to judge."""
    key = id(model)
    if key not in _MODELS:
        from vllm.model_executor.layers.activation import SiluAndMul
        from vllm.model_executor.layers.layernorm import RMSNorm

        def bad_layer(layer):
            mlp, attn = layer.mlp, layer.self_attn
            projs = (mlp.gate_up_proj, mlp.down_proj)
            return (
                # the fused QK norm, RoPE and KV insert is CUDA's (FlashInfer); the stock pieces run eagerly
                attn.fuse_qknorm_rope_kv_insert
                or type(layer.post_attention_layernorm) is not RMSNorm
                or not isinstance(mlp.act_fn, SiluAndMul)
                or any(p.bias is not None or p.weight.dtype != torch.bfloat16 for p in projs)
                or not mlp.down_proj.reduce_results
            )

        checks = (
            ("a quantized, biased or non-SiLU draft MLP", any(bad_layer(layer) for layer in model.layers)),
            ("no final norm", getattr(model, "norm", None) is None),
        )
        _MODELS[key] = tuple(name for name, bad in checks if bad)
    return _MODELS[key]


def _args(layer, branch, residual):
    norm, mlp = layer.post_attention_layernorm, layer.mlp
    return dict(
        branch=branch,
        residual=residual,
        norm_weight=norm.weight,
        gate_up_weight=mlp.gate_up_proj.weight,
        down_weight=mlp.down_proj.weight,
        eps=float(norm.variance_epsilon),
    )


def _outputs(residual: torch.Tensor) -> dict[str, torch.Tensor]:
    return dict(residual_out=torch.empty_like(residual), partial=torch.empty_like(residual))


def _verdict(layer, rows: int, hidden: int, device) -> FallbackReason | None:
    """The ranks' agreed dispatcher verdict for the step's rows, asked at the row count's first
    eager call (every rank reaches it in the same step); a row count it serves is called once on
    zeros there, before any graph capture."""
    key = (device, rows)
    if key not in _VERDICTS:
        if torch.cuda.is_current_stream_capturing():
            return FallbackReason.NOT_WARMED
        zeros = torch.zeros((rows, hidden), dtype=torch.bfloat16, device=device)
        args = _args(layer, zeros, zeros)
        declined = ergo_draft_mlp.fallback_reason(**args, **_outputs(zeros))
        if declined is None:
            # one eager call: the kernel compiles and makes its workspaces before any graph capture
            ergo_draft_mlp(**args, **_outputs(zeros))
        from vllm.distributed import get_tp_group

        group = get_tp_group().cpu_group
        reasons = [None] * dist.get_world_size(group)
        dist.all_gather_object(reasons, None if declined is None else declined.value, group=group)
        _VERDICTS[key] = next((FallbackReason(r) for r in reasons if r is not None), None)
    return _VERDICTS[key]


def _backbone(model, input_ids, positions):
    """vLLM's ``DFlashQwen3Model.forward`` on its own modules, the op for each layer's
    post-attention norm and MLP, then the all-reduce of its partial as ``down_proj`` does it."""
    from vllm.distributed import tensor_model_parallel_all_reduce

    hidden = model.embed_input_ids(input_ids)
    residual = None
    for layer in model.layers:
        if residual is None:
            residual, hidden = hidden, layer.input_layernorm(hidden)
        else:
            hidden, residual = layer.input_layernorm(hidden, residual)
        branch = layer.self_attn(positions=positions, hidden_states=hidden)
        out = ergo_draft_mlp(**_args(layer, branch, residual), **_outputs(residual))
        if isinstance(out, FallbackReason):
            # the attention already wrote this step's KV: the ranks agreed the op serves these rows
            raise RuntimeError(f"aklr: Ergo's draft MLP declined after its verdict ({out})")
        residual, partial = out
        hidden = tensor_model_parallel_all_reduce(partial)
    hidden, _ = model.norm(hidden, residual)
    return hidden


@vllm_route(f"{_DSPARK}._generate_draft", f"{_SPECULATOR}._run_model", versions=_VERSIONS, group=_GROUP)
def _run_model(
    self, num_tokens, attn_metadata, slot_mappings, num_tokens_across_dp, cudagraph_runtime_mode=None
):
    """A draft step whose MLPs the op may serve: vLLM's ``_run_model`` (the forward context, then
    the draft's forward on the step's input buffers) with ``_backbone`` as the forward. Returns
    what vLLM's does: the final norm's rows."""
    backbone = self.model.model
    if num_tokens not in _committed_rows():
        _once("a row count the committed schemas have no workload for")
        return FallbackReason.NO_WORKLOAD
    failed = _out_of_contract(backbone)
    if failed:
        _once(f"out of contract ({', '.join(failed)})")
        return FallbackReason.OUT_OF_CONTRACT
    first = backbone.layers[0]
    declined = _verdict(
        first, num_tokens, first.post_attention_layernorm.weight.shape[0], self.input_buffers.input_ids.device
    )
    if declined is not None:
        _once(f"{num_tokens} rows: {declined.value}")
        return declined
    from vllm.config.compilation import CUDAGraphMode
    from vllm.forward_context import BatchDescriptor, set_forward_context

    with (
        torch.inference_mode(),
        set_forward_context(
            attn_metadata,
            self.vllm_config,
            num_tokens=num_tokens,
            cudagraph_runtime_mode=CUDAGraphMode.NONE
            if cudagraph_runtime_mode is None
            else cudagraph_runtime_mode,
            num_tokens_across_dp=num_tokens_across_dp,
            slot_mapping=slot_mappings,
            batch_descriptor=BatchDescriptor(num_tokens=num_tokens),
            is_padding=self.input_buffers.is_padding[:num_tokens],
        ),
    ):
        return _backbone(
            backbone, self.input_buffers.input_ids[:num_tokens], self.input_buffers.positions[:num_tokens]
        )
