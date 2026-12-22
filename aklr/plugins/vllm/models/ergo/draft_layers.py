# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's DSpark draft layers on AKLR's ops: ``ergo_draft_front@1.0`` up to each layer's attention and
``ergo_draft_mlp@1.0`` after it.

vLLM compiles the draft's backbone (``DFlashQwen3Model``, ``@support_torch_compile``), so no route
reaches inside it. ``DSparkSpeculator._generate_draft``, which vLLM runs eagerly at every draft step that
is not a graph replay (each CUDA graph capture included), runs it in ``DFlashSpeculator._run_model``;
``_run_model`` replaces that with vLLM's own body (the forward context, the step's input buffers) around
``_backbone``: the backbone's forward on vLLM's modules in vLLM's order, each layer's stretch up to its
attention the front op where it serves (else vLLM's input norm and attention module), the attention
(amd_kernels' draft block, on the cache the op wrote) and ``o_proj`` with its all-reduce, then the MLP op
where it serves (else vLLM's post-attention norm and MLP) and the all-reduce of its partial as
``down_proj`` does it, and the final norm. A step the front op does not serve runs vLLM's compiled backbone,
whether the MLP op serves it or not: taken over, each layer's attention front would run on vLLM's modules
eagerly, its RoPE vLLM's native torch (on 8 x MI355X at 6 rows some 17 small kernels a layer, about 70 us,
where the compiled backbone runs two Inductor kernels), more than the MLP op saves (about 9 us a layer).

The ops are not collective and their inputs are the same on every rank but the weights' shards and the
cache, so a step is served only from what every rank has alike (the layers' modules, the step's rows)
and the dispatcher's verdicts, which the ranks agree on over the TP group at a row count's first eager
call; a row count without verdicts is not captured into a graph with the ops. Each distinct reason an op
stays off is logged once on rank 0, at warning level. ``AKLR_DISABLE=ergo_draft_front@1.0`` or ``ergo_draft_mlp@1.0``
hands that op's stretch to vLLM's modules."""

from __future__ import annotations

import functools
import json
import logging

import torch
import torch.distributed as dist

from aklr.core.contract.locate import committed_schema_paths, op_dir
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.ergo.draft_front import api as front
from aklr.plugins.vllm.models.ergo.draft_front.contract import ERGO_DRAFT_FRONT
from aklr.plugins.vllm.models.ergo.draft_mlp import api as mlp
from aklr.plugins.vllm.models.ergo.draft_mlp.contract import ERGO_DRAFT_MLP

__all__: list[str] = []

_LOGGER = logging.getLogger(__name__)
# the ROCm nightly 44d15cc4 with Ergo's AMD path (vllm/vllm-openai-rocm:amazon-fmr-ergo-36a9c105)
_VERSIONS = ("0.35.0rc1.dev928",)
_GROUP = "ergo_draft_layers"
_SPECULATOR = "vllm.v1.worker.gpu.spec_decode.dflash.speculator.DFlashSpeculator"
_DSPARK = "vllm.v1.worker.gpu.spec_decode.dspark.speculator.DSparkSpeculator"
_OPS = {"front": front.ergo_draft_front, "mlp": mlp.ergo_draft_mlp}
_CONTRACTS = {"front": ERGO_DRAFT_FRONT, "mlp": ERGO_DRAFT_MLP}
_SEEN: set[str] = set()
# what keeps each op off the draft, by the backbone (its id): its modules do not change once loaded
_MODELS: dict[int, dict[str, tuple[str, ...]]] = {}
# the ranks' agreed verdicts by (device, rows): each op's FallbackReason, or None where it serves
_VERDICTS: dict[tuple[torch.device, int], dict[str, FallbackReason | None]] = {}
# zeros for the first layer's residual, by (device, rows): written once, outside any graph capture
_ZEROS: dict[tuple[torch.device, int], torch.Tensor] = {}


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
            _LOGGER.warning("aklr Ergo draft layers: %s", reason)


@functools.cache
def _committed_rows(name: str) -> frozenset[int]:
    """The row counts the committed schemas of an op serve: a step of any other is vLLM's before the
    dispatcher's verdict, which the ranks agree on with a collective at each new row count."""
    paths = committed_schema_paths(op_dir(_CONTRACTS[name].op_package))
    return frozenset(w["axes"]["n_rows"] for path in paths for w in json.loads(path.read_text())["workloads"])


def _out_of_contract(model) -> dict[str, tuple[str, ...]]:
    """What keeps each op off the backbone, if anything, from its modules alone (the same on every
    rank); shapes and dtypes are the ops' to judge."""
    key = id(model)
    if key not in _MODELS:
        from vllm.model_executor.layers.activation import SiluAndMul
        from vllm.model_executor.layers.layernorm import RMSNorm
        from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding

        def bad_front(layer):
            attn = layer.self_attn
            return (
                # the op writes the cache the draft-block attention reads; vLLM's own attention writes its own
                attn.akr_draft_attention is None
                # the fused QK norm, RoPE and KV insert is CUDA's (FlashInfer)
                or attn.fuse_qknorm_rope_kv_insert
                or attn.v_scale is not None
                or any(type(n) is not RMSNorm for n in (layer.input_layernorm, attn.q_norm, attn.k_norm))
                or attn.qkv_proj.bias is not None
                or attn.qkv_proj.weight.dtype != torch.bfloat16
                or not isinstance(attn.rotary_emb, RotaryEmbedding)
                or not attn.rotary_emb.is_neox_style
                or attn.rotary_emb.rotary_dim != attn.head_dim
            )

        def bad_mlp(layer):
            m = layer.mlp
            projs = (m.gate_up_proj, m.down_proj)
            return (
                # the fused QK norm, RoPE and KV insert is CUDA's (FlashInfer); the stock pieces run eagerly
                layer.self_attn.fuse_qknorm_rope_kv_insert
                or type(layer.post_attention_layernorm) is not RMSNorm
                or not isinstance(m.act_fn, SiluAndMul)
                or any(p.bias is not None or p.weight.dtype != torch.bfloat16 for p in projs)
                or not m.down_proj.reduce_results
            )

        no_norm = getattr(model, "norm", None) is None
        checks = {
            "front": (
                ("a draft attention not amd_kernels', a v scale, or a quantized, biased or non-NeoX front",
                 any(bad_front(layer) for layer in model.layers)),
                ("no final norm", no_norm),
            ),
            "mlp": (
                ("a quantized, biased or non-SiLU draft MLP", any(bad_mlp(layer) for layer in model.layers)),
                ("no final norm", no_norm),
            ),
        }  # fmt: skip
        _MODELS[key] = {name: tuple(n for n, bad in c if bad) for name, c in checks.items()}
    return _MODELS[key]


def _verdicts(model, rows: int, positions) -> dict[str, FallbackReason | None]:
    """The ranks' agreed dispatcher verdicts for the step's rows, asked at the row count's first eager
    call (every rank reaches it in the same step); an op that serves the rows is called once there, before
    any graph capture, on zeros (the front op with every slot -1: it writes no cache entry)."""
    device = positions.device
    key = (device, rows)
    if key not in _VERDICTS:
        layer = model.layers[0]
        # a capture before the first eager call, or the profile run before the KV caches are allocated
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing or layer.self_attn.attn.kv_cache.numel() == 0:
            if capturing:
                _once(f"{rows} rows during capture: {FallbackReason.NOT_WARMED.value}")
            else:
                _LOGGER.debug(
                    "aklr Ergo draft layers: %d rows before KV cache allocation: %s",
                    rows,
                    FallbackReason.NOT_WARMED.value,
                )
            return dict.fromkeys(_OPS, FallbackReason.NOT_WARMED)
        hidden = layer.post_attention_layernorm.weight.shape[0]
        zeros = _ZEROS.setdefault(key, torch.zeros((rows, hidden), dtype=torch.bfloat16, device=device))
        no_slots = torch.full((rows,), -1, dtype=torch.int64, device=device)
        calls = {
            "front": (
                front._args(layer, zeros, zeros, torch.zeros_like(no_slots), no_slots, layer.self_attn.attn.kv_cache),
                front._outputs(layer, zeros),
            ),
            "mlp": (mlp._args(layer, zeros, zeros), mlp._outputs(zeros)),
        }  # fmt: skip
        failed = _out_of_contract(model)
        mine = {}
        for name, (args, outputs) in calls.items():
            if rows not in _committed_rows(name):
                mine[name] = FallbackReason.NO_WORKLOAD
            elif failed[name]:
                mine[name] = FallbackReason.OUT_OF_CONTRACT
            else:
                mine[name] = _OPS[name].fallback_reason(**args, **outputs)
                if mine[name] is None:
                    # one eager call: the kernel compiles and makes its workspaces before any graph capture
                    _OPS[name](**args, **outputs)
        from vllm.distributed import get_tp_group

        group = get_tp_group().cpu_group
        theirs = [None] * dist.get_world_size(group)
        dist.all_gather_object(
            theirs, {n: None if r is None else r.value for n, r in mine.items()}, group=group
        )
        _VERDICTS[key] = {
            n: next((FallbackReason(t[n]) for t in theirs if t[n] is not None), None) for n in _OPS
        }
    return _VERDICTS[key]


def _served(out, name):
    if isinstance(out, FallbackReason):
        # the step's earlier layers already wrote their KV: the ranks agreed the op serves these rows
        raise RuntimeError(f"aklr: Ergo's draft {name} op declined after its verdict ({out})")
    return out


def _attend(attn, q):
    """vLLM's attention of the layer on the queries the front op gave and the cache it wrote (the
    draft-block op's call of ``_akr_attention``), then ``o_proj`` with its all-reduce."""
    from vllm.utils.torch_utils import _encode_layer_name

    out = torch.empty((q.shape[0], attn.num_heads * attn.head_dim), dtype=q.dtype, device=q.device)
    torch.ops.vllm.akr_draft_attention(
        q, out.view(-1, attn.num_heads, attn.head_dim), _encode_layer_name(attn.attn.layer_name), None
    )
    branch, _ = attn.o_proj(out)
    return branch


def _backbone(model, input_ids, positions, verdicts):
    """vLLM's ``DFlashQwen3Model.forward`` on its own modules, with the ops where their verdicts serve."""
    from vllm.distributed import tensor_model_parallel_all_reduce
    from vllm.model_executor.layers.attention.attention import get_attention_context

    rows = input_ids.shape[0]
    hidden = model.embed_input_ids(input_ids)
    residual = None
    for layer in model.layers:
        attn = layer.self_attn
        if verdicts["front"] is None:
            _, _, kv_cache, slot_mapping = get_attention_context(attn.attn.layer_name)
            res = _ZEROS[(positions.device, rows)] if residual is None else residual
            args = front._args(layer, hidden, res, positions, slot_mapping, kv_cache)
            residual, q = _served(front.ergo_draft_front(**args, **front._outputs(layer, hidden)), "front")
            branch = _attend(attn, q)
        else:
            if residual is None:
                residual, hidden = hidden, layer.input_layernorm(hidden)
            else:
                hidden, residual = layer.input_layernorm(hidden, residual)
            branch = attn(positions=positions, hidden_states=hidden)
        if verdicts["mlp"] is None:
            out = mlp.ergo_draft_mlp(**mlp._args(layer, branch, residual), **mlp._outputs(residual))
            residual, partial = _served(out, "MLP")
            hidden = tensor_model_parallel_all_reduce(partial)
        else:
            hidden, residual = layer.post_attention_layernorm(branch, residual)
            hidden = layer.mlp(hidden)
    hidden, _ = model.norm(hidden, residual)
    return hidden


@vllm_route(f"{_DSPARK}._generate_draft", f"{_SPECULATOR}._run_model", versions=_VERSIONS, group=_GROUP)
def _run_model(
    self, num_tokens, attn_metadata, slot_mappings, num_tokens_across_dp, cudagraph_runtime_mode=None
):
    """A draft step the front op serves: vLLM's ``_run_model`` (the forward context, then the draft's
    forward on the step's input buffers) with ``_backbone`` as the forward. Returns what vLLM's does: the
    final norm's rows."""
    backbone = self.model.model
    if num_tokens not in _committed_rows("front"):
        _once("a row count the front op's committed schemas have no workload for")
        return FallbackReason.NO_WORKLOAD
    positions = self.input_buffers.positions[:num_tokens]
    verdicts = _verdicts(backbone, num_tokens, positions)
    for name, reason in verdicts.items():
        if reason is not None and reason is not FallbackReason.NOT_WARMED:
            _once(f"{num_tokens} rows, {name}: {reason.value}")
    if verdicts["front"] is not None:
        return verdicts["front"]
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
        return _backbone(backbone, self.input_buffers.input_ids[:num_tokens], positions, verdicts)
