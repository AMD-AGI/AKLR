# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from types import SimpleNamespace

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.layers.utils.api import _wv_split_krc
from aklr.plugins.vllm.models.muse_spark import _row_stream
from aklr.plugins.vllm.models.muse_spark._row_stream import ROW_STREAM_ROWS, ROW_WEIGHTS_ROWS
from aklr.plugins.vllm.models.muse_spark._tp_shard import (
    LAST_ROWS,
    SHARDED_ROWS,
    SKINNY_ROWS,
    rows_by_rank,
    sharded,
)
from aklr.plugins.vllm.models.muse_spark.contract import MUSE_SPARK_MOE

__all__ = [
    "LAST_ROWS",
    "ROW_STREAM_ROWS",
    "ROW_WEIGHTS_ROWS",
    "SHARDED_ROWS",
    "SKINNY_ROWS",
    "muse_spark_moe",
]

_VERSIONS = ("0.34.0",)
_NORM_EXPERTS_GROUP = "muse_spark.norm_experts"
# set on the pooled rows whose pre-expert norm the experts apply: (weight, eps, gain_center)
_DEFERRED_NORM = "_aklr_muse_deferred_norm"
# _defer_norm defers only where the op serves: materializing the norm in _experts_apply when
# it falls back costs the eager steps host time vLLM's own path does not.
# A layer (the id of its norm weight) to the experts' tensors the op takes, None if it never
# serves the layer; absent until _experts_apply first runs for it.
_EXPERTS: dict[int, tuple | None] = {}
# (layer, n_tokens) to whether the op serves it
_SERVES: dict[tuple[int, int], bool] = {}
# zeros as topk_ids, sliced to n_tokens rows for fallback_reason
_TOPK_IDS: dict[tuple, object] = {}
# the layers whose norm _defer_norm left and _experts_apply has not applied yet
_PENDING: set[int] = set()


@api(MUSE_SPARK_MOE)
def muse_spark_moe(
    hidden_states,
    norm_weight,
    topk_ids,
    expert_mask,
    w1,
    w1_scale,
    w2,
    w2_scale,
    eps=1e-6,
    gain_center=1.0,
    out_dtype=None,
    out=None,
): ...


@vllm_route(
    "vllm.model_executor.layers.linear.ReplicatedLinear.forward",
    "vllm.models.muse_spark.amd.model.MuseSparkTorchLinearMethod.apply",
    versions=("0.33.0rc1.dev910", "0.33.0", "0.34.0"),
)
def _torch_linear(self, layer, x, bias=None):
    """The MoE pooler and unpooler, which vLLM runs through F.linear, as aiter's GEMM, which AKLR's aiter
    provider answers; a call it declines runs aiter's tuned GEMM (its split-K kernels for these shapes
    accumulate in bf16). Under TP8 on vLLM 0.34.0 the pooler and the unpooler of a step of SHARDED_ROWS' to
    LAST_ROWS' rows are this rank's eighth through vLLM's own projection and vLLM's TP all-gather; the pooler of
    SKINNY_ROWS' rows this rank's eighth through vLLM's skinny GEMM (_tp_shard). Not where vLLM hands the MoE each
    rank's own rows (sequence-parallel MoE)."""
    from aiter.tuned_gemm import gemm_a16w16

    def whole(rows):
        # vLLM's own projection: F.linear
        return original(_torch_linear)(self, layer, rows, bias)

    def own_shard(rows, shard, bias):
        # vLLM's projection reads only the layer's weight: the layer with this rank's rows of it
        return original(_torch_linear)(self, SimpleNamespace(weight=shard), rows, bias)

    # A shard is not handed to aiter's tuned GEMM: for the unpooler's it is the split-K kernel at most row counts,
    # and the pooler's (512 x 8192) has kernels of its own in aiter's table at some row counts. vLLM's own is
    # exact, and what the shard's times were measured with.
    out = None
    if tuple(layer.weight.shape) in SHARDED_ROWS and not rows_by_rank():
        out = sharded(
            x,
            layer.weight,
            bias,
            own_shard,
            whole,
            # vLLM's own skinny GEMM, not the route that hands it to aiter
            skinny=lambda a, b, cu_count, bias: original(_wv_split_krc)(a, b, cu_count, bias),
        )
    return gemm_a16w16(x, layer.weight, bias) if out is None else out


@vllm_route(
    "vllm.model_executor.layers.fused_moe.runner.moe_runner.MoERunner.forward",
    "vllm.model_executor.layers.fused_moe.runner.moe_runner.MoERunner._maybe_reduce_final_output",
    versions=_VERSIONS,
)
def _reduce_final_output(self, states, trunc_size, output_is_reduced=None):
    """Muse Spark's MoE output under expert parallelism while a row-kept layer's experts run on this runner
    (_row_stream): this rank's partial as it is, which the layer reduce-scatters by rows; any other runner's or
    step's output is vLLM's all-reduce."""
    deferred = _row_stream.leave_unreduced(self, states, trunc_size, output_is_reduced)
    return FallbackReason.OUT_OF_CONTRACT if deferred is None else deferred


@vllm_route(
    "vllm.model_executor.models.llama.LlamaForCausalLM.forward",
    "vllm.models.muse_spark.amd.model.MuseSparkModel.forward",
    versions=_VERSIONS,
)
def _model_forward(self, input_ids, positions, intermediate_tensors, inputs_embeds=None):
    """An eager step of ROW_STREAM_ROWS rows or more under TP8 with expert parallelism (a prefill chunk) with the
    residual stream kept by rows across the ranks (_row_stream): the reduces of a layer's attention and MoE as
    reduce-scatters, the boundary norms, the router, the pooler and the unpooler on this rank's eighth of the rows,
    all-gathers where another rank reads the rows. Any other step or model is vLLM's forward."""

    def linear(layer, rows):
        # vLLM's own projection of the pooler or unpooler (F.linear), on this rank's rows
        return original(_torch_linear)(layer.quant_method, layer, rows, None)

    out = _row_stream.forward(self, input_ids, positions, intermediate_tensors, inputs_embeds, linear)
    if out is None:
        return FallbackReason.OUT_OF_CONTRACT
    if _row_stream.verifying():
        # for validating a change: vLLM's forward of the same step, which the step returns
        out = _row_stream.sampled(out)
        theirs = original(_model_forward)(self, input_ids, positions, intermediate_tensors, inputs_embeds)
        return _row_stream.compared(self, out, theirs)
    return out


@vllm_route(
    "vllm.v1.worker.gpu_worker.Worker.reload_weights",
    "vllm.v1.worker.gpu.model_runner.GPUModelRunner.reload_weights",
    versions=_VERSIONS,
)
def _weights_reloading(self, weights_iterator=None, weights_path=None, is_checkpoint_format=True):
    """A reload of the model's weights starts, on every worker (``Worker.reload_weights``): vLLM writes them into
    the parameters in place from here on, so the row-kept stream's copies of the other ranks' attention weights
    are dropped before the first write (a reload that fails midway has changed weights too), then vLLM's reload
    runs."""
    _row_stream.weights_changed(self.get_model())
    return FallbackReason.OUT_OF_CONTRACT


@vllm_route(
    "vllm.v1.worker.gpu.model_runner.GPUModelRunner.reload_weights",
    "vllm.v1.worker.gpu.model_runner.GPUModelRunner.reset_lora_state",
    versions=_VERSIONS,
)
def _weights_replaced(self):
    """vLLM's own hook for "the target's weights were replaced": ``GPUModelRunner.reload_weights`` (weights in
    checkpoint or in kernel format, written into the parameters in place) and the worker's
    ``finish_weight_update`` (a weight transfer) call it on every worker. The row-kept stream's copies of the
    other ranks' attention weights are of the old weights: dropped (_row_stream), then vLLM's own reset runs."""
    _row_stream.weights_changed(self.get_model())
    return FallbackReason.OUT_OF_CONTRACT


@vllm_route(
    "vllm.v1.worker.gpu_worker.Worker.start_weight_update",
    "vllm.v1.worker.gpu_worker.Worker._start_weight_update",
    versions=_VERSIONS,
)
def _weight_update_started(self, is_draft=False):
    """A weight transfer into the target model starts, on every worker: its engine may move weights from here on
    and writes them chunk by chunk until ``finish_weight_update``, so the row-kept stream's copies are dropped
    before the first of them, not at the end. A transfer into the draft model leaves the target's weights."""
    if not is_draft:
        _row_stream.weights_changed(self.model_runner.get_model())
    return FallbackReason.OUT_OF_CONTRACT


@vllm_route(
    "vllm.v1.worker.gpu_worker.Worker.reset_weights",
    "vllm.v1.worker.gpu_worker.zero_weights",
    versions=_VERSIONS,
)
def _weights_zeroed(model):
    """The worker zeroes the model's weights in place (``reset_weights``, on every worker): the row-kept
    stream's copies are dropped first."""
    _row_stream.weights_changed(model)
    return FallbackReason.OUT_OF_CONTRACT


@vllm_route(
    "vllm.models.muse_spark.common.dspark.MuseSparkDSparkForCausalLM.combine_hidden_states",
    "vllm.model_executor.models.qwen3_dflash.DFlashQwen3ForCausalLM.combine_hidden_states",
    versions=_VERSIONS,
)
def _combine_hidden_states(self, hidden_states):
    """The DSpark draft's fc, once a step on the target's concatenated hidden states: on ROCm a replicated
    8192 x 40960 linear every rank multiplies whole. Under TP8, from SHARDED_ROWS' rows, this rank's eighth of
    it with vLLM's own unquantized GEMM and the TP group's all-gather (_tp_shard); any other drafter, fc (a
    LoRA-wrapped or quantized one, one with a bias) or call is vLLM's. Its rows are the target's hidden states
    after the last layer, the same on every rank under any parallel configuration of the MoE."""
    import torch.nn.functional as F

    model = getattr(self, "model", None)
    fc = getattr(model, "fc", None)
    if (
        type(fc).__name__ != "ReplicatedLinear"
        # the shard is handed to the method with a stand-in layer that has a weight alone
        or type(getattr(fc, "quant_method", None)).__name__ != "UnquantizedLinearMethod"
        or not model.use_aux_hidden_state
        or hidden_states.dim() != 2
        or hidden_states.shape[1] != fc.weight.shape[1]
    ):
        return FallbackReason.OUT_OF_CONTRACT

    def gemm(rows, weight, bias):
        # vLLM's unquantized method reads only the layer's weight: the fc with this rank's rows of it
        return fc.quant_method.apply(SimpleNamespace(weight=weight), rows, bias)

    out = sharded(
        hidden_states.to(fc.params_dtype),
        fc.weight,
        fc.bias,
        gemm,
        # torch's own: vLLM's fc goes through its ROCm GEMM dispatch, which AKLR routes to aiter at some row counts
        lambda rows: F.linear(rows, fc.weight),
    )
    return FallbackReason.OUT_OF_CONTRACT if out is None else out


@vllm_route(
    "vllm.models.muse_spark.amd.model.MuseSparkMoE._pool",
    "vllm.models.muse_spark.amd.model.fused_rmsnorm_expand",
    versions=_VERSIONS,
    group=_NORM_EXPERTS_GROUP,
)
def _defer_norm(x, weight, eps, gain_center, input_scale, repeats):
    """The pooled rows as they are, for the experts (_experts_apply) to normalize as they
    gather them; MuseSparkMoE._pool calls it, and the MoE front's op where it stands in for _pool, for experts
    that take one row per route."""
    import torch

    if weight is None or input_scale or x.dtype != torch.bfloat16 or x.shape[0] == 0:
        return FallbackReason.OUT_OF_CONTRACT
    layer = id(weight)
    serves = _SERVES.get((layer, x.shape[0]))
    if serves is None and layer in _EXPERTS:
        serves = _would_serve(x, weight, eps, gain_center, layer)
    if serves is False:
        return FallbackReason.OUT_OF_CONTRACT
    setattr(x, _DEFERRED_NORM, (weight, eps, gain_center))
    _PENDING.add(layer)
    return x


def _would_serve(x, weight, eps, gain_center, layer) -> bool | None:
    """Whether the op serves the layer's experts on ``x``, remembered unless it depends on
    the moment (a graph capture before the first eager call)."""
    import torch

    experts = _EXPERTS[layer]
    if experts is None:
        return False
    topk, ids_dtype, expert_map, w1, w1_scale, w2, w2_scale = experts
    n_tokens = x.shape[0]
    spec = (x.device, ids_dtype, topk)
    ids = _TOPK_IDS.get(spec)
    if ids is None or ids.shape[0] < n_tokens:
        ids = _TOPK_IDS[spec] = torch.zeros((max(n_tokens, 8192), topk), dtype=ids_dtype, device=x.device)
    reason = muse_spark_moe.fallback_reason(
        x,
        weight,
        ids[:n_tokens],
        expert_map,
        w1,
        w1_scale,
        w2,
        w2_scale,
        eps=float(eps),
        gain_center=float(gain_center),
    )
    if reason is FallbackReason.NOT_WARMED:
        return None
    _SERVES[(layer, n_tokens)] = reason is None
    return reason is None


@vllm_route(
    "vllm.model_executor.layers.fused_moe.modular_kernel.FusedMoEKernelModularImpl._fused_experts",
    "vllm.models.muse_spark.amd.muse_moe_runner.MuseSparkAiterExperts.apply",
    versions=_VERSIONS,
    group=_NORM_EXPERTS_GROUP,
)
def _experts_apply(
    self,
    output,
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    activation,
    global_num_experts,
    expert_map,
    a1q_scale,
    a2_scale,
    workspace13,
    workspace2,
    expert_tokens_meta,
    apply_router_weight_on_input,
):
    """The norm _defer_norm left and the experts as one op call; without one it is vLLM's
    apply, and where the op falls back, vLLM's norm, then its apply."""
    deferred = getattr(hidden_states, _DEFERRED_NORM, None)
    if deferred is None:
        if _PENDING:
            # vLLM's prepare handed the experts other rows than the pooled ones (an all-to-all,
            # a copy): their norm, left to here, is lost, and vLLM's apply would run unnormalized
            raise RuntimeError("aklr: Muse Spark's experts got rows other than the pooled ones")
        return FallbackReason.OUT_OF_CONTRACT
    delattr(hidden_states, _DEFERRED_NORM)
    weight, eps, gain_center = deferred
    layer = id(weight)
    _PENDING.discard(layer)
    moe, quant = self.moe_config, self.quant_config
    route_output = FallbackReason.OUT_OF_CONTRACT
    _EXPERTS[layer] = None
    # what vLLM's apply does other than the op: no expert parallelism, rows another rank
    # sent, router weights on the input, another activation or padded experts
    if not (
        expert_map is None
        or expert_tokens_meta is not None
        or apply_router_weight_on_input
        or a1q_scale is not None
        or activation.name != "SILU"
        or not quant.use_mxfp4_w4a4
        or quant.w1_bias is not None
        or quant.w2_bias is not None
        or moe.hidden_dim_unpadded != hidden_states.shape[-1]
        or moe.intermediate_size_per_partition != moe.intermediate_size_per_partition_unpadded
        or moe.intermediate_pad not in (None, 0)
        or not output.is_contiguous()
    ):
        _EXPERTS[layer] = (
            topk_ids.shape[1],
            topk_ids.dtype,
            expert_map,
            w1,
            quant.w1_scale,
            w2,
            quant.w2_scale,
        )
        route_output = muse_spark_moe(
            hidden_states,
            weight,
            topk_ids,
            expert_map,
            w1,
            quant.w1_scale,
            w2,
            quant.w2_scale,
            eps=float(eps),
            gain_center=float(gain_center),
            out=output,
        )
    if isinstance(route_output, FallbackReason):
        if route_output is not FallbackReason.NOT_WARMED:
            _SERVES[(layer, hidden_states.shape[0])] = False
        # Saved before the batch was installed: a later wrapper or an imported alias
        # must not redirect fallback back into _defer_norm/_experts_apply.
        normalized = original(_defer_norm)(hidden_states, weight, eps, gain_center, False, topk_ids.shape[1])
        return original(_experts_apply)(
            self,
            output,
            normalized,
            w1,
            w2,
            topk_weights,
            topk_ids,
            activation,
            global_num_experts,
            expert_map,
            a1q_scale,
            a2_scale,
            workspace13,
            workspace2,
            expert_tokens_meta,
            apply_router_weight_on_input,
        )
    self._park_route_output(route_output.view_as(output))
    return None
