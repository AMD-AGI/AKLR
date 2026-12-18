# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import logging
from types import SimpleNamespace

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm import ranks
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.layers.utils.api import _wv_split_krc
from aklr.plugins.vllm.models.muse_spark import _expert_replicas, _row_stream, _shard_attention
from aklr.plugins.vllm.models.muse_spark._row_stream import ROW_STREAM_ROWS, ROW_WEIGHTS_ROWS
from aklr.plugins.vllm.models.muse_spark._shard_attention import SHARD_ATTENTION_ROWS
from aklr.plugins.vllm.models.muse_spark._tp_shard import (
    LAST_ROWS,
    SHARDED_ROWS,
    SKINNY_ROWS,
    rows_by_rank,
    sharded,
)
from aklr.plugins.vllm.models.muse_spark.contract import MUSE_SPARK_MOE
from aklr.plugins.vllm.models.muse_spark.moe_owned import api as moe_owned
from aklr.plugins.vllm.models.muse_spark.moe_owned import muse_spark_moe_owned
from aklr.plugins.vllm.models.muse_spark.moe_tail import api as moe_tail
from aklr.plugins.vllm.models.muse_spark.row_quant import api as row_quant
from aklr.plugins.vllm.models.muse_spark.row_quant import muse_spark_row_quant
from aklr.plugins.vllm.models.muse_spark.row_quant.contract import MUSE_SPARK_ROW_QUANT

__all__ = [
    "LAST_ROWS",
    "ROW_STREAM_ROWS",
    "ROW_WEIGHTS_ROWS",
    "SHARD_ATTENTION_ROWS",
    "SHARDED_ROWS",
    "SKINNY_ROWS",
    "expert_replica_ops",
    "expert_replicas",
    "forget",
    "muse_spark_moe",
    "owned_routes",
]

_LOGGER = logging.getLogger(__name__)
_VERSIONS = ("0.35.0",)
# the routes whose callee and its call are vLLM 0.34.0's on vLLM 0.35.0 too
_BOTH = ("0.34.0", "0.35.0")
_NORM_EXPERTS_GROUP = "muse_spark.norm_experts"
# set on the pooled rows whose pre-expert norm the experts apply: (weight, eps, gain_center)
_DEFERRED_NORM = "_aklr_muse_deferred_norm"
# _defer_norm defers only where one of the experts' ops (muse_spark_moe, muse_spark_moe_owned) serves:
# materializing the norm in _experts_apply when both fall back costs the eager steps host time vLLM's own
# path does not.
# A layer (the id of its norm weight) to the experts' tensors the ops take and whether its MoE is one
# muse_spark_moe_owned may serve, None if neither op ever serves the layer; absent until _experts_apply
# first runs for it.
_EXPERTS: dict[int, tuple | None] = {}
# (layer, n_tokens) to whether one of the ops serves it
_SERVES: dict[tuple[int, int], bool] = {}
# zeros as topk_ids, sliced to n_tokens rows for fallback_reason
_TOPK_IDS: dict[tuple, object] = {}
# the layers whose norm _defer_norm left and _experts_apply has not applied yet
_PENDING: set[int] = set()
# (layer, n_tokens) of the steps muse_spark_moe_owned served on their pooled rows the last time it was asked: what
# a rank brings to the ranks' agreement on gathering a token-sharded step's rows as MXFP4 (_pool_quantized)
_OWNED_SERVES: set[tuple[int, int]] = set()
# and of the steps it served on rows that arrived as MXFP4 the last time it was handed them: what a rank brings to
# the ranks' agreement after the size's trial step
_OWNED_SERVES_MXFP4: set[tuple[int, int]] = set()
# set on a layer's MoE: {(a token-sharded step's rows, a rank's own of them): None once the step has run once,
# _TRIAL once the ranks have gathered one step of it as MXFP4, then whether they gather the pooled rows as MXFP4}.
# On the module, so that no other layer inherits it.
_GATHERS_MXFP4 = "_aklr_muse_gathers_mxfp4"
_TRIAL = "trial"
# what vLLM's ulysses_sp.attach_prequant sets on the experts' input: (the tokens' MXFP4 rows, their E8M0 scales),
# which vLLM's experts take in place of the rows' values
_PREQUANT = "_muse_ulysses_prequant"
# set on the experts' input by _pool_quantized: (a1, a1_scale), the tokens' rows as muse_spark_row_quant wrote and
# the ranks gathered them, for muse_spark_moe_owned at ``rows`` 'mxfp4'; the input's own values are not the rows
_MXFP4_ROWS = "_aklr_muse_mxfp4_rows"
# set on a parked route output muse_spark_moe_owned wrote: the other ranks' routes in it are unwritten
_OWNED_ROUTES = "_aklr_muse_owned_routes"
# set on the experts object: (its expert mask, the mask's version then, the finalize's expert map from it)
_FINALIZE_MAP = "_aklr_muse_finalize_map"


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
    versions=("0.33.0rc1.dev910", "0.33.0", "0.34.0", "0.35.0"),
)
def _torch_linear(self, layer, x, bias=None):
    """The MoE pooler and unpooler, which vLLM runs through F.linear, as aiter's GEMM, which AKLR's aiter
    provider answers; a call it declines runs aiter's tuned GEMM (its split-K kernels for these shapes
    accumulate in bf16). Under TP8 on vLLM 0.34.0 the pooler and the unpooler of a step of SHARDED_ROWS' to
    LAST_ROWS' rows are this rank's eighth through vLLM's own projection and vLLM's TP all-gather; the pooler of
    SKINNY_ROWS' rows this rank's eighth through vLLM's skinny GEMM (_tp_shard). Not where vLLM hands the MoE each
    rank's own rows (sequence-parallel MoE). vLLM 0.35.0 gives the pooler and the unpooler this method only off
    CDNA3 and CDNA4 (on those, its default GEMM: aiter's tuned GEMM), and hands it on bound by ``functools.partial``
    to ``apply_flattened``; there the pooler's shard is the pooling's route (``_pool``)."""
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
    "vllm.models.muse_spark.amd.model.MuseSparkMoE.forward",
    "vllm.models.muse_spark.amd.model.MuseSparkMoE._pool",
    versions=_VERSIONS,
)
def _pool(self, hidden_states, shard=None):
    """vLLM 0.35.0's pooling of a layer's MoE (the pooler, then the pre-expert norm) under TP8, from SHARDED_ROWS'
    to LAST_ROWS' rows of a step that is not token-sharded: the pooler as this rank's eighth through torch's GEMM
    and the TP all-gather (_tp_shard), as on 0.34.0, then vLLM's own pooling of the pooled rows. vLLM 0.35.0 gives
    the pooler its default GEMM on MI355X, so the route on its PyTorch linear method (``_torch_linear``) has
    nothing to take there; and a token-sharded step (``shard``) hands the pooler this rank's own rows, which only
    this call is told: that step is vLLM's, or where muse_spark_moe_owned serves the layer's experts,
    ``_pool_quantized``'s; any other pooler or call is vLLM's. vLLM's decode MoE (a step of up to 2048 rows on a
    layer with MXFP4 experts) calls the pooler itself and not this function: the shard takes the layers and steps
    it leaves, and a step AKLR's fused MoE ops run, which pool through this function."""
    import torch.nn.functional as F

    if shard is not None:
        return _pool_quantized(self, hidden_states, shard)
    pooler = getattr(self, "pooler", None)
    if (
        type(pooler).__name__ != "ReplicatedLinear"
        # a LoRA-wrapped or quantized pooler's weight is not the matrix the rows are multiplied by
        or type(getattr(pooler, "quant_method", None)).__name__ != "UnquantizedLinearMethod"
        or tuple(pooler.weight.shape) not in SHARDED_ROWS
        # vLLM handed no shard: the step is not cut by token, whatever its tokens and the switch would allow
        or rows_by_rank(not_cut=True)
    ):
        return FallbackReason.OUT_OF_CONTRACT
    weight = pooler.weight
    pooled = sharded(
        hidden_states,
        weight,
        pooler.bias,
        # torch's own on this rank's rows of the weight: what the shard's times were measured with
        lambda rows, shard, bias: F.linear(rows, shard, bias),
        lambda rows: F.linear(rows, weight),
    )
    if pooled is None:
        return FallbackReason.OUT_OF_CONTRACT
    # vLLM's own pooling from the pooled rows on: what it reads of a layer, with no pooler in front of the norm
    layer = SimpleNamespace(
        pooler=None,
        pre_expert_norm=self.pre_expert_norm,
        _experts_take_expanded_input=self._experts_take_expanded_input,
        top_k=self.top_k,
    )
    return original(_pool)(layer, pooled)


def _pool_quantized(moe, hidden_states, shard):
    """A token-sharded step's pooling where the ranks gather the pooled rows as MXFP4: the pooler on this rank's
    own rows, then the pre-expert norm and the MXFP4 rounding of them as one op call (muse_spark_row_quant) and one
    gather of its packed rows, 2176 bytes a row of 4096 values for the 8192 of the rows themselves. vLLM's Ulysses
    step does the same with its own norm, aiter's quantization and two gathers (``_gather_mxfp4``). The placeholder
    returned carries the gathered rows to the experts' route (_experts_apply), which hands them to
    muse_spark_moe_owned as its ``a1`` and ``a1_scale``. Any other step is vLLM's.

    What a rank gathers, every rank gathers: the ranks decide it together, for a layer's step of a size. A size's
    first step is vLLM's, and tells each rank whether muse_spark_moe_owned serves the layer's experts at it (on the
    pooled rows); at the second the ranks agree on that and on muse_spark_row_quant's dispatcher (the ranks'
    ``agreed``) and gather the step as MXFP4, a trial: it tells each rank whether muse_spark_moe_owned serves the
    rows that arrive as MXFP4 (another workload of it than the pooled rows'). At the third the ranks agree on that,
    and from then on every step of the size is gathered the one way: as MXFP4 only where the experts' op takes the
    rows on every rank, since vLLM's experts on pre-quantized rows after this gather are slower than its own step.
    A rank whose dispatcher declines a step the ranks agreed on raises (``ranks.served``): its peers are gathering
    packed rows, and wait in the all-gather until vLLM's worker times the step out."""
    import torch

    norm = getattr(moe, "pre_expert_norm", None)
    # all of what decides here is the same on every rank: the layer, the shard's sizes and the committed schemas
    if (
        # a Ulysses step is vLLM's own _gather_mxfp4 already
        type(shard).__name__ != "TokenShard"
        or norm is None
        or not norm.has_weight
        or norm.applies_weight_before_norm
        or not moe._experts_take_expanded_input
        or hidden_states.dtype != torch.bfloat16
        # the ranks' agreement is no part of a graph
        or torch.cuda.is_current_stream_capturing()
    ):
        return FallbackReason.OUT_OF_CONTRACT
    rows, n_tokens = hidden_states.shape[0], shard.num_tokens
    if rows not in row_quant.committed_rows() or not _owned_asked(True, n_tokens, True):
        return FallbackReason.OUT_OF_CONTRACT
    gathers = moe.__dict__.setdefault(_GATHERS_MXFP4, {})
    size = (n_tokens, rows)
    if size not in gathers:
        # the size's first step: the experts' route is asked on the rows vLLM gathers
        gathers[size] = None
        return FallbackReason.OUT_OF_CONTRACT
    if gathers[size] is False:
        return FallbackReason.OUT_OF_CONTRACT
    from vllm.distributed import get_tp_group

    step = (id(norm.weight), n_tokens)
    if gathers[size] is _TRIAL:
        if not ranks.all_ranks(step in _OWNED_SERVES_MXFP4, get_tp_group().cpu_group):
            gathers[size] = False
            _LOGGER.warning(
                "aklr Muse Spark: muse_spark_moe_owned did not take a token-sharded step's MXFP4 rows on every "
                "rank (%d rows a step); the step's rows stay vLLM's gather",
                n_tokens,
            )
            return FallbackReason.OUT_OF_CONTRACT
        gathers[size] = True
    pooled = hidden_states
    if moe.pooler is not None:
        pooled, _ = moe.pooler(hidden_states)
    args = ranks.aligned(pooled.contiguous(), norm.weight)
    kwargs = {"eps": float(norm.variance_epsilon), "gain_center": float(norm.fused_gain_center)}
    if gathers[size] is None:
        cpu_group = get_tp_group().cpu_group
        reason = FallbackReason.OUT_OF_CONTRACT
        if ranks.all_ranks(step in _OWNED_SERVES, cpu_group):
            reason, _ = ranks.agreed(muse_spark_row_quant, args, kwargs, size, cpu_group, {})
        if reason is not None:
            # a verdict of the moment is asked again at the size's next step (a dispatcher answers NOT_WARMED
            # inside a graph capture alone, where this is not reached: kept for what ``agreed`` may answer)
            if reason is not FallbackReason.NOT_WARMED:
                gathers[size] = False
            return FallbackReason.OUT_OF_CONTRACT
        # the trial: this step is gathered as MXFP4, and the experts' route notes whether its op took the rows
        gathers[size] = _TRIAL
        _OWNED_SERVES_MXFP4.discard(step)
    packed = ranks.served(
        muse_spark_row_quant, args, kwargs, "Muse Spark's MXFP4 rows", MUSE_SPARK_ROW_QUANT.contract_id
    )
    # as bf16 words, so that the same all-gather as the rows' carries them (vLLM's gather_bytes)
    gathered = shard.gather(packed.view(torch.bfloat16)).view(torch.uint8)
    placeholder = pooled.new_empty((n_tokens, pooled.shape[1]))
    # each of the two on its own: a dispatcher takes a row-major tensor (muse_spark_moe_owned's a1 and a1_scale), as
    # vLLM's experts do, and the packed rows' two parts are views at the packed rows' stride
    parts = tuple(part.contiguous() for part in row_quant.split(gathered, pooled.shape[1]))
    setattr(placeholder, _MXFP4_ROWS, parts)
    # the norm's weight with the rows, as _defer_norm leaves it: the experts' route names the layer by it, and
    # the op's call takes it (at ``rows`` 'mxfp4' it reads neither it nor the placeholder's values)
    setattr(placeholder, _DEFERRED_NORM, (norm.weight, norm.variance_epsilon, norm.fused_gain_center))
    _PENDING.add(id(norm.weight))
    return placeholder


@vllm_route(
    "vllm.model_executor.layers.fused_moe.runner.moe_runner.MoERunner.forward",
    "vllm.model_executor.layers.fused_moe.runner.moe_runner.MoERunner._maybe_reduce_final_output",
    versions=_BOTH,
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
    return FallbackReason.OUT_OF_CONTRACT if out is None else out


@vllm_route(
    "vllm.v1.worker.gpu_worker.Worker.reload_weights",
    "vllm.v1.worker.gpu.model_runner.GPUModelRunner.reload_weights",
    versions=_VERSIONS,
)
def _weights_reloading(self, weights_iterator=None, weights_path=None, is_checkpoint_format=True):
    """A reload of the model's weights starts, on every worker (``Worker.reload_weights``): vLLM writes them into
    the parameters in place from here on, so the row-kept stream's copies of the other ranks' attention weights
    are dropped before the first write (a reload that fails midway has changed weights too), then vLLM's reload
    runs. The token-sharded attention's are set aside until the post-load hook refills them (_shard_attention)."""
    _row_stream.weights_changed(self.get_model())
    _shard_attention.weights_changing(self.get_model())
    return FallbackReason.OUT_OF_CONTRACT


@vllm_route(
    "vllm.v1.worker.gpu.model_runner.GPUModelRunner.reload_weights",
    "vllm.v1.worker.gpu.model_runner.GPUModelRunner.on_target_weights_replaced",
    versions=_VERSIONS,
)
def _weights_replaced(self):
    """vLLM's own hook for "the target's weights were replaced" (vLLM 0.34.0's ``reset_lora_state``):
    ``GPUModelRunner.reload_weights`` (weights in checkpoint or in kernel format, written into the parameters in
    place) and the worker's ``finish_weight_update`` (a weight transfer) call it on every worker. The row-kept stream's copies of the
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
    before the first of them, not at the end; the token-sharded attention's are set aside until the post-load hook
    refills them (_shard_attention). A transfer into the draft model leaves the target's weights."""
    if not is_draft:
        _row_stream.weights_changed(self.model_runner.get_model())
        _shard_attention.weights_changing(self.model_runner.get_model())
    return FallbackReason.OUT_OF_CONTRACT


@vllm_route(
    "vllm.v1.worker.gpu_worker.Worker.reset_weights",
    "vllm.v1.worker.gpu_worker.zero_weights",
    versions=_BOTH,
)
def _weights_zeroed(model):
    """The worker zeroes the model's weights in place (``reset_weights``, on every worker): the row-kept
    stream's copies are dropped first, the token-sharded attention's set aside (_shard_attention)."""
    _row_stream.weights_changed(model)
    _shard_attention.weights_changing(model)
    return FallbackReason.OUT_OF_CONTRACT


@vllm_route(
    "vllm.model_executor.model_loader.utils.process_weights_after_loading",
    "vllm.models.muse_spark.amd.model.MuseSparkForCausalLM.process_weights_after_loading",
    versions=_VERSIONS,
)
def _weights_loaded(self):
    """Muse Spark's post-load hook, which vLLM runs on every worker at the end of a load and of every weight update
    (``finalize_model_weights``, from the loader's ``process_weights_after_loading`` and from the reload and
    weight-transfer paths) and in which it builds its own Ulysses copies: after it, the attention layers gather
    every rank's projection weights for the token-sharded steps, or refill the ones they hold
    (``_shard_attention``), and the ranks then take the next rank's routed experts beside their own, or refill them
    (``_expert_replicas``). ``finalize_model_weights`` fetches the hook with ``getattr`` and calls it under another
    name, which the install's check of a caller (a call by the callee's name) does not find: the caller declared is
    the loader's function, which reaches it."""
    original(_weights_loaded)(self)
    _shard_attention.hold(self.model)
    _expert_replicas.hold(self.model, expert_replica_ops)


@vllm_route(
    "vllm.models.muse_spark.amd.model.MuseSparkDecoderLayer.forward",
    "vllm.models.muse_spark.amd.model.MuseSparkAttention.forward",
    versions=_VERSIONS,
)
def _attention(self, positions, hidden_states, shard=None):
    """A layer's attention of a token-sharded step (``shard``: a prompt chunk, whose rows vLLM gathers before the
    QKV projection and reduce-scatters after ``o_proj``): where the ranks hold each other's projection weights
    they exchange what each rank needs instead (``_shard_attention``). Any other step is vLLM's."""
    if shard is None:
        return FallbackReason.OUT_OF_CONTRACT
    return _shard_attention.attention(self, positions, hidden_states, shard)


@vllm_route(
    "vllm.models.muse_spark.amd.dspark.MuseSparkDSparkForCausalLM.combine_hidden_states",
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


def _owned_asked(owned: bool, n_tokens: int, mxfp4: bool = False) -> bool:
    """Whether the experts' route asks muse_spark_moe_owned at a step of ``n_tokens`` rows, ``owned`` saying the
    MoE is one it may serve (no tensor parallelism): at the row counts its committed schemas serve on the rows as
    they arrive (pooled, or with ``mxfp4`` as MXFP4), the MoE tail's apart. The tail's ranks agree on a step
    together and decline a finalize that carries an expert map, which the owned routes of a single rank would
    bring: at a row count of the tail's every rank keeps muse_spark_moe."""
    committed = moe_owned.committed_mxfp4_rows() if mxfp4 else moe_owned.committed_rows()
    return owned and n_tokens in committed and n_tokens not in moe_tail.committed_rows()


def _would_serve(x, weight, eps, gain_center, layer) -> bool | None:
    """Whether one of the experts' ops serves the layer's experts on ``x``, remembered unless it depends on
    the moment (a graph capture before the first eager call) or is muse_spark_moe_owned's to say."""
    import torch

    experts = _EXPERTS[layer]
    if experts is None:
        return False
    topk, ids_dtype, expert_map, w1, w1_scale, w2, w2_scale, owned = experts
    n_tokens = x.shape[0]
    if _expert_replicas.shares(w1, n_tokens):
        # with the next rank's experts beside the rank's own the ranks decide a call together, in _experts_apply
        # (_expert_replicas.shared): a rank that kept the norm here on its own dispatcher's word would not get
        # there, and the others would wait for it. _experts_apply remembers a verdict of the ranks that stays.
        # (A step muse_spark_moe_owned is asked at is left to _experts_apply below, with or without replicas.)
        return None
    spec = (x.device, ids_dtype, topk)
    ids = _TOPK_IDS.get(spec)
    if ids is None or ids.shape[0] < n_tokens:
        ids = _TOPK_IDS[spec] = torch.zeros((max(n_tokens, 8192), topk), dtype=ids_dtype, device=x.device)
    reason = muse_spark_moe.fallback_reason(
        x,
        weight,
        ids[:n_tokens],
        expert_map,
        # as _experts_apply calls the op where the ranks do not decide together
        _expert_replicas.alone(w1),
        w1_scale,
        w2,
        w2_scale,
        eps=float(eps),
        gain_center=float(gain_center),
    )
    if reason is FallbackReason.NOT_WARMED:
        return None
    if reason is not None and _owned_asked(owned, n_tokens):
        # muse_spark_moe_owned may serve the step where muse_spark_moe does not (disabled, or without this
        # Point). Its verdict needs vLLM's route buffer, which only _experts_apply has: the norm is left to it,
        # and _experts_apply remembers what the op answers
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
    """The norm _defer_norm left and the experts as one op call: muse_spark_moe_owned where it is asked
    (_owned_asked) and serves, else muse_spark_moe. Without a norm left it is vLLM's apply, and where both ops
    fall back, vLLM's norm, then its apply. Rows that arrive as MXFP4 (_pool_quantized) are
    muse_spark_moe_owned's alone to take, as its ``a1`` and ``a1_scale``, and where it falls back vLLM's apply
    takes them as it does its Ulysses step's.

    Where the ranks hold the next rank's experts beside the layer's weights (_expert_replicas), a kernel may
    share the step's experts out between the ranks: the ranks then decide the op's call together and check a row
    count's first one (_expert_replicas.shared), for muse_spark_moe_owned and, at the row counts its kernel
    shares at, for muse_spark_moe; any other call of muse_spark_moe gets the layer's weights alone. What an op
    wrote is then not the mask's experts: for muse_spark_moe_owned the mask parked for the finalize is made from
    the slots it returns (_expert_replicas.computed), and muse_spark_moe's routes, all written, are parked without
    one."""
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
    route_mask = expert_map
    owned_reason = None
    n_tokens, topk = topk_ids.shape
    # the rows' values are these, not hidden_states': muse_spark_moe would read the latter
    mxfp4 = getattr(hidden_states, _MXFP4_ROWS, None)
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
        parallel = getattr(moe, "moe_parallel_config", None)
        # A finalize leaves the routes muse_spark_moe_owned does not write unread only where it takes the routes
        # as the experts left them: a tensor-parallel MoE all-reduces them before the norm
        owned = parallel is not None and parallel.tp_size == 1
        _EXPERTS[layer] = (topk, topk_ids.dtype, expert_map, w1, quant.w1_scale, w2, quant.w2_scale, owned)
        if _owned_asked(owned, n_tokens, mxfp4 is not None):
            routed = output.view(n_tokens, topk, -1)
            operands = (
                hidden_states,
                weight,
                topk_ids,
                expert_map,
                w1,
                quant.w1_scale,
                w2,
                quant.w2_scale,
                routed,
            )
            scalars = {"eps": float(eps), "gain_center": float(gain_center)}
            if mxfp4 is not None:
                scalars |= {"rows": "mxfp4", "a1": mxfp4[0], "a1_scale": mxfp4[1]}
            if _expert_replicas.of(w1) is None:
                slots = muse_spark_moe_owned(*operands, **scalars)
            else:
                slots = _expert_replicas.shared(muse_spark_moe_owned, operands, scalars, n_tokens, owned=True)
            if not isinstance(slots, FallbackReason):
                if mxfp4 is None:
                    # the op's own verdict on the pooled rows, which _would_serve cannot ask for
                    _SERVES[(layer, n_tokens)] = True
                    _OWNED_SERVES.add((layer, n_tokens))
                else:
                    _OWNED_SERVES_MXFP4.add((layer, n_tokens))
                    delattr(hidden_states, _MXFP4_ROWS)
                parked = routed.view_as(output)
                setattr(parked, _OWNED_ROUTES, True)
                mask = expert_map
                if _expert_replicas.of(w1) is not None:
                    # the ranks may have shared the step's routes out: the experts whose routes this rank wrote
                    # (its own with routes where the step's check left each rank its own)
                    mask = _expert_replicas.computed(expert_map, topk_ids, slots)
                # with the experts' mask on either vLLM: the reducer's route (_finalize_impl) makes vLLM's expert
                # map of it, so that a finalize of vLLM's masks the routes left unwritten
                self._park_route_output(parked, mask)
                return None
            owned_reason = slots
        if mxfp4 is None:
            _OWNED_SERVES.discard((layer, n_tokens))
            operands = (hidden_states, weight, topk_ids, expert_map, w1, quant.w1_scale, w2, quant.w2_scale)
            scalars = {"eps": float(eps), "gain_center": float(gain_center), "out": output}
            if _expert_replicas.shares(w1, n_tokens):
                route_output = _expert_replicas.shared(muse_spark_moe, operands, scalars, n_tokens)
                # the kernel may have shared the step's experts out: what this rank wrote is not the mask's
                # experts. Every route is written (zeros where another rank computes it), so they are parked
                # alone, as vLLM's own experts park theirs, for a finalize that reads them all
                route_mask = None
            else:
                # no replicas, or a step of more rows than the kernels share at: the rank's own experts
                operands = (*operands[:4], _expert_replicas.alone(w1), *operands[5:])
                route_output = muse_spark_moe(*operands, **scalars)
    if mxfp4 is not None:
        # muse_spark_moe_owned did not take the MXFP4 rows (it returned above if it did): vLLM's apply does, as
        # the rows and scales its own Ulysses step attaches, each tensor on its own
        _OWNED_SERVES_MXFP4.discard((layer, n_tokens))
        delattr(hidden_states, _MXFP4_ROWS)
        setattr(hidden_states, _PREQUANT, mxfp4)
        return original(_experts_apply)(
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
        )
    if isinstance(route_output, FallbackReason):
        if FallbackReason.NOT_WARMED not in (route_output, owned_reason):
            _SERVES[(layer, n_tokens)] = False
        # Saved before the batch was installed: a later wrapper or an imported alias
        # must not redirect fallback back into _defer_norm/_experts_apply.
        normalized = original(_defer_norm)(hidden_states, weight, eps, gain_center, False, topk)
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
    # the experts' mask beside the routes: muse_spark_moe_finalize's route reads the rank's routes alone. A row
    # count of the MoE tail's is not that route's: its routes go without a mask, every one written (zeros for
    # the other ranks' experts), for a tail that reads them all (the tail op, else vLLM's finalize without a map);
    # as the routes of a step the kernel may have shared out do (``route_mask``, above)
    if n_tokens in moe_tail.committed_rows():
        route_mask = None
    self._park_route_output(route_output.view_as(output), route_mask)
    return None


def forget() -> None:
    """Forget what the routes remember of each layer (its experts' tensors, with the replicas beside them, and
    which steps the ops serve) and the verdicts the ranks agreed on for the experts' calls with replicas: the next
    call asks and agrees anew, and nothing kept here holds a model's memory. For tests and a model reloaded in the
    process, on every rank alike and never under a running step."""
    for state in (_EXPERTS, _SERVES, _TOPK_IDS, _PENDING, _OWNED_SERVES):
        state.clear()
    _expert_replicas.forget()


def expert_replicas(w1):
    """The next rank's experts held beside a layer's ``w13_weight`` (``_expert_replicas``), None where the rank
    holds none: what the experts' kernels read there."""
    return _expert_replicas.of(w1)


def expert_replica_ops() -> tuple[str, ...]:
    """The experts' ops (their contract ids) whose dispatcher on this rank serves some Point with a kernel that
    reads the next rank's experts beside ``w13_weight``: the ranks hold them only where one of these is every
    rank's (``_expert_replicas``)."""
    return _expert_replicas.readers()


def owned_routes(routed) -> bool:
    """Whether muse_spark_moe_owned wrote these parked routes: the rank's own, the other ranks' left unwritten."""
    return bool(getattr(routed, _OWNED_ROUTES, False))


def _finalize_map(experts, expert_mask):
    """vLLM's expert map for its finalize, from aiter's expert mask: each global expert's slot on this rank, -1 off
    it. Kept on the experts object, one map an object, and made again for another mask or one written since. A mask
    that is an inference tensor has no version counter to tell a write by: its map is made at every call."""
    import torch

    version = None if expert_mask.is_inference() else expert_mask._version
    cached = getattr(experts, _FINALIZE_MAP, None)
    if cached is None or version is None or cached[0] is not expert_mask or cached[1] != version:
        owned = expert_mask != 0
        expert_map = torch.where(owned, owned.int().cumsum(0) - 1, -1).to(torch.int32)
        cached = (expert_mask, version, expert_map)
        setattr(experts, _FINALIZE_MAP, cached)
    return cached[2]


@vllm_route(
    "vllm.model_executor.layers.fused_moe.modular_kernel.FusedMoEKernelModularImpl._finalize",
    "vllm.models.muse_spark.amd.muse_moe_runner.MuseSparkAiterExperts.finalize_weight_and_reduce_impl",
    versions=_VERSIONS,
    group=_NORM_EXPERTS_GROUP,
)
def _finalize_impl(self):
    """vLLM's reducer of the experts' routes. For routes muse_spark_moe_owned wrote it carries the expert map made
    from the mask parked with them: muse_spark_moe_finalize's route, which reads the rank's routes alone, serves
    them without asking for it, and where that op declines, vLLM's finalize takes the map and masks the routes the
    experts left, as for vLLM's Triton experts."""
    parked = getattr(self, "_route_output", None)
    if not owned_routes(parked) or getattr(self, "_route_expert_map", None) is None:
        return FallbackReason.OUT_OF_CONTRACT
    impl = original(_finalize_impl)(self)
    take = self._take_route_expert_map
    impl.take_route_expert_map = lambda: _finalize_map(self, take())
    return impl
