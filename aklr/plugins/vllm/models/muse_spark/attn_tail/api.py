# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The attention tail's api and its vLLM route.

vLLM runs the tail in two functions of a decoder layer: ``MuseSparkAttention.back`` (the gated o-norm, the output
projection and its all-reduce) and the attention boundary at the head of ``MuseSparkDecoderLayer.after_attention``.
One route makes them one op call: ``_layer`` replaces ``MuseSparkDecoderLayer.forward`` with the layer's own body,
vLLM's functions in vLLM's order, but for the tail, which is the op where it serves and vLLM's two functions where it
does not. Nothing is deferred and no tensor is handed on unwritten: every stretch the op does not cover is vLLM's
call on vLLM's tensors, and the MoE block is ``self.feed_forward(...)`` as in vLLM, so the routes of that block
(``muse_spark_moe``'s, the MoE tail's) see their calls as before.

Whether a layer's tail is served is decided, as for every op its ranks call together (``aklr.plugins.vllm.ranks``),
only from what every rank has alike (the layer's modules, the step's rows, whether a graph is being captured) and
from verdicts the ranks agree on over the TP group (the dispatcher's, the peer memory's setup, the first call's check
against vLLM's tail). A step the op does not serve runs vLLM's tail; each distinct reason is logged once, at debug
level.

The kernel keeps its group's state in its own sources (their ``runtime.py``); a rank whose in-kernel wait gives up
(after ``runtime.WAIT_SECONDS``, 10 s) fails the whole group, and the step's check stops vLLM before that step's
output leaves it. ``AKLR_DISABLE=muse_spark_attn_tail@1.0`` hands every call to vLLM's tail."""

from __future__ import annotations

import functools
import importlib
import json
import logging

import torch

from aklr.core.contract.locate import committed_schema_paths, op_dir
from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm import ranks
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.muse_spark._fp8 import fp8_dense
from aklr.plugins.vllm.models.muse_spark.attn_tail.contract import MUSE_SPARK_ATTN_TAIL

__all__ = ["forget", "muse_spark_attn_tail"]

_LOGGER = logging.getLogger(__name__)
_VERSIONS = ("0.35.0", "0.36.0")
_WHAT = "Muse Spark attention tail"
_ID = MUSE_SPARK_ATTN_TAIL.contract_id
_SEEN: set[str] = set()
# the group state by (device, the serving kernel's package), None where the ranks agreed it cannot be set up
_GROUPS: dict[tuple[torch.device, str], object | None] = {}
# the first-call check's agreed verdict by (device, rows): the op against vLLM's tail on the first eager call of the
# row count whose rows are finite. A row count without a verdict is not captured into a graph with the op.
_CHECKED: dict[tuple[torch.device, int], bool] = {}
# the dispatcher's agreed verdict by (device, capturing, the scalars, the operands' dtypes, shapes and strides)
_VERDICTS: dict[tuple, tuple[FallbackReason | None, str | None]] = {}
# what keeps a layer's tail from being the op's, by the layer (its id): its modules do not change once loaded
_LAYERS: dict[int, tuple[str, ...]] = {}


@api(MUSE_SPARK_ATTN_TAIL)
def muse_spark_attn_tail(
    attn,
    gate,
    o_weight,
    stream,
    alpha,
    beta,
    norm_weight,
    tp_size=8,
    o_eps=1e-5,
    post_eps=1e-8,
    pre_eps=1e-5,
    gain_center=1.0,
    ffn_in=None,
    new_stream=None,
    *,
    storage="row_major",
): ...


def forget() -> None:
    """Forget what the route agreed and set up in this process (the verdicts, the checks, the groups and their
    watches, the layers' judgements, the logged reasons): the next step agrees anew. For a model reloaded in the
    process and for tests, never under a running step."""
    ranks.forget(_GROUPS)
    for state in (_SEEN, _CHECKED, _VERDICTS, _LAYERS):
        state.clear()


def _once(reason: str) -> None:
    """Log each distinct reason the route hands a tail back to vLLM, once per process."""
    if reason not in _SEEN:
        _SEEN.add(reason)
        _LOGGER.debug("aklr %s runs vLLM's tail: %s", _WHAT, reason)


@functools.cache
def _committed_rows() -> frozenset[int]:
    """The row counts the committed schemas of the op serve: a step of any other goes back to vLLM before the
    dispatcher's verdict, which every rank agrees on with a collective at each new row count (prefill's would be
    many)."""
    paths = committed_schema_paths(op_dir(MUSE_SPARK_ATTN_TAIL.op_package))
    return frozenset(
        w["axes"]["n_tokens"] for path in paths for w in json.loads(path.read_text())["workloads"]
    )


def _tp() -> tuple[int, int]:
    """(vLLM's TP world size, its pipeline stages)."""
    from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size

    return get_tensor_model_parallel_world_size(), get_pp_group().world_size


def _out_of_contract(layer) -> tuple[str, ...]:
    """What keeps the layer's tail from being the op's, if anything, from its modules alone (the same on every
    rank); shapes, dtypes and layouts are the op's to judge."""
    key = id(layer)
    if key not in _LAYERS:
        attention, connection = layer.self_attn, layer.add_attn
        post, pre, o_proj = layer.post_attn_norm, layer.pre_ffn_norm, attention.o_proj
        alpha = getattr(connection, "alpha", None)
        checks = (
            ("the o-norm and its gate are not one kernel", not getattr(attention, "fuse_o_norm_gate", False)),
            ("the output projection has a bias", getattr(o_proj, "bias", None) is not None),
            # vLLM's LoRA wrapper: its weight is the base layer's alone, its forward adds the adapters' share
            ("the output projection carries LoRA", hasattr(o_proj, "base_layer")),
            # vLLM's row-parallel linear then leaves the partial unreduced, which the op always reduces; vLLM 0.35.0's
            # attention under a stream it may keep by token (defer_reduce) all-reduces it in back() itself
            (
                "the output projection is not reduced",
                not getattr(o_proj, "reduce_results", True) and not getattr(attention, "defer_reduce", False),
            ),
            ("the attention's residual has no cached coefficients", not getattr(connection, "_coefficients_ready", False)),
            ("the residual does not gate the stream per channel", not isinstance(alpha, torch.Tensor)),
            ("the post-attention norm has a weight", bool(post.has_weight)),
            ("a norm over a part of the row", post.variance_size_override is not None or pre.variance_size_override is not None),
            ("the pre-FFN norm has no weight, or applies it first", not pre.has_weight or bool(pre.applies_weight_before_norm)),
            # only the last stage's output leaves its workers, through the fail-stop's check
            ("pipeline parallel", _tp()[1] != 1),
            # vLLM 0.36.0's online FP8 QKV projection or pooler: the layer's forward has the norms before them
            # quantize their rows (forward_fp8, after_attention's fp8_act), not the bf16 path the route mirrors
            (
                "an FP8 QKV projection or pooler",
                fp8_dense(getattr(attention, "qkv_proj", None), getattr(getattr(layer, "feed_forward", None), "pooler", None)),
            ),
        )  # fmt: skip
        _LAYERS[key] = tuple(name for name, bad in checks if bad)
    return _LAYERS[key]


@vllm_route(
    "vllm.models.muse_spark.amd.model.MuseSparkModel.forward",
    "vllm.models.muse_spark.amd.model.MuseSparkDecoderLayer.forward",
    versions=_VERSIONS,
)
def _layer(self, positions, x, shard=None):
    """A Muse Spark decoder layer of a step whose attention tail the op may serve: vLLM's own input norm, QKV
    projection, QK-norm / RoPE / KV insert and attention as they are, then the gated o-norm, the output projection,
    its all-reduce and the attention boundary as one op call (vLLM's two functions where the op does not serve),
    then vLLM's MoE block. Returns what vLLM's forward does: the residual stream with the FFN boundary unblended. A
    step whose stream vLLM 0.35.0 keeps by token (``shard``: this rank's rows) is vLLM's forward."""
    if shard is not None:
        _once("a step whose stream vLLM keeps by token")
        return FallbackReason.OUT_OF_CONTRACT
    stream = x if isinstance(x, torch.Tensor) else x.stream
    n = stream.shape[0]
    if n not in _committed_rows():
        _once("a row count the committed schemas have no workload for")
        return FallbackReason.NO_WORKLOAD
    failed = _out_of_contract(self)
    if failed:
        _once(f"out of contract ({', '.join(failed)})")
        return FallbackReason.OUT_OF_CONTRACT
    from vllm.models.muse_spark.common.layers import MuseSparkResidualStream

    # vLLM's model module as its own functions look their callees up, another route's replacement included
    vllm_model = importlib.import_module("vllm.models.muse_spark.amd.model")
    attention = self.self_attn
    # MuseSparkDecoderLayer.forward up to the attention, and MuseSparkAttention.forward up to its back()
    if isinstance(x, torch.Tensor):
        attn_input = attention.pre_qkv_proj_norm(stream, out_dtype=self.default_dtype)
    else:
        attn_input, stream = vllm_model.norm_residual_then_norm(
            x, attention.pre_qkv_proj_norm, out_dtype=self.default_dtype
        )
    assert stream.dtype == self.residual_dtype
    qkv, _ = attention.qkv_proj(attn_input)
    q, k, v, gate = attention._qk_norm_rope_kv_insert(qkv, positions)
    if attention.fused_qk_norm_rope_kv_insert:
        attn_output = attention.attn(q, None, None)
    else:
        attn_output = attention.attn(q, k, v)
    ffn_in, stream = _tail(self, vllm_model, stream, attn_output, gate)
    return MuseSparkResidualStream(
        stream=stream, branch=self.feed_forward(ffn_in), post_norm=self.post_ffn_norm, connection=self.add_ffn
    )


def _vllm_tail(layer, vllm_model, stream, attn_output, gate):
    """vLLM's tail: ``MuseSparkAttention.back`` and the attention boundary of ``after_attention``."""
    from vllm.models.muse_spark.common.layers import MuseSparkResidualStream

    branch = layer.self_attn.back(attn_output, gate)
    return vllm_model.norm_residual_then_norm(
        MuseSparkResidualStream(
            stream=stream, branch=branch, post_norm=layer.post_attn_norm, connection=layer.add_attn
        ),
        layer.pre_ffn_norm,
        out_dtype=layer.default_dtype,
    )


def _tail(layer, vllm_model, stream, attn_output, gate):
    """(ffn_in, the blended stream) of the layer's attention tail: the op's where every rank serves it, else
    vLLM's."""
    from vllm.distributed import get_tp_group

    attention, pre = layer.self_attn, layer.pre_ffn_norm
    n, device = attn_output.shape[0], attn_output.device
    heads = (n, attention.num_heads, attention.head_dim)
    # the gate is a column slice of the QKV + gate projection's rows: its rows lie apart, the op takes them so
    args = ranks.aligned(
        attn_output.reshape(heads),
        gate.reshape(heads),
        attention.o_proj.weight,
        stream,
        layer.add_attn.alpha,
        layer.add_attn.beta,
        pre.weight,
    )
    kwargs = {
        "tp_size": _tp()[0],
        "o_eps": float(attention.rms_norm_eps),
        "post_eps": float(layer.post_attn_norm.variance_epsilon),
        "pre_eps": float(pre.variance_epsilon),
        "gain_center": float(pre.fused_gain_center),
        "storage": "strided_rows",
    }
    capturing = torch.cuda.is_current_stream_capturing()
    if capturing and all(d != device for d, _ in _GROUPS):
        _once("first reached inside a graph capture: the peer memory is set up outside one")
        return _vllm_tail(layer, vllm_model, stream, attn_output, gate)
    # what the dispatcher reads of the call, alike on every rank: a layer of other operands agrees anew
    key = (device, capturing, *kwargs.values(), *((t.dtype, t.shape, t.stride()) for t in args))
    reason, package = ranks.agreed(
        muse_spark_attn_tail, args, kwargs, key, get_tp_group().cpu_group, _VERDICTS
    )
    if reason is not None:
        _once(f"the dispatcher's verdict at {n} rows: {reason.value}")
        return _vllm_tail(layer, vllm_model, stream, attn_output, gate)
    group = ranks.group(device, package, _GROUPS, _WHAT, _ID)
    if group is None:
        _once("the peer memory could not be set up")
        return _vllm_tail(layer, vllm_model, stream, attn_output, gate)
    checked = (device, n)
    if not capturing and checked not in _CHECKED:
        given = attn_output.clone()  # both tails write their gated o-norm over it
        ours = ranks.served(muse_spark_attn_tail, args, kwargs, _WHAT, _ID)
        theirs = _vllm_tail(layer, vllm_model, stream, given, gate)
        # rows that are not finite say nothing, so no verdict is kept: the next eager call of the row count is
        # checked, and a graph captured before one keeps vLLM's tail (below)
        finite = ranks.all_ranks(all(bool(t.isfinite().all()) for t in theirs), group.cpu_group)
        if not finite:
            _once(
                f"the first call's check at {n} rows met rows that are not finite; the next eager call is checked"
            )
            return theirs
        agreed = ranks.all_ranks(
            all(ranks.agrees(a, b) for a, b in zip(ours, theirs, strict=True)), group.cpu_group
        )
        _CHECKED[checked] = agreed
        if not agreed:
            _LOGGER.warning(
                "aklr %s: the kernel's outputs for %d rows differ from vLLM's on some TP rank; steps of %d rows "
                "stay with vLLM",
                _WHAT,
                n,
                n,
            )
            return theirs
        return ours
    verdict = _CHECKED.get(checked)
    if not verdict:
        # without a verdict a graph is being captured: its replays run no check, so it keeps vLLM's tail
        why = "failed" if verdict is False else "has no verdict yet and a graph is being captured"
        _once(f"the first call's check at {n} rows {why}")
        return _vllm_tail(layer, vllm_model, stream, attn_output, gate)
    return ranks.served(muse_spark_attn_tail, args, kwargs, _WHAT, _ID)
