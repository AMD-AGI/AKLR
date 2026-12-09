# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The api of the attention residual on a tensor-parallel partial, and the step of Kimi-K3's decoder that leaves it
the all-reduces of the layer outputs it reads (vLLM 0.35.0).

vLLM all-reduces each of a decoder layer's two outputs over the TP group as it is made: o_proj's
(``RowParallelLinear``) and the MoE's (``_maybe_reduce_final_output``, the end of the latent MoE's tail). The next
read of each is an attention residual (``_apply_attn_res``): the MLP side's of the same layer for the attention's
output, the next layer's before its attention for the MoE's, the model's before the final norm for the last
layer's. A deferred step (``deferred_forward``) runs vLLM's own forward with those all-reduces left out where the
residual that reads the output is bf16 (``Plan``), and that residual is kimi_k3_attn_res_all_reduce's launch on the
partial (``taken``, asked by kimi_k3_attn_res's route): one launch for vLLM's all-reduce and attention residual.
o_proj's is left out by its own switch (``reduce_results``) for the length of the layer's attention
(``_self_attn``), the MoE's by its final reduction handing the partial back (``_final_output``). A residual whose
linear after it reads fp8 per token (a KDA layer's in-projection in the daily recipe) keeps the all-reduce before
it: no kernel of the contract makes that output.

The kernel waits inside itself on every other rank of the group, so every rank calls it at the same point with the
same shapes and attributes, and takes the dispatcher's verdict alike. Every decision of the step reads only what is
the same on every rank (the step's rows and metadata, the model and its config, whether a graph is being captured)
or is agreed over the TP group: every rank's dispatcher's verdict on each kind of call the step makes
(``_agreed``), and the peer memory's set-up. The kernel's group is set up through the serving kernel's
``runtime.setup`` outside a graph capture, and its FAILED word is watched after every step (the layer kernels'
``_set_up`` and ``_watch``).

The step is a decode step of whole requests verifying their drafts, eager or in a FULL graph's capture (vLLM's
uniform decode graphs, a graph a count of requests, which its later steps replay), of at most the kernel's rows
(the contract's): the steps the layer kernels take go to them first (``layer_post``'s route), every other step is
vLLM's."""

from __future__ import annotations

import contextlib
import logging
from typing import Any, NamedTuple

import torch
import torch.distributed as dist

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import original, vllm_route, vllm_version
from aklr.plugins.vllm.models.kimi_k3.attn_res_all_reduce.contract import KIMI_K3_ATTN_RES_ALL_REDUCE

__all__ = ["Plan", "deferred_forward", "deferring", "forget", "kimi_k3_attn_res_all_reduce", "taken"]

_LOGGER = logging.getLogger(__name__)

_LINEAR = "vllm.models.kimi_k3.amd.linear"
_RUNNER = "vllm.models.kimi_k3.amd.latent_moe_runner.ROCmLatentMoERunner"
# the releases whose forward the step was read against: both routes install there or neither (``_GROUP``)
_VERSIONS = ("0.35.0",)
_GROUP = "kimi_k3_attn_res_all_reduce"
_TP = 8  # the kernel's ranks
_MAX_ROWS = KIMI_K3_ATTN_RES_ALL_REDUCE.axes["n_tokens"].hi


@api(KIMI_K3_ATTN_RES_ALL_REDUCE)
def kimi_k3_attn_res_all_reduce(
    partial,
    prefix,
    bank,
    score_norm_weight,
    score_proj_weight,
    n_valid_rows=8,
    write_bank=False,
    has_prefix=True,
    norm_weight=None,
    score_eps=1e-5,
    norm_eps=1e-5,
    tp_size=8,
    out=None,
): ...


class _Residual(NamedTuple):
    """An attention residual of the step that reads a partial: its call's attributes and the modules of its
    weights."""

    has_prefix: bool
    n_valid_rows: int
    write_bank: bool
    score_norm: Any  # vLLM's RMSNorm of the score
    score_proj: Any  # vLLM's ReplicatedLinear of the score, one output row
    out_norm: Any  # the layer's RMSNorm after the mix, None for the model's last read

    def kind(self) -> tuple:
        """What the dispatcher keys the call by, but its rows and dtypes (the same at every call of a step)."""
        return self.has_prefix, self.n_valid_rows, self.write_bank, self.out_norm is None


class Plan(NamedTuple):
    """A model's deferred all-reduces."""

    o_proj: dict[
        int, Any
    ]  # by the decoder layer's id, its o_proj: the MLP side's residual reduces its output
    moe: frozenset[int]  # the ids of the latent MoE runners whose output the next residual reduces
    residuals: tuple[_Residual, ...]  # the residuals that read a partial, one of each kind
    kda_prefix: str  # a KDA layer's name: its metadata tells a verify step of whole requests
    layers: int  # o_proj all-reduces left to a residual
    moes: int  # MoE all-reduces left to a residual


class _Step(NamedTuple):
    """The deferred step being run: the partials made so far that no residual has read yet, by address."""

    plan: Plan
    partials: dict[int, torch.Tensor]


class _Verdict(NamedTuple):
    reason: FallbackReason | None
    packages: tuple[str, ...]


# the step being run on this process, None outside one (vLLM runs a forward on one thread)
_STEP: list[_Step] = []
# each model's plan, or why it has none (by id: a process holds its model for good)
_PLANS: dict[int, Plan | str] = {}
# the agreed verdict on a model's step by its rows and whether a graph is being captured
_VERDICTS: dict[tuple[int, int, bool], _Verdict] = {}
# the kinds of step served so far, (rows, whether in a graph capture): each logged once
_SERVED: set[tuple[int, bool]] = set()
_SEEN: set[str] = set()


def _once(line: str) -> None:
    """Log each distinct line once per process."""
    if line not in _SEEN:
        _SEEN.add(line)
        _LOGGER.warning("aklr attn_res_all_reduce route: %s", line)


def forget() -> None:
    """Forget the lines logged, the plans and the verdicts: as in a new process. For tests, never under a running
    model."""
    _SEEN.clear()
    _PLANS.clear()
    _VERDICTS.clear()
    _SERVED.clear()
    _STEP.clear()


def _fp8_input(module) -> bool:
    """Whether vLLM's attention residual quantizes its out per token for ``module`` (``_apply_attn_res``'s
    ``fuse_quant``)."""
    from vllm import envs
    from vllm.models.kimi_k3.amd import linear

    get = getattr(module, "get_input_quant_key", None)
    return get is not None and get() == linear.kFp8DynamicTokenSym and not envs.VLLM_BATCH_INVARIANT


def _reduces_itself(o_proj) -> str | None:
    """None where vLLM reduces ``o_proj``'s output by its switch alone, else why not."""
    from vllm.model_executor.layers.linear import RowParallelLinear

    if not isinstance(o_proj, RowParallelLinear):
        return f"o_proj is a {type(o_proj).__name__}"
    if not o_proj.reduce_results or o_proj.tp_size != _TP or not o_proj.input_is_parallel:
        return f"o_proj reduces {o_proj.reduce_results} over {o_proj.tp_size} ranks"
    if o_proj.bias is not None:
        return "o_proj has a bias"
    return None


def _defers(runner) -> str | None:
    """None where ``runner`` all-reduces the MoE's output at its final reduction alone, else why not."""
    from vllm.model_executor.layers.fused_moe.runner import moe_runner
    from vllm.models.kimi_k3.amd.latent_moe_runner import ROCmLatentMoERunner

    if not isinstance(runner, ROCmLatentMoERunner) or not runner._tail_shardable:
        return f"the MoE's runner is a {type(runner).__name__} without a sharded tail"
    config = runner.moe_config
    if (
        config.is_sequence_parallel
        or config.skip_final_all_reduce
        or config.tp_size != _TP
        or config.ep_size > 1
    ):
        return "the MoE's output is reduced otherwise"
    if runner._fused_output_is_reduced or isinstance(
        getattr(runner, "router", None), moe_runner.ZeroExpertRouter
    ):
        return "the MoE's output is reduced before its final reduction"
    return None


def _plan(model) -> Plan | str:
    """The model's deferred all-reduces, else why it has none. o_proj's output of every layer whose MLP side reads
    bf16 (every MoE layer's, and a dense layer's MLP that is not fp8); the MoE's output of a layer whose next read
    is bf16 (an MLA layer's attention, the model's last read) and is no hidden state the draft reads
    (``aux_hidden_state_layers``, read before the next residual)."""
    from vllm.distributed import get_pp_group, get_tp_group
    from vllm.models.kimi_k3.amd import linear

    config = model.config
    if config.attn_res_block_size is None:
        return "a model without attention residuals"
    if get_tp_group().world_size != _TP:
        return f"a TP group of {get_tp_group().world_size} ranks: the kernel's has {_TP}"
    if model.start_layer != 0 or not get_pp_group().is_last_rank:
        return "pipeline parallel"
    end = model.end_layer
    aux = set(getattr(model, "aux_hidden_state_layers", ()) or ())
    o_proj, moe, residuals, kda_prefix, why = {}, set(), {}, None, []
    for i in range(end):
        layer = model.layers[i]
        if not isinstance(layer, linear.KimiDecoderLayer) or not layer.use_attn_residuals:
            return f"layer {i} is a {type(layer).__name__} without attention residuals"
        attn = layer.self_attn
        if kda_prefix is None and isinstance(attn, linear.KimiK3DeltaAttention):
            kda_prefix = attn.prefix
        # the MLP side's residual reads the attention's output
        reason = _reduces_itself(getattr(attn, "o_proj", None))
        if reason is None and isinstance(layer.mlp, linear.KimiMLP) and _fp8_input(layer.mlp):
            reason = "the MLP reads fp8"
        if reason is None:
            o_proj[id(layer)] = attn.o_proj
            write = layer.is_block_write_layer
            # a layer that starts a block restarts the prefix at the attention's output
            res = _Residual(
                not write,
                layer.prev_valid_blocks + int(write),
                False,
                layer.mlp_res_norm,
                layer.mlp_res_proj,
                layer.post_attention_layernorm,
            )
            residuals.setdefault(res.kind(), res)
        else:
            why.append(f"layer {i}'s attention: {reason}")
        # the next residual reads the MoE's output
        if not isinstance(layer.mlp, linear.KimiMoE):
            continue
        reason = _defers(layer.mlp.experts)
        if reason is None and (i + 1) in aux:
            reason = "the draft reads the layer's output"
        if reason is None and i + 1 < end:
            after = model.layers[i + 1]
            if isinstance(
                after.self_attn, (linear.KimiK3DeltaAttention, linear.KimiMLAAttention)
            ) and _fp8_input(after.self_attn):
                continue  # the next layer's attention reads fp8: no launch makes that out
            if after.is_block_write_layer and after.block_write_idx != after.prev_valid_blocks:
                reason = "the next layer banks its prefix at another row"
            else:
                res = _Residual(
                    True,
                    after.prev_valid_blocks,
                    after.is_block_write_layer,
                    after.self_attention_res_norm,
                    after.self_attention_res_proj,
                    after.input_layernorm,
                )
        elif reason is None:
            res = _Residual(
                True,
                -(-end // config.attn_res_block_size),
                False,
                model.output_attn_res_norm,
                model.output_attn_res_proj,
                None,
            )
        if reason is None:
            moe.add(id(layer.mlp.experts))
            residuals.setdefault(res.kind(), res)
        else:
            why.append(f"layer {i}'s MoE: {reason}")
    if kda_prefix is None:
        return "no KDA layer, whose metadata tells a verify step"
    if not residuals:
        return "no all-reduce to leave to a residual: " + "; ".join(why)
    if why:
        _once("all-reduces kept before their residual: " + "; ".join(why))
    return Plan(o_proj, frozenset(moe), tuple(residuals.values()), kda_prefix, len(o_proj), len(moe))


def _call(res: _Residual, rows: int, hidden: int, bank_rows: int, device, dtype) -> dict:
    """A call of ``res``'s kind at ``rows`` rows, its tensors stand-ins: the dispatcher reads no value."""
    partial, prefix = (torch.empty((rows, hidden), dtype=dtype, device=device) for _ in range(2))
    return dict(
        partial=partial,
        prefix=prefix,
        bank=torch.empty((rows, bank_rows, hidden), dtype=dtype, device=device),
        score_norm_weight=res.score_norm.weight,
        score_proj_weight=res.score_proj.weight.squeeze(0),
        n_valid_rows=res.n_valid_rows,
        write_bank=res.write_bank,
        has_prefix=res.has_prefix,
        norm_weight=None if res.out_norm is None else res.out_norm.weight,
        score_eps=res.score_norm.variance_epsilon,
        norm_eps=0.0 if res.out_norm is None else res.out_norm.variance_epsilon,
        tp_size=_TP,
    )


def _local(model, plan: Plan, rows: int, device, dtype) -> tuple[FallbackReason | None, str, tuple[str, ...]]:
    """This rank's verdict on the step's calls: (the reason against any kind of call, None where the dispatcher
    serves them all; its line; the packages of the kernels serving them)."""
    bank_rows = -(-model.end_layer // model.config.attn_res_block_size)
    packages = set()
    for res in plan.residuals:
        served = kimi_k3_attn_res_all_reduce.serving(
            **_call(res, rows, model.config.hidden_size, bank_rows, device, dtype)
        )
        if isinstance(served, FallbackReason):
            what = "the model's last read" if res.out_norm is None else f"{res.n_valid_rows} bank rows"
            return (
                served,
                f"kimi_k3_attn_res_all_reduce would not serve {what} at {rows} rows: {served.value}",
                (),
            )
        # the kernel's module (aklr's Python builders' metadata): its package holds the kernel's runtime
        packages.add(served.misc["module_name"].rpartition(".")[0])
    return None, "", tuple(sorted(packages))


def _agreed(model, plan: Plan, rows: int, device, dtype, capturing: bool) -> _Verdict:
    """The ranks' verdict on the step: agreed when its kind is new (every rank's at the same point) and kept for
    its later steps, but where a graph capture found a call unwarmed (it warms at its first eager call)."""
    from vllm.distributed import get_tp_group

    key = (id(model), rows, capturing)
    kept = _VERDICTS.get(key)
    if kept is not None:
        return kept
    tp = get_tp_group()
    local = _local(model, plan, rows, device, dtype)
    locals_ = [local]
    if tp.cpu_group is not None:
        locals_ = [None] * dist.get_world_size(tp.cpu_group)
        dist.all_gather_object(locals_, local, group=tp.cpu_group)
    declined = next(((reason, why) for reason, why, _ in locals_ if reason is not None), None)
    if declined is not None:
        _once(declined[1])
        verdict = _Verdict(declined[0], ())
    elif len({packages for _, _, packages in locals_}) != 1:
        _once("the ranks' dispatchers serve the residuals with different kernels")
        verdict = _Verdict(FallbackReason.OUT_OF_CONTRACT, ())
    else:
        verdict = _Verdict(None, local[2])
    if verdict.reason is not FallbackReason.NOT_WARMED:
        _VERDICTS[key] = verdict
    return verdict


@contextlib.contextmanager
def deferring(plan: Plan):
    """``plan``'s deferred step on this process for the length of the block: the hooked calls inside it leave the
    plan's all-reduces to the residuals that read them (``taken``). Every layer output left unreduced must be read
    by one before the block ends: else vLLM read a partial as a reduced output, on every rank, and it raises."""
    _STEP.append(_Step(plan, {}))
    try:
        yield
    finally:
        left = _STEP.pop().partials
    if left:
        raise RuntimeError(
            f"aklr attn_res_all_reduce route: {len(left)} layer outputs left unreduced read by no attention residual "
            "in a deferred step (AKLR_DISABLE=kimi_k3_attn_res_all_reduce@1.0 runs vLLM's all-reduces)"
        )


def deferred_forward(model, positions, inputs, intermediate_tensors, step, kwargs, forward):
    """vLLM's ``forward`` (a callable of no arguments: the decoder's own, hooked calls inside it routed as in any
    step) with the plan's all-reduces left to the residuals that read them, on a decode step of whole requests
    verifying their drafts of at most the kernel's rows, eager or in a FULL graph's capture; else why the step is
    not one. ``inputs`` are the step's ids or embeddings."""
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context, is_forward_context_available

    from aklr.plugins.vllm.models.kimi_k3.layer_post import api as layer_post

    rows = positions.size(-1)
    if step is not None or kwargs or intermediate_tensors is not None or not 0 < rows <= _MAX_ROWS:
        return FallbackReason.NO_WORKLOAD
    if vllm_version() not in _VERSIONS or inputs is None or inputs.shape[0] != rows:
        return FallbackReason.OUT_OF_CONTRACT
    if not is_forward_context_available():
        return FallbackReason.OUT_OF_CONTRACT
    context = get_forward_context()
    # a PIECEWISE graph is captured without the step's metadata
    if context.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE or not isinstance(
        context.attn_metadata, dict
    ):
        return FallbackReason.OUT_OF_CONTRACT
    plan = _PLANS.get(id(model))
    if plan is None:
        plan = _PLANS[id(model)] = _plan(model)
        if isinstance(plan, str):
            _once(f"every step stays with vLLM: {plan}")
    if isinstance(plan, str):
        return FallbackReason.OUT_OF_CONTRACT
    if layer_post.step_reason(context.attn_metadata.get(plan.kda_prefix), rows) is not None:
        return FallbackReason.OUT_OF_CONTRACT
    device = positions.device
    capturing = device.type == "cuda" and torch.cuda.is_current_stream_capturing()
    verdict = _agreed(model, plan, rows, device, model.embed_tokens.weight.dtype, capturing)
    if verdict.reason is not None:
        return verdict.reason
    if capturing and any((device, package) not in layer_post._GROUPS for package in verdict.packages):
        _once("first reached inside a graph capture: the peer memory is set up outside one")
        return FallbackReason.NOT_WARMED
    if not layer_post._set_up(device, verdict.packages):
        _once("the kernel's group state could not be set up on every rank (its runtime logs why)")
        return FallbackReason.OUT_OF_CONTRACT
    layer_post._watch(device, verdict.packages)
    with deferring(plan):
        result = forward()
    if (rows, capturing) not in _SERVED:
        _SERVED.add((rows, capturing))
        _once(
            f"a step of {rows} rows {'in a graph capture' if capturing else 'eagerly'}: {plan.layers} o_proj and "
            f"{plan.moes} MoE all-reduces in the launch of the attention residual that reads them"
        )
    return result


def _partial(tensor: torch.Tensor | None) -> torch.Tensor | None:
    """``tensor`` where it is a partial of the step being run that no residual has read yet (then read now), else
    None."""
    if tensor is None or not _STEP:
        return None
    return _STEP[-1].partials.pop(tensor.data_ptr(), None)


def taken(
    prefix,
    delta,
    blocks,
    norm_weight,
    qk_weight,
    output_norm_weight,
    num_blocks,
    block_write_idx,
    eps,
    output_norm_eps,
    quant_dtype,
):
    """vLLM's attention residual (``attn_res``'s arguments) as kimi_k3_attn_res_all_reduce's launch where it reads a
    partial of the deferred step: the pending layer output (``delta``), or the prefix itself where the layer
    restarts it at its attention's output (no ``delta``); p goes to the prefix as vLLM's own op leaves it. None
    where it reads no partial."""
    if not _STEP or not _STEP[-1].partials:
        return None
    partial = _partial(delta)
    restarts = partial is None and delta is None and (partial := _partial(prefix)) is not None
    if partial is None:
        return None
    if quant_dtype is not None or block_write_idx not in (-1, num_blocks):
        raise RuntimeError(
            "aklr attn_res_all_reduce route: a deferred step's partial read by an attention residual no launch takes "
            f"(quant {quant_dtype}, bank row {block_write_idx} of {num_blocks})"
        )
    # the prefix p goes to: the partial's own rows where the layer restarts its prefix, which vLLM reads on
    target = torch.empty_like(prefix) if restarts else prefix
    out = kimi_k3_attn_res_all_reduce(
        delta if not restarts else prefix,
        target,
        blocks,
        norm_weight,
        qk_weight,
        n_valid_rows=num_blocks,
        write_bank=block_write_idx >= 0,
        has_prefix=not restarts,
        norm_weight=output_norm_weight,
        score_eps=eps,
        norm_eps=output_norm_eps,
        tp_size=_TP,
    )
    if isinstance(out, FallbackReason):
        # every rank agreed to serve the step's calls of this kind: this rank declining it now would leave the
        # others waiting in the kernel
        raise RuntimeError(
            "aklr attn_res_all_reduce route: this rank's dispatcher declines a call every TP rank's agreed to serve "
            f"({out.value}; AKLR_DISABLE=kimi_k3_attn_res_all_reduce@1.0 runs vLLM's all-reduces)"
        )
    if restarts:
        prefix.copy_(target)
    return out


@vllm_route(
    f"{_LINEAR}.KimiDecoderLayer.forward_attn_residual",
    f"{_LINEAR}.KimiDecoderLayer._run_self_attn",
    versions=_VERSIONS,
    group=_GROUP,
)
def _self_attn(self, positions, hidden_states):
    """A decoder layer's attention in a deferred step, its o_proj's output left unreduced where the plan leaves
    it to the MLP side's residual (o_proj's ``reduce_results`` off for the length of the call); every other call
    is vLLM's."""
    o_proj = _STEP[-1].plan.o_proj.get(id(self)) if _STEP else None
    if o_proj is None:
        return FallbackReason.OUT_OF_CONTRACT
    o_proj.reduce_results = False
    try:
        out = original(_self_attn)(self, positions, hidden_states)
    finally:
        o_proj.reduce_results = True
    _STEP[-1].partials[out.data_ptr()] = out
    return out


@vllm_route(
    f"{_RUNNER}._shard_up_proj_tail",
    f"{_RUNNER}._maybe_reduce_final_output",
    versions=_VERSIONS,
    group=_GROUP,
)
def _final_output(self, states, trunc_size, output_is_reduced=None):
    """The latent MoE's final reduction in a deferred step: its output handed back unreduced where the plan
    leaves it to the next residual (the caller views it, so it is known by its address); every other call is
    vLLM's."""
    if not _STEP or id(self) not in _STEP[-1].plan.moe or output_is_reduced:
        return FallbackReason.OUT_OF_CONTRACT
    if trunc_size not in (None, states.size(-1)) or not states.is_contiguous():
        return FallbackReason.OUT_OF_CONTRACT
    _STEP[-1].partials[states.data_ptr()] = states
    return states
