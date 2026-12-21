# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's MoE half past the decode glue's rows on vLLM 0.35 (``M3Glue.moe_half``, ``models/minimax_m3/amd/
glue/runtime.py``): the attention all-reduce and norm, the MoE block and its all-reduce with the next layer's input
norm, each an AKLR op.

vLLM's decode glue takes a MoE layer's half from the o_proj partial for the row counts it was set up for, to 256
(``minimax_m3.moe_half``); at more rows (c48's 384) its ``moe_half`` returns None and ``MiniMaxM3DecoderLayer.forward``
runs the stock path: aiter's custom all-reduce, the residual add and post-attention norm, the MoE block (whose runner
all-reduces its output), then the next layer's residual add and input norm. The route (``_moe_half``) takes such a step
whole where its ops serve:

1. ``minimax_m3_attn_ar_norm`` (``attn_ar_norm.serve``): the partial all-reduced, the residual added, normed, MXFP8;
2. the MoE block's partial sum, shared and routed, the routed scale folded in, no all-reduce
   (``minimax_m3.moe_wide``'s ``moe_wide_partial``, which takes the MXFP8 rows for the shared expert);
3. where the next layer takes MXFP8 attention input (vLLM's glue's ``_next_norm``), ``minimax_m3_post_moe_norm`` at
   these rows (its two-rows-a-CTA file): the sum all-reduced, the residual added, the next layer's input norm and
   MXFP8, returned as vLLM's glue returns them (an ``Mxfp8Carry`` the next layer reads); else vLLM's all-reduce.

Where the first op does not serve, nothing is launched and the step is vLLM's. Where the MoE op does not serve on some
rank, the normed rows are vLLM's own and every rank all-reduces as vLLM's MoE runner does: a rank that has its partial
all-reduces it, the others run vLLM's MoE block; the ranks agree on which over the TP group first (one collective at a
call's first step outside a capture, the verdict kept once every rank serves). Where the post-MoE op does not serve,
vLLM's all-reduce. Every decision reads what every rank has alike, so the ranks launch the same collectives.
``AKLR_DISABLE=<an op's contract id>`` hands that op's part back as above."""

from __future__ import annotations

import logging

import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import ranks
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.minimax_m3.attn_ar_norm import api as attn_ar_norm
from aklr.plugins.vllm.models.minimax_m3.post_moe.api import minimax_m3_post_moe_norm
from aklr.plugins.vllm.models.minimax_m3.post_moe.contract import MINIMAX_M3_POST_MOE_NORM

__all__ = ["forget"]

_LOGGER = logging.getLogger(__name__)
_GLUE_ROWS = 256  # vLLM's decode glue takes the steps to here (``AITER_MAX_ROWS``)
_TP = 4
_WHAT = "MiniMax-M3 MoE half past the glue's rows"
_POST_WHAT = "MiniMax-M3 post-MoE norm past the glue's rows"
_POST_ID = MINIMAX_M3_POST_MOE_NORM.contract_id
_SEEN: set[str] = set()
# the post-MoE op's group state by (device, the serving kernel's package), and its agreed verdicts by call key
_GROUPS: dict[tuple[torch.device, str], object | None] = {}
_VERDICTS: dict[tuple, tuple[FallbackReason | None, str | None]] = {}
# the call keys, a layer's among them, whose MoE op every rank served (a decline is agreed anew at the next call)
_MOE_SERVED: set[tuple] = set()


def forget() -> None:
    """Forget what the route agreed and set up in this process: for a model reloaded in the process and for tests,
    never under a running step."""
    ranks.forget(_GROUPS)
    for state in (_SEEN, _VERDICTS, _MOE_SERVED):
        state.clear()


def _once(reason: str) -> None:
    """Log each distinct reason the route hands (a part of) a step back to vLLM, once per process."""
    if reason not in _SEEN:
        _SEEN.add(reason)
        _LOGGER.debug("aklr %s runs vLLM's: %s", _WHAT, reason)


def _moe_wide_partial():
    """``minimax_m3.moe_wide``'s partial-sum entry, or None where that op is not installed."""
    try:
        from aklr.plugins.vllm.models.minimax_m3.moe_wide.api import moe_wide_partial
    except ImportError:
        return None
    return moe_wide_partial


def _moe_served_everywhere(served: bool, key: tuple, cpu_group) -> bool:
    """Whether every rank's MoE op served the call: agreed over ``cpu_group`` (every rank at the same point), kept
    once true for ``key``, which names the layer too. A rank that declines what every rank agreed to serve raises, as
    ``ranks.served`` does: entering the agreement alone would leave it waiting for ranks already past it."""
    if key in _MOE_SERVED:
        if not served:
            raise RuntimeError(
                f"aklr {_WHAT}: this rank's MoE op declines a call every TP rank agreed to serve; the other ranks "
                f"have launched theirs (AKLR_DISABLE=minimax_m3_moe_wide@1.0 runs vLLM's own code)"
            )
        return True
    everywhere = ranks.all_ranks(served, cpu_group)
    if everywhere:
        _MOE_SERVED.add(key)
    return everywhere


def _post_moe(partial: torch.Tensor, residual: torch.Tensor, norm):
    """The post-MoE norm op on the partial, the residual after attention and the next layer's input norm, where every
    rank serves it: (an ``Mxfp8Carry`` of that layer's MXFP8 attention input and residual, that residual); None,
    before launching anything, otherwise."""
    from vllm.distributed import get_tp_group
    from vllm.models.minimax_m3.amd.glue.carry import Mxfp8Carry

    tp, device = get_tp_group(), partial.device
    capturing = torch.cuda.is_current_stream_capturing()
    if capturing and all(d != device for d, _ in _GROUPS):
        _once("the post-MoE op first reached inside a graph capture: the peer memory is set up outside one")
        return None
    args = ranks.aligned(partial, residual, norm.weight)
    kwargs = {"tp_size": tp.world_size, "eps": float(norm.variance_epsilon)}
    key = (device, capturing, *kwargs.values(), *((t.dtype, t.shape, t.stride()) for t in args))
    reason, package = ranks.agreed(minimax_m3_post_moe_norm, args, kwargs, key, tp.cpu_group, _VERDICTS)
    if reason is not None:
        _once(f"the post-MoE op's verdict at {partial.shape[0]} rows: {reason.value}")
        return None
    if attn_ar_norm.peer_group(device, package, _GROUPS, partial.shape[1], _POST_WHAT, _POST_ID) is None:
        _once("the post-MoE op's peer memory could not be set up")
        return None
    x_q, x_scale, residual_out = ranks.served(minimax_m3_post_moe_norm, args, kwargs, _POST_WHAT, _POST_ID)
    return Mxfp8Carry(x_q, x_scale, residual_out, partial.shape[0]), residual_out


@vllm_route(
    "vllm.models.minimax_m3.amd.model.MiniMaxM3DecoderLayer.forward",
    "vllm.models.minimax_m3.amd.glue.runtime.M3Glue.moe_half",
    versions=("0.35.0",),
)
def _moe_half(self, layer, hidden_states, residual):
    """``M3Glue.moe_half`` past the glue's rows: the layer's MoE half from the o_proj partial as the ops, (hidden,
    residual) as the decoder layer returns them. A step vLLM's glue takes, of the glue's rows, of a dense layer, not
    a pure decode step, or not one the attention op takes is vLLM's (its ``moe_half``, then the stock path)."""
    from vllm.distributed import get_tp_group, tensor_model_parallel_all_reduce
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

    rows = hidden_states.shape[0]
    if self.current() is not None:
        return FallbackReason.OUT_OF_CONTRACT  # vLLM's glue takes the step
    if rows <= _GLUE_ROWS or not getattr(layer, "is_moe_layer", False):
        _once("the glue's rows or a dense layer")
        return FallbackReason.OUT_OF_CONTRACT
    moe_wide_partial = _moe_wide_partial()
    if moe_wide_partial is None:
        _once("no MoE op (minimax_m3.moe_wide) installed")
        return FallbackReason.OUT_OF_CONTRACT
    tp = get_tp_group()
    if tp.world_size != _TP:
        _once(f"a TP group of {tp.world_size}")
        return FallbackReason.OUT_OF_CONTRACT
    why = attn_ar_norm.step_out_of_contract()
    if why is None and not self._pure_decode(get_forward_context(), rows):
        why = "a step with a prefill"
    if why is not None:
        _once(why)
        return FallbackReason.OUT_OF_CONTRACT
    fused = attn_ar_norm.serve(hidden_states, residual, layer.post_attention_layernorm)
    if isinstance(fused, FallbackReason):
        return fused  # nothing launched: vLLM's step
    x_q, x_scale, normed, residual_out = fused
    qa = QuantizedActivation(x_q, x_scale, hidden_states.dtype, x_q.shape, kMxfp8Dynamic)
    moe = layer.block_sparse_moe
    partial = moe_wide_partial(moe, normed, shared_prequant=qa)
    served = not isinstance(partial, FallbackReason)
    # the agreement is per layer: a later layer's verdict is its own (what ``moe_wide_partial`` declines is a layer's)
    key = (hidden_states.device, rows, torch.cuda.is_current_stream_capturing(), id(moe))
    if not _moe_served_everywhere(served, key, tp.cpu_group):
        _once("the MoE op did not serve on every rank")
        # every rank all-reduces once, as vLLM's MoE runner does
        if served:
            return tensor_model_parallel_all_reduce(partial), residual_out
        return moe(normed, shared_prequant=qa), residual_out
    nxt = self._next_norm(layer)
    if nxt is not None:
        post = _post_moe(partial, residual_out, nxt)
        if post is not None:
            return post
    return tensor_model_parallel_all_reduce(partial), residual_out
