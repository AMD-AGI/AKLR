# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's decode MoE half on vLLM 0.35 (``DecodeGlue.run``, ``models/minimax_m3/amd/glue/decode.py``), its
glue launch, its experts and its post-MoE call each an AKLR op where that op serves: the launch as
``minimax_m3_glue_front`` at the widths the glue's setup route claimed for it (``glue_front._setup``; vLLM's launch
elsewhere), the post-MoE all-reduce with the next layer's input norm (``DecodeGlue._post_moe``) as
``minimax_m3_post_moe_norm`` at the widths claimed for it. The experts between them:

- ``minimax_m3_routed_shared_moe`` where it serves and takes the call (``_experts_declined``,
  ``_shared_declined``): the shared expert, the routed experts on the glue's sort and their add in the op's two
  launches, as vLLM's fused path (``sw.fused1``) runs them when its aiter takes a dense shared expert there. No side
  stream then, at any width: the op's time is validate's.
- else vLLM's own, as it stands: the shared expert (on the side stream at its rows), ``AiterMoe.run_sorted``, then
  ``routed + sh``.

The op's route is not ``AiterMoe.run_sorted``: that one only calls aiter's ``fused_moe_2stages``, which a route may
not replace; the op takes vLLM's own add and its shared expert into its launches, the rule's exception.

The route sits on ``DecodeGlue.run``: ``_post_moe`` only calls aiter's fused op or vLLM's all-reduce, which a route
may not replace (``aklr/plugins/vllm/hook.py``). Cost of the placement: the route repeats ``DecodeGlue.run``'s steps
(the shared expert on the side stream with its fork and join events, the routed experts, the add), about 30 lines of
vLLM 0.35.0's code, and calls the glue's private methods (``launch``, ``_post_moe``). A vLLM release that changes
``DecodeGlue.run`` needs this route changed with it (it is declared for 0.35.0 alone), and only a served run (its
``[aklr op]`` lines) checks the private calls. At a width none of the ops serves, the route is vLLM's code as it
stands. This module imports ``glue_front`` at its top: the two packages ship together."""

from __future__ import annotations

import logging

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.minimax_m3.glue_front import api as glue_front
from aklr.plugins.vllm.models.minimax_m3.moe_half.contract import MINIMAX_M3_ROUTED_SHARED_MOE

# and the route (``hook.routes()`` registers it on import)
__all__ = ["minimax_m3_routed_shared_moe"]

_LOGGER = logging.getLogger(__name__)
# the rows the op takes: bf16 activations below 256 rows (aiter's a16w4 MoE)
MIN_ROWS = 1
MAX_ROWS = 255
_SWIGLU_LIMIT = 7.0


@api(MINIMAX_M3_ROUTED_SHARED_MOE)
def minimax_m3_routed_shared_moe(
    hidden_states,
    x_q,
    x_scale,
    w1,
    w2,
    topk_weights,
    topk_ids,
    sorted_ids,
    sorted_weights,
    sorted_expert_ids,
    num_valid_ids,
    moe_buf,
    w1_scale,
    w2_scale,
    shared_w1,
    shared_w1_scale,
    shared_w2,
    shared_w2_scale,
    swiglu_limit,
    out=None,
): ...


def _experts_declined(aiter_moe, q_dtype_a, rows: int) -> str | None:
    """Why the op does not take this call's routed experts (vLLM's routed call and add run then), decided on what
    vLLM's routed call is handed."""
    from aiter import ActivationType

    if q_dtype_a != torch.bfloat16:
        return f"activations quantized to {q_dtype_a}"
    if not MIN_ROWS <= rows <= MAX_ROWS:
        return f"{rows} rows"
    if aiter_moe.activation != ActivationType.Swiglu or aiter_moe.hidden_pad or aiter_moe.intermediate_pad:
        return "not aiter's unpadded clamped SwiGLU"
    if aiter_moe.swiglu_limit != _SWIGLU_LIMIT:
        return f"swiglu_limit {aiter_moe.swiglu_limit}"
    if not (getattr(aiter_moe.w1, "is_shuffled", False) and getattr(aiter_moe.w2, "is_shuffled", False)):
        return "weights not preshuffled"
    return None


def _scales(scale: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """A block scale as [experts, rows, blocks], the contract's (the stock path may hand it flattened)."""
    return scale if scale.dim() == 3 else scale.view(weight.shape[0], weight.shape[1], -1)


def _shared_declined(mlp) -> str | None:
    """Why the op does not take this layer's shared expert (vLLM's runs it then): its SwiGLU is not the routed
    experts' (vLLM's ``fused_shared_supported`` asks the same of its fused path)."""
    from vllm.models.minimax_m3.amd.glue.shared import swiglu_params

    params = swiglu_params(mlp)
    return None if params == (1.702, 1.0, _SWIGLU_LIMIT) else f"shared SwiGLU (alpha, beta, limit) {params}"


def _routed_shared(b, aiter_moe, q_dtype_a, sw, mlp):
    """The shared expert, the routed experts and their add as the op, where it takes and serves the call; else None,
    nothing launched. The op is handed the rows, the glue's MXFP8 copy of them, vLLM's routed call's weights, the
    glue's own sort and zeroed moe_buf, and vLLM's decode copies of the shared weights (shuffled codes, row-major
    scales), as dtype views."""
    why = _experts_declined(aiter_moe, q_dtype_a, b.xn.shape[0]) or _shared_declined(mlp)
    if why is not None:
        _LOGGER.debug("minimax_m3_routed_shared_moe declines: %s", why)
        return None
    e4m3, e8m0 = torch.float8_e4m3fn, torch.float8_e8m0fnu
    args = (
        b.xn,
        b.xq,
        b.xsc.view(e8m0),
        aiter_moe.w1,
        aiter_moe.w2,
        b.w,
        b.ids,
        b.sids,
        b.sw,
        b.seids,
        b.nv,
        b.moe_buf,
        _scales(aiter_moe.w1_scale, aiter_moe.w1),
        _scales(aiter_moe.w2_scale, aiter_moe.w2),
        sw.gu.view(e4m3),
        sw.gu_s.view(e8m0),
        sw.dn.view(e4m3),
        sw.dn_s.view(e8m0),
        _SWIGLU_LIMIT,
    )
    if isinstance(minimax_m3_routed_shared_moe.serving(*args), FallbackReason):
        return None
    out = minimax_m3_routed_shared_moe(*args)
    return None if isinstance(out, FallbackReason) else out


def _shared_then_routed(self, b, sw, mlp, aiter_moe, md, q_dtype_a):
    """vLLM 0.35.0's DecodeGlue.run between its launch and its post-MoE call, as it stands: the shared expert (on the
    side stream at its rows), vLLM's routed call, then the add."""
    from vllm.models.minimax_m3.amd.glue.decode import SIDE_STREAM_MAX_ROWS
    from vllm.models.minimax_m3.amd.glue.shared import shared_decode
    from vllm.utils.torch_utils import current_stream

    side = self.stream is not None and b.s <= SIDE_STREAM_MAX_ROWS
    if side:
        main = current_stream()
        self.ev_fork.record(main)
        with torch.cuda.stream(self.stream):
            self.ev_fork.wait(self.stream)
            sh = shared_decode(sw, mlp, b.xq, b.xsc)
            self.ev_join.record(self.stream)
    else:
        sh = shared_decode(sw, mlp, b.xq, b.xsc)
    # the routed scale is in the glue's top-k weights: no output scaling
    routed = aiter_moe.run_sorted(
        md, q_dtype_a, b.xn, (b.sids, b.sw, b.seids, b.nv, b.moe_buf, None, None), b.ids, b.w
    )
    if side:
        self.ev_join.wait(main)
    return routed + sh


@vllm_route(
    "vllm.models.minimax_m3.amd.glue.runtime.M3Glue.moe_half",
    "vllm.models.minimax_m3.amd.glue.decode.DecodeGlue.run",
    versions=("0.35.0", "0.36.0"),
)
def _decode_moe_half(self, layer, part, residual, sw, aiter_moe, md, q_dtype_a, nxt_norm=None):
    """``DecodeGlue.run`` with its launch, its experts and its post-MoE call each an op where that op serves:
    (all-reduced MoE output, residual after attention), or with ``nxt_norm`` what vLLM's post-MoE call returns.
    Where the shared expert runs inside aiter's MoE launches (``sw.fused1``), vLLM's own run: nothing has been
    launched by then."""
    if sw.fused1 is not None:
        return FallbackReason.OUT_OF_CONTRACT
    # vLLM 0.35.0's DecodeGlue.run from here: its launch, its experts and its post-MoE call replaced where their
    # ops serve
    b = glue_front.front(self, layer, part, residual)
    if b is None:  # the front op launched nothing: vLLM's launch
        b = self.launch(layer, part, residual)
    mlp = layer.block_sparse_moe.shared_experts
    out = _routed_shared(b, aiter_moe, q_dtype_a, sw, mlp)
    if out is None:  # the op launched nothing: vLLM's shared expert, routed call and add
        out = _shared_then_routed(self, b, sw, mlp, aiter_moe, md, q_dtype_a)
    # the post-MoE norm reads b's residual and width alone, which vLLM's launch writes as the front op does
    post = glue_front.post_moe(self, out, b, nxt_norm)
    if post is None:  # it launched nothing: vLLM's post-MoE call
        post = self._post_moe(out, b, nxt_norm)
    return post
