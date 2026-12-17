# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's decode MoE half on vLLM 0.35 (``DecodeGlue.run``, ``models/minimax_m3/amd/glue/decode.py``), its
glue launch and its post-MoE call each an AKLR op where that op serves: the launch as ``minimax_m3_glue_front`` at
the widths the glue's setup route claimed for it (``glue_front._setup``; vLLM's launch elsewhere), the post-MoE
all-reduce with the next layer's input norm (``DecodeGlue._post_moe``) as ``minimax_m3_post_moe_norm`` at the widths
claimed for it. The shared expert and the routed experts run as vLLM runs them (``shared_decode``, then
``AiterMoe.run_sorted`` on the glue's sort, added).

The route sits on ``DecodeGlue.run``: ``_post_moe`` only calls aiter's fused op or vLLM's all-reduce, which a route
may not replace (``aklr/plugins/vllm/hook.py``). Cost of the placement: the route repeats ``DecodeGlue.run``'s steps
(the shared expert on the side stream with its fork and join events, the routed experts, the add), about 30 lines of
vLLM 0.35.0's code, and calls the glue's private methods (``launch``, ``_post_moe``). A vLLM release that changes
``DecodeGlue.run`` needs this route changed with it (it is declared for 0.35.0 alone), and only a served run (its
``[aklr op]`` lines) checks the private calls. At a width neither op serves, the route is vLLM's code as it stands.
This module imports ``glue_front`` at its top: the two packages ship together."""

from __future__ import annotations

import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.minimax_m3.glue_front import api as glue_front

__all__ = []  # the route alone (``hook.routes()`` registers it on import)


@vllm_route(
    "vllm.models.minimax_m3.amd.glue.runtime.M3Glue.moe_half",
    "vllm.models.minimax_m3.amd.glue.decode.DecodeGlue.run",
    versions=("0.35.0",),
)
def _decode_moe_half(self, layer, part, residual, sw, aiter_moe, md, q_dtype_a, nxt_norm=None):
    """``DecodeGlue.run`` with its launch and its post-MoE call each an op where that op serves: (all-reduced MoE
    output, residual after attention), or with ``nxt_norm`` what vLLM's post-MoE call returns. Where the shared expert
    runs inside aiter's MoE launches (``sw.fused1``), vLLM's own run: nothing has been launched by then."""
    if sw.fused1 is not None:
        return FallbackReason.OUT_OF_CONTRACT
    from vllm.models.minimax_m3.amd.glue.decode import SIDE_STREAM_MAX_ROWS
    from vllm.models.minimax_m3.amd.glue.shared import shared_decode
    from vllm.utils.torch_utils import current_stream

    # vLLM 0.35.0's DecodeGlue.run from here: its launch and its post-MoE call replaced where their ops serve
    b = glue_front.front(self, layer, part, residual)
    if b is None:  # the front op launched nothing: vLLM's launch
        b = self.launch(layer, part, residual)
    mlp = layer.block_sparse_moe.shared_experts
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
    out = routed + sh
    # the post-MoE norm reads b's residual and width alone, which vLLM's launch writes as the front op does
    post = glue_front.post_moe(self, out, b, nxt_norm)
    if post is None:  # it launched nothing: vLLM's post-MoE call
        post = self._post_moe(out, b, nxt_norm)
    return post
