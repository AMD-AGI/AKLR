# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import torch

from aklr.core.operator import Baseline, Performance
from aklr.plugins.sglang.monokernels.kimi_k3.kda.reference import EPS, LOWER_BOUND

SCORE_WEIGHT = "_aklr_score_weight"  # the attribute of res_proj_weight that holds the read's score weight


class KimiK3KdaBaseline(Baseline):
    """A Kimi-K3 KDA layer's attention on one rank, from the stream entering the layer to o_proj's input, as
    sglang v1.0.0 runs it on gfx950 in a target-verify step of a DSpark chain with the ReplaySSM ring
    (--enable-linear-replayssm-spec) and SGLANG_USE_AITER=1, which sglang's modules read as they load (run
    raises where it is off): the functions its modules call, in their order, on the operator's tensors.

    The read is attn_res_hip, the launch AttnResidual.forward makes of the whole stream. A server's MoE layer
    other than the first is handed that read from the layer before, whose column tail computes it in the
    launch that gathers the stream (gather_tail_attn_res_read): that launch is the group's, and this is the
    same read on this rank alone. On a block's first layer sglang's launch also stores the stream as the
    bank's next row, which this operator leaves to its caller: here it stores none.

    The in-projection is KimiK3DeltaAttention.forward_qkvbfg_fused on the merged weight: one unquantized
    linear, split, then kda_f_b_gemm_hip on its f_a. The convolution and the delta rule are
    kda_chain_verify_gfx950, the one HIP launch KDAAttnBackend._forward_target_verify makes of a chain on
    gfx950, writing the window and the rings. The output norm is FusedRMSNormGated's rms_norm_gated.

    The score weight of the read, which sglang makes once at load, is made once for each projection weight
    and held on it (_score_weight).
    """

    def run(self, **c: Any) -> torch.Tensor:
        # on use: AKLR also loads without sglang
        from sglang.kernels.ops.attention.attn_res_hip import attn_res_hip
        from sglang.kernels.ops.attention.fla.fused_norm_gate import rms_norm_gated
        from sglang.srt.environ import envs
        from sglang.srt.layers.attention.linear.kda_backend_hip import kda_chain_verify_gfx950
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
        from sglang.srt.models.kimi_k3_amd.kimi_k3_hip import kda_f_b_gemm_hip

        if not envs.SGLANG_USE_AITER.get():
            raise RuntimeError(
                "KimiK3KdaBaseline: SGLANG_USE_AITER is off, and sglang's linears are then not a K3 server's;"
                " set SGLANG_USE_AITER=1 before the process starts"
            )
        prefix = c["prefix"]
        heads, d_head = c["a_log"].shape[2], c["fb_weight"].shape[1]
        d_proj = heads * d_head

        # AttnResidual.forward on the whole stream, no read staged: _aggregate_hip with get_cw's product
        x = torch.empty_like(prefix)
        attn_res_hip(
            prefix,
            c["bank"],
            _score_weight(c),
            c["in_norm_weight"],
            x,
            c["n_blocks"],
            EPS,
            EPS,
            addend=None,
            prefix_out=prefix,
        )

        # KimiK3DeltaAttention.forward_qkvbfg_fused: the merged in-projection, then f_b on its f_a
        sizes = [3 * d_proj, d_proj, d_head, heads]
        sizes.append(c["in_proj_weight"].shape[0] - sum(sizes))
        fused = UnquantizedLinearMethod().apply(SimpleNamespace(weight=c["in_proj_weight"]), x, None)
        mixed, gate, f_a, b, _ = torch.split(fused, sizes, dim=-1)
        a = kda_f_b_gemm_hip(f_a, c["fb_weight"])

        # forward_pre_o_proj, then KDAAttnBackend._forward_target_verify of a chain with the ReplaySSM ring
        layer = SimpleNamespace(
            bias=None,
            conv_weights=c["conv_weight"],
            A_log=c["a_log"],
            dt_bias=c["dt_bias"],
            lower_bound=LOWER_BOUND,
            num_q_heads=heads,
            num_v_heads=heads,
            head_k_dim=d_head,
            head_v_dim=d_head,
        )
        out = kda_chain_verify_gfx950(
            layer,
            mixed_qkv=mixed,
            a=a.unflatten(-1, (-1, d_head)).unsqueeze(0),
            b=b.unsqueeze(0),
            draft_token_num=c["conv_window"].shape[1],
            conv_states=c["conv_state"],
            conv_state_indices=c["cache_indices"],
            ssm_states=c["ssm_state"],
            intermediate_state_cache=None,
            intermediate_conv_window_cache=c["conv_window"],
            intermediate_state_indices=c["window_indices"],
            retrieve_next_token=None,
            retrieve_next_sibling=None,
            retrieve_parent_token=None,
            ring_kwargs={
                "cache_ring": True,
                "replayssm_rawv": c["ring_v"],
                "replayssm_rawk": c["ring_k"],
                "replayssm_g": c["ring_g"],
                "replayssm_beta": c["ring_beta"],
            },
        )
        if out is None:
            raise RuntimeError("sglang's kda_chain_verify_gfx950 does not take this step")

        # the output norm where no kernel took the gate: FusedRMSNormGated.forward
        core = rms_norm_gated(
            out, gate.unflatten(-1, (-1, d_head)), c["o_norm_weight"], None, "sigmoid", eps=EPS
        )
        return core.squeeze(0).flatten(-2)

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As Baseline's, the score weight made before the inputs are copied: each copy then holds its own."""
        _score_weight(inputs)
        return super().profile(fn, inputs)


def _score_weight(c: dict[str, Any]) -> torch.Tensor:
    """The read's score weight, get_cw's product: made at the first call on a projection weight, then held."""
    held = getattr(c["res_proj_weight"], SCORE_WEIGHT, None)
    if held is None:
        held = (c["res_norm_weight"].float() * c["res_proj_weight"].squeeze().float()).contiguous()
        setattr(c["res_proj_weight"], SCORE_WEIGHT, held)
    return held
