# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM 0.35.0 runs for the stretch today: KimiK3DeltaAttention._forward's speculative-only branch when its
AITER spec decode is off, its calls on the op's tensors (causal_conv1d_update, fused_recurrent_kda into the output,
the output's FusedRMSNormGated copied back over it)."""

import torch

from aklr.core.contract.baseline import OpBaseline
from aklr.plugins.vllm.models.kimi_k3.kda_pre.reference import state_views

__all__ = ["KimiK3KdaSpecFusedBaseline"]

# FusedRMSNormGated modules by (device, dtype, eps): made once, outside any capture, their weight the call's
_NORMS: dict = {}
# the windows' query_start_loc by (device, rows, window): vLLM's step metadata, built before _forward, so made once
# outside any capture and not timed
_STARTS: dict = {}


def _norm(head_dim, norm_weight, eps):
    from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated

    key = (norm_weight.device, norm_weight.dtype, head_dim, eps)
    module = _NORMS.get(key)
    if module is None:
        from vllm.config import VllmConfig, set_current_vllm_config

        # a CustomOp: made under a vLLM config, as vLLM makes it inside the model
        with set_current_vllm_config(VllmConfig()):
            module = _NORMS[key] = FusedRMSNormGated(
                head_dim, eps=eps, activation="sigmoid", device=norm_weight.device, dtype=norm_weight.dtype
            )
    # the call's weight, no copy
    module.weight = torch.nn.Parameter(norm_weight, requires_grad=False)
    return module


def _starts(n_tokens, window, device):
    key = (device, n_tokens, window)
    if key not in _STARTS:
        _STARTS[key] = torch.arange(0, n_tokens + 1, window, dtype=torch.int32, device=device)
    return _STARTS[key]


class KimiK3KdaSpecFusedBaseline(OpBaseline):
    # the framework's own code for the stretch, not a reimplementation: opcheck and the forge driver check a
    # candidate against it by the contract's bounds (validate checks against the reference alone)
    framework_call = True

    def baseline(
        self,
        *,
        mixed_qkv,
        conv_weight,
        states,
        raw_g,
        raw_beta,
        a_log,
        g_bias,
        out_gate,
        norm_weight,
        state_indices,
        num_accepted_tokens,
        storage="row_major",
        lower_bound=-5.0,
        norm_eps=1e-5,
        out=None,
    ):
        """vLLM's own calls for the speculative-only branch of KimiK3DeltaAttention._forward, with the arguments it
        passes them, nothing reimplemented: the convolution over the windows into a fresh buffer, the recurrence
        from each window's accepted state into the output, then the gated norm copied back over it
        (``core_attn_out.copy_(self.o_norm(core_attn_out, g2))``), the states written in place in vLLM's two views
        of their pool (``state_views``). It is timed inside a CUDA graph: capturable."""
        try:
            from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
            from vllm.models.kimi_k3.amd.ops.third_party.kda import fused_recurrent_kda
        except ImportError as e:
            raise NotImplementedError(
                "baseline unavailable: vllm not importable here (the route's vllm 0.35.0): " + repr(e)
            ) from e
        n_tokens, heads, dim = raw_g.shape
        conv_state, state_cache = state_views(states, heads)
        n_seqs = num_accepted_tokens.shape[0]
        window = n_tokens // n_seqs
        proj = heads * dim
        indices = state_indices.view(n_seqs, window)
        cu_seqlens = _starts(n_tokens, window, raw_g.device)
        conv_out = torch.empty_like(mixed_qkv)
        mixed = causal_conv1d_update(
            mixed_qkv,
            conv_state.transpose(-1, -2),
            conv_weight,
            None,
            activation="silu",
            conv_state_indices=indices[:, 0],
            num_accepted_tokens=num_accepted_tokens,
            query_start_loc=cu_seqlens,
            max_query_len=window,
            validate_data=False,
            out=conv_out,
        )
        q, k, v = (x.view(1, n_tokens, heads, dim) for x in mixed.split(proj, dim=-1))
        core, _ = fused_recurrent_kda(
            q=q,
            k=k,
            v=v,
            raw_g=raw_g.unsqueeze(0),
            raw_beta=raw_beta.unsqueeze(0),
            A_log=a_log,
            dt_bias=g_bias.view(-1),
            lower_bound=lower_bound,
            initial_state=state_cache.view(-1, heads, dim, dim),
            cu_seqlens=cu_seqlens,
            ssm_state_indices=indices,
            num_accepted_tokens=num_accepted_tokens,
            uniform_sequence_length=window,
            out=None if out is None else out.view(1, n_tokens, heads, dim),
        )
        core.copy_(_norm(dim, norm_weight, norm_eps)(core, out_gate))
        return {"out": core.view(n_tokens, heads, dim)}
