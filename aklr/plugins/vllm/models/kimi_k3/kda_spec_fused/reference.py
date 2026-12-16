# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
#
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# Adapted from Inferact/amd-kernels (https://github.com/Inferact/amd-kernels) at tag v20261203.00+f439e0c:
# amd_kernels/attention/kda_decode_fb_gate_spec_h12_d128/reference.py
# Modified by Advanced Micro Devices, Inc. for the AKLR project: without the f_b gate GEMM (the op takes its output,
# raw_g), the two states as the rows of vLLM's pool (the convolution state positions by channel), the slots of a
# window flat, any head count, the outputs returned instead of written, and each state checked in its own type.
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of AKLR (see LICENSE).
"""kimi_k3_kda_spec_fused from its arithmetic, token by token in float32: the causal convolution of width 4 with
SiLU (q, k and v not rounded), q and k L2-normalized (q scaled by head_dim ** -0.5), the gate exp(lower_bound *
sigmoid(exp(a_log) * (raw_g + g_bias))) and beta = sigmoid(raw_beta), the delta rule from the start slot's state,
and the output's RMSNorm times norm_weight and sigmoid(out_gate), rounded to bf16 once.

The two states are read and written in the one tensor the op takes them in, the rows of vLLM's pool
(``state_views``), and checked each in its own type: the convolution state word for word, the recurrent states by
the contract's bound, those of the slots no token writes (``written_slots``) word for word."""

import torch

from aklr.core.contract.reference import OpReference
from aklr.core.contract.semantics import ToleranceBound
from aklr.plugins.vllm.models.kimi_k3.kda_pre.reference import state_views

__all__ = ["L2_NORM_EPS", "KimiK3KdaSpecFusedReference"]

L2_NORM_EPS = 1e-6
WIDTH = 4
# the convolution state's rows are copied, never computed
_EXACT = ToleranceBound(absolute_tolerance=0.0, relative_tolerance=0.0)
_STATES = ("the convolution state", "the recurrent states")


class KimiK3KdaSpecFusedReference(OpReference):
    def reference(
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
        lower_bound=-5.0,
        norm_eps=1e-5,
        **_,
    ):
        """The output and the states after the step, each in the dtype the contract declares, and the slots whose
        recurrent states the step writes (every token's); the call's tensors are not written."""
        n_tokens, heads, dim = raw_g.shape
        conv_state, state_cache = state_views(states, heads)
        n_seqs = num_accepted_tokens.shape[0]
        window = n_tokens // n_seqs
        proj = heads * dim
        x = mixed_qkv.float()
        taps = conv_weight.float()  # [conv_dim, WIDTH]
        gate = torch.exp(
            lower_bound * torch.sigmoid(a_log.float().exp()[None, :, None] * (raw_g.float() + g_bias.float()))
        )
        beta = torch.sigmoid(raw_beta.float())
        out_g = torch.sigmoid(out_gate.float())
        weight = norm_weight.float()
        scale = dim**-0.5
        conv = conv_state.clone()
        cache = state_cache.float().clone()
        recurrent = cache.view(-1, heads, dim, dim)
        out = torch.zeros((n_tokens, heads, dim), dtype=torch.float32, device=raw_g.device)
        indices = state_indices.view(n_seqs, window).tolist()
        accepted = num_accepted_tokens.tolist()
        for n in range(n_seqs):
            seed = int(accepted[n]) - 1
            start = int(indices[n][seed])
            cslot = int(indices[n][0])
            history = conv[cslot, seed : seed + WIDTH - 1].float().clone()  # [3, conv_dim]
            keep = conv[cslot, seed + 1 : seed + WIDTH - 1].clone()
            state = recurrent[start].clone()
            for t in range(window):
                row = n * window + t
                window_rows = torch.cat([history, x[row][None]], 0)  # [WIDTH, conv_dim]
                acc = (window_rows * taps.t()).sum(0)
                y = acc * torch.sigmoid(acc)
                conv[cslot, WIDTH - 2 + t] = mixed_qkv[row]
                history = torch.cat([history[1:], x[row][None]], 0)
                q, k, v = (y[i * proj : (i + 1) * proj].view(heads, dim) for i in range(3))
                q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + L2_NORM_EPS) * scale
                k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + L2_NORM_EPS)
                state = state * gate[row][:, None, :]
                delta = (v - (state * k[:, None, :]).sum(-1)) * beta[row][:, None]
                state = state + delta[:, :, None] * k[:, None, :]
                o = (state * q[:, None, :]).sum(-1)
                o = o * torch.rsqrt((o * o).mean(-1, keepdim=True) + norm_eps)
                out[row] = o * weight * out_g[row]
                recurrent[int(indices[n][t])] = state
            conv[cslot, 0 : WIDTH - 2] = keep
        left = states.clone(memory_format=torch.contiguous_format)
        for view, written in zip(state_views(left, heads), (conv, cache)):
            view.copy_(written)
        written = torch.zeros(states.shape[0], dtype=torch.bool, device=states.device)
        written[state_indices.long()] = True
        return {"out": out.to(raw_g.dtype), "states": left, "written_slots": written}

    def check(self, outputs, expected, schema):
        """The outputs under their bounds; of ``states`` each state in its own type (``state_views``): the
        convolution state word for word, the recurrent states by the contract's bound and, in the slots no token
        writes (``written_slots``), word for word as they were."""
        failures = {}
        heads = expected["out"].shape[1]
        for name, spec in schema.tensors().items():
            if not spec.error_bounds:
                continue
            bound = spec.error_bounds[0][1]
            if name != "states":
                is_passed, why = bound.compare(outputs[name], expected[name])
                if not is_passed:
                    failures[name] = why
                continue
            pairs = zip(
                state_views(outputs[name], heads), state_views(expected[name], heads), (_EXACT, bound)
            )
            for what, (actual, wanted, held) in zip(_STATES, pairs):
                is_passed, why = held.compare(actual, wanted)
                if is_passed and held is bound:
                    kept = ~expected["written_slots"]
                    changed = int((actual[kept].view(torch.int32) != wanted[kept].view(torch.int32)).sum())
                    is_passed = not changed
                    why = f"{changed} values of the {int(kept.sum())} slots no token writes changed"
                if not is_passed:
                    failures.setdefault(name, f"{what}: {why}")
        return failures
