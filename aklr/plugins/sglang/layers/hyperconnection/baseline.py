# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang runs on ROCm: ``GatedResidual.mix`` given the normalized streams, and
``GatedResidual.combine`` followed by the next sublayer's ``GroupedGemmaRMSNorm`` (sglang's
fused write-back-and-norm is CUDA-only). Both run sglang's own module code on these weights.

Across a sublayer boundary the two are split differently (the down projection moves to the write-back); sglang runs
the mix's projections inside one compiled function, so those halves run its operations eagerly. Likewise for a prefill
chunk the injection logits move from the write-back to the mix: the mix runs sglang's mix and then the projection
sglang's combine makes, and the write-back runs the rest of sglang's combine eagerly, then the grouped norm."""

import functools

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = [
    "HcCombineNormBaseline",
    "HcCombineNormDownBaseline",
    "HcCombineNormLogitsBaseline",
    "HcMixBaseline",
    "HcMixInjectBaseline",
    "HcMixUpBaseline",
]


@functools.cache
def _module(hc_count, hidden_size, lowrank, eps):
    """A GatedResidual of sglang's, whose parameters each call rebinds to its arguments."""
    from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig

    config = HyperConnectionConfig(
        hc_count=hc_count,
        hidden_size=hidden_size,
        params_dtype=torch.bfloat16,
        hc_lowrank=lowrank,
        rms_norm_eps=eps,
        hc_per_branch_norm=True,
    )
    with torch.device("meta"):
        return GatedResidual(config, use_mix=True, use_combine=True)


def _bind(linear, weight):
    linear.weight = torch.nn.Parameter(weight, requires_grad=False)


class HcMixBaseline(OpBaseline):
    def baseline(self, *, x, w_down, w_up, hc_count=4, out=None):
        """sglang's mix, the normalized streams passed in (its norm is not run)."""
        module = _module(hc_count, x.shape[1] // hc_count, w_down.shape[0], 1e-6)
        _bind(module.input_mix_weight_down, w_down)
        _bind(module.input_mix_weight_up, w_up)
        mixed, _ = module.mix(x, normalized_input=x)
        return {"out": mixed}


class HcCombineNormBaseline(OpBaseline):
    def baseline(
        self, *, residual, block_output, x_normed, w_inject, norm_weight, eps=1e-6, hc_count=4,
        residual_out=None, normed_out=None,
    ):  # fmt: skip
        """sglang's combine, then the next sublayer's grouped Gemma RMSNorm of its result."""
        hidden_size = residual.shape[1] // hc_count
        module = _module(hc_count, hidden_size, 32, float(eps))
        _bind(module.block_inject_weight, w_inject)
        module.hc_norm.weight = torch.nn.Parameter(norm_weight, requires_grad=False)
        module.hc_norm.variance_epsilon = float(eps)
        combined = module.combine(block_output, (residual, x_normed, None))
        normed = module.hc_norm(combined)
        return {"residual_out": combined, "normed_out": normed}


class HcCombineNormDownBaseline(OpBaseline):
    def baseline(
        self, *, residual, block_output, x_normed, w_inject, norm_weight, w_down, eps=1e-6, hc_count=4,
        residual_out=None, normed_out=None, t_out=None,
    ):  # fmt: skip
        """sglang's combine and grouped norm, then the down half of its mix's operations."""
        outs = HcCombineNormBaseline().baseline(
            residual=residual,
            block_output=block_output,
            x_normed=x_normed,
            w_inject=w_inject,
            norm_weight=norm_weight,
            eps=eps,
            hc_count=hc_count,
        )
        t = torch.nn.functional.silu(torch.nn.functional.linear(outs["normed_out"], w_down) / hc_count)
        return {**outs, "t_out": t}


class HcMixUpBaseline(OpBaseline):
    def baseline(self, *, x, t, w_up, hc_count=4, out=None):
        """The up half of sglang's mix operations, given their down half's activation."""
        gate = torch.sigmoid(torch.nn.functional.linear(t, w_up)).unflatten(-1, (hc_count, -1))
        return {"out": (gate * x.unflatten(-1, (hc_count, -1))).mean(dim=-2)}


class HcMixInjectBaseline(OpBaseline):
    def baseline(self, *, x, w_down, w_inject, w_up, hc_count=4, out=None, inject_logits=None):
        """sglang's mix, then the injection projection its combine makes of the same streams."""
        mixed = HcMixBaseline().baseline(x=x, w_down=w_down, w_up=w_up, hc_count=hc_count)["out"]
        logits = torch.nn.functional.linear(x, w_inject).float() / hc_count
        return {"out": mixed, "inject_logits": logits}


class HcCombineNormLogitsBaseline(OpBaseline):
    def baseline(
        self, *, residual, block_output, inject_logits, norm_weight, eps=1e-6, hc_count=4, residual_out=None,
        normed_out=None,
    ):  # fmt: skip
        """The rest of sglang's combine given its gate's logits, then the next sublayer's grouped Gemma RMSNorm."""
        module = _module(hc_count, residual.shape[1] // hc_count, 32, float(eps))
        module.hc_norm.weight = torch.nn.Parameter(norm_weight, requires_grad=False)
        module.hc_norm.variance_epsilon = float(eps)
        gate = (2 * torch.sigmoid(inject_logits)).to(residual.dtype)
        combined = (
            residual.unflatten(-1, (hc_count, -1)) + block_output.unsqueeze(-2) * gate.unsqueeze(-1)
        ).flatten(-2)
        return {"residual_out": combined, "normed_out": module.hc_norm(combined)}
