# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's attention boundary and router from their math, and the check of a kernel's outputs."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["ErgoBoundaryRouterReference", "quantize_mxfp8"]

# a row whose 8th and 9th choices lie closer than this may pick either: the kernel's logits are
# float32 sums in its own order of an ffn_input that may sit a bf16 step from the reference's
_MARGIN = 2e-4
# the winners' weights, by expert: the same logit error through the sigmoid and the renormalization
_WEIGHT_RTOL = 2e-4


def quantize_mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """bf16 [M, K] -> e4m3 codes [M, K] and e8m0 scales [M, K / 32], both uint8: amd_kernels'
    ``quantize_mxfp8`` (the exponent of ceil_pow2(amax / 448), at least 1)."""
    m, k = x.shape
    blocks = x.float().reshape(m, k // 32, 32)
    u = (blocks.abs().amax(-1) * (1.0 / 448.0)).view(torch.int32)
    e = (u >> 23) & 255
    e = torch.where(((u & 0x7FFFFF) != 0) & (e < 255), e + 1, e).clamp_min(1)
    codes = (blocks * torch.exp2(127.0 - e.float()).unsqueeze(-1)).clamp(-448.0, 448.0).reshape(m, k)
    return codes.to(torch.float8_e4m3fn).view(torch.uint8), e.to(torch.uint8)


def _rms_normed(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight.double()


class ErgoBoundaryRouterReference(OpReference):
    def reference(
        self,
        *,
        branch,
        residual,
        post_weight,
        branch_coef,
        residual_coef,
        next_weight,
        gate_weight,
        router_bias,
        is_padding,
        eps=1e-12,
        routed_scaling_factor=2.8284271247461903,
        topk_ids=None,
        **_,
    ):
        """The outputs in float64 rounded to their dtypes, and each row's margin: the gap between its
        8th and 9th largest choice, which the check reads."""
        normed = _rms_normed(branch.double(), post_weight, eps)
        residual_out = branch_coef.double() * normed + residual_coef.double() * residual.double()
        ffn_input = _rms_normed(residual_out, next_weight, eps).to(torch.bfloat16)
        codes, scales = quantize_mxfp8(ffn_input)
        logits = (ffn_input.double() @ gate_weight.double().t()).float()
        scores = torch.sigmoid(logits)
        choice = scores + router_bias
        n_experts, topk = choice.shape[1], 8 if topk_ids is None else topk_ids.shape[1]
        # order-preserving non-negative integer keys; equal choices go to the lower expert
        bits = choice.view(torch.int32).long()
        key = (bits ^ ((bits >> 31) & 0x7FFFFFFF)) + 2**31
        ids = torch.topk(
            key * n_experts + (n_experts - 1 - torch.arange(n_experts, device=key.device)), topk, dim=-1
        )[1]
        picked = scores.gather(1, ids)
        total = picked[:, 0].clone()
        for k in range(1, topk):
            total = total + picked[:, k]
        weights = picked / total[:, None] * torch.tensor(routed_scaling_factor, dtype=torch.float32)
        top = torch.topk(choice, topk + 1, dim=-1)[0]
        ids = ids.to(torch.int32).masked_fill(is_padding[:, None], -1)
        return {
            "residual_out": residual_out.float(),
            "ffn_input": ffn_input,
            "codes": codes,
            "scales": scales,
            "topk_weights": weights,
            "topk_ids": ids,
            "margin": top[:, topk - 1] - top[:, topk],
        }

    def check(self, outputs, expected, schema):
        """residual_out and ffn_input within their bounds; codes and scales the MXFP8 of the kernel's
        own ffn_input, bit for bit; on rows not padding, the same set of experts wherever the 8th and
        9th choices are apart, and each winner's weight within _WEIGHT_RTOL of the reference's; on
        padding rows, every id -1."""
        failures = {}
        for name in ("residual_out", "ffn_input"):
            is_passed, detail = (
                schema.tensors()[name].error_bounds[0][1].compare(outputs[name], expected[name])
            )
            if not is_passed:
                failures[name] = detail
        codes, scales = quantize_mxfp8(outputs["ffn_input"])
        for name, want in (("codes", codes), ("scales", scales)):
            wrong = int((outputs[name] != want).sum())
            if wrong:
                failures[name] = f"{wrong} of {want.numel()} differ from the MXFP8 of the kernel's ffn_input"
        ids, want_ids = outputs["topk_ids"].long(), expected["topk_ids"].long()
        padding = (want_ids == -1).all(dim=1)
        if not bool((ids[padding] == -1).all()):
            failures["topk_ids"] = f"{int((ids[padding] != -1).any(dim=1).sum())} padding rows have an expert"
            return failures
        live = ~padding
        got, want = ids[live].sort(dim=1)[0], want_ids[live].sort(dim=1)[0]
        apart = expected["margin"][live] > _MARGIN
        differ = (got != want).any(dim=1)
        if bool((differ & apart).any()):
            failures["topk_ids"] = (
                f"{int((differ & apart).sum())} of {int(apart.sum())} rows with apart choices pick other experts"
            )
            return failures
        # the winners' weights by expert, on the rows whose experts agree
        same = ~differ
        order, want_order = ids[live][same].argsort(dim=1), want_ids[live][same].argsort(dim=1)
        w = outputs["topk_weights"][live][same].gather(1, order)
        want_w = expected["topk_weights"][live][same].gather(1, want_order)
        bad = int((~torch.isclose(w, want_w, rtol=_WEIGHT_RTOL, atol=0.0)).sum())
        if bad:
            failures["topk_weights"] = f"{bad} of {want_w.numel()} winners' weights past rtol {_WEIGHT_RTOL}"
        return failures
