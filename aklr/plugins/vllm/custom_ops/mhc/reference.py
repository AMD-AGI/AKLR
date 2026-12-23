# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Correctness, Reference
from aklr.core.operator.criteria import ToleranceCriterion

# vLLM 0.35 tests/kernels/mhc/test_mhc_kernels.py. Post uses the equivalent
# TileLang test. Apply the fused AITER bound also when RMSNorm is omitted.
_MHC = ToleranceCriterion(atol=0.05, rtol=0.01)
_DELAYED = ToleranceCriterion(atol=0.02, rtol=0.008)
_GATE = ToleranceCriterion(atol=5e-4, rtol=1e-3)


class HCHeadReference(Reference):
    """Compute gate logits and the weighted stream reduction in float32."""

    criteria = {"out": {torch.bfloat16: _MHC}}

    def run(
        self,
        hidden_states: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        rms_norm_eps: float,
        hc_eps: float,
    ) -> torch.Tensor:
        residual = hidden_states.float()
        flat = residual.flatten(1)
        inv_rms = torch.rsqrt(flat.square().mean(dim=1, keepdim=True) + rms_norm_eps)
        logits = torch.nn.functional.linear(flat * inv_rms, hc_fn)
        gates = torch.sigmoid(logits * hc_scale + hc_base) + hc_eps
        return (gates.unsqueeze(-1) * residual).sum(dim=1).to(hidden_states.dtype)


class MHCPostReference(Reference):
    """Apply each input-to-output stream coefficient in float32 before rounding once."""

    criteria = {"out": {torch.bfloat16: _MHC}}

    def run(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post_layer_mix: torch.Tensor,
        comb_res_mix: torch.Tensor,
    ) -> torch.Tensor:
        mixed = torch.bmm(comb_res_mix.transpose(1, 2), residual.float())
        return (mixed + post_layer_mix * x.float().unsqueeze(1)).to(residual.dtype)


def _mixes(
    flat: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    rms_eps: float,
    pre_eps: float,
    sinkhorn_eps: float,
    post_multiplier: float,
    iterations: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mean_square = flat.square().sum(-1, keepdim=True) / fn.shape[-1]
    raw = (flat @ fn.T) * torch.rsqrt(mean_square + rms_eps)
    pre, post, matrix = (raw * torch.cat((scale[:2].repeat_interleave(4), scale[2].expand(16))) + base).split(
        (4, 4, 16), -1
    )
    weights = matrix.unflatten(-1, (4, 4)).softmax(-1) + sinkhorn_eps
    for step in range(iterations):
        if step:
            weights = weights / (weights.sum(-1, keepdim=True) + sinkhorn_eps)
        weights = weights / (weights.sum(-2, keepdim=True) + sinkhorn_eps)
    return pre.sigmoid() + pre_eps, post.sigmoid().unsqueeze(-1) * post_multiplier, weights


def _collapse(
    residual: torch.Tensor,
    gates: torch.Tensor,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
) -> torch.Tensor:
    out = (gates.unsqueeze(-1) * residual.float()).sum(1).to(residual.dtype)
    if norm_weight is None:
        return out
    return torch.nn.functional.rms_norm(out, (out.shape[-1],), norm_weight, norm_eps)


class MHCPreReference(Reference):
    """Scale the projection by the inverse input RMS, then mix and optionally normalize the collapsed row."""

    criteria = {
        "post_mix": {torch.float32: _MHC},
        "comb_mix": {torch.float32: _MHC},
        "layer_input": {torch.bfloat16: _MHC},
    }

    def run(
        self,
        residual: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        rms_eps: float,
        hc_pre_eps: float,
        hc_sinkhorn_eps: float,
        hc_post_mult_value: float,
        sinkhorn_repeat: int,
        n_splits: int = 1,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pre, post, matrix = _mixes(
            residual.flatten(1).float(),
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
        )
        return post, matrix, _collapse(residual, pre, norm_weight, norm_eps)


class MHCFusedPostPreReference(Reference):
    """Round the updated residual to bf16 at the boundary of the two sublayers."""

    criteria = {"updated": {torch.bfloat16: _MHC}, **MHCPreReference.criteria}

    def run(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post_layer_mix: torch.Tensor,
        comb_res_mix: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        rms_eps: float,
        hc_pre_eps: float,
        hc_sinkhorn_eps: float,
        hc_post_mult_value: float,
        sinkhorn_repeat: int,
        n_splits: int = 1,
        tile_n: int = 1,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        updated = MHCPostReference().run(x, residual, post_layer_mix, comb_res_mix)
        post, matrix, layer = MHCPreReference().run(
            updated,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            n_splits,
            norm_weight,
            norm_eps,
        )
        return updated, post, matrix, layer


class MHCPreDelayedReference(Reference):
    """Use the preceding projection's gates for this collapse and return the next projection's gates."""

    criteria = {
        "updated": {torch.bfloat16: _DELAYED},
        "post_mix": {torch.float32: _DELAYED},
        "comb_mix": {torch.float32: _DELAYED},
        "layer_input": {torch.bfloat16: _DELAYED},
        "next_pre": {torch.float32: _DELAYED},
    }

    def run(
        self,
        residual: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        rms_eps: float,
        hc_pre_eps: float,
        hc_sinkhorn_eps: float,
        hc_post_mult_value: float,
        sinkhorn_repeat: int,
        pre_mix: torch.Tensor | None = None,
        x: torch.Tensor | None = None,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 1e-06,
        sublayer_out: torch.Tensor | None = None,
        post_layer_mix: torch.Tensor | None = None,
        comb_res_mix: torch.Tensor | None = None,
        fn_packed: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if sublayer_out is None or post_layer_mix is None or comb_res_mix is None or pre_mix is None:
            raise ValueError("Delayed mixing requires the previous sublayer output and all three mixes")
        updated = MHCPostReference().run(sublayer_out, residual, post_layer_mix, comb_res_mix)
        return updated, *self._project(
            updated,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            pre_mix,
            norm_weight,
            norm_eps,
        )

    @staticmethod
    def _project(
        updated: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        rms_eps: float,
        hc_pre_eps: float,
        hc_sinkhorn_eps: float,
        hc_post_mult_value: float,
        sinkhorn_repeat: int,
        pre_mix: torch.Tensor,
        norm_weight: torch.Tensor | None,
        norm_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pre, post, matrix = _mixes(
            updated.flatten(1).float(),
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
        )
        return post, matrix, _collapse(updated, pre_mix, norm_weight, norm_eps), pre

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        updated = actual.get("updated")
        if not isinstance(updated, torch.Tensor):
            return Correctness(metrics={}, failures={"updated": "missing residual tensor"})

        checker = self
        norm_weight = expected.get("norm_weight")
        if norm_weight is not None:
            checker = _NormalizedDelayedReference()
            # The gfx950 fused RMSNorm test projects the independent post result.
            # On gfx942 forward_hip runs _maybe_post, then forward_native reads
            # the BF16 store. Keep the same bounds but evaluate the stages separately.
            device = expected["updated"].device
            if device.type != "cuda" or "gfx942" not in torch.cuda.get_device_properties(device).gcnArchName:
                return Reference.check(checker, actual, expected)

        # test_mhc_fused_post_pre_delayed_rocm_aiter checks post independently,
        # then projects the BF16 residual actually stored at the seam.
        criterion = checker.criteria["updated"][torch.bfloat16]
        value, failure = criterion.compare(updated, expected["updated"])
        if failure:
            metrics = {} if value is None else {"updated": value}
            return Correctness(metrics=metrics, failures={"updated": failure})
        if "fn" in expected:
            post, matrix, layer, pre = self._project(
                updated,
                expected["fn"],
                expected["hc_scale"],
                expected["hc_base"],
                expected["rms_eps"],
                expected["hc_pre_eps"],
                expected["hc_sinkhorn_eps"],
                expected["hc_post_mult_value"],
                expected["sinkhorn_repeat"],
                expected["pre_mix"],
                norm_weight,
                expected.get("norm_eps", 1e-6),
            )
            expected = dict(expected, post_mix=post, comb_mix=matrix, layer_input=layer, next_pre=pre)
        return Reference.check(checker, actual, expected)


class _NormalizedDelayedReference(MHCPreDelayedReference):
    """Per-output bounds from test_mhc_pre_delayed_rocm_aiter_fused_rms_norm."""

    criteria = {
        "updated": {torch.bfloat16: ToleranceCriterion(atol=1e-5, rtol=0.016)},
        "post_mix": {torch.float32: _GATE},
        "comb_mix": {torch.float32: _GATE},
        "layer_input": {torch.bfloat16: ToleranceCriterion(atol=0.02, rtol=0.01)},
        "next_pre": {torch.float32: _GATE},
    }
