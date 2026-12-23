# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import itertools
from dataclasses import dataclass

import torch

from aklr.core.operator import Criterion, Reference

L2NORM_EPS = 1e-6  # FLA's l2norm_fwd


@dataclass(frozen=True, kw_only=True)
class AbsoluteErrorCriterion(Criterion):
    """Right when every value is finite and the absolute errors stay below max_error and mean_error."""

    max_error: float
    mean_error: float

    def measure(self, actual: torch.Tensor, expected: torch.Tensor) -> float:
        """The maximum absolute error, infinite where actual has a non-finite value."""
        if not torch.isfinite(actual).all():
            return float("inf")
        return (actual.float() - expected.float()).abs().max().item()

    def compare(self, actual: torch.Tensor, expected: torch.Tensor) -> tuple[float | None, str | None]:
        """As Criterion's, with the mean absolute error checked as well."""
        value, failure = super().compare(actual, expected)
        if value is None or failure:
            return value, failure
        mean = (actual.float() - expected.float()).abs().mean().item()
        return value, None if mean < self.mean_error else f"mean {mean:.4g} against {self}"

    def passes(self, value: float) -> bool:
        return value < self.max_error


# tests/kernels/mamba/test_gdn_rocm_layout_dispatch.py: the ragged Triton-backend budgets of
# test_rocm_prefill_numerics_and_output_layout
GDN_OUTPUT = AbsoluteErrorCriterion(max_error=2e-3, mean_error=6e-5)
GDN_STATE = AbsoluteErrorCriterion(max_error=2e-2, mean_error=6e-4)


class ChunkGatedDeltaRuleReference(Reference):
    """Run test_rocm_prefill_numerics_and_output_layout's float32 token-wise recurrence for all value
    heads. Use cu_seqlens for sequence boundaries. Round o to q's dtype and retain final_state in float32.
    """

    criteria = {
        "o": {torch.bfloat16: GDN_OUTPUT, torch.float16: GDN_OUTPUT},
        "final_state": {torch.float32: GDN_STATE},
    }

    def run(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor,
        output_final_state: bool,
        cu_seqlens: torch.Tensor,
        chunk_indices: torch.Tensor,
        chunk_offsets: torch.Tensor,
        use_qk_l2norm_in_kernel: bool,
        core_attn_out: torch.Tensor | None = None,
        aiter_prefill_metadata: None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        queries, keys = q[0].float(), k[0].float()
        if use_qk_l2norm_in_kernel:
            queries = queries / torch.sqrt(queries.square().sum(-1, keepdim=True) + L2NORM_EPS)
            keys = keys / torch.sqrt(keys.square().sum(-1, keepdim=True) + L2NORM_EPS)
        group = v.shape[2] // q.shape[2]  # value heads to a key head
        queries = queries.repeat_interleave(group, dim=1) * q.shape[-1] ** -0.5
        keys = keys.repeat_interleave(group, dim=1)
        values, decays, betas = v[0].float(), g[0].float().exp(), beta[0].float()
        output = torch.empty_like(values)
        states = []
        bounds = cu_seqlens.tolist()
        for index, (start, end) in enumerate(itertools.pairwise(bounds)):
            state = initial_state[index].float()  # [hv, dv, dk]
            for token in range(start, end):
                state = state * decays[token][:, None, None]
                key = keys[token]
                prediction = (state * key[:, None, :]).sum(dim=-1)
                delta = (values[token] - prediction) * betas[token][:, None]
                state = state + delta[:, :, None] * key[:, None, :]
                output[token] = (state * queries[token][:, None, :]).sum(dim=-1)
            states.append(state)
        final_state = torch.stack(states) if output_final_state else None
        return output.unsqueeze(0).to(q.dtype), final_state
