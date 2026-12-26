# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import DistReference, EqualCriterion, SNRCriterion
from aklr.core.operator.criteria import BF16_SNR, Criterion

FP8_MAX = 448.0  # the largest float8_e4m3fn
# three products after x, each rounded to bf16, whose sums a kernel takes in its own order
QUERY_SNR = SNRCriterion(min_db=40)
WRITTEN: dict[str, dict[Any, Criterion]] = {
    "prefix": {torch.bfloat16: EqualCriterion()},
    "blocks": {torch.bfloat16: EqualCriterion()},
    "kv": {torch.bfloat16: BF16_SNR},
    "k_pe": {torch.bfloat16: BF16_SNR},
    "gate": {torch.bfloat16: BF16_SNR},
}


class KimiK3MLAFrontReference(DistReference):
    """Each step in float32, rounded to bf16 where vLLM rounds; the other ranks' heads from the ranks."""

    criteria = WRITTEN | {"query": {torch.float8_e4m3fn: QUERY_SNR}}

    def run(
        self,
        prefix: torch.Tensor,
        delta: torch.Tensor,
        blocks: torch.Tensor,
        res_norm_weight: torch.Tensor,
        res_qk_weight: torch.Tensor,
        input_norm_weight: torch.Tensor,
        qkv_weight: torch.Tensor,
        q_norm_weight: torch.Tensor,
        kv_norm_weight: torch.Tensor,
        q_b_weight: torch.Tensor,
        w_uk: torch.Tensor,
        num_blocks: int,
        write_block: bool,
        eps: float,
        query_heads: int,
    ) -> tuple[torch.Tensor, ...]:
        weights = (res_norm_weight, res_qk_weight, input_norm_weight)
        x = _residual(prefix, delta, blocks, weights, num_blocks, write_block, eps)
        projected = _project(x, qkv_weight)
        _, kv, k_pe, query = _attention_inputs(
            projected, q_norm_weight, kv_norm_weight, q_b_weight, w_uk, eps
        )
        query = _gather(query, query_heads).float().clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
        return query, kv, k_pe, projected[:, len(q_norm_weight) + len(kv_norm_weight) + k_pe.shape[1] :]


class KimiK3DSAFrontReference(DistReference):
    """Each step in float32, rounded to bf16 where vLLM rounds; the other ranks' heads from the ranks."""

    criteria = WRITTEN | {
        "query": {torch.bfloat16: QUERY_SNR},
        "q_c": {torch.bfloat16: BF16_SNR},
        "x": {torch.bfloat16: BF16_SNR},
    }

    def run(
        self,
        prefix: torch.Tensor,
        delta: torch.Tensor,
        blocks: torch.Tensor,
        res_norm_weight: torch.Tensor,
        res_qk_weight: torch.Tensor,
        input_norm_weight: torch.Tensor,
        qkv_weight: torch.Tensor,
        q_norm_weight: torch.Tensor,
        kv_norm_weight: torch.Tensor,
        q_b_weight: torch.Tensor,
        w_uk: torch.Tensor,
        num_blocks: int,
        write_block: bool,
        eps: float,
        query_heads: int,
        gate_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        weights = (res_norm_weight, res_qk_weight, input_norm_weight)
        x = _residual(prefix, delta, blocks, weights, num_blocks, write_block, eps)
        q_c, kv, k_pe, query = _attention_inputs(
            _project(x, qkv_weight), q_norm_weight, kv_norm_weight, q_b_weight, w_uk, eps
        )
        return _gather(query, query_heads), kv, k_pe, _project(x, gate_weight), q_c, x


def _residual(
    prefix: torch.Tensor,
    delta: torch.Tensor,
    blocks: torch.Tensor,
    weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    num_blocks: int,
    write_block: bool,
    eps: float,
) -> torch.Tensor:
    norm_weight, qk_weight, output_norm_weight = weights
    prefix.copy_(prefix.float() + delta.float())
    if write_block:
        blocks[:, num_blocks] = prefix
    rows = torch.cat((blocks[:, :num_blocks], prefix[:, None]), dim=1).float()
    scores = (rows @ (norm_weight.float() * qk_weight.float())) * (rows.square().mean(-1) + eps).rsqrt()
    return _norm((scores.softmax(-1).unsqueeze(-1) * rows).sum(1), output_norm_weight, eps)


def _norm(rows: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    rows = rows.float()
    scale = (rows.square().mean(-1, keepdim=True) + eps).rsqrt()
    return (rows * scale * weight.float()).to(torch.bfloat16)


def _project(rows: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return (rows.float() @ weight.float().T).to(torch.bfloat16)


def _attention_inputs(
    projected: torch.Tensor,
    q_norm_weight: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    q_b_weight: torch.Tensor,
    w_uk: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, ...]:
    """q_c, kv, k_pe and the query of this rank's heads."""
    heads, latent, nope = w_uk.shape
    q_latent, width = len(q_norm_weight), len(q_b_weight) // heads
    q_c = _norm(projected[:, :q_latent], q_norm_weight, eps)
    kv = _norm(projected[:, q_latent : q_latent + latent], kv_norm_weight, eps)
    k_pe = projected[:, q_latent + latent : q_latent + latent + width - nope]
    q = _project(q_c, q_b_weight).view(len(projected), heads, width)
    absorbed = torch.einsum("mhn,hln->mhl", q[..., :nope].float(), w_uk.float()).to(torch.bfloat16)
    return q_c, kv, k_pe, torch.cat((absorbed, q[..., nope:]), dim=-1)


def _gather(query: torch.Tensor, query_heads: int) -> torch.Tensor:
    """Every rank's heads in the ranks' order, then from the first on again."""
    parts = [torch.empty_like(query) for _ in range(dist.get_world_size())]
    dist.all_gather(parts, query.contiguous())
    group = torch.cat(parts, dim=1)
    return group[:, torch.arange(query_heads, device=query.device) % group.shape[1]]
