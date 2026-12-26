# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import BF16_SNR, BF16_TOLERANCE, EqualCriterion
from aklr.core.operator.reference import Correctness


class MultiHeadLatentAttentionReference(Reference):
    """The layer in float32 from the inputs' values: the projections, RMS norms and rotation unrounded,
    the step's entries rounded only where they are stored in the bf16 cache, and each token's attention
    over the cache as stored, with keys and values expanded from the latent through kv_b_weight.

    No upstream test covers the whole method. The output ends in a GEMM, so it has AKLR's bf16 GEMM floor.
    The entries the step writes have AKLR's bf16 tolerance (check), every other entry must be unchanged.
    """

    criteria = {"output": {torch.bfloat16: BF16_SNR}, "kv_cache": {torch.bfloat16: BF16_TOLERANCE}}

    def run(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        a_weight: torch.Tensor,
        q_weight: torch.Tensor,
        kv_a_norm_weight: torch.Tensor,
        kv_b_weight: torch.Tensor,
        o_weight: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        num_heads: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        scale: float,
        eps: float,
        is_neox_style: bool,
        rotary_class: str,
        q_a_norm_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = hidden_states.float()
        projected = x @ a_weight.float().T
        kv_lora_rank = kv_a_norm_weight.shape[0]
        if q_a_norm_weight is None:
            query_input = x
        else:
            query_input = rms_norm(projected[:, : q_a_norm_weight.shape[0]], q_a_norm_weight, eps)
        latent = projected[:, projected.shape[1] - kv_lora_rank - qk_rope_head_dim :]
        kv_c = rms_norm(latent[:, :kv_lora_rank], kv_a_norm_weight, eps)
        cos, sin = cos_sin_cache[positions].float().chunk(2, dim=-1)
        k_pe = rotate(latent[:, kv_lora_rank:], cos, sin, is_neox_style)
        query = (query_input @ q_weight.float().T).unflatten(-1, (num_heads, -1))
        q_nope = query[..., :qk_nope_head_dim]
        q_pe = rotate(query[..., qk_nope_head_dim:], cos.unsqueeze(1), sin.unsqueeze(1), is_neox_style)

        cached = kv_cache.view(-1, kv_cache.shape[-1])
        written = slot_mapping >= 0
        cached[slot_mapping[written]] = torch.cat((kv_c, k_pe), dim=-1)[written].to(kv_cache.dtype)

        expand = kv_b_weight.float().unflatten(0, (num_heads, -1))
        key_up, value_up = expand[:, :qk_nope_head_dim], expand[:, qk_nope_head_dim:]
        block_slots = kv_cache.shape[1]
        heads_out = []
        for token in range(hidden_states.shape[0]):
            history = torch.arange(int(seq_lens[token]), device=kv_cache.device)
            slots = block_table[token, history // block_slots].long() * block_slots + history % block_slots
            entries = cached[slots].float()
            context, context_pe = entries[:, :kv_lora_rank], entries[:, kv_lora_rank:]
            keys = torch.einsum("lc,hnc->hln", context, key_up)
            values = torch.einsum("lc,hvc->hlv", context, value_up)
            scores = torch.einsum("hn,hln->hl", q_nope[token], keys)
            scores = (scores + q_pe[token] @ context_pe.T) * scale
            heads_out.append(torch.einsum("hl,hlv->hv", scores.softmax(dim=-1), values).flatten())
        attended = torch.stack(heads_out) if heads_out else x.new_empty(0, o_weight.shape[1])
        return (attended @ o_weight.float().T).to(hidden_states.dtype)

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """Reference's criteria on output and on the cache entries of the step's slots, and equality on
        the cache's other entries, which a call must not write.
        """
        slots = expected["slot_mapping"]
        written_slots = torch.zeros(
            expected["kv_cache"].shape[0] * expected["kv_cache"].shape[1],
            dtype=torch.bool,
            device=expected["kv_cache"].device,
        )
        written_slots[slots[slots >= 0]] = True
        actual_entries = actual["kv_cache"].reshape(written_slots.shape[0], -1)
        expected_entries = expected["kv_cache"].reshape(written_slots.shape[0], -1)
        written = super().check(
            actual | {"kv_cache": actual_entries[written_slots]},
            expected | {"kv_cache": expected_entries[written_slots]},
        )
        metrics = dict(written.metrics)
        failures = dict(written.failures)
        value, failure = EqualCriterion().compare(
            actual_entries[~written_slots], expected_entries[~written_slots]
        )
        if value is not None:
            metrics["kv_cache_untouched"] = value
        if failure:
            failures["kv_cache_untouched"] = failure
        return Correctness(metrics=metrics, failures=failures)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """x RMS-normed over its last axis and scaled by weight, in float32."""
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * weight.float()


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, is_neox_style: bool) -> torch.Tensor:
    """x's pairs of channels, (j, j + n / 2) of n NeoX-style, (2j, 2j + 1) GPT-J-style, rotated by cos[j]
    and sin[j].
    """
    if is_neox_style:
        first, second = x.chunk(2, dim=-1)
    else:
        first, second = x[..., 0::2], x[..., 1::2]
    first_out = first * cos - second * sin
    second_out = second * cos + first * sin
    if is_neox_style:
        return torch.cat((first_out, second_out), dim=-1)
    return torch.stack((first_out, second_out), dim=-1).flatten(-2)
