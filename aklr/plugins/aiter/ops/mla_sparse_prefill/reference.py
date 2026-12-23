# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import BF16_TOLERANCE

_Pool = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]


def _decode_nope(raw: torch.Tensor) -> torch.Tensor:
    codes = raw[..., :448].view(torch.float8_e4m3fn).float()
    scales = torch.exp2(raw[..., 448:462].float() - 127)
    return (codes.unflatten(-1, (14, 32)) * scales.unsqueeze(-1)).flatten(-2)


class MlaSparsePrefillReference(Reference):
    """BF16 attention over both CSR lists with FP32 scores and accumulation."""

    criteria = {"out": {torch.bfloat16: BF16_TOLERANCE}}

    def run(
        self,
        q: torch.Tensor,
        unified_kv: torch.Tensor,
        kv_indices_prefix: torch.Tensor,
        kv_indptr_prefix: torch.Tensor,
        kv: torch.Tensor,
        kv_indices_extend: torch.Tensor,
        kv_indptr_extend: torch.Tensor,
        attn_sink: torch.Tensor | None,
        softmax_scale: float,
        num_kv_splits: int | None = None,
    ) -> torch.Tensor:
        pools = (
            (kv_indptr_prefix, kv_indices_prefix, unified_kv, None),
            (kv_indptr_extend, kv_indices_extend, kv, None),
        )
        return _attention(q.float(), pools, attn_sink, softmax_scale, torch.empty_like(q))


class MlaSparsePrefillV4Reference(Reference):
    """Softmax over the two pools and the sink if any, with no value vector for the sink. A token with no
    rows and no sink gets zeros, as in aiter.
    """

    criteria = {"out": {torch.bfloat16: BF16_TOLERANCE}}

    def run(
        self,
        q_nope: torch.Tensor,
        q_rope: torch.Tensor,
        unified_kv_nope: torch.Tensor,
        unified_kv_rope: torch.Tensor,
        kv_indices_prefix: torch.Tensor,
        kv_indptr_prefix: torch.Tensor,
        kv_nope: torch.Tensor,
        kv_rope: torch.Tensor,
        kv_indices_extend: torch.Tensor,
        kv_indptr_extend: torch.Tensor,
        attn_sink: torch.Tensor | None,
        softmax_scale: float,
        out: torch.Tensor | None = None,
        num_kv_splits: int | None = None,
    ) -> torch.Tensor:
        query = torch.cat((_decode_nope(q_nope.view(torch.uint8)), q_rope.float()), dim=-1)
        pools = (
            (kv_indptr_prefix, kv_indices_prefix, unified_kv_nope.view(torch.uint8), unified_kv_rope),
            (kv_indptr_extend, kv_indices_extend, kv_nope.view(torch.uint8), kv_rope),
        )
        if out is None:
            out = torch.empty(q_nope.shape, dtype=torch.bfloat16, device=q_nope.device)
        return _attention(query, pools, attn_sink, softmax_scale, out)


def _attention(
    query: torch.Tensor,
    pools: tuple[_Pool, _Pool],
    attn_sink: torch.Tensor | None,
    softmax_scale: float,
    out: torch.Tensor,
) -> torch.Tensor:
    # Materialize only the KV rows used by this chunk, not the entire prefix cache.
    for start in range(0, len(query), 16):
        stop = min(start + 16, len(query))
        selected, masks = [], []
        for indptr, indices, kv, rope in pools:
            offsets = indptr[start : stop + 1].long()
            lengths = offsets.diff()
            columns = torch.arange(int(lengths.max()), device=offsets.device)
            masks.append(columns < lengths[:, None])
            positions = (offsets[:-1, None] + columns).clamp_max(indices.numel() - 1)
            ids = indices[positions].long()
            if rope is None:
                selected.append(kv[ids].float())
            else:
                selected.append(torch.cat((_decode_nope(kv[ids]), rope[ids].float()), dim=-1))
        values = torch.cat(selected, dim=1)
        valid = torch.cat(masks, dim=1)
        logits = torch.bmm(query[start:stop], values.transpose(1, 2)) * softmax_scale
        logits.masked_fill_(~valid[:, None], -torch.inf)
        if attn_sink is not None:
            logits = torch.cat((logits, attn_sink.view(1, -1, 1).expand(stop - start, -1, -1)), dim=-1)
        probabilities = logits.softmax(dim=-1).nan_to_num_(0.0)[..., : values.shape[1]]
        out[start:stop] = torch.bmm(probabilities, values)
    return out
