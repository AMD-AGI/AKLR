# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the contract says, in torch, in float32: each row's top-k positions taken to this rank's KV rows as vLLM's
``triton_filter_and_convert_dcp_index`` takes them, the KV rows' latent dequantized to bfloat16 (the fp8 value times
its 128-wide group's scale, rounded once), the rope part as stored, and the softmax over every head's scores of the
rows read, in float32 throughout; the output rounded to bfloat16 once. A row that reads no KV row has out 0 and lse
-inf. Rows are taken a chunk at a time, so that a 10240-row call of 2048 positions fits."""

import math

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["KV_LORA_RANK", "QK_ROPE_HEAD_DIM", "SCALE_GROUP", "KimiK3VllmDsaSparseMlaReference", "kv_slots"]

KV_LORA_RANK = 512  # the latent: a query head's first part, a KV row's fp8 values, and the output
QK_ROPE_HEAD_DIM = 64  # the rope part: a query head's last part and a KV row's bf16 tail
SCALE_GROUP = 128  # latent values a scale covers
# rows a step of the reference takes: a [rows, topk, 576] float32 gather of 2048 positions is 4.5 MiB a row
_CHUNK_ROWS = 64


def kv_slots(topk_indices, req_id, block_table, dcp_rank, block_size, block_stride, dcp_size, cp_interleave):
    """Each row's KV row (int64) of each of its top-k positions on rank ``dcp_rank``, -1 where it reads none: a
    negative position, a position another rank holds, or one past the request's block table (vLLM's
    ``triton_filter_and_convert_dcp_index``)."""
    tok = topk_indices.long()
    owner = (tok // cp_interleave) % dcp_size
    local = (tok // (dcp_size * cp_interleave)) * cp_interleave + tok % cp_interleave
    block = local // block_size
    width = block_table.shape[1]
    valid = (tok >= 0) & (owner == dcp_rank) & (block < width)
    rows = req_id.long()[:, None].expand_as(block)
    base = block_table.long()[rows, block.clamp(0, width - 1)]
    slots = base * block_stride + local % block_size
    return torch.where(valid, slots, torch.full_like(slots, -1))


def latent_rows(kv_latent, kv_scale, slots):
    """KV rows ``slots`` (>= 0)'s latent, dequantized as the contract does: bf16(fp8 * its group's scale), in
    float32."""
    # gathered as bytes: torch indexes every 1-byte dtype alike
    values = kv_latent.view(torch.uint8)[slots].view(kv_latent.dtype).float()
    scales = kv_scale[slots].float().repeat_interleave(SCALE_GROUP, dim=-1)
    return (values * scales).to(torch.bfloat16).float()


class KimiK3VllmDsaSparseMlaReference(OpReference):
    def reference(
        self,
        *,
        q,
        kv_latent,
        kv_scale,
        kv_rope,
        topk_indices,
        req_id,
        block_table,
        dcp_rank=0,
        block_size=1024,
        block_stride=8192,
        sm_scale=1.0,
        dcp_size=8,
        cp_interleave=1,
        **_,
    ):
        n_tokens, n_heads, _ = q.shape
        out = torch.zeros((n_tokens, n_heads, KV_LORA_RANK), dtype=torch.float32, device=q.device)
        lse = torch.full((n_tokens, n_heads), -math.inf, dtype=torch.float32, device=q.device)
        slots = kv_slots(
            topk_indices, req_id, block_table, int(dcp_rank), int(block_size), int(block_stride), dcp_size,
            cp_interleave,
        )  # fmt: skip
        for start in range(0, n_tokens, _CHUNK_ROWS):
            rows = slice(start, min(n_tokens, start + _CHUNK_ROWS))
            chunk = slots[rows]
            valid = chunk >= 0
            safe = chunk.clamp(min=0)
            latent = latent_rows(kv_latent, kv_scale, safe)  # [rows, topk, 512]
            rope = kv_rope[safe].float()  # [rows, topk, 64]
            qf = q[rows].float()
            scores = torch.einsum("thd,tkd->thk", qf[..., :KV_LORA_RANK], latent)
            scores += torch.einsum("thd,tkd->thk", qf[..., KV_LORA_RANK:], rope)
            scores *= float(sm_scale)
            scores = scores.masked_fill(~valid[:, None, :], -math.inf)
            row_lse = torch.logsumexp(scores, dim=-1)  # -inf where a row reads nothing
            live = valid.any(dim=-1)
            weights = torch.where(
                live[:, None, None], torch.exp(scores - row_lse[..., None]), torch.zeros_like(scores)
            )
            out[rows] = torch.einsum("thk,tkd->thd", weights, latent)
            lse[rows] = torch.where(live[:, None], row_lse, lse[rows])
        return {"out": out.to(torch.bfloat16), "lse": lse}
