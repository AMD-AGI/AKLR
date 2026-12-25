# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""vLLM 0.35.0's stretch of a DSA layer's prefill under DCP, in torch, at its roundings: the DCP group's gather of
every rank's query heads (``MLADCPManager.query_gather``), each rank's sparse MLA over the KV rows it holds of every
row's top-k positions (``ROCMAiterMLASparseImpl.forward_mqa``: ``triton_filter_and_convert_dcp_index`` then aiter's
sparse MLA, its output rounded to bf16, its natural-log LSE in float32), each rank's partial up-projected by W_UV per
head (a bf16 bmm), and the merge of the up-projected partials by their LSE over the ranks (``dcp_a2a_v_up_proj_lse_reduce``
past its 64-token threshold), rounded to bf16 once, of which a rank keeps its own heads.

A KV row's key is its latent, the fp8 value times its 128-wide group's scale rounded to bf16, then its rope part; its
value is the latent (as ``kimi_k3_vllm_dsa_sparse_mla``'s reference, on its own branch, reads vLLM's fp8_ds_mla
records). Rows are taken a chunk at a time."""

import math

import torch

from aklr.core.contract.reference import DistOpReference

__all__ = [
    "KV_LORA_RANK",
    "QK_ROPE_HEAD_DIM",
    "RECORD_BYTES",
    "ROPE_OFFSET",
    "SCALE_GROUP",
    "SCALE_OFFSET",
    "KimiK3VllmDsaTokenShardAttnReference",
    "attend",
    "kv_rows",
]

KV_LORA_RANK = 512  # a query head's absorbed part, a KV row's latent, and the attention's output
QK_ROPE_HEAD_DIM = 64  # a query head's rope part and a KV row's bf16 tail
SCALE_GROUP = 128  # latent values a scale covers
V_HEAD_DIM = 128  # W_UV's output a head
# an fp8_ds_mla record: the fp8 latent, its float32 scales, then the bf16 rope part (656 bytes)
SCALE_OFFSET = KV_LORA_RANK
ROPE_OFFSET = SCALE_OFFSET + 4 * (KV_LORA_RANK // SCALE_GROUP)
RECORD_BYTES = ROPE_OFFSET + 2 * QK_ROPE_HEAD_DIM
# rows a step of the reference takes: [rows, heads, topk] float32 scores
_CHUNK_ROWS = 32


def kv_rows(topk_indices, req_id, block_table, rank, block_size, block_stride, dcp_size, cp_interleave):
    """Each row's KV row (int64) on rank ``rank`` of each of its top-k positions, -1 where it reads none there: a
    negative position, one another rank holds, or one past the request's block table (vLLM's
    ``triton_filter_and_convert_dcp_index``)."""
    tok = topk_indices.long()
    owner = (tok // cp_interleave) % dcp_size
    local = (tok // (dcp_size * cp_interleave)) * cp_interleave + tok % cp_interleave
    block = local // block_size
    width = block_table.shape[1]
    valid = (tok >= 0) & (owner == rank) & (block < width)
    reqs = req_id.long()[:, None].expand_as(block)
    base = block_table.long()[reqs, block.clamp(0, width - 1)]
    rows = base * block_stride + local % block_size
    return torch.where(valid, rows, torch.full_like(rows, -1))


def _latent(kv_latent, kv_scale, rows):
    """KV rows ``rows`` (>= 0)'s latent as the key reads it: bf16(fp8 * its group's scale), in float32."""
    values = kv_latent.view(torch.uint8)[rows].view(kv_latent.dtype).float()
    scales = kv_scale[rows].float().repeat_interleave(SCALE_GROUP, dim=-1)
    return (values * scales).to(torch.bfloat16).float()


def attend(q, pool, rows, sm_scale):
    """Every head's softmax attention of each row of ``q`` [T, H, 576] over the KV rows ``rows`` [T, topk] gives it in
    ``pool`` (a rank's kv_latent, kv_scale, kv_rope; -1 where the row reads none): (out [T, H, 512] float32, lse
    [T, H] float32: -inf, and out 0, for a row that reads no KV row)."""
    kv_latent, kv_scale, kv_rope = pool
    n_tokens, n_heads, _ = q.shape
    out = torch.zeros((n_tokens, n_heads, KV_LORA_RANK), dtype=torch.float32, device=q.device)
    lse = torch.full((n_tokens, n_heads), -math.inf, dtype=torch.float32, device=q.device)
    for start in range(0, n_tokens, _CHUNK_ROWS):
        span = slice(start, min(n_tokens, start + _CHUNK_ROWS))
        qf = q[span].float()
        chunk = rows[span]
        safe = chunk.clamp(min=0)
        latent = _latent(kv_latent, kv_scale, safe)
        s = torch.einsum("thd,tkd->thk", qf[..., :KV_LORA_RANK], latent)
        s += torch.einsum("thd,tkd->thk", qf[..., KV_LORA_RANK:], kv_rope[safe].float())
        ok = chunk >= 0
        s = (s * float(sm_scale)).masked_fill(~ok[:, None, :], -math.inf)
        row_lse = torch.logsumexp(s, dim=-1)
        live = ok.any(dim=-1)
        w = torch.where(live[:, None, None], torch.exp(s - row_lse[..., None]), torch.zeros_like(s))
        out[span] = torch.einsum("thk,tkd->thd", w, latent)
        lse[span] = torch.where(live[:, None], row_lse, lse[span])
    return out, lse


def up_project(out, w_uv):
    """[T, H, 512] bf16 values times each head's W_UV [H, 512, 128], as a bf16 bmm: float32 sums rounded once."""
    return torch.einsum("thl,hlv->thv", out.float(), w_uv.float()).to(torch.bfloat16)


class KimiK3VllmDsaTokenShardAttnReference(DistOpReference):
    def reference(self, calls, rank):
        """out of ``rank``'s call: vLLM's DCP stretch over the ranks' calls, in rank order (each on its rank's device,
        read on ``rank``'s)."""
        call = calls[rank]
        device = call["q"].device
        local = call["q"].shape[1]
        # a head's partials and merge read that head alone: this rank's heads, as every rank's partial holds them
        # after vLLM's query gather
        q = call["q"].to(device)
        w_uv = call["w_uv"].to(device)[rank * local : (rank + 1) * local]
        projected, lses = [], []
        for s, c in enumerate(calls):
            rows = kv_rows(
                call["topk_indices"].to(device), call["req_id"].to(device), c["block_table"].to(device), s,
                int(c["block_size"]), int(c["block_stride"]), c["dcp_size"], c["cp_interleave"],
            )  # fmt: skip
            pool = (c["kv_latent"].to(device), c["kv_scale"].to(device), c["kv_rope"].to(device))
            out_s, lse_s = attend(q, pool, rows, call["sm_scale"])
            projected.append(up_project(out_s.to(torch.bfloat16), w_uv).float())
            lses.append(lse_s)
        lses = torch.stack(lses)
        # dcp_a2a_lse_reduce's merge (_lse_weighted_combine), on the up-projected partials
        lses = torch.where(lses.isnan() | lses.isinf(), torch.full_like(lses, float("-inf")), lses)
        top = lses.amax(0)
        top = torch.where(top == float("-inf"), torch.zeros_like(top), top)
        weights = (lses - top).exp()
        weights = torch.where(weights.isnan(), torch.zeros_like(weights), weights)
        weights = (weights / weights.sum(0, keepdim=True).clamp(min=1e-10))[..., None]
        values = torch.stack(projected)
        values = torch.where(weights == 0, torch.zeros_like(values), values)
        return {"out": (values * weights).sum(0).to(torch.bfloat16)}
