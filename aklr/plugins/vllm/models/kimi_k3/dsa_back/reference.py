# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The back of a DSA layer's attention under DCP from the math, in float32.

Every rank's KV rows of the rows' global top-k are the DCP top-k merge's (``kimi_k3_dcp_topk_merge``'s reference).
A rank's partial attention of a row over them, per head: a key is its latent (the e4m3 codes times the record's
scale of each 128) and its rope part, its value the latent; s_j = sm_scale * q . k_j, lse = log(sum_j exp(s_j)),
x = bf16(sum_j softmax(s)_j * v_j); a row without a KV row on the rank has x = 0 and lse = -inf (amd_kernels'
``fp8_sparse_mla_decode`` reference). The combine of the calling rank's 12 heads: v_r = bf16(x_r @ W_UV) of every
rank r's partial, with the caller's W_UV; a rank's LSE is -inf for a row past its query_start_loc[n_seqs] and for a
row of a request whose seq_lens is 0 there, and where it is NaN or +inf; the ranks weigh exp(lse_r - max) / sum (0
where every LSE is -inf, and a rank of weight 0 adds nothing), out = bf16(sum_r w_r * v_r) summed in rank order, then
bf16(out * sigmoid(gate)) (amd_kernels' ``dcp8_lse_combine_vup`` reference)."""

import math

import torch

from aklr.core.contract.reference import DistOpReference
from aklr.plugins.vllm.models.kimi_k3.dcp_topk_merge.reference import KimiK3DcpTopkMergeReference

__all__ = ["HEADS", "KV_LORA_RANK", "LOCAL_HEADS", "ROPE_DIM", "TILE", "V_HEAD_DIM", "KimiK3DsaBackReference"]

HEADS = 96  # the DCP group's heads, 12 a rank
LOCAL_HEADS = 12
KV_LORA_RANK = 512
ROPE_DIM = 64
V_HEAD_DIM = 128
TILE = 128  # latent columns a scale of a record covers
# a row of out against the reference's: its largest error within this of the row's largest value
_ROW_ERROR = 2**-4


def row_mask(n_rows: int, seq_lens: torch.Tensor, query_start_loc: torch.Tensor) -> torch.Tensor:
    """bool [n_rows]: the rows whose LSE counts on a rank, those of its requests that hold a key there."""
    valid = torch.ones(n_rows, dtype=torch.bool, device=seq_lens.device)
    starts = query_start_loc.tolist()
    valid[starts[seq_lens.shape[0]] :] = False
    for i, length in enumerate(seq_lens.tolist()):
        if length == 0:
            valid[starts[i] : starts[i + 1]] = False
    return valid


def partial_attention(call, slots, indptr, heads: slice):
    """(x bf16 [n_rows, heads, 512], lse float32 [n_rows, heads]) of a rank's call over its KV rows ``slots``
    (packed over the rows, ``indptr`` their row pointer), for the heads ``heads`` of its q."""
    q = call["q"][:, heads].float()
    rows, n_heads = q.shape[:2]
    x = torch.zeros(rows, n_heads, KV_LORA_RANK, dtype=torch.float32, device=q.device)
    lse = torch.full((rows, n_heads), -math.inf, dtype=torch.float32, device=q.device)
    packed, pointer = slots.reshape(-1), indptr.tolist()
    for row in range(rows):
        taken = packed[pointer[row] : pointer[row + 1]].long()
        if not taken.numel():
            continue
        codes = call["kv_latent"][taken, 0].float().view(-1, KV_LORA_RANK // TILE, TILE)
        latent = (codes * call["kv_scale"][taken, 0].float()[:, :, None]).view(-1, KV_LORA_RANK)
        keys = torch.cat([latent, call["kv_rope"][taken, 0].float()], dim=1)
        s = (q[row] @ keys.T) * call["sm_scale"]
        lse[row] = torch.logsumexp(s, dim=-1)
        x[row] = torch.softmax(s, dim=-1) @ latent
    return x.to(torch.bfloat16), lse


class KimiK3DsaBackReference(DistOpReference):
    def reference(self, calls, rank):
        """out [n_rows, 12, 128] of ``rank``'s call."""
        call = calls[rank]
        rows = call["scores"].shape[0]
        heads = slice(rank * LOCAL_HEADS, (rank + 1) * LOCAL_HEADS)
        w_uv_t = call["w_uv_t"][heads].float()
        merge = KimiK3DcpTopkMergeReference()
        values, lses = [], []
        for r, peer in enumerate(calls):
            taken = merge.reference(calls, r)
            x, lse = partial_attention(peer, taken["slots"], taken["indptr"], heads)
            values.append(torch.einsum("thl,hvl->thv", x.float(), w_uv_t).to(torch.bfloat16).float())
            valid = row_mask(rows, peer["seq_lens"], peer["query_start_loc"])
            lse = lse.masked_fill(~valid[:, None], -math.inf)
            lses.append(torch.where(lse.isnan() | (lse == math.inf), -math.inf, lse))
        lse = torch.stack(lses)
        top = lse.amax(0)
        e = torch.exp(lse - torch.where(top == -math.inf, torch.zeros_like(top), top))
        w = e / e.sum(0)
        w = torch.where(w.isnan(), torch.zeros_like(w), w)
        acc = torch.zeros_like(values[0])
        for r in range(len(calls)):
            acc = acc + torch.where(w[r][..., None] == 0, torch.zeros_like(acc), values[r] * w[r][..., None])
        out = acc.to(torch.bfloat16).float()
        gate = torch.sigmoid(call["gate"].float()).view(rows, LOCAL_HEADS, V_HEAD_DIM)
        return {"out": (out * gate).to(torch.bfloat16)}

    def check(self, outputs, expected, schema):
        """The contract's bound over the whole of out, and each row's largest error against its largest value: a
        row of small values that is wrong weighs little in the whole."""
        failures = super().check(outputs, expected, schema)
        if failures:
            return failures
        out, want = outputs["out"].float().flatten(1).cpu(), expected["out"].float().flatten(1).cpu()
        peak = want.abs().amax(1)
        error = (out - want).abs().amax(1)
        worst = int((error - _ROW_ERROR * peak).argmax())
        if not bool((error <= _ROW_ERROR * peak).all()):
            failures["out"] = (
                f"row {worst}: an error of {float(error[worst]):.4g} where the row's largest value is "
                f"{float(peak[worst]):.4g} (allowed {_ROW_ERROR:g} of it)"
            )
        return failures
