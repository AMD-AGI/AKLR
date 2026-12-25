# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What dsv4_sparse_prefill's contract says, in torch, in float32: each query's rows of both sources gathered by
their CSR lists, the scores' softmax with the head's sink in its denominator, the weighted sum of the rows; no
rounding but the output's."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["Dsv4SparsePrefillReference"]

# queries a step: bounds the gathered rows to about 32 x the widest list x 512 floats
_QUERIES_A_STEP = 32


def _gathered(indices, indptr, kv, start, stop):
    """The rows queries start:stop read of one source, [queries, width, 512] float32, and which are read."""
    offsets = indptr[start : stop + 1].long()
    lengths = offsets[1:] - offsets[:-1]
    width = int(lengths.max()) if lengths.numel() else 0
    columns = torch.arange(width, device=indptr.device)
    read = columns[None, :] < lengths[:, None]
    entries = (offsets[:-1, None] + columns[None, :]).clamp(max=max(indices.numel() - 1, 0))
    rows = torch.where(read, indices[entries].long(), 0) if width else entries
    return kv[rows].float(), read


class Dsv4SparsePrefillReference(OpReference):
    def reference(
        self, *, q, kv, indices, indptr, attn_sink, sm_scale, extend_kv=None, extend_indices=None,
        extend_indptr=None, **_,
    ):  # fmt: skip
        """Per query and head: softmax over the read rows of q . row * sm_scale, the head's sink one more logit
        of the denominator, applied to the rows; 0 for a query that reads none (the sink takes all the weight)."""
        sources = [(indices, indptr, kv)]
        if extend_kv is not None:
            sources.append((extend_indices, extend_indptr, extend_kv))
        n_tokens = q.shape[0]
        output = torch.zeros(q.shape, dtype=torch.float32, device=q.device)
        sink = attn_sink.float()
        for start in range(0, n_tokens, _QUERIES_A_STEP):
            stop = min(start + _QUERIES_A_STEP, n_tokens)
            gathered = [_gathered(i, p, rows, start, stop) for i, p, rows in sources]
            rows = torch.cat([g[0] for g in gathered], dim=1)  # [queries, keys, 512]
            read = torch.cat([g[1] for g in gathered], dim=1)
            dots = torch.einsum("qhd,qkd->qhk", q[start:stop].float(), rows)
            dots = dots.masked_fill(~read[:, None, :], float("-inf"))
            # the sink's logit is not scaled
            logits = torch.cat(
                (dots * float(sm_scale), sink[None, :, None].expand(stop - start, -1, 1)), dim=-1
            )
            weights = torch.softmax(logits, dim=-1)[..., :-1]
            output[start:stop] = torch.einsum("qhk,qkd->qhd", weights, rows)
        return {"output": output.to(q.dtype)}
