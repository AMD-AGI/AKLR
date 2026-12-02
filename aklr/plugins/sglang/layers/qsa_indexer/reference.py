# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the contract says, in torch, in fp32: each candidate's score from the bf16 query and key, the 512 highest
(ties: the lower block), and sglang's expansion of the blocks into tokens. The check accepts a choice that differs
only among keys within float32 rounding of the 512th score, and any order of the valid entries."""

import math

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["BLOCK_TOPK", "EXPANDED_WIDTH", "QsaIndexerTopkReference"]

BLOCK_TOPK = 512
RATIO = 4  # tokens a compressed block
EXPANDED_WIDTH = BLOCK_TOPK * RATIO + RATIO - 1
# a block whose score is within this much of the 512th (relative to the row's highest) may swap with another
_TIE_RTOL = 2.0**-11
_ROW_STEP = 64  # rows scored at a time


def _scores(q, n_index_heads, rows_keys, lengths):
    """[rows, W] fp32: row r's score of its candidate c, -inf at and past lengths[r]; rows_keys(r0, r1, cols) gives
    the candidates' keys [r1 - r0, W, head_dim]."""
    rows = q.shape[0]
    width = max(int(lengths.max()) if rows else 1, 1)
    cols = torch.arange(width, device=q.device)
    out = torch.full((rows, width), -math.inf, dtype=torch.float32, device=q.device)
    for r0 in range(0, rows, _ROW_STEP):
        r1 = min(rows, r0 + _ROW_STEP)
        k = rows_keys(r0, r1, cols).float()
        s = torch.einsum("rhd,rwd->rwh", q[r0:r1, :n_index_heads].float(), k).relu().sum(-1)
        s = s / math.sqrt(q.shape[-1])
        out[r0:r1] = torch.where(cols < lengths[r0:r1, None], s, -math.inf)
    return out


def _select(scores, lengths):
    """[rows, 512]: each row's highest candidates (all of them when it has at most 512), ascending, then -1."""
    rows, width = scores.shape
    k = min(BLOCK_TOPK, width)
    order = torch.argsort(scores, dim=-1, descending=True, stable=True)[:, :k]
    taken = torch.arange(k, device=scores.device) < lengths.clamp(max=BLOCK_TOPK)[:, None]
    picked = torch.where(taken, order, width).sort(dim=-1).values
    out = torch.full((rows, BLOCK_TOPK), -1, dtype=torch.int64, device=scores.device)
    out[:, :k] = torch.where(picked < width, picked, -1)
    return out


def _expand(blocks, positions, seq_lens):
    """sglang's torch_expand_qsa_block_indices: each block's four tokens below seq_lens, then the causal tail."""
    rows = blocks.shape[0]
    device = blocks.device
    tokens = (blocks[:, :, None] * RATIO + torch.arange(RATIO, device=device)).reshape(rows, -1)
    tokens = torch.where(blocks.repeat_interleave(RATIO, dim=1) >= 0, tokens, -1)
    limit = seq_lens.long()[:, None]
    tokens = torch.where((tokens >= 0) & (tokens < limit), tokens, -1)
    visible = positions.long() + 1
    start = visible // RATIO * RATIO
    offsets = torch.arange(RATIO - 1, device=device)
    tail = start[:, None] + offsets
    tail = torch.where((offsets < (visible - start)[:, None]) & (tail < limit), tail, -1)
    result = torch.cat([tokens, tail], dim=1)
    order = torch.arange(result.shape[1], device=device).expand(rows, -1)
    key = torch.where(result >= 0, order, order + result.shape[1])
    return result.gather(1, key.argsort(dim=1, stable=True))


class QsaIndexerTopkReference(OpReference):
    def reference(
        self,
        *,
        q,
        out,
        n_index_heads,
        positions,
        seq_lens,
        k_cache=None,
        page_table=None,
        lengths=None,
        keys=None,
        row_starts=None,
        row_ends=None,
        **_,
    ):
        """The selection from fp32 scores; also each row's scores and candidate count, which check reads."""
        if (
            page_table is not None
        ):  # paged decode rows: candidate c is page_table[r, c // page_size]'s row c % page_size
            page = k_cache.shape[1]
            flat = k_cache.reshape(-1, k_cache.shape[-1])
            counts = lengths.long().clamp(min=0)

            def rows_keys(r0, r1, cols):
                pages = (
                    page_table[r0:r1, (cols // page).clamp(max=page_table.shape[1] - 1)].long().clamp(min=0)
                )
                return flat[(pages * page + cols % page).clamp(max=flat.shape[0] - 1)]

        else:  # packed prefill rows: candidate c is key row_starts[r] + c
            counts = (row_ends.long() - row_starts.long()).clamp(min=0)

            def rows_keys(r0, r1, cols):
                index = (row_starts[r0:r1, None].long() + cols).clamp(max=max(keys.shape[0] - 1, 0))
                return keys[index, 0]

        scores = _scores(q, n_index_heads, rows_keys, counts)
        blocks = _select(scores, counts)
        result = blocks if out.shape[1] == BLOCK_TOPK else _expand(blocks, positions, seq_lens)
        return {"out": result.to(out.dtype), "scores": scores, "counts": counts}

    def check(self, outputs, expected, schema):
        """out against the reference's as sets of valid entries (valid entries first, no duplicate block); a row may
        swap blocks only among those whose scores are within float32 rounding of its 512th."""
        got, want = outputs["out"].long(), expected["out"].long()
        if got.shape != want.shape:
            return {"out": f"shape {tuple(got.shape)}, expected {tuple(want.shape)}"}
        valid = got >= 0
        n_valid = valid.sum(dim=1)
        compact = (valid.cumsum(dim=1) == torch.arange(1, got.shape[1] + 1, device=got.device)) | ~valid
        if bool((got < -1).any()) or not bool(compact.all()):
            return {"out": "entries below -1, or a -1 before a valid entry"}
        if not torch.equal(n_valid, (want >= 0).sum(dim=1)):
            row = int((n_valid != (want >= 0).sum(dim=1)).nonzero()[0])
            return {
                "out": f"row {row}: {int(n_valid[row])} valid entries, expected {int((want[row] >= 0).sum())}"
            }
        g_sorted, w_sorted = got.sort(dim=1).values, want.sort(dim=1).values
        differ = (g_sorted != w_sorted).any(dim=1).nonzero().flatten().tolist()
        if not differ:
            return {}
        expanded = got.shape[1] != BLOCK_TOPK
        scores, counts = expected["scores"], expected["counts"]
        for row in differ:
            g = [v for v in g_sorted[row].tolist() if v >= 0]
            w = [v for v in w_sorted[row].tolist() if v >= 0]
            if not expanded and len(set(g)) != len(g):
                return {"out": f"row {row}: a block twice"}
            extra = sorted({v // RATIO if expanded else v for v in set(g) - set(w)})
            missing = sorted({v // RATIO if expanded else v for v in set(w) - set(g)})
            n = int(counts[row])
            if len(extra) != len(missing) or any(b < 0 or b >= n for b in extra):
                return {"out": f"row {row}: selects {extra[:4]} for {missing[:4]}"}
            row_scores = scores[row, :n]
            kth = float(row_scores.topk(min(BLOCK_TOPK, n)).values[-1])
            tolerance = _TIE_RTOL * float(row_scores.max().abs()) + 1e-6
            if any(abs(float(row_scores[b]) - kth) > tolerance for b in extra + missing):
                return {
                    "out": f"row {row}: selects {extra[:4]} for {missing[:4]}, not ties of the 512th score {kth}"
                }
        return {}
