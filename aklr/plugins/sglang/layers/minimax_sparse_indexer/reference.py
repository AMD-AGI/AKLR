# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the contracts say, in torch, in float64: each row's block scores from the bf16 query and the fp8 keys (the
most a key of the block scores, q . k, over the keys the row sees), its own last block first, then the 16 highest
(ties: the lower block), ascending, then -1. The check accepts another choice of blocks only where the kernel's float32
accumulation can rank their scores either way."""

import math

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["BLOCK", "TOPK", "MinimaxIndexTopkReference"]

BLOCK = 128  # keys a block
TOPK = 16
_ROW_STEP = 256  # rows scored at a time


def _score_margin(head_dim):
    """A score is known to within this much of |q| * the largest |k| of its block: a float32 accumulation of
    head_dim products is off by at most head_dim * 2^-24 of the sum of their magnitudes, at most |q| |k|; twice
    that for the room the kernel's order of sums may take."""
    return 2 * head_dim * 2.0**-24


def _request_scores(q, keys, visible):
    """([rows, B] float64 scores, [rows, B] margins) of one request's rows: q [rows, head_dim], keys [L, head_dim]
    its first L keys, visible [rows] the keys each row sees (its first ones); B = ceil(L / 128). A block a row sees
    no key of scores -inf; a row's last block it sees, +inf."""
    rows, head_dim = q.shape
    n_blocks = -(-keys.shape[0] // BLOCK)
    padded = torch.zeros(n_blocks * BLOCK, head_dim, dtype=torch.float64, device=q.device)
    padded[: keys.shape[0]] = keys.double()
    norms = padded.norm(dim=-1).reshape(n_blocks, BLOCK).amax(-1)
    pos = torch.arange(n_blocks * BLOCK, device=q.device)
    blocks = torch.arange(n_blocks, device=q.device)
    scores = torch.empty(rows, n_blocks, dtype=torch.float64, device=q.device)
    margins = torch.empty(rows, n_blocks, dtype=torch.float64, device=q.device)
    for r0 in range(0, rows, _ROW_STEP):
        r1 = min(rows, r0 + _ROW_STEP)
        qr = q[r0:r1].double()
        s = (qr @ padded.T).masked_fill(pos[None, :] >= visible[r0:r1, None], -math.inf)
        s = s.reshape(r1 - r0, n_blocks, BLOCK).amax(-1)
        last = (visible[r0:r1, None] - 1) // BLOCK
        scores[r0:r1] = s.masked_fill(blocks[None, :] == last, math.inf)
        margins[r0:r1] = qr.norm(dim=-1)[:, None] * norms[None, :] * _score_margin(head_dim)
    return scores, margins


def _select(scores, counts):
    """[rows, 16]: each row's 16 highest of its first counts[r] blocks (all of them when it has at most 16),
    ascending, then -1."""
    rows, width = scores.shape
    k = min(TOPK, width)
    out = torch.full((rows, TOPK), -1, dtype=torch.int64, device=scores.device)
    if width:
        cols = torch.arange(width, device=scores.device)
        live = scores.masked_fill(cols[None, :] >= counts[:, None], -math.inf)
        order = torch.argsort(live, dim=-1, descending=True, stable=True)[:, :k]
        taken = torch.arange(k, device=scores.device)[None, :] < counts.clamp(max=TOPK)[:, None]
        out[:, :k] = torch.where(taken, order, width).sort(dim=-1).values.masked_fill(~taken, -1)
    return out


def _row_problem(got, n, expected, scores, margins):
    """Why a row's blocks are not the reference's up to float32 ties, else None."""
    valid = [b for b in got if b >= 0]
    if got[len(valid) :] != [-1] * (TOPK - len(valid)):
        return "a -1 before a block"
    if len(valid) != min(TOPK, n):
        return f"{len(valid)} blocks of {min(TOPK, n)}"
    if any(b >= c for b, c in zip(valid, valid[1:])) or (valid and not 0 <= valid[0] <= valid[-1] < n):
        return "blocks not ascending, or not of the row's"
    want = [b for b in expected if b >= 0]
    extra, missing = sorted(set(valid) - set(want)), sorted(set(want) - set(valid))
    if not extra:
        return None
    upper, lower = (scores + margins).tolist(), (scores - margins).tolist()
    # the kernel ranked every extra block at or above every missing one: their scores must overlap
    if max(lower[b] for b in missing) > min(upper[b] for b in extra):
        return f"selects {extra[:4]} for {missing[:4]}, beyond float32 rounding of their scores"
    return None


class MinimaxIndexTopkReference(OpReference):
    def reference(
        self, *, q, k_cache, req_to_token, seq_lens, slot_ids, out, cu_seqlens=None, prefix_lens=None
    ):
        """The selection from float64 scores; also what check reads: each row's scores, their margins and its
        block count. A decode row (no cu_seqlens) sees its request's seq_lens keys, a prefill row at position
        prefix_lens + i the keys up to it."""
        keys_all = k_cache[:, 0].float()
        if cu_seqlens is None:
            requests = [(i, i + 1, int(seq_lens[i])) for i in range(q.shape[0])]
            visible = seq_lens.long().clone()
        else:
            starts, ends = cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist()
            requests = [(s, e, int(prefix_lens[r]) + e - s) for r, (s, e) in enumerate(zip(starts, ends))]
            visible = torch.empty(q.shape[0], dtype=torch.int64, device=q.device)
            for r, (s, e, _) in enumerate(requests):
                visible[s:e] = int(prefix_lens[r]) + 1 + torch.arange(e - s, device=q.device)
        counts = (visible + BLOCK - 1) // BLOCK
        width = max(int(counts.max()) if counts.numel() else 0, 1)
        scores = torch.full((q.shape[0], width), -math.inf, dtype=torch.float64, device=q.device)
        margins = torch.zeros_like(scores)
        for r, (s, e, length) in enumerate(requests):
            if e == s or length <= 0:
                continue
            keys = keys_all[req_to_token[slot_ids[r], :length].long()]
            rs, rm = _request_scores(q[s:e, 0], keys, visible[s:e])
            scores[s:e, : rs.shape[1]], margins[s:e, : rs.shape[1]] = rs, rm
        selected = _select(scores, counts)
        return {
            "out": selected.to(out.dtype).reshape(out.shape),
            "scores": scores,
            "margins": margins,
            "counts": counts,
        }

    def check(self, outputs, expected, schema):
        """out against the reference's, row by row: the row's blocks ascending, then -1, as many as it has up to
        16; a block for another only where the margins of their scores overlap."""
        got, want = outputs["out"].long(), expected["out"].long()
        if got.shape != want.shape:
            return {"out": f"shape {tuple(got.shape)}, expected {tuple(want.shape)}"}
        got, want = got.reshape(-1, TOPK), want.reshape(-1, TOPK)
        for row in (got != want).any(dim=1).nonzero().flatten().tolist():
            problem = _row_problem(
                got[row].tolist(),
                int(expected["counts"][row]),
                want[row].tolist(),
                expected["scores"][row],
                expected["margins"][row],
            )
            if problem is not None:
                return {"out": f"row {row}: {problem}"}
        return {}
