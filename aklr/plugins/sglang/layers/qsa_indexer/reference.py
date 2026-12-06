# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the contract says, in torch, in fp32: each candidate's score from the bf16 query and key, the 512 highest
(ties: the lower block), and sglang's expansion of the blocks into tokens. The check accepts any order of the valid
entries, and another choice of blocks only where two float32 accumulations of their scores can rank them
differently."""

import collections
import math

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["BLOCK_TOPK", "EXPANDED_WIDTH", "QsaIndexerTopkReference"]

BLOCK_TOPK = 512
RATIO = 4  # tokens a compressed block
EXPANDED_WIDTH = BLOCK_TOPK * RATIO + RATIO - 1
_ROW_STEP = 64  # rows scored at a time


def _score_margin(n_index_heads, head_dim):
    """A block's score is known to within this much of |k| * sum_h |q_h|: a float32 accumulation of a head's
    head_dim products is off by at most head_dim * 2^-24 of the sum of their magnitudes (at most |q_h| * |k|),
    the sum over the heads by n_index_heads * 2^-24 more, and the kernel's and the reference's accumulations
    both are."""
    return 2 * (head_dim + n_index_heads) * 2.0**-24


def _scores(q, n_index_heads, rows_keys, lengths):
    """([rows, W] fp32, [rows, W] fp32): row r's score of its candidate c (-inf at and past lengths[r]) and the
    margin it is known within; rows_keys(r0, r1, cols) gives the candidates' keys [r1 - r0, W, head_dim]."""
    rows, head_dim = q.shape[0], q.shape[-1]
    width = max(int(lengths.max()) if rows else 1, 1)
    cols = torch.arange(width, device=q.device)
    scores = torch.full((rows, width), -math.inf, dtype=torch.float32, device=q.device)
    margins = torch.zeros((rows, width), dtype=torch.float32, device=q.device)
    scale = 1 / math.sqrt(head_dim)
    for r0 in range(0, rows, _ROW_STEP):
        r1 = min(rows, r0 + _ROW_STEP)
        k = rows_keys(r0, r1, cols).float()
        heads = q[r0:r1, :n_index_heads].float()
        s = torch.einsum("rhd,rwd->rwh", heads, k).relu().sum(-1) * scale
        scores[r0:r1] = torch.where(cols < lengths[r0:r1, None], s, -math.inf)
        norms = heads.norm(dim=-1).sum(-1)[:, None] * k.norm(dim=-1)
        margins[r0:r1] = norms * (_score_margin(n_index_heads, head_dim) * scale)
    return scores, margins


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


def _causal_tail(positions, seq_lens):
    """[rows, 3]: the tokens (positions + 1) // 4 * 4 .. positions below seq_lens, then -1."""
    visible = positions.long() + 1
    start = visible // RATIO * RATIO
    offsets = torch.arange(RATIO - 1, device=positions.device)
    tail = start[:, None] + offsets
    return torch.where((offsets < (visible - start)[:, None]) & (tail < seq_lens.long()[:, None]), tail, -1)


def _expand(blocks, tail, seq_lens):
    """sglang's torch_expand_qsa_block_indices: each block's four tokens below seq_lens, then the causal tail."""
    rows = blocks.shape[0]
    device = blocks.device
    tokens = (blocks[:, :, None] * RATIO + torch.arange(RATIO, device=device)).reshape(rows, -1)
    tokens = torch.where(blocks.repeat_interleave(RATIO, dim=1) >= 0, tokens, -1)
    tokens = torch.where((tokens >= 0) & (tokens < seq_lens.long()[:, None]), tokens, -1)
    result = torch.cat([tokens, tail], dim=1)
    order = torch.arange(result.shape[1], device=device).expand(rows, -1)
    key = torch.where(result >= 0, order, order + result.shape[1])
    return result.gather(1, key.argsort(dim=1, stable=True))


def _shown_blocks(entries, tail, seq_len):
    """(blocks, problem) of an expanded row's valid entries: the blocks whose tokens they hold beside the causal
    tail, each block's tokens below seq_len whole and once."""
    rest = collections.Counter(entries)
    rest.subtract(tail)
    if any(count < 0 for count in rest.values()):
        return [], "a causal tail token is missing"
    tokens = sorted(rest.elements())
    blocks = sorted({token // RATIO for token in tokens})
    whole = [b * RATIO + j for b in blocks for j in range(RATIO) if b * RATIO + j < seq_len]
    if tokens != whole:
        return [], "its tokens are not whole blocks below the sequence length, each once"
    return blocks, None


def _row_problem(shown, hidden_from, selected, scores, margins):
    """Why the blocks a row shows are not the reference's ``selected`` up to float32 ties, else None. The blocks
    from ``hidden_from`` on have no token below the sequence length, so an expanded row cannot show them: the
    kernel is taken to pick the reference's there, then the likeliest others."""
    n = scores.numel()
    if len(set(shown)) != len(shown):
        return "a block twice"
    if shown and (shown[0] < 0 or shown[-1] >= hidden_from):
        return f"block {shown[0] if shown[0] < 0 else shown[-1]} is not a candidate with a token to show"
    upper, lower = (scores + margins).tolist(), (scores - margins).tolist()
    n_hidden = len(selected) - len(shown)
    kept = sorted((b for b in selected if b >= hidden_from), key=lambda b: -lower[b])[: max(n_hidden, 0)]
    others = sorted(set(range(hidden_from, n)) - set(selected), key=lambda b: -upper[b])
    taken = set(shown) | set(kept) | set(others[: max(n_hidden - len(kept), 0)])
    if len(taken) != len(selected):
        return f"{len(shown)} blocks shown of {len(selected)} selected"
    extra, missing = sorted(taken - set(selected)), sorted(set(selected) - taken)
    # the kernel ranked every extra block at or above every missing one: their scores must overlap
    if extra and max(lower[b] for b in missing) > min(upper[b] for b in extra):
        return f"selects {extra[:4]} for {missing[:4]}, beyond float32 rounding of their scores"
    return None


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
        max_row_keys=None,
    ):
        """The selection from fp32 scores; also what check reads: each row's blocks, scores and their margins,
        candidate count, causal tail and sequence length."""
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

        else:  # packed prefill rows: candidate c is key row_starts[r] + c, of at most max_row_keys
            counts = (row_ends.long() - row_starts.long()).clamp(min=0, max=int(max_row_keys))

            def rows_keys(r0, r1, cols):
                index = (row_starts[r0:r1, None].long() + cols).clamp(max=max(keys.shape[0] - 1, 0))
                return keys[index, 0]

        scores, margins = _scores(q, n_index_heads, rows_keys, counts)
        blocks = _select(scores, counts)
        tail = _causal_tail(positions, seq_lens)
        result = blocks if out.shape[1] == BLOCK_TOPK else _expand(blocks, tail, seq_lens)
        return {
            "out": result.to(out.dtype),
            "blocks": blocks,
            "scores": scores,
            "margins": margins,
            "counts": counts,
            "tail": tail,
            "seq_lens": seq_lens.long(),
        }

    def check(self, outputs, expected, schema):
        """out against the reference's: valid entries first, in any order. A row that differs must still hold whole
        blocks, each once (and expanded, the causal tail), and may take a block for another only when the margins
        of their scores overlap."""
        got, want = outputs["out"].long(), expected["out"].long()
        if got.shape != want.shape:
            return {"out": f"shape {tuple(got.shape)}, expected {tuple(want.shape)}"}
        valid = got >= 0
        compact = (valid.cumsum(dim=1) == torch.arange(1, got.shape[1] + 1, device=got.device)) | ~valid
        if bool((got < -1).any()) or not bool(compact.all()):
            return {"out": "entries below -1, or a -1 before a valid entry"}
        differ = (got.sort(dim=1).values != want.sort(dim=1).values).any(dim=1).nonzero().flatten().tolist()
        expanded = got.shape[1] != BLOCK_TOPK
        for row in differ:
            n = int(expected["counts"][row])
            entries = [v for v in got[row].tolist() if v >= 0]
            hidden_from, problem = n, None
            if expanded:
                seq_len = int(expected["seq_lens"][row])
                tail = [v for v in expected["tail"][row].tolist() if v >= 0]
                entries, problem = _shown_blocks(entries, tail, seq_len)
                hidden_from = min(n, -(-max(seq_len, 0) // RATIO))
            if problem is None:
                selected = [v for v in expected["blocks"][row].tolist() if v >= 0]
                problem = _row_problem(
                    sorted(entries),
                    hidden_from,
                    selected,
                    expected["scores"][row, :n],
                    expected["margins"][row, :n],
                )
            if problem is not None:
                return {"out": f"row {row}: {problem}"}
        return {}
