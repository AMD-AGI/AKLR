# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the MSA contracts say, in torch, in float32: each row's request and position, its blocks' index scores, the
16 it keeps (its own block, then the highest, the lower block first among equals), and softmax attention over their
tokens up to the row, the caches dequantized exactly; no rounding but the output's. The check accepts the kept
blocks in any order after the row's own, and another choice only where two float32 accumulations of their scores can
rank them either way; it compares out on the rows that kept the reference's blocks."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["BLOCK_TOKENS", "TOPK_BLOCKS", "MiniMaxM3MsaDecodeReference", "MiniMaxM3MsaPrefillReference"]

BLOCK_TOKENS = 128  # tokens an index block and a KV-cache block
TOPK_BLOCKS = 16  # blocks a row keeps, its own included
_PAGE_TOKENS = 16
_PAGES_A_SIDE = BLOCK_TOKENS // _PAGE_TOKENS  # a block's key (or value) pages
_BLOCK_PAGES = 2 * _PAGES_A_SIDE  # both sides of a block share its 16 pages
_ROWS_A_STEP = 64  # rows scored and attended at a time: bounds the gathered keys and values


def _score_margin(head_dim):
    """A score is known to within this much of |index_q| * |index_k|: a float32 accumulation of head_dim products is
    off by at most head_dim * 2^-24 of the sum of their magnitudes, and the kernel's and the reference's both are."""
    return 2 * (head_dim + 1) * 2.0**-24


def _decode_rows(seq_lens, query_len, n_rows):
    """Each row's request and position: request r // query_len, the last query_len of its tokens."""
    row = torch.arange(n_rows, device=seq_lens.device)
    request = row // query_len
    return request, seq_lens.long()[request] - query_len + row % query_len


def _prefill_rows(query_start, seq_lens, n_rows):
    """Each row's request and position: the request whose rows hold it, the last of its tokens."""
    row = torch.arange(n_rows, device=seq_lens.device)
    starts = query_start.long()
    request = torch.searchsorted(starts[1:].contiguous(), row, right=True)
    return request, seq_lens.long()[request] - starts[request + 1] + row


def _gather(cache, index):
    """cache[index] in float32; an fp8 cache gathered as its bytes (torch indexes no fp8 tensor on every device)."""
    if cache.element_size() == 1:
        return cache.view(torch.uint8)[index].view(cache.dtype).float()
    return cache[index].float()


def _key_values(k_cache, v_cache, block_table, request, n_blocks):
    """The request's first n_blocks blocks' keys and values, [n_blocks * 128, head_dim] each in float32, token by
    token: block e's page j (j < 8) holds its tokens 16 j .. 16 j + 15, at page 16 e + j of each view."""
    entries = block_table[request, :n_blocks].long()
    pages = (entries[:, None] * _BLOCK_PAGES + torch.arange(_PAGES_A_SIDE, device=entries.device)).flatten()
    # key page: [features // 16, token, features % 16]; value page: [feature, token]
    keys = _gather(k_cache, pages)[:, 0].permute(0, 2, 1, 3).flatten(2).flatten(0, 1)
    values = _gather(v_cache, pages)[:, 0, 0].transpose(1, 2).flatten(0, 1)
    return keys, values


def _attend(q, index_q, index_k_cache, k_cache, v_cache, index_block_table, block_table, request, position,
            k_scale, v_scale, sm_scale):  # fmt: skip
    """out, topk_ids and, for the check, each row's own block and its blocks' scores and margins."""
    n_rows, n_heads, head_dim = q.shape
    device = q.device
    out = torch.zeros((n_rows, n_heads, head_dim), dtype=torch.float32, device=device)
    topk_ids = torch.full((n_rows, TOPK_BLOCKS), -1, dtype=torch.int64, device=device)
    own = torch.div(position, BLOCK_TOKENS, rounding_mode="floor")
    width = max(int(own.max()) + 1 if n_rows else 1, 1)
    scores = torch.full((n_rows, width), -torch.inf, dtype=torch.float32, device=device)
    margins = torch.zeros((n_rows, width), dtype=torch.float32, device=device)
    scale = k_scale.float().reshape(()) * float(sm_scale)
    for b in torch.unique(request).tolist():
        rows = (request == b).nonzero().flatten()
        n_blocks = int(own[rows].max()) + 1
        if n_blocks <= 0:  # every row of the request at p < 0: no block, zeros
            continue
        index_keys = _gather(index_k_cache, index_block_table[b, :n_blocks].long())  # [blocks, 128, head_dim]
        key_norms = index_keys.norm(dim=-1).amax(dim=-1)
        keys, values = _key_values(k_cache, v_cache, block_table, b, n_blocks)
        blocks = torch.arange(n_blocks, device=device)
        tokens = torch.arange(BLOCK_TOKENS, device=device)
        for start in range(0, rows.numel(), _ROWS_A_STEP):
            chunk = rows[start : start + _ROWS_A_STEP]
            p, mine = position[chunk], own[chunk]
            iq = _gather(index_q, chunk)
            block_scores = (iq @ index_keys.flatten(0, 1).T).view(-1, n_blocks, BLOCK_TOKENS).amax(dim=-1)
            # the blocks before the row's own score; its own is kept; the later ones are no candidates
            block_scores = torch.where(blocks < mine[:, None], block_scores, -torch.inf)
            block_scores = torch.where(blocks == mine[:, None], torch.inf, block_scores)
            scores[chunk, :n_blocks] = block_scores
            margins[chunk, :n_blocks] = iq.norm(dim=-1)[:, None] * key_norms * _score_margin(head_dim)
            # the highest first, the lower block first among equals (a stable sort keeps the block order)
            kept_n = min(TOPK_BLOCKS, n_blocks)
            ranked, order = torch.sort(block_scores, dim=1, descending=True, stable=True)
            kept = torch.where(ranked[:, :kept_n] > -torch.inf, order[:, :kept_n], -1)
            topk_ids[chunk, :kept_n] = kept
            # the kept blocks' tokens up to the row
            token = kept.clamp(min=0)[:, :, None] * BLOCK_TOKENS + tokens
            visible = ((kept >= 0)[:, :, None] & (token <= p[:, None, None])).flatten(1)
            token = token.flatten(1)
            logits = torch.einsum("rhd,rtd->rht", q[chunk].float(), keys[token]) * scale
            logits = logits.masked_fill(~visible[:, None, :], -torch.inf)
            # weight 0 for the tokens not attended: every token of a row with none, whose softmax is nan
            weights = torch.softmax(logits, dim=-1).masked_fill(~visible[:, None, :], 0.0)
            out[chunk] = torch.einsum("rht,rtd->rhd", weights, values[token]) * v_scale.float().reshape(())
    return {
        "out": out.to(q.dtype),
        "topk_ids": topk_ids.to(torch.int32),
        "own": own,
        "scores": scores,
        "margins": margins,
    }


def _selection_problem(got, want, own, scores, margins):
    """Why a row's kept blocks are not the reference's up to float32 ties, else None; and the rows that kept the
    reference's blocks."""
    n_rows, slots = got.shape
    valid = got >= 0
    prefix = (valid.cumsum(dim=1) == torch.arange(1, slots + 1, device=got.device)) | ~valid
    if bool((got < -1).any()) or not bool(prefix.all()):
        return "entries below -1, or a -1 before a kept block", None
    first = torch.where(own >= 0, own, -1)
    if not bool((got[:, 0] == first).all()):
        row = int((got[:, 0] != first).nonzero()[0])
        return f"row {row}: block {int(got[row, 0])} first, not its own {int(first[row])}", None
    differ = (got.sort(dim=1).values != want.sort(dim=1).values).any(dim=1)
    for row in differ.nonzero().flatten().tolist():
        kept = [v for v in got[row].tolist() if v >= 0]
        expected = [v for v in want[row].tolist() if v >= 0]
        if len(set(kept)) != len(kept) or len(kept) != len(expected):
            return f"row {row}: {len(kept)} blocks, {len(set(kept))} distinct, for {len(expected)}", None
        mine = int(own[row])
        if any(not 0 <= v <= mine for v in kept):
            return f"row {row}: a block past the row's own {mine}", None
        extra, missing = sorted(set(kept) - set(expected)), sorted(set(expected) - set(kept))
        upper = (scores[row] + margins[row]).tolist()
        lower = (scores[row] - margins[row]).tolist()
        # the kernel ranked every extra block at or above every missing one: their scores must overlap
        if max(lower[b] for b in missing) > min(upper[b] for b in extra):
            return (
                f"row {row}: keeps {extra[:4]} for {missing[:4]}, beyond float32 rounding of their scores",
                None,
            )
    return None, ~differ


class _MsaReference(OpReference):
    def check(self, outputs, expected, schema):
        """topk_ids against the reference's: the row's own block first, the rest in any order, then -1; another
        block only where the scores' margins overlap. out within its bound on the rows that kept the reference's
        blocks (a row that chose otherwise attends other tokens)."""
        got, want = outputs["topk_ids"].long(), expected["topk_ids"].long()
        if got.shape != want.shape:
            return {"topk_ids": f"shape {tuple(got.shape)}, expected {tuple(want.shape)}"}
        problem, same = _selection_problem(
            got, want, expected["own"], expected["scores"], expected["margins"]
        )
        if problem is not None:
            return {"topk_ids": problem}
        bound = schema.tensors()["out"].error_bounds[0][1]
        is_passed, detail = bound.compare(outputs["out"][same], expected["out"][same])
        n_other = int((~same).sum())
        return {} if is_passed else {"out": detail + (f" over the rows but {n_other}" if n_other else "")}


class MiniMaxM3MsaDecodeReference(_MsaReference):
    def reference(self, *, q, index_q, index_k_cache, k_cache, v_cache, index_block_table, block_table, seq_lens,
                  k_scale, v_scale, query_len=1, sm_scale=128**-0.5, **_):  # fmt: skip
        """The decode rows: request r // query_len, the last query_len of its tokens."""
        request, position = _decode_rows(seq_lens, int(query_len), q.shape[0])
        return _attend(q, index_q, index_k_cache, k_cache, v_cache, index_block_table, block_table, request,
                       position, k_scale, v_scale, sm_scale)  # fmt: skip


class MiniMaxM3MsaPrefillReference(_MsaReference):
    def reference(self, *, q, index_q, index_k_cache, k_cache, v_cache, index_block_table, block_table, query_start,
                  seq_lens, k_scale, v_scale, sm_scale=128**-0.5, **_):  # fmt: skip
        """The prefill rows: each request's rows, the last of its tokens."""
        request, position = _prefill_rows(query_start, seq_lens, q.shape[0])
        return _attend(q, index_q, index_k_cache, k_cache, v_cache, index_block_table, block_table, request,
                       position, k_scale, v_scale, sm_scale)  # fmt: skip
