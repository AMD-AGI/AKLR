# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["Dsv4IndexerSourceVerifyReference"]

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_POOL_PAGE = 64
_BLOCK = 8
# keys scored at once: [rows_per_seq * heads, _KEY_CHUNK] float32 per matmul
_KEY_CHUNK = 1 << 16
# a selected key or block may rank below the cut by float32 summation order: 2^-14 of the row's largest
# |logit| covers 160 float32 additions in any order, at 2^-24 each
_ORDER_SLACK = 2.0**-14


def _e2m1(codes):
    """[..., n] bytes -> [..., 2n] float32, low nibble first."""
    table = torch.tensor(_E2M1, dtype=torch.float32, device=codes.device)
    table = torch.cat((table, -table))
    nibbles = torch.stack((codes & 0xF, codes >> 4), dim=-1).long()
    return table[nibbles].flatten(-2)


def _exp2(exponents):
    return torch.exp2(exponents.float() - 127)


def _queries(q_fp4, q_scale):
    """[rows, heads, 128] float32."""
    rows, heads = q_fp4.shape[:2]
    # [row, 0, c, h % 16, h // 16] -> [row, h, c]
    scale = q_scale[:, 0].permute(0, 3, 2, 1).reshape(rows, -1, 4)[:, :heads]
    return _e2m1(q_fp4).view(rows, heads, 4, 32).mul(_exp2(scale)[..., None]).view(rows, heads, 128)


def _keys(k_payload, k_scale, pages):
    """The 64 keys of each of ``pages``, [pages * 64, 128] float32 in slot order."""
    n = pages.shape[0]
    # [page, s, t % 4, c, t // 4, i] -> [page, s, t // 4, t % 4, c, i]: slot 8 s + t, dims 32 c + 2 i
    payload = k_payload[pages].view(n, 8, 4, 4, 2, 16).permute(0, 1, 4, 2, 3, 5)
    values = _e2m1(payload.reshape(n * _POOL_PAGE, 4, 16)).view(-1, 4, 32)
    # [page, s, c, t] -> [page, s, t, c]
    scale = k_scale[pages].view(n, 8, 4, 8).permute(0, 1, 3, 2).reshape(n * _POOL_PAGE, 4)
    return values.mul(_exp2(scale)[..., None]).view(-1, 128)


def _top_positions(scores, lengths, k):
    """Each row's k best columns below its length (every column when it has at most k), -1 after."""
    positions = torch.arange(scores.shape[1], device=scores.device)
    masked = scores.masked_fill(positions >= lengths[:, None], -torch.inf)
    width = min(k, scores.shape[1])
    ranked = masked.argsort(dim=-1, descending=True, stable=True)[:, :width]
    chosen = torch.where(lengths[:, None] <= k, positions[:width], ranked)
    chosen = torch.where(positions[:width] < lengths[:, None], chosen, -1)
    return torch.nn.functional.pad(chosen, (0, k - width), value=-1)


class Dsv4IndexerSourceVerifyReference(OpReference):
    def reference(
        self,
        *,
        q_fp4,
        q_scale,
        weights,
        k_payload,
        k_scale,
        page_table,
        seq_lens,
        rows_per_seq,
        page_indices,
        candidate_ids,
        **_,
    ):
        """The logits in float32 (each product exact, the sums in float32), the top-k of each row, its
        candidate blocks by block maximum, the newest block first. Also returns the logits, the block
        maxima, the row lengths and each row's page-table row, which ``check`` reads."""
        rows, heads = q_fp4.shape[:2]
        topk, topk_blocks = page_indices.shape[1], candidate_ids.shape[1]
        device = q_fp4.device
        seqs = rows // rows_per_seq
        lengths = seq_lens.long().view(seqs, rows_per_seq)[:, -1:] - torch.arange(
            rows_per_seq - 1, -1, -1, device=device
        )
        lengths = lengths.reshape(rows)
        tables = page_table.long().view(seqs, rows_per_seq, -1)[:, :1].expand(-1, rows_per_seq, -1)
        tables = tables.reshape(rows, -1)
        q = _queries(q_fp4, q_scale)
        w = weights.float()
        width = int(lengths.max()) if rows else 0
        logits = torch.full((rows, width), -torch.inf, dtype=torch.float32, device=device)
        for s in range(seqs):
            first, last = s * rows_per_seq, (s + 1) * rows_per_seq
            n_keys = int(lengths[last - 1])
            pages = tables[first, : -(-n_keys // _POOL_PAGE)]
            keys = _keys(k_payload, k_scale, pages)[:n_keys]
            qs = q[first:last].reshape(-1, 128)
            for lo in range(0, n_keys, _KEY_CHUNK):
                hi = min(n_keys, lo + _KEY_CHUNK)
                dots = (qs @ keys[lo:hi].T).relu().view(rows_per_seq, heads, hi - lo)
                logits[first:last, lo:hi] = (dots * w[first:last, :, None]).sum(dim=1)
        positions = torch.arange(width, device=device)
        logits = logits.masked_fill(positions >= lengths[:, None], -torch.inf)

        raw = _top_positions(logits, lengths, topk)
        pages = tables.gather(1, (raw.clamp_min(0) // _POOL_PAGE))
        slots = torch.where(raw >= 0, pages * _POOL_PAGE + raw % _POOL_PAGE, -1)

        n_blocks = -(-width // _BLOCK)
        padded = torch.nn.functional.pad(logits, (0, n_blocks * _BLOCK - width), value=-torch.inf)
        block_max = padded.view(rows, n_blocks, _BLOCK).amax(dim=-1)
        block_lens = (lengths + _BLOCK - 1) // _BLOCK
        newest = (block_lens - 1).clamp_min(0)
        block_max = block_max.scatter(1, newest[:, None], torch.inf)
        ids = _top_positions(block_max, block_lens, topk_blocks)
        return {
            "page_indices": slots.int(),
            "raw_indices": raw.int(),
            "candidate_ids": ids.int(),
            "candidate_lens": (block_lens.clamp_max(topk_blocks) * _BLOCK).int(),
            "logits": logits,
            "block_max": block_max,
            "row_lens": lengths,
            "tables": tables,
        }

    def check(self, outputs, expected, schema):
        """Each row's selections as a set: valid entries first, distinct, below its bound, as many as the
        reference's; each selected key or block ranks with the reference's selection up to float32
        summation order at the cut (``_ORDER_SLACK``); every selected key's slot through its page-table
        row; the newest block among the candidates. candidate_lens exactly."""
        failures = {}
        lengths, tables = expected["row_lens"], expected["tables"]
        raw = outputs["raw_indices"].long()
        why = _selection_errors(raw, expected["logits"], lengths)
        if why:
            failures["raw_indices"] = why
        else:
            pages = tables.gather(1, raw.clamp_min(0) // _POOL_PAGE)
            slots = torch.where(raw >= 0, pages * _POOL_PAGE + raw % _POOL_PAGE, -1)
            if not torch.equal(outputs["page_indices"].long(), slots):
                failures["page_indices"] = "a slot is not its key's page * 64 + key % 64"
        block_lens = (lengths + _BLOCK - 1) // _BLOCK
        ids = outputs["candidate_ids"].long()
        why = _selection_errors(ids, expected["block_max"], block_lens)
        newest = (block_lens - 1).clamp_min(0)
        if not why and not bool(((ids == newest[:, None]).any(dim=1) | (block_lens == 0)).all()):
            why = "a row's newest block is not among its candidates"
        if why:
            failures["candidate_ids"] = why
        if not torch.equal(outputs["candidate_lens"], expected["candidate_lens"]):
            failures["candidate_lens"] = "differs from min(blocks, topk_blocks) * 8"
        return failures


def _selection_errors(chosen, scores, lengths):
    """Why ``chosen`` [rows, k] is not a top-k of ``scores`` below ``lengths``, or ''."""
    rows, k = chosen.shape
    slots = torch.arange(k, device=chosen.device)
    valid = chosen >= 0
    count = valid.sum(dim=1)
    if not torch.equal(count, lengths.clamp_max(k)):
        return "a row selects a different number of entries"
    if not bool((valid == (slots < count[:, None])).all()):
        return "a row's -1 padding is not after its entries"
    if bool((valid & (chosen >= lengths[:, None])).any()):
        return "an entry lies past its row's bound"
    ordered = chosen.masked_fill(~valid, -1).sort(dim=1).values
    if bool(((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any()):
        return "a row selects an entry twice"
    full = lengths > k
    if bool(full.any()):
        positions = torch.arange(scores.shape[1], device=scores.device)
        masked = scores.masked_fill(positions >= lengths[:, None], -torch.inf)
        cut = masked.topk(k, dim=1).values[:, -1]
        finite = masked.masked_fill(~masked.isfinite(), 0)
        slack = finite.abs().amax(dim=1) * _ORDER_SLACK
        picked = masked.gather(1, chosen.clamp_min(0))
        low = valid & (picked < (cut - slack)[:, None]) & full[:, None]
        if bool(low.any()):
            return "an entry ranks below the row's top-k beyond float32 summation order"
    return ""
