# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The decode step's indexer from vLLM's rule, in torch. Its preparation byte by byte: each key's MXFP4 record in its
slot of the index cache, the top-k rows reset, the queries' MXFP4 values and scales, and the float32 head weights. And
the whole indexer of a step of decodes alone: the keys stored, each row's float32 scores of its sequence's keys on
this rank from the MXFP4 queries and the cache's pages, and the row's top-k keys with their scores."""

from __future__ import annotations

from typing import TYPE_CHECKING

from aklr.core.contract.reference import OpReference
from aklr.core.contract.semantics import to_float32

if TYPE_CHECKING:
    from torch import Tensor

__all__ = [
    "HEAD_DIM",
    "HEAD_SLOTS",
    "KEYS_PER_PAGE",
    "KEY_BYTES",
    "MXFP4_GROUP",
    "SCALE_FLOOR",
    "SCORE_ABSOLUTE_TOLERANCE",
    "SCORE_RELATIVE_TOLERANCE",
    "KimiK3Fp4IndexerDecodePrepReference",
    "KimiK3Fp4IndexerDecodeReference",
    "mxfp4_quantized",
]

# An index head and key: 128 values, four MXFP4 groups of 32
HEAD_DIM = 128
MXFP4_GROUP = 32
# Keys of a page of the index cache, and a key's bytes in it: 64 of E2M1 values, 4 E8M0 scales
KEYS_PER_PAGE = 64
KEY_BYTES = HEAD_DIM // 2 + HEAD_DIM // MXFP4_GROUP
# The head slots of a row's query scales (aiter's 16 x 4 tile): the ones past the heads hold 0
HEAD_SLOTS = 64
# The scale's floor before its power-of-two round-up (vLLM's _quantize)
SCALE_FLOOR = 1e-4
# A score against the reference's: within SCORE_ABSOLUTE_TOLERANCE + SCORE_RELATIVE_TOLERANCE * the sum over heads of
# |weight| * (|query| . |key|), the magnitude its float32 sums round at (128 products a head: 127 * 2^-24 of it at
# most, whatever the order)
SCORE_RELATIVE_TOLERANCE = 2.0**-16
SCORE_ABSOLUTE_TOLERANCE = 2.0**-100

_GROUPS = HEAD_DIM // MXFP4_GROUP
_GROUP_BYTES = MXFP4_GROUP // 2
# a page's bytes: the values of its keys group by group, then their scales
_VALUE_BYTES = _GROUPS * KEYS_PER_PAGE * _GROUP_BYTES
# E2M1 codes 1..7 begin past these: the midpoints, a tie to the even code (> keeps it below, >= lifts it)
_CODE_STEPS = (
    (0.25, False),
    (0.75, True),
    (1.25, False),
    (1.75, True),
    (2.5, False),
    (3.5, True),
    (5.0, False),
)


def mxfp4_quantized(x: Tensor) -> tuple[Tensor, Tensor]:
    """``x`` (float32, last dim a multiple of 32) as vLLM's ``_quantize`` stores it: (the E2M1 codes two a byte, the
    lower nibble first, [..., n / 2] uint8; each group's E8M0 scale byte, [..., n / 32] uint8). Per 32 values the
    scale is 2^ceil(log2(max(amax / 6, 1e-4))), in float32 with its biased exponent at most 254, that exponent the
    scale byte; each value / scale takes the nearest E2M1 code (0, 0.5, 1, 1.5, 2, 3, 4, 6), a tie the even code, and
    the sign bit (8) where it is negative and its code is not 0."""
    import torch

    groups = x.unflatten(-1, (-1, MXFP4_GROUP))
    scale = torch.clamp(groups.abs().amax(dim=-1, keepdim=True) / 6.0, min=SCALE_FLOOR)
    bits = scale.view(torch.int32)
    exponent = (((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0)).clamp(max=254)
    scaled = groups / (exponent << 23).view(torch.float32)
    magnitude = scaled.abs()
    code = torch.zeros_like(magnitude, dtype=torch.uint8)
    for step, inclusive in _CODE_STEPS:
        code += (magnitude >= step) if inclusive else (magnitude > step)
    code |= ((scaled < 0) & (code != 0)).to(torch.uint8) << 3
    packed = code[..., 0::2] | (code[..., 1::2] << 4)
    return packed.flatten(-2), exponent.squeeze(-1).to(torch.uint8)


def _stored(cache: Tensor, keys: Tensor, slots: Tensor) -> Tensor:
    """The cache's pages [n_pages, 64, 68] with ``keys`` stored: key i quantized into slot ``slots[i]``, nothing for
    a negative slot; a dense copy (the call's cache is not written)."""
    import torch

    device = cache.device
    pages = cache.clone(memory_format=torch.contiguous_format)
    page_bytes = pages.view(pages.shape[0], KEYS_PER_PAGE * KEY_BYTES)
    stored = slots >= 0
    values, scales = mxfp4_quantized(keys.float()[stored])  # [stored, 64], [stored, 4]
    page = slots[stored].long() // KEYS_PER_PAGE
    offset = slots[stored].long() % KEYS_PER_PAGE
    group = torch.arange(_GROUPS, device=device)
    # group g's 16 bytes of the key at offset o: g * 1024 + o * 16 .. + 15
    value_at = (
        group[None, :, None] * (KEYS_PER_PAGE * _GROUP_BYTES)
        + offset[:, None, None] * _GROUP_BYTES
        + torch.arange(_GROUP_BYTES, device=device)
    )
    page_bytes[page[:, None, None], value_at] = values.unflatten(1, (_GROUPS, _GROUP_BYTES))
    # its scale: past the values, group g's 64 in aiter's transposed 16 x 4 order
    scale_at = (
        _VALUE_BYTES + group[None, :] * KEYS_PER_PAGE + (offset[:, None] % 16) * 4 + offset[:, None] // 16
    )
    page_bytes[page[:, None], scale_at] = scales
    return pages


class KimiK3Fp4IndexerDecodePrepReference(OpReference):
    def reference(self, *, q, keys, slots, weights, cache, indices, weight_scale, **_):
        """q_payload, q_scales and q_weights, and cache and indices as the call leaves them."""
        import torch

        device = q.device
        n_rows, n_heads = q.shape[:2]
        q_payload, head_scales = mxfp4_quantized(q.float())  # [rows, heads, 64], [rows, heads, 4]
        # head h's scale of group g at [row, 0, g, h % 16, h // 16]; the slots of no head stay 0
        q_scales = torch.zeros((n_rows, 1, _GROUPS, 16, HEAD_SLOTS // 16), dtype=torch.uint8, device=device)
        head = torch.arange(n_heads, device=device)
        q_scales[:, 0][:, :, head % 16, head // 16] = head_scales.transpose(1, 2)
        q_weights = weights.float() * torch.tensor(weight_scale, dtype=torch.float32, device=device)

        return {
            "q_payload": q_payload,
            "q_scales": q_scales,
            "q_weights": q_weights,
            "cache": _stored(cache, keys, slots),
            "indices": torch.full_like(indices, -1),
        }


def _decoded(payload: Tensor, scales: Tensor) -> Tensor:
    """MXFP4 values in float32, exactly: ``payload`` [..., n / 2] E2M1 codes two a byte, ``scales`` [..., n / 32]
    E8M0 bytes, a group of 32 values times 2^(scale byte - 127)."""
    values = to_float32(payload, "float4_e2m1").unflatten(-1, (-1, MXFP4_GROUP))
    return (values * to_float32(scales, "float8_e8m0")[..., None]).flatten(-2)


def _page_keys(pages: Tensor) -> Tensor:
    """The keys of ``pages`` [n, 64, 68] decoded, [n * 64, 128] float32: key o of a page at row page * 64 + o."""
    import torch

    page_bytes = pages.reshape(pages.shape[0], KEYS_PER_PAGE * KEY_BYTES)
    payload = page_bytes[:, :_VALUE_BYTES].reshape(-1, _GROUPS, KEYS_PER_PAGE, _GROUP_BYTES)
    slot = torch.arange(KEYS_PER_PAGE, device=pages.device)
    # a group's 64 scales in aiter's transposed 16 x 4 order: key o's at (o % 16) * 4 + o // 16
    scales = page_bytes[:, _VALUE_BYTES:].reshape(-1, _GROUPS, KEYS_PER_PAGE)[
        ..., (slot % 16) * 4 + slot // 16
    ]
    keys = _decoded(payload.permute(0, 2, 1, 3).flatten(-2), scales.permute(0, 2, 1))
    return keys.reshape(-1, HEAD_DIM)


class KimiK3Fp4IndexerDecodeReference(OpReference):
    def reference(self, *, q, keys, slots, weights, cache, block_table, row_ends, indices, weight_scale, **_):
        """indices and scores, and cache as the call leaves it. A row of at most topk keys: its keys in order, then
        -1 and -inf. A row of more: its topk highest-scoring keys by descending score, a tie to the lower key. For
        check: scores_by_key, each row's score of every key of its sequence's live pages (-inf from its end on),
        scores_magnitude, the sum over heads of |weight| * (|query| . |key|) beside it, and row_keys, each row's
        key count."""
        import torch

        device = q.device
        n_rows, topk = q.shape[0], indices.shape[1]
        n_seqs, n_table_pages = block_table.shape
        per_seq = n_rows // n_seqs
        pages = _stored(cache, keys, slots)
        queries = _decoded(*mxfp4_quantized(q.float()))  # [rows, heads, 128]
        head_weights = weights.float() * torch.tensor(weight_scale, dtype=torch.float32, device=device)
        ends = row_ends.long().clamp(0, KEYS_PER_PAGE * n_table_pages)
        width = int(-(-int(ends.max()) // KEYS_PER_PAGE) * KEYS_PER_PAGE) if n_rows else 0
        by_key = torch.full((n_rows, max(width, 1)), -torch.inf, dtype=torch.float32, device=device)
        magnitude = torch.zeros_like(by_key)
        for seq in range(n_seqs):
            rows = slice(seq * per_seq, (seq + 1) * per_seq)
            live = -(-int(ends[rows].max()) // KEYS_PER_PAGE)
            if not live:
                continue
            table = block_table[seq, :live].long().clamp(0, pages.shape[0] - 1)
            seq_keys = _page_keys(pages[table])  # [live * 64, 128]
            totals = torch.zeros((per_seq, live * KEYS_PER_PAGE), dtype=torch.float32, device=device)
            sizes = torch.zeros_like(totals)
            for head in range(queries.shape[1]):
                weight = head_weights[rows, head, None]
                totals += (queries[rows, head] @ seq_keys.T).relu_() * weight
                sizes += (queries[rows, head].abs() @ seq_keys.abs().T) * weight.abs()
            column = torch.arange(live * KEYS_PER_PAGE, device=device)
            by_key[rows, : live * KEYS_PER_PAGE] = totals.masked_fill_(column >= ends[rows, None], -torch.inf)
            magnitude[rows, : live * KEYS_PER_PAGE] = sizes
        column = torch.arange(topk, device=device)
        out = torch.where(column < ends[:, None], column, -1)
        values = torch.full((n_rows, topk), -torch.inf, dtype=torch.float32, device=device)
        short = min(topk, by_key.shape[1])
        values[:, :short] = by_key[:, :short]
        full = ends > topk
        if bool(full.any()):
            ranked = by_key[full].argsort(dim=-1, descending=True, stable=True)[:, :topk]
            out[full] = ranked
            values[full] = by_key[full].gather(-1, ranked)
        return {
            "indices": out.to(indices.dtype),
            "scores": values,
            "cache": pages,
            "scores_by_key": by_key,
            "scores_magnitude": magnitude,
            "row_keys": ends,
        }

    def check(self, outputs, expected, schema):
        """``OpReference.check`` once each reported score within the scores' tolerance of the reference's score of
        its key (SCORE_ABSOLUTE_TOLERANCE + SCORE_RELATIVE_TOLERANCE * the key's magnitude) stands for it: a kernel
        sums a head's products and the heads in another order than the reference's. A row of at most topk keys must
        hold every key in order, then -1 and -inf. A row of more holds its topk keys in any order (as vLLM's top-k
        leaves them): both sides are put in one order, by descending reference score, then by key, and the keys
        that differ from the reference's there stand for them where scores within each key's own tolerance can rank
        every key the row takes in place of one at least as high as every key it leaves out (a key tying the row's
        topk-th may take its place), in a row whose keys are distinct and among its own. A score off its own key's
        reference score by more than that key's tolerance fails, whatever its place."""
        import torch

        by_key, magnitude, ends = (
            expected["scores_by_key"],
            expected["scores_magnitude"],
            expected["row_keys"],
        )
        ids, got = outputs["indices"].long(), outputs["scores"].float()
        want_ids, want = expected["indices"].long(), expected["scores"]
        topk, n = ids.shape[1], by_key.shape[1]
        full = (ends > topk)[:, None]
        known = (ids >= 0) & (ids < ends[:, None])
        key = ids.clamp(0, n - 1)
        own = by_key.gather(-1, key).masked_fill(~known, -torch.inf)
        tolerance = SCORE_ABSOLUTE_TOLERANCE + SCORE_RELATIVE_TOLERANCE * magnitude
        bound = tolerance.gather(-1, key)
        # a full row in one order: by descending reference score, then by key; its unknown ids last
        by_id = torch.where(known, ids, n).argsort(dim=-1, stable=True)
        order = by_id.gather(-1, own.gather(-1, by_id).argsort(dim=-1, descending=True, stable=True))
        order = torch.where(full, order, torch.arange(topk, device=ids.device).expand_as(ids))
        ids, got, own, bound, known = (t.gather(-1, order) for t in (ids, got, own, bound, known))
        ordered = ids.sort(-1).values
        distinct = (ordered[:, 1:] != ordered[:, :-1]).all(-1, keepdim=True)
        # a full row's keys that are not the reference's stand for the ones they displace where scores within each
        # key's own tolerance can rank them so: every key taken in place of one is, at its score's highest, at
        # least every displaced key at its lowest
        chosen = torch.zeros_like(by_key, dtype=torch.int32).scatter_add_(
            -1, want_ids.clamp(0, n - 1), (want_ids >= 0).to(torch.int32)
        )
        taken = torch.zeros_like(chosen).scatter_add_(-1, ids.clamp(0, n - 1), known.to(torch.int32))
        added, displaced = (taken > 0) & (chosen == 0), (chosen > 0) & (taken == 0)
        lowest_added = torch.where(added, by_key + tolerance, torch.inf).amin(-1, keepdim=True)
        highest_displaced = torch.where(displaced, by_key - tolerance, -torch.inf).amax(-1, keepdim=True)
        tied = full & distinct & known & (lowest_added >= highest_displaced)
        same = (ids == want_ids) | tied
        # a score stands for the reference's where it is its own key's within the bound; -inf where there is no key
        close = torch.where(known, (got - own).abs() <= bound, got == own)
        failures = super().check(
            {
                **outputs,
                "indices": torch.where(tied, want_ids, ids).to(outputs["indices"].dtype),
                "scores": torch.where(same & close, want, got).to(outputs["scores"].dtype),
            },
            expected,
            schema,
        )
        # a score off its own key's is wrong even where it happens to equal the reference's score at its place
        if not bool(close.all()):
            failures.setdefault(
                "scores",
                f"{int((~close).sum())} scores off their own keys' reference scores past the tolerance",
            )
        return failures
