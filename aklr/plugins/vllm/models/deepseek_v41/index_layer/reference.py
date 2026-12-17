# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the contract says, in torch, in float32: deepseek_v41_mono_layer's reference on each row's top-k, which the
indexer selects first, as vLLM's ROCm MXFP4 indexer computes it (``rocm_paged_mxfp4_indexer``): the index query
through the indexer's wq_b to bf16, its rope dims turned to bf16, in MXFP4 (``q_rope_mxfp4_quant``); the head
weights weights_proj's to bf16 times 2^-6; the scores of the decoded keys, summed over heads of relu(q . k) w; the
top-512 by score.

The check takes the launch's selection where it is the reference's, or where it differs in near ties only (each
taken key scoring at least the reference's 512th less a width): the layer's outputs are then the reference's on the
launch's own selection, which every rank takes alike (the selection reads shared inputs only)."""

import torch

from aklr.plugins.vllm.models.deepseek_v41.mono_layer.reference import (
    TOPK,
    MonoLayerReference,
    _bf,
    _ceil_exp,
    _cos_sin,
    _front,
    _mx_weight,
    _mxfp8,
    _pow2,
    _rope,
)

__all__ = [
    "CANDIDATE_BLOCK",
    "CANDIDATES",
    "DENSE_KEYS",
    "INDEX_DIM",
    "INDEX_HEADS",
    "MAX_KEYS",
    "ROWS",
    "IndexLayerReference",
]

INDEX_HEADS, INDEX_DIM = 32, 128
ROWS = 6  # a verify step's rows: DSpark's five drafts and the bonus row
MAX_KEYS = 32768  # a row's keys at most: vLLM's max_model_len at compress ratio 1
DENSE_KEYS = 16384  # a row sees every key up to this many, else its candidate blocks' alone
CANDIDATES, CANDIDATE_BLOCK = 2048, 8  # the earlier layer's top-2048 blocks of 8 keys
_ROPE_DIM = 64  # the index heads' dims RoPE leaves; the rest it turns, GPT-J style
_WEIGHT_SCALE = 2.0**-6  # softmax scale 128^-0.5 times the head scale 32^-0.5, exact in f32
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
# a row's top-512 near a tie, relative to its top score. A query's bf16 qr a step off moves its MXFP8 codes, and so
# every head's score of a key, past a code step of the reference's: vLLM's own selection on the op's inputs (the
# baseline: its K1's qr, its MXFP8 GEMM, MXFP4 query and MQA logits) takes keys down to 0.154 of the top score below
# the k-th, and pool blocks down to 0.103 below the 2048-th, on the validator's draws of the index, compress-index and
# candidate layers' workloads whose x is whole (72 draws); the launch's own query, 0.074
_SELECT_WIDTH = 3 * 2.0**-4


def _mxfp4(x):
    """x [..., 128] through aiter's MXFP4, dequantized: a 32-group's E8M0 code e the ceiling exponent of max(amax,
    6 2^-126) * f32(1 / 6), each value's E2M1 code of value 2^(127 - e) (RNE, saturating at 6)."""
    groups = x.unflatten(-1, (-1, 32))
    sixth = torch.tensor(1 / 6, dtype=torch.float32, device=x.device)
    code = _ceil_exp(groups.abs().amax(-1, keepdim=True).clamp(min=6 * 2.0**-126) * sixth)
    scaled = (groups * _pow2(254 - code)).clamp(-6, 6)
    magnitude = scaled.abs()
    step = torch.where(magnitude < 2, 0.5, torch.where(magnitude < 4, 1.0, 2.0))
    grid = torch.where(scaled < 0, -1.0, 1.0) * torch.round(magnitude / step) * step
    return (grid * _pow2(code)).flatten(-2)


def _key_bytes(cache, slots):
    """(value bytes, E8M0 code bytes) offsets [len(slots), 64] / [len(slots), 4] of aiter's MXFP4 keys at slots
    (each >= 0) within their pages, and the pages [len(slots), 1]."""
    page = cache.shape[1]
    slots = slots.long()
    at, e = (slots // page)[:, None], (slots % page)[:, None]
    run, lane = e // 32, e % 32
    b = torch.arange(INDEX_DIM // 2, device=slots.device)
    s = torch.arange(INDEX_DIM // 32, device=slots.device)
    values = run * 2048 + (b // 16) * 512 + lane * 16 + b % 16
    codes = page * 64 + run * 128 + (s % 2) * 64 + lane * 2 + s // 2
    return values, codes, at


def _key_values(cache, slots):
    """[len(slots), 128] float32: aiter's MXFP4 keys at slots (each >= 0) decoded, and their 32-groups' scales."""
    flat = cache.reshape(cache.shape[0], -1)
    values, codes, at = _key_bytes(cache, slots.to(flat.device))
    table = torch.tensor(_E2M1, device=flat.device)
    v = flat[at, values].long()
    decoded = torch.stack((table[v & 15], table[v >> 4]), dim=-1).flatten(-2)
    scales = _pow2(flat[at, codes]).repeat_interleave(32, -1)
    return decoded * scales, scales


def _keys(call, n, cache=None):
    """[n, 128] float32: the request's first n index keys decoded from aiter's MXFP4 pages (``cache``, else the
    call's)."""
    cache = call["index_k"] if cache is None else cache
    i = torch.arange(n, device=cache.device)
    page = cache.shape[1]
    slots = call["index_block_table"][0].long().to(cache.device)[i // page] * page + i % page
    return _key_values(cache, slots)[0]


def _visible(call, t, n):
    """The keys row t sees of its first n: every one up to DENSE_KEYS, else its candidate blocks' (ids under
    ceil(n / 8))."""
    seen = torch.ones(n, dtype=torch.bool, device=call["candidates"].device)
    if n > DENSE_KEYS:
        blocks = torch.zeros(
            (n + CANDIDATE_BLOCK - 1) // CANDIDATE_BLOCK, dtype=torch.bool, device=seen.device
        )
        ids = call["candidates"][t].long()
        blocks[ids[ids < len(blocks)]] = True
        seen = blocks.repeat_interleave(CANDIDATE_BLOCK)[:n]
    return seen


def _selection(calls, rank, ratio=1, cache=None):
    """(topk_indices, scores) of rank's call: each row's top-TOPK keys by index score (every key, in
    order, for a row seeing TOPK or fewer), -1 past them; its scores, -inf at the keys it does not see. A row at
    position p sees (p + 1) // ratio keys of the index cache (``cache``, else the call's); with candidates (ratio 1)
    past DENSE_KEYS, its candidate blocks' alone."""
    call = calls[rank]
    seam, _, _, qr = _front(calls, rank)
    q = _bf(_mxfp8(qr) @ _mx_weight(call["index_wqb"], call["index_wqb_scale"]).T).unflatten(
        -1, (INDEX_HEADS, -1)
    )
    cos, sin = _cos_sin(call["cos_sin"], call["positions"])
    turned = _bf(_rope(q[..., _ROPE_DIM:], cos[:, None], sin[:, None]))
    q = _mxfp4(torch.cat((q[..., :_ROPE_DIM], turned), dim=-1))
    weights = _bf(seam[4] @ call["index_weights_proj"].float().T) * _WEIGHT_SCALE
    lens = ((call["positions"].long() + 1) // ratio).tolist()
    keys = _keys(call, max(lens), cache).to(q.device)
    rows = len(lens)
    topk = torch.full((rows, TOPK), -1, dtype=torch.int32, device=q.device)
    scores = torch.full((rows, keys.shape[0]), float("-inf"), device=q.device)
    for t, n in enumerate(lens):
        row = (torch.relu(q[t] @ keys[:n].T) * weights[t, :, None]).sum(0)
        if "candidates" in call:
            row = torch.where(_visible(call, t, n), row, float("-inf"))
        scores[t, :n] = row
        if n <= TOPK:
            topk[t, :n] = torch.arange(n, device=q.device)
            continue
        topk[t] = scores[t, :n].topk(TOPK).indices
    return topk, scores


def _selection_failure(got, expected):
    """Why the launch's selection got [rows, TOPK] is not one the contract allows, or None; and whether it is the
    reference's: each row's keys distinct, as many as the reference's, -1 past them, each one the row sees, the
    reference's set or each key scoring at least its TOPK-th less the near tie's width."""
    want, scores = expected["topk_indices"].long(), expected["scores"]
    same = True
    for t in range(got.shape[0]):
        n = int((want[t] >= 0).sum())
        mine = got[t].long()
        if int((mine >= 0).sum()) != n or (mine[n:] != -1).any():
            return f"row {t}: {int((mine >= 0).sum())} keys, want {n}", False
        cols = mine[:n]
        if cols.unique().numel() != n or (cols >= scores.shape[1]).any():
            return f"row {t}: a key twice or past its keys", False
        if torch.equal(cols.sort().values, want[t, :n].sort().values):
            continue
        same = False
        row = scores[t]
        seen = row[torch.isfinite(row)]
        floor = row[want[t, :n]].min() - _SELECT_WIDTH * seen.abs().max()
        if not (row[cols] >= floor).all():
            return f"row {t}: a key below the near tie", False
    return None, same


class IndexLayerReference(MonoLayerReference):
    """The layer on every rank: each rank's selection, then deepseek_v41_mono_layer's reference at ratio 1 on it."""

    def reference(self, calls, rank):
        selections = [_selection(calls, r) for r in range(len(calls))]
        layered = [{**c, "ratio": 1, "topk_indices": s[0]} for c, s in zip(calls, selections, strict=True)]
        expected = dict(super().reference(layered, rank))
        topk, scores = selections[rank]
        # the launch's selection, where it differs in near ties: the layer on it (every rank's alike)
        expected["layer_on"] = lambda taken: super(IndexLayerReference, self).reference(
            [{**c, "topk_indices": taken.to(c["positions"].device)} for c in layered], rank
        )
        return expected | {"topk_indices": topk, "scores": scores}

    def check(self, outputs, expected, schema):
        why, same = _selection_failure(outputs["topk_indices"], expected)
        if why is not None:
            return {"topk_indices": why}
        if not same:
            expected = {**expected, **expected["layer_on"](outputs["topk_indices"])}
        return super().check({**outputs, "topk_indices": expected["topk_indices"]}, expected, schema)
