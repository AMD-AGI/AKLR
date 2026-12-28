# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from itertools import pairwise
from typing import Any

import torch

from aklr.core.operator import Correctness, Reference
from aklr.core.operator.criteria import FP32_TOLERANCE, SNRCriterion, ToleranceCriterion

CHUNK_VALUES = 2**28  # fp32 values of KV gathered at once: 1 GB

O_SNR = SNRCriterion(min_db=30)  # aiter's own kernel is 36 to 41 dB from this reference
LSE_TOLERANCE = ToleranceCriterion(atol=1e-3, rtol=1e-3)  # of scores from fp8 q and KV

NOPE = 448  # values of a packed row before the RoPE part
SCALE_VALUES = 64  # that one scale is of


def _offsets(indptr: torch.Tensor, parts: int, length: int) -> list[int]:
    """Where each of the parts of a list begins, and where the last ends. Raises where indptr has too few, or
    the list, of this length, ends before them: a slice past its end is short, and is broadcast or read as
    if it were whole.
    """
    offsets = indptr.flatten()[: parts + 1].tolist()
    if len(offsets) <= parts or max(offsets) > length:
        raise ValueError(
            f"{parts} parts take {parts + 1} offsets of at most {length}: there are {len(offsets)}, the last"
            f" {offsets[-1:]}"
        )
    return offsets


def _unpacked(packed: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    """Rows of the packed layout as fp32 values, the RoPE part last."""
    stored = packed.view(torch.uint8)
    scales = stored[..., NOPE : NOPE + 2 * NOPE // SCALE_VALUES : 2].contiguous().view(torch.float8_e8m0fnu)
    values = stored[..., :NOPE].contiguous().view(packed.dtype).float()
    values = values * scales.float().repeat_interleave(SCALE_VALUES, dim=-1)
    return torch.cat((values, rope.float()), dim=-1)


def _picked(packed: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    return packed.view(torch.uint8)[rows].view(packed.dtype)  # torch does not index fp8 on every device


def _attend(query: torch.Tensor, entries: torch.Tensor, sink: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The output [queries, heads, values] and the lse [queries, heads] of queries that see all entries."""
    scores = torch.einsum("qhd,kd->qhk", query, entries) * query.shape[2] ** -0.5
    lse = torch.logaddexp(scores.logsumexp(dim=-1), sink.reshape(-1))
    return (scores - lse[..., None]).exp() @ entries, lse


def _zero_unwritten_rows(
    tensors: dict[str, Any], names: tuple[str, ...], written: torch.Tensor
) -> dict[str, Any]:
    """The tensors, those named with their rows not written at zero. One of a wrong shape is left as it is."""
    kept = {
        name: tensors[name].where(written.view(-1, *[1] * (tensors[name].dim() - 1)), 0)
        for name in names
        if isinstance(tensors[name], torch.Tensor) and tensors[name].shape[:1] == written.shape
    }
    return tensors | kept


class MlaDecodeFwdReference(Reference):
    """o[t, h] = softmax(sm_scale * q[t, h] @ kv_t.T) @ kv_t[:, :d_v] and lse[t, h] the log of the
    softmax's sum, in fp32, kv_t the entries of query t's request at no later place than it, as the
    Definition places them. The schedule and the switches the definition takes at one value change
    nothing of it; logits are not asked for, so None, and lse None unless return_lse.
    """

    criteria = {
        "o": {torch.bfloat16: O_SNR},
        "logits": {torch.float32: FP32_TOLERANCE},
        "lse": {torch.float32: LSE_TOLERANCE},
    }

    def run(
        self,
        q: torch.Tensor,
        kv_buffer: torch.Tensor,
        o: torch.Tensor,
        qo_indptr: torch.Tensor,
        kv_indptr: torch.Tensor,
        kv_indices: torch.Tensor,
        sm_scale: float | None,
        q_scale: torch.Tensor,
        kv_scale: torch.Tensor,
        return_lse: bool,
        g_kv_indptr: torch.Tensor | None,
        cp_world_size: int,
        cp_rank: int,
        **unread: Any,
    ) -> tuple[None, torch.Tensor | None]:
        d_qk, d_v = q.shape[-1], o.shape[-1]
        sm_scale = d_qk**-0.5 if sm_scale is None else sm_scale
        entries = kv_buffer.reshape(-1, d_qk)
        starts, lengths = kv_indptr[:-1].long(), kv_indptr.diff().long()
        tokens = lengths if g_kv_indptr is None else g_kv_indptr.diff().long()
        queries = qo_indptr.diff().long()
        request = torch.repeat_interleave(torch.arange(queries.shape[0], device=q.device), queries)
        # where each query row sits among its request's tokens: its queries are the last of them
        place = (
            tokens[request]
            - queries[request]
            + torch.arange(q.shape[0], device=q.device)
            - qo_indptr[request]
        )
        lse = torch.full(q.shape[:2], float("-inf"), device=q.device) if return_lse else None
        longest = max(int(lengths.max()), 1)
        position = torch.arange(longest, device=q.device)
        rows_at_once = max(1, CHUNK_VALUES // (longest * d_qk))
        for rows in torch.arange(q.shape[0], device=q.device).split(rows_at_once):
            ours = request[rows]
            # [rows, longest]: whether the request has that many entries, and the row sees that one
            listed = (position < lengths[ours, None]) & (
                position * cp_world_size + cp_rank <= place[rows, None]
            )
            numbers = kv_indices[(starts[ours, None] + position).clamp(max=kv_indices.shape[0] - 1)]
            kv = entries[numbers.long()].float() * kv_scale  # [rows, longest, d_qk]
            scores = sm_scale * torch.einsum("rhd,rld->rhl", q[rows].float() * q_scale, kv)
            scores = scores.masked_fill(~listed[:, None, :], float("-inf"))
            # a row seeing no entry: zeros, lse -inf; aiter's own kernel leaves o as it was under its
            # schedule, so the Initializer makes none
            weights = scores.softmax(dim=-1).nan_to_num(nan=0.0)
            o[rows] = torch.einsum("rhl,rld->rhd", weights, kv[..., :d_v]).to(o.dtype)
            if lse is not None:
                lse[rows] = scores.logsumexp(dim=-1)
        return None, lse


class MlaDecodeFwdV4NmReference(Reference):
    """The attention from its definition in fp32, request by request, over the unpacked rows. What a kernel
    leaves in scratch is not compared.
    """

    criteria = {
        "output": {torch.bfloat16: O_SNR},
        "logits": {},
        "attn_lse": {},
        "partial_output": {torch.bfloat16: O_SNR},
        "partial_lse": {},
    }

    def run(
        self,
        q: torch.Tensor,
        qrope: torch.Tensor,
        kv_buffer: torch.Tensor,
        kvrope: torch.Tensor,
        output: torch.Tensor,
        qo_indptr: torch.Tensor,
        kv_indptr: torch.Tensor,
        kv_page_indices: torch.Tensor,
        max_seqlen_q: int,
        sink: torch.Tensor,
        **unread: Any,
    ) -> tuple[torch.Tensor, None]:
        columns = q.shape[-1]
        rope_values = columns - NOPE
        cache, rope = kv_buffer.reshape(-1, columns), kvrope.reshape(-1, rope_values)
        query_rope = qrope.reshape(*q.shape[:-1], rope_values)
        indices = kv_page_indices.flatten()
        requests = qo_indptr.shape[0] - 1
        queries = _offsets(qo_indptr, requests, min(q.shape[0], output.shape[0]))
        listed = _offsets(kv_indptr, requests, indices.shape[0])
        for (start, end), (first, last) in zip(pairwise(queries), pairwise(listed), strict=True):
            entries = indices[first:last].long()
            query = _unpacked(q[start:end], query_rope[start:end])
            values = _unpacked(_picked(cache, entries), rope[entries])
            output[start:end] = _attend(query, values, sink)[0].to(output.dtype)
        return output[:, None], None

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference's, of the output's rows whose query has an entry. The first tensor returned is judged
        where it is of one part, the output again; of more, it is scratch.
        """
        scratch = dict.fromkeys(("logits", "attn_lse", "partial_lse"))
        if actual["partial_output"].shape[1:2] != (1,):
            scratch["partial_output"] = None
        queries = expected["qo_indptr"].diff()
        read = expected["kv_indptr"].flatten()[: queries.shape[0] + 1].diff() > 0
        written = torch.zeros(expected["output"].shape[0], dtype=torch.bool, device=read.device)
        first = int(expected["qo_indptr"][0])
        written[first : first + int(queries.sum())] = read.repeat_interleave(queries)
        names = ("output", "partial_output")
        return super().check(
            *(_zero_unwritten_rows(tensors | scratch, names, written) for tensors in (actual, expected))
        )


class MlaDecodeFwdV4NmPsReference(Reference):
    """The attention from its definition in fp32, query by query, over the unpacked rows."""

    criteria = {"out": {torch.bfloat16: O_SNR}, "lse": {torch.float32: LSE_TOLERANCE}}

    def run(
        self,
        q_packed: torch.Tensor,
        q_rope: torch.Tensor,
        kv_packed: torch.Tensor,
        kv_rope: torch.Tensor,
        kv_indptr: torch.Tensor,
        kv_page_indices: torch.Tensor,
        sink: torch.Tensor,
        workspace: object = None,
        out: torch.Tensor | None = None,
        return_lse: bool = False,
        lse: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        rows, heads, columns = q_packed.shape
        rope_values = columns - NOPE
        cache, rope = kv_packed.reshape(-1, columns), kv_rope.reshape(-1, rope_values)
        query_rope = q_rope.reshape(rows, heads, rope_values)
        indices = kv_page_indices.flatten()
        if out is None:
            out = torch.zeros(rows, heads, columns, dtype=torch.bfloat16, device=q_packed.device)
        if lse is None or not return_lse:  # one given is then not written
            lse = torch.zeros(rows, heads, device=q_packed.device)
        totals = lse.view(rows, heads)
        for row, (start, end) in enumerate(pairwise(_offsets(kv_indptr, rows, indices.shape[0]))):
            if start == end:
                continue
            entries = indices[start:end].long()
            query = _unpacked(q_packed[row : row + 1], query_rope[row : row + 1])
            result, total = _attend(query, _unpacked(_picked(cache, entries), rope[entries]), sink)
            out[row], totals[row] = result[0].to(out.dtype), total[0]
        return (out, lse) if return_lse else out

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference's, without the rows of a query of no entry, which are not written."""
        rows = expected["q_packed"].shape[0]
        written = expected["kv_indptr"].flatten()[: rows + 1].diff() > 0
        names = ("out", "lse")
        return super().check(
            _zero_unwritten_rows(actual, names, written), _zero_unwritten_rows(expected, names, written)
        )
