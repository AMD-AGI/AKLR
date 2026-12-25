# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from itertools import pairwise
from typing import Any

import torch

from aklr.core.operator import Correctness, Reference, SNRCriterion, ToleranceCriterion
from aklr.core.operator.criteria import BF16_TOLERANCE, FP16_TOLERANCE, FP32_TOLERANCE

FP8_SNR = SNRCriterion(min_db=30)  # of values a softmax of scores from fp8 weighs, as mla_decode_fwd's
FP8_LSE_TOLERANCE = ToleranceCriterion(atol=1e-3, rtol=1e-3)

LANE_BYTES = 16  # of a head's values the cache of paged attention keeps together


def _values(cache: torch.Tensor) -> torch.Tensor:
    """The cache, one of 8 bits as bytes: torch does not index fp8 on every device."""
    return cache.view(torch.uint8) if cache.dtype.itemsize == 1 else cache


def _scaled(values: torch.Tensor, scale: torch.Tensor | None) -> torch.Tensor:
    return values.float() if scale is None else values.float() * scale


def _read_works(
    work_indptr: torch.Tensor, work_info_set: torch.Tensor
) -> list[tuple[int, int, slice, slice, slice]]:
    """Each work: its sequence, its first row of the partials or -1, its rows of Q, its entries of
    kv_page_indices and its query heads.
    """
    works = work_info_set[int(work_indptr[0]) : int(work_indptr[-1])].tolist()
    return [
        (
            sequence,
            place,
            slice(q_start, q_end),
            slice(kv_start, kv_end),
            slice(heads & 0xFFFF, heads >> 16 & 0xFFFF),
        )
        for sequence, place, q_start, q_end, kv_start, kv_end, _, heads in works
    ]


def _keep(
    tensors: dict[str, Any], expected: dict[str, Any], written: dict[str, torch.Tensor]
) -> dict[str, Any]:
    """The tensors with what is not written at zero. One of a wrong shape is left as it is."""
    kept = {
        name: tensors[name].where(mask, 0)
        for name, mask in written.items()
        if tensors[name].shape == expected[name].shape
    }
    return tensors | kept


class PaFwdReference(Reference):
    """Attention in float32, sequence by sequence, over the tokens its row of the block table names."""

    criteria = {"out": {torch.bfloat16: BF16_TOLERANCE, torch.float16: FP16_TOLERANCE}}

    def run(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        block_tables: torch.Tensor,
        context_lens: torch.Tensor,
        block_tables_stride0: int,
        max_qlen: int = 1,
        K_QScale: torch.Tensor | None = None,
        V_QScale: torch.Tensor | None = None,
        qo_indptr: torch.Tensor | None = None,
        high_precision: int | None = 1,
    ) -> torch.Tensor:
        out = torch.zeros_like(Q)
        block_tokens, lanes = K.shape[3], K.shape[4]
        stored = torch.int8 if K.dtype == torch.uint8 else K.dtype  # uint8 holds int8's bytes
        shared = Q.shape[1] // K.shape[1]  # query heads to a head of the cache
        causal = max_qlen > 1 and qo_indptr is not None
        offsets = list(range(Q.shape[0] + 1))
        if causal and qo_indptr is not None:
            offsets = qo_indptr.tolist()
        sequences = (block_tables if max_qlen > 1 else context_lens).shape[0]
        sizes = (K.dtype.itemsize * lanes, V.dtype.itemsize * lanes, K.shape[2] * lanes, V.shape[2] * lanes)
        if (
            sizes != (LANE_BYTES, LANE_BYTES, Q.shape[2], block_tokens)
            or Q.shape[1] % K.shape[1]
            or len(offsets) != sequences + 1
        ):
            raise NotImplementedError(
                "pa_fwd has no reference for sizes that do not fit together: a workload writes lanes of 16"
                " bytes, key_chunks and value_chunks that times lanes are head_dim and block_tokens, a"
                " kv_heads that divides heads, and a query a sequence or qo_indptr's offsets for them all"
            )
        table = block_tables.as_strided(block_tables.shape, (block_tables_stride0, 1))
        for sequence, (start, end) in enumerate(pairwise(offsets)):
            length = int(context_lens[sequence])
            if start == end or length == 0:
                continue
            position = torch.arange(length, device=Q.device)
            block, slot = table[sequence][position // block_tokens].long(), position % block_tokens
            # each (tokens, heads of the cache, values)
            key = _values(K)[block, :, :, slot].view(stored).flatten(2).float()
            value = _values(V)[block, :, slot // lanes, :, slot % lanes].view(stored).float()
            if K_QScale is not None and K.dtype.itemsize == 1:
                key = key * K_QScale[block, :, slot].reshape(length, -1, 1)
            if V_QScale is not None and V.dtype.itemsize == 1:
                value = value * V_QScale[block, :, slot].reshape(length, -1, 1)
            key, value = (cache.repeat_interleave(shared, dim=1) for cache in (key, value))
            scores = torch.einsum("qhd,khd->hqk", Q[start:end].float(), key) * Q.shape[2] ** -0.5
            if causal:
                query = torch.arange(end - start, device=Q.device)[:, None]
                scores = scores.masked_fill(position > query + length - (end - start), -torch.inf)
            weights = scores.softmax(dim=-1).nan_to_num(nan=0.0)
            out[start:end] = torch.einsum("hqk,khd->qhd", weights, value).to(out.dtype)
        return out


class MlaPrefillPsReference(Reference):
    """The attention of each work of the schedule in float32, written where the work says."""

    criteria = {
        "splitData": {torch.float32: FP8_SNR},
        "splitLse": {torch.float32: FP8_LSE_TOLERANCE},
        "output": {torch.bfloat16: FP8_SNR},
    }

    def run(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        qo_indptr: torch.Tensor,
        kv_indptr: torch.Tensor,
        kv_page_indices: torch.Tensor,
        work_indptr: torch.Tensor | None,
        work_info_set: torch.Tensor | None,
        max_seqlen_q: int,
        softmax_scale: float,
        is_causal: bool,
        splitData: torch.Tensor,
        splitLse: torch.Tensor,
        output: torch.Tensor,
        q_scale: torch.Tensor | None = None,
        k_scale: torch.Tensor | None = None,
        v_scale: torch.Tensor | None = None,
    ) -> None:
        if work_indptr is None or work_info_set is None:
            raise NotImplementedError(
                "mla_prefill_ps has no reference without a schedule: a workload writes work_indptr and"
                " work_info_set as passed"
            )
        if V.dtype != K.dtype or Q.shape[1] % K.shape[1]:
            raise NotImplementedError(
                "mla_prefill_ps has no reference for V in another dtype than K, or for heads that kv_heads"
                " does not divide: a workload writes neither"
            )
        shared = Q.shape[1] // K.shape[1]  # query heads to a head of the cache
        queries_from, entries_from = qo_indptr.tolist(), kv_indptr.tolist()
        for sequence, place, rows, entries, heads in _read_works(work_indptr, work_info_set):
            pages = kv_page_indices[entries].long()
            query = _scaled(Q[rows, heads], q_scale)
            own = torch.arange(heads.start, heads.stop, device=Q.device) // shared
            key, value = (
                _scaled(_values(cache)[pages][:, own].view(cache.dtype), scale)
                for cache, scale in ((K, k_scale), (V, v_scale))
            )
            scores = torch.einsum("qhd,khd->qhk", query, key) * softmax_scale
            if is_causal:
                last_query = queries_from[sequence + 1]
                last_entry = entries_from[sequence + 1]
                to_last_query = last_query - torch.arange(rows.start, rows.stop, device=Q.device)
                to_last_entry = last_entry - torch.arange(entries.start, entries.stop, device=Q.device)
                scores = scores.masked_fill((to_last_entry < to_last_query[:, None])[:, None], -torch.inf)
            weights = scores.softmax(dim=-1).nan_to_num(nan=0.0)
            result = torch.einsum("qhk,khd->qhd", weights, value)
            if place < 0:
                output[rows, heads] = result.to(output.dtype)
            else:
                partial = slice(place, place + rows.stop - rows.start)
                splitData[partial, heads] = result
                splitLse[partial, heads] = scores.logsumexp(dim=-1)

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference's, without what no work writes: aiter's kernel may leave anything there."""
        whole, split = (
            torch.zeros(expected[name].shape[:2], dtype=torch.bool, device=expected[name].device)
            for name in ("output", "splitLse")
        )
        for _, place, rows, _, heads in _read_works(expected["work_indptr"], expected["work_info_set"]):
            if place < 0:
                whole[rows, heads] = True
            else:
                split[place : place + rows.stop - rows.start, heads] = True
        written = {"output": whole[..., None], "splitData": split[..., None], "splitLse": split}
        return super().check(_keep(actual, expected, written), _keep(expected, expected, written))


class MlaReduceReference(Reference):
    """The partials of each group merged in float32, weighed by the exponential of their lse."""

    criteria = {
        "final_output": {torch.bfloat16: BF16_TOLERANCE, torch.float16: FP16_TOLERANCE},
        "final_lse": {torch.float32: FP32_TOLERANCE},
    }

    def run(
        self,
        partial_output: torch.Tensor,
        partial_lse: torch.Tensor,
        reduce_indptr: torch.Tensor,
        reduce_final_map: torch.Tensor | None,
        reduce_partial_map: torch.Tensor,
        max_seqlen_q: int,
        num_kv_splits: int,
        final_output: torch.Tensor,
        final_lse: torch.Tensor | None = None,
    ) -> None:
        heads, columns = partial_output.shape[-2:]
        outputs, lses = partial_output.reshape(-1, heads, columns), partial_lse.reshape(-1, heads)
        places = reduce_partial_map.tolist()
        for group, (first, last) in enumerate(pairwise(reduce_indptr.tolist())):
            starts = places[first:last]
            if not starts or starts == [-1]:
                continue
            if reduce_final_map is None:
                count = starts[1] - starts[0] if len(starts) > 1 else 0
                start = group * count
            else:
                start, end = reduce_final_map[group].tolist()
                count = end - start
            rows = torch.tensor(starts, device=outputs.device)[:, None]
            rows = rows + torch.arange(count, device=outputs.device)  # (partials, queries)
            lse = lses[rows]
            merged = lse.logsumexp(dim=0)
            nothing = merged.isneginf() | merged.isnan()  # no partial saw a key
            weights = (lse - merged).exp()
            result = (weights[..., None] * outputs[rows]).sum(dim=0).masked_fill(nothing[..., None], 0.0)
            final_output[start : start + count] = result.to(final_output.dtype)
            if final_lse is not None:
                final_lse[start : start + count] = merged.masked_fill(nothing, torch.inf)
