# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""sglang 1.0.0's DCP top-k tail (dcp_global_slots_kernel<8> followed by dcp_localize_compact) in torch:
sglang's exact threshold (11-bit digits of k - kmin, early stop when the digit bin holds the rank),
its thread-order emit and tie selection, and this rank's winners compacted to local KV slots."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["DsaDcpSelectCompactReference"]

_THREADS = 1024
_U32 = 0xFFFFFFFF
_SIGN = 0x80000000
_U31 = 0x7FFFFFFF


def _ordered_keys(scores: torch.Tensor) -> torch.Tensor:
    """sglang's dcp_topk_hip.cuh ordered_key as int64 u32 values: larger float -> larger key."""
    bits = scores.contiguous().view(torch.int32).to(torch.int64) & _U32
    return torch.where((bits & _SIGN) != 0, (~bits) & _U32, bits | _SIGN)


def _threshold(keys: list[int], topk: int) -> tuple[int, int, int, int]:
    """sglang's select_threshold over valid ordered keys ``keys``: (kmin, shift, prefix, remaining)."""
    cnt = len(keys)
    if cnt == 0:
        return 0, 32, 0, 0
    lo, hi = min(keys), max(keys)
    if cnt <= topk:
        return lo, 32, 0, cnt
    remaining = topk
    rng = (hi - lo) & _U32
    shift = 0 if rng == 0 else rng.bit_length()
    prefix = 0
    while shift > 0:
        width = min(11, shift)
        s = shift - width
        mask = (1 << width) - 1
        bins = {}
        for k in keys:
            u = (k - lo) & _U32
            hb = 0 if shift >= 32 else u >> shift
            if hb == prefix:
                digit = (u >> s) & mask
                bins[digit] = bins.get(digit, 0) + 1
        above = 0
        digit = in_digit = 0
        for b in range(mask, -1, -1):
            c = bins.get(b, 0)
            if above < remaining <= above + c:
                digit, in_digit = b, c
                break
            above += c
        prefix = ((prefix << width) | digit) & _U32
        remaining -= above
        shift = s
        if in_digit == remaining or s == 0:
            break
    return lo, shift, prefix, remaining


def _high(k: int, kmin: int, shift: int) -> int:
    u = (k - kmin) & _U32
    return 0 if shift >= 32 else u >> shift


class DsaDcpSelectCompactReference(OpReference):
    def reference(self, *, scores, positions, global_lens, page_table, page_size, rank, **_) -> dict:
        world, rows, topk = scores.shape
        span = page_size * world
        device = scores.device
        out = torch.full((rows, topk), -1, dtype=torch.int32, device=device)
        counts = torch.zeros(rows, dtype=torch.int32, device=device)
        flat = scores.permute(1, 0, 2).reshape(rows, world * topk)
        ordered = _ordered_keys(flat).cpu().tolist()
        positions_cpu = positions.cpu().tolist()
        page_table_cpu = page_table.cpu().tolist()
        global_lens_cpu = global_lens.cpu().tolist()
        per_thread = world * topk // _THREADS
        # sglang's CandidateKeys for_each order: c = j * 1024 + tid, thread tid then j
        thread_order = [
            c for tid in range(_THREADS) for j in range(per_thread) for c in (j * _THREADS + tid,)
        ]
        for row in range(rows):
            gl = int(global_lens_cpu[row])
            valid = []
            for r in range(world):
                n = min((gl + world - 1 - r) // world, topk)
                if n > 0:
                    base = r * topk
                    valid.extend(range(base, base + n))
            valid_set = set(valid)
            order = [c for c in thread_order if c in valid_set]
            if not order:
                counts[row] = 0
                continue
            keys = [ordered[row][c] for c in order]
            kmin, shift, prefix, remaining = _threshold(keys, topk)

            greater = [c for c, k in zip(order, keys) if _high(k, kmin, shift) > prefix]
            equal = [c for c, k in zip(order, keys) if _high(k, kmin, shift) == prefix]
            selected = greater + equal[:remaining]

            slots_out = []
            for c in selected:
                if c // topk != rank:
                    continue
                e = c % topk
                p = int(positions_cpu[row][e])
                page_idx = p // span
                page = int(page_table_cpu[row][page_idx])
                widened = page * span + (p % span)
                if widened % world == rank:
                    slots_out.append(widened // world)
            if slots_out:
                out[row, : len(slots_out)] = torch.tensor(slots_out, dtype=torch.int32, device=device)
            counts[row] = len(slots_out)
        return {"local_slots": out, "counts": counts}
