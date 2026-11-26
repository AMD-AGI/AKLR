"""MLA prefill attention, causal, every head on its own, routed by shape.

One sequence of at most ``_SHORT_MAX_ROWS`` rows runs on the FlyDSL short-sequence kernel (``short_attn``).

One sequence of at least ``_FP8_MIN_ROWS`` rows runs on aiter's fp8 assembly MLA prefill
(``mla_prefill_ps_asm_fwd``, qk 192 / v 128) after q, k and v are rounded to float8_e4m3fn in one FlyDSL
launch (``qkv_fp8``), as the contract allows. Its persistent work list is built here per shape instead of by
aiter's planner: one item per (head, 256-row query tile) walking the tile's causal key range, dealt longest
first to the least loaded CU with a key-length plus fixed cost model, then rebalanced by moves and swaps.
Where the longest CU load is far above the mean, the longest walks are split into key pieces that write fp32
partials, and a FlyDSL launch (``split_merge``) merges them.

Any other single sequence runs on aiter's gfx950 assembly forward (``fmha_v3_varlen_fwd``, 128-row Q tiles) in
group mode, one group per 128-row Q block: group ``g`` holds the block's queries over keys ``[0, end of
block)``, causal aligned at the end, which is the block's own causal walk. Groups are ordered longest first,
and when one group per block would need more than one round of workgroups the shortest blocks are paired into
256-row groups, which the kernel's head/tail merge runs as one workgroup. The groups' real lengths and
physical row offsets are shape constants, since a single sequence starts at row 0.
"""

import functools
import heapq

import torch

from .qkv_fp8 import launcher as to_fp8
from .short_attn import launcher as short_attn
from .split_merge import descriptors, merge

_ONE_ROUND_WG = 256

# longest single sequence run on the FlyDSL short-sequence kernel
_SHORT_MAX_ROWS = 1 << 20  # kbcheck variant: the FlyDSL short kernel at every length (delivered: 1024)

_V3_BLOCK = 128
_V3_MAX_BLOCKS = 24
# 128-row blocks paired into one group, smallest first, when one group per block exceeds a round
_V3_PAIRS_OVER_ROUND = 4


# plans kept per shape: a forward's layers share one, and serving sees new lengths without end
_PLANS_KEPT = 64


@functools.lru_cache(maxsize=_PLANS_KEPT)
def _v3_plan(n_q: int, n_heads: int, n_offsets: int, device):
    """For one short sequence: the per-block groups' real offsets, their physical offsets relative to the
    sequence start, and the longest group; ``None`` otherwise."""
    if n_offsets != 2:
        return None
    n_blocks = -(-n_q // _V3_BLOCK)
    if n_blocks > _V3_MAX_BLOCKS:
        return None
    bounds = [min(_V3_BLOCK * i, n_q) for i in range(n_blocks + 1)]
    pairs = _V3_PAIRS_OVER_ROUND if n_blocks * n_heads > _ONE_ROUND_WG else 0
    pairs = min(pairs, n_blocks // 2)
    groups = [(bounds[2 * p], bounds[2 * p + 2]) for p in range(pairs)]
    groups += [(bounds[j], bounds[j + 1]) for j in range(2 * pairs, n_blocks)]
    groups.sort(key=lambda g: -g[1])
    seqstart_q, seqstart_k = [0], [0]
    for r0, r1 in groups:
        seqstart_q.append(seqstart_q[-1] + r1 - r0)
        seqstart_k.append(seqstart_k[-1] + r1)
    # physical offsets: a single sequence always starts at row 0 (the offsets' first entry is 0)
    as_tensor = functools.partial(torch.tensor, dtype=torch.int32, device=device)
    return (
        as_tensor(seqstart_q),
        as_tensor(seqstart_k),
        as_tensor([r0 for r0, _ in groups] + [n_q]),
        as_tensor([0] * len(groups) + [n_q]),
        max(r1 - r0 for r0, r1 in groups),
    )


_FP8_TILE = 256  # the fp8 assembly prefill's query rows per work item
_FP8_KV_UNIT = 128  # keys per unit of a work item's cost
_FP8_WORK_COST = 1.0  # a work item's fixed cost, in key units
_FP8_MIN_ROWS = 1 << 30  # kbcheck variant: fp8 path off, the FlyDSL short kernel at every length (delivered: 2048)
# split the key walks when the longest CU load exceeds this many times the mean
_SPLIT_IMBALANCE = 1.5


def _rebalance(bins, loads, eps=1e-9):
    """Lower the busiest CU's load by moving one of its items to another CU, or swapping it for a smaller one,
    while either step leaves both CUs below the old maximum; the step taken is the one with the lowest new
    pair maximum."""
    while True:
        m = max(range(len(bins)), key=lambda c: (loads[c], -c))
        best = None
        for i, a in enumerate(bins[m]):
            for c in range(len(bins)):
                if c == m:
                    continue
                if loads[c] + a[0] < loads[m] - eps:
                    cand = (max(loads[m] - a[0], loads[c] + a[0]), i, c, None)
                    if best is None or cand[0] < best[0] - eps:
                        best = cand
                for j, b in enumerate(bins[c]):
                    d = a[0] - b[0]
                    if d > eps and loads[c] + d < loads[m] - eps:
                        cand = (max(loads[m] - d, loads[c] + d), i, c, j)
                        if best is None or cand[0] < best[0] - eps:
                            best = cand
        if best is None:
            return
        _, i, c, j = best
        a = bins[m][i]
        if j is None:
            bins[m].pop(i)
            bins[c].append(a)
            loads[m] -= a[0]
            loads[c] += a[0]
        else:
            b = bins[c][j]
            bins[m][i], bins[c][j] = b, a
            loads[m] -= a[0] - b[0]
            loads[c] += a[0] - b[0]


def _fp8_deal(n_q: int, n_heads: int, n_cu: int, max_units):
    """Each (head, 256-row query tile) walks its causal key range whole, or, past ``max_units`` key units, in
    near-equal 128-key-aligned pieces that write partial outputs (one partial slot per piece, shared by the
    heads); items are dealt longest first to the least loaded CU, then rebalanced. Returns the per-CU items
    and loads, the slot count and the split tiles as ``(first row, rows, slots)``."""
    items, merges = [], []
    n_slots = 0
    for j in range(-(-n_q // _FP8_TILE)):
        r0, r1 = j * _FP8_TILE, min(j * _FP8_TILE + _FP8_TILE, n_q)
        units = -(-r1 // _FP8_KV_UNIT)
        pieces = 1 if max_units is None else -(-units // max_units)
        bounds = [min(round(units * p / pieces) * _FP8_KV_UNIT, r1) for p in range(pieces + 1)]
        slots = [-1] if pieces == 1 else list(range(n_slots, n_slots + pieces))
        if pieces > 1:
            n_slots += pieces
            merges.append((r0, r1 - r0, tuple(slots)))
        for h in range(n_heads):
            for k0, k1, slot in zip(bounds, bounds[1:], slots):
                items.append(((k1 - k0) / _FP8_KV_UNIT + _FP8_WORK_COST, h, r0, r1, k0, k1, slot))
    items.sort(key=lambda t: (-t[0], t[1], t[2], t[4]))
    heap = [(0.0, c) for c in range(n_cu)]
    bins = [[] for _ in range(n_cu)]
    loads = [0.0] * n_cu
    for item in items:
        load, c = heapq.heappop(heap)
        bins[c].append(item)
        loads[c] = load + item[0]
        heapq.heappush(heap, (loads[c], c))
    _rebalance(bins, loads)
    return bins, loads, n_slots, tuple(merges)


@functools.lru_cache(maxsize=_PLANS_KEPT)
def _fp8_plan(n_q: int, n_heads: int, n_offsets: int, device):
    """For one sequence of at least ``_FP8_MIN_ROWS`` rows: the fp8 prefill's work list, with the key walks
    split (``_fp8_deal``) only when the longest unsplit CU load exceeds ``_SPLIT_IMBALANCE`` times the mean,
    into the piece size that minimizes the longest load (then the slot count); ``None`` otherwise."""
    if n_offsets != 2 or n_q < _FP8_MIN_ROWS:
        return None
    n_cu = torch.cuda.get_device_properties(device).multi_processor_count
    bins, loads, n_slots, merges = _fp8_deal(n_q, n_heads, n_cu, None)
    if max(loads) > _SPLIT_IMBALANCE * sum(loads) / n_cu:
        bins, loads, n_slots, merges = min(
            (_fp8_deal(n_q, n_heads, n_cu, units) for units in range(2, int(max(loads)) + 1)),
            key=lambda plan: (max(plan[1]), plan[2]),
        )
    indptr, works = [0], []
    for b in bins:
        # batch, partial row (-1: write the output), query rows, key rows, keys past the piece up to the
        # tile's causal end, heads [h, h + 1)
        works += [
            [0, slot * _FP8_TILE if slot >= 0 else -1, r0, r1, k0, k1, r1 - k1, ((h + 1) << 16) | h]
            for _, h, r0, r1, k0, k1, slot in sorted(b, key=lambda t: (-t[0], t[1], t[2], t[4]))
        ]
        indptr.append(len(works))
    as_tensor = functools.partial(torch.tensor, dtype=torch.int32, device=device)
    return (
        as_tensor(indptr),
        as_tensor(works),
        torch.arange(n_q, dtype=torch.int32, device=device),
        torch.ones((), dtype=torch.float32, device=device),
        n_slots,
        descriptors(merges, n_heads, _FP8_TILE, device) if merges else None,
    )


def _fp8_run(q, k, v, cu_seqlens_q, sm_scale, output, plan):
    from aiter import mla_prefill_ps_asm_fwd

    work_indptr, work_info, indices, one, n_slots, split = plan
    n_q, n_heads, v_dim = q.shape[0], q.shape[1], v.shape[-1]
    f8 = torch.float8_e4m3fn
    qf, kf, vf = (torch.empty(x.shape, dtype=f8, device=x.device) for x in (q, k, v))
    to_fp8(n_q, q.shape[1] * q.shape[2], v.shape[1] * v.shape[2], q.device)(q, k, v, qf, kf, vf)
    # every slot the merge reads is written whole by its piece; unsplit items write ``output`` directly
    rows = max(n_slots, 1) * _FP8_TILE
    logits = torch.empty((rows, n_heads, v_dim), dtype=torch.float32, device=q.device)
    lse = torch.empty((rows, n_heads), dtype=torch.float32, device=q.device)
    mla_prefill_ps_asm_fwd(
        qf, kf, vf, cu_seqlens_q, cu_seqlens_q, indices, work_indptr, work_info, n_q,
        float(sm_scale), True, logits, lse, output, one, one, one,
    )  # fmt: skip
    if split is not None:
        merge(split, n_heads, v_dim, rows, n_q, logits, lse, output)


def run(*, q, k, v, cu_seqlens_q, qkv_fp8, cu_seqlens_k, sm_scale, output):
    from aiter.ops.mha import fmha_v3_varlen_fwd

    n_q, n_heads = q.shape[0], q.shape[1]
    fp8 = (
        _fp8_plan(n_q, n_heads, cu_seqlens_q.shape[0], q.device) if cu_seqlens_k is None and qkv_fp8 else None
    )
    if fp8 is not None:
        _fp8_run(q, k, v, cu_seqlens_q, sm_scale, output, fp8)
        return
    if cu_seqlens_k is None and cu_seqlens_q.shape[0] == 2 and n_q <= _SHORT_MAX_ROWS:
        short_attn(n_q, n_heads, q.shape[2], v.shape[2], float(sm_scale))(q, k, v, output)
        return
    v3 = _v3_plan(n_q, n_heads, cu_seqlens_q.shape[0], q.device) if cu_seqlens_k is None else None
    if v3 is not None:
        seqstart_q, seqstart_k, pad_q, pad_k, max_q = v3
        # physical offsets: every group's queries at its block's rows, its keys from the sequence start
        fmha_v3_varlen_fwd(
            q,
            k,
            v,
            seqstart_q,
            seqstart_k,
            max_q,
            n_q,
            0,
            0.0,
            float(sm_scale),
            0.0,
            False,
            True,
            -1,
            0,
            False,
            False,
            1,
            out=output,
            cu_seqlens_q_padded=pad_q,
            cu_seqlens_k_padded=pad_k,
        )
        return
    # dispatch serves one sequence (the workloads' count) in fp8, which the paths above cover at every length
    raise ValueError(f"mla_prefill_varlen: no path for {n_q} rows over {k.shape[0]} keys")
