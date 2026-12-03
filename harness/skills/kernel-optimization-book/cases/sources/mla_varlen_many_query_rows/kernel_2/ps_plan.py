"""aiter's persistent plan for its fp8 MLA prefill as ``get_ps_metadata_v1(..., need_lse=True)`` builds it
(``csrc/kernels/mla/metadata/v1_2_host.cuh``), in Python: every query tile, split over CUs or not, leaves fp32
partials with their log-sum-exp for the reduce. aiter's planner takes ``need_lse`` from 0.1.23 on; older ones (the
one in sglang 0.5.22's image) leave a tile one CU reads whole unreduced, so its lse is never written."""

from __future__ import annotations

import math


def _ceil_div(a: int, b: int) -> int:
    """C's ``(a + b - 1) / b``, which truncates toward zero."""
    n = a + b - 1
    return n // b if n >= 0 else -(-n // b)


def ps_plan(
    qo_indptr: list[int],
    kv_indptr: list[int],
    kv_lens: list[int],
    num_heads_k: int,
    *,
    num_cus: int,
    qlen_granularity: int = 256,
    kvlen_granularity: int = 128,
    block_size: int = 1,
    is_causal: bool = True,
) -> tuple[list[int], list[list[int]], list[int], list[list[int]], list[int]]:
    """``(work_indptr, work_info, reduce_indptr, reduce_final_map, reduce_partial_map)`` as lists, as aiter's planner
    fills them with ``need_lse`` and one query head per key head (only its used rows: ``num_cus + 1``, one
    ``[batch, partial_qo_loc, qo_start, qo_end, kv_start, kv_end, kv_offset, q_head_range]`` per work, one entry per
    query tile), for sequences at ``qo_indptr``'s query rows over ``kv_indptr``'s key blocks, ``kv_lens`` keys each."""
    clusters = math.gcd(num_heads_k, num_cus)
    tgs = num_cus // clusters
    heads = num_heads_k // clusters
    per_unit = kvlen_granularity // block_size

    # each sequence's query tiles, head and tail alternately (0, n-1, 1, n-2, ...), with the key blocks they read
    tiles, units = [], 0
    for b in range(len(qo_indptr) - 1):
        qo_len, kv_len = qo_indptr[b + 1] - qo_indptr[b], kv_lens[b]
        ranges = [(s, min(s + qlen_granularity, qo_len)) for s in range(0, qo_len, qlen_granularity)]
        for i in range(len(ranges)):
            start, end = ranges[i // 2 if i % 2 == 0 else len(ranges) - 1 - i // 2]
            kv = min(kv_len - qo_len + end, kv_len) if is_causal else kv_len
            n = _ceil_div(kv, kvlen_granularity)
            tiles.append((b, start + qo_indptr[b], end + qo_indptr[b], n * per_unit, kv))
            units += n
    average, remainder = units // tgs, units % tgs

    work_indptr, works = [0] * (num_cus + 1), []
    for cluster in range(clusters):
        # each CU of the cluster takes its share of key blocks, the same for every head of the cluster
        tile = block = partial = 0
        for tg in range(tgs):
            for h in range(heads):
                head = cluster * heads + h
                head_range = ((head + 1) << 16) | (head & 0xFFFF)
                saved = (tile, block, partial)
                capacity = (average + 1 if tg < remainder else average) * per_unit
                while tile < len(tiles) and capacity > 0:
                    b, qo_start, qo_end, n_blocks, kv = tiles[tile]
                    kv_start = block + kv_indptr[b]
                    if kv - block * block_size <= capacity * block_size:
                        # the rest of the tile; reduced even when whole (need_lse), unless it reads nothing
                        consumed = n_blocks - block
                        loc = -1 if consumed == 0 else qlen_granularity * partial
                        partial += consumed != 0
                        kv_end = min(kv_start + consumed, kv_indptr[b + 1])
                        works.append([b, loc, qo_start, qo_end, kv_start, kv_end, 0, head_range])
                        tile, block = tile + 1, 0
                    else:
                        consumed = capacity
                        kv_end = min(kv_start + consumed, kv_indptr[b + 1])
                        kv_offset = kv_lens[b] - (kv_end - kv_indptr[b]) * block_size
                        works.append([b, qlen_granularity * partial, qo_start, qo_end, kv_start, kv_end, kv_offset, head_range])  # fmt: skip
                        partial += 1
                        block += consumed
                    capacity -= consumed
                if h != heads - 1:
                    tile, block, partial = saved
            work_indptr[cluster * tgs + tg + 1] = len(works)

    # one reduce per query tile, its partials in ascending order; every query row in exactly one
    groups: dict[tuple[int, int], set[int]] = {}
    for w in works:
        if w[1] != -1:
            groups.setdefault((w[2], w[3]), set()).add(w[1])
    reduce_indptr, final, partials, covered = [0], [], [], 0
    for start, end in sorted(groups):
        if start != covered:
            raise ValueError(
                f"query rows [{covered}, {start}) are in no reduce: their lse would be unwritten"
            )
        covered = end
        partials += sorted(groups[(start, end)])
        reduce_indptr.append(len(partials))
        final.append([start, end])
    if covered != qo_indptr[-1]:
        raise ValueError(
            f"query rows [{covered}, {qo_indptr[-1]}) are in no reduce: their lse would be unwritten"
        )
    return work_indptr, works, reduce_indptr, final, partials


# modeled keys a finer candidate plan must save over the even-cut search, and the most query tiles it is tried at
GUARD = 128
SMALL_T = 16


def lpt_plan(n_q: int, n_kv: int, n_heads: int = 12, *, num_cus: int = 256, tile_q: int = 256, c0: int = 448):
    """A cost-model plan for one causal sequence with n_q == n_kv: each query tile's keys are cut evenly (128-aligned,
    the same cuts for every head) into pieces of at most theta keys, and the pieces go longest first onto the
    least-loaded CU of their head's 3-head cluster (cluster c on the CUs w with (w % 8) // 2 == c, i.e. XCDs 2c and
    2c + 1), a CU's load counted as its keys plus c0 per work; theta minimises the predicted makespan.
    ``(work_indptr, works, tiles[(q_start, q_end, [partial rows in split order])], n_partial)``."""
    import heapq

    assert n_q == n_kv and n_heads % 4 == 0 and num_cus % 8 == 0
    hpc = n_heads // 4
    T = (n_q + tile_q - 1) // tile_q
    kvs = [min(((min((t + 1) * tile_q, n_q) + 127) // 128) * 128, n_kv) for t in range(T)]
    n_cl = num_cus // 4

    def cuts(theta):
        out = []
        for k1 in kvs:
            n = max(1, min(-(-k1 // theta), k1 // 128))
            out.append([0] + [((k1 * j // n + 127) // 128) * 128 for j in range(1, n)] + [k1])
        return out

    def price(pieces):
        lens = sorted((b[j + 1] - b[j] for b in pieces for j in range(len(b) - 1)), reverse=True)
        heap = [(0, i) for i in range(n_cl)]
        for kv in lens:
            for _ in range(hpc):
                load, i = heap[0]
                heapq.heapreplace(heap, (load + kv + c0, i))
        return max(l for l, _ in heap), sum(len(b) - 1 for b in pieces)

    def cuts_lfirst(P):
        # each tile longer than P keys: a leftover piece first, then pieces of exactly P keys, the last keeping the
        # diagonal and any unaligned tail
        out = []
        for k1 in kvs:
            K = -(-k1 // 128) * 128
            if K <= P:
                out.append([0, k1])
                continue
            m = (K - 1) // P
            b = [K - j * P for j in range(m, 0, -1)]
            out.append(([0] if b[0] > 0 else []) + b + [k1])
        return out

    def valid(pcs):
        # no non-final piece reaches its tile's diagonal, every piece non-empty
        return all(c <= tile_q * t for t, b in enumerate(pcs) for c in b[1:-1]) and all(
            b[j + 1] > b[j] for b in pcs for j in range(len(b) - 1)
        )

    best = None
    # 512 at least: one tile of at most 383 keys would leave the range empty
    for theta in range(512, max(max(kvs), 384) + 129, 128):
        cand = (*price(cuts(theta)), theta)
        if best is None or cand < best:
            best = cand
    make = cuts
    # short sequences (at most SMALL_T query tiles) also try finer even cuts and cut-and-pair pieces, taken only
    # when they save at least GUARD modeled keys over the even-cut search
    if T <= SMALL_T:
        new = None
        for fam, thetas in ((cuts, (256, 384)), (cuts_lfirst, range(256, max(kvs) + 1, 128))):
            for th in thetas:
                p = fam(th)
                if valid(p):
                    cand = (*price(p), th)
                    if new is None or cand < new[0]:
                        new = (cand, fam)
        if new is not None and new[0][0] <= best[0] - GUARD:
            best, make = new
    theta = best[2]
    pieces = make(theta)
    loc_of, next_loc = [], 0
    for t in range(T):
        loc_of.append([next_loc + tile_q * j for j in range(len(pieces[t]) - 1)])
        next_loc += tile_q * (len(pieces[t]) - 1)
        # no non-final piece reaches the tile's diagonal
        assert all(c <= tile_q * t for c in pieces[t][1:-1])
    lists = [[] for _ in range(num_cus)]
    for c in range(4):
        heap = [(0, w) for w in range(num_cus) if (w % 8) // 2 == c]
        heapq.heapify(heap)
        items = []
        for h in range(hpc * c, hpc * c + hpc):
            for t in range(T):
                b = pieces[t]
                n = len(b) - 1
                for j in range(n):
                    items.append((b[j + 1] - b[j], h, t, j, b[j], b[j + 1], 0 if j == n - 1 else n_kv - b[j + 1]))
        items.sort(key=lambda x: (-x[0], x[2], x[1], x[3]))
        for it in items:
            load, w = heap[0]
            heapq.heapreplace(heap, (load + it[0] + c0, w))
            lists[w].append(it)
    works, indptr = [], [0]
    for w in range(num_cus):
        for kv, h, t, j, a0, a1, koff in lists[w]:
            works.append([0, loc_of[t][j], t * tile_q, min((t + 1) * tile_q, n_q), a0, a1, koff, ((h + 1) << 16) | h])
        indptr.append(len(works))
    tiles = [(t * tile_q, min((t + 1) * tile_q, n_q), loc_of[t]) for t in range(T)]
    return indptr, works, tiles, next_loc, theta


def fill_plan(n_q: int, n_kv: int, n_heads: int = 12, *, num_cus: int = 256, tile_q: int = 256, c0: int = 640):
    """A capacity plan for one causal sequence with n_q == n_kv: for the smallest CU capacity C (keys, plus c0 per work
    after a CU's first) that packs, each query tile reading more than C keys is cut once (128-aligned, the same cut for
    every head, never reaching the tile's diagonal) into a piece of C keys and the rest, and the pieces of each 3-head
    cluster are packed best fit, longest first, onto its CUs (w with (w % 8) // 2 == c). Same tuple as ``lpt_plan``
    (theta is C), or None when no capacity packs."""
    assert n_q == n_kv and n_heads % 4 == 0 and num_cus % 8 == 0
    hpc = n_heads // 4
    T = (n_q + tile_q - 1) // tile_q
    kvs = [min(((min((t + 1) * tile_q, n_q) + 127) // 128) * 128, n_kv) for t in range(T)]
    n_cl = num_cus // 4

    def pack(cap):
        pieces = []
        for t, k1 in enumerate(kvs):
            if k1 <= cap:
                pieces.append([0, k1])
                continue
            a = min(cap, tile_q * t) // 128 * 128
            if a < 128 or k1 - a > cap:
                return None
            pieces.append([0, a, k1])
        items = []
        for t, b in enumerate(pieces):
            for j in range(len(b) - 1):
                for h in range(hpc):
                    items.append((b[j + 1] - b[j], t, h, j))
        items.sort(key=lambda x: (-x[0], x[1], x[2], x[3]))
        loads, bins = [0] * n_cl, [[] for _ in range(n_cl)]
        for it in items:
            best = None
            for i in range(n_cl):
                nl = loads[i] + it[0] + (c0 if bins[i] else 0)
                if nl <= cap and (best is None or nl > best[0]):
                    best = (nl, i)
            if best is None:
                return None
            loads[best[1]] = best[0]
            bins[best[1]].append(it)
        return pieces, bins

    # from the balance bound up, 64 keys at a time
    lb = max(1024, -(-hpc * sum(kvs) // n_cl) // 64 * 64)
    for cap in range(lb, lb + 2 * max(kvs) + 129, 64):
        r = pack(cap)
        if r is not None:
            break
    else:
        return None
    pieces, bins = r
    loc_of, next_loc = [], 0
    for t in range(T):
        loc_of.append([next_loc + tile_q * j for j in range(len(pieces[t]) - 1)])
        next_loc += tile_q * (len(pieces[t]) - 1)
        # no non-final piece reaches the tile's diagonal
        assert all(c <= tile_q * t for c in pieces[t][1:-1])
    lists = [[] for _ in range(num_cus)]
    for c in range(4):
        cus = [w for w in range(num_cus) if (w % 8) // 2 == c]
        for i, w in enumerate(cus):
            for kv, t, hl, j in bins[i]:
                b = pieces[t]
                n = len(b) - 1
                lists[w].append((hpc * c + hl, t, j, b[j], b[j + 1], 0 if j == n - 1 else n_kv - b[j + 1]))
    works, indptr = [], [0]
    for w in range(num_cus):
        for h, t, j, a0, a1, koff in lists[w]:
            works.append([0, loc_of[t][j], t * tile_q, min((t + 1) * tile_q, n_q), a0, a1, koff, ((h + 1) << 16) | h])
        indptr.append(len(works))
    tiles = [(t * tile_q, min((t + 1) * tile_q, n_q), loc_of[t]) for t in range(T)]
    return indptr, works, tiles, next_loc, cap


def partition_plan(n_q: int, n_kv: int, n_heads: int = 12, *, num_cus: int = 256, tile_q: int = 256):
    """An exact plan for one causal sequence of full tiles with n_q == n_kv, as many tiles T as each 3-head cluster
    has CUs and T even: no tile is cut, and CU slot x (1..T, m = T / 2) of cluster c reads tile x for its first head,
    tile x + m (x <= m) or x - m for its second and tile 2m + 2 - 2x (x <= m) or 4m + 1 - 2x for its third, so every
    CU carries 3 whole tiles of 3m + 1 or 3m + 2 units of tile_q keys. Same tuple as ``lpt_plan`` (theta is the
    busiest CU's keys), or None when the shape does not fit."""
    if n_q != n_kv or n_heads % 4 or num_cus % 8 or n_q % tile_q:
        return None
    hpc = n_heads // 4
    T = n_q // tile_q
    n_cl = num_cus // 4
    if hpc != 3 or T != n_cl or T % 2:
        return None
    m = T // 2
    kvs = [(t + 1) * tile_q for t in range(T)]

    def s2(x):
        return x + m if x <= m else x - m

    def s3(x):
        return 2 * m + 2 - 2 * x if x <= m else 4 * m + 1 - 2 * x

    lists = [[] for _ in range(num_cus)]
    for c in range(4):
        cus = [w for w in range(num_cus) if (w % 8) // 2 == c]
        for x in range(1, T + 1):
            items = [(x - 1, hpc * c), (s2(x) - 1, hpc * c + 1), (s3(x) - 1, hpc * c + 2)]
            items.sort(key=lambda it: (-kvs[it[0]], it[0], it[1]))
            lists[cus[x - 1]] = items
    works, indptr = [], [0]
    for w in range(num_cus):
        for t, h in lists[w]:
            works.append([0, t * tile_q, t * tile_q, (t + 1) * tile_q, 0, kvs[t], 0, ((h + 1) << 16) | h])
        indptr.append(len(works))
    tiles = [(t * tile_q, (t + 1) * tile_q, [t * tile_q]) for t in range(T)]
    theta = max(sum(kvs[t] for t, _ in lst) for lst in lists)
    return indptr, works, tiles, T * tile_q, theta


def pair_chain_plan(n_q: int, n_kv: int, n_heads: int = 12, *, num_cus: int = 256, tile_q: int = 256, c0: int = 0,
                    piece_cost: int = 12):  # fmt: skip
    """A pair-and-chain plan for one causal sequence with n_q == n_kv: in each 3-head cluster the query tiles of at
    most P keys are paired (largest with the largest partner that fits in P) one pair per CU, and the longer tiles are
    laid end to end over the remaining CUs at capacity C, each CU taking the rest of one tile and the head of the next
    (cut 128-aligned, never reaching the tile's diagonal), so no CU has more than 2 works. Every tile has the same
    number of pieces in every head (the reduce's partial rows are per tile); the cuts may differ per head. P, C and the
    chain order minimise the busiest CU's keys plus c0 per extra work. Same tuple as ``lpt_plan`` (theta is the
    busiest CU's keys), or None when no candidate fits."""
    if n_q != n_kv or n_heads % 4 or num_cus % 8:
        return None
    hpc = n_heads // 4
    if hpc != 3:
        return None
    T = (n_q + tile_q - 1) // tile_q
    kvs = [min(((min((t + 1) * tile_q, n_q) + 127) // 128) * 128, n_kv) for t in range(T)]
    n_cl = num_cus // 4
    total = hpc * sum(kvs)
    mean = -(-total // n_cl)

    def build(P, order, C):
        small = sorted(((kvs[t], t, h) for h in range(hpc) for t in range(T) if kvs[t] <= P), key=lambda x: (-x[0], x[1], x[2]))
        used = [False] * len(small)
        bins, left = [], []
        for i, (k, t, h) in enumerate(small):
            if used[i]:
                continue
            used[i] = True
            if k == P:
                bins.append([(t, h, 0, k)])
                continue
            mate = None
            for j in range(i + 1, len(small)):
                if not used[j] and k + small[j][0] <= P:
                    mate = j
                    break
            if mate is None:
                left.append((t, h))
            else:
                used[mate] = True
                bins.append([(t, h, 0, k), (small[mate][1], small[mate][2], 0, small[mate][0])])
        longs = [(t, h) for t in range(T) for h in range(hpc) if kvs[t] > P]
        if order == 0:
            longs.sort(key=lambda x: (x[1], x[0]))
        chain = left + longs
        R = n_cl - len(bins)
        if R < 0:
            return None
        ci, start = 0, 0
        for _ in range(R):
            if ci >= len(chain):
                break
            b, load = [], 0
            while ci < len(chain) and len(b) < 2:
                t, h = chain[ci]
                rem = kvs[t] - start
                if load + rem <= C:
                    b.append((t, h, start, kvs[t]))
                    load += rem
                    ci, start = ci + 1, 0
                    continue
                c = min((start + C - load) // 128 * 128, tile_q * t)
                if c - start >= 128:
                    b.append((t, h, start, c))
                    start = c
                break
            if not b:
                return None
            bins.append(b)
        if ci < len(chain):
            return None
        # piece counts per tile identical across heads
        cnt = {}
        for b in bins:
            for t, h, a0, a1 in b:
                cnt[(t, h)] = cnt.get((t, h), 0) + 1
        for t in range(T):
            if len({cnt.get((t, h), 0) for h in range(hpc)}) != 1:
                return None
        cost = max(sum(a1 - a0 for _, _, a0, a1 in b) + c0 * (len(b) - 1) for b in bins)
        cost += piece_cost * 4 * sum(cnt.values()) // num_cus
        return cost, bins

    best = None
    P = -(-mean // tile_q) * tile_q
    for P in range(P, P + 3 * tile_q, tile_q):
        for order in (0, 1):
            nb_lo = 0
            for C in range(-(-mean // 128) * 128, P + 1, 128):
                r = build(P, order, C)
                if r is not None:
                    if best is None or r[0] < best[0]:
                        best = r
                    break
    if best is None:
        return None
    bins = best[1]
    # split order per (tile, head): pieces by start
    pieces = {}
    for b in bins:
        for t, h, a0, a1 in b:
            pieces.setdefault((t, h), []).append(a0)
    loc_of, next_loc = [], 0
    for t in range(T):
        n = len(pieces[(t, 0)])
        loc_of.append([next_loc + tile_q * j for j in range(n)])
        next_loc += tile_q * n
    for key in pieces:
        pieces[key].sort()
    lists = [[] for _ in range(num_cus)]
    for c in range(4):
        cus = [w for w in range(num_cus) if (w % 8) // 2 == c]
        for i, b in enumerate(bins):
            items = []
            for t, h, a0, a1 in b:
                j = pieces[(t, h)].index(a0)
                final = a1 == kvs[t]
                assert a1 > a0 and (final or (a1 % 128 == 0 and a1 <= tile_q * t))
                items.append((a1 - a0, t, hpc * c + h, j, a0, a1, 0 if final else n_kv - a1))
            items.sort(key=lambda x: (-x[0], x[1], x[2]))
            lists[cus[i]] = items
    works, indptr = [], [0]
    for w in range(num_cus):
        for kv, t, h, j, a0, a1, koff in lists[w]:
            works.append([0, loc_of[t][j], t * tile_q, min((t + 1) * tile_q, n_q), a0, a1, koff, ((h + 1) << 16) | h])
        indptr.append(len(works))
    tiles = [(t * tile_q, min((t + 1) * tile_q, n_q), loc_of[t]) for t in range(T)]
    theta = max(sum(x[0] for x in lst) for lst in lists)
    return indptr, works, tiles, next_loc, theta
