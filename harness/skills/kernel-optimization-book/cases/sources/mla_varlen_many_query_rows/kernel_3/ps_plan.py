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


def lockstep_plan(n_q: int, n_kv: int, parts: int, *, num_heads: int = 12, num_cus: int = 256, tile_q: int = 256,
                  block: int = 128) -> tuple[list[list[list[int]]], list[list[int]], list[list[int]]]:
    """A non-causal single-sequence plan whose CUs walk the same key block together. ``(per_wg, final, partials)``:
    per workgroup its work rows (already placed: WG w runs on XCD w % 8), one ``[q_start, q_end]`` per query tile and
    that tile's partial slots, sorted (in rows of ``tile_q``).

    Heads go in clusters of 3 on two WG groups (``w % 8``) each; the keys are cut into ``parts`` equal parts, a row
    being one (query tile, part). Rows of one part chain over r + 1 CUs: CU 0 reads row 0 from ``d`` on, CU k reads
    row k - 1 up to ``k d`` then row k from ``(k + 1) d`` on, CU r row r - 1 up to ``r d``. Every CU of a group then
    reads near block t or t + d of its part at step t, for each head of the cluster in turn."""
    groups = 8
    clusters = groups // 2
    heads = num_heads // clusters
    per_group = num_cus // groups
    if n_q % tile_q or n_kv % (block * parts) or parts % 2 or num_heads % clusters or num_cus % groups:
        raise ValueError("lockstep plan: shape does not divide")
    T, L = n_q // tile_q, n_kv // block
    Lp = L // parts
    R = T * parts
    cus = 2 * per_group  # per cluster
    n_chains = cus - R
    if n_chains <= 0 or R % n_chains:
        raise ValueError("lockstep plan: rows do not chain evenly")
    r = R // n_chains
    if T % r:
        raise ValueError("lockstep plan: a chain would span two parts")
    S = -(-r * Lp // (r + 1))
    d = Lp - S
    if not (1 <= d and r * d <= S):
        raise ValueError("lockstep plan: bad offset")
    ppg = parts // 2  # parts per group

    per_wg: list[list[list[int]]] = [[] for _ in range(num_cus)]
    for c in range(clusters):
        for j in range(2):
            x = 2 * c + j
            local = 0
            for pi in range(j * ppg, (j + 1) * ppg):
                for tg in range(T // r):
                    tiles = list(range(tg * r, (tg + 1) * r))
                    for k in range(r + 1):
                        pieces = []  # (tile, a, b, e): e = 0 tail, 1 head
                        if k >= 1:
                            pieces.append((tiles[k - 1], 0, k * d, 1))
                        if k < r:
                            pieces.append((tiles[k], (k + 1) * d, Lp, 0))
                        w = local * groups + x
                        for hh in range(heads):
                            h = c * heads + hh
                            for t, a, b, e in pieces:
                                ks, ke = block * (pi * Lp + a), block * (pi * Lp + b)
                                slot = t * 2 * parts + 2 * pi + e
                                per_wg[w].append([0, tile_q * slot, tile_q * t, tile_q * (t + 1), ks, ke, n_kv - ke,
                                                  ((h + 1) << 16) | h])
                        local += 1
            assert local == per_group
    final = [[tile_q * t, tile_q * (t + 1)] for t in range(T)]
    partials = [list(range(t * 2 * parts, (t + 1) * 2 * parts)) for t in range(T)]

    # checks: coverage, slots written once, same slot set per head, balance, placement, alignment
    cover: dict[tuple[int, int], list[tuple[int, int]]] = {}
    written: dict[tuple[int, int], int] = {}
    for w, items in enumerate(per_wg):
        assert items, "every WG has work"
        cl = (w % groups) // 2
        jj = (w % groups) % 2
        blocks = 0
        for it in items:
            _, loc, q0, q1, ks, ke, _, hr = it
            h = hr & 0xFFFF
            assert h // heads == cl
            pi = ks // (block * Lp)
            assert pi // ppg == jj and (ke - 1) // (block * Lp) == pi
            assert ke > ks and ks % block == 0 and ke % block == 0
            cover.setdefault((q0 // tile_q, h), []).append((ks, ke))
            key = (loc // tile_q, h)
            written[key] = written.get(key, 0) + 1
            blocks += (ke - ks) // block
        assert blocks <= heads * S
    for (t, h), spans in cover.items():
        spans.sort()
        assert spans[0][0] == 0 and spans[-1][1] == n_kv and all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
    assert len(cover) == T * num_heads
    assert all(v == 1 for v in written.values()) and len(written) == T * 2 * parts * num_heads
    return per_wg, final, partials


def _check_plan(per_wg, n_kv, slots, *, num_heads, groups, tile_q, block, max_blocks, items=None):
    """Checks shared by the placed plans: placement (cluster of 3 heads on WG groups 2c, 2c + 1), alignment, each
    (tile, head) covered once over [0, n_kv), each slot written once per head, per-WG block and item bounds."""
    heads = num_heads // (groups // 2)
    cover: dict[tuple[int, int], list[tuple[int, int]]] = {}
    written: dict[tuple[int, int], int] = {}
    for w, items_w in enumerate(per_wg):
        assert items_w, "every WG has work"
        blocks = 0
        for _, loc, q0, q1, ks, ke, off, hr in items_w:
            h = hr & 0xFFFF
            assert h // heads == (w % groups) // 2 and hr >> 16 == h + 1
            assert ke > ks and ks % block == 0 and ke % block == 0 and off == n_kv - ke
            cover.setdefault((q0 // tile_q, h), []).append((ks, ke))
            key = (loc // tile_q, h)
            written[key] = written.get(key, 0) + 1
            blocks += (ke - ks) // block
        assert blocks <= max_blocks, (w, blocks)
        assert items is None or len(items_w) == items
    for spans in cover.values():
        spans.sort()
        assert spans[0][0] == 0 and spans[-1][1] == n_kv and all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
    assert len(cover) == (len(slots)) * num_heads
    assert all(v == 1 for v in written.values()) and len(written) == sum(len(s) for s in slots) * num_heads


def segment_plan(n_q: int, n_kv: int, n_seg: int, b_blocks: int, b_split: int, tiles_per_helper: int, *,
                 num_heads: int = 12, num_cus: int = 256, tile_q: int = 256, block: int = 128):
    """A non-causal single-sequence plan, ``(per_wg, final, partials)`` as ``lockstep_plan``'s. Heads go in clusters
    of 3 on two WG groups (``w % 8``), group j owning key half j. A half's first ``Lh - b_blocks`` blocks are cut
    into ``n_seg`` equal segments, one CU per (tile, segment) reading it for each head of the cluster in turn, so the
    CUs of a group read the same blocks of the same head together; its last ``b_blocks`` blocks, cut into
    ``b_split`` pieces, go ``tiles_per_helper`` (tile, piece) units at a time to the group's remaining CUs."""
    groups = 8
    clusters = groups // 2
    heads = num_heads // clusters
    per_group = num_cus // groups
    if n_q % tile_q or n_kv % (2 * block) or num_heads % clusters or num_cus % groups:
        raise ValueError("segment plan: shape does not divide")
    T, L = n_q // tile_q, n_kv // block
    Lh = L // 2
    A = Lh - b_blocks
    units = [(t, sub) for t in range(T) for sub in range(b_split)]
    if (A <= 0 or A % n_seg or b_blocks % b_split or len(units) % tiles_per_helper
            or T * n_seg + len(units) // tiles_per_helper != per_group):
        raise ValueError("segment plan: shape does not fit")
    seg, sub_len = A // n_seg, b_blocks // b_split
    spt = 2 * (n_seg + b_split)

    per_wg: list[list[list[int]]] = [[] for _ in range(num_cus)]

    def item(w, t, h, j, p, a, b):
        ks, ke = block * (j * Lh + a), block * (j * Lh + b)
        per_wg[w].append([0, tile_q * (t * spt + j * (n_seg + b_split) + p), tile_q * t, tile_q * (t + 1), ks, ke,
                          n_kv - ke, ((h + 1) << 16) | h])

    for c in range(clusters):
        for j in range(2):
            x = 2 * c + j
            for t in range(T):
                for s in range(n_seg):
                    w = (t * n_seg + s) * groups + x
                    for hh in range(heads):
                        item(w, t, c * heads + hh, j, s, s * seg, (s + 1) * seg)
            for i in range(len(units) // tiles_per_helper):
                w = (T * n_seg + i) * groups + x
                for hh in range(heads):
                    for t, sub in units[i * tiles_per_helper : (i + 1) * tiles_per_helper]:
                        item(w, t, c * heads + hh, j, n_seg + sub, A + sub * sub_len, A + (sub + 1) * sub_len)
    final = [[tile_q * t, tile_q * (t + 1)] for t in range(T)]
    partials = [list(range(t * spt, (t + 1) * spt)) for t in range(T)]
    _check_plan(per_wg, n_kv, partials, num_heads=num_heads, groups=groups, tile_q=tile_q, block=block,
                max_blocks=heads * max(seg, tiles_per_helper * sub_len))
    return per_wg, final, partials


def packed_plan(n_q: int, n_kv: int, *, num_heads: int = 12, num_cus: int = 256, tile_q: int = 256,
                block: int = 128):
    """A non-causal single-sequence plan for 30 query tiles over 60 key blocks, ``(per_wg, final, partials)`` as
    ``lockstep_plan``'s: XCD group 2c + j takes head 3c + j on every tile and head 3c + 2 on tiles [15 j, 15 j + 15),
    45 tile-heads cut into 96 pieces (tiles 0, 1, 15, 16 in three, the others in two), packed three to a CU at no
    more than 85 blocks."""
    groups = 8
    clusters = groups // 2
    heads = num_heads // clusters
    per_group = num_cus // groups
    T, L = n_q // tile_q, n_kv // block
    if (n_q % tile_q or n_kv % block or T != 30 or L != 60 or heads != 3 or per_group != 32):
        raise ValueError("packed plan: shape does not fit")
    three = (0, 1, 15, 16)
    n_split = [3 if t in three else 2 for t in range(T)]
    base = [sum(n_split[:t]) for t in range(T)]
    # two-split cuts, in tile-head order per group, and the CU triples (piece sizes in blocks)
    two_cuts = [27] * 24 + [29] * 12 + [30] * 3
    triples = [(19, 33, 33)] * 12 + [(22, 31, 31)] * 6 + [(27, 27, 30)] * 6 + [(27, 29, 29)] * 6 + [(27, 27, 27)] * 2

    per_wg: list[list[list[int]]] = [[] for _ in range(num_cus)]
    for c in range(clusters):
        for j in range(2):
            x = 2 * c + j
            th = [(c * heads + j, t) for t in range(T)] + [(c * heads + 2, t) for t in range(15 * j, 15 * j + 15)]
            pieces: dict[int, list[tuple[int, int, int, int, int]]] = {}  # size -> (order, h, t, p, a)
            n_two = 0
            for order, (h, t) in enumerate(th):
                if n_split[t] == 3:
                    cuts = [0, 19, 38, 60]
                else:
                    cuts = [0, two_cuts[n_two], L]
                    n_two += 1
                for p in range(len(cuts) - 1):
                    pieces.setdefault(cuts[p + 1] - cuts[p], []).append((order, h, t, p, cuts[p], cuts[p + 1]))
            assert n_two == len(two_cuts)
            for l, tri in enumerate(triples):
                chosen = [pieces[sz].pop(0) for sz in tri]
                assert len({(h, t) for _, h, t, _, _, _ in chosen}) == 3
                w = l * groups + x
                # the group's whole head first, then by key start
                for _, h, t, p, a, b in sorted(chosen, key=lambda e: (e[1] != c * heads + j, e[4], e[2])):
                    ks, ke = block * a, block * b
                    per_wg[w].append([0, tile_q * (base[t] + p), tile_q * t, tile_q * (t + 1), ks, ke, n_kv - ke,
                                      ((h + 1) << 16) | h])
            assert all(not v for v in pieces.values())
    final = [[tile_q * t, tile_q * (t + 1)] for t in range(T)]
    partials = [list(range(base[t], base[t] + n_split[t])) for t in range(T)]
    _check_plan(per_wg, n_kv, partials, num_heads=num_heads, groups=groups, tile_q=tile_q, block=block,
                max_blocks=85, items=3)
    return per_wg, final, partials
