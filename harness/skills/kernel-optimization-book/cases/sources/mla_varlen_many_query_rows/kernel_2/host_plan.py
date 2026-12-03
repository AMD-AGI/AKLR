"""Host side of the kernel's per-shape plan, apart from the GPU code so that it moves to any revision of kernel.py:
aiter's persistent plan with need_lse for one sequence, its CU lists permuted onto XCD pairs (``_d1a``), built with
numpy and copied to the device in one non-blocking copy from pinned memory, so that a plan never waits on the GPU."""

import functools

import numpy as np
import torch

N_HEADS = 12
N_CU = 256
TILE_Q = 256
KV_GRANULARITY = 128
XCDS = 8
# int32 elements between the starts of the arrays in one upload: 16-byte aligned for the ASM and FlyDSL kernels
_ALIGN = 4
# piece plans kept on the host: a forward's layers share one, and serving sees new lengths without end
PIECES_KEPT = 512


@functools.lru_cache(maxsize=PIECES_KEPT)
def piece_plan_host(n_q, n_kv, causal):
    """(work_indptr, work_info as rows of 8, tiles, n_partial): what ``_piece_plan`` builds before its copies, with
    the CU lists permuted as ``_d1a`` does (each 3-head cluster on two XCDs) when every CU has work."""
    from .ps_plan import walk_plan

    walk, clusters, heads, tiles = walk_plan(
        [0, n_q], [0, n_kv], [n_kv], N_HEADS, num_cus=N_CU, qlen_granularity=TILE_Q,
        kvlen_granularity=KV_GRANULARITY, block_size=1, is_causal=causal,
    )  # fmt: skip
    tgs = len(walk)
    # one block of works per CU: the walk of its CU index within the cluster, once per head of the cluster
    rows = [np.asarray(mine, dtype=np.int64).reshape(-1, 7) for mine in walk]
    order = [(c, tg) for c in range(clusters) for tg in range(tgs)]
    # _d1a: CU l of cluster c, its i-th, goes to (i // 2) * 8 + 2 * c + i % 2, when there are 256 CUs in 4
    # clusters of 64 and none is without work
    if N_CU == 256 and clusters == 4 and tgs == 64 and all(len(r) for r in rows):
        order = [(p % XCDS // 2, 2 * (p // XCDS) + p % XCDS % 2) for p in range(N_CU)]
    lens = np.asarray([len(rows[tg]) for _, tg in order], dtype=np.int64)
    counts = np.zeros(len(order) + 1, dtype=np.int64)
    np.cumsum(heads * lens, out=counts[1:])
    if counts[-1] == 0:
        return counts.astype(np.int32), np.empty((0, 8), dtype=np.int32), tiles, max(r for _, _, part in tiles for r in part) + TILE_Q
    stacked = [np.tile(r, (heads, 1)) for r in rows]
    work_info = np.empty((int(counts[-1]), 8), dtype=np.int64)
    work_info[:, :7] = np.concatenate([stacked[tg] for _, tg in order])
    head = np.repeat(np.asarray([c for c, _ in order]) * heads, heads) + np.tile(np.arange(heads), len(order))
    work_info[:, 7] = np.repeat(((head + 1) << 16) | (head & 0xFFFF), np.repeat(lens, heads))
    n_partial = max(r for _, _, part in tiles for r in part) + TILE_Q
    return counts.astype(np.int32), work_info.astype(np.int32), tiles, n_partial


def upload(arrays, device):
    """The int32 host arrays as device tensors, in one copy from pinned memory in stream order that returns at once:
    the pinned block is reused only after the copy has read it (torch's caching host allocator records it)."""
    sizes = [int(np.prod(a.shape)) for a in arrays]
    starts = np.cumsum([0] + [-(-n // _ALIGN) * _ALIGN for n in sizes])
    host = torch.empty(int(starts[-1]), dtype=torch.int32, pin_memory=True)
    flat = host.numpy()
    for a, s, n in zip(arrays, starts, sizes):
        flat[s : s + n] = np.asarray(a, dtype=np.int32).reshape(-1)
    dev = host.to(device, non_blocking=True)
    return [dev[s : s + n].view(a.shape) for a, s, n in zip(arrays, starts, sizes)]


# Most keys one ASM call reads (kernel.py's KV_SEGMENT)
KV_SEGMENT = 65536
# The reduce's unroll depths: a plan's deepest split rounds up to one of these (about 1.25 x apart), so that the
# reduce kernels a server can need are few enough to compile all at warmup. A tile pads its partials to the depth with
# its first, weighted 0 (lse -inf): exp2(-inf) adds 0 to the weight sum and 0 x a finite partial to each accumulator,
# so the output and lse are bit for bit those of the exact depth.
REDUCE_SPLITS = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192,
                 224, 256, 320, 384, 448, 512, 640, 768, 896, 1024)  # fmt: skip
_DEEPER = 256  # past the last depth: a multiple of this


# deeper reduces take no shorter unroll: plans that deep split their tiles evenly
_SHORT_UPTO = 128


def _shorts(depth):
    """The shorter unrolls a reduce of ``depth`` may take: depths at least half of it, up to _SHORT_UPTO."""
    return [s for s in REDUCE_SPLITS if depth / 2 <= s < depth] if depth <= _SHORT_UPTO else []


def reduce_depth(max_splits, counts):
    """``(depth, short)``: the deepest split rounded up to a depth of REDUCE_SPLITS, and the shorter unroll for tiles
    split at most that deep, among ``_shorts(depth)``, that minimises the loads summed over tiles, when it saves at
    least 15 % of them (else 0)."""
    depth = next((d for d in REDUCE_SPLITS if d >= max_splits), -(-max_splits // _DEEPER) * _DEEPER)
    cost = lambda sh: sum(sh if n <= sh else depth for n in counts) if sh else depth * len(counts)  # noqa: E731
    short = min(_shorts(depth), key=lambda sh: (cost(sh), sh), default=0)
    return depth, (short if short and cost(short) <= 0.85 * cost(0) else 0)


def reduce_variants(max_depth=REDUCE_SPLITS[-1]):
    """Every ``(depth, short)`` a plan of at most ``max_depth`` splits can ask the reduce for."""
    return [(d, s) for d in REDUCE_SPLITS if d <= max_depth for s in [0, *_shorts(d)]]


def plan_host(n_q, n_kv, causal, piece=None):
    """What ``_plan`` decides on the host for one sequence: ``(calls, n_partial, desc, n_tiles, depth, short)``,
    each call ``(q0, q1, k0, k1, piece_causal, base, piece_partial)`` (its piece plan is ``piece(q1 - q0, k1 - k0,
    piece_causal)``), desc the reduce's descriptor rows, flat int32."""
    piece = piece or piece_plan_host
    if causal:
        prefix = n_kv - n_q
        pieces = [(0, n_q, i, min(i + KV_SEGMENT, prefix), False) for i in range(0, prefix, KV_SEGMENT)]
        for j in range(0, n_q, KV_SEGMENT):
            q_end = min(j + KV_SEGMENT, n_q)
            pieces += [(j, q_end, prefix + i, prefix + i + KV_SEGMENT, False) for i in range(0, j, KV_SEGMENT)]
            pieces.append((j, q_end, prefix + j, prefix + q_end, True))
    else:
        pieces = [(0, n_q, i, min(i + KV_SEGMENT, n_kv), False) for i in range(0, n_kv, KV_SEGMENT)]
    calls, groups, base = [], {}, 0
    for q0, q1, k0, k1, piece_causal in pieces:
        _, _, tiles, n_partial = piece(q1 - q0, k1 - k0, piece_causal)
        for q_start, q_end, rows in tiles:
            groups.setdefault((q0 + q_start, q0 + q_end), []).extend(base + r for r in rows)
        calls.append((q0, q1, k0, k1, piece_causal, base, n_partial))
        base += n_partial
    spans = sorted(groups)
    # every query row reduced exactly once
    assert spans[0][0] == 0 and spans[-1][1] == n_q and all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
    counts = [len(groups[span]) for span in spans]
    depth, short = reduce_depth(max(counts), counts)
    desc = []
    for q_start, q_end in spans:
        ps = [r * N_HEADS for r in groups[(q_start, q_end)]]
        ps += [ps[0]] * (depth - len(ps))
        desc += [q_start * N_HEADS, (q_end - q_start) * N_HEADS, len(groups[(q_start, q_end)])] + ps
    return calls, base, np.asarray(desc, dtype=np.int32), len(spans), depth, short
