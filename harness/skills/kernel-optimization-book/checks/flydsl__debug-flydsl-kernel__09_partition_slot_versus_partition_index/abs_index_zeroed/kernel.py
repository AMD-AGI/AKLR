"""paged_attention_decode for vLLM's one-token decode on gfx950: split-KV, every head of a request in one program.

A request's 16 query heads are the 16 rows of one MFMA tile. Each step loads TILE tokens of both kv heads as one
(2 * TILE, 64) K tile and V tile (rows < TILE kv head 0, the rest kv head 1): in vLLM's cache a block's two heads
are 8 KB of contiguous memory. The logits (16, 2 * TILE) mask the cross terms (query heads 0..7 read kv head 0
only, 8..15 kv head 1), so P.V is one dot too. A request is cut into segments of SEG_TILES tiles; one of at most
_SHORT tokens (vLLM's 2048-token sliding window, a short context) into up to _SHORT_SEGS segments of at least
_SHORT_MIN tokens. The programs that do work follow the batch's contexts while the launch depends only on the
batch and the table width (graph-safe, no host sync); programs past a request's last segment return at once. A
second kernel merges the fp32 partials; no program waits for another.
"""

import torch
import triton
import triton.language as tl

_LOG2E = 1.4426950408889634
_SHORT = 2560
_SHORT_SEGS = 32
_SHORT_MIN = 128


@triton.jit
def _split(L, window, TILE: tl.constexpr, SEG_TILES: tl.constexpr, SHORT_TILES: tl.constexpr,
           SHORT_SEGS: tl.constexpr, SHORT_MIN: tl.constexpr):
    """A request's first key, rounded down to a tile, and its tiles per segment (sizes in tiles)."""
    lo = 0
    if window > 0:
        lo = tl.maximum(L - window, 0)
    lo = (lo // TILE) * TILE
    n_tiles = tl.cdiv(L - lo, TILE)
    per_seg = SEG_TILES
    if n_tiles <= SHORT_TILES:
        per_seg = tl.minimum(tl.maximum(tl.cdiv(n_tiles, SHORT_SEGS), SHORT_MIN), SEG_TILES)
    return lo, per_seg


@triton.jit
def _segment(
    q_ptr, k_ptr, v_ptr, part_acc_ptr, part_ml_ptr, lens_ptr, bt_ptr,
    qk_scale, window,
    sq0, sq1, sk0, sk1, sk2, sv0, sv1, sv2, bt_stride,
    N_HEADS: tl.constexpr, GROUP: tl.constexpr, HEAD: tl.constexpr, BS: tl.constexpr,
    TILE: tl.constexpr, SEG_TILES: tl.constexpr, SHORT_TILES: tl.constexpr, SHORT_SEGS: tl.constexpr,
    SHORT_MIN: tl.constexpr, NUM_SEG: tl.constexpr,
):
    b = tl.program_id(0)
    s = tl.program_id(1)
    L = tl.load(lens_ptr + b)
    lo, per_seg = _split(L, window, TILE, SEG_TILES, SHORT_TILES, SHORT_SEGS, SHORT_MIN)
    seg_lo = lo + s * per_seg * TILE
    seg_hi = tl.minimum(seg_lo + per_seg * TILE, L)
    if seg_lo >= seg_hi:
        return

    rows = tl.arange(0, N_HEADS)
    d = tl.arange(0, HEAD)
    q = tl.load(q_ptr + b.to(tl.int64) * sq0 + rows[:, None] * sq1 + d[None, :])
    # column c of a tile is token c % TILE of kv head c // TILE
    cols = tl.arange(0, 2 * TILE)
    kvh = cols // TILE
    own = (rows // GROUP)[:, None] == kvh[None, :]
    bt_row = bt_ptr + b.to(tl.int64) * bt_stride
    m_i = tl.full([N_HEADS], float("-inf"), tl.float32)
    l_i = tl.zeros([N_HEADS], tl.float32)
    acc = tl.zeros([N_HEADS, HEAD], tl.float32)
    for start in range(seg_lo, seg_hi, TILE):
        pos = start + cols % TILE
        live = (pos < seg_hi) & (pos >= lo)
        if window > 0:
            live = live & (pos >= L - window)
        blk = tl.load(bt_row + pos // BS, mask=live, other=0).to(tl.int64)
        slot = pos % BS
        kk = tl.load(k_ptr + (blk * sk0 + slot * sk1 + kvh * sk2)[:, None] + d[None, :], mask=live[:, None], other=0.0)
        vv = tl.load(v_ptr + (blk * sv0 + slot * sv1 + kvh * sv2)[:, None] + d[None, :], mask=live[:, None], other=0.0)
        sc = tl.dot(q, tl.trans(kk))
        sc = tl.where(own & live[None, :], sc * qk_scale, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.math.exp2(sc - m_safe[:, None])
        alpha = tl.math.exp2(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(vv.dtype), vv)
        m_i = m_new

    # VARIANT (kbcheck order 09): store at the absolute partition index, counted from token 0, instead of the
    # slot s counted from the first live partition that _merge reads; stores past NUM_SEG are dropped
    a = lo // (per_seg * TILE) + s
    keep = (rows >= 0) & (a < NUM_SEG)
    idx = (b.to(tl.int64) * N_HEADS + rows) * NUM_SEG + a
    tl.store(part_acc_ptr + idx[:, None] * HEAD + d[None, :], acc, mask=keep[:, None])
    tl.store(part_ml_ptr + idx * 2, m_i, mask=keep)
    tl.store(part_ml_ptr + idx * 2 + 1, l_i, mask=keep)


@triton.jit
def _merge(
    out_ptr, part_acc_ptr, part_ml_ptr, lens_ptr, window, so0, so1,
    N_HEADS: tl.constexpr, HEAD: tl.constexpr, TILE: tl.constexpr, SEG_TILES: tl.constexpr,
    SHORT_TILES: tl.constexpr, SHORT_SEGS: tl.constexpr, SHORT_MIN: tl.constexpr, NUM_SEG: tl.constexpr,
    HB: tl.constexpr,
):
    b = tl.program_id(0)
    L = tl.load(lens_ptr + b)
    lo, per_seg = _split(L, window, TILE, SEG_TILES, SHORT_TILES, SHORT_SEGS, SHORT_MIN)
    n_act = tl.cdiv(L - lo, per_seg * TILE)
    heads = tl.program_id(1) * HB + tl.arange(0, HB)
    segs = tl.arange(0, NUM_SEG)
    seg_ok = segs < n_act
    idx = (b.to(tl.int64) * N_HEADS + heads[:, None]) * NUM_SEG + segs[None, :]
    m = tl.load(part_ml_ptr + idx * 2, mask=seg_ok[None, :], other=float("-inf"))
    l = tl.load(part_ml_ptr + idx * 2 + 1, mask=seg_ok[None, :], other=0.0)
    d = tl.arange(0, HEAD)
    acc = tl.load(part_acc_ptr + idx[:, :, None] * HEAD + d[None, None, :], mask=seg_ok[None, :, None], other=0.0)
    mx = tl.max(m, 1)
    mx = tl.where(mx == float("-inf"), 0.0, mx)
    w = tl.math.exp2(m - mx[:, None])
    denom = tl.sum(l * w, 1)
    o = tl.sum(acc * w[:, :, None], 1) / tl.where(denom == 0.0, 1.0, denom)[:, None]
    tl.store(out_ptr + b.to(tl.int64) * so0 + heads[:, None] * so1 + d[None, :], o.to(out_ptr.dtype.element_ty))


# (smallest batch, tile, tiles per segment, warps), tuned on MI355X at 16 Q / 2 KV heads, head_dim 64, block 16,
# contexts 1..32768; a batch takes the row of the largest tuned batch <= it.
_PLAN = ((1, 32, 2, 2), (8, 32, 4, 2), (16, 32, 8, 2), (24, 32, 8, 1), (44, 32, 12, 1), (56, 32, 16, 1))


def plan(batch):
    pick = _PLAN[0]
    for row in _PLAN:
        if row[0] <= batch:
            pick = row
    return pick[1:]


def paged_decode(query, key_cache, value_cache, block_tables, context_lens, scale, window, out):
    batch, n_heads, head = query.shape
    tile, seg_tiles, warps = plan(batch)
    short_tiles = _SHORT // tile
    num_seg = triton.next_power_of_2(
        max(_SHORT_SEGS, triton.cdiv(block_tables.shape[1] * key_cache.shape[1], seg_tiles * tile))
    )
    part_acc = torch.zeros(batch * n_heads * num_seg * head, dtype=torch.float32, device=query.device)
    part_ml = torch.zeros(batch * n_heads * num_seg * 2, dtype=torch.float32, device=query.device)
    _segment[(batch, num_seg)](
        query, key_cache, value_cache, part_acc, part_ml, context_lens, block_tables,
        scale * _LOG2E, window,
        query.stride(0), query.stride(1), key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
        value_cache.stride(0), value_cache.stride(1), value_cache.stride(2), block_tables.stride(0),
        N_HEADS=n_heads, GROUP=n_heads // key_cache.shape[2], HEAD=head, BS=key_cache.shape[1], TILE=tile,
        SEG_TILES=seg_tiles, SHORT_TILES=short_tiles, SHORT_SEGS=_SHORT_SEGS, SHORT_MIN=_SHORT_MIN // tile,
        NUM_SEG=num_seg, num_warps=warps, num_stages=1,
    )
    hb = n_heads
    while hb > 1 and hb * num_seg * head > 4096:
        hb //= 2
    _merge[(batch, n_heads // hb)](
        out, part_acc, part_ml, context_lens, window, out.stride(0), out.stride(1),
        N_HEADS=n_heads, HEAD=head, TILE=tile, SEG_TILES=seg_tiles, SHORT_TILES=short_tiles,
        SHORT_SEGS=_SHORT_SEGS, SHORT_MIN=_SHORT_MIN // tile, NUM_SEG=num_seg, HB=hb, num_warps=4,
    )
    return out


def run(*, query, key_cache, value_cache, block_tables, context_lens, scale, kv_cache_dtype,
        kv_cache_layout, kv_cache_storage, alibi_slopes, sliding_window, logits_soft_cap, out_dtype, out):
    # kv_cache_dtype (auto), the NHD layout and no alibi are the schema's Point, logits_soft_cap is 0 by contract;
    # strides carry the cache storage
    paged_decode(query, key_cache, value_cache, block_tables, context_lens, scale, sliding_window, out)
