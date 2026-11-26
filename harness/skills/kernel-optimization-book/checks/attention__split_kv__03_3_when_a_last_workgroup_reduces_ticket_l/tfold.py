"""E10's place rebuilt: sglang's shipping Triton split-K sparse-MLA decode (`_sparse_mla_split_k_kernel` +
`_sparse_mla_reduce_kernel`, what the dsa_sparse_mla_decode baseline runs) and a "last CTA reduces" ticket fold of
the same split kernel. The fold kernel below is the shipping split kernel's text unchanged up to its partial stores,
then: stores write-through (.wt), a CTA barrier, one gpu-scope atomic_add on a per-(token, head block) counter with
the given memory order, and the CTA that takes the last ticket reduces its (token, head block) over every active
split (a loop over the splits, each iteration loading that split's [16 heads x 512] partial, .cg loads) and resets
the counter. Arms (make_run): pair (the shipping two launches), split_only (the split launch alone: timing only,
output not written), fold_relaxed / fold_release / fold_acqrel (one launch, ticket of that memory order; release
and acq_rel at gpu scope put agent-scope fences around the atomic)."""
import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.dsa import triton_sparse_mla as S
from sglang.kernels.ops.attention.dsa.triton_sparse_mla_decode import _gfx950_sparse_mla_decode_tile_config

_G = tl.constexpr(128)


@triton.jit
def _fold_kernel(
    q_nope_ptr, q_rope_ptr, kv_ptr, idx_ptr, lse_partial_ptr, acc_partial_ptr, out_ptr, cnt_ptr, qk_scale, fp8_max,
    topk: tl.constexpr, H: tl.constexpr, KV_DIM: tl.constexpr, D_V: tl.constexpr, D_TAIL: tl.constexpr,
    NUM_GROUPS: tl.constexpr, STRIDE_QN_T: tl.constexpr, STRIDE_QN_H: tl.constexpr, STRIDE_QR_T: tl.constexpr,
    STRIDE_QR_H: tl.constexpr, USE_FP8_DOT: tl.constexpr, KV_SPLITS: tl.constexpr, BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr, ACTIVE_SPLITS: tl.constexpr, ACTIVE_SPLITS_POW2: tl.constexpr, SEM: tl.constexpr,
):
    t = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_k = tl.program_id(2)
    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H
    dt = tl.arange(0, D_TAIL)
    g = tl.arange(0, _G)
    input_type = kv_ptr.dtype.element_ty if USE_FP8_DOT else tl.bfloat16
    if USE_FP8_DOT:
        p_dot_scale = 1.0 / fp8_max
    else:
        p_dot_scale = 1.0
    qn_row = q_nope_ptr + t * STRIDE_QN_T + h_offs[:, None] * STRIDE_QN_H
    q0 = tl.load(qn_row + g[None, :], mask=h_mask[:, None], other=0.0).to(input_type)
    q1 = tl.load(qn_row + (_G + g)[None, :], mask=h_mask[:, None], other=0.0).to(input_type)
    q2 = tl.load(qn_row + (2 * _G + g)[None, :], mask=h_mask[:, None], other=0.0).to(input_type)
    q3 = tl.load(qn_row + (3 * _G + g)[None, :], mask=h_mask[:, None], other=0.0).to(input_type)
    q_tail = tl.load(q_rope_ptr + t * STRIDE_QR_T + h_offs[:, None] * STRIDE_QR_H + dt[None, :],
                     mask=h_mask[:, None], other=0.0).to(input_type)
    tiles_per_segment = tl.cdiv(topk, KV_SPLITS * BLOCK_K)
    if pid_k * tiles_per_segment * BLOCK_K >= topk:
        return
    num_tiles = tl.cdiv(topk, BLOCK_K)
    tile_start = pid_k * tiles_per_segment
    tile_end = tl.minimum((pid_k + 1) * tiles_per_segment, num_tiles)
    neg_large = -3.4028234663852886e38
    m_i = tl.full((BLOCK_H,), neg_large, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_H, _G), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_H, _G), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_H, _G), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_H, _G), dtype=tl.float32)
    k_offs = tl.arange(0, BLOCK_K)
    for j in tl.range(tile_start, tile_end, num_stages=3):
        k_pos = j * BLOCK_K + k_offs
        valid = k_pos < topk
        slot = tl.load(idx_ptr + t * topk + k_pos, mask=valid, other=0)
        valid = valid & (slot >= 0)
        page = tl.where(valid, slot, 0).to(tl.int64)
        kv_base = kv_ptr + page[:, None] * KV_DIM
        kv0 = tl.load(kv_base + g[None, :], mask=valid[:, None], other=0.0).to(input_type)
        kv1 = tl.load(kv_base + (_G + g)[None, :], mask=valid[:, None], other=0.0).to(input_type)
        kv2 = tl.load(kv_base + (2 * _G + g)[None, :], mask=valid[:, None], other=0.0).to(input_type)
        kv3 = tl.load(kv_base + (3 * _G + g)[None, :], mask=valid[:, None], other=0.0).to(input_type)
        kv_tail = tl.load(kv_base + (D_V + dt)[None, :], mask=valid[:, None], other=0.0).to(input_type)
        scores = tl.dot(q0, tl.trans(kv0))
        scores += tl.dot(q1, tl.trans(kv1))
        scores += tl.dot(q2, tl.trans(kv2))
        scores += tl.dot(q3, tl.trans(kv3))
        scores += tl.dot(q_tail, tl.trans(kv_tail))
        scores = scores * qk_scale
        scores = tl.where(valid[None, :], scores, neg_large)
        m_block = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_block)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(scores - m_new[:, None])
        l_new = l_i * alpha + tl.sum(p, axis=1)
        if USE_FP8_DOT:
            p_dot = (p * fp8_max).to(input_type)
        else:
            p_dot = p.to(input_type)
        acc0 = acc0 * alpha[:, None] + tl.dot(p_dot, kv0).to(tl.float32) * p_dot_scale
        acc1 = acc1 * alpha[:, None] + tl.dot(p_dot, kv1).to(tl.float32) * p_dot_scale
        acc2 = acc2 * alpha[:, None] + tl.dot(p_dot, kv2).to(tl.float32) * p_dot_scale
        acc3 = acc3 * alpha[:, None] + tl.dot(p_dot, kv3).to(tl.float32) * p_dot_scale
        m_i = m_new
        l_i = l_new
    denom = tl.maximum(l_i, 1.0e-30)
    inv_denom = 1.0 / denom
    has_data = l_i > 0.0
    acc0 = tl.where(has_data[:, None], acc0 * inv_denom[:, None], 0.0)
    acc1 = tl.where(has_data[:, None], acc1 * inv_denom[:, None], 0.0)
    acc2 = tl.where(has_data[:, None], acc2 * inv_denom[:, None], 0.0)
    acc3 = tl.where(has_data[:, None], acc3 * inv_denom[:, None], 0.0)
    lse = tl.where(has_data, tl.log2(l_i) + m_i, neg_large)
    H_padded = tl.cdiv(H, BLOCK_H) * BLOCK_H
    lse_base = t * KV_SPLITS * H_padded + pid_k * H_padded
    tl.store(lse_partial_ptr + lse_base + h_offs, lse, mask=h_mask, cache_modifier=".wt")
    ap_base = t * KV_SPLITS * H_padded * D_V + pid_k * H_padded * D_V
    rows = acc_partial_ptr + ap_base + h_offs[:, None] * D_V
    tl.store(rows + g[None, :], acc0.to(tl.bfloat16), mask=h_mask[:, None], cache_modifier=".wt")
    tl.store(rows + (_G + g)[None, :], acc1.to(tl.bfloat16), mask=h_mask[:, None], cache_modifier=".wt")
    tl.store(rows + (2 * _G + g)[None, :], acc2.to(tl.bfloat16), mask=h_mask[:, None], cache_modifier=".wt")
    tl.store(rows + (3 * _G + g)[None, :], acc3.to(tl.bfloat16), mask=h_mask[:, None], cache_modifier=".wt")
    # ---- the fold: a ticket per (token, head block); the last CTA to arrive reduces every split ----
    tl.debug_barrier()
    cnt = cnt_ptr + t * tl.num_programs(1) + pid_h
    ticket = tl.atomic_add(cnt, 1, sem=SEM, scope="gpu")
    if ticket == ACTIVE_SPLITS - 1:
        k_all = tl.arange(0, ACTIVE_SPLITS_POW2)
        lse_all = tl.load(lse_partial_ptr + t * KV_SPLITS * H_padded + k_all[:, None] * H_padded + h_offs[None, :],
                          mask=(k_all < ACTIVE_SPLITS)[:, None] & h_mask[None, :], other=-3.4e38,
                          cache_modifier=".cg")
        lse_max = tl.max(lse_all, axis=0)
        w_sum = tl.sum(tl.exp2(lse_all - lse_max[None, :]), axis=0)
        lnorm = lse_max + tl.log2(tl.maximum(w_sum, 1.0e-30))
        d = tl.arange(0, D_V)
        o = tl.zeros((BLOCK_H, D_V), dtype=tl.float32)
        for k in range(ACTIVE_SPLITS):
            lse_k = tl.load(lse_partial_ptr + t * KV_SPLITS * H_padded + k * H_padded + h_offs, mask=h_mask,
                            other=-3.4e38, cache_modifier=".cg")
            a_k = tl.load(acc_partial_ptr + t * KV_SPLITS * H_padded * D_V + k * H_padded * D_V
                          + h_offs[:, None] * D_V + d[None, :], mask=h_mask[:, None], other=0.0,
                          cache_modifier=".cg").to(tl.float32)
            o += a_k * tl.exp2(lse_k - lnorm)[:, None]
        tl.store(out_ptr + t * H * D_V + h_offs[:, None] * D_V + d[None, :], o.to(tl.bfloat16), mask=h_mask[:, None])
        tl.store(cnt, 0)


_counters = {}


def _plan(q, kv_cache, topk_indices, splits=None):
    """The shipping launcher's choices (triton_sparse_mla_decode_splitk, fp8 KV on gfx950)."""
    bs, H, _ = q.shape
    topk = topk_indices.shape[-1]
    BLOCK_H = 16
    kv = kv_cache.view(kv_cache.shape[0], 1, -1)
    BLOCK_K = S._sparse_mla_block_k(kv)
    nhb = (H + BLOCK_H - 1) // BLOCK_H
    max_kv_splits = max(1, topk // S._PREFERRED_BLOCK_K)
    num_cu = S._cu_count(q.device)
    base_ctas = max(1, bs * nhb)
    opt = H == 16 and S._is_gfx950_sparse_mla_fp8(kv.dtype, H, 512, 64, 576)
    if opt:
        BLOCK_K, max_kv_splits = _gfx950_sparse_mla_decode_tile_config(base_ctas, topk, BLOCK_K, max_kv_splits)
    ks = min(S._kv_splits_heuristic(bs, H, BLOCK_H, num_cu=num_cu, target_wg_per_cu=1.0,
                                    max_kv_splits=max_kv_splits), max_kv_splits)
    if opt:
        ks = S._gfx950_sparse_mla_kv_splits(base_ctas, topk, BLOCK_K, num_cu, ks, max_kv_splits)
    if splits:  # forced (the shipping launcher's kv_splits argument)
        ks = min(splits, max_kv_splits)
    tps = (topk + ks * BLOCK_K - 1) // (ks * BLOCK_K)
    active = min((topk + tps * BLOCK_K - 1) // (tps * BLOCK_K), ks)
    warps = S._gfx950_sparse_mla_num_warps(base_ctas, active, num_cu) if opt else 4
    return dict(bs=bs, H=H, topk=topk, BLOCK_H=BLOCK_H, BLOCK_K=BLOCK_K, nhb=nhb, ks=ks, active=active,
                warps=warps, opt=opt, kv=kv)


def splits_of(n_tokens, n_heads=16):
    q = torch.empty((n_tokens, n_heads, 576), dtype=torch.float8_e4m3fn, device="cuda")
    kv = torch.empty((65536, 576), dtype=torch.float8_e4m3fn, device="cuda")
    ix = torch.empty((n_tokens, 2048), dtype=torch.int32, device="cuda")
    p = _plan(q, kv, ix)
    return p["ks"], p["active"], p["warps"]


def make_run(mode, splits=None):
    """splits: force kv_splits (sglang's launcher takes it too); None: the shipping heuristic."""
    def run(*, q, kv_cache, topk_indices, sm_scale, output):
        p = _plan(q, kv_cache, topk_indices, splits)
        assert p["ks"] > 1, "these arms are split-K arms"
        bs, H, BLOCK_H, BLOCK_K, ks, active = p["bs"], p["H"], p["BLOCK_H"], p["BLOCK_K"], p["ks"], p["active"]
        hp = p["nhb"] * BLOCK_H
        lse_p = torch.empty(bs * ks * hp, dtype=torch.float32, device=q.device)
        acc_p = torch.empty(bs * ks * hp * 512, dtype=torch.bfloat16, device=q.device)
        q_nope, sqn_t, sqn_h = S._row_strides(q[..., :512])
        q_rope, sqr_t, sqr_h = S._row_strides(q[..., 512:])
        idx = topk_indices.contiguous()
        common = dict(topk=p["topk"], H=H, KV_DIM=576, D_V=512, D_TAIL=64, NUM_GROUPS=4, STRIDE_QN_T=sqn_t,
                      STRIDE_QN_H=sqn_h, STRIDE_QR_T=sqr_t, STRIDE_QR_H=sqr_h, USE_FP8_DOT=True, KV_SPLITS=ks,
                      BLOCK_H=BLOCK_H, BLOCK_K=BLOCK_K, num_warps=p["warps"], num_stages=2)
        grid = (bs, p["nhb"], ks)
        qk = float(sm_scale) * S._LOG2E
        with S._no_async_copy():
            if mode in ("pair", "split_only"):
                S._sparse_mla_split_k_kernel[grid](q_nope, q_rope, p["kv"], idx, lse_p, acc_p, qk, S._FP8_MAX,
                                                   **common)
                if mode == "pair":
                    dch = S._reduce_d_chunk(active, bs * H) if p["opt"] else 64
                    S._sparse_mla_reduce_kernel[(bs, H, (512 + dch - 1) // dch)](
                        lse_p, acc_p, output, H=H, D_V=512, KV_SPLITS=ks, ACTIVE_SPLITS=active,
                        ACTIVE_SPLITS_POW2=S._next_pow2(active), D_CHUNK=dch, BLOCK_K=BLOCK_K, num_warps=4)
            else:
                key = (q.device, bs * p["nhb"])
                if key not in _counters:
                    _counters[key] = torch.zeros(bs * p["nhb"], dtype=torch.int32, device=q.device)
                sem = {"fold_relaxed": "relaxed", "fold_release": "release", "fold_acqrel": "acq_rel"}[mode]
                _fold_kernel[grid](q_nope, q_rope, p["kv"], idx, lse_p, acc_p, output, _counters[key], qk,
                                   S._FP8_MAX, ACTIVE_SPLITS=active, ACTIVE_SPLITS_POW2=S._next_pow2(active),
                                   SEM=sem, **common)
    return run


def compiled_regs(mode_kernel):
    """(vgprs, spills) of the last compiled specialization of a kernel ('split', 'fold')."""
    k = S._sparse_mla_split_k_kernel if mode_kernel == "split" else _fold_kernel
    out = []
    for cache in k.device_caches.values():
        for ck in cache[0].values():
            out.append((ck.n_regs, ck.n_spills, ck.metadata.num_warps if hasattr(ck, "metadata") else None))
    return out
