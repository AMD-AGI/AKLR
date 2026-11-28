# Variant of the delivered kernel caa6bfbe5226d564 (Qwen3.5 GDN decode, bf16 output, 64 rows) with the
# state and conv-history stores unmasked; everything else unchanged.
# Created by OpenAI
"""Qwen3.5 GDN decode with BF16 output for MI355X (gfx950), scheduled for 64 rows.

Exact MI355 GDN decode with batch-specialized state schedules.

B16 uses eight-token recurrent groups. B32/B96 retain two 64-row state tiles.
B64 fuses four value heads and precomputes FP32 SiLU gates alongside convolution,
then stages the gates in LDS until the final readout. This overlaps gate work
with the first state fetch without keeping the gates live across state updates.

Slot lookup remains device-side on every invocation, including graph replay.
Negative slots write zero output without accessing history, scratch or state.
State-store suppression compares exact bits, including the sign of zero.
"""
from typing import NamedTuple

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


class _StateSchedule(NamedTuple):
    rows: int
    row_pack: int
    columns: int
    load_cache: str
    store_cache: str
    dirty_words: int
    readout_first: bool = True
    asm_dirty: bool = False
    global_loads: bool = False
    waves: int = 0


_SCHEDULES = {
    16: _StateSchedule(rows=128, row_pack=1, columns=8,
                       load_cache=".cv", store_cache=".wb", dirty_words=4,
                       readout_first=False, asm_dirty=True),
    32: _StateSchedule(rows=64, row_pack=2, columns=16,
                       load_cache=".cv", store_cache=".wt", dirty_words=4, waves=2),
    96: _StateSchedule(rows=64, row_pack=2, columns=16,
                       load_cache=".cg", store_cache=".wb", dirty_words=16,
                       global_loads=True),
}


@gluon.jit
def _bf16_low(x):
    return x.to(gl.uint16).to(gl.bfloat16, bitcast=True).to(gl.float32)


@gluon.jit
def _bf16_high(x):
    return (x >> 16).to(gl.uint16).to(gl.bfloat16, bitcast=True).to(gl.float32)


@gluon.jit
def _conv4(h0, h1, h2, x, w0, w1, w2, w3):
    y = (h0 * w0).to(gl.bfloat16).to(gl.float32)
    y += (h1 * w1).to(gl.bfloat16).to(gl.float32)
    y += (h2 * w2).to(gl.bfloat16).to(gl.float32)
    y += (x * w3).to(gl.bfloat16).to(gl.float32)
    return (y / (1.0 + gl.exp(-y))).to(gl.bfloat16).to(gl.float32)


@gluon.jit
def _convolve_packed(QKVZ, W, token, pairs, hist, owned,
                     JOIN: gl.constexpr, OUTPUT: gl.constexpr):
    wp = W.to(gl.pointer_type(gl.uint32)) + pairs * 4
    # Padding waves read immutable weights, not another wave's live history.
    read_hist = gl.where(owned, hist, wp)
    h0 = gl.load(read_hist)
    h1 = gl.load(read_hist + 1)
    h2 = gl.load(read_hist + 2)
    x = gl.load(QKVZ.to(gl.pointer_type(gl.uint32)) + token * 2560 + pairs)
    w0 = gl.load(wp)
    w1 = gl.load(wp + 1)
    w2 = gl.load(wp + 2)
    w3 = gl.load(wp + 3)
    ya = _conv4(_bf16_low(h0), _bf16_high(h0), _bf16_low(h1), _bf16_low(x),
                _bf16_low(w0), _bf16_high(w0), _bf16_low(w1), _bf16_high(w1))
    yb = _conv4(_bf16_high(h1), _bf16_low(h2), _bf16_high(h2), _bf16_high(x),
                _bf16_low(w2), _bf16_high(w2), _bf16_low(w3), _bf16_high(w3))
    ya = gl.convert_layout(ya, gl.SliceLayout(2, JOIN))
    yb = gl.convert_layout(yb, gl.SliceLayout(2, JOIN))
    y = gl.join(ya, yb).reshape((h0.shape[0], 2 * h0.shape[1]))
    y = gl.convert_layout(y, OUTPUT)
    return y, (hist, h0, h1, h2, x)


@gluon.jit
def _commit_history(history, owned):
    hist, h0, h1, h2, x = history
    n0 = (h0 >> 16) | (h1 << 16)
    n1 = (x & 0xFFFF) | (h2 << 16)
    n2 = (h2 >> 16) | (x & 0xFFFF0000)
    dirty = owned  # store-all variant: every owned history word is written
    gl.store(hist, n0, dirty)
    gl.store(hist + 1, n1, dirty)
    gl.store(hist + 2, n2, dirty)


@gluon.jit
def _packed_conv(QKVZ, CS, IDX, W, C, scale, TOKENS: gl.constexpr,
                 PREGATE: gl.constexpr):
    CHANNELS: gl.constexpr = 3072
    WIDTH: gl.constexpr = 5120
    K: gl.constexpr = 128
    KH: gl.constexpr = 4
    TC: gl.constexpr = 4
    token = gl.program_id(0)
    group = gl.program_id(1)
    L: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [TC, 1], [1, 0])
    JO: gl.constexpr = gl.BlockedLayout([1, 1, 2], [1, 64, 1], [TC, 1, 1], [1, 0, 2])
    O: gl.constexpr = gl.BlockedLayout([1, 2], [1, 64], [TC, 1], [1, 0])
    tile = group * TC + gl.arange(0, TC, gl.SliceLayout(1, L))
    pair = gl.arange(0, K // 2, gl.SliceLayout(0, L))
    pidx = tile[:, None] * (K // 2) + pair[None, :]
    slot = gl.load(IDX + token).to(gl.int64)
    if slot >= 0:
        hist = CS.to(gl.pointer_type(gl.uint32)) + (slot * 1536 + pidx) * 3
        y, history = _convolve_packed(
            QKVZ, W, token, pidx, hist, True, JO, O,
        )
        ot = group * TC + gl.arange(0, TC, gl.SliceLayout(1, O))
        if group * TC < 2 * KH:
            y = y / gl.sqrt(gl.sum(y * y, 1)[:, None] + 1.0e-6)
            y = gl.where(ot[:, None] < KH, y * scale, y)
        ki = gl.arange(0, K, gl.SliceLayout(0, O))
        cp = C + token * 1024
        if group * TC < 2 * KH:
            offset = (ot[:, None] % KH) * (TOKENS * 1024)
            offset += gl.where(ot[:, None] < KH, 0, K)
            gl.store(cp + offset + ki[None, :], y)
        else:
            hv = ot[:, None] - 2 * KH
            vp = cp.to(gl.pointer_type(gl.bfloat16))
            offset = (hv // 4) * (2 * TOKENS * 1024) + 4 * K + (hv % 4) * K
            gl.store(vp + offset + ki[None, :], y)
            if PREGATE:
                z = gl.load(QKVZ + token * WIDTH + CHANNELS + hv * K + ki[None, :]).to(gl.float32)
                gate = z * (1.0 / (1.0 + gl.exp(-z)))
                gl.store(cp + (hv // 4) * (TOKENS * 1024) + 512 + (hv % 4) * K + ki[None, :], gate)
        _commit_history(history, True)


@gluon.jit
def _decay_beta(BA, AL, DT, token, head, BETA_FIRST: gl.constexpr = True):
    a = gl.load(BA + token * 32 + 16 + head).to(gl.float32)
    b = gl.load(BA + token * 32 + head).to(gl.float32)
    al = gl.load(AL + head)
    dt = gl.load(DT + head).to(gl.float32)
    x = a + dt
    sp = gl.where(x <= 20.0, gl.log(1.0 + gl.exp(x)), x)
    decay_log = -gl.exp(al) * sp
    if not BETA_FIRST:
        decay = gl.exp(decay_log)
    beta = (1.0 / (1.0 + gl.exp(-b))).to(BA.dtype.element_ty).to(gl.float32)
    if BETA_FIRST:
        decay = gl.exp(decay_log)
    return decay, beta


@gluon.jit
def _load_state(DS, offsets, P: gl.constexpr):
    if P.global_loads:
        return gl.load(DS + offsets, cache_modifier=P.load_cache)
    return gl.amd.cdna3.buffer_load(DS, offsets, cache=P.load_cache)


@gluon.jit
def _load_gate(QKVZ, W, token, head, E: gl.constexpr):
    eo = gl.arange(0, 128, E)
    z = gl.load(QKVZ + token * 5120 + 3072 + head * 128 + eo).to(gl.float32)
    gate = z * (1.0 / (1.0 + gl.exp(-z)))
    w = gl.load(W + eo).to(gl.float32)
    return gate, w


@gluon.jit
def _gated_rms(core, gate, weight, eps: gl.constexpr):
    axis: gl.constexpr = len(core.shape) - 1
    r = gl.rsqrt(gl.sum(core * core, axis) / 128 + eps)
    if axis > 0:
        r = gl.expand_dims(r, axis)
    y = core * r
    y *= weight
    y *= gate
    return y


@gluon.jit
def _store_changed_state(DS, offsets, old_bits, state, CACHE: gl.constexpr,
                         WORDS: gl.constexpr, ASM_DIRTY: gl.constexpr = False):
    gl.static_assert(WORDS >= 2 and 128 % WORDS == 0)
    rows: gl.constexpr = state.numel // 128
    state = state.reshape((rows, 128))
    offsets = offsets.reshape((rows, 128))
    old_bits = old_bits.reshape((rows, 128))
    new_bits = state.to(gl.uint32, bitcast=True)
    ol, oh = gl.split(old_bits.reshape((rows, 64, 2)))
    nl, nh = gl.split(new_bits.reshape((rows, 64, 2)))
    old_pairs = ol.to(gl.uint64) | (oh.to(gl.uint64) << 32)
    new_pairs = nl.to(gl.uint64) | (nh.to(gl.uint64) << 32)
    if ASM_DIRTY:
        gl.static_assert(WORDS == 4)
        op0, op1 = gl.split(old_pairs.reshape((rows, 32, 2)))
        np0, np1 = gl.split(new_pairs.reshape((rows, 32, 2)))
        dirty = gl.inline_asm_elementwise(
            "v_cmp_ne_u64_e64 vcc, $1, $3\n"
            "v_cndmask_b32 $0, 0, 1, vcc\n"
            "v_cmp_ne_u64_e64 vcc, $2, $4\n"
            "v_cndmask_b32 $0, $0, 1, vcc",
            "=&v,v,v,v,v,~{vcc}", [op0, op1, np0, np1],
            dtype=gl.int32, is_pure=True, pack=1,
        ) != 0
    else:
        dirty = gl.max((old_pairs != new_pairs).reshape((rows, 128 // WORDS, WORDS // 2)).to(gl.int32), 2) != 0
    groups = old_bits.reshape((rows, 128 // WORDS, WORDS))
    dirty = gl.convert_layout(dirty, gl.SliceLayout(2, groups.type.layout))
    mask, _ = gl.broadcast(dirty[:, :, None], groups)
    # store-all variant: every state segment is written, changed or not
    gl.amd.cdna3.buffer_store(state, DS, offsets, cache=CACHE)


@gluon.jit
def _advance_state(DS, offsets, state, q, k, v, decay, beta,
                   READOUT_FIRST: gl.constexpr, STORE_CACHE: gl.constexpr,
                   DIRTY_WORDS: gl.constexpr, ASM_DIRTY: gl.constexpr = False):
    axis: gl.constexpr = len(state.shape) - 1
    old_bits = state.to(gl.uint32, bitcast=True)
    state *= decay
    v -= gl.sum(state * k, axis)
    v *= beta
    state += gl.expand_dims(v, axis) * k
    if READOUT_FIRST:
        core = gl.sum(state * q, axis).to(gl.bfloat16)
    _store_changed_state(DS, offsets, old_bits, state, STORE_CACHE, DIRTY_WORDS, ASM_DIRTY)
    if not READOUT_FIRST:
        core = gl.sum(state * q, axis).to(gl.bfloat16)
    return core


@gluon.jit
def _recurrent(C, BA, AL, DT, DS, IDX, OUT, QKVZ, W, eps: gl.constexpr,
               TOKENS: gl.constexpr, P: gl.constexpr):
    ROWS: gl.constexpr = P.rows
    th = gl.program_id(0).to(gl.uint32)
    if ROWS == 128:
        token = (th // 128) * 8 + th % 8
        head = (th // 8) % 16
    else:
        token = th
        head = gl.program_id(1).to(gl.uint32)
    th = token * 16 + head
    kh = head // 4
    COLS: gl.constexpr = P.columns
    L: gl.constexpr = gl.BlockedLayout([P.row_pack, 4], [64 // COLS, COLS], [4, 1], [1, 0])
    gl.static_assert(ROWS == 64 or ROWS == 128)
    gl.static_assert(P.row_pack * (64 // COLS) * 4 <= ROWS)
    E: gl.constexpr = gl.BlockedLayout([2], [64], [4], [0])
    ko = gl.arange(0, 128, gl.SliceLayout(0, L))
    vo = gl.arange(0, ROWS, gl.SliceLayout(1, L))
    slot = gl.load(IDX + token)
    if slot < 0:
        zero = gl.full((ROWS,), 0, gl.float32, gl.SliceLayout(1, L))
        gl.store(OUT + th * 128 + vo, zero)
        if ROWS == 64:
            gl.store(OUT + th * 128 + 64 + vo, zero)
    else:
        so = vo[:, None] * 128 + ko[None, :]
        if P.global_loads:
            state_base = DS + slot * 262144 + head * 16384
        else:
            state_base = DS
            so += slot * 262144 + head * 16384
        state = _load_state(state_base, so, P)
        qp = C + token * 1024 + kh * (TOKENS * 1024)
        q = gl.load(qp + ko)
        k = gl.load(qp + 128 + ko)
        vp = (qp + 256).to(gl.pointer_type(gl.bfloat16)) + (head % 4) * 128
        v = gl.load(vp + vo).to(gl.float32)
        decay, beta = _decay_beta(BA, AL, DT, token, head)
        if ROWS == 128:
            eo = gl.arange(0, 128, E)
            gate = gl.load(qp + 512 + (head % 4) * 128 + eo)
            w = gl.load(W + eo).to(gl.float32)
        if ROWS == 64:
            readout = gl.allocate_shared_memory(gl.bfloat16, [128], gl.SwizzledSharedLayout(1, 1, 1, [0]))
        for chunk in gl.static_range(128 // ROWS):
            if chunk > 0:
                gate, w = _load_gate(QKVZ, W, token, head, E)
                so += ROWS * 128
                state = _load_state(state_base, so, P)
                v = gl.load(vp + ROWS + vo).to(gl.float32)
            core = _advance_state(
                state_base, so, state, q[None, :], k[None, :], v, decay, beta,
                P.readout_first, P.store_cache, P.dirty_words, P.asm_dirty,
            )
            if ROWS == 64:
                readout.slice(chunk * ROWS, ROWS, 0).store(core)
        if ROWS == 64:
            core = readout.load(E)
        core = gl.convert_layout(core.to(gl.float32), E)
        eo = gl.arange(0, 128, E)
        y = _gated_rms(core, gate, w, eps)
        gl.store(OUT + th * 128 + eo, y)


@gluon.jit
def _grouped_fused64(
    QKVZ, BA, CS, DS, IDX, CW, AL, DT, W, OUT, scale: gl.constexpr, eps: gl.constexpr
):
    token = gl.program_id(0)
    kh = gl.program_id(1)
    ROWS: gl.constexpr = 32
    CHUNKS: gl.constexpr = 128 // ROWS
    NW: gl.constexpr = 8
    COLS: gl.constexpr = 8
    RP: gl.constexpr = 1
    P: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [NW, 1], [1, 0])
    J: gl.constexpr = gl.BlockedLayout([1, 1, 2], [1, 64, 1], [NW, 1, 1], [1, 0, 2])
    O: gl.constexpr = gl.BlockedLayout([1, 2], [1, 64], [NW, 1], [1, 0])
    L: gl.constexpr = gl.BlockedLayout([1, RP, 4], [1, 64 // COLS, COLS], [4, NW // 4, 1], [2, 1, 0])
    H: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, L))
    K: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(1, L))
    V: gl.constexpr = gl.SliceLayout(2, L)
    E: gl.constexpr = gl.BlockedLayout([1, 2], [1, 64], [4, NW // 4], [1, 0])
    heads = kh * 4 + gl.arange(0, 4, H)
    eo = gl.arange(0, 128, gl.SliceLayout(0, E))
    eh = kh * 4 + gl.arange(0, 4, gl.SliceLayout(1, E))
    slot = gl.load(IDX + token)
    if slot < 0:
        gl.store(OUT + token * 2048 + eh[:, None] * 128 + eo[None, :], gl.full((4, 128), 0, gl.bfloat16, E))
    else:
        ko = gl.arange(0, 128, K)
        vr = gl.arange(0, ROWS, gl.SliceLayout(0, V))
        first_offsets = (slot * 262144 + heads[:, None, None] * 16384
                         + vr[None, :, None] * 128 + ko[None, None, :])
        state = gl.amd.cdna3.buffer_load(DS, first_offsets, cache=".cg")
        ch = gl.arange(0, 8, gl.SliceLayout(1, P))
        tile = gl.where(ch < 4, 8 + kh * 4 + ch, gl.where(ch % 2 == 0, kh, 4 + kh))
        pair = gl.arange(0, 64, gl.SliceLayout(0, P))
        pidx = tile[:, None] * 64 + pair[None, :]
        hist = CS.to(gl.pointer_type(gl.uint32)) + (slot.to(gl.int64) * 1536 + pidx) * 3
        owned = (ch[:, None] < 4) | (ch[:, None] >= 6)
        y, history = _convolve_packed(
            QKVZ, CW, token, pidx, hist, owned, J, O,
        )
        cy = gl.arange(0, 8, gl.SliceLayout(1, O))
        normalized = y / gl.sqrt(gl.sum(y * y, 1)[:, None] + 1.0e-6)
        normalized = gl.where(cy[:, None] == 6, normalized * scale, normalized)
        y = gl.where(cy[:, None] >= 6, normalized, y)
        sm = gl.allocate_shared_memory(gl.float32, [8, 128], gl.SwizzledSharedLayout(1, 1, 1, [1, 0]), y)
        z = gl.load(QKVZ + token * 5120 + 3072 + eh[:, None] * 128 + eo[None, :]).to(gl.float32)
        gate_value = z * (1.0 / (1.0 + gl.exp(-z)))
        # Shared descriptors insert the required cross-wave visibility barriers.
        gate_mem = gl.allocate_shared_memory(gl.float32,[4,128],gl.SwizzledSharedLayout(1,1,1,[1,0]),gate_value)
        _commit_history(history, owned)
        q = sm.slice(6, 1, 0).load(gl.SliceLayout(1, L)).reshape((128,))
        q = gl.convert_layout(q, K)
        k = sm.slice(7, 1, 0).load(gl.SliceLayout(1, L)).reshape((128,))
        k = gl.convert_layout(k, K)
        decay, beta = _decay_beta(BA, AL, DT, token, heads, BETA_FIRST=False)
        cores = gl.allocate_shared_memory(gl.bfloat16, [4, 128], gl.SwizzledSharedLayout(1, 1, 1, [1, 0]))
        for chunk in gl.static_range(CHUNKS):
            rows = chunk * ROWS + vr
            offsets = (slot * 262144 + heads[:, None, None] * 16384
                       + rows[None, :, None] * 128 + ko[None, None, :])
            current = state
            if chunk + 1 < CHUNKS:
                state = gl.amd.cdna3.buffer_load(DS, offsets + ROWS * 128, cache=".cg")
            with gl.amd.warp_pipeline_stage("state_load"):
                pass
            v = sm.slice(0, 4, 0).slice(chunk * ROWS, ROWS, 1).load(V)
            core = _advance_state(
                DS, offsets, current, q[None, None, :], k[None, None, :], v,
                decay[:, None, None], beta[:, None], True, ".wb", 16,
            )
            cores.slice(chunk * ROWS, ROWS, 1).store(core)
            with gl.amd.warp_pipeline_stage("state_update"):
                pass
        core = cores.load(E).to(gl.float32)
        gate = gate_mem.load(E)
        w = gl.load(W + eo).to(gl.float32)
        y = _gated_rms(core, gate, w[None, :], eps)
        gl.store(OUT + token * 2048 + eh[:, None] * 128 + eo[None, :], y)


def gdn_fused_decode(
    projected_qkvz: torch.Tensor,
    projected_ba: torch.Tensor,
    conv_state: torch.Tensor,
    delta_state: torch.Tensor,
    cache_indices: torch.Tensor,
    conv_weight: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    scale: float,
    eps: float,
    out: torch.Tensor,
) -> None:
    tokens = projected_qkvz.shape[0]
    if tokens == 64:
        _grouped_fused64[(tokens, 4)](
            projected_qkvz, projected_ba, conv_state, delta_state, cache_indices,
            conv_weight, a_log, dt_bias, norm_weight, out, scale, eps,
            num_warps=8, waves_per_eu=0,
        )
        return

    policy = _SCHEDULES[tokens]
    conv = torch.empty((4, tokens, 1024), device=projected_qkvz.device, dtype=torch.float32)
    _packed_conv[(tokens, 6)](
        projected_qkvz, conv_state, cache_indices, conv_weight, conv, scale,
        TOKENS=tokens, PREGATE=policy.rows == 128, num_warps=4,
    )
    grid = (tokens * 16,) if policy.rows == 128 else (tokens, 16)
    _recurrent[grid](
        conv, projected_ba, a_log, dt_bias, delta_state, cache_indices, out,
        projected_qkvz, norm_weight, eps, TOKENS=tokens, P=policy,
        num_warps=4, waves_per_eu=policy.waves,
    )


def run(
    *,
    projected_qkvz,
    projected_ba,
    conv_state,
    delta_state,
    cache_indices,
    conv_weight,
    a_log,
    dt_bias,
    norm_weight,
    scale,
    eps,
    normalized,
):
    gdn_fused_decode(
        projected_qkvz,
        projected_ba,
        conv_state,
        delta_state,
        cache_indices,
        conv_weight,
        a_log,
        dt_bias,
        norm_weight,
        scale=scale,
        eps=eps,
        out=normalized,
    )
