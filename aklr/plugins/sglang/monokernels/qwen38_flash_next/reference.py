# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The Qwen3.8-Flash-Next launches' references: SGLang's Qwen4-Exp math, in float32, rounded where the launches
round (each bf16 hand-off, the FP8 activations of the W8A8 projections), on the contracts' row-major tensors.

A decoder layer: the attention side's hyper-connection mix (``mix``), the attention (``gdn_attention`` /
``qsa_attention``), its output folded into the streams (``combine``), the MLP side's mix, the MoE (``moe``) and its
combine. The launches around the layers: the prelude (``prelude``: token and n-gram embeddings), layer 1's PLE
(``ple``), the MTP draft's input fusion (``mtp_fusion``) and the model-level mixer (``final_mix``)."""

from __future__ import annotations

import math

import torch

from aklr.core.contract.reference import OpReference
from aklr.core.contract.semantics import to_float32

HIDDEN = 2560


HC = 4


HC_DIM = HC * HIDDEN


HC_LOWRANK = 320


EPS = 1e-6


NPART = HIDDEN // 16


NGRAM_HEADS = 16


HEADS_PER_NGRAM = 8


NGRAM_DIM = 160


PLE_WINDOW = 9


PLE_DILATION = 3


def bf(x: torch.Tensor) -> torch.Tensor:
    """Round to bf16 (round-to-nearest-even), back to fp32."""
    return x.to(torch.bfloat16).float()


def stream_ssq(h: torch.Tensor) -> torch.Tensor:
    """[T, 4 * 2560] -> fp32 [T, 4, 160]: sums of squares per row, stream and 16 columns."""
    hf = h.float().reshape(h.shape[0], HC, NPART, 16)
    return (hf * hf).sum(-1)


def _rstd(ss: torch.Tensor, n: int) -> torch.Tensor:
    return torch.rsqrt(ss / n + EPS)


def mix(h, h_ssq, norm_w, down, up, *, branch=None):
    """A layer side's hyper-connection mix (SGLang ``GatedResidual.mix`` + the combine gate), as ``stage_mix`` runs it.

    Inputs: ``h`` bf16 [T, 10240] the streams; ``h_ssq`` fp32 [T, 4, 160] (or None: recomputed); ``norm_w`` bf16
    [10240] (applied as 1 + w); ``down`` bf16 [336, 10240]: rows 0..319 the mix-down weight, rows 320..323 the
    block-inject rows (the combine gate), rows 324..335 zero; ``up`` bf16 [10240, 320] (row b * 2560 + j: stream b,
    column j). ``branch``: the kernel's split (default: ``T in (4, 8, 16)``; pass False for the prelude's embedding
    source, which always takes the 10-slice path).

    Math (rstd[t, b] = rsqrt(S[t, b] / 2560 + 1e-6), S the stream's sum of squares):
      branch=False (10 K slices of 1024): S = sum_g h_ssq[t, b, g] (h_ssq as given; recomputed from h if None);
        Hn = bf(h * rstd * (1 + w))                                  (bf16 B operand of the down GEMV)
        d  = (W_down @ Hn) ; g = W_inj @ Hn                          (fp32, split-K partials summed)
      branch=True (one K slice a stream): S recomputed from h (h_ssq unused);
        Hb = bf(h * (1 + w))                                         (bf16 B operand)
        d  = sum_b rstd[b] * (W_down[:, b] @ Hb[b]) ; g likewise     (rstd applied after the GEMV)
      a      = bf(silu(d / 4))                                       [T, 320] (bf16 staged for the up GEMM)
      u      = W_up @ a                                              [T, 10240] fp32
      Hn_up  = bf(h * rstd * (1 + w))                                (the up epilogue's normed stream, both splits)
      x      = bf(mean_b sigmoid(u[b]) * Hn_up[b])                   [T, 2560] bf16 (the attention / MoE input)
      gate   = 2 * sigmoid(g / 4)                                    [T, 4] fp32 (combine's gate, never rounded)

    Rounding points mirrored: Hn / Hb (bf16 LDS staging), the down GEMV's output kept fp32, a = bf16 (LDS staging of
    silu), the up epilogue's Hn_up bf16, x bf16 (mailbox mixx / the x_out store); the gate stays fp32.
    Returns ``(x bf16 [T, 2560], gate fp32 [T, 4])``.
    """
    T = h.shape[0]
    if branch is None:
        branch = T in (4, 8, 16)
    hf = h.float().reshape(T, HC, HIDDEN)
    w1 = 1.0 + norm_w.float().reshape(HC, HIDDEN)
    wd = down.float()
    w_down, w_inj = wd[:HC_LOWRANK], wd[HC_LOWRANK : HC_LOWRANK + HC]
    if branch or h_ssq is None:
        ss = (hf * hf).sum(-1)
    else:
        ss = h_ssq.float().sum(-1)
    rstd = _rstd(ss, HIDDEN)  # [T, 4]
    hn = bf(hf * rstd[..., None] * w1)  # [T, 4, 2560]
    if branch:
        hb = bf(hf * w1)
        wdb = w_down.reshape(HC_LOWRANK, HC, HIDDEN)
        wib = w_inj.reshape(HC, HC, HIDDEN)
        d = torch.einsum("tbk,nbk->tbn", hb, wdb)
        g = torch.einsum("tbk,nbk->tbn", hb, wib)
        d = (d * rstd[..., None]).sum(1)
        g = (g * rstd[..., None]).sum(1)
    else:
        hflat = hn.reshape(T, HC_DIM)
        d = hflat @ w_down.t()
        g = hflat @ w_inj.t()
    d = d * (1.0 / HC)
    a = bf(d * torch.sigmoid(d))
    u = (a @ up.float().t()).reshape(T, HC, HIDDEN)
    x = (torch.sigmoid(u) * hn).sum(1) * (1.0 / HC)
    gate = 2.0 * torch.sigmoid(g * (1.0 / HC))
    return x.to(torch.bfloat16), gate.float()


def final_mix(h, h_ssq, norm_w, down, up, *, branch=None):
    """The model-level hyper-connection mixer (SGLang's ``_MixStreams``): ``mix`` with no combine (its down's last
    tile is zero: no gate). Returns ``hidden`` bf16 [T, 2560] (the kernel's ``x_out`` store of the mix output)."""
    x, _ = mix(h, h_ssq, norm_w, down, up, branch=branch)
    return x


def combine(h, y, gate):
    """Fold a sublayer's 2560-wide output into the 4 streams (``combine_rows``, SGLang ``GatedResidual.combine``).

    ``h`` bf16 [T, 10240] (the mix's input streams), ``y`` [T, 2560] the block output, ``gate`` fp32 [T, 4] (``mix``'s).
      h_new[t, b * 2560 + j] = bf(h[t, b, j] + y[t, j] * gate[t, b])
      ssq[t, b, g]           = sum_{c < 16} h_new[t, b, 16 g + c]^2   (fp32 of the bf16 values)
    Rounding: ``y`` is the kernel's fp32 GEMM / MoE reduction (o_proj / out_proj output x row scale x activation
    scale; the MoE down sum), never rounded to bf16 before the combine (SGLang's block output is bf16): pass it fp32.
    h_new bf16. (The kernel writes ssq only for T not in (4, 8, 16); see the module docstring.)
    Returns ``(h_new bf16 [T, 10240], ssq fp32 [T, 4, 160])``.
    """
    T = h.shape[0]
    hn = h.float().reshape(T, HC, HIDDEN) + y.float()[:, None, :] * gate.float()[..., None]
    h_new = hn.reshape(T, HC_DIM).to(torch.bfloat16)
    return h_new, stream_ssq(h_new)


def _u64_mod(m: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """(m as uint64) % v for int64 m and 0 < v < 2^62 (the kernel's unsigned remainder)."""
    r = torch.remainder(m, v)  # floor mod: m mod v for m >= 0
    neg = m < 0
    if bool(neg.any()):
        two63 = (torch.remainder(torch.full_like(v, (1 << 63) - 1), v) + 1) % v  # 2^63 mod v
        two64 = (two63 * 2) % v
        r = torch.where(neg, (r + two64) % v, r)
    return r


def ngram_ids(t0, t1, t2, ngram_meta, eos_token_id):
    """The 16 PLE n-gram ids of tokens (t0, t1, t2) = (two before, one before, this one): int64 [T, 16]."""
    meta = ngram_meta.long()
    m0, m1, m2 = meta[0], meta[1], meta[2]
    vsz = meta[3 : 3 + NGRAM_HEADS]
    off = meta[3 + NGRAM_HEADS : 3 + 2 * NGRAM_HEADS]
    eos = torch.full_like(t0, int(eos_token_id))
    p2 = torch.where((t0 == eos) | (t1 == eos), eos, t0)
    mix2 = (t2 * m0) ^ (t1 * m1)  # int64 wrapping products
    mix3 = mix2 ^ (p2 * m2)
    hd = torch.arange(NGRAM_HEADS, device=t0.device)
    m = torch.where(hd[None, :] < HEADS_PER_NGRAM, mix2[:, None], mix3[:, None])
    return _u64_mod(m, vsz[None, :].expand_as(m)) + off[None, :]


def prelude(
    input_ids,
    embed_weight,
    ngram_table,
    ngram_scale,
    ngram_meta,
    ngram_context,
    ngram_inter_context,
    req_pool_indices,
    mamba_map,
    eos_token_id,
    L,
):
    """What launch 0 (``qwen38_verify_entry``) does before layer 0's mix (``stage_prelude`` + the "embed" source).

    Rows: R = T / L requests, row t = request r = t // L, step j = t % L; slot s_r = mamba_map[req_pool_indices[r]].

    - Streams: h[t, b * 2560 + k] = embed_weight[input_ids[t], k] for each stream b (bf16 copy, no rounding);
      ssq = their sums of squares (the kernel's ``embed_rstd`` recomputes the rstd from the embedding row; pass this
      ssq to ``mix(..., branch=False)`` for layer 0's attention mix; the 10-slice path).
    - The request's token sequence c: c[-2], c[-1] = ngram_context[s_r, 0], ngram_context[s_r, 1] (the history before
      the step), c[k] = input_ids[r * L + k] for k = 0 .. L - 1. Row t's tokens: t0 = c[j - 2], t1 = c[j - 1],
      t2 = c[j].
    - The EOS rule (SGLang's ``_shift_right_ignore_eos``: the history restarts after an EOS): the 3-gram's oldest
      token p2 = eos if (t0 == eos or t1 == eos) else t0; the 2-gram's t1 is taken as is (an EOS t1 equals its EOS
      substitute); t2 is never substituted.
    - The hash (meta = ngram_meta: m0, m1, m2 = meta[0:3]; vocab sizes V[h] = meta[3 + h], offsets O[h] = meta[19 + h]):
      mix2 = (t2 * m0) XOR (t1 * m1), mix3 = mix2 XOR (p2 * m2) (int64 wrapping products);
      heads 0..7 (2-grams): id[h] = (mix2 as uint64) % V[h] + O[h]; heads 8..15 (3-grams): (mix3 as uint64) % V[h]
      + O[h]. (SGLang uses a signed floor remainder: identical while the products stay non-negative, as SGLang's
      multipliers (odd, < 2^63 / vocab) guarantee.)
    - ple_embedding[t, 160 h + c] = bf(float(ngram_table[id[h], c]) * float(ngram_scale[0])): the FP8 E4M3 row
      converted exactly to bf16 (cvt_scalef32_pk_bf16_fp8, scale 1), times the bf16 scale in fp32, rounded to bf16
      (SGLang: the bf16 embedding times the bf16 weight_scale).
    - ngram_inter_context[r, j] = (t1, t2) = (c[j - 1], c[j]): the last two tokens after step j, raw (no EOS
      substitution), for rows r < R, steps j < L; everything else unchanged.

    Returns ``(h bf16 [T, 10240], ssq fp32 [T, 4, 160], ple_embedding bf16 [T, 2560], ngram_inter_context_new)``.
    """
    T = input_ids.shape[0]
    R = T // L
    dev = input_ids.device
    ids = input_ids.long()
    emb = embed_weight[ids]  # bf16 [T, 2560]
    h = emb.repeat(1, HC).contiguous()
    ssq = stream_ssq(h)

    slots = mamba_map.long()[req_pool_indices.long()]  # [R]
    hist = ngram_context.long()[slots]  # [R, 2]
    seq = torch.cat([hist, ids.reshape(R, L)], dim=1)  # [R, L + 2]: c[-2], c[-1], c[0..L-1]
    j = torch.arange(L, device=dev)
    t0 = seq[:, j].reshape(T)
    t1 = seq[:, j + 1].reshape(T)
    t2 = seq[:, j + 2].reshape(T)
    nid = ngram_ids(t0, t1, t2, ngram_meta, eos_token_id)  # [T, 16]
    # gather the FP8 rows as bytes (FP8 indexing kernels are not on every backend), then widen exactly
    rows = ngram_table.view(torch.uint8)[nid.reshape(-1)].view(ngram_table.dtype)
    rows = rows.float().reshape(T, NGRAM_HEADS * NGRAM_DIM)
    scale = ngram_scale.reshape(-1)[0].float()
    ple_embedding = (rows * scale).to(torch.bfloat16)

    ictx = ngram_inter_context.clone()
    ictx[:R, :L, 0] = t1.reshape(R, L).to(ictx.dtype)
    ictx[:R, :L, 1] = t2.reshape(R, L).to(ictx.dtype)
    return h, ssq, ple_embedding, ictx


def ple(
    h,
    h_ssq,
    ple_embedding,
    ple_weight,
    ple_norm_key,
    ple_norm_query,
    ple_norm_conv,
    ple_conv_weight,
    ple_state,
    ple_inter_state,
    req_pool_indices,
    mamba_map,
    L,
):
    """Layer 1's per-layer embedding (``stage_ple_proj`` + ``stage_ple_apply``; SGLang ``Qwen4ExpPLELayer``), before
    its attention mix. ``h_ssq`` is unused: the kernel recomputes the query norm from ``h`` (kept in the signature for
    symmetry). Per row t (request r = t // L, step j = t % L, slot s_r = mamba_map[req_pool_indices[r]]), stream b:

      kv    = bf(ple_embedding @ ple_weight^T)                      [T, 12800] (bf16 mailbox ple_kv)
      key   = kv[:, :10240] as [4, 2560]; val = kv[:, 10240:] [2560] (shared by the 4 streams)
      kn    = bf(key * rsqrt(mean_b(key^2) + eps) * (1 + w_key))     (per-stream RMS over 2560)
      qn    = bf(h   * rsqrt(mean_b(h^2)   + eps) * (1 + w_query))   (h: the bf16 streams; rstd recomputed)
      s     = bf(sum_k bf(kn * qn))                                  (each product bf16, fp32 sum, bf16)
      s     = bf(s / sqrt(2560)); r = bf(sqrt(max(|s|, 1e-6))); a = bf(sigmoid(bf(r * sign(s))))
      gv    = bf(a[b] * val)                                         [4, 2560] (the gated value)
      gvn   = bf(gv * rsqrt(mean_b(gv^2) + eps) * (1 + w_conv))
      the dilated (3) causal short conv per channel c of the 10240, over the window
        win = ple_state[s_r, c, 0..8] (oldest first) ++ gvn of the request's rows 0 .. j:
        w = the last 10 entries; cv = bf(sum_k conv_weight[c, k] * w[3 k]) (fp32 sum of bf16 products);
        cv = bf(cv * sigmoid(cv)) (silu)
      out   = bf(gv + cv); h_new = bf(h + out)
      ple_inter_state[r, j, c, :] = the window after token j: w[1..9] (bf16), rows r < R, steps j < L.
    Rounding points mirrored: kv bf16, kn / qn bf16, every kn*qn product bf16, the gate chain's bf16 steps, gv and gvn
    bf16, cv bf16 before and after silu, out bf16, h_new bf16. ``ple_state`` is not written (a verify).
    Returns ``(h_new bf16 [T, 10240], ssq fp32 [T, 4, 160], ple_inter_state_new)`` (ssq: of h_new, per 16 columns;
    the kernel's own partials, only for T not in (4, 8, 16), are per 40 channels: [T, 4, 64], same sums).
    """
    del h_ssq
    T = h.shape[0]
    R = T // L
    kv = bf(ple_embedding.float() @ ple_weight.float().t())
    key = kv[:, :HC_DIM].reshape(T, HC, HIDDEN)
    val = kv[:, HC_DIM:]
    hf = h.float().reshape(T, HC, HIDDEN)
    wk = 1.0 + ple_norm_key.float().reshape(HC, HIDDEN)
    wq = 1.0 + ple_norm_query.float().reshape(HC, HIDDEN)
    wc = 1.0 + ple_norm_conv.float().reshape(HC, HIDDEN)
    kn = bf(key * _rstd((key * key).sum(-1, keepdim=True), HIDDEN) * wk)
    qn = bf(hf * _rstd((hf * hf).sum(-1, keepdim=True), HIDDEN) * wq)
    s = bf(bf(kn * qn).sum(-1))  # [T, 4]
    s = bf(s * (1.0 / HIDDEN**0.5))
    root = bf(torch.sqrt(s.abs().clamp_min(1e-6)))
    a = bf(torch.sigmoid(bf(root * torch.sign(s))))
    gv = bf(a[..., None] * val[:, None, :])  # [T, 4, 2560]
    gvn = bf(gv * _rstd((gv * gv).sum(-1, keepdim=True), HIDDEN) * wc)

    slots = mamba_map.long()[req_pool_indices.long()]
    state = ple_state[slots].float()  # [R, 10240, 9]
    x = gvn.reshape(R, L, HC_DIM).permute(0, 2, 1)  # [R, 10240, L]
    win = torch.cat([state, x], dim=-1)  # [R, 10240, 9 + L]
    cw = ple_conv_weight.float()  # [10240, 4]
    cvs, wins = [], []
    for j in range(L):
        w = win[:, :, j : j + PLE_WINDOW + 1]  # [R, C, 10]
        cv = (w[:, :, 0::PLE_DILATION] * cw[None]).sum(-1)  # taps w0, w3, w6, w9
        cvs.append(cv)
        wins.append(w[:, :, 1:])
    cv = bf(torch.stack(cvs, dim=1).reshape(T, HC_DIM))  # [T, 10240]
    cv = bf(cv * torch.sigmoid(cv))
    out = bf(gv.reshape(T, HC_DIM) + cv)
    h_new = (h.float() + out).to(torch.bfloat16)
    ist = ple_inter_state.clone()
    ist[:R, :L] = torch.stack(wins, dim=1).to(ist.dtype)  # [R, L, 10240, 9]
    return h_new, stream_ssq(h_new), ist


def mtp_fusion(
    input_ids, embed_weight, hidden_in, mtp_norm_embedding, mtp_norm_hidden, mtp_fc_embedding, mtp_fc_hidden
):
    """The MTP draft's input fusion (``stage_mtp_fusion``; SGLang ``_fuse_residual_linear_shared``):

      e   = embed_weight[input_ids]                                   [T, 2560]
      en  = bf(e * rsqrt(mean(e^2) + eps) * (1 + w_e))               (Gemma RMSNorm over 2560)
      hn  = bf(hidden_in * rsqrt(mean(hidden_in^2) + eps) * (1 + w_h))  (ONE rstd over the row's whole 10240: the
            norm is pre_fc_norm_hidden over all 4 streams, not per stream; w_h is [10240])
      ye  = bf(en @ fc_embedding^T)                                   [T, 2560]
      yh  = bf(hn[b] @ fc_hidden^T) for each stream b                 [T, 4, 2560]
      h   = bf(ye + yh[b])                                            [T, 10240]
    Rounding points: en, hn (bf16 B rows), ye and yh (each GEMM output rounded to bf16 before the add), h bf16.
    Returns ``(h bf16 [T, 10240], ssq fp32 [T, 4, 160])`` (the kernel writes the ssq partials for T not in (4, 8, 16)).
    """
    T = input_ids.shape[0]
    e = embed_weight[input_ids.long()].float()
    en = bf(e * _rstd((e * e).sum(-1, keepdim=True), HIDDEN) * (1.0 + mtp_norm_embedding.float()))
    hf = hidden_in.float()
    hn = bf(hf * _rstd((hf * hf).sum(-1, keepdim=True), HC_DIM) * (1.0 + mtp_norm_hidden.float()))
    ye = bf(en @ mtp_fc_embedding.float().t())
    yh = bf(hn.reshape(T, HC, HIDDEN) @ mtp_fc_hidden.float().t())
    h = (ye[:, None, :] + yh).reshape(T, HC_DIM).to(torch.bfloat16)
    return h, stream_ssq(h)


HK, HV, DK, DV = 16, 48, 128, 128


KEY_DIM = HK * DK


VAL_DIM = HV * DV


CONV_DIM = 2 * KEY_DIM + VAL_DIM


QKVZ = 2 * KEY_DIM + 2 * VAL_DIM


L2_EPS = 1e-6


FP8_MAX = 448.0


def _bf(x: torch.Tensor) -> torch.Tensor:
    """Round an f32 tensor through bf16 (a bf16 hand-off), back to f32."""
    return x.to(torch.bfloat16).float()


def _fp8(x: torch.Tensor) -> torch.Tensor:
    """Round an f32 tensor (already scaled to the FP8 range) through E4M3FN, back to f32."""
    return x.clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float()


def _act_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """AITER-style per-token dynamic FP8 quantization of f32 rows x [T, K]: scale = max(amax, 1e-12) / 448,
    q = fp8(x * (1 / scale)). Returns (q as f32, scale [T])."""
    am = x.abs().amax(dim=-1).clamp_min(1e-12)
    scale = am * (1.0 / FP8_MAX)
    inv = 1.0 / scale
    return _fp8(x * inv[:, None]), scale


def gdn_attention(
    x,
    in_proj,
    in_proj_scale,
    ba_proj,
    ba_proj_scale,
    conv_weight,
    a_log,
    dt_bias,
    norm_weight,
    out_proj,
    out_proj_scale,
    conv_state,
    ssm_state,
    inter_ssm,
    inter_conv,
    req_pool_indices,
    mamba_map,
    L,
):
    """A GDN layer's attention over a verify batch of R = T / L requests x L tokens (row t: request t // L, step
    t % L), from the layer's mixed input x [T, 2560] bf16 (mailbox "a.mixx") to out_proj's output [T, 2560].

    Tensors (row-major, logical): in_proj [16384, 2560] FP8 E4M3FN, rows [q (16 x 128) | k (16 x 128) | v (48 x 128) |
    z (48 x 128)], contiguous (SGLang qwen3_5 ``mixed_qkvz.split([k, k, v, v])``, no per-key-head interleave), with
    in_proj_scale [16384] f32; ba_proj [128, 2560] FP8, rows [b (48) | a (48) | 32 zero rows] (``mixed_ba.split``),
    ba_proj_scale [128] f32; conv_weight [10240, 4] bf16 (channel c's taps, the oldest input's first); a_log, dt_bias
    [48] f32; norm_weight [128] f32; out_proj [2560, 6144] FP8, out_proj_scale [2560] f32; conv_state [n_slots, 10240, 3]
    bf16 (oldest first); ssm_state [n_slots, 48, 128 (value), 128 (key)] bf16 or f32; inter_ssm [n_scratch, n_steps, 48,
    128, 128] (ssm_state's dtype); inter_conv [n_scratch, 10240, window_cols >= L + 2] bf16. The state slot of request
    r is s_r = mamba_map[req_pool_indices[r]]. Key head of value head h: h // 3.

    Math (f32 unless stated; "bf()" = round through bf16, "fp8()" = round through E4M3FN):
      Q(x)            per-token FP8: a = max(max_k |x[t, k]|, 1e-12), sc[t] = a / 448, xq = fp8(x * (1 / sc)).
      ip[t, n]      = bf( (sum_k xq[t, k] in_proj[n, k]) * in_proj_scale[n] * sc[t] )          (n < 16384, "ip")
      b[t, h]       = bf( (sum_k xq[t, k] ba_proj[h, k]) * sc[t] * ba_proj_scale[h] )
      a[t, h]       = bf( (sum_k xq[t, k] ba_proj[48 + h, k]) * sc[t] * ba_proj_scale[48 + h] )
      beta          = sigmoid(b);  sp = softplus(a + dt_bias) (identity above 20);  decay = exp(-exp(A_log) * sp)
      conv: per request r and channel c < 10240, win = [conv_state[s_r, c, 0..2], ip[rL + 0 .. rL + L - 1, c]];
        u[rL + j, c]  = bf( silu( w0 win[j] + w1 win[j + 1] + w2 win[j + 2] + w3 win[j + 3] ) )   (no bias)
        inter_conv'[r, c, i] = win[i + 1] for i in 0 .. L + 1 (columns j .. j + 2 = the window after token j; the
        whole row r up to column L + 1 is written, columns >= L + 2 and rows >= R are left as they were)
      q, k, v = u[:, 0:2048], u[:, 2048:4096], u[:, 4096:10240] per head of 128;
        rq = rsqrt(|q|^2 + 1e-6) / sqrt(128), rk = rsqrt(|k|^2 + 1e-6); qn = q rq, kn = k rk, kq = (q . k) rq rk
      gated delta rule, per request r, value head h (key head h // 3), S = ssm_state[s_r, h] in f32 [v, k]; token j:
        vnew = (v - decay S kn) beta;  o = decay (S qn) + vnew kq;  S <- decay S + vnew kn^T
        (= S <- decay S; vnew = (v - S kn) beta; S <- S + vnew kn^T; o = S qn), S stays f32 across the tokens,
        inter_ssm'[r, j, h] = S (rounded to ssm_state's dtype when stored); ssm_state / conv_state not written.
      gated RMSNorm (sigmoid gate; NORM_IN_OP: normalization folded into out_proj's activation quantization):
        og[t, h, i] = bf( o[t, h, i] w[i] sigmoid(z[t, h, i]) )        (z from "ip", bf16; "og" mailbox, bf16)
        rstd[t, h]  = rsqrt( sum_i o[t, h, i]^2 / 128 + 1e-6 )           (o in f32, not rounded)
        A[t]        = max( max_h rstd[t, h] max_i |og[t, h, i]|, 1e-12 ),  osc[t] = A / 448
        oq[t, h, i] = fp8( og[t, h, i] * (rstd[t, h] * (1 / osc[t])) )
      y[t, n]       = (sum_k oq[t, k] out_proj[n, k]) * out_proj_scale[n] * osc[t]     (f32; NOT rounded to bf16:
                      combine_rows adds it in f32 into the streams, h + y * gate, and rounds that sum)

    Rounding points mirrored: in_proj activation FP8 per token (amax over the full 2560 row); "ip" mailbox bf16 (q, k,
    v, z rows); b/a activation FP8 per token (the same quantization as in_proj, recomputed in the core); b and a
    rounded to bf16 before sigmoid / softplus; conv output (after SiLU) bf16; og bf16; out_proj activation FP8 per
    token with the rstd folded into the quantization factor; SSM states rounded to bf16 only when stored (bf16 state
    dtype), the initial state read from bf16.

    Returns (y [T, 2560] f32, inter_ssm_new, inter_conv_new) (copies; inputs are not written).
    """
    dev = x.device
    T = x.shape[0]
    assert T % L == 0
    R = T // L
    f32 = torch.float32

    xf = x.float()
    xq, xsc = _act_quant(xf)

    # ---- in_proj (W8A8) -> "ip" bf16
    ip = _bf((xq @ in_proj.float().T) * in_proj_scale.float()[None, :] * xsc[:, None])  # [T, 16384]

    # ---- b / a (W8A8, row scales); x quantized as for in_proj
    ba = xq @ ba_proj[: 2 * HV].float().T  # [T, 96]
    bas = ba_proj_scale.float()[: 2 * HV]
    ba = (ba * xsc[:, None]) * bas[None, :]
    b = _bf(ba[:, :HV])
    a = _bf(ba[:, HV:])
    beta = torch.sigmoid(b)  # [T, 48]
    xa = a + dt_bias.float()[None, :]
    sp = torch.where(xa > 20.0, xa, torch.log(1.0 + torch.exp(xa.clamp_max(20.0))))
    decay = torch.exp(-torch.exp(a_log.float())[None, :] * sp)  # [T, 48]

    # ---- causal conv over the slot's conv state and the request's tokens
    slots = mamba_map.long()[req_pool_indices.long()]  # [R]
    cw = conv_weight.float()  # [10240, 4]
    inter_conv_new = inter_conv.clone()
    u = torch.empty(T, CONV_DIM, dtype=f32, device=dev)
    for r in range(R):
        win = torch.cat(
            [conv_state[slots[r]].float(), ip[r * L : (r + 1) * L, :CONV_DIM].T], dim=1
        )  # [C, L + 3]
        for j in range(L):
            acc = (
                cw[:, 0] * win[:, j]
                + cw[:, 1] * win[:, j + 1]
                + cw[:, 2] * win[:, j + 2]
                + cw[:, 3] * win[:, j + 3]
            )
            u[r * L + j] = _bf(acc * torch.sigmoid(acc))
        inter_conv_new[r, :, : L + 2] = win[:, 1:].to(inter_conv.dtype)

    q = u[:, :KEY_DIM].view(T, HK, DK)
    k = u[:, KEY_DIM : 2 * KEY_DIM].view(T, HK, DK)
    v = u[:, 2 * KEY_DIM :].view(T, HV, DV)
    rq = torch.rsqrt((q * q).sum(-1) + L2_EPS) * (DK**-0.5)  # [T, 16]
    rk = torch.rsqrt((k * k).sum(-1) + L2_EPS)
    kq = (q * k).sum(-1) * rq * rk  # [T, 16]
    rep = HV // HK
    qn = (q * rq[..., None]).repeat_interleave(rep, dim=1)  # [T, 48, 128]
    kn = (k * rk[..., None]).repeat_interleave(rep, dim=1)
    kq = kq.repeat_interleave(rep, dim=1)  # [T, 48]

    # ---- gated delta rule, token by token from the committed state
    inter_ssm_new = inter_ssm.clone()
    o = torch.empty(T, HV, DV, dtype=f32, device=dev)
    for r in range(R):
        S = ssm_state[slots[r]].float()  # [48, v, k]
        for j in range(L):
            t = r * L + j
            dc = decay[t][:, None]
            sk = torch.einsum("hvk,hk->hv", S, kn[t])
            sq = torch.einsum("hvk,hk->hv", S, qn[t])
            vnew = (v[t] - dc * sk) * beta[t][:, None]
            o[t] = dc * sq + vnew * kq[t][:, None]
            S = S * dc[:, :, None] + vnew[:, :, None] * kn[t][:, None, :]
            inter_ssm_new[r, j] = S.to(inter_ssm.dtype)

    # ---- gated RMSNorm (sigmoid gate), folded into out_proj's FP8 activation quantization
    z = ip[:, CONV_DIM:QKVZ].view(T, HV, DV)
    og = _bf(o * norm_weight.float()[None, None, :] * torch.sigmoid(z))
    rstd = torch.rsqrt((o * o).sum(-1) * (1.0 / DV) + EPS)  # [T, 48]
    am = (og.abs().amax(-1) * rstd).amax(-1).clamp_min(1e-12)  # [T]
    osc = am * (1.0 / FP8_MAX)
    oinv = rstd * (1.0 / osc)[:, None]  # [T, 48]
    oq = _fp8(og * oinv[..., None]).reshape(T, VAL_DIM)

    # ---- out_proj (W8A8)
    y = (oq @ out_proj.float().T) * out_proj_scale.float()[None, :] * osc[:, None]
    return y, inter_ssm_new, inter_conv_new


N_HEADS = 24


N_KV = 2


HEAD_DIM = 256


IDX_HEADS = 4


IDX_DIM = 128


ROPE_DIM = 64


QP_K_OFF = N_HEADS * 2 * HEAD_DIM


QP_V_OFF = QP_K_OFF + N_KV * HEAD_DIM


QP_IDX_OFF = QP_V_OFF + N_KV * HEAD_DIM


OG_DIM = N_HEADS * HEAD_DIM


RATIO = 4


BLOCK_TOPK = 512


SEG_BLOCKS = 8192


SEG_ITEMS = 16


THREADS = 512


NSEG_MAX = 9


ATT_CHUNK_BLOCKS = 16


NEG_INF = -3.0e38


ROPE_AXIS = [1 if i % 3 == 1 else 2 if (i % 3 == 2 and i < 30) else 0 for i in range(ROPE_DIM // 2)]


def _fp8_rows(x):
    """Per-row FP8 E4M3 W8A8 activation: (values in float32, scale amax / 448)."""
    scale = x.abs().amax(dim=-1).clamp(min=1e-12) * (1.0 / 448.0)
    inv = 1.0 / scale
    q = (x * inv[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return q, scale


def _fp8_linear(x, weight, w_scale):
    """y[t, n] = (sum_k fp8(x)[t, k] W[n, k]) * w_scale[n] * a_scale[t], float32."""
    q, a_scale = _fp8_rows(x)
    return (q @ to_float32(weight, "float8_e4m3fn").T) * w_scale.float()[None, :] * a_scale[:, None]


def _cos_sin(cos_sin, p3):
    """(cos, sin) [n, 32] at the rope positions p3 [3, n]: pair i reads axis ROPE_AXIS[i]."""
    table = cos_sin.float()
    axis = torch.tensor(ROPE_AXIS, device=p3.device)
    i = torch.arange(ROPE_DIM // 2, device=p3.device)
    p = p3.long()[axis, :].T  # [n, 32]
    return table[p, i], table[p, i + ROPE_DIM // 2]


def _norm_rope(x, weight, cos, sin, rope=True):
    """heads_norm_rope: x [n, H, D] -> bf16(x * rstd * (1 + w)), then NeoX RoPE on dims < 64, bf16 again."""
    rstd = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + EPS)
    y = _bf(x * rstd * (1.0 + weight.float()))
    if not rope:
        return y
    h = ROPE_DIM // 2
    c, s = cos[:, None, :], sin[:, None, :]
    a, b = y[..., :h], y[..., h:ROPE_DIM]
    return torch.cat([_bf(a * c - b * s), _bf(b * c + a * s), y[..., ROPE_DIM:]], dim=-1)


def _radix_select(keys, rank, k):
    """radix_topk's emitted order of the top-k of ``keys`` (float32; all >= 0 here): the items above the k-th
    largest key ascending by their scan rank (thread, then item), then the items equal to it by scan rank, as many
    as k needs. Returns indices into keys."""
    thr = torch.sort(keys, descending=True).values[k - 1]
    gt = (keys > thr).nonzero().flatten()
    eq = (keys == thr).nonzero().flatten()
    gt = gt[torch.argsort(rank[gt])]
    eq = eq[torch.argsort(rank[eq])][: k - gt.numel()]
    return torch.cat([gt, eq])


def _select_blocks(scores):
    """The selected blocks of one row (scores [nb] of its complete blocks), in the kernel's slot order:
    one segment (nb <= 8192): radix top-min(512, nb) with ties by (b % 512, b // 512); else each segment's top-512
    (its candidates in slot order) and the merge's radix top-512 over (segment i, slot s), ties by (s, i)."""
    nb = scores.numel()
    dev = scores.device
    nseg = max((nb + SEG_BLOCKS - 1) // SEG_BLOCKS, 1)
    cands = []
    for s in range(nseg):
        b0 = s * SEG_BLOCKS
        nbs = min(max(nb - b0, 0), SEG_BLOCKS)
        local = torch.arange(nbs, device=dev)
        rank = (local % THREADS) * SEG_ITEMS + local // THREADS
        picked = _radix_select(scores[b0 : b0 + nbs], rank, min(BLOCK_TOPK, nbs))
        cands.append(b0 + picked)
    if nseg == 1:
        return cands[0]
    blocks = torch.cat(cands)
    seg = torch.cat([torch.full_like(c, i) for i, c in enumerate(cands)])
    slot = torch.cat([torch.arange(c.numel(), device=dev) for c in cands])
    picked = _radix_select(scores[blocks], slot * NSEG_MAX + seg, BLOCK_TOPK)
    return blocks[picked]


def _chunk_attn(q, k, v, mask):
    """One attention chunk (attn_task): q [24, 256], k / v [n, 2, 256], mask [n] -> (o [24, 256], m [24], l [24]):
    s = q . k / 16, m = max over the valid tokens, p = exp(s - m), l = sum p (float32), o = bf16(p) . v."""
    kh = k.repeat_interleave(N_HEADS // N_KV, dim=1)  # [n, 24, 256]
    vh = v.repeat_interleave(N_HEADS // N_KV, dim=1)
    s = torch.einsum("hd,nhd->hn", q, kh) * (1.0 / 16.0)
    s = torch.where(mask[None, :], s, torch.full_like(s, NEG_INF))
    m = s.amax(dim=-1)
    p = torch.where(mask[None, :], torch.exp(s - m[:, None]), torch.zeros_like(s))
    return torch.einsum("hn,nhd->hd", _bf(p), vh), m, p.sum(dim=-1)


def qsa_attention(
    x,
    qkv_proj,
    qkv_proj_scale,
    index_qk_proj,
    index_qk_proj_scale,
    q_norm,
    k_norm,
    index_q_norm,
    index_k_norm,
    o_proj,
    o_proj_scale,
    k_cache,
    v_cache,
    index_ring,
    index_comp,
    positions,
    out_cache_loc,
    req_pool_indices,
    seq_lens,
    req_to_token,
    cos_sin,
    rope_pos_ring,
    ring,
    rope_store,
    L,
):
    """A QSA layer's attention on T = R x L rows -> (y [T, 2560] float32, new states).

    Rows: row t = request r = t // L, step j = t % L. The request's first sequence position pos0 is seq_lens[r]
    (target verify, positions [3, T] the rows' MRoPE coordinates) or positions[r * L] (MTP draft, seq_lens None,
    positions [T] used for all three axes); row t's sequence position is pos_t = pos0 + j (KV / ring / block
    indexing), its rope position p3_t the column t of positions. req = req_pool_indices[r]; rtt = req_to_token[req].

    1. Projection (W8A8): a = fp8(x) per row (scale amax / 448, values x / scale to E4M3 RNE); qp = bf16(a W^T *
       w_scale * a_scale) for W = [qkv_proj; index_qk_proj] (13312 + 640 rows): head h's q at qp[h*512 : h*512+256],
       its gate at qp[h*512+256 : h*512+512]; k at 12288 + 256 kvh; v at 12800 + 256 kvh; index q head i at
       13312 + 128 i; the index key at 13824.
    2. q = rope(bf16(q * rsqrt(mean q^2 + 1e-6) * (1 + q_norm))) per head, rope = NeoX on dims < 64 (pairs (i, i+32),
       x_i c - x_{i+32} s, x_{i+32} c + x_i s), bf16 after it; cos / sin of pair i = cos_sin[p, i], cos_sin[p, 32 + i]
       at p = p3_t[axis i], axis i: 1 if i % 3 == 1, 2 if i % 3 == 2 and i < 30, else 0 (interleaved [11, 11, 10]).
       k likewise with k_norm; v = the projected bf16 v. Index q: the same with index_q_norm over 128 (Gemma (1 + w)
       too). The index key ik_t is the raw projected bf16 key: no norm, no rope.
    3. Writes: k_cache / v_cache[out_cache_loc[t]] = k_t, v_t; index_ring[req * ring + pos_t % ring] = ik_t;
       rope_pos_ring[req * ring + pos_t % ring] = p3_t when rope_store or ring > L + 2 (the kernel's flag only
       gates the store when ring <= L + 2). A group completes at row t when (pos_t + 1) % 4 == 0: its members
       pos_t - 3 .. pos_t (in-step rows' ik, older ones from the input index_ring at slot p % ring), c =
       bf16((((0 + m0) + m1) + m2) + m3) * 0.25), then bf16 Gemma RMSNorm with index_k_norm, then RoPE at the group's
       first position (its row's p3 if in the step, else the input rope_pos_ring at slot (pos_t - 3) % ring) ->
       index_comp[rtt[pos_t - 3] // 4].
    4. Index scores of row t: blocks b < nb_t = (pos_t + 1) // 4, key K_b = the step's compressed key if b >= pos0 // 4,
       else index_comp[rtt[4 b] // 4]; logit_b = (sum_{i<4} relu(iq_{t,i} . K_b)) / sqrt(128), float32.
    5. Selection: min(512, nb_t) blocks, the kernel's exact radix top-k (see _select_blocks for its tie order); no
       block is forced (the newest complete block competes like any other).
    6. Attention of row t, q head h on kv head h // 12, scale 1/16: chunks of 16 selected blocks in selection slot
       order (block b: tokens 4 b + i at KV slot rtt[4 b] + i) and the tail chunk: tokens (seq // 4) * 4 .. pos_t,
       seq = pos_t + 1, at rtt[token]. A token at position >= pos0 reads the step's new k / v (its row r*L + p - pos0),
       older ones k_cache / v_cache. Per chunk c: m_c, l_c = sum exp(s - m_c) in float32, o_c = bf16(exp(s - m_c)) v;
       merged: M = max m_c, o = sum e^(m_c - M) o_c / sum e^(m_c - M) l_c; og = bf16(o * sigmoid(gate)).
    7. y = o_proj on og [T, 6144] as in 1 (per-row FP8 of og at amax / 448), float32 (the combine reads it unrounded).

    Rounding points mirrored: x to per-row FP8; qp (the projections) to bf16; normalized q / k / index q to bf16 and
    again after RoPE; the stored ring key (bf16 qp value); the group mean to bf16, its normalized value to bf16, after
    RoPE to bf16; the softmax numerators to bf16 before P V (l stays float32); og to bf16; og to per-row FP8.

    Returns (y float32 [T, 2560], {"k_cache", "v_cache", "index_ring", "index_comp", "rope_pos_ring"}: new tensors).
    """
    T = x.shape[0]
    R = T // L
    dev = x.device
    verify = seq_lens is not None
    pos_in = positions.long()
    p3 = pos_in if verify else pos_in[None, :].expand(3, T)
    pos0s = [int(seq_lens[r]) if verify else int(pos_in[r * L]) for r in range(R)]
    reqs = [int(req_pool_indices[r]) for r in range(R)]
    rtt_all = req_to_token.long()

    # 1. projections (one FP8 activation for both weights)
    w_all = torch.cat([to_float32(qkv_proj, "float8_e4m3fn"), to_float32(index_qk_proj, "float8_e4m3fn")])
    ws_all = torch.cat([qkv_proj_scale.float(), index_qk_proj_scale.float()])
    a, a_scale = _fp8_rows(x.float())
    qp = _bf((a @ w_all.T) * ws_all[None, :] * a_scale[:, None])

    # 2. norms and rope
    cos, sin = _cos_sin(cos_sin, p3)
    qg = qp[:, :QP_K_OFF].reshape(T, N_HEADS, 2 * HEAD_DIM)
    q = _norm_rope(qg[..., :HEAD_DIM], q_norm, cos, sin)
    gate = qg[..., HEAD_DIM:]
    k = _norm_rope(qp[:, QP_K_OFF:QP_V_OFF].reshape(T, N_KV, HEAD_DIM), k_norm, cos, sin)
    v = qp[:, QP_V_OFF:QP_IDX_OFF].reshape(T, N_KV, HEAD_DIM)
    iq = _norm_rope(
        qp[:, QP_IDX_OFF : QP_IDX_OFF + IDX_HEADS * IDX_DIM].reshape(T, IDX_HEADS, IDX_DIM),
        index_q_norm,
        cos,
        sin,
    )
    ik = qp[:, QP_IDX_OFF + IDX_HEADS * IDX_DIM :]

    # 3. KV / ring / rope-position / compressed-key writes (reads of the old ring / positions: the inputs)
    k_new, v_new = k_cache.clone(), v_cache.clone()
    loc = out_cache_loc.long()
    k_new[loc] = k.to(k_cache.dtype)
    v_new[loc] = v.to(v_cache.dtype)
    ring_new, comp_new, rp_new = index_ring.clone(), index_comp.clone(), rope_pos_ring.clone()
    store_rp = bool(rope_store) or ring > L + 2
    ring_in, rp_in = index_ring.float(), rope_pos_ring.long()
    cnew = {}  # (r, block) -> the step's compressed key [128]
    for r in range(R):
        pos0, req = pos0s[r], reqs[r]
        for j in range(L):
            t, pos = r * L + j, pos0 + j
            slot = req * ring + pos % ring
            ring_new[slot, 0] = ik[t].to(index_ring.dtype)
            if store_rp:
                rp_new[slot] = p3[:, t].to(rope_pos_ring.dtype)
            if (pos + 1) % RATIO:
                continue
            ps = pos - 3
            acc = torch.zeros(IDX_DIM, device=dev)
            for m in range(RATIO):
                pm = ps + m
                acc = acc + (ik[r * L + pm - pos0] if pm >= pos0 else ring_in[req * ring + pm % ring, 0])
            mean = _bf(acc * 0.25)
            gp = p3[:, r * L + ps - pos0] if ps >= pos0 else rp_in[req * ring + ps % ring]
            c, s = _cos_sin(cos_sin, gp.reshape(3, 1))
            ck = _norm_rope(mean.reshape(1, 1, IDX_DIM), index_k_norm, c, s)[0, 0]
            cnew[(r, pos // RATIO)] = ck
            comp_new[int(rtt_all[req, ps]) // RATIO, 0] = ck.to(index_comp.dtype)

    # 4-6. index scores, selection, sparse attention, merge with the output gate
    comp_in = index_comp.float()
    og = torch.empty(T, OG_DIM, device=dev)
    scale = 1.0 / math.sqrt(IDX_DIM)
    for r in range(R):
        pos0, req = pos0s[r], reqs[r]
        rtt = rtt_all[req]
        gfirst = pos0 // RATIO
        nb_all = (pos0 + L) // RATIO
        old = torch.arange(min(gfirst, nb_all), device=dev)
        keys = comp_in[rtt[old * RATIO] // RATIO, 0]
        if nb_all > gfirst:
            keys = torch.cat([keys, torch.stack([cnew[(r, b)] for b in range(gfirst, nb_all)])])
        for j in range(L):
            t, pos = r * L + j, pos0 + j
            seq = pos + 1
            nb = seq // RATIO
            logits = torch.einsum("hd,bd->bh", iq[t], keys[:nb]).clamp(min=0).sum(dim=-1) * scale + 0.0
            blocks = _select_blocks(logits) if nb > 0 else torch.zeros(0, dtype=torch.long, device=dev)
            # token lists: block chunks of 16 selected blocks (slot order), then the tail chunk
            chunks = []
            for c0 in range(0, blocks.numel(), ATT_CHUNK_BLOCKS):
                bl = blocks[c0 : c0 + ATT_CHUNK_BLOCKS]
                off = torch.arange(RATIO, device=dev)
                toks = (bl[:, None] * RATIO + off).flatten()
                locs = (rtt[bl * RATIO][:, None] + off).flatten()
                chunks.append((toks, locs))
            tail = torch.arange(nb * RATIO, seq, device=dev)
            chunks.append((tail, rtt[tail]))
            ms, ls, os_ = [], [], []
            for toks, locs in chunks:
                if toks.numel() == 0:
                    continue
                new = toks >= pos0
                rows = (r * L + toks - pos0).clamp(min=0, max=T - 1)
                kk = torch.where(new[:, None, None], k[rows], k_cache[locs].float())
                vv = torch.where(new[:, None, None], v[rows], v_cache[locs].float())
                o_c, m_c, l_c = _chunk_attn(q[t], kk, vv, torch.ones_like(new))
                os_.append(o_c)
                ms.append(m_c)
                ls.append(l_c)
            m_all = torch.stack(ms)  # [chunks, 24]
            wgt = torch.exp(m_all - m_all.amax(dim=0, keepdim=True))
            lsum = (wgt * torch.stack(ls)).sum(dim=0)
            o = (wgt[..., None] * torch.stack(os_)).sum(dim=0)
            og[t] = _bf(o / lsum[:, None] * torch.sigmoid(gate[t])).flatten()

    # 7. o_proj (W8A8), float32
    y = _fp8_linear(og, o_proj, o_proj_scale)
    return y, {
        "k_cache": k_new,
        "v_cache": v_new,
        "index_ring": ring_new,
        "index_comp": comp_new,
        "rope_pos_ring": rp_new,
    }


TOPK = 10


N_ROUTED = 512


MOE_INTER = 640


def _mxfp4(weight, scale):
    """An MXFP4 weight in float32, dequantized by its e8m0 scale per 32 values (exact in bf16 too)."""
    return to_float32(weight, "float4_e2m1") * to_float32(scale, "float8_e8m0").repeat_interleave(32, dim=-1)


def moe(x, router, w13, w13_scale, w2, w2_scale):
    """The MoE block's output [T, 2560] in float32 (the combine folds it in unrounded).

    logits = x router^T in float32 (bf16 x, bf16 rows: the 512 routed experts', then the shared expert's gate);
    each row's top-10 logits (ties: the lower expert id), weighed by the softmax over those 10 (norm_topk_prob);
    the shared expert (slot 512) weighed by sigmoid(logits[:, 512]). An expert e on x, its intermediate size stored
    as P (w13's rows / 2: 768, or 640 unpadded): g = x W13_e[0:640]^T, u = x W13_e[P:P + 640]^T (MXFP4 weights
    dequantized, bf16 x, float32 sums), mid = silu(g) * u rounded to bf16,
    y_e = mid W2_e[:, 0:640]^T in float32; out = sum_e weight_e * y_e in float32. Rounding points: mid only."""
    xf = x.float()
    pad = w13.shape[1] // 2
    logits = xf @ router.float()[: N_ROUTED + 1].T
    routed = logits[:, :N_ROUTED]
    # ties to the lower id: a stable sort of the negated logits
    order = torch.sort(-routed, dim=-1, stable=True).indices[:, :TOPK]
    top = torch.gather(routed, 1, order)
    weights = torch.softmax(top, dim=-1)
    shared = torch.sigmoid(logits[:, N_ROUTED])
    ids = torch.cat([order, torch.full_like(order[:, :1], N_ROUTED)], dim=-1)
    ws = torch.cat([weights, shared[:, None]], dim=-1)
    out = torch.zeros(x.shape[0], x.shape[1], dtype=torch.float32, device=x.device)
    for e in ids.unique().tolist():
        rows, slots = (ids == e).nonzero(as_tuple=True)
        w13e = _mxfp4(w13[e], w13_scale[e])
        g = xf[rows] @ w13e[:MOE_INTER].T
        u = xf[rows] @ w13e[pad : pad + MOE_INTER].T
        mid = (torch.nn.functional.silu(g) * u).to(torch.bfloat16).float()
        y = mid @ _mxfp4(w2[e], w2_scale[e])[:, :MOE_INTER].T
        out.index_add_(0, rows, ws[rows, slots, None] * y)
    return out


_GDN_STATES = ("inter_ssm", "inter_conv")


_QSA_STATES = ("k_cache", "v_cache", "index_ring", "index_comp")


_WORDS = {torch.bfloat16: torch.int16, torch.float32: torch.int32, torch.int64: torch.int64}


def _of(call, prefix, names):
    return {n: call[prefix + n] for n in names}


def _layer(call, prefix, kind, h, h_ssq, L, rope_store, first_branch=None):
    """One decoder layer on the streams ``h`` -> (the streams after it, their sums of squares, its states' new
    values by contract name, the RoPE-position ring's)."""
    w = lambda n: call[prefix + n]  # noqa: E731
    x, gate = mix(h, h_ssq, w("attn_hc_norm"), w("attn_hc_down"), w("attn_hc_up"), branch=first_branch)
    states, ring = {}, None
    if kind == "gdn":
        y, issm, iconv = gdn_attention(
            x,
            **_of(
                call, prefix, ("in_proj", "in_proj_scale", "ba_proj", "ba_proj_scale", "conv_weight", "a_log")
            ),
            **_of(
                call,
                prefix,
                ("dt_bias", "norm_weight", "out_proj", "out_proj_scale", "conv_state", "ssm_state"),
            ),
            **_of(call, prefix, _GDN_STATES),
            req_pool_indices=call["req_pool_indices"],
            mamba_map=call["mamba_map"],
            L=L,
        )
        states = {prefix + "inter_ssm": issm, prefix + "inter_conv": iconv}
    else:
        y, new = qsa_attention(
            x,
            **_of(
                call, prefix, ("qkv_proj", "qkv_proj_scale", "index_qk_proj", "index_qk_proj_scale", "q_norm")
            ),
            **_of(call, prefix, ("k_norm", "index_q_norm", "index_k_norm", "o_proj", "o_proj_scale")),
            **_of(call, prefix, _QSA_STATES),
            positions=call["positions"],
            out_cache_loc=call["out_cache_loc"],
            req_pool_indices=call["req_pool_indices"],
            seq_lens=call.get("seq_lens"),
            req_to_token=call["req_to_token"],
            cos_sin=call["cos_sin"],
            rope_pos_ring=call["rope_pos_ring"],
            ring=call["ring"],
            rope_store=rope_store,
            L=L,
        )
        states = {prefix + n: new[n] for n in _QSA_STATES}
        ring = new["rope_pos_ring"]
    h1, ssq1 = combine(h, y, gate)
    x2, gate2 = mix(h1, ssq1, w("mlp_hc_norm"), w("mlp_hc_down"), w("mlp_hc_up"))
    y2 = moe(x2, w("router"), w("w13"), w("w13_scale"), w("w2"), w("w2_scale"))
    h2, ssq2 = combine(h1, y2, gate2)
    return h2, ssq2, states, ring


def _layers(call, h, h_ssq, kinds, L, last=False, first_branch=None):
    out, ring = {}, call.get("rope_pos_ring")
    n_gdn = 0
    for i, kind in enumerate(kinds):
        prefix = f"gdn{n_gdn}_" if kind == "gdn" else "qsa_"
        n_gdn += kind == "gdn"
        h, h_ssq, states, new_ring = _layer(
            {**call, "rope_pos_ring": ring}, prefix, kind, h, h_ssq, L, last, first_branch if i == 0 else None
        )
        out |= states
        ring = new_ring if new_ring is not None else ring
    if ring is not None:
        out["rope_pos_ring"] = ring
    return h, h_ssq, out


def _logical_positions(call):
    """Each row's position in its request's sequence: a verify's from seq_lens (its MRoPE coordinates need not be
    it), a draft's its positions."""
    R = call["req_pool_indices"].shape[0]
    if call.get("seq_lens") is not None:
        L = (
            call["out_cache_loc"].shape[0] // R
            if "out_cache_loc" in call
            else call["positions"].shape[-1] // R
        )
        steps = torch.arange(L, device=call["seq_lens"].device)
        return (call["seq_lens"].long()[:, None] + steps).flatten()
    pos = call["positions"]
    return (pos[0] if pos.dim() == 2 else pos).long()


def _rows_written(name, call):
    """The rows (first dim) of state ``name`` the call writes by construction, or None: the verify scratch's rows
    0..R-1, the KV slots of out_cache_loc, the rings' rows of the step's positions, and the compressed slot of each
    4-token group a row completes (its KV slot // 4)."""
    R = call["req_pool_indices"].shape[0]
    if name.endswith(("inter_ssm", "inter_conv")) or name in ("ple_inter_state", "ngram_inter_context"):
        return torch.arange(R, device=call["req_pool_indices"].device)
    if name.endswith(("k_cache", "v_cache")):
        return call["out_cache_loc"].long()
    if name.endswith("index_comp"):
        pos = _logical_positions(call)
        return call["out_cache_loc"].long()[pos % 4 == 3] // 4
    if name.endswith("index_ring"):
        pos = _logical_positions(call)
        req = call["req_pool_indices"].long().repeat_interleave(pos.shape[0] // R)
        return req * call["ring"] + pos % call["ring"]
    return None


def _with_written(expected, call):
    """The states' written entries (``check``): the rows the call writes by construction, and anywhere else the
    reference's new value differs from the call's."""
    for name in list(expected):
        old = call.get(name)
        if name in (
            "h_out",
            "hidden",
            "ple_embedding",
            "rope_pos_ring",
        ):  # outputs, and a state compared whole
            continue
        if isinstance(old, torch.Tensor) and old.shape == expected[name].shape:
            words = _WORDS[old.dtype]
            written = expected[name].to(old.dtype).view(words) != old.view(words)
            rows = _rows_written(name, call)
            if rows is not None:
                written[rows.to(written.device)] = True
            expected["written_" + name] = written
    return expected


# A layer group is chaotic at the bench's inputs: a change below bf16's resolution re-rounds every quantized step it
# reaches, so each step of a layer passes on no less than its own quantization's error (the mixers' bf16 about
# 50 dB, the FP8 projections' about 33, the MoE's MXFP4 activations 13 to 19, as qwen2_moe's MXFP4 bound says), and
# from the second layer on the routers' top-10 and the MXFP4 codes of the MoE's input differ: the reference's own
# h_out is 2 to 17 dB from itself over four layers with 1% of its input stream moved by one bf16 ulp. A kernel that
# rounds the same steps at other points differs from the reference as much. A tensor below its bound still passes
# where the kernel's error is within SENSITIVITY_FACTOR of the farthest of SENSITIVITY_TRIALS such moves of the
# reference's own output (the first layer's states stay under their bounds: that move is far below them). The
# kernel's distance is one more draw of that spread, which is heavy-tailed (an expert or a block more or less): with
# 2 moves and 2x, 2 of 108 trials of the four-layer launches' last KV cache came 3x past the farther move.
SENSITIVITY_TRIALS = 4
SENSITIVITY_FACTOR = 3.0
SENSITIVITY_FRACTION = 0.01
# however chaotic the draw, the kernel's output stays this close: an all-zero output, or one as far as an unrelated
# tensor of the same norm (0 and -3 dB), fails
SENSITIVITY_MIN_SQNR_DB = 2.0
# the reference itself goes below 2 dB (on the 640 experts' last-layers draw at 1 request and a 2K context its own hidden
# moves to 1.94 dB under 16 nudges): down to this floor an output passes when its norm is also within
# SENSITIVITY_NORM_RATIO of the reference's, as a chaotic move keeps it; a scaled-down output (0.15x: 1.4 dB) fails
SENSITIVITY_CHAOS_SQNR_DB = 1.0
SENSITIVITY_NORM_RATIO = 1.25


def _nudge(seed):
    """1% of a stream's entries, drawn with ``seed``, times (1 + 2^-8): one bf16 ulp."""

    def nudge(h):
        g = torch.Generator(device=h.device).manual_seed(seed)
        moved = torch.rand(h.shape, generator=g, device=h.device) < SENSITIVITY_FRACTION
        return torch.where(moved, h * (1 + 2.0**-8), h).to(h.dtype)

    return nudge


def _noise(actual, wanted):
    """The norm of the difference over the entries both hold finite."""
    actual, wanted = actual.float(), wanted.float()
    finite = actual.isfinite() & wanted.isfinite()
    return float((actual[finite] - wanted[finite]).norm())


class _LayersReference(OpReference):
    def outputs(self, call, nudge):
        """The group's outputs by name, its first layer's input stream through ``nudge``."""
        raise NotImplementedError

    def reference(self, **call):
        """``outputs``, the states' written entries (``_with_written``), and per float tensor its sensitivity:
        how far ``outputs`` moves over those entries with its input stream nudged (``_nudge``), the farthest of
        SENSITIVITY_TRIALS seeds."""
        expected = _with_written(self.outputs(call, lambda h: h), call)
        farthest = {}
        for seed in range(SENSITIVITY_TRIALS):
            moved = self.outputs(call, _nudge(seed))
            for name, value in moved.items():
                if not value.is_floating_point() or name not in expected:
                    continue
                written = expected.get("written_" + name)
                a, b = (
                    (value, expected[name]) if written is None else (value[written], expected[name][written])
                )
                farthest[name] = max(farthest.get(name, 0.0), _noise(a, b))
        for name, noise in farthest.items():
            expected["sensitivity_" + name] = torch.tensor(noise)
        return expected

    def check(self, outputs, expected, schema):
        """Each tensor under its bound, or within SENSITIVITY_FACTOR of its sensitivity, at least
        SENSITIVITY_MIN_SQNR_DB and finite where the reference is; a state's over the
        entries the reference writes, and every other entry word for word as it was: over the whole pool the
        untouched entries would dilute the bound."""
        failures = {}
        for name, spec in schema.tensors().items():
            if not spec.error_bounds:
                continue
            actual, wanted = outputs[name], expected[name].to(outputs[name].dtype)
            written = expected.get("written_" + name)
            if written is not None:
                words = _WORDS[actual.dtype]
                changed = int((actual[~written].view(words) != wanted[~written].view(words)).sum())
                if changed:
                    failures[name] = (
                        f"{changed} of the {int((~written).sum())} entries the call does not write changed"
                    )
                    continue
                if not written.any():
                    continue
                actual, wanted = actual[written], wanted[written]
            is_passed, why = spec.error_bounds[0][1].compare(actual, wanted)
            sensitivity = expected.get("sensitivity_" + name)
            if not is_passed and sensitivity is not None and actual.is_floating_point():
                noise, signal = _noise(actual, wanted), float(wanted.float().norm())
                # the norms over the entries both hold finite
                finite = actual.isfinite() & wanted.isfinite()
                ratio = float(actual.float()[finite].norm()) / max(
                    float(wanted.float()[finite].norm()), 1e-30
                )
                same_norm = 1 / SENSITIVITY_NORM_RATIO <= ratio <= SENSITIVITY_NORM_RATIO
                floor = SENSITIVITY_CHAOS_SQNR_DB if same_norm else SENSITIVITY_MIN_SQNR_DB
                allowance = min(SENSITIVITY_FACTOR * float(sensitivity), signal * 10 ** (-floor / 20))
                # a value non-finite where the reference's is finite (or the reverse) fails outright
                same_finite = bool((actual.isfinite() == wanted.isfinite()).all())
                if same_finite and math.isfinite(float(sensitivity)) and noise <= allowance:
                    continue
                why = (
                    f"{why}; error norm {noise:.4g} over {SENSITIVITY_FACTOR:g} x the sensitivity "
                    f"{float(sensitivity):.4g} (at most {SENSITIVITY_MIN_SQNR_DB:g} dB below the signal, "
                    f"{SENSITIVITY_CHAOS_SQNR_DB:g} dB at a norm within {SENSITIVITY_NORM_RATIO:g}x; norm ratio "
                    f"{ratio:.3g})"
                )
            if not is_passed:
                failures[name] = why
        return failures


class VerifyEntryReference(_LayersReference):
    def outputs(self, call, nudge):
        """The prelude (token and n-gram embeddings), then layer 0: h_out, ple_embedding, the n-gram history and
        layer 0's verify scratch."""
        L = call["input_ids"].shape[0] // call["req_pool_indices"].shape[0]
        h, ssq, ple_emb, ictx = prelude(
            call["input_ids"],
            call["embed_weight"],
            call["ngram_table"],
            call["ngram_scale"],
            call["ngram_meta"],
            call["ngram_context"],
            call["ngram_inter_context"],
            call["req_pool_indices"],
            call["mamba_map"],
            call["eos_token_id"],
            L,
        )
        # the embedding source's mix: the 10-slice path, its rstd recomputed from the embedding
        h, _, states = _layers(call, nudge(h), ssq, ("gdn",), L, first_branch=False)
        out = {
            "h_out": h.to(torch.bfloat16),
            "ple_embedding": ple_emb.to(torch.bfloat16),
            "ngram_inter_context": ictx,
        }
        return out | states


class VerifyPleLayersReference(_LayersReference):
    def outputs(self, call, nudge):
        """Layer 1's PLE, then layers 1, 2 (GDN) and 3 (QSA)."""
        L = call["h_in"].shape[0] // call["req_pool_indices"].shape[0]
        h, ssq, ist = ple(
            call["h_in"],
            None,
            call["ple_embedding"],
            call["ple_weight"],
            call["ple_norm_key"],
            call["ple_norm_query"],
            call["ple_norm_conv"],
            call["ple_conv_weight"],
            call["ple_state"],
            call["ple_inter_state"],
            call["req_pool_indices"],
            call["mamba_map"],
            L,
        )
        h, _, states = _layers(call, nudge(h), ssq, ("gdn", "gdn", "qsa"), L)
        return {"h_out": h.to(torch.bfloat16), "ple_inter_state": ist, **states}


class VerifyLayersReference(_LayersReference):
    def outputs(self, call, nudge):
        """Three GDN layers and a QSA layer."""
        L = call["h_in"].shape[0] // call["req_pool_indices"].shape[0]
        h, _, states = _layers(call, nudge(call["h_in"]), None, ("gdn", "gdn", "gdn", "qsa"), L)
        return {"h_out": h.to(torch.bfloat16), **states}


class VerifyLastLayersReference(_LayersReference):
    def outputs(self, call, nudge):
        """Three GDN layers and a QSA layer (the step's last: it stores the RoPE positions), then the model-level
        mixer."""
        L = call["h_in"].shape[0] // call["req_pool_indices"].shape[0]
        h, ssq, states = _layers(call, nudge(call["h_in"]), None, ("gdn", "gdn", "gdn", "qsa"), L, last=True)
        hidden = final_mix(h, ssq, call["final_hc_norm"], call["final_hc_down"], call["final_hc_up"])
        return {"h_out": h.to(torch.bfloat16), "hidden": hidden.to(torch.bfloat16), **states}


class MtpDraftReference(_LayersReference):
    def outputs(self, call, nudge):
        """The MTP input fusion, the draft's QSA layer (storing the RoPE positions) and its mixer."""
        L = call["input_ids"].shape[0] // call["req_pool_indices"].shape[0]
        h, ssq = mtp_fusion(
            call["input_ids"],
            call["embed_weight"],
            call["hidden_in"],
            call["mtp_norm_embedding"],
            call["mtp_norm_hidden"],
            call["mtp_fc_embedding"],
            call["mtp_fc_hidden"],
        )
        h, ssq, states = _layers(call, nudge(h), ssq, ("qsa",), L, last=True)
        hidden = final_mix(h, ssq, call["final_hc_norm"], call["final_hc_down"], call["final_hc_up"])
        return {"h_out": h.to(torch.bfloat16), "hidden": hidden.to(torch.bfloat16), **states}


class DraftHeadReference(OpReference):
    def reference(self, *, hidden, weight, scale, **_):
        """hidden times each FP8 row dequantized at its scale, in float32."""
        return {"logits": hidden.float() @ (weight.float() * scale[:, None]).T}
