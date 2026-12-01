"""attention/grid_dispatch.md, "Route here when", line 30 (unmarked, no evidence cited):
  "- A causal, windowed or rectangular shape is slower than its FLOPs suggest."

The symptom is measured directly: a masked shape's time against the time of the same shape unmasked, scaled by the
exact fraction of (q, k) pairs the mask keeps (FLOP-proportional prediction). Arm a = masked kernel, arm b = full
kernel x FLOP fraction. claim='b': the statement says the masked shape is slower than its FLOPs predict.
Kernels: aiter's Triton flash-attention forward (aiter.ops.triton.attention.mha.flash_attn_func, bf16, D=128,
bottom-right causal), prefill shapes; and the delivered Triton unified_attention (vLLM multi-token decode, window
2047 vs no window, same builder family) at decode shapes, where the prediction uses the keys each request reads.
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "attention__grid_dispatch__00_route_here_when", "page": "attention/grid_dispatch.md",
        "statements": [30]}
LINE = 30
UA = "/exp/aklr/aklr/plugins/aiter/provider/attention/impls/triton/"
UA_WIN = UA + "unified_attention_max_q8_window2047_0_kv_split_pages_n_heads16_n_kv_heads2_head_dim64_block_size16/1516b0eb9622786d.json"
UA_FULL_DIR = UA + "unified_attention_max_q8_kv_split_pages_n_heads16_n_kv_heads2_head_dim64_block_size16/"


def kept_fraction(sq, sk, left):
    """Fraction of the sq x sk pairs a bottom-right causal mask with left window `left` (None = no window) keeps."""
    kept = 0
    for i in range(sq):
        hi = i + sk - sq
        lo = 0 if left is None else max(0, hi - left)
        if hi >= 0:
            kept += min(hi, sk - 1) - lo + 1
    return kept / (sq * sk)


def _ua_error(c, out, window):
    import torch
    l = int(c["seqused_k"][0]); q0, q1 = int(c["cu_seqlens_q"][0]), int(c["cu_seqlens_q"][1])
    nq = q1 - q0
    blocks = c["block_table"][0, :(l + 15) // 16].long()
    k = c["k"][blocks].reshape(-1, 2, 64)[:l].float()
    v = c["v"][blocks].reshape(-1, 2, 64)[:l].float()
    q = c["q"][q0:q1].float()                                  # [nq, 16, 64]
    kk, vv = k.repeat_interleave(8, dim=1), v.repeat_interleave(8, dim=1)
    s = torch.einsum("qhd,khd->hqk", q, kk) * (c["softmax_scale"] or 64 ** -0.5)
    pos = torch.arange(l - nq, l, device=q.device)[:, None]
    kj = torch.arange(l, device=q.device)[None, :]
    allow = kj <= pos
    if window is not None:
        allow &= kj >= pos - window
    s = s.masked_fill(~allow[None], float("-inf"))
    ref = torch.einsum("hqk,khd->qhd", s.softmax(-1), vv)
    return (out[q0:q1].float() - ref).abs().max().item()


def run():
    import glob
    import torch
    from aiter.ops.triton.attention.mha import flash_attn_func

    points = []
    ua_full_path = sorted(glob.glob(UA_FULL_DIR + "*.json"))[0]
    win_task = kb.Task(kb.schema_text(UA_WIN, workloads=[
        {"total_q": 8 * b, "batch": b, "n_offsets": b + 1, "n_blocks": 65536, "max_blocks": 2048}
        for b in (8, 64)], language="triton"))
    clock_task = win_task

    # ---- prefill: aiter Triton FA forward -------------------------------------------------------------------
    # (B, H, sq, sk, kind, left window)
    places = [
        (1, 16, 2048, 2048, "causal", None),     # 16 x 16 q-tiles = 256 tiles: one wave on 256 CUs
        (16, 16, 1024, 1024, "causal", None),    # 2048 tiles, short rows
        (1, 64, 8192, 8192, "causal", None),     # 4096 tiles, long rows
        (1, 32, 16384, 16384, "causal", None),
        (1, 32, 1024, 8192, "rectangular causal", None),
        (1, 32, 8192, 8192, "sliding window", 1024),
        (1, 32, 16384, 16384, "sliding window", 4096),
    ]
    g = torch.Generator(device="cuda").manual_seed(0)
    for i, (B, H, sq, sk, kind, left) in enumerate(places):
        q = torch.randn(B, sq, H, 128, device="cuda", dtype=torch.bfloat16, generator=g)
        k = torch.randn(B, sk, H, 128, device="cuda", dtype=torch.bfloat16, generator=g)
        v = torch.randn(B, sk, H, 128, device="cuda", dtype=torch.bfloat16, generator=g)
        ws = (-1, -1) if left is None else (left, -1)
        frac = kept_fraction(sq, sk, left)
        masked = lambda: flash_attn_func(q, k, v, causal=True, window_size=ws)
        full = lambda: flash_attn_func(q, k, v, causal=False)
        # accuracy of the masked arm against torch SDPA on a slice of heads
        o = masked()
        qs, ks, vs = (t[:1, :, :2].transpose(1, 2).float() for t in (q, k, v))
        qi = torch.arange(sq, device="cuda")[:, None] + (sk - sq)
        kj = torch.arange(sk, device="cuda")[None, :]
        allow = (kj <= qi) & ((kj >= qi - left) if left is not None else True)
        ref = torch.nn.functional.scaled_dot_product_attention(qs, ks, vs, attn_mask=allow)
        err = (o[:1, :, :2].transpose(1, 2).float() - ref).abs().max().item()
        assert err < 2e-2, (kind, err)
        arms = {"masked": masked, "full": full}
        if i == 0:
            arms["full#2"] = lambda: flash_attn_func(q, k, v, causal=False)
        t = kb.time_arms(clock_task, arms, rounds=16)
        place = {"op": "attention_prefill", "kernel": "aiter triton flash_attn_func fwd", "mask": kind,
                 "batch": B, "heads": H, "seqlen_q": sq, "seqlen_k": sk, "head_dim": 128,
                 "window_left": left, "kept_fraction": round(frac, 4), "q_tiles_x_heads": B * H * (sq // 128)}
        pred = [x * frac for x in t["full"]]
        points.append(kb.point(place, t["masked"], pred,
                               labels=(f"{kind} masked kernel", "full kernel x kept fraction"),
                               claim="b", line=LINE))
        points.append(kb.value(place, [p / m for p, m in zip(pred, t["masked"])],
                               what="FLOP efficiency of masked vs full (1 = as FLOPs suggest)", unit="x", line=LINE))
        if i == 0:
            points.append(kb.point(place, t["full"], t["full#2"], labels=("full kernel", "full kernel (again)"),
                                   control=True, line=LINE))
        del q, k, v
        torch.cuda.empty_cache()

    # ---- decode: delivered Triton unified_attention, window 2047 vs none ----------------------------------------
    win = kb.load_impl(UA_WIN)
    full = kb.load_impl(ua_full_path)
    for case in win_task.cases:
        wc = win_task.kernel_call(case)
        wc["softmax_scale"] = 0.125      # the template's scalar; schema_text keeps only the axes
        fc = dict(wc)   # the same tensors for both arms
        fc["out"] = torch.empty_like(wc["out"])
        fc["window_size"] = (-1, -1)
        # the op's baseline (aiter's Gluon unified_attention) does not compile on this stack: check both kernels
        # against torch on the first request instead
        win.run(**wc); full.run(**fc)
        for window, out in ((2047, wc["out"]), (None, fc["out"])):
            err = _ua_error(wc, out, window)
            print(case, "window" if window else "full", "max abs err vs torch", err)
            assert err < 2e-2, (case, window, err)
        L = wc["seqused_k"].tolist()
        cu = wc["cu_seqlens_q"].tolist()
        kept = tot = 0
        for b, l in enumerate(L):
            nq = cu[b + 1] - cu[b]
            for j in range(nq):
                pos = l - nq + j
                tot += pos + 1
                kept += min(pos, 2047) + 1
        frac = kept / tot
        t = kb.time_arms(win_task, {"masked": lambda: win.run(**wc), "full": lambda: full.run(**fc)}, rounds=16)
        place = {"op": "attention_decode", "kernel": "delivered triton unified_attention (max_q8)",
                 "mask": "sliding window 2047", "batch": len(L), "n_heads": 16, "n_kv_heads": 2, "head_dim": 64,
                 "mean_seqlen_k": round(sum(L) / len(L)), "kept_fraction": round(frac, 4)}
        pred = [x * frac for x in t["full"]]
        points.append(kb.point(place, t["masked"], pred,
                               labels=("window-2047 kernel", "no-window kernel x kept fraction"),
                               claim="b", line=LINE))
        points.append(kb.value(place, [p / m for p, m in zip(pred, t["masked"])],
                               what="efficiency of windowed vs full (1 = as FLOPs/bytes suggest)", unit="x", line=LINE))
    return {"points": points,
            "finding": "masked-shape time against the unmasked time scaled by the kept fraction, per place"}
