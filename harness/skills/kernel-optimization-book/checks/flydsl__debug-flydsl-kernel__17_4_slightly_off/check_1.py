"""flydsl/debug-flydsl-kernel.md, section "4. Slightly off", line 244 (E5):
"| FP8 data path (Q and P in FP8 for the MFMAs) vs a bf16 reference | max abs error ~1e-3-6e-3 with U(-1,1) inputs,
up to ~0.06 with a sharp softmax, where `atol=rtol=5e-3` fails (field, E5) | **not a bug** if the kernel matches an
emulation of the same FP8 path; the large errors come mostly from quantizing Q |"

Kernel: aiter's FlyDSL FP8-KV paged-attention decode (aiter.ops.flydsl.pa_decode, per-row absmax Q -> e4m3, P -> e4m3
scaled by FP8_MAX), head dim 128, one partition. Reference: fp32 attention over the dequantized K/V with unquantized
bf16 Q (as aiter's op_tests/test_flydsl_pa_decode.py). Emulation: the same in fp64 with Q quantized per row to e4m3
and/or P (exp(s - rowmax)) quantized as fp8(P*448)/448, the denominator from unquantized P ("emu": global row
max; "emu_tiled": online softmax over 256-token tiles, P quantized against the running max, output rounded to bf16).
Accuracy readings, not times: no GPU timing is taken, so kbcheck's ruler is not involved; one value per seed.
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__debug-flydsl-kernel__17_4_slightly_off", "page": "flydsl/debug-flydsl-kernel.md",
        "statements": [244]}

FP8 = None


def _q8_rows(q, f8):  # per-row absmax e4m3, returned dequantized (fp64)
    import torch
    amax = q.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    s = amax / 448.0
    return (q / s).to(f8).double() * s


def _attend(q, keys, values, quant_p, f8):
    import torch
    s = torch.einsum("hd,kd->hk", q, keys) * q.shape[-1] ** -0.5
    m = s.amax(-1, keepdim=True)
    p = torch.exp(s - m)
    den = p.sum(-1, keepdim=True)
    if quant_p:
        p = (p * 448.0).to(f8).double() / 448.0
    return (p @ values) / den


def _attend_tiled(q, keys, values, f8, tile=256, den_quant=False):
    # online softmax over 256-token tiles: P quantized against the running max, as a tile kernel does
    import torch
    s_all = torch.einsum("hd,kd->hk", q, keys) * q.shape[-1] ** -0.5
    m = torch.full((q.shape[0], 1), -float("inf"), dtype=q.dtype, device=q.device)
    den = torch.zeros_like(m)
    acc = torch.zeros((q.shape[0], values.shape[-1]), dtype=q.dtype, device=q.device)
    for t in range(0, keys.shape[0], tile):
        s = s_all[:, t:t + tile]
        m_new = torch.maximum(m, s.amax(-1, keepdim=True))
        alpha = torch.exp(m - m_new)
        p = torch.exp(s - m_new)
        p8 = (p * 448.0).to(f8).double() / 448.0
        den = den * alpha + (p8 if den_quant else p).sum(-1, keepdim=True)
        acc = acc * alpha + p8 @ values[t:t + tile]
        m = m_new
    return acc / den


def one(pa, torch, *, group, dim, page, lengths, qmul, dist, seed, scale_mode):
    from aiter import per_tensor_quant, pertoken_quant
    dev = torch.device("cuda")
    f8 = torch.float8_e4m3fn
    torch.manual_seed(seed)
    kv_heads = 1
    batch = len(lengths)
    pps = (max(lengths) + page - 1) // page
    pages = batch * pps
    table = torch.randperm(pages, device=dev, dtype=torch.int32).reshape(batch, pps)
    def gen(shape):
        t = torch.empty(shape, device=dev, dtype=torch.float32)
        return t.uniform_(-1, 1) if dist == "U" else t.normal_(0, 1)
    query = (gen((batch, kv_heads * group, dim)) * qmul).to(torch.bfloat16)
    key = gen((pages, kv_heads, page, dim)).to(torch.bfloat16)
    value = gen((pages, kv_heads, page, dim)).to(torch.bfloat16)
    quantize = pertoken_quant if scale_mode == "per-token" else per_tensor_quant
    key, ks = quantize(key, quant_dtype=f8)
    value, vs = quantize(value, quant_dtype=f8)
    lk = key.double() * ks.double()
    lv = value.double() * vs.double()
    vec = 16
    key_cache = key.reshape(pages, kv_heads, page, dim // vec, vec).permute(0, 1, 3, 2, 4).contiguous()
    value_cache = value.reshape(pages, kv_heads, page // vec, vec, dim).permute(0, 1, 2, 4, 3).contiguous()
    context = torch.tensor(lengths, dtype=torch.int32, device=dev)
    plan = pa.plan_pa_decode(context, kv_heads, max_partitions=1, query_length=1, sliding_window=0)
    out = torch.full_like(query, float("nan"))
    pa.pa_decode(out, query, key_cache, value_cache, context, table, dim ** -0.5, 1, work_plan=plan,
                 compute_type=f8, key_scale=ks, value_scale=vs, max_context_length=max(lengths))
    torch.cuda.synchronize()
    res = {"tiled": [], "ref": [], "emu": [], "qonly": [], "ponly": [], "out": []}
    for b, L in enumerate(lengths):
        tok = torch.arange(L, device=dev)
        pg = table[b, tok // page].long()
        off = tok % page
        keys, vals = lk[pg, 0, off], lv[pg, 0, off]
        q = query[b].double()
        q8 = _q8_rows(q, f8)
        res["ref"].append(_attend(q, keys, vals, False, f8))
        res["emu"].append(_attend(q8, keys, vals, True, f8))
        res["tiled"].append(_attend_tiled(q8, keys, vals, f8))
        res["qonly"].append(_attend(q8, keys, vals, False, f8))
        res["ponly"].append(_attend(q, keys, vals, True, f8))
        res["out"].append(out[b].double())
    cat = {k: torch.cat(v) for k, v in res.items()}
    ref = cat["ref"]
    def mx(a): return float((a - ref).abs().max())
    o = cat["out"]
    fail = float(((o - ref).abs() > 5e-3 + 5e-3 * ref.abs()).double().mean())
    return {"kernel_vs_ref": mx(o), "fail_frac": fail, "kernel_vs_emu": float((o - cat["emu"]).abs().max()),
            "kernel_vs_emu_tiled": float((o - cat["tiled"].to(torch.bfloat16).double()).abs().max()),
            "emu_vs_ref": mx(cat["emu"]), "qonly_vs_ref": mx(cat["qonly"]), "ponly_vs_ref": mx(cat["ponly"]),
            "finite": bool(torch.isfinite(o).all())}


CONFIGS = [  # (group, page, lengths, qmul, dist, scale_mode)
    (8, 64, (256, 1027, 4096), 1, "U", "per-tensor"),       # the original place: U(-1,1)
    (8, 64, (256, 1027, 4096), 8, "U", "per-tensor"),       # Q x 8: sharp softmax
    (8, 64, (256, 1027, 4096), 1, "U", "per-token"),
    (8, 64, (256, 1027, 4096), 8, "U", "per-token"),
    (16, 16, (64, 300, 8192), 1, "U", "per-tensor"),        # other group, page, context range
    (16, 16, (64, 300, 8192), 8, "U", "per-tensor"),
    (8, 64, (256, 1027, 4096), 1, "N", "per-tensor"),       # N(0,1)
    (8, 64, (256, 1027, 4096), 3, "N", "per-tensor"),       # N(0,3^2): sharper still
    (8, 64, (256, 1027, 4096), 2, "U", "per-tensor"),       # Q x 2, x 4: where 5e-3 starts to fail
    (8, 64, (256, 1027, 4096), 4, "U", "per-tensor"),
]


def run():
    import torch
    import aiter.ops.flydsl.pa_decode as pa
    points, rows = [], []
    for group, page, lengths, qmul, dist, mode in CONFIGS:
        rs = [one(pa, torch, group=group, dim=128, page=page, lengths=lengths, qmul=qmul, dist=dist, seed=s,
                  scale_mode=mode) for s in (0, 1, 2)]
        place = {"op": "pa_decode_fp8", "head_dim": 128, "group": group, "page": page,
                 "context": "/".join(map(str, lengths)), "q": f"{dist}x{qmul}", "kv_scale": mode}
        orig = (group, page, qmul, mode) == (8, 64, 1, "per-tensor") and dist == "U"
        for what in ("kernel_vs_ref", "fail_frac", "kernel_vs_emu", "kernel_vs_emu_tiled", "emu_vs_ref", "qonly_vs_ref", "ponly_vs_ref"):
            points.append(kb.value(place, [r[what] for r in rs], what=what, unit="abs", line=244, original=orig))
        rows.append((place, [{k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()} for r in rs]))
        print(place, rows[-1][1], flush=True)
    return {"points": points, "rows": rows,
            "finding": "see verdict lines: max abs error of the FlyDSL FP8 path against fp32, against an FP8 emulation, "
                       "and of Q-only / P-only quantization, per input distribution"}
