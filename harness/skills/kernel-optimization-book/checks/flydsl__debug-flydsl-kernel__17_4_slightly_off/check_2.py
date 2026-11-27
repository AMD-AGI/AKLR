"""flydsl/debug-flydsl-kernel.md, section "4. Slightly off", line 245 (E6):
"| Reference uses per-row Q quant, kernel uses per-tensor | relative L2 ~0.7-2% for U(-1,1) or N(0,1) Q, 6-7% for
N(0,4^2) Q (field, E6) | quantization mode mismatch, fix the kernel or the reference |"

Part A (E6's own setting): attention in float64 over bf16-rounded K/V, Q quantized to e4m3 per row (absmax of each
query row / 448) and per tensor (absmax of the whole Q / 448); relative L2 between the two outputs, the share of
elements failing atol=rtol=5e-3 between them, and each mode against unquantized Q. Axes: Q distribution (U(-1,1),
N(0,1), N(0,4^2), N(0,1) with one row in 8 scaled x16 = rows of unequal magnitude), batch (4 vs 64: the tensor absmax
grows with the element count), context (256 vs 4096).
Part B (a real kernel): aiter's FlyDSL FP8 pa_decode quantizes Q per row; its output against an emulation with
per-row Q and one with per-tensor Q (both P-quantized, tiled online softmax), so the mismatch is read on a kernel.
Accuracy readings, not times; one value per seed.
"""
import sys; sys.path.insert(0, "/exp")
import os
import kbcheck as kb

META = {"order": "flydsl__debug-flydsl-kernel__17_4_slightly_off", "page": "flydsl/debug-flydsl-kernel.md",
        "statements": [245]}


def _q8(q, f8, per_row):
    amax = (q.abs().amax(dim=-1, keepdim=True) if per_row else q.abs().amax()).clamp_min(1e-12)
    s = amax / 448.0
    return (q / s).to(f8).double() * s


def _gen(torch, shape, dist, dev):
    t = torch.empty(shape, device=dev, dtype=torch.float64)
    if dist == "U":
        return t.uniform_(-1, 1)
    if dist == "N1":
        return t.normal_(0, 1)
    if dist == "N4":
        return t.normal_(0, 4)
    if dist == "N1_outlier_rows":
        t.normal_(0, 1)
        t[..., ::8, :] *= 16          # one query head in 8 is 16x larger
        return t
    raise ValueError(dist)


def part_a(torch, *, dist, batch, context, seed, heads=8, dim=128):
    dev = torch.device("cuda")
    f8 = torch.float8_e4m3fn
    g = torch.manual_seed(seed)
    q = _gen(torch, (batch, heads, dim), dist, dev).to(torch.bfloat16).double()
    k = torch.empty((batch, context, dim), device=dev, dtype=torch.float64).uniform_(-1, 1).to(torch.bfloat16).double()
    v = torch.empty((batch, context, dim), device=dev, dtype=torch.float64).uniform_(-1, 1).to(torch.bfloat16).double()
    def att(qq):
        s = torch.einsum("bhd,bkd->bhk", qq, k) * dim ** -0.5
        return torch.einsum("bhk,bkd->bhd", torch.softmax(s, -1), v)
    o_ref, o_row, o_ten = att(q), att(_q8(q, f8, True)), att(_q8(q, f8, False))
    rel = lambda a, b: float((a - b).norm() / b.norm())
    fail = float(((o_ten - o_row).abs() > 5e-3 + 5e-3 * o_row.abs()).double().mean())
    return {"rel_l2_modes": rel(o_ten, o_row), "fail_frac_modes": fail,
            "rel_l2_row_vs_unq": rel(o_row, o_ref), "rel_l2_tensor_vs_unq": rel(o_ten, o_ref)}


def part_b(torch, pa, *, dist, seed, lengths=(256, 1027, 4096), group=8, page=64, dim=128):
    from aiter import per_tensor_quant
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from check_1 import _attend_tiled
    dev = torch.device("cuda")
    f8 = torch.float8_e4m3fn
    torch.manual_seed(seed)
    batch = len(lengths)
    pps = (max(lengths) + page - 1) // page
    pages = batch * pps
    table = torch.randperm(pages, device=dev, dtype=torch.int32).reshape(batch, pps)
    query = _gen(torch, (batch, group, dim), dist, dev).float().to(torch.bfloat16)
    key = torch.empty((pages, 1, page, dim), device=dev).uniform_(-1, 1).to(torch.bfloat16)
    value = torch.empty((pages, 1, page, dim), device=dev).uniform_(-1, 1).to(torch.bfloat16)
    key, ks = per_tensor_quant(key, quant_dtype=f8)
    value, vs = per_tensor_quant(value, quant_dtype=f8)
    lk, lv = key.double() * ks.double(), value.double() * vs.double()
    kc = key.reshape(pages, 1, page, dim // 16, 16).permute(0, 1, 3, 2, 4).contiguous()
    vc = value.reshape(pages, 1, page // 16, 16, dim).permute(0, 1, 2, 4, 3).contiguous()
    context = torch.tensor(lengths, dtype=torch.int32, device=dev)
    plan = pa.plan_pa_decode(context, 1, max_partitions=1, query_length=1, sliding_window=0)
    out = torch.full_like(query, float("nan"))
    pa.pa_decode(out, query, kc, vc, context, table, dim ** -0.5, 1, work_plan=plan, compute_type=f8,
                 key_scale=ks, value_scale=vs, max_context_length=max(lengths))
    torch.cuda.synchronize()
    qd = query.double()
    q_row, q_ten = _q8(qd, f8, True), _q8(qd, f8, False)   # per tensor over the whole Q of the call
    o, e_row, e_ten = [], [], []
    for b, L in enumerate(lengths):
        tok = torch.arange(L, device=dev)
        pg, off = table[b, tok // page].long(), tok % page
        kk, vv = lk[pg, 0, off], lv[pg, 0, off]
        o.append(out[b].double())
        e_row.append(_attend_tiled(q_row[b], kk, vv, f8))
        e_ten.append(_attend_tiled(q_ten[b], kk, vv, f8))
    o, e_row, e_ten = torch.cat(o), torch.cat(e_row), torch.cat(e_ten)
    rel = lambda a, b: float((a - b).norm() / b.norm())
    return {"rel_l2_kernel_vs_rowemu": rel(o, e_row), "rel_l2_kernel_vs_tensoremu": rel(o, e_ten),
            "rel_l2_rowemu_vs_tensoremu": rel(e_ten, e_row)}


A_PLACES = [  # (dist, batch, context)
    ("U", 4, 256), ("U", 4, 4096), ("N1", 4, 256), ("N1", 4, 4096), ("N4", 4, 256), ("N4", 4, 4096),
    ("U", 64, 1024), ("N1", 64, 1024), ("N4", 64, 1024), ("N1_outlier_rows", 4, 1024),
]


def run():
    import torch
    import aiter.ops.flydsl.pa_decode as pa
    points = []
    for dist, batch, context in A_PLACES:
        rs = [part_a(torch, dist=dist, batch=batch, context=context, seed=s) for s in range(5)]
        place = {"op": "attention_fp64_q_quant", "q": dist, "batch": batch, "context": context, "heads": 8,
                 "head_dim": 128}
        orig = batch == 4 and dist in ("U", "N1", "N4")
        for what in rs[0]:
            points.append(kb.value(place, [r[what] for r in rs], what=what, unit="", line=245, original=orig))
        print(place, {k: round(sorted(r[k] for r in rs)[2], 5) for k in rs[0]}, flush=True)
    for dist in ("U", "N1", "N4", "N1_outlier_rows"):
        rs = [part_b(torch, pa, dist=dist, seed=s) for s in range(3)]
        place = {"op": "pa_decode_fp8", "q": dist, "head_dim": 128, "group": 8, "page": 64,
                 "context": "256/1027/4096"}
        for what in rs[0]:
            points.append(kb.value(place, [r[what] for r in rs], what=what, unit="", line=245))
        print(place, {k: round(sorted(r[k] for r in rs)[1], 5) for k in rs[0]}, flush=True)
    return {"points": points,
            "finding": "relative L2 between per-row and per-tensor Q quantization per Q distribution, batch and "
                       "context; and the FlyDSL FP8 decode (per-row Q) against per-row and per-tensor emulations"}
