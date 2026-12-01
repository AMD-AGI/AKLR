"""gemm/mainloop.md, section 6 "K tails inside the kernel", line 289 (unmarked, no evidence ids):

  "Turbo's fp8 kernel accepts any K >= 129 without a padding copy; its MXFP4 kernel needs K % 64 == 0, and its
   MXFP8 kernel needs K % 128 == 0 and K >= 256. An over-read past K is legal only when every term it contributes
   has a factor that is exactly zero by construction. The three ways to get that zero: ..."
  (the MX bullet: "The packed E8M0 scale is zero past K, so the tail terms are scaled by 2^-127 twice and underflow
   to exactly zero, provided the tail bytes hold no NaN or Inf encoding: FP4 and FP6 have none, FP8 and BF8 do ...
   Drop a 128-K sub-step that is entirely padding rather than computing it.")

Primus-Turbo is not on this machine, so its K limits cannot be read. The relation the statement states in general
(a K tail of garbage bytes is harmless exactly when a factor of every tail term is exactly zero; for MX the zero
comes from E8M0 scale 0 on both sides, and fails for FP8 tails holding NaN) is measured on aiter's Triton MX GEMMs
(gemm_afp4wfp4, gemm_afp8wfp8 with 1x32 E8M0 scales), which run the scaled MFMA on gfx950:
  y(K0) is compared bit for bit with y(K0 + T) where the T tail columns are garbage and their scales are set.
The values are the max |y(K0+T) - y(K0)| (0 = the tail contributed exactly nothing). The timing points compare a
GEMM over K0 with the same GEMM carrying one whole 128-K sub-step of zero-scaled padding (the "drop it" advice).
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb
import torch

META = {"order": "gemm__mainloop__07_6_k_tails_inside_the_kernel", "page": "gemm/mainloop.md", "statements": [289]}

TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_a8w8_a_float8_e4m3fn_b_shuffled_n6288_k7168/2d5f180c8ce22cf3.json"


def _u8(shape, lo=0, hi=256):
    return torch.randint(lo, hi, shape, dtype=torch.uint8, device="cuda")


def _full(rows, cols, v):
    return torch.full((rows, cols), v, dtype=torch.uint8, device="cuda")


def _fp8_bytes(shape):
    # random e4m3fn bytes with no NaN (0x7F, 0xFF are the only NaN encodings of e4m3fn)
    b = _u8(shape)
    return torch.where((b & 0x7F) == 0x7F, b - 1, b)


def fp4_tail(M, N, K0, T, xt, wt, zero_bytes=False):
    from aiter.ops.triton.gemm.basic.gemm_afp4wfp4 import gemm_afp4wfp4
    x, w = _u8((M, K0 // 2)), _u8((N, K0 // 2))
    xs, ws = _u8((M, K0 // 32), 118, 130), _u8((N, K0 // 32), 118, 130)
    y0 = gemm_afp4wfp4(x, w, xs, ws, torch.bfloat16)
    tail = (lambda r: _full(r, T // 2, 0)) if zero_bytes else (lambda r: _u8((r, T // 2)))
    xp, wp = torch.cat([x, tail(M)], 1), torch.cat([w, tail(N)], 1)
    xsp = torch.cat([xs, _full(M, T // 32, xt)], 1)
    wsp = torch.cat([ws, _full(N, T // 32, wt)], 1)
    y1 = gemm_afp4wfp4(xp, wp, xsp, wsp, torch.bfloat16)
    torch.cuda.synchronize()
    d = (y1.float() - y0.float()).abs()
    return (float("nan") if torch.isnan(d).any() else d.max().item()), y0.float().abs().max().item()


def fp8_tail(M, N, K0, T, xt, wt, nan_tail):
    from aiter.ops.triton.gemm.basic.gemm_afp8wfp8 import gemm_afp8wfp8
    f8 = torch.float8_e4m3fn
    x, w = _fp8_bytes((M, K0)), _fp8_bytes((N, K0))
    xs, ws = _u8((M, K0 // 32), 118, 130), _u8((N, K0 // 32), 118, 130)
    kw = dict(x_scale_group_size=32, w_scale_group_size=(1, 32))
    y0 = gemm_afp8wfp8(x.view(f8), w.view(f8), xs, ws, torch.bfloat16, **kw)
    xtail = _full(M, T, 0x7F) if nan_tail else _fp8_bytes((M, T))
    xp, wp = torch.cat([x, xtail], 1), torch.cat([w, _fp8_bytes((N, T))], 1)
    xsp = torch.cat([xs, _full(M, T // 32, xt)], 1)
    wsp = torch.cat([ws, _full(N, T // 32, wt)], 1)
    y1 = gemm_afp8wfp8(xp.view(f8), wp.view(f8), xsp, wsp, torch.bfloat16, **kw)
    torch.cuda.synchronize()
    d = (y1.float() - y0.float()).abs()
    return (float("nan") if torch.isnan(d).any() else d.max().item()), y0.float().abs().max().item()


def run():
    torch.manual_seed(0)
    points, notes = [], []
    # ---- correctness of the tail: max |y(K0+T) - y(K0)|, 0 means bit-identical ------------------------------
    for (M, N, K0) in ((64, 1024, 1024), (1, 4096, 4096), (256, 512, 7168)):
        for T in (32, 64, 128):
            for xt, wt, arm in ((0, 0, "zero bytes, E8M0 0 both sides (summation-order control)"),
                                (0, 0, "E8M0 0 both sides"), (0, 254, "E8M0 0 on A only, B tail scale 2^127"),
                                (0, 127, "E8M0 0 on A only, B tail scale 1"),
                                (127, 127, "tail scale 1 both sides (no zero)")):
                d, ref = fp4_tail(M, N, K0, T, xt, wt, zero_bytes=arm.startswith("zero bytes"))
                points.append(kb.value({"op": "gemm_afp4wfp4", "m": M, "n": N, "k": K0, "k_tail": T,
                                        "tail": arm}, [d], what="max |y(K+tail)-y(K)| bf16, FP4 garbage tail",
                                       claimed=None, unit="abs", line=289, ref_max=ref))
                notes.append(f"fp4 m{M} n{N} k{K0}+{T} {arm}: {d} (|y|max {ref})")
    for (M, N, K0) in ((64, 1024, 1024), (1, 4096, 4096)):
        for T in (32, 128):
            for xt, wt, nan_tail, arm in ((0, 0, False, "FP8 finite tail, E8M0 0 both"),
                                          (0, 0, True, "FP8 NaN (0x7F) tail on A, E8M0 0 both")):
                d, ref = fp8_tail(M, N, K0, T, xt, wt, nan_tail)
                points.append(kb.value({"op": "gemm_afp8wfp8_mx", "m": M, "n": N, "k": K0, "k_tail": T,
                                        "tail": arm}, [d], what="max |y(K+tail)-y(K)| bf16, FP8 tail",
                                       claimed=None, unit="abs", line=289, ref_max=ref))
                notes.append(f"fp8 m{M} n{N} k{K0}+{T} {arm}: {d}")
    print("\n".join(notes))

    # ---- time: one whole 128-K sub-step of zero-scaled padding computed vs dropped (line 297 advice) ----------
    from aiter.ops.triton.gemm.basic.gemm_afp4wfp4 import gemm_afp4wfp4, _get_config
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"m": 1}]))
    for (M, N, K0) in ((64, 4096, 512), (16, 7168, 4096)):
        T = 128
        x, w = _u8((M, (K0 + T) // 2)), _u8((N, (K0 + T) // 2))
        xs = torch.cat([_u8((M, K0 // 32), 118, 130), _full(M, T // 32, 0)], 1)
        ws = torch.cat([_u8((N, K0 // 32), 118, 130), _full(N, T // 32, 0)], 1)
        x0, w0, xs0, ws0 = (t.contiguous() for t in (x[:, :K0 // 2], w[:, :K0 // 2], xs[:, :K0 // 32], ws[:, :K0 // 32]))
        ya = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")
        yb = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")
        cfg = dict(_get_config(M, N, K0 // 2)[0])
        print("config at K0", cfg, "at K0+128", _get_config(M, N, (K0 + T) // 2)[0])
        yc = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")
        drop = lambda: gemm_afp4wfp4(x0, w0, xs0, ws0, torch.bfloat16, y=ya)
        pad = lambda: gemm_afp4wfp4(x, w, xs, ws, torch.bfloat16, y=yb)
        pad_pinned = lambda: gemm_afp4wfp4(x, w, xs, ws, torch.bfloat16, y=yc, config=dict(cfg))
        drop(); pad(); pad_pinned(); torch.cuda.synchronize()
        for yy in (yb, yc):  # the same sum up to the order of fp32 additions
            assert (yy.float() - ya.float()).abs().max().item() <= 0.02 * ya.float().abs().max().item()
        arms = {"padding sub-step dropped": drop, "padding sub-step computed": pad,
                "padding sub-step computed, K0's config pinned": pad_pinned}
        if M == 64:
            arms["padding sub-step dropped (2)"] = drop
        t = kb.time_arms(task, arms)
        place = {"op": "gemm_afp4wfp4", "m": M, "n": N, "k": K0, "k_pad": T}
        points.append(kb.point(place, t["padding sub-step dropped"], t["padding sub-step computed"],
                               labels=("padding sub-step dropped", "padding sub-step computed"), claim="a",
                               line=297, note="each arm picks its own config"))
        points.append(kb.point(place, t["padding sub-step dropped"], t["padding sub-step computed, K0's config pinned"],
                               labels=("padding sub-step dropped", "padding sub-step computed, K0's config pinned"),
                               claim="a", line=297))
        if M == 64:
            points.append(kb.point(place, t["padding sub-step dropped"], t["padding sub-step dropped (2)"],
                                   labels=("padding sub-step dropped", "padding sub-step dropped (2)"),
                                   control=True, line=297))
    return {"points": points, "finding": "MX K tail of garbage FP4 bytes is bit-exactly harmless only with E8M0 0 "
            "on both operands' tail scales; a NaN-encoded FP8 tail poisons the output even then; see notes"}


if __name__ == "__main__":
    r = run()
    for p in r["points"]:
        print(p.get("place"), p.get("median"), p.get("winner"), p.get("ratio"))
