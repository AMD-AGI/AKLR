"""hardware/gfx950/matrix_core.md, section "Register files and operand fields" (lines 67-101), lines 71, 78, 89, 98.

  71: "A and B choose their file independently; C and D share one." (Table 89 ACC[1:0], ACC_CD)
  78: "Alignment. ... the first register must be aligned to the number of registers required (A in four registers:
       v4-v7 legal, v5-v8 not). The §7.1.2 and §7.1.5 rules tables only say 'need to be even aligned'. ..."
  89: "EXEC, rounding, denormals. ... On gfx950 the F32-input v_mfma_f32_16x16x4_f32 and v_mfma_f32_32x32x2_f32
       followed MODE's f32 denorm field (for A, B, C and the result) and did not ignore EXEC, while
       v_mfma_f32_16x16x32_bf16 kept denormals and wrote D in all 64 lanes; all three rounded to nearest even
       under every MODE round mode, and the launch MODE of a hipcc kernel (0x3F0) flushed nothing" (E1)
  98: "Negate. ... NEG[1:0] and ABS[1:0] must be zero ... Only the F64 MFMAs reuse BLGP as negate bits" 

Functional probes, not timings: mfma_probe.hip (built here with hipcc --genco, launched through ctypes HIP module
calls, card held with kb.card()) runs one wave of one MFMA with hand-placed operands; MODE[7:0] (s_setreg) and EXEC
are set right before the MFMA and restored after. D is pre-filled with a NaN sentinel so an unwritten lane shows.
The assembler (llvm-mc, gfx950) is asked which operand placements it accepts. Each point is a kb.value: a count
(mismatching elements, lanes of a kind, or 1/0 for accepted/rejected), with the number the page implies as claimed.
"""
import ctypes
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "hardware__gfx950__matrix_core__03_register_files_and_operand_fields",
        "page": "hardware/gfx950/matrix_core.md", "statements": [71, 78, 89, 98]}
HERE = Path(__file__).resolve().parent
SENT = 0x7FC0DEAD
_HIP = {}
NA = {"f32_16x16x4": 1, "f32_32x32x2": 1, "bf16_16x16x32": 4}
NC = {"f32_16x16x4": 4, "f32_32x32x2": 16, "bf16_16x16x32": 4}
INSTR = {"f32_16x16x4": "v_mfma_f32_16x16x4_f32", "f32_32x32x2": "v_mfma_f32_32x32x2_f32",
         "bf16_16x16x32": "v_mfma_f32_16x16x32_bf16"}


def _module():
    if not _HIP:
        import torch
        torch.zeros(1, device="cuda")
        hsaco = Path(tempfile.mkdtemp()) / "mfma_probe.hsaco"
        subprocess.run(["hipcc", "--genco", "--offload-arch=gfx950", "-O2", str(HERE / "mfma_probe.hip"), "-o",
                        str(hsaco)], check=True, capture_output=True)
        hip = ctypes.CDLL("/opt/rocm/lib/libamdhip64.so")
        mod = ctypes.c_void_p()
        assert hip.hipModuleLoad(ctypes.byref(mod), str(hsaco).encode()) == 0
        _HIP.update(hip=hip, mod=mod, funcs={})
    return _HIP


def launch(kernel, a_u32, b_u32, c_bytes, nd_dwords, mode=0xF0, elo=0xFFFFFFFF, ehi=0xFFFFFFFF):
    """a_u32, b_u32: uint32 arrays of the lanes' A and B dwords; c_bytes: C as raw bytes. Returns D as uint32."""
    import torch
    h = _module()
    hip = h["hip"]
    if kernel not in h["funcs"]:
        f = ctypes.c_void_p()
        assert hip.hipModuleGetFunction(ctypes.byref(f), h["mod"], kernel.encode()) == 0
        h["funcs"][kernel] = f
    t = lambda x: torch.from_numpy(np.ascontiguousarray(x).view(np.int32).copy()).cuda()
    A, B, C = t(a_u32), t(b_u32), t(np.frombuffer(c_bytes, dtype=np.uint32))
    D = torch.full((nd_dwords,), -1, dtype=torch.int32, device="cuda")
    vals = [ctypes.c_void_p(A.data_ptr()), ctypes.c_void_p(B.data_ptr()), ctypes.c_void_p(C.data_ptr()),
            ctypes.c_void_p(D.data_ptr()), ctypes.c_uint32(mode), ctypes.c_uint32(elo), ctypes.c_uint32(ehi),
            ctypes.c_uint32(SENT)]
    args = (ctypes.c_void_p * len(vals))(*[ctypes.cast(ctypes.byref(x), ctypes.c_void_p) for x in vals])
    with kb.card():
        torch.cuda.synchronize()
        assert hip.hipModuleLaunchKernel(h["funcs"][kernel], 1, 1, 1, 64, 1, 1, 0, None, args, None) == 0
        assert hip.hipDeviceSynchronize() == 0
    return D.cpu().numpy().view(np.uint32).copy()


# ---- layouts (ch07 §7.1.4, as the page's table): matrices <-> lane registers ------------------------------------
def shape(kind):
    return {"f32_16x16x4": (16, 16, 4), "f32_32x32x2": (32, 32, 2), "bf16_16x16x32": (16, 16, 32)}[kind]


def pack_ab(kind, Am, Bm):
    """Am [M,K], Bm [K,N] float -> per-lane dwords of A and B."""
    M, N, K = shape(kind)
    if kind.startswith("f32"):
        a = np.zeros(64, np.float32); b = np.zeros(64, np.float32)
        for i in range(M):
            for k in range(K):
                a[i + M * k] = Am[i, k]
        for j in range(N):
            for k in range(K):
                b[j + N * k] = Bm[k, j]
        return a.view(np.uint32), b.view(np.uint32)
    a = np.zeros((64, 8), np.uint16); b = np.zeros((64, 8), np.uint16)
    bf = lambda x: (np.array(x, np.float32).view(np.uint32) >> 16).astype(np.uint16)   # exact values only
    for i in range(16):
        for k in range(32):
            a[i + 16 * (k // 8), k % 8] = bf(Am[i, k])
    for j in range(16):
        for k in range(32):
            b[j + 16 * (k // 8), k % 8] = bf(Bm[k, j])
    return a.reshape(-1).view(np.uint32), b.reshape(-1).view(np.uint32)


def d_index(kind, i, j):
    """(lane, register) holding D[i][j]."""
    if kind == "f32_32x32x2":
        return j + 32 * ((i // 4) % 2), (i % 4) + 4 * (i // 8)
    return j + 16 * (i // 4), i % 4


def pack_c(kind, Cm):
    M, N, _ = shape(kind)
    c = np.zeros((64, NC[kind]), np.float32)
    for i in range(M):
        for j in range(N):
            lane, r = d_index(kind, i, j)
            c[lane, r] = Cm[i, j]
    return c.reshape(-1).tobytes()


def unpack_d(kind, d):
    return d.reshape(64, NC[kind])


def lanes_of(kind, Dm):
    out = np.zeros((64, NC[kind]), np.float32)
    M, N, _ = shape(kind)
    for i in range(M):
        for j in range(N):
            lane, r = d_index(kind, i, j)
            out[lane, r] = Dm[i, j]
    return out.view(np.uint32)


def rand_problem(kind, seed):
    rng = np.random.default_rng(seed)
    M, N, K = shape(kind)
    Am = rng.integers(-4, 5, (M, K)).astype(np.float32)
    Bm = rng.integers(-4, 5, (K, N)).astype(np.float32)
    Cm = rng.integers(-64, 65, (M, N)).astype(np.float32)
    return Am, Bm, Cm


# ---- exact rounding of a rational to f32 under a round mode -------------------------------------------------------
def f32_round(x: Fraction, rmode: int):
    """0 RNE, 1 toward +inf, 2 toward -inf, 3 toward zero (MODE FP_ROUND encoding). Normal range only."""
    near = np.float32(float(x))                      # float(x) is exact for our inputs (they fit a double)
    if Fraction(float(near)) == x:
        return near
    lo = near if Fraction(float(near)) < x else np.nextafter(near, np.float32(-np.inf))
    hi = np.nextafter(lo, np.float32(np.inf))
    if rmode == 0:
        return near
    if rmode == 1:
        return hi
    if rmode == 2:
        return lo
    return lo if x > 0 else hi


def one_product(kind, a, b, c, mode):
    """D = a*b + c in every element: A is a everywhere, B has b at k = 0 only, C is c."""
    M, N, K = shape(kind)
    Am = np.full((M, K), a, np.float32)
    Bm = np.zeros((K, N), np.float32); Bm[0, :] = b
    Cm = np.full((M, N), c, np.float32)
    A, B = pack_ab(kind, Am, Bm)
    d = launch(kind, A, B, pack_c(kind, Cm), 64 * NC[kind], mode=mode)
    vals = set(d.tolist())
    return vals.pop() if len(vals) == 1 else None


def u(x):
    return int(np.array(x, np.float32).view(np.uint32))


P = lambda e: 2.0 ** e
DENORM = [  # name, a, b, c, value if all kept, value if the denormal in question is flushed
    ("A_denormal", P(-130), P(10), 0.0, P(-120), 0.0),
    ("product_denormal", P(-70), P(-70), P(-125), P(-125) + P(-140), P(-125)),
    ("C_denormal", P(-60), P(-60), P(-140), P(-120) + P(-140), P(-120)),
    ("result_denormal", P(-70), P(-70), 0.0, P(-140), 0.0),
]
ROUND = [  # name, a, b, c  (exact D = c + a*b, not representable in f32)
    ("1+0.75ulp", 3 * P(-13), P(-12), 1.0),
    ("1+0.5ulp_tie_to_even_down", P(-12), P(-12), 1.0),
    ("odd+0.5ulp_tie_to_even_up", P(-12), P(-12), 1.0 + P(-23)),
    ("-1-0.75ulp", -3 * P(-13), P(-12), -1.0),
]


def assembles(line):
    mc = "/opt/rocm/llvm/bin/llvm-mc"
    p = subprocess.run([mc, "-arch=amdgcn", "-mcpu=gfx950", "-show-encoding"], input=line, text=True,
                       capture_output=True)
    ok = p.returncode == 0 and "encoding" in p.stdout
    enc = p.stdout.split("encoding:")[-1].strip() if ok else p.stderr.strip().splitlines()[0][:120]
    return ok, enc


def run():
    pts = []
    V = lambda place, n, what, claimed, line, **kw: pts.append(
        kb.value(place, [float(n)], what=what, claimed=claimed, unit="count", tolerance_pct=0.0, line=line, **kw))

    def Z(place, bad, total, what, line, **kw):
        # a count the page says is 0, given as its complement (kb.value reads a claim of 0 as no claim)
        V(place, total - bad, f"{what}: of {total}, the number right", total, line, wrong=int(bad), **kw)

    # control: the plain kernel, two launches of the same random problem, bitwise
    Am, Bm, Cm = rand_problem("bf16_16x16x32", 1)
    A, B = pack_ab("bf16_16x16x32", Am, Bm)
    d1 = launch("bf16_16x16x32", A, B, pack_c("bf16_16x16x32", Cm), 256)
    d2 = launch("bf16_16x16x32", A, B, pack_c("bf16_16x16x32", Cm), 256)
    want = lanes_of("bf16_16x16x32", Am @ Bm + Cm).reshape(-1)
    Z({"op": "mfma_probe", "instr": "v_mfma_f32_16x16x32_bf16", "probe": "two launches, same inputs"},
      int((d1 != d2).sum()), 256, "elements equal between two launches", 89, control=True)
    Z({"op": "mfma_probe", "instr": "v_mfma_f32_16x16x32_bf16", "probe": "plain, layout reference"},
      int((d1 != want).sum()), 256, "elements equal to the exact A@B+C (layout check)", 89)

    for kind in ("f32_16x16x4", "f32_32x32x2"):
        Amk, Bmk, Cmk = rand_problem(kind, 4)
        Ak, Bk = pack_ab(kind, Amk, Bmk)
        dk = launch(kind, Ak, Bk, pack_c(kind, Cmk), 64 * NC[kind])
        Z({"op": "mfma_probe", "instr": INSTR[kind], "probe": "plain, layout reference"},
          int((dk != lanes_of(kind, Amk @ Bmk + Cmk).reshape(-1)).sum()), 64 * NC[kind],
          "elements equal to the exact A@B+C (layout check)", 89)

    # ---- line 71: register files -------------------------------------------------------------------------------
    for kern, desc in (("bf16_accA_accCD", "A in AccVGPR, B in ArchVGPR, C/D in AccVGPR"),
                       ("bf16_accB", "A in ArchVGPR, B in AccVGPR, C/D in ArchVGPR")):
        d = launch(kern, A, B, pack_c("bf16_16x16x32", Cm), 256)
        Z({"op": "mfma_probe", "instr": "v_mfma_f32_16x16x32_bf16", "probe": desc}, int((d != want).sum()), 256,
          "elements equal to the exact A@B+C", 71, original=True)
    for text, expect, desc in (
            ("v_mfma_f32_16x16x32_bf16 v[0:3], a[4:7], v[8:11], v[0:3]", 1, "asm: A acc, B arch, C/D arch"),
            ("v_mfma_f32_16x16x32_bf16 v[0:3], v[4:7], a[8:11], v[0:3]", 1, "asm: A arch, B acc, C/D arch"),
            ("v_mfma_f32_16x16x32_bf16 a[0:3], v[4:7], v[8:11], a[0:3]", 1, "asm: C/D acc"),
            ("v_mfma_f32_16x16x32_bf16 a[0:3], v[4:7], v[8:11], v[0:3]", 0, "asm: D acc, C arch"),
            ("v_mfma_f32_16x16x32_bf16 v[0:3], v[4:7], v[8:11], a[0:3]", 0, "asm: D arch, C acc")):
        ok, enc = assembles(text)
        V({"op": "mfma_asm", "instr": "v_mfma_f32_16x16x32_bf16", "probe": desc}, 1 + int(ok),
          "assembler: 2 accepts, 1 rejects", 1 + expect, 71, encoding=enc)

    # ---- line 78: alignment ------------------------------------------------------------------------------------
    for text, desc, manual in (
            ("v_mfma_f32_16x16x32_bf16 v[0:3], v[4:7], v[8:11], v[0:3]", "asm: A v[4:7] (aligned 4)", 1),
            ("v_mfma_f32_16x16x32_bf16 v[0:3], v[5:8], v[8:11], v[0:3]", "asm: A v[5:8] (odd)", 0),
            ("v_mfma_f32_16x16x32_bf16 v[0:3], v[2:5], v[8:11], v[0:3]", "asm: A v[2:5] (even, not aligned 4)", 0),
            ("v_mfma_f32_16x16x32_bf16 v[2:5], v[8:11], v[12:15], v[2:5]", "asm: C/D v[2:5] (even, not aligned 4)", 0),
            ("v_mfma_f32_16x16x32_bf16 v[1:4], v[8:11], v[12:15], v[1:4]", "asm: C/D v[1:4] (odd)", 0),
            ("v_mfma_f32_16x16x4_f32 v[0:3], v5, v7, v[0:3]", "asm: one-register A, B in odd v5, v7", 1)):
        ok, enc = assembles(text)
        V({"op": "mfma_asm", "instr": text.split()[0], "probe": desc}, 1 + int(ok),
          "assembler: 2 accepts, 1 rejects; claimed = the §7.1 'aligned to the count' rule", 1 + manual, 78,
          encoding=enc)
    for kern, kind, desc in (("bf16_A_v42", "bf16_16x16x32", "hw: A in v[42:45] (even, not aligned 4)"),
                             ("bf16_D_v42", "bf16_16x16x32", "hw: C/D in v[42:45] (even, not aligned 4)"),
                             ("f32_A_v41", "f32_16x16x4", "hw: one-register A v41, B v43 (odd)")):
        Am2, Bm2, Cm2 = rand_problem(kind, 2)
        A2, B2 = pack_ab(kind, Am2, Bm2)
        d = launch(kern, A2, B2, pack_c(kind, Cm2), 64 * NC[kind])
        w2 = lanes_of(kind, Am2 @ Bm2 + Cm2).reshape(-1)
        Z({"op": "mfma_probe", "instr": INSTR[kind], "probe": desc}, int((d != w2).sum()), 64 * NC[kind],
          "elements equal to the exact A@B+C", 78)

    # ---- line 89: denormals, rounding, EXEC ----------------------------------------------------------------------
    for kind in NA:
        instr = INSTR[kind]
        f32_kind = kind.startswith("f32")
        for dmode in (0, 1, 2, 3):
            mode = (3 << 6) | (dmode << 4)            # f64/f16 denorms kept, f32 field = dmode, RNE
            for name, a, b, c, kept, flushed in DENORM:
                got = one_product(kind, a, b, c, mode)
                tag = "kept" if got == u(kept) else "flushed" if got == u(flushed) else f"other {got}"
                # the page: F32-input MFMAs follow the f32 field (mode 0 flushes all; 3 keeps all); bf16 keeps all
                if name == "product_denormal" and f32_kind and dmode != 3:
                    page = None                           # the page names A, B, C and the result, not a product
                elif not f32_kind or dmode == 3:
                    page = "kept"
                elif dmode == 0:
                    page = "flushed"
                else:
                    page = None                           # the page states modes 0 and 3 only
                place = {"op": "mfma_probe", "instr": instr, "probe": f"denormal {name}", "mode_f32_denorm": dmode}
                if page is None:
                    V(place, 1 + int(tag == "kept"), f"denormal: 2 kept, 1 not kept; read: {tag}", None, 89)
                else:
                    V(place, 1 + int(tag == page), f"denormal: 2 as the page says ({page}), 1 not; read: {tag}", 2, 89,
                      original=True)
        # launch MODE of the hipcc kernel: not touched (mode written back unchanged = read the launch value first)
        for name, a, b, c, kept, flushed in DENORM:
            got = one_product(kind, a, b, c, 0x3F0 & 0xFF)
            V({"op": "mfma_probe", "instr": instr, "probe": f"denormal {name}", "mode": "0xF0 (launch 0x3F0 low byte)"},
              1 + int(got == u(kept)), "denormal under the launch MODE: 2 kept, 1 not", 2, 89, original=True)
        for rmode in (0, 1, 2, 3):
            mode = (3 << 6) | (3 << 4) | (rmode << 2) | rmode
            bad = []
            for name, a, b, c in ROUND:
                exact = Fraction(c) + Fraction(a) * Fraction(b)
                got = one_product(kind, a, b, c, mode)
                if got != u(f32_round(exact, 0)):
                    bad.append(f"{name}: got {got:#x}, rne {u(f32_round(exact, 0)):#x}, mode-rounded "
                               f"{u(f32_round(exact, rmode)):#x}")
            Z({"op": "mfma_probe", "instr": instr, "probe": "rounding, 4 inexact sums", "mode_round": rmode},
              len(bad), 4, "inexact sums rounded to nearest even", 89, original=True, detail=bad)
        # EXEC
        for elo, ehi, desc in ((0xFFFF, 0, "lanes 0-15"), (0, 0xFFFFFFFF, "lanes 32-63")):
            Am3, Bm3, Cm3 = rand_problem(kind, 3)
            A3, B3 = pack_ab(kind, Am3, Bm3)
            d = unpack_d(kind, launch(kind, A3, B3, pack_c(kind, Cm3), 64 * NC[kind], elo=elo, ehi=ehi))
            full = lanes_of(kind, Am3 @ Bm3 + Cm3).reshape(64, -1)
            on = np.array([(elo >> l) & 1 if l < 32 else (ehi >> (l - 32)) & 1 for l in range(64)], bool)
            A3m = A3.reshape(64, -1).copy(); B3m = B3.reshape(64, -1).copy()
            A3m[~on] = 0; B3m[~on] = 0
            # the masked-input reference: run the same MFMA with the off lanes' A and B zeroed and EXEC full
            masked = unpack_d(kind, launch(kind, A3m.reshape(-1), B3m.reshape(-1), pack_c(kind, Cm3), 64 * NC[kind]))
            kinds = {"full": 0, "masked_inputs": 0, "unwritten": 0, "other": 0}
            for l in range(64):
                if (d[l] == full[l]).all() and not (d[l] == masked[l]).all():
                    kinds["full"] += 1
                elif (d[l] == masked[l]).all() and not (d[l] == full[l]).all():
                    kinds["masked_inputs"] += 1
                elif (d[l] == full[l]).all():
                    kinds["full"] += 1                   # full == masked here: no information, counted as written
                elif (d[l] == SENT).all():
                    kinds["unwritten"] += 1
                else:
                    kinds["other"] += 1
            V({"op": "mfma_probe", "instr": instr, "probe": f"EXEC {desc} only", "exec": f"{ehi:08x}{elo:08x}"},
              64 - kinds["unwritten"], "lanes of D written", 64 if not f32_kind else None, 89,
              original=(desc == "lanes 0-15"), lanes=kinds)
            V({"op": "mfma_probe", "instr": instr, "probe": f"EXEC {desc} only, exact", "exec": f"{ehi:08x}{elo:08x}"},
              kinds["full"], "lanes of D equal to the full-EXEC result (EXEC ignored)", 64 if not f32_kind else None,
              89, lanes=kinds)
            if kind == "f32_32x32x2":
                # what the written lanes hold: C + the k = 0 term only (k = 0 lives in lanes 0-31, k = 1 in 32-63)
                R = Cm3 + np.outer(Am3[:, 0], Bm3[0, :]) if on[0] else Cm3 + np.outer(Am3[:, 1], Bm3[1, :])
                h = lanes_of(kind, R).reshape(64, -1)
                wr = ~(d == SENT).all(axis=1)
                V({"op": "mfma_probe", "instr": instr, "probe": f"EXEC {desc} only, k-half", "exec": f"{ehi:08x}{elo:08x}"},
                  int((d[wr] == h[wr]).sum()), f"elements of written lanes (of {int(wr.sum()) * 16}) equal to C + the "
                  "term of the k-half whose lanes 0-31 / 32-63 hold an EXEC lane", None, 89)

    # ---- line 98: negate ---------------------------------------------------------------------------------------
    for text, expect, desc in (
            ("v_mfma_f32_16x16x32_bf16 v[0:3], v[4:7], v[8:11], v[0:3] neg_lo:[0,0,1]", 0, "asm: bf16 neg_lo C"),
            ("v_mfma_f32_16x16x32_bf16 v[0:3], v[4:7], v[8:11], v[0:3] neg_lo:[1,0,0]", 0, "asm: bf16 neg_lo A"),
            ("v_mfma_f32_16x16x32_bf16 v[0:3], v[4:7], v[8:11], v[0:3] abs:[0,0,1]", 0, "asm: bf16 abs C"),
            ("v_mfma_f32_16x16x4_f32 v[0:3], v5, v7, v[0:3] neg:[1,0,0]", 0, "asm: f32 neg A"),
            ("v_mfma_f64_16x16x4_f64 v[0:7], v[8:9], v[10:11], v[0:7] neg:[1,0,0]", 1, "asm: f64 neg A"),
            ("v_mfma_f64_16x16x4_f64 v[0:7], v[8:9], v[10:11], v[0:7] neg:[0,0,1]", 1, "asm: f64 neg C")):
        ok, enc = assembles(text)
        V({"op": "mfma_asm", "instr": text.split()[0], "probe": desc}, 1 + int(ok), "assembler: 2 accepts, 1 rejects",
          1 + expect, 98, encoding=enc)
    # bit 63 of opcode 53: does it negate C (the vop3p note's NEG[2]) or broadcast B's lanes 0-15 (BLGP = 4)?
    kind = "bf16_16x16x32"
    Am5, Bm5, Cm5 = rand_problem(kind, 5)
    A5, B5 = pack_ab(kind, Am5, Bm5)
    d = launch("bf16_bit63", A5, B5, pack_c(kind, Cm5), 256)
    Bb = np.array([[Bm5[k % 8, j] for j in range(16)] for k in range(32)], np.float32)   # every lane reads lane j
    for desc, R in (("C negated (NEG[2])", Am5 @ Bm5 - Cm5), ("B broadcast from lanes 0-15 (BLGP 4)", Am5 @ Bb + Cm5),
                    ("ignored (plain A@B+C)", Am5 @ Bm5 + Cm5)):
        Z({"op": "mfma_probe", "instr": "v_mfma_f32_16x16x32_bf16", "probe": f"hw: bit 63 set, read as {desc}"},
          int((d != lanes_of(kind, R).reshape(-1)).sum()), 256, "elements equal to that reading", 98,
          claimed_by_page=desc.startswith("C negated"))
    a, b, c = 1.5, 2.5, 7.0
    ab = lambda x: np.full(64, x, np.float64).view(np.uint32)
    cb = np.full(64 * 4, c, np.float64).tobytes()
    for kern, (sa, sb, sc) in (("f64_neg000", (1, 1, 1)), ("f64_neg100", (-1, 1, 1)), ("f64_neg010", (1, -1, 1)),
                               ("f64_neg001", (1, 1, -1))):
        d = launch(kern, ab(a), ab(b), cb, 64 * 8).view(np.float64)
        want_v = 4 * (sa * a) * (sb * b) + sc * c          # K = 4, every element
        Z({"op": "mfma_probe", "instr": "v_mfma_f64_16x16x4_f64", "probe": f"hw: {kern}"}, int((d != want_v).sum()), 256,
          "elements equal to the result with the named operand negated", 98)
    return {"points": pts, "finding": "A and B read from either file independently, C/D only together; the assembler "
            "and the hardware accept 4-register operands at even-but-not-4-aligned VGPRs (v[2:5], v[42:45]) with exact "
            "results; F32-input MFMAs follow MODE's f32 denorm field for A, C and the result (not for an intermediate "
            "product) and EXEC, the BF16 one ignores both; all three RNE under every round mode; only F64 takes neg (A, B, C each); bit 63 of the 16x16x32 "
            "BF16 MFMA (NEG[2] / BLGP[2]) changed nothing"}


if __name__ == "__main__":
    for p in run()["points"]:
        print(kb.verdict_lines([p])[0], p.get("detail", ""), p.get("lanes", ""), p.get("encoding", ""))
