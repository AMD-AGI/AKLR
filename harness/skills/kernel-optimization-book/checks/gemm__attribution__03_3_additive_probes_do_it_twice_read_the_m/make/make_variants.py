"""Writes the fold-probe variants of the delivered bf16 GEMM n1024 k7168 (skw path, m 4..128) beside the check:
fold_base (unchanged), fold_x2 (the cross-wave fold rendezvous done a second time on its own LDS scratch, after the
original, folded back exactly as (s1 + s2) * 0.5), fold_none (illegal: no LDS store, no barrier, no partner reads;
each wave stores its own partial: wrong output, a timing bound only). The probe is a compile-time constant in the
kernel's name (skw_kernel_p<x>). Run: python3 make_variants.py <delivered json> <out dir>"""
import json, sys
from pathlib import Path

src = {s["path"]: s["content"] for s in json.loads(Path(sys.argv[1]).read_text())["kernel"]["sources"]}["kernel.py"]
out = Path(sys.argv[2])

OLD_STORAGE = "        ops: fx.Array[fx.BFloat16, W * WAVE_BYTES // 2, 16]\n"
NEW_STORAGE = "        ops: fx.Array[fx.BFloat16, W * WAVE_BYTES // 2 + (W * FR * WARP * 8 if PROBE == 1 else 0), 16]\n"
OLD_FOLD = """        for fr in range_constexpr(FR):
            llvm.StoreOp(as_ir_value(acc[fr]), red_ptr(wid, fr), alignment=16)
        gpu.barrier()
"""
NEW_FOLD = """        def red2_ptr(w, fr):
            return _gep(lds_base, fx.Index(W * WAVE_BYTES) + fx.Index(w) * (FR * WARP * 16) + fr * WARP * 16
                        + fx.Index(lane) * 16)

        if const_expr(PROBE >= 0):
            for fr in range_constexpr(FR):
                llvm.StoreOp(as_ir_value(acc[fr]), red_ptr(wid, fr), alignment=16)
            gpu.barrier()
        if const_expr(PROBE == 1):
            for fr in range_constexpr(FR):
                llvm.StoreOp(as_ir_value(acc[fr]), red2_ptr(wid, fr), alignment=16)
            gpu.barrier()
"""
OLD_SUM = """                s_ = llvm.LoadOp(T.vec(4, T.f32), red_ptr(0, fr), alignment=16).result
                for w in range_constexpr(1, W):
                    part = llvm.LoadOp(T.vec(4, T.f32), red_ptr(w, fr), alignment=16).result
                    s_ = arith.addf(s_, part)
"""
NEW_SUM = """                if const_expr(PROBE >= 0):
                    s_ = llvm.LoadOp(T.vec(4, T.f32), red_ptr(0, fr), alignment=16).result
                    for w in range_constexpr(1, W):
                        part = llvm.LoadOp(T.vec(4, T.f32), red_ptr(w, fr), alignment=16).result
                        s_ = arith.addf(s_, part)
                else:
                    s_ = as_ir_value(acc[fr])
                if const_expr(PROBE == 1):
                    s2 = llvm.LoadOp(T.vec(4, T.f32), red2_ptr(0, fr), alignment=16).result
                    for w in range_constexpr(1, W):
                        part = llvm.LoadOp(T.vec(4, T.f32), red2_ptr(w, fr), alignment=16).result
                        s2 = arith.addf(s2, part)
                    half = arith.constant_vector(0.5, T.vec(4, T.f32))
                    s_ = arith.mulf(arith.addf(s_, s2), half)
"""
for name, probe in (("fold_base", 0), ("fold_x2", 1), ("fold_none", -1)):
    text = src
    for old, new in ((OLD_STORAGE, NEW_STORAGE), (OLD_FOLD, NEW_FOLD), (OLD_SUM, NEW_SUM)):
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    text = text.replace("    def skw_kernel(A", f"    def skw_kernel_p{probe + 1}(A").replace(
        "        skw_kernel(A, B, C).launch", f"        skw_kernel_p{probe + 1}(A, B, C).launch")
    text = text.replace("WARP = 64\n", f"WARP = 64\nPROBE = {probe}  # additive probe of the cross-wave fold\n", 1)
    (out / name).mkdir(parents=True, exist_ok=True)
    (out / name / "kernel.py").write_text(text)
    print(name)
