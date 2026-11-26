import sys, re, pathlib
# Provenance only: how the variant folders beside it were made (python3 make_variants.py <delivered kernel.py> <out folder> <mode>);
# the checks load the folders and never run this.
src_path, out_dir, mode = sys.argv[1], sys.argv[2], sys.argv[3]
s = pathlib.Path(src_path).read_text()

def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (mode, old[:80], s.count(old))
    s = s.replace(old, new)


ROWMERGE_BODY_T = """
            # VARIANT rowmerge: fragments jj, jj+1 of a lane are packed to bf16 dwords; one permlane16_swap per
            # dword gives lane group g (16 lanes) 8 adjacent columns of fragment jj + g % 2: one 16 B store.
            c_m_vec_idx = w_tid // WMMA_N * WMMA_C_FRAG_VALUES
            c_n_idx = w_tid % WMMA_N
            g4 = w_tid // WMMA_N
            _i32 = T.i32
            _v2 = T.vec(2, T.i32)
            _v4 = T.vec(4, T.i32)
            _v8 = ir.VectorType.get([8], ir.BF16Type.get())
            _pair_ty = ir.Type.parse("!llvm.struct<(i32, i32)>")
            for ii in range_constexpr(WARP_M_STEPS):
                m_global = BM_EXPR * BLOCK_M + warp_m_idx + ii * WMMA_M + c_n_idx
                if const_expr(WARP_N_STEPS % 2 == 0):
                    for jp in range_constexpr(WARP_N_STEPS // 2):
                        SWAP_BODY
                        col = BN_EXPR * BLOCK_N + warp_n_idx + (2 * jp + g4 % 2) * WMMA_N + (g4 // 2) * LDG_VEC_SIZE
                        if const_expr(m % BLOCK_M == 0):
                            _bstore(vec, c_rsrc, m_global * n + col, aux=C_AUX)
                        else:
                            if m_global < fx.Int32(m):
                                _bstore(vec, c_rsrc, m_global * n + col, aux=C_AUX)
                else:
                    for jj in range_constexpr(WARP_N_STEPS):
                        cast = Vector(c_frags[ii * WARP_N_STEPS + jj]).to(fx.BFloat16)
                        col = BN_EXPR * BLOCK_N + warp_n_idx + jj * WMMA_N + c_m_vec_idx
                        if const_expr(m % BLOCK_M == 0):
                            _bstore(cast, c_rsrc, m_global * n + col, aux=C_AUX)
                        else:
                            if m_global < fx.Int32(m):
                                _bstore(cast, c_rsrc, m_global * n + col, aux=C_AUX)

"""

PACKED = """fa = _vector.BitCastOp(_v2, fx.arith.unwrap(Vector(c_frags[ii * WARP_N_STEPS + 2 * jp]).to(fx.BFloat16))).result
                        fb = _vector.BitCastOp(_v2, fx.arith.unwrap(Vector(c_frags[ii * WARP_N_STEPS + 2 * jp + 1]).to(fx.BFloat16))).result
                        outs_a, outs_b = [], []
                        for kk in range_constexpr(2):
                            a_k = _vector.ExtractOp(fa, static_position=[kk], dynamic_position=[]).result
                            b_k = _vector.ExtractOp(fb, static_position=[kk], dynamic_position=[]).result
                            pair = rocdl_d.permlane16_swap(_pair_ty, a_k, b_k, False, False)
                            outs_a.append(llvm.ExtractValueOp(_i32, pair, [0]).result)
                            outs_b.append(llvm.ExtractValueOp(_i32, pair, [1]).result)
                        vec = _vector.BitCastOp(_v8, _vector.FromElementsOp(_v4, outs_a + outs_b).result).result"""
UNPACKED = """fa = _vector.BitCastOp(_v4, fx.arith.unwrap(c_frags[ii * WARP_N_STEPS + 2 * jp])).result
                        fb = _vector.BitCastOp(_v4, fx.arith.unwrap(c_frags[ii * WARP_N_STEPS + 2 * jp + 1])).result
                        outs_a, outs_b = [], []
                        for kk in range_constexpr(4):
                            a_k = _vector.ExtractOp(fa, static_position=[kk], dynamic_position=[]).result
                            b_k = _vector.ExtractOp(fb, static_position=[kk], dynamic_position=[]).result
                            pair = rocdl_d.permlane16_swap(_pair_ty, a_k, b_k, False, False)
                            outs_a.append(llvm.ExtractValueOp(_i32, pair, [0]).result)
                            outs_b.append(llvm.ExtractValueOp(_i32, pair, [1]).result)
                        _v4f = T.vec(4, T.f32)
                        ha = fx.arith.unwrap(Vector(_vector.BitCastOp(_v4f, _vector.FromElementsOp(_v4, outs_a).result).result).to(fx.BFloat16))
                        hb = fx.arith.unwrap(Vector(_vector.BitCastOp(_v4f, _vector.FromElementsOp(_v4, outs_b).result).result).to(fx.BFloat16))
                        vec = _vector.ShuffleOp(ha, hb, [0, 1, 2, 3, 4, 5, 6, 7]).result"""
if mode in ("rowmerge", "rowmerge_f32"):
    ROWMERGE_BODY = ROWMERGE_BODY_T.replace("SWAP_BODY", PACKED if mode == "rowmerge" else UNPACKED)
    if mode == "rowmerge_f32":
        ROWMERGE_BODY = ROWMERGE_BODY.replace("# VARIANT rowmerge: fragments jj, jj+1 of a lane are packed to bf16 dwords; one permlane16_swap per\n            # dword", "# VARIANT rowmerge_f32: fragments jj, jj+1 of a lane swap their 4 f32 values (4 permlane16_swap),\n            # then pack; this")

    rep('from flydsl.expr.typing import T, Vector', 'from flydsl.expr.typing import T, Vector\nfrom flydsl._mlir.dialects import vector as _vector')
    i0 = s.index('        def epilogue_slice(c_frags, bm, bn):')
    i1 = s.index('        if const_expr(PERSIST):\n            ldg_sts_b_async')
    s = s[:i0] + '        def epilogue_slice(c_frags, bm, bn):' + ROWMERGE_BODY.replace('BM_EXPR', 'bm').replace('BN_EXPR', 'bn') + s[i1:]
    i0 = s.index('            c_m_vec_idx = w_tid // WMMA_N * WMMA_C_FRAG_VALUES\n            c_n_idx = w_tid % WMMA_N\n            fx.gpu.barrier()')
    i1 = s.index('    @flyc.jit')
    s = s[:i0] + ROWMERGE_BODY.lstrip('\n').replace('BM_EXPR', 'block_m_idx').replace('BN_EXPR', 'block_n_idx') + s[i1:]
elif mode == "direct":
    # persistent path: per-fragment 8 B stores straight from registers
    i0 = s.index("        def epilogue_slice(c_frags, bm, bn):")
    i1 = s.index("        if const_expr(PERSIST):\n            ldg_sts_b_async")
    s = s[:i0] + '''        def epilogue_slice(c_frags, bm, bn):
            # VARIANT direct: each lane stores its fragment's 4 adjacent columns (8 B) from registers.
            c_m_vec_idx = w_tid // WMMA_N * WMMA_C_FRAG_VALUES
            c_n_idx = w_tid % WMMA_N
            for ii in range_constexpr(WARP_M_STEPS):
                for jj in range_constexpr(WARP_N_STEPS):
                    cast = Vector(c_frags[ii * WARP_N_STEPS + jj]).to(fx.BFloat16)
                    m_global = bm * BLOCK_M + warp_m_idx + ii * WMMA_M + c_n_idx
                    col = bn * BLOCK_N + warp_n_idx + jj * WMMA_N + c_m_vec_idx
                    if const_expr(m % BLOCK_M == 0):
                        _bstore(cast, c_rsrc, m_global * n + col, aux=C_AUX)
                    else:
                        if m_global < fx.Int32(m):
                            _bstore(cast, c_rsrc, m_global * n + col, aux=C_AUX)

''' + s[i1:]
    i0 = s.index("            c_m_vec_idx = w_tid // WMMA_N * WMMA_C_FRAG_VALUES\n            c_n_idx = w_tid % WMMA_N\n            fx.gpu.barrier()")
    i1 = s.index("    @flyc.jit")
    s = s[:i0] + '''            # VARIANT direct: each lane stores its fragment's 4 adjacent columns (8 B) from registers.
            c_m_vec_idx = w_tid // WMMA_N * WMMA_C_FRAG_VALUES
            c_n_idx = w_tid % WMMA_N
            for ii in range_constexpr(WARP_M_STEPS):
                for jj in range_constexpr(WARP_N_STEPS):
                    cast = Vector(c_frags[ii * WARP_N_STEPS + jj]).to(fx.BFloat16)
                    m_global = block_m_idx * BLOCK_M + warp_m_idx + ii * WMMA_M + c_n_idx
                    col = block_n_idx * BLOCK_N + warp_n_idx + jj * WMMA_N + c_m_vec_idx
                    if const_expr(m % BLOCK_M == 0):
                        _bstore(cast, c_rsrc, m_global * n + col, aux=C_AUX)
                    else:
                        if m_global < fx.Int32(m):
                            _bstore(cast, c_rsrc, m_global * n + col, aux=C_AUX)

''' + s[i1:]
elif mode == "unswap":
    # MFMA operands in natural order: a lane holds 4 adjacent ROWS of one column, so the LDS
    # staging write becomes 4 scalar 2 B writes per fragment.
    rep("[b_frag, a_frag, c_frag, 0, 0, 0]", "[a_frag, b_frag, c_frag, 0, 0, 0]")
    rep('''                    srow = i2 * WMMA_M + w_row
                    for jj in range_constexpr(WARP_N_STEPS):
                        cast = Vector(c_frags[ii * WARP_N_STEPS + jj]).to(fx.BFloat16)
                        vec_i = jj * (WMMA_N // LDG_VEC_SIZE) + w_quad // quads
                        e = (
                            srow * WARP_N
                            + (vec_i ^ (srow % ROW_VECS)) * LDG_VEC_SIZE
                            + (w_quad % quads) * WMMA_C_FRAG_VALUES
                        )
                        fx.ptr_store(cast, lds_base + (slice_base + fx.Int64(e)))''',
'''                    for jj in range_constexpr(WARP_N_STEPS):
                        cast = Vector(c_frags[ii * WARP_N_STEPS + jj]).to(fx.BFloat16)
                        ncol = jj * WMMA_N + w_row
                        vec_i = ncol // LDG_VEC_SIZE
                        for v in range_constexpr(WMMA_C_FRAG_VALUES):
                            srow = i2 * WMMA_M + w_quad * WMMA_C_FRAG_VALUES + v
                            e = (
                                srow * WARP_N
                                + (vec_i ^ (srow % ROW_VECS)) * LDG_VEC_SIZE
                                + ncol % LDG_VEC_SIZE
                            )
                            fx.ptr_store(cast[v], lds_base + (slice_base + fx.Int64(e)))''')
    rep('''                    lds_m = fx.Int64(warp_m_idx + ii * WMMA_M + c_n_idx)
                    lds_n = fx.Int64(warp_n_idx + jj * WMMA_N + c_m_vec_idx)
                    fx.ptr_store(cast, c_lds_ptr + (lds_m * C_STRIDE + lds_n))''',
'''                    for v in range_constexpr(WMMA_C_FRAG_VALUES):
                        lds_m = fx.Int64(warp_m_idx + ii * WMMA_M + c_m_vec_idx + v)
                        lds_n = fx.Int64(warp_n_idx + jj * WMMA_N + c_n_idx)
                        fx.ptr_store(cast[v], c_lds_ptr + (lds_m * C_STRIDE + lds_n))''')
else:
    raise SystemExit(mode)
out = pathlib.Path(out_dir); out.mkdir(parents=True, exist_ok=True)
(out / "kernel.py").write_text(s)
print("wrote", out)
