"""Writes the grid-size and per-row-chunk variants of the delivered FlyDSL dense MLA decode (fp8 KV, 96 heads,
query length 1, page size 1, cache_seqlens; a41fafa05ca8a272) into folders beside this file.

  grid_f<F>    : the delivered plan (one chunk size for all rows, found on the device so the chunks fill the
                 grid), with the grid fixed at round(F * num_cu) CTAs instead of the delivered _ROUNDS table.
  nocomb_f<F>  : grid_f<F> without the combine launch (the producer alone; its output is not the op's).
  perrow[_N]   : chunks sized per row: every row gets nblk // rows chunks (at least MINSTEPS steps each), each row's
                 chunk length from its own length; nblk = delivered table, or N CTAs fixed.
The kernel takes 111 KB of LDS: one CTA per CU is resident, so F > 1 means a second round of CTAs."""
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import os
os.environ.setdefault("KBCHECK_NO_TRACER", "1")
import kbcheck as kb

HERE = Path(__file__).resolve().parent
SRC = ("/exp/aklr/aklr/plugins/aiter/provider/mla/impls/flydsl/flash_mla_with_kvcache_fp8_e4m3_lse_has_block_table_has_cache_"
       "seqlens_kv_cache_float8_e4m3fn_query_length1_n_heads96_page_size1/a41fafa05ca8a272.json")
GRID_FS = ("0.94", "1.0", "1.09", "1.25", "1.5", "2.0", "2.06", "3.0", "4.0")

NBLK = "    nblk = _rounds(rows) * ncu\n"

PLAN_OLD = """        lo = (tot + fx.Int32(nblk - 1)) // nblk
        lo = (lo < fx.Int32(MINSTEPS)).select(fx.Int32(MINSTEPS), lo)
        hi = (tot + fx.Int32(nblk - rows - 1)) // (nblk - rows)
        hi = (hi < fx.Int32(MINSTEPS)).select(fx.Int32(MINSTEPS), hi)
        for _ in range_constexpr(NBIS):
            mid = (lo + hi) // 2
            cs = chunks(mid)
            n = cs[0]
            for g in range_constexpr(1, NGRP):
                n = n + cs[g]
            fit = _uni(_wsum(n)) <= fx.Int32(nblk)
            hi = fit.select(mid, hi)
            lo = fit.select(lo, mid + fx.Int32(1))
        stp = hi
        cs = chunks(stp)
"""
PLAN_NEW = """        cper = fx.Int32(max(1, nblk // rows))
        cs = []
        srs = []
        for g in range_constexpr(NGRP):
            s = (sts[g] + cper - fx.Int32(1)) // cper
            s = (s < fx.Int32(MINSTEPS)).select(fx.Int32(MINSTEPS), s)
            c = (sts[g] + s - fx.Int32(1)) // s
            c = (c < fx.Int32(1)).select(fx.Int32(1), c)
            cs.append(oks[g].select(c, fx.Int32(0)))
            srs.append(s)
        srow = fx.Int32(0)
"""
LOOP_OLD = "            lrow = lrow + hb.select(lcs[g], fx.Int32(0))\n"
LOOP_NEW = LOOP_OLD + "            srow = srow + hb.select(srs[g], fx.Int32(0))\n"
COMB = """        comb_kernel(po_t, pl_t, mt_t, out_t, lse_t).launch(
            grid=(NHEAD, rows, 1), block=(CTHREADS, 1, 1), stream=stream
        )
"""
NOCOMB_FS = ("1.0", "2.0", "3.0", "4.0")
RET_OLD = "        return row, cbase, crow, lrow, stp * BI, cnum\n"
RET_NEW = "        return row, cbase, crow, lrow, _uni(_wsum(srow)) * BI, cnum\n"


def write(name, text):
    d = HERE / name
    d.mkdir(exist_ok=True)
    (d / "kernel.py").write_text(text)


def main():
    src = (kb.unpack_impl(SRC, HERE / "delivered") / "kernel.py").read_text()
    for old in (NBLK, PLAN_OLD, LOOP_OLD, RET_OLD, COMB):
        assert src.count(old) == 1, old
    for f in GRID_FS:
        write("grid_f" + f.replace(".", "p"), src.replace(NBLK, f"    nblk = round({f} * ncu)\n"))
    for f in NOCOMB_FS:
        write("nocomb_f" + f.replace(".", "p"),
              src.replace(NBLK, f"    nblk = round({f} * ncu)\n").replace(COMB, ""))
    per = src.replace(PLAN_OLD, PLAN_NEW).replace(LOOP_OLD, LOOP_NEW).replace(RET_OLD, RET_NEW)
    write("perrow", per)
    write("perrow_2048", per.replace(NBLK, "    nblk = 2048\n"))
    write("perrow_256", per.replace(NBLK, "    nblk = ncu\n"))


if __name__ == "__main__":
    main()
