"""Writes the one-change variants the checks load (run once; the folders are kept beside the checks).

n144_*   : delivered gemm_n144_k7168 (f8ab3dbed316f795), `FENCE = M in _FENCE_ROWS` forced on / off
           (sched_barrier(0) after the up-front K-slice loads, before the MFMAs).
n1536_*  : delivered gemm_n1536_k7168 (3710ec19de2ec868), config key "fence" forced on / off
           (sched_barrier(0) in front of the mid-tile s_waitcnt + s_barrier sync).
n2304_*  : delivered gemm_n2304_k1536 (595f5d5c86d5c218), _CONFIGS entry overridden: FPF (fragment prefetch of
           step kk+1 before step kk's MFMAs) and SCHED (amdgpu-sched-strategy; None = LLVM default).
"""
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

HERE = Path(__file__).resolve().parent
IMPLS = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/"
N144 = IMPLS + "gemm_n144_k7168/f8ab3dbed316f795.json"
N1536 = IMPLS + "gemm_n1536_k7168/3710ec19de2ec868.json"
N2304 = IMPLS + "gemm_n2304_k1536/595f5d5c86d5c218.json"


def write(name, json_path, old, new):
    src = kb.impl_sources(json_path)["kernel.py"]
    assert src.count(old) == 1, (name, old)
    folder = HERE / "variants" / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "kernel.py").write_text(src.replace(old, new))


write("n144_fence_on", N144, "FENCE = M in _FENCE_ROWS", "FENCE = True")
write("n144_fence_off", N144, "FENCE = M in _FENCE_ROWS", "FENCE = False")
for on in (True, False):
    write(f"n1536_fence_{'on' if on else 'off'}", N1536, "launch, ws_elems = _build(m, **_config(m))",
          f'launch, ws_elems = _build(m, **{{**_config(m), "fence": {on}}})')
OLD = "kw = dict(_CONFIGS[min(bound for bound in _CONFIGS if m <= bound)])"
for name, over in {
    "n2304_fpf0": {"FPF": 0, "DSP": 0},
    "n2304_fpf1": {"FPF": 1},
    "n2304_fpf1_dsp0": {"FPF": 1, "DSP": 0},
    "n2304_sched_default": {"SCHED": None},
    "n2304_sched_ilp": {"SCHED": "iterative-ilp"},
    "n2304_sched_minreg": {"SCHED": "iterative-minreg"},
    "n2304_sched_maxilp": {"SCHED": "max-ilp"},
    "n2304_sched_typo": {"SCHED": "iterative_ilp"},
}.items():
    write(name, N2304, OLD, OLD + f"; kw.update({over!r})")
print("written", sorted(p.name for p in (HERE / "variants").iterdir()))

# n3072_late_nopf: delivered gemm_n3072_k512 (fa4e12923a15c59a; the E24 kept change: barrier after group 2 of the
# last K step, next block's first fragments prefetched, the freed stage refilled under groups 3-4) rewritten to the
# incumbent structure: the barrier after the last MFMA group, all refills after it, no prefetch across it.
N3072 = IMPLS + "gemm_n3072_k512/fa4e12923a15c59a.json"
src = kb.impl_sources(N3072)["kernel.py"]
edits = [
    ("""                    if const_expr(not nxt):
                        _emit_hints(seq)
                        seq.clear()""", """                    if const_expr(not nxt and not LATE):
                        _emit_hints(seq)
                        seq.clear()"""),
    ("""                    if const_expr(not nxt):
                        rocdl.s_setprio(0)
                        issue(1)
                        rocdl.s_setprio(1)""", """                    if const_expr(not nxt and not LATE):
                        rocdl.s_setprio(0)
                        issue(1)
                        rocdl.s_setprio(1)"""),
    ("""                    if const_expr(not nxt):
                        rocdl.s_setprio(0)
                        issue(2)""", """                    if const_expr(not nxt and not LATE):
                        rocdl.s_setprio(0)
                        issue(2)
                    if const_expr(not nxt and LATE):
                        _emit_hints(seq)
                        seq.clear()
                        rocdl.sched_barrier(0)
                        _asm("s_waitcnt vmcnt(0) lgkmcnt(0)\\n\\ts_barrier")
                        rocdl.sched_barrier(0)
                        issue(0)
                        issue(1)
                        issue(2)"""),
    ("c, carry = compute_fill(kb % 2, c, fm, fn, fk, carry, kb + 1 < KB)",
     "c, carry = compute_fill(kb % 2, c, fm, fn, fk, carry, kb + 1 < KB and not LATE)"),
    ("_STAGGER_MAX_M = 200_000\n", "_STAGGER_MAX_M = 200_000\nLATE = True  # variant: barrier after the last group, no prefetch\n"),
]
for old, new in edits:
    assert src.count(old) == 1, old
    src = src.replace(old, new)
(HERE / "variants" / "n3072_late_nopf").mkdir(parents=True, exist_ok=True)
(HERE / "variants" / "n3072_late_nopf" / "kernel.py").write_text(src)
(HERE / "variants" / "n3072_delivered").mkdir(parents=True, exist_ok=True)
(HERE / "variants" / "n3072_delivered" / "kernel.py").write_text(kb.impl_sources(N3072)["kernel.py"])

# preshuffle/: aiter's FlyDSL preshuffle GEMM (aiter/ops/flydsl/kernels/preshuffle_gemm.py) with one new argument,
# sched_tile=(tile_m, tile_n, tile_k): the gfx950 hot-loop sched_group_barrier table is computed from that tile's
# counts (MFMAs, A LDS reads, global loads, LDS writes, preloads) instead of the kernel's own; nothing else changes.
import aiter.ops.flydsl.kernels.preshuffle_gemm as _pg

src = Path(_pg.__file__).read_text()
for rel in ("kernels_common", "mfma_preshuffle_pipeline", "splitk_epilogue"):
    src = src.replace(f"from .{rel} import", f"from aiter.ops.flydsl.kernels.{rel} import")
assert "from ." not in src
src = src.replace("    split_k: int = 1,\n):", "    split_k: int = 1,\n    sched_tile: tuple | None = None,\n):", 1)
anchor = "    a_lds_elems = tile_m * tile_k\n"
assert src.count(anchor) == 1
src = src.replace(anchor, anchor + '''
    def _sched_counts(tm, tn, tk):
        nw = 2 if tn == 32 else 4
        na = (tm * tk * elem_bytes) // (nw * 64) // 16
        nb = (tn * tk * elem_bytes) // (nw * 64) // 16
        pre = _get_preload(tm, tn, tk) if (is_8bit and is_gfx950) else (0, 0)
        return tm // 16, (tn // nw) // 16, na, (tm * tk * elem_bytes) // 64 // 16, na + nb, pre[0], pre[1], tk

    (s_m_repeat, s_num_acc_n, s_num_a_loads, s_num_ds_load, s_num_gmem_loads, s_dsrd_preload, s_dvmem_preload,
     s_tile_k) = _sched_counts(*(sched_tile or (tile_m, tile_n, tile_k)))
''')
start = src.index("        def hot_loop_scheduler():")
gfx950 = src.index("            else:\n                if const_expr(use_mfma_scale_128):", start)
end = src.index("            rocdl.sched_barrier(0)", gfx950)
body = src[gfx950:end]
for name in ("m_repeat", "num_a_loads", "num_ds_load", "num_gmem_loads", "dsrd_preload", "dvmem_preload"):
    body = body.replace(name, "s_" + name)
body = body.replace("tile_k // element_k_per_mfma", "s_tile_k // element_k_per_mfma")
body = body.replace("mfma_total = num_mfma_per_tile_k * s_m_repeat * mfma_group",
                    "mfma_total = num_mfma_per_tile_k * s_m_repeat * s_num_acc_n")
src = src[:gfx950] + body + src[end:]
(HERE / "variants" / "preshuffle").mkdir(parents=True, exist_ok=True)
(HERE / "variants" / "preshuffle" / "preshuffle_gemm.py").write_text(src)

# n3072_epi_<mask>: delivered gemm_n3072_k512 with the fence that closes each C pass of its unrolled epilogue
# (sched_barrier(0) after the pass's LDS staging, LDS reads and buffer stores) relaxed to another mask.
EPI = """                            aux=ir.IntegerAttr.get(T.i32, _C_STORE_AUX),
                        )
                    rocdl.sched_barrier(0)"""
base = kb.impl_sources(N3072)["kernel.py"]
assert base.count(EPI) == 1
for mask in ("0x001", "0x08C"):
    folder = HERE / "variants" / f"n3072_epi_{mask}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "kernel.py").write_text(base.replace(EPI, EPI.replace("sched_barrier(0)", f"sched_barrier({mask})")))

# n3072_moved_nopf: delivered gemm_n3072_k512 with only the prefetch across the barrier taken out (barrier still
# before the last K step's final groups, refills still under them; the next block reads its first fragments itself).
old = "c, carry = compute_fill(kb % 2, c, fm, fn, fk, carry, kb + 1 < KB)"
assert base.count(old) == 1
(HERE / "variants" / "n3072_moved_nopf").mkdir(parents=True, exist_ok=True)
(HERE / "variants" / "n3072_moved_nopf" / "kernel.py").write_text(
    base.replace(old, "c, carry = compute_fill(kb % 2, c, fm, fn, fk, carry, False)"))

# n7168_fpf<x>: delivered gemm_n7168_k768 (be15706702063e46, the E21 kernel), FRAG_PF of its "l" (_build_large)
# configs forced to x (step kk+1's LDS fragments read before step kk's MFMAs).
N7168 = IMPLS + "gemm_n7168_k768/be15706702063e46.json"
src7 = kb.impl_sources(N7168)["kernel.py"]
old = "    return _build_large(m, *cfg[1:]), False"
assert src7.count(old) == 1
for x in (0, 1):
    new = (f"    args = list(cfg[1:]) + [0, 0, 2, 64, 8, 0][len(cfg) - 5:]\n    args[9] = {x}\n"
           "    return _build_large(m, *args), False")
    (HERE / "variants" / f"n7168_fpf{x}").mkdir(parents=True, exist_ok=True)
    (HERE / "variants" / f"n7168_fpf{x}" / "kernel.py").write_text(src7.replace(old, new))
