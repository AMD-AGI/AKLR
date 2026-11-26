"""Write one package per QK-region recipe variant of aiter's FlyDSL gfx950 fp8 dualwave_swp forward.

Source: aiter/ops/flydsl/kernels/fmha_gfx950/ (+ flash_attn_func_fp8_gfx950.py). Only op_gemm.py's four
`sched_group_barrier` lines after the QK MFMAs change. Run once; the packages are kept beside the check."""
import os, re, shutil, glob
import aiter.ops.flydsl.kernels as K

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(K.__file__), "fmha_gfx950")
FUNC = os.path.join(os.path.dirname(K.__file__), "flash_attn_func_fp8_gfx950.py")
OLD = """        rocdl.sched_group_barrier(traits.SCHED_DS_READ_MASK, n_ds // 2, 12)
        rocdl.sched_group_barrier(traits.SCHED_MFMA_MASK, 1, 12)
        rocdl.sched_group_barrier(traits.SCHED_DS_READ_MASK, n_ds // 2, 12)
        rocdl.sched_group_barrier(traits.SCHED_MFMA_MASK, n_mfma - 1, 12)
"""
R, M = "traits.SCHED_DS_READ_MASK", "traits.SCHED_MFMA_MASK"
def g(mask, n): return f"        rocdl.sched_group_barrier({mask}, {n}, 12)\n"
def loop(body): return "        for _i in range_constexpr(n_mfma):\n" + "".join("    " + b for b in body)
VARIANTS = {
    "deployed": OLD,                                                  # r(n/2) m1 r(n/2) m(rest)
    "none": "",                                                       # no recipe: scheduler free
    "pin_r2m1": loop([g(R, 2), g(M, 1)]),                             # each MFMA's reads beside it
    "lead_big": g(R, "n_ds * 2") + g(M, "n_mfma"),                    # leading read group > read count
    "mfma_short": g(R, "n_ds // 2") + g(M, 1) + g(R, "n_ds // 2") + g(M, "n_mfma // 2 - 1"),  # anchors miss half the MFMAs
    "mfma_over": g(R, "n_ds // 2") + g(M, 1) + g(R, "n_ds // 2") + g(M, "n_mfma + 1"),        # anchors exceed MFMAs by 2
    "fence_recipe": "        rocdl.sched_barrier(0)\n" + OLD,          # recipe cut off from its MFMAs by a fence
    "fence_only": "        rocdl.sched_barrier(0)\n",
    "name_vmem": g(R, "n_ds // 2") + g(M, 1) + g("0x020", 2) + g(R, "n_ds // 2") + g(M, "n_mfma - 1") + g("0x020", 2),  # deployed + the region's DMA issues named
}
for name, recipe in VARIANTS.items():
    pkg = f"fa8_{name}"
    dst = os.path.join(HERE, pkg)
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(SRC, dst, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(FUNC, os.path.join(dst, "func.py"))
    for f in glob.glob(os.path.join(dst, "*.py")):
        s = open(f).read().replace("aiter.ops.flydsl.kernels.fmha_gfx950", pkg).replace("from .fmha_gfx950.", f"from {pkg}.").replace("from ..kernels_common", "from aiter.ops.flydsl.kernels.kernels_common")
        if f.endswith("op_gemm.py"):
            assert OLD in s
            s = s.replace(OLD, recipe)
        open(f, "w").write(s)
# fence arms of the main loop's rendezvous (_phase_bar: waitcnt; sched_barrier(0); s_barrier; sched_barrier(0))
PB = """            rocdl.sched_barrier(0)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)
"""
FENCES = {"bar_nofence": "            rocdl.s_barrier()\n",
          "bar_mask8": PB.replace("sched_barrier(0)", "sched_barrier(0x008)")}
for name, body in FENCES.items():
    pkg = f"fa8_{name}"
    dst = os.path.join(HERE, pkg)
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(os.path.join(HERE, "fa8_deployed"), dst, ignore=shutil.ignore_patterns("__pycache__"))
    for f in glob.glob(os.path.join(dst, "*.py")):
        s = open(f).read().replace("fa8_deployed", pkg)
        if f.endswith("flash_attn_fp8_gfx950.py"):
            i = s.index("def _phase_bar():")
            assert s[i:].count(PB) >= 1 and s.index(PB, i) < i + 200
            j = s.index(PB, i)
            s = s[:j] + body + s[j + len(PB):]
        open(f, "w").write(s)
    VARIANTS[name] = body
print("wrote", list(VARIANTS))
