"""Write one package per LLVM-option arm, beside the checks. Run once; the packages are kept.
fa8_<arm>: aiter's FlyDSL gfx950 fp8 dualwave_swp forward (hand sched_group_barrier recipes, s_setprio windows,
           sched_barrier fences), copied from ../attention__schedule_sync__02_2_sched_group_barrier_recipes/fa8_deployed
           with only the launcher's llvm_options dict changed.
dec_<arm>: the delivered dense fp8 MLA decode (96 heads), copied from ../attention__schedule_sync__05_5_s_setprio/dec_base
           with llvm_options added to launch_all, and (norw*) the softmax exponent written back as exp2(s*scale2 - m)."""
import os, shutil, glob
HERE = os.path.dirname(os.path.abspath(__file__))
UP = os.path.dirname(HERE)
FA_SRC = os.path.join(UP, "attention__schedule_sync__02_2_sched_group_barrier_recipes", "fa8_deployed")
DEC_SRC = os.path.join(UP, "attention__schedule_sync__05_5_s_setprio", "dec_base")
FA_OLD = '''    _dualwave_swp_llvm_options = {
        "enable-post-misched": False,
'''
BASE = {"enable-post-misched": False, "lsr-drop-solution": True, "disable-machine-sink": True}
FA = {
    "base": {},
    "mmc_post": {"amdgpu-sched-strategy": "max-memory-clause", "enable-post-misched": True},
    "mmc": {"amdgpu-sched-strategy": "max-memory-clause"},
    "ilp": {"amdgpu-sched-strategy": "max-ilp"},
    "iterilp": {"amdgpu-sched-strategy": "iterative-ilp"},
    "maxocc": {"amdgpu-sched-strategy": "max-occupancy"},
    "slp": {"slp-threshold": 100000},
}
for name, extra in FA.items():
    pkg = f"fa8_{name}"
    dst = os.path.join(HERE, pkg)
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(FA_SRC, dst, ignore=shutil.ignore_patterns("__pycache__"))
    opts = {**BASE, **extra}
    for f in glob.glob(os.path.join(dst, "*.py")):
        s = open(f).read().replace("fa8_deployed", pkg)
        if f.endswith("flash_attn_fp8_gfx950.py"):
            i = s.index(FA_OLD)
            j = s.index("}", i)
            s = s[:i] + "    _dualwave_swp_llvm_options = " + repr(opts) + "\n" + s[j + 2:]
        open(f, "w").write(s)

DEC_ANCHOR = "    def launch(q, kv_cache, block_table, cache_seqlens, output, lse):\n"
RW = '''                            fmath.exp2(
                                fx.fma(sv[8 * j + e], fx.Float32(scale2), -mnew[j]),
                                fastmath="afn",
                            )
'''
NORW = '''                            fmath.exp2(
                                sv[8 * j + e] * fx.Float32(scale2) - mnew[j],
                                fastmath="afn",
                            )
'''
DEC = {
    "base": ({}, False),
    "slp": ({"slp-threshold": 100000}, False),
    "norw": ({}, True),
    "norw_slp": ({"slp-threshold": 100000}, True),
    "mmc_post": ({"amdgpu-sched-strategy": "max-memory-clause", "enable-post-misched": True}, False),
    "ilp": ({"amdgpu-sched-strategy": "max-ilp"}, False),
}
for name, (opts, norw) in DEC.items():
    dst = os.path.join(HERE, f"dec_{name}")
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(DEC_SRC, dst, ignore=shutil.ignore_patterns("__pycache__"))
    f = os.path.join(dst, "kernel.py")
    s = open(f).read()
    if opts:
        assert s.count(DEC_ANCHOR) == 1
        s = s.replace(DEC_ANCHOR, f"    launch_all.compile_hints = {{**launch_all.compile_hints, 'llvm_options': {opts!r}}}\n\n" + DEC_ANCHOR)
    if norw:
        assert s.count(RW) == 1
        s = s.replace(RW, NORW)
    open(f, "w").write(s)
