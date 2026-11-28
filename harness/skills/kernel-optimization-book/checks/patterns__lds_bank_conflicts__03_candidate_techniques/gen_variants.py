"""Writes the variant folders of the p3A bf16 GEMM (/shared/ab_kernels/p3A/kernel.py, copied here as p3A_src.py)
with three knobs added: _SWZ (XOR swizzle of the LDS 16-byte slots on/off, writer and reader together), _WMAP
(wave_id -> (wave_m, wave_n): 0 = (wid // WN, wid % WN), 1 = (wid % WM, wid // WM)), _OVR (per-m config
overrides, e.g. the wave split WM x WN) and _K (the K the run() accepts)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "p3A_src.py")).read()
def sub(s, a, b):
    assert s.count(a) == 1, a
    return s.replace(a, b)
src = sub(src, "_XCDS = 8\n", "_XCDS = 8\n_SWZ = 1\n_WMAP = 0\n_OVR = {}\n_K = 1024\n")
src = sub(src, "col_bytes = (gtid % KV * 16) ^ (r % KV * 16)",
          "col_bytes = ((gtid % KV * 16) ^ (r % KV * 16)) if const_expr(_SWZ) else (gtid % KV * 16)")
src = sub(src, "col_bytes = (kcol * 2) ^ (row % KV * 16)",
          "col_bytes = ((kcol * 2) ^ (row % KV * 16)) if const_expr(_SWZ) else (kcol * 2)")
src = sub(src, "warp_m = wid // WN * WARP_M\n        warp_n = wid % WN * WARP_N",
          "warp_m = (wid % WM if const_expr(_WMAP) else wid // WN) * WARP_M\n"
          "        warp_n = (wid // WM if const_expr(_WMAP) else wid % WN) * WARP_N")
src = sub(src, "return compiled(m, n, k, **_CFG[m])", "return compiled(m, n, k, **{**_CFG[m], **_OVR.get(m, {})})")
src = sub(src, "tuple(b.shape) == (3072, 1024)", "tuple(b.shape) == (3072, _K)")
src = sub(src, "a.shape[1] == 1024\n", "a.shape[1] == _K\n")
VARIANTS = {
    "base": "",
    "noswz": "_SWZ = 0",
    "wmap": "_WMAP = 1",
    "split2x2": "_OVR = {1024: dict(WM=2, WN=2)}",
    "split4x1": "_OVR = {512: dict(WM=4, WN=1), 2048: dict(WM=4, WN=1), 4096: dict(WM=4, WN=1)}",
    "w8": "_OVR = {m: dict(WM=2, WN=4) for m in (2048, 4096, 8192)}",
    "w8map": "_WMAP = 1\n_OVR = {m: dict(WM=2, WN=4) for m in (2048, 4096, 8192)}",
}
for name, extra in VARIANTS.items():
    for k in (1024, 4096):
        d = os.path.join(HERE, f"v_{name}_k{k}")
        os.makedirs(d, exist_ok=True)
        s = src.replace("_K = 1024\n", f"_K = {k}\n" + (extra + "\n" if extra else ""), 1)
        open(os.path.join(d, "kernel.py"), "w").write(s)
