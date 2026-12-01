"""flydsl/kernels/flydsl_authoring_method.md, Tier 2 — memory hierarchy, line 97 (evidence E1):

  97: "LDS staging — when the same global data is read multiple times across threads in the same workgroup, or to
       coalesce a layout change (field, E1) (Step 2) or deepen a load pipeline [...]"
  E1: bf16 stream through LDS against direct 16-byte loads and stores: same layout 1.00x; 16384x16384 transpose
      through an XOR-swizzled LDS tile 1.42x the rate of per-element 2-byte stores, 0.99x an in-register transpose
      with 16-byte accesses (HIP test kernel, not FlyDSL).

Arms (transpose.hip, HIP): "copy, direct 16 B", "copy through LDS, same layout"; transposes "per-element 2-byte
stores" (16-byte load, 8 scattered 2-byte stores), "XOR-swizzled 64x64 LDS tile" (16-byte loads and stores),
"in-register 8x8 per thread" (8 16-byte loads, 8 16-byte stores, no LDS). Output checked bit-exact against torch.
"""
import sys
from pathlib import Path
sys.path.insert(0, "/exp")
import kbcheck as kb

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

META = {"order": "flydsl__kernels__flydsl_authoring_method__06_tier_2_memory_hierarchy",
        "page": "flydsl/kernels/flydsl_authoring_method.md", "statements": [97]}

TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
SHAPES = [(16384, 16384), (4096, 4096), (1024, 1024), (2048, 32768), (32768, 2048)]


def run():
    import torch
    import hipmod
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))  # for its clock only
    mod = hipmod.Module(HERE / "transpose.hip")
    points = []
    for R, C in SHAPES:
        x = torch.randint(-32768, 32767, (R, C), dtype=torch.int16, device="cuda")
        ref_t = x.t().contiguous()
        y = {k: torch.empty_like(x) if k.startswith("copy") else torch.empty((C, R), dtype=torch.int16, device="cuda")
             for k in ("copy_direct", "copy_lds", "tr_naive", "tr_lds", "tr_reg")}
        n16 = R * C // 8
        arms = {
            "copy_direct": mod.launcher("copy_direct", n16 // 256, 256, x, y["copy_direct"]),
            "copy_lds": mod.launcher("copy_lds", n16 // 256, 256, x, y["copy_lds"]),
            "tr_naive": mod.launcher("tr_naive", n16 // 256, 256, x, y["tr_naive"], R, C),
            "tr_lds": mod.launcher("tr_lds", (R // 64) * (C // 64), 256, x, y["tr_lds"], R, C),
            "tr_reg": mod.launcher("tr_reg", (R * C // 64) // 256, 256, x, y["tr_reg"], R, C),
        }
        for k, launch in arms.items():
            y[k].zero_(); launch(); torch.cuda.synchronize()
            assert torch.equal(y[k], x if k.startswith("copy") else ref_t), (R, C, k)
        fns = dict(arms)
        original = (R, C) == (16384, 16384)
        if original:
            fns["control"] = arms["tr_lds"]
        t = kb.time_arms(task, fns, rounds=16)
        place = {"op": "bf16_copy_transpose", "rows": R, "cols": C, "bytes": R * C * 2}
        points.append(kb.point(dict(place, arms="copy: LDS vs direct"), t["copy_lds"], t["copy_direct"],
                               labels=("copy through LDS, same layout", "copy, direct 16 B"), claim="tie",
                               original=original, line=97))
        points.append(kb.point(dict(place, arms="transpose: LDS tile vs 2-byte stores"), t["tr_lds"], t["tr_naive"],
                               labels=("XOR-swizzled 64x64 LDS tile", "per-element 2-byte stores"), claim="a",
                               original=original, line=97))
        points.append(kb.point(dict(place, arms="transpose: LDS tile vs in-register"), t["tr_lds"], t["tr_reg"],
                               labels=("XOR-swizzled 64x64 LDS tile", "in-register 8x8 per thread, 16 B"),
                               claim="tie", original=original, line=97))
        for k in arms:
            gbs = [2 * R * C * 2 / us / 1e3 for us in t[k]]  # bytes read + written
            points.append(kb.value(dict(place, arm=k), gbs, what="bandwidth GB/s (read+write)", unit="GB/s", line=97))
        if original:
            points.append(kb.point(dict(place, arms="control"), t["tr_lds"], t["control"],
                                   labels=("XOR-swizzled 64x64 LDS tile", "same, again"), control=True, line=97))
    return {"points": points, "finding": "LDS staging against direct access for copy and transpose of bf16"}
