"""flydsl/kernels/flydsl_authoring_method.md, Tier 2 — memory hierarchy, line 97 (evidence E1), with stronger no-LDS arms
than check_2's:

  97: "LDS staging — [...] or to coalesce a layout change (field, E1)"
  E1: 16384x16384 transpose through an XOR-swizzled LDS tile 1.42x the rate of per-element 2-byte stores, 0.99x an
      in-register transpose with 16-byte accesses (HIP test kernel, not FlyDSL).

check_2's no-LDS arms scatter one side (2-byte stores rows apart; 16-byte stores rows apart). Here: "2-byte stores,
coalesced" (16-byte loads rows apart, 2-byte stores contiguous across the wave) and "in-register 8x8, wave-tiled"
(every load and store a 128-byte run of 8 lanes, no LDS), against the same XOR-swizzled 64x64 LDS tile.
Output checked bit-exact against torch.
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
SHAPES = [(16384, 16384), (4096, 4096), (1024, 1024), (32768, 2048), (2048, 32768)]
LABEL = {"tr_lds": "XOR-swizzled 64x64 LDS tile", "tr_naive_cst": "2-byte stores, coalesced (no LDS)",
         "tr_reg_wave": "in-register 8x8, wave-tiled, 16 B (no LDS)"}


def run():
    import torch
    import hipmod
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))  # for its clock only
    mod = hipmod.Module(HERE / "transpose.hip")
    points = []
    for R, C in SHAPES:
        x = torch.randint(-32768, 32767, (R, C), dtype=torch.int16, device="cuda")
        ref_t = x.t().contiguous()
        y = {k: torch.empty((C, R), dtype=torch.int16, device="cuda") for k in LABEL}
        n16 = R * C // 8
        arms = {
            "tr_lds": mod.launcher("tr_lds", (R // 64) * (C // 64), 256, x, y["tr_lds"], R, C),
            "tr_naive_cst": mod.launcher("tr_naive_cst", n16 // 256, 256, x, y["tr_naive_cst"], R, C),
            "tr_reg_wave": mod.launcher("tr_reg_wave", (R * C // 64) // 256, 256, x, y["tr_reg_wave"], R, C),
        }
        for k, launch in arms.items():
            y[k].zero_(); launch(); torch.cuda.synchronize()
            assert torch.equal(y[k], ref_t), (R, C, k)
        original = (R, C) == (16384, 16384)
        fns = dict(arms)
        if original:
            fns["control"] = arms["tr_lds"]
        t = kb.time_arms(task, fns, rounds=16)
        place = {"op": "bf16_transpose", "rows": R, "cols": C, "bytes": R * C * 2}
        points.append(kb.point(dict(place, arms="LDS tile vs coalesced 2-byte stores"), t["tr_lds"], t["tr_naive_cst"],
                               labels=(LABEL["tr_lds"], LABEL["tr_naive_cst"]), claim="a", original=original, line=97))
        points.append(kb.point(dict(place, arms="LDS tile vs wave-tiled in-register"), t["tr_lds"], t["tr_reg_wave"],
                               labels=(LABEL["tr_lds"], LABEL["tr_reg_wave"]), claim="tie", original=original, line=97))
        for k in arms:
            gbs = [2 * R * C * 2 / us / 1e3 for us in t[k]]
            points.append(kb.value(dict(place, arm=k), gbs, what="bandwidth GB/s (read+write)", unit="GB/s", line=97))
        if original:
            points.append(kb.point(dict(place, arms="control"), t["tr_lds"], t["control"],
                                   labels=(LABEL["tr_lds"], "same, again"), control=True, line=97))
    return {"points": points, "finding": "transpose through an LDS tile against the best no-LDS arms built here"}
