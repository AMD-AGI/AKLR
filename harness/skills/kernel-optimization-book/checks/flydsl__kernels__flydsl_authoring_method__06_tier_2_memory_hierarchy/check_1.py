"""flydsl/kernels/flydsl_authoring_method.md, Tier 2 — memory hierarchy, lines 102 and 109 (evidence E3):

  102: "Issuing loads early also pays in a loop with no compute to overlap when few waves are resident (prefetch, below)"
  109: "Prefetch: check occupancy first. In a loop dominated by global loads with minimal compute, prefetch still hides
        memory latency when few waves are resident. Issuing the next trip's loads early raised bandwidth 1.56-1.74x at
        1 wave/SIMD (and at 2 with one load per trip) and gave 0.85-1.00x at 4-8 waves/SIMD. [...] check [...] that the
        loop does not wait vmcnt(0) every trip, which gained nothing without ALU work."
  E3: streaming sum with 16-byte loads, next trip's loads issued early against none, with or without 8 FMAs per value
      (HIP test kernel, not FlyDSL).

Arms (stream.hip, HIP, as E3's): a grid-stride fp32 sum of 512 MiB (past the 256 MiB MALL), U 16-byte loads per thread
per trip, F FMAs per value. "no prefetch" = rolled loop that loads then consumes; "prefetch, 2 buffers" = next trip's
loads issued before this trip is consumed, two register buffers in turn (no copy, loads stay in flight across the
trip); "prefetch, carried copy" = next trip's loads carried in one buffer copied to the current one (the compiler then
waits vmcnt(0) each trip: the case of line 109's last clause). Waves/SIMD W: 256*W workgroups of 4 waves and dynamic
LDS sized so that only W fit on a CU (160 KiB LDS per CU).
"""
import sys
from pathlib import Path
sys.path.insert(0, "/exp")
import kbcheck as kb

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

META = {"order": "flydsl__kernels__flydsl_authoring_method__06_tier_2_memory_hierarchy",
        "page": "flydsl/kernels/flydsl_authoring_method.md", "statements": [102, 109]}

TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
N_FLOATS = 2 ** 27  # 512 MiB
CUS = 256


def run():
    import torch
    import hipmod
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))  # for its clock only
    mod = hipmod.Module(HERE / "stream.hip")
    x = torch.rand(N_FLOATS, device="cuda")
    n4 = hipmod.Long(N_FLOATS // 4)
    outs = {}
    points = []
    notes = []
    want = x.double().sum().item()

    def arm(w, u, f, p):
        out = torch.zeros(CUS * w * 256, device="cuda")
        outs[(w, u, f, p)] = out
        lds = (160 * 1024) // w - 4096  # W fit on a CU, W+1 do not
        return mod.launcher(f"ssum_u{u}_f{f}_p{p}", CUS * w, 256, x, out, n4, shared=lds)

    name = {0: "no prefetch", 1: "prefetch, carried copy (vmcnt(0) each trip)", 2: "prefetch, 2 buffers"}
    for w in (1, 2, 4, 8):
        arms = {}
        combos = [(1, 0), (4, 0), (1, 8), (4, 8)]
        for u, f in combos:
            for p in (0, 2) if f else (0, 1, 2):
                arms[(u, f, p)] = arm(w, u, f, p)
        # accuracy: F=0 sums the data exactly as a total; F=8 arms must agree with each other
        for key, launch in arms.items():
            launch(); torch.cuda.synchronize()
            got = outs[(w,) + key].double().sum().item()
            if key[1] == 0:
                assert abs(got - want) / want < 1e-5, (w, key, got, want)
        for u in (1, 4):
            ref = outs[(w, u, 8, 0)]
            assert torch.allclose(outs[(w, u, 8, 2)], ref, rtol=1e-5), (w, u)
        fns = {f"u{u}_f{f}_p{p}": fn for (u, f, p), fn in arms.items()}
        if w == 1:
            fns["control"] = arms[(1, 0, 0)]
        t = kb.time_arms(task, fns, rounds=16)
        for u, f in combos:
            place = {"op": "streaming_sum", "waves_per_simd": w, "loads_per_trip": u, "fma_per_value": f,
                     "bytes": N_FLOATS * 4}
            # line 109: at 1 wave/SIMD, and at 2 with one load per trip, prefetch wins; at 4-8 it gives 0.85-1.00x
            claim = "a" if (w == 1 or (w == 2 and u == 1)) else ("tie" if w >= 4 else None)
            points.append(kb.point(dict(place, arms="2 buffers vs none"), t[f"u{u}_f{f}_p2"], t[f"u{u}_f{f}_p0"],
                                   labels=(name[2], name[0]), claim=claim, original=True, line=109))
            if f == 0:
                points.append(kb.point(dict(place, arms="carried copy vs none"), t[f"u{u}_f{f}_p1"],
                                       t[f"u{u}_f{f}_p0"], labels=(name[1], name[0]), claim="tie", original=True,
                                       line=109))
                if w <= 2:  # line 102: no compute to overlap, few waves resident
                    points.append(kb.point(dict(place, arms="2 buffers vs none"), t[f"u{u}_f{f}_p2"],
                                           t[f"u{u}_f{f}_p0"], labels=(name[2], name[0]), claim="a",
                                           original=True, line=102))
            for p in (0, 2):
                gbs = [N_FLOATS * 4 / us / 1e3 for us in t[f"u{u}_f{f}_p{p}"]]
                points.append(kb.value(dict(place, arm=name[p]), gbs, what="bandwidth GB/s", unit="GB/s", line=109))
        if w == 1:
            points.append(kb.point({"op": "streaming_sum", "waves_per_simd": 1, "loads_per_trip": 1,
                                    "fma_per_value": 0, "bytes": N_FLOATS * 4, "arms": "control"},
                                   t["u1_f0_p0"], t["control"], labels=("no prefetch", "no prefetch (again)"),
                                   control=True, line=109))
    return {"points": points, "finding": "prefetch with two register buffers against none, per waves/SIMD"}
