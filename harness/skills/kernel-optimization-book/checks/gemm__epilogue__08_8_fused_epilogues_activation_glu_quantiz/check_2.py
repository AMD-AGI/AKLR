"""gemm/epilogue.md § 8, line 333 (no evidence cited): "Two co-resident workgroups (occupancy 2) need LDS <= 80 KiB per
workgroup and arch + AGPR <= 256 registers per wave, for 4-wave workgroups."

Sleep kernels of 4 waves with a static LDS size and a register reservation set by inline-asm clobbers (occ/build.py,
built here with torch's load_inline). Each runs 512 workgroups (2 per CU): a kernel that fits twice in a CU runs them
in one wave of slots, one that fits once takes about twice as long. Each arm is compared with the same sleep at
LDS 16 KiB, 128 + 128 registers (fits twice by both limits).
"""
import os
import sys

sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "occ"))
import kbcheck as kb

META = {"order": "gemm__epilogue__08_8_fused_epilogues_activation_glu_quantiz", "page": "gemm/epilogue.md",
        "statements": [333]}
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
ITERS = 6
GRID = 512
REF = "lds16k_v128_a128"
# label -> does the statement say two fit in a CU
FITS = {"lds80k_v128_a128": True, "lds81k_v128_a128": False, "lds96k_v64_a0": False,
        "lds16k_v136_a128": False, "lds16k_v256_a0": True, "lds16k_v64_a192": True, "lds16k_v64_a200": False}


def run():
    import torch
    import build

    mod = build.build()
    task = kb.Task(kb.schema_text(GEMM, axes={"n": 896, "k": 7168}, workloads=[{"m": 1}]))  # only for its clock
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    index = {name: i for i, name in enumerate(build.VARIANTS)}
    arms = {name: (lambda i=index[name]: mod.launch(i, ITERS, GRID, out)) for name in [REF, *FITS]}
    arms[REF + " (copy)"] = arms[REF]
    arms[REF + ", grid 256"] = lambda: mod.launch(index[REF], ITERS, 256, out)
    t = kb.time_arms(task, arms, rounds=16)
    points = []

    def place(name):
        lds, v, a = build.VARIANTS[name]
        return {"op": "occupancy", "workgroup_waves": 4, "lds_kib": lds / 1024, "arch_vgpr": v, "agpr": a,
                "grid": GRID}

    points.append(kb.point(place(REF), t[REF], t[REF + " (copy)"], labels=(REF, REF + " (copy)"), control=True,
                           line=333))
    # 2 x 256 workgroups that fit twice read the same as 256 workgroups
    points.append(kb.point(place(REF), t[REF + ", grid 256"], t[REF], labels=(REF + ", grid 256", REF + ", grid 512"),
                           line=333))
    for name, fits in FITS.items():
        points.append(kb.point(place(name), t[REF], t[name], labels=(f"{REF} (fits twice)", name),
                               claim="tie" if fits else "a", line=333))
    ratios = {n: sorted(t[n])[8] / sorted(t[REF])[8] for n in FITS}
    return {"points": points, "finding": "time over the 2-per-CU reference: " +
            ", ".join(f"{n} {r:.2f}x" for n, r in ratios.items())}
