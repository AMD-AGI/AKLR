"""moe/grouped_tile_pricing.md §2 "Waves per SIMD: decide per layout", line 73 (unmarked; cites grouped_variable_k.md §8, E13):
"On fp8 per-tensor, the 4-wave design (1 wave per SIMD) won every variable-K wgrad point against 8 waves (2 per SIMD),
a minority of the NN dgrad points and almost no forward points ... the NT layout (a forward pass, every MoE expert
GEMM) reads both operands K-contiguous."

The Turbo grouped kernels of the evidence are not on this machine. The relation for the NT layout is measured here on
the one delivered fp8 NT kernel that carries both designs: gemm_a8w8 (per-row x per-column scales, preshuffled B,
both operands K-contiguous) c8b27d9562fb0f36. Its builder has a 4-wave kernel (256 threads, 128-wide N tile, tile_m
64..128 by m, B straight to registers, A in LDS: 64 KiB and 226 VGPRs at tile 128, so 2 workgroups = 2 waves per SIMD
fit a CU) and an 8-wave kernel (512 threads, 2 waves per SIMD, 208x256 or 256x256 tile, A and B in LDS, 130 KiB).
w4/ and w8/ are the delivered sources with _plan forced to one of the two at every m (delivered: 4-wave at m <= 1024).
w4occ1/ is w4 with each A stage padded to 41 KiB (84 KiB in all, read in its ISA): one workgroup per CU, 1 wave per
SIMD, the code otherwise the same (228 VGPRs, no spill). Two comparisons per place: 8-wave against 4-wave as
delivered (a design choice: waves, tile and B staging differ), and 2 waves per SIMD against 1 on the same 4-wave code.
Axes: m and N (the 8-wave grid: 25 N tiles at n 6288, so m 1536 is 200 workgroups and m 2048 250, one round on 256 CUs;
n 2048 has 8 N tiles, m 4096 is 160 workgroups, m 16384 632), K (k 1024: 8 K steps of 128, against 56).
"""
import sys; sys.path.insert(0, "/exp")
import os
import kbcheck as kb

META = {"order": "moe__grouped_tile_pricing__02_2_waves_per_simd_decide_per_layout",
        "page": "moe/grouped_tile_pricing.md", "statements": [73]}

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_a8w8_a_float8_e4m3fn_b_shuffled_n6288_k7168/c8b27d9562fb0f36.json"
SHAPES = {(6288, 7168): [256, 1024, 1536, 2048, 4096, 8192], (6144, 1024): [4096], (2048, 7168): [4096, 16384]}
L8 = "8-wave workgroup (2 waves/SIMD), 208/256x256 tile, A and B in LDS"
L4 = "4-wave workgroup, 128-wide N tile, B in registers, occupancy as delivered (2 waves/SIMD at tile 128)"
L4o = "same 4-wave kernel, LDS padded to 84 KiB: 1 workgroup per CU (1 wave/SIMD)"


def run():
    points, acc = [], {}
    w4 = kb.load_dir(os.path.join(HERE, "w4"))
    w8 = kb.load_dir(os.path.join(HERE, "w8"))
    w4o = kb.load_dir(os.path.join(HERE, "w4occ1"))
    for (n, k), ms in SHAPES.items():
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m} for m in ms]))
        for case in task.cases:
            m = int(case.split("=")[1])
            for label, kern in (("w4", w4), ("w8", w8), ("w4occ1", w4o)):
                r = kb.accuracy(task, kern.run, case)
                acc[f"n{n},k{k},{case},{label}"] = {o: round(v["snr_db"], 1) if isinstance(v, dict) and "snr_db" in v else v
                                                    for o, v in r.items()}
                print(n, k, case, label, r, flush=True)
                if any(isinstance(v, dict) and v.get("snr_db", 99) < 60 for v in r.values()):
                    raise RuntimeError(f"{label} wrong at n={n} k={k} {case}: {r}")
            arms = {"w4": w4.run, "w8": w8.run, "w4occ1": w4o.run}
            control = (n, k, m) == (6288, 7168, 4096)
            if control:
                arms["w8_again"] = w8.run
            t = kb.time_kernels(task, case, arms)
            place = {"op": "gemm_a8w8", "n": n, "k": k, "m": m}
            points.append(kb.point(place, t["w8"], t["w4"], labels=(L8, L4), claim="a",
                                   original=False, line=73))
            points.append(kb.point(place, t["w4"], t["w4occ1"], labels=(L4, L4o), claim="a",
                                   original=False, line=73))
            if control:
                points.append(kb.point(place, t["w8"], t["w8_again"], labels=(L8, L8 + " (again)"),
                                       control=True, line=73))
    return {"points": points, "accuracy_snr_db": acc,
            "finding": "8-wave vs 4-wave designs, and 2 vs 1 waves per SIMD on one 4-wave kernel, of a delivered fp8 NT GEMM across m, N, K"}


if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=1, default=str)[:4000])
