"""patterns/lds_bank_conflicts.md, "Likely causes", line 35 (evidence E2):

  "4. Co-resident wave mapping. In one grouped fp8 kernel the wave bijection that put both waves of a SIMD on the
  same fragment of the heavier operand ran ~25% slower, with only SQ_WAIT_ANY / SQ_WAVE_CYCLES moving (S13, S14);
  in a double-buffered HIP bf16 GEMM (field, E2) and in LDS->MFMA loops the same mapping changed nothing, so the
  cause is not established: time the bijections."

E2's kernel (a hand-written 128x128-tile, 8-wave bf16 GEMM) is not on this machine. The relation is measured on the
delivered HIP bf16 GEMMs that are: AKLR's weight-streaming GEMM (gemm_stream.h; A and B DMA'd into LDS rings,
WM x WN waves of 16x16x32 MFMA, product computed transposed so MFMA rows are b rows). Its own bijection is
m-fastest (wm = wave % WM), so with 8 waves waves w and w + 4 (one SIMD) share wm: the A fragment. The variant
(share_b_*.json, one changed pair of lines) is n-fastest (wm = wave / WN, wn = wave % WN): the pair shares wn, the
b fragment, which is the heavier operand here (7 b vs 2-4 a fragments per wave at N 25256). Every other line,
the LDS layout, the DMA wave roles and the instruction counts are the same; the outputs are bit-identical.

Places: N 25256, K 8192 at m 128, 192, 256 (4x2 waves, a frags/wave 2, 3, 4; b frags 7) and N 62080, K 4096 at
m 40, 64 (2x4 waves, a 2, b 2): the axes are the A:B fragment ratio, the wave grid (4x2 / 2x4), K, and a partly
empty m tile (m 40).
"""
import sys; sys.path.insert(0, "/exp")
import os
import kbcheck as kb

META = {"order": "patterns__lds_bank_conflicts__01_likely_causes", "page": "patterns/lds_bank_conflicts.md",
        "statements": [35]}

HERE = os.path.dirname(os.path.abspath(__file__))
HIP = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/hip/"
SHAPES = [
    # template, variant, n, k, {m: (wave grid WMxWN, a frags per wave, b frags per wave)}
    (HIP + "gemm_n25256_k8192/a435fa6cead5c1be.json", "share_b_n25256_k8192.json", 25256, 8192,
     {128: ("4x2", 2, 7), 192: ("4x2", 3, 7), 256: ("4x2", 4, 7)}),
    (HIP + "gemm_n62080_k4096/f72cfb48b99e9164.json", "share_b_n62080_k4096.json", 62080, 4096,
     {40: ("2x4", 2, 2), 64: ("2x4", 2, 2)}),
]
A = "8 waves, SIMD pair shares A fragment (m-fastest, delivered)"
B = "8 waves, SIMD pair shares B fragment (n-fastest)"


def run():
    points, acc = [], []
    for template, variant, n, k, places in SHAPES:
        task = kb.Task(kb.schema_text(template, workloads=[{"m": m} for m in places]))
        share_a = kb.load_impl(template)
        share_b = kb.load_impl(os.path.join(HERE, variant))
        for case in task.cases:
            m = int(case.split("=")[1])
            grid, fa, fb = places[m]
            for label, kern in (("share_a", share_a), ("share_b", share_b)):
                r = kb.accuracy(task, kern.run, case)["out"]
                acc.append(f"n{n} {case} {label} snr {r['snr_db']:.1f} dB")
                assert r["snr_db"] > 60 and r["nonfinite_match"], acc[-1]
            control = n == 25256 and m == 128
            arms = {"share_a": share_a.run, "share_b": share_b.run}
            if control:
                arms["share_a_again"] = share_a.run
            t = kb.time_kernels(task, case, arms)
            place = {"op": "gemm", "n": n, "k": k, "m": m, "wave_grid": grid, "a_frags_per_wave": fa,
                     "b_frags_per_wave": fb, "kernel": "hip gemm_stream (DMA LDS rings)"}
            points.append(kb.point(place, t["share_a"], t["share_b"], labels=(A, B), claim="tie",
                                   original=False, line=35))
            if control:
                points.append(kb.point(place, t["share_a"], t["share_a_again"], labels=(A, A + " again"),
                                       control=True, line=35))
    return {"points": points, "accuracy": acc,
            "finding": "co-resident pair sharing the A vs the B fragment in the delivered 8-wave HIP bf16 GEMMs"}
