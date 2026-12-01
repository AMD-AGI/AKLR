"""gemm/mainloop.md § 3, line 215, at two waves per SIMD:

  215 "(field, E14) At two waves per SIMD (an 8-wave bf16 loop) the head burst was fine: spreading the fills over the
       MFMAs lost 0-4%. (field, E24) Also at two waves per SIMD, on a fused-MoE stage 1, moving the last 4 of a
       step's 12 VMEM loads behind the first MFMA group gained 1.1%, while spreading all 12 over five groups lost
       0.6% at one of two sizes: race head splits too."

E14's place: bf16 GEMM N 6144 x K 7168, 2x4 waves, m 893 / 2732 / 9397 / 16384. The delivered kernel of that op
(d0569f6d21f1ccad) runs its 8-wave build (_build, 2x4 waves, all G2S DMAs of a step at its head) at m <= 4096 and a
4-wave build above; the arms here force the 8-wave build at every m (the m <= 4096 configuration, 352x192, split 1,
above 4096). Arms, from make_variants.py, each checked bit-exact against the baseline:
  head          : the delivered 8-wave step (DMAs at the head, its sched_group_barrier list)       -- E14's unspread
  head_nosched  : DMAs at the head, the list replaced by the fences the spread arms use            -- their control
  spread1       : one DMA after every MFMA from the first (a tail DMA only some waves issue stays at the head)
  spread4       : one DMA after every 4 MFMAs
The E24 half (fused-MoE stage 1, SiTUv2 EP8) is not measured here: that kernel is not on this machine.
"""
import sys; sys.path.insert(0, "/exp")
import os
import kbcheck as kb

META = {"order": "gemm__mainloop__04_3_the_4_wave_whole_loop_one_inline_asm_r", "page": "gemm/mainloop.md",
        "statements": [215, 211]}
HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n6144_k7168/d0569f6d21f1ccad.json"
LABELS = {"head": "8-wave, all DMAs at the step head (delivered)",
          "head_nosched": "8-wave, all DMAs at the step head, fenced",
          "spread1": "8-wave, DMAs spread 1 per MFMA",
          "spread4": "8-wave, DMAs spread 1 per 4 MFMAs"}
PLACES = [893, 2732, 9397, 16384, 4096]


def run():
    points = []
    for m in PLACES:
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 6144, "k": 7168}, workloads=[{"m": m}]))
        case = task.cases[0]
        arms = {name: kb.load_dir(os.path.join(HERE, f"w8_{name}")) for name in LABELS}
        # bound: the delivered placement's own SNR against the baseline at this place (bit-exact at K 7168, 50.9 dB at
        # K 2048 where the baseline rounds differently); a variant only moves instructions, so it must match it
        ref = kb.accuracy(task, arms["head"].run, case)["out"]
        for name, mod in arms.items():
            acc = kb.accuracy(task, mod.run, case)["out"]
            assert acc["snr_db"] >= ref["snr_db"] - 0.01 and acc["max_abs_diff"] <= ref["max_abs_diff"], (name, acc, ref)
        runs = {name: mod.run for name, mod in arms.items()}
        control = m == 2732
        if control:
            runs["head_again"] = arms["head"].run
        times = kb.time_kernels(task, case, runs)
        bm, bn, split = (224, 192, 2) if m <= 960 else (352, 192, 1)
        place = {"op": "gemm", "n": 6144, "k": 7168, "m": m, "dtype": "bf16", "waves_per_simd": 2,
                 "tiles": -(-m // bm) * (6144 // bn) * split}
        original = m in (893, 2732, 9397, 16384)
        for name in ("spread1", "spread4"):
            # the statement: the head burst is fine at 2 waves/SIMD, spreading loses 0-4%: arm a = head faster or tie
            points.append(kb.point(place, times["head"], times[name], labels=(LABELS["head"], LABELS[name]),
                                   claim="a", original=original, line=215))
            points.append(kb.point(place, times["head_nosched"], times[name],
                                   labels=(LABELS["head_nosched"], LABELS[name]), claim="a", original=original,
                                   line=215))
        points.append(kb.point(place, times["head"], times["head_nosched"],
                               labels=(LABELS["head"], LABELS["head_nosched"]), claim=None, line=215))
        if control:
            points.append(kb.point(place, times["head"], times["head_again"],
                                   labels=(LABELS["head"], LABELS["head"] + " (again)"), control=True, line=215))
    return {"points": points, "finding": "the 8-wave head burst against DMAs spread over the MFMAs"}
