"""gemm/mainloop.md § 3, "The 4-wave whole loop", the emit-order table (E13), at one wave per SIMD:

  205 "(field, E13) In one 4-wave whole loop built this way, on a grouped fp8 GEMM (its weight-gradient pass), the
       emit order was a sharp local optimum. Every perturbation lost:"
  210 "| Refill two MFMAs later (to avoid a read-after-write) | -0.9 pp |"
  211 "| All G2S fills at the head of the phase | -15% (a run of `buffer_load ... lds` stalls the MFMA stream) |"
  212 "| Spread fills by instruction count instead of by MFMA slot | -8% |"

E13's kernel (Turbo's kernel_grouped_tn_wgrad_4wave) is not on this machine. The relation is measured on the delivered
4-wave bf16 GEMM N6144 K7168 (d0569f6d21f1ccad, _build4: 2x2 waves, accumulators in AGPRs, two LDS stages, the G2S
DMAs of a step spread evenly over the MFMA slots of its second half, fragment re-reads every 2 MFMAs). It is not one
inline-asm region: its K loop is an scf.for whose body is fenced with sched_barrier, so the emit order is kept.
Arms, all built by make_variants.py from the delivered source (each checked bit-exact against the baseline):
  slot   : the delivered placement (DMA q after MFMA q*total/nd)                       -- the reference
  head   : every G2S DMA of the phase right after its barrier (a burst of 15 buffer_load ... lds)
  icount : DMAs spaced evenly over the instruction stream (MFMAs + ds_reads), not over the MFMA slots
  late2  : the fragment re-reads two MFMAs later than delivered
Places (check_3): the same four arms with the 4-wave build forced below its delivered range (the _f4 folders):
m 1024 and 2048 at K 7168, 120 and 240 tiles of 224x256 against 256 CUs, so fewer tiles than CUs (one round, some
CUs idle) where check_1's places all have 456 tiles or more.
"""
import sys; sys.path.insert(0, "/exp")
import os
import kbcheck as kb

META = {"order": "gemm__mainloop__04_3_the_4_wave_whole_loop_one_inline_asm_r", "page": "gemm/mainloop.md",
        "statements": [205, 210, 211, 212]}
HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n6144_k7168/d0569f6d21f1ccad.json"
LABELS = {"slot": "4-wave, DMAs spread by MFMA slot (delivered)",
          "head": "4-wave, all DMAs at the phase head",
          "icount": "4-wave, DMAs spread by instruction count",
          "late2": "4-wave, fragment re-reads 2 MFMAs later"}
LINES = {"head": 211, "icount": 212, "late2": 210}
PLACES = [(7168, 1024), (7168, 2048)]


def run():
    points = []
    for k, m in PLACES:
        suffix = "" if k == 7168 else f"_k{k}"
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 6144, "k": k}, workloads=[{"m": m}]))
        case = task.cases[0]
        arms = {name: kb.load_dir(os.path.join(HERE, f"w4_{name}_f4")) for name in LABELS}
        # bound: the delivered placement's own SNR against the baseline at this place (bit-exact at K 7168, 50.9 dB at
        # K 2048 where the baseline rounds differently); a variant only moves instructions, so it must match it
        ref = kb.accuracy(task, arms["slot"].run, case)["out"]
        for name, mod in arms.items():
            acc = kb.accuracy(task, mod.run, case)["out"]
            assert acc["snr_db"] >= ref["snr_db"] - 0.01 and acc["max_abs_diff"] <= ref["max_abs_diff"], (name, acc, ref)
        runs = {name: mod.run for name, mod in arms.items()}
        control = m == 2048
        if control:
            runs["slot_again"] = arms["slot"].run
        times = kb.time_kernels(task, case, runs)
        tiles = -(-m // (224 if m <= 12288 else 256)) * (6144 // (256))
        place = {"op": "gemm", "n": 6144, "k": k, "m": m, "dtype": "bf16", "waves_per_simd": 1, "tiles": tiles}
        for name, line in LINES.items():
            # the statement: the delivered (slot) order beats every perturbation: arm a = slot faster
            points.append(kb.point(place, times["slot"], times[name], labels=(LABELS["slot"], LABELS[name]),
                                   claim="a", original=False, line=line))
        if control:
            points.append(kb.point(place, times["slot"], times["slot_again"],
                                   labels=(LABELS["slot"], LABELS["slot"] + " (again)"), control=True, line=211))
    points = [p for p in points if p]
    return {"points": points, "finding": "the delivered 4-wave placement against three emit-order perturbations"}
