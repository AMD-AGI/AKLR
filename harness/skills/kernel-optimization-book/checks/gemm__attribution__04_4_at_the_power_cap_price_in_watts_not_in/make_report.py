"""Writes /shared/results/<order>.json from the texts below and the lines `kbcheck verdict` printed (verdict.txt)."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = "gemm__attribution__04_4_at_the_power_cap_price_in_watts_not_in"
CHECK = f"/shared/checks/{ORDER}/check_1.py"
vlines = open(os.path.join(HERE, "verdict.txt")).read().splitlines() if os.path.exists(os.path.join(HERE, "verdict.txt")) else []
def tested(pred):
    return [l for l in vlines if pred(l)]
NUM = ("sustained ruler, readings of run 1 (11 s blocks, 7 bins of 1 s, a b ... b a order), p3A bf16 GEMM N3072 K1024: "
       "m=16384 full/random 80.19 us/call 1856 MHz 1388 W 148.9k cycles; zero inputs 61.60 us 2388 MHz 1027 W 147.1k; "
       "no A/B DMA 64.57 us 2081 MHz 1400 W 134.4k; no waitcnt+barrier 79.68 us 1832 MHz 1391 W 146.0k; both removed 66.71 us 1974 MHz 1400 W 131.7k. "
       "m=2048 full/random 11.90 us 2060 MHz 1358 W 24.5k; zero 10.05 us 2389 MHz 966 W 24.0k; no DMA 9.92 us 2201 MHz 21.8k; "
       "no barrier 11.58 us 2000 MHz 23.2k; both 9.70 us 2165 MHz 21.0k. m=512 full/random 4.87 us 2352 MHz 1181 W; zero 4.75 us 2392 MHz 766 W.")
S = [
 dict(line=100, text="- **Build an all-removed arm and sample the clock under sustained load.** *(field, E12)* With every load, LDS read, barrier and scale operand removed, wall time fell 25.7%, but cycles fell only 11.2%: the clock rose from 1702 to 2034 MHz. The kernel was energy-bound, not issue-bound.",
      evidence=["E12"], verdict="holds",
      decision="whether a dense GEMM is energy-bound; how to price a removal",
      original_place="A6W4 forward GEMM at the linear1 training shape: the kernel is on no repository here (no A6W4 / training GEMM in /shared/kernels_index.tsv), so the original numbers cannot be read. The general relation (removing data movement from a GEMM at the power cap cuts wall about twice as much as cycles, because the clock rises) was measured on the bf16 FlyDSL GEMM p3A (N3072 K1024) with removal arms built beside the check.",
      scope="At m=16384 (1388 W, at the 1400 W cap) removing the A/B global->LDS DMA cut wall 19.5% but cycles only 9.7%, the clock 1856 -> 2081 MHz; at m=2048 (1358 W) wall -16.6%, cycles -10.9%, clock 2060 -> 2201 MHz. The same removal reads as 18.9% (m=16384) and 33% (m=2048) on kbcheck's single-call flushed ruler, so AKLR's ruler is also in the energy-bound regime for this kernel. Not tested below the cap (m <= 512) with removal arms.",
      proposed_text="Build an all-removed arm and sample the clock under sustained load. Measured on two bf16/A6W4 dense GEMMs at or near the 1400 W cap (A6W4 linear1: wall -25.7%, cycles -11.2%, 1702 -> 2034 MHz; bf16 N3072 K1024 m=2048..16384 without the A/B DMA: wall -17..-20%, cycles -10..-11%, clock +7..+12%): a removal saves about 1.5-2x as much wall as cycles there. Whether your kernel is in this regime is read from the clock and socket power under load (amdsmi current_gfxclks, current_socket_power): if the full kernel sits near 1400 W with the clock well below 2400 MHz, price changes in energy; if it runs near 2400 MHz, cycles convert one for one. Removal arms that leave LDS stale compute on garbage (NaN/1e26 here), whose switching energy is not that of real data: compare their clock to a zero-input arm of the full kernel.",
      notes="Arms: /shared/checks/<order>/p3A (A/B kernel p3A as delivered), p3A_nodma (dma() emits nothing), p3A_nobar (barrier() emits no s_waitcnt/s_barrier), p3A_nodma_nobar. LDS and scale operands were not removed (the kernel has no scales; LDS reads were kept). The sustained ruler is built in the check (CUDA graph of back-to-back calls, no flush, torch.cuda.Event per replay, amdsmi clock/power every 20 ms, first 4 s of each 11 s block dropped). " + NUM,
      pred=lambda l: "sustained" in l and ("no A/B DMA" in l or "no DMA, no" in l) and "power" not in l),
 dict(line=103, text="- **In an energy-bound kernel, the savings of separate instruction groups can add up.** *(field, E13)* Removing the A DMA, the B loads and the A LDS reads separately saved 8.09 + 5.50 + 6.16 = 19.75%; together, 20.98%.",
      evidence=["E13"], verdict="holds_in_scope",
      decision="whether to sum separate removal probes",
      original_place="A6W4 forward GEMM, linear1: not on this machine. Measured instead on p3A (bf16, N3072 K1024) with two groups: the A/B DMA and the K-loop s_waitcnt+s_barrier.",
      scope="Sustained ruler: at m=2048 the separate savings 16.6% + 2.7% = 19.3% against 18.5% together (adds up within 1 point); at m=16384 (at the cap) 19.5% + 0.6% = 20.1% against 16.8% together, and the both-removed arm is slower than the DMA-only arm (66.7 against 64.6 us) because its clock is lower (1974 against 2081 MHz) although its cycles are fewer (131.7k against 134.4k). On kbcheck's ruler at m=16384 the separate savings 15.9% + 0.2% are below the 17.4% together.",
      proposed_text="At the power cap, separate removals can add up (A6W4 linear1: 19.75% separately, 20.98% together) but need not: on a bf16 N3072 K1024 GEMM at 1390-1400 W, removing the barriers on top of the DMA removal cut cycles 2% further yet lost 3% of wall, because the clock fell 5%. A combined arm's wall is set by its energy, not by the sum of the parts' cycles: measure the combination, with its clock, before counting the sum.",
      notes="Additivity was measured with 2 groups, not 3 (the kernel has no separate A/B load phases that can be removed independently without editing the DMA schedule). " + NUM,
      pred=lambda l: ("no A/B DMA" in l or "no K-loop" in l or "no DMA, no" in l) and "what=" not in l and "arm=" not in l),
 dict(line=105, text="- **Rank candidates by what an instruction moves, not by how many you delete.** *(field, E14, E15)* Deleting 7.4% of the hot loop's instructions, all SALU and `s_nop`, gained 0%. A (256,384) tile that cut global bytes per MAC by 20% raised a six-shape score 5.4%, but it also cut LDS reads per MFMA and, on one shape, dispatch rounds; on two tile_m=128 shapes, whose bytes per MAC it also cut, it ran 9.6% and 14.7% slower.",
      evidence=["E14", "E15"], verdict="untestable_here",
      decision="which instructions to remove first; tile choice by bytes per MAC",
      original_place="The A6W4 forward GEMM and its six training shapes, its soffset addressing variant and its (256,384) tile are on no repository here; the score (training-time-weighted TF/s over six shapes) cannot be rebuilt.",
      scope="Not measured as stated. A related reading from check_1: on p3A, removing the K loop's s_waitcnt+s_barrier (instructions that move nothing) changed wall by 0.6% (m=16384) and 2.7% (m=2048) on the sustained ruler and was a tie on kbcheck's ruler at m=16384, while removing the A/B DMA (the instructions that move the bytes) saved 17-20%.",
      proposed_text="(unchanged; add) The SALU/s_nop deletion and the (256,384) tile were measured on one A6W4 training GEMM only. On a bf16 N3072 K1024 GEMM, removing the instructions that move bytes (A/B DMA) saved 17-20% wall at m=2048..16384, removing synchronization instructions (waitcnt+barrier) 0.6-2.7%: rank by bytes moved, then check the tile's other effects (LDS reads per MFMA, dispatch waves against 256 CUs) at each shape.",
      notes="The SALU/s_nop claim would need an addressing-mode variant of a delivered FlyDSL GEMM; not built in this order's time.",
      pred=lambda l: False),
 dict(line=109, text="- **Cycles convert to wall at a shape-dependent rate.** *(field, E16, E17)* On a grouped GEMM, 5.3% fewer cycles gave 2.2% wall on one shape (42%), and 7.1% fewer gave 1.4% on another (20%). Discount cycle-only gains accordingly.",
      evidence=["E16", "E17"], verdict="holds_in_scope",
      decision="how much wall a cycle saving buys",
      original_place="gpt-oss MXFP8 grouped GEMM (fwd down, dgrad gate_up): a training kernel not on this machine. Measured on p3A at m=512, 2048, 16384.",
      scope="The rate depends on shape and on the change: removing the barriers (cycles -1.9% at m=16384, -5.4% at m=2048) gave wall -0.6% and -2.7% (rate 0.3-0.5, the page's direction: the clock fell); removing the DMA (cycles -9.7%, -10.9%) gave wall -19.5%, -16.6% (rate 1.5-2: the clock rose); zero inputs (cycles within 2%) gave wall -23% (m=16384), -15.5% (m=2048), -2.5% (m=512).",
      proposed_text="Cycles convert to wall at a rate set by the change's energy and the shape's distance from the power cap, and the rate can be above or below 1. Measured: MXFP8 grouped GEMM 0.20-0.42 (the arm with fewer cycles clocked lower); bf16 N3072 K1024 GEMM at 1360-1400 W: 0.3-0.5 for removing barriers, 1.5-2 for removing the A/B DMA. Discount a cycle-only gain (a change that removes no data movement) when the kernel is near the cap; read wall and clock under sustained load before believing either a cycle count or a profiler's cycles.",
      notes=NUM,
      pred=lambda l: "what=cycles" in l),
 dict(line=112, text="- **Read the clock to classify a win.** If wall time and clock improved together, the change saved energy; if wall time moved and the clock did not, the change moved cycles at constant energy per cycle (stalls or work added or removed); below the power cap every change reads this way. A clock rise alone is not an energy saving: a slower arm can clock higher (`../attention/attribution.md` §8).",
      evidence=[], verdict="holds_in_scope",
      decision="classify a win as energy or cycles",
      original_place="Unmarked; checked with an arm whose only change is energy (the same kernel on zero inputs) on p3A.",
      scope="Classification holds at the cap: zero inputs (same instructions) raised the clock 1856 -> 2388 MHz at m=16384 and 2060 -> 2389 MHz at m=2048 with wall -23% / -15.5% and cycles within 2% (an energy saving, read correctly). The clause 'below the power cap every change reads this way' does not hold strictly: at m=512 the full kernel drew 1181 W (below the 1400 W cap) yet ran at 2352 MHz, and zero inputs raised it to 2392 MHz (wall -2.2%, ratio 1.0226 pooled over 3 runs, cycles -0.6%: a tie). The barrier-removal arm at m=16384 cut cycles 1.9% with the clock 1.3% lower and wall within 1%: a cycle saving at the cap returned as a lower clock.",
      proposed_text="Read the clock (and socket power) under sustained load to classify a win. If wall and clock improved together at about constant cycles, the change saved energy (bf16 N3072 K1024 GEMM, zero vs random inputs at 1360-1390 W: clock +16..+29%, wall -15..-23%, cycles within 2%). If cycles fell and the clock fell too, the kernel is at the cap and the saving was partly taken back (barrier removal at m=16384: cycles -1.9%, clock -1.3%, wall -0.6%). Below the cap the clock is near, not at, 2400 MHz and still moves a few percent with energy (m=512 at 1181 W: 2352 -> 2392 MHz). Note that AKLR's ruler itself sees energy: the same kernel on zero inputs reads 5.9% (m=512), 10.1% (m=2048), 16.7% (m=16384) faster there, so time arms on the same inputs.",
      notes="The m=512 clock movement (1.7-3.7%) is small; whether a current or thermal limit other than socket power sets it was not determined. " + NUM,
      pred=lambda l: "zero inputs" in l or "[control]" in l or ("arm=" in l and "GFX clock" in l)),
]
found = [
 "AKLR's ruler (kbcheck graph, flushed, single call) reads the same bf16 GEMM kernel (p3A, N3072 K1024) 5.9% (m=512), 10.1% (m=2048) and 16.7% (m=16384) faster on zero inputs than on AKLR's random timing inputs (pooled over 3 runs, all three runs agree; control 0.9995-1.0002): timings at the power cap depend on input bit patterns, so a kernel that is compared on other data than its rival is not compared.",
 "Under sustained load this card at 1400 W runs the bf16 N3072 K1024 GEMM at m=16384 at 1856 MHz, at m=2048 at 2060 MHz and at m=512 at 2352 MHz (amdsmi current_gfxclks mean of 8 XCDs); zero inputs bring all three to ~2390 MHz at 770-1030 W (check_1).",
 "amdsmi's python API (amdsmi_get_gpu_metrics_info: current_gfxclks per XCD, current_socket_power) samples in under 1 ms inside a check, which is enough to build a sustained clock ruler; the background pad holds the card at ~1390-1397 W / ~1750 MHz while idle.",
 "Removal arms that skip the global->LDS DMA compute on stale LDS: their output was 1e26 / NaN at m=16384 (57 against 25.5 mean |x| at m=2048), so their energy is not that of real data (check_1 notes).",
]
rep = {"order": ORDER, "page": "gemm/attribution.md", "section": "4. At the power cap, price in watts, not instructions",
       "statements": [], "found": found, "minutes": int(sys.argv[1]) if len(sys.argv) > 1 else 0}
for s in S:
    pred = s.pop("pred")
    s["tested"] = tested(pred) if s["line"] != 105 else []
    s["check"] = CHECK
    rep["statements"].append(s)
open(f"/shared/results/{ORDER}.json", "w").write(json.dumps(rep, indent=1) + "\n")
print("written", len(rep["statements"]))
