import json, sys
D = "/shared/checks/gemm__attribution__03_3_additive_probes_do_it_twice_read_the_m"
v1 = [l.rstrip() for l in open(f"{D}/verdict1.txt")] if len(sys.argv) < 2 else []
v2 = [l.rstrip() for l in open(f"{D}/verdict2.txt")]
sel = lambda lines, *keys: [l for l in lines if any(k in l for k in keys)]
c2_87 = [l for l in v2 if "fold twice" in l or "placement=" in l or "[control]" in l]
c2_90 = [l for l in v2 if "fold removed" in l or "what=" in l or "[control]" in l]
O = "gemm__attribution__03_3_additive_probes_do_it_twice_read_the_m"
rep = {"order": O, "page": "gemm/attribution.md", "section": "3. Additive probes: do it twice, read the margin",
 "statements": [
  {"line": 82, "text": "When a part cannot be removed safely, run it one extra time and fold the result back exactly.",
   "evidence": [], "verdict": "not_a_measurement",
   "decision": "how to price a part that cannot be removed",
   "original_place": "no evidence cited; a method instruction. Settled by check_2 (lines 87/90): on the delivered bf16 GEMM n1024 k7168 the second cross-wave fold with exact fold-back (s1+s2)*0.5 passed the accuracy gate at the base's own SNR (47.5-49.0 dB vs 47.5-49.0 dB) and gave a margin of +0.084..0.122 us (+1.1..1.8%), same sign in all 3 runs at all 4 m.",
   "tested": c2_87[:3],
   "scope": "The method works as described (exact, gate-passing, readable margin) on the GEMM fold; what the margin means is limited by line 90.",
   "proposed_text": "When a part cannot be removed safely, run it one extra time (own scratch, after the original) and fold the result back exactly (e.g. (s1+s2)*0.5 in fp32); the margin prices one more copy of the part, which on the bf16 GEMM fold was 0.6-0.9x of what removing it saved (see line 90).",
   "check": f"/shared/checks/{O}/check_2.py", "notes": "Instruction, no relation to decide; check_2 shows the probe kind it prescribes is buildable and exact."},
  {"line": 87, "text": "- Make the probe a compile-time parameter that appears in the kernel name, and time it against the base in the same process. *(field, E8, E9)* On an attention kernel, cross-process spread reached 12.9%, which hides a 1–4% margin.",
   "evidence": ["E8", "E9"], "verdict": "holds_in_scope",
   "decision": "same-process A/B for small probe margins",
   "original_place": "untestable here: GLM-5.2 sparse-MLA decode producer of an aiter fork (E8/E9) is not on this machine. Measured instead on the delivered bf16 GEMM n1024 k7168 (skw path) with a compile-time probe in the kernel name (skw_kernel_p2): a second cross-wave fold rendezvous.",
   "tested": c2_87,
   "scope": "The method holds: the paired same-process margin is +1.07..1.80% with tight bounds (e.g. m=128 1.0107, 1.0102-1.0112) and the same sign in every run, while control reads 0.999-1.000. But the spread the statement warns of does not occur on this GEMM: the base's absolute median across 3 processes and 2 placements (0 / 4 GiB filler) spread 0.86% at m=4 (4.984-5.027 us) and <=0.3% at m 16-128 (e.g. m=128 11.415-11.444 us), smaller than the margin. The 12.9% spread is a property of gather-bound attention (pool placement), not of probes in general.",
   "proposed_text": "Time an additive probe against the base in the same process, paired by round, with the probe a compile-time parameter in the kernel name. How much an unpaired (cross-process) comparison would hide depends on the kernel: on a gather-bound sparse-MLA decode one configuration spread 12.9% across processes (E8); on a dense bf16 GEMM n1024 k7168 (m 4-128, 5-11 us) the spread across 3 processes and 2 placements was <=0.9% and a 1.1-1.8% fold margin was visible either way. Margins under ~2% stay below the cross-GPU tie floor even when paired: report them as 'same sign in every run', not as a gain, and read the kernel's own cross-process spread (base alone, 3 processes, fillers 0/4 GiB) before trusting an unpaired one.",
   "check": f"/shared/checks/{O}/check_2.py",
   "notes": "Arms built by make/make_variants.py from the delivered source (fold_base, fold_x2, fold_none folders). kb.point names every margin a tie (<2% rule) though each run agrees in sign; the DISAGREES lines are that tie, not a reversal."},
  {"line": 90, "text": "- **The margin prices a second copy, not the saving from removing the first.** *(field, E9, E10)* On an attention kernel, a rendezvous that cost +1–4% as an extra copy was *slower* to remove (+1.2–5.9%), because its reads were covering another read's latency.",
   "evidence": ["E9", "E10"], "verdict": "holds_in_scope",
   "decision": "reading a probe margin as a removal saving",
   "original_place": "untestable here: sparse_mla_decode.py of aiter fork commit 4e80e6619 (E10) is not on this machine. Measured on the delivered bf16 GEMM n1024 k7168 cross-wave fold: second copy vs removal (illegal arm: no store, barrier or partner reads; wrong output by design, SNR ~1.2 dB, timing bound only).",
   "tested": c2_90,
   "scope": "Margin and removal saving differ at every m, in the direction opposite to the example: removing the fold saved MORE than the second copy cost (m=4: margin 0.084 us / 1.6% vs saving 0.150 us / 3.1%; m=16: 0.096 vs 0.135 us; m=64: 0.116 vs 0.136; m=128: 0.122 vs 0.141 us). Removal is a real win at m 4, 16 (>2%, all runs) and a tie at m 64, 128. So the bolded relation holds; 'slower to remove' is specific to the attention kernel, where the part hid another read's latency.",
   "proposed_text": "The margin of an additive probe prices one more copy of a part, not what removing the first copy saves, and the two can differ in either direction. On a sparse-MLA decode producer a rendezvous costing +1-4% as a second copy was 1.2-5.9% slower to remove (its reads covered another read's latency); on the bf16 GEMM n1024 k7168 cross-wave fold (m 4-128) the second copy cost 0.08-0.12 us while removing the fold saved 0.135-0.15 us (1.15-1.8x the margin). Use the margin to rank parts by cost; to decide a removal, build the removal (an illegal arm bounds it) and measure it.",
   "check": f"/shared/checks/{O}/check_2.py",
   "notes": "The removal arm here is the page's 'illegal' probe (removes stores, barrier and reads), not a functional restructuring like E10's deferred fold; it bounds the saving from above."},
  {"line": 93, "text": "- The same trick prices a whole launch. *(field, E11)* `rocprofv3 --kernel-trace` start→end overstated a small kernel of a grouped GEMM 2–3.2× against its marginal cost in the stream.",
   "evidence": ["E11"], "verdict": "holds_in_scope",
   "decision": "pricing a small extra launch; trace vs stream time",
   "original_place": "untestable here: gpt-oss MXFP4 grouped MoE MLP (fc2_fwd tail kernel, fc1_dgrad kern_0) is a training kernel not on this machine. The relation is general and was measured on kernels here: the kbcheck/AKLR ruler is itself a rocprofiler-sdk kernel trace (start->end summed per call); the stream ruler was built in the check (2 of 3 runs merged when the report was written, the third still running; event wall of a CUDA-graph replay of R x [flush, fn x k], slope over k=1..5).",
   "tested": v1,
   "scope": "Holds for kernels of a few us: trace start->end of one call over the stream marginal = 3.1x (4 KiB fill, 1.4 us marginal) and 1.6x (bf16 GEMM m=1, 2.8 us marginal), inside E11's 2-3.2x for the fill. It fades with kernel length: 1.43x at m=128 (8 us marginal, cold single call vs warm repeats) and 1.05x at 58 us (aiter GEMM m=4096). On the like-for-like warm slope (same probe, both rulers) the trace overstates 2.3-2.9x for the fill and 1.5x for the m=1 GEMM, but reads 0.96x at 8 us and 0.99x at 58 us: the crossover is between ~3 and ~8 us of kernel time.",
   "proposed_text": "An additive launch probe (the kernel launched 1 and 5 times back to back in a CUDA graph, wall slope over the count) prices what a launch adds to the stream. A trace's start->end (rocprofv3 --kernel-trace, and AKLR's kbcheck ruler, which sums the same) overstates that cost by a near-constant ~1.5-3 us per launch: 2.3-3.2x for kernels with a 1-2 us marginal, ~1.5x at ~3 us, and no overstatement (0.96-1.0x on the same probe) from ~8 us up. Measured on a 4 KiB fill and bf16 GEMM n1024 k7168 m 1-4096 (MI355X) and on a grouped MoE's tail kernels (E11). For a kernel under ~8 us, or when deciding whether to add or merge a launch, read its marginal cost with the probe rather than from a trace.",
   "check": f"/shared/checks/{O}/check_1.py",
   "notes": "Stream ruler = torch.cuda.Event around a graph replay inside kb.quiet() under the card lock (the only non-kbcheck timing, as the statement is about another ruler). The stream marginal of the m=1 GEMM read 1.7 us in one process and 2.8-2.9 us in others: the stream ruler is itself less repeatable than the trace one."}],
 "found": [
  "AKLR's ruler (kbcheck) counts about 3 us per kernel launch that the stream does not pay: a 4 KiB torch fill reads 4.5 us on the trace ruler against a 1.4-1.9 us marginal in the stream; every extra launch of a multi-launch design is overcharged by roughly 2.5-3 us on this ruler for tiny kernels (check_1).",
  "The cross-wave fold (LDS store, barrier, partner reads) of the delivered bf16 GEMM n1024 k7168 costs 0.135-0.15 us per call at m 4-128 (3.1% at m=4, 1.25% at m=128), measured by removal (check_2).",
  "On the dense bf16 GEMM n1024 k7168 (m 4-128) a kernel's absolute time moves <=0.9% across processes and 0/4 GiB filler placements, against 4-12.9% for gather-bound attention (check_2)."],
 "minutes": 63}
json.dump(rep, open(f"/shared/results/{O}.json", "w"), indent=1)
print("ok")
