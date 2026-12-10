---
name: kernel-optimization-book
description: >
  A book on optimizing operators for AMD GPUs: what makes a kernel fast on gfx950 (MI350/MI355X), why, when it
  does not apply, and how to write it in FlyDSL, Triton/Gluon or
  HIP (the flydsl/, triton/ and hip/ folders: limits, errors, debugging, each language's own guides). Includes
  a dense-GEMM package (fp8, MXFP4, MXFP8, bf16/fp16, int8, small-M shapes included): dispatch rounds
  and split-K, main-loop pipelines, LDS/swizzle/DMA data paths, XCD tile order and scheduling hints,
  epilogues, autotuning, attribution, correctness gates and A/B measurement. Also a MoE package (fused MoE at
  any token count, and the expert grouped GEMM: tile-to-group mapping, order under token skew, sorted-token
  rows, transposed operands and K varying per group, in bf16, fp8, MXFP8 and MXFP4), an attention package,
  symptom pages, pitfalls and worked cases, trace capture and analysis,
  perf-regression bisection, the CDNA4 (gfx950) ISA reference guide with guides to looking things up in it,
  and gfx942 (MI300X) GEMM notes. Use when optimizing a kernel in any of these languages, or finding out why one
  is slow or wrong.
allowed-tools: Read Edit Bash Grep Glob Agent
gens: [gfx950, gfx942]
---

# Kernel optimization book

What makes a kernel fast on AMD GPUs, by op and by symptom. The op cards (`gemm/`, `moe/`, `attention/`) come from
FlyDSL kernels: their mechanisms carry to other languages, their numbers were measured on FlyDSL code unless a
sentence says otherwise (re-derive them: § Rules that hold everywhere). Kernel code is in the cases (`cases/`,
FlyDSL, Triton, Gluon and HIP kernels; whole kernels under `cases/sources/`): a page that needs code points to an
entry of a case's `## Code`, as `cases/<page>.md §<n>`. How to write it in a language is in that language's folder:
`flydsl/SKILL.md` (with the FlyDSL side of each op card in `flydsl/<op>.md`), `triton/SKILL.md`, `hip/SKILL.md`.

Paths below are relative to this folder, except those starting with `aiter/` or `csrc/`, relative to aiter's.
File and line citations are to ROCm/FlyDSL `v0.3.2`, AMD-AGI/Primus-Turbo `7615a5a2` (`ca1fdd67` in `moe/`) and
ROCm/aiter `dbd8bf5`. A task runs aiter 0.1.30: there, find a cited aiter name with grep, not by its line.

## Start with the task's numbers

Before a plan or a line of kernel code, ask the book about the task's own shapes:

    python analysis/advise.py <schema.json> [--times <times.json>]

Run it from this folder with absolute file paths. A copy of the book read with no checkout starts at § By task
instead: the op's index names the case page per shape, and `cases/sources/` holds its kernels.
The tool prints, for the op and workloads of the task's schema:

1. each workload's floor on this GPU and the term that sets it (bytes, compute, launches), from probe kernels on
   the timer the task is judged by (`analysis/roofline.py`); with `--times`, how near each workload is to it;
2. the case pages of the op and dtype nearest to these shapes, and the whole kernels each carries under
   `cases/sources/`: the run starts from those (§ The book over a run);
3. the sizes the task's own kernel (if any) stores under 1.05; the op's other delivered texts, each with the
   page that carries it or states its shape; which to race first at which sizes;
4. the comparisons measured near these shapes, each with its page.

- Spend the rounds on the sizes under 1.05, then on those farthest from their floor; a speedup over the baseline
  does not say what is left. The floor is the probes' time, not a bound (at small m real kernels read under it):
  stop on a workload only near what you measured at its shape, a kernel that only reads the call's bytes and
  aiter's own kernels of the op (part 3), on one ruler. An op without a floor gets the task's stored times.
- A decision measured near this shape: start from the winner among the arms raced, then confirm it with a paired
  reading at your shape. One not listed is open: build and time both; another shape's page decides nothing.
- A number marked *(field, E<n>)* whose evidence line ends in `check: checks/...` has a test case: it was
  measured again on a second GPU. A marked number without one was not: take it as a hypothesis, as is
  everything under a page's `## Unverified records`.

## The book over a run

**The first candidate is a kernel a case carries.** When part 2 lists whole kernels of the task's op
(`cases/sources/<page>/`), read its page's `## Counter-signals` (hazards too), then run the nearest before writing
your own: as it is where the page says sizes come from the call, else changed as it lists. A file marked the task's
own kernel is run once, for the ruler. Keep its language unless the task fixes another: a FlyDSL rewrite of a
delivered Gluon kernel timed slower (`cases/fp8_moe_gluon_dim3072.md`).

**While rounds still gain a lot:** read the cases `advise.py` lists (when a structure applies, why it is fast, what
lost), port the other kernels they describe and aiter's own (part 3), time them side by side; each round rereads
the page's `## Counter-signals` (its `KB:` line: § How to look things up).

**The largest structural change comes first, in either phase.** When the analysis or the plan names a structure
as the largest remaining gain, the next round builds it as its first and main step, not as a note. Its first build
is expected to lose to a tuned kernel: save it (last bullet), continue it in the next rounds, and route a workload
to it as soon as it wins there. The loop allows three rounds in a row without a new best before it changes mode.

**From the first round that gains under 3% over the best so far, for the rest of the run:** the book no longer
chooses the route. Design the structure from your own evidence (trace, final ISA, counters, each workload's floor).

- The structure the run started from is one candidate, not the default: what would one written from scratch do?
- A sentence saying a route lost or gained nothing was measured on another structure, shape or placement: it does
  not close the route here, nor does one lost comparison in an earlier round of this run. Build it and time it.
- A round that does not beat the best is reverted, its kernel files with it. Before it ends, save an unfinished
  structure's sources and a note (time per workload, the cost it still pays, the next step) under
  `forge_experiments/wip/<name>/`, which is not reverted; a later round reads that folder first.

## How to look things up

- Before opening a page, write down the diagnosis so far (the regime and the trace or counter that shows it), the
  plan, and the one question whose answer would change the plan. Then read one page and one section, not a folder,
  note what changed in the plan, and leave the round's lines as the loop asks: `KB: matched <page> §<n>` or
  `KB: no-match <question>`; while rounds gain a lot, write one as `KB: matched <case page> § Counter-signals — next:
  <size>, <what to try>`, from the page read that round. The no-match lines are what this skill is missing.
- Confirm a change by what its page says to check (final ISA, kernel descriptor, a counter), not by time alone.
- Every case is listed in [cases/INDEX.md](cases/INDEX.md), the traps by op in [pitfalls/INDEX.md](pitfalls/INDEX.md).

## By task

| Task | Read in this order |
|---|---|
| Write or optimize a dense or batched GEMM (fp8 / MXFP4 / MXFP8 / bf16), or bf16 → fp8 group quantization | `gemm/INDEX.md`: § Kernels to start from names the case page per dtype, N × K and M → the card it routes to |
| A GEMM with M ≤ 256 (as in decode or speculative verify); a GEMM on gfx942 (MI300X) | `gemm/small_m.md`; `gemm/gfx942.md` |
| A MoE layer at any token count (MXFP4 or fp8 experts, its router and expert top-k, routing sort, stage 1 / stage 2), or its expert GEMMs as a grouped GEMM | `moe/INDEX.md`: § Kernels to start from names the case page per expert dtype, layer and token count → the card § it routes the problem to; main loop and data path in `gemm/` |
| An attention kernel: many query rows per head, the dQ dK dV gradients, few query rows per head with split KV, MLA, sparse (top-k) attention and its indexer, the ops on its query (RoPE, norm, fp8 packing), weights and KV-cache metadata | `attention/INDEX.md`: § Kernels to start from names the case page per shape → the card it routes to |
| A layer or small op beside attention: attention residual, mHC (hyper-connection), Kimi Delta Attention (KDA), GatedDeltaNet, RMSNorm, a whole decoder layer in one call | `attention/INDEX.md` § Other layers and small ops: the case page is the start; GatedDeltaNet in Gluon also `triton/gdn.md`, a norm in HIP `hip/memory_bound.md` |
| Dump a kernel's IR and final ISA; read registers, LDS, spills, waits and hot-loop counts | `gemm/mainloop.md` §10 (FlyDSL's `FLYDSL_DUMP_IR=1`: `flydsl/gemm.md` § mainloop §10); `analysis/isa_diff.py` compares two dumps |
| Capture a kernel trace and find the hotspot, or find the commit behind a performance regression | `profile.md` |
| EP dispatch/combine against TP for a MoE layer at a few tokens per GPU, or a collective's time in a multi-GPU trace | `communication/INDEX.md` |
| What an instruction, encoding, counter, wait state or hardware limit really is | `hardware/gfx950/INDEX.md` → `hardware/gfx950/lookup.md`, `hardware/gfx950/matrix_core.md`, `hardware/gfx950/memory_and_sync.md`; gfx942 (MI300X): `hardware/gfx942/INDEX.md` |
| The language: its API, compile errors, debugging, its own guides, the case pages written in it | the language's folder: `flydsl/SKILL.md`, `triton/SKILL.md`, `hip/SKILL.md` |
| A Triton or Gluon kernel: authoring, debugging, tuning, numerics, Gluon layouts, MFMA and inline asm, its GEMM, MoE, attention and GatedDeltaNet kernels | `triton/SKILL.md` → the page its task table names |

## By symptom

| What the timings, trace or counters show | Read (then the symptom page, for what to rule out first) |
|---|---|
| Not yet known whether it is compute-, memory- or launch-bound | `gemm/attribution.md` §1–3 |
| Fewer workgroups than CUs, or a last dispatch round mostly empty | `gemm/grid_pricing.md` §1–2, §10; `patterns/low_cu_utilization.md` |
| M ≤ 256 on a row bound by launch, reduction and latency, not by reading B | `gemm/small_m.md` §2–3; `patterns/launch_floor_small_m.md` |
| Ops in a row, each its own launch; a call's time flat near one launch per kernel | `patterns/ops_in_one_launch.md` |
| LDS bank conflicts | `gemm/datapath.md` §3; `patterns/lds_bank_conflicts.md` |
| MFMAs wait on global loads; bytes / time near the measured stream bandwidth | `gemm/datapath.md` §5, §7; `patterns/memory_bound.md` |
| Spills, VGPR / AGPR pressure, one wave per SIMD | `gemm/mainloop.md` §4, §7, `gemm/grid_pricing.md` §4; `patterns/register_pressure.md` |
| The store costs more than expected | `gemm/epilogue.md` §2–3 |
| Memory-bound with a linear tile order: tiles that share a panel land on different XCDs | `gemm/schedule_and_locality.md` §2 |
| Stalls on `s_waitcnt` | `gemm/schedule_and_locality.md` §4, `hardware/gfx950/memory_and_sync.md` §1 |
| A fixed cost per tile: time not proportional to K | `gemm/attribution.md` §7, `gemm/grid_pricing.md` §6 |
| Clocks drop under load; slower than the instruction count says | `gemm/attribution.md` §4 |
| A gain that does not reproduce, or an A/B inside the noise | `gemm/measurement.md` §1, §4 |
| A kernel and its baseline of a few µs read about the same, near 4 µs | `pitfalls/profiled_timer_floor.md`; `gemm/small_m.md` §1 |
| Outputs that differ between runs | `gemm/correctness.md` §3, §8 |
| A change wins on some shapes and loses on others | `gemm/autotune.md` §1–2; `patterns/shape_divergence.md` |
| A delivered kernel under its baseline, or under 1.05, at some sizes | `patterns/delivered_kernel_under_bar.md` |

## Rules that hold everywhere

- **Structure before parameters.** Try fusion, pipelining and layout changes before knob tuning; tune last.
- **Reuse the mechanism, re-derive the number.** Constants in the cited kernels (tile and preload tables,
  wait counts, adoption margins, cache thresholds) were tuned on specific shapes.
- Numbers marked *(field)* are measured values: use them for direction and order of magnitude, not as targets.
- **Judge each size against the baseline**, never the mean over sizes.
- **A wait on another workgroup has a way out.** Not all workgroups are resident (a CU-limited stream, another
  kernel): bound the wait; on timeout the last to arrive takes the share (`attention/split_kv.md` §2); if none
  can, outwait the server's step timeout and fail.
- **Scratch holds nothing until this call writes it.** `torch.empty` is undefined bytes: zero or stamp a workspace
  in the call before any read; a counter kept across calls needs calls that never overlap and a launch tag: an
  aborted launch leaves it non-zero (`gemm/wait_free_fold.md` § Cost and risk).
- **A caller may capture the call into a CUDA graph.** Then launch code does not synchronize, read back to the host
  or time anything: choose the configuration from the shape, with a table raced offline (`gemm/autotune.md` §6).
