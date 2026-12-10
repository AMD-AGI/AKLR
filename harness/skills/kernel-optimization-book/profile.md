---
title: "Profiling a kernel: capture and read a trace, find a regression's commit"
kind: method
ops: [gemm, moe, attention]
gens: [gfx950, gfx942]
flydsl: 0.3.2
---

# Profiling a kernel

FlyDSL's own skills at v0.3.2 are linked, not copied; each section gives what differs on gfx950 or what this book
adds. Paths are relative to this folder.

## Route here when

- You need a kernel trace or its stall hotspots: § capture-kernel-trace, then § kernel-trace-analysis and § Scripts.
- You need the L2 / HBM counters of a kernel: § kernel-trace-analysis.
- A kernel got slower between two commits: § bisect-perf-regression.
- The trace is from gfx942 (MI300X): § gfx942 (MI300X).

## capture-kernel-trace

FlyDSL's guide: https://raw.githubusercontent.com/ROCm/FlyDSL/v0.3.2/.claude/skills/capture-kernel-trace/SKILL.md (ATT
trace with rocprofv3, and PMC cache and HBM counters as a separate run). What this book adds:

- **§Error Handling**: `Option 'spirv-expand-step' registered more than once!`, then `caught signal 6` and a hang that
  outlived SIGTERM: `import torch` alone triggered it under rocprofv3 1.3.5, with `--kernel-trace` and with `--pmc`
  *(field, E1)*. Where that `import torch` under `timeout -s KILL` aborts, time kernels with `torch.profiler`.

## kernel-trace-analysis

FlyDSL's guide: https://raw.githubusercontent.com/ROCm/FlyDSL/v0.3.2/.claude/skills/kernel-trace-analysis/SKILL.md (ranked
stall hotspots mapped to source lines, the PMC L2 / HBM decision tree, MFMA latency tables; scripts: § Scripts). On
gfx950 with FlyDSL v0.3.2:

- **§Register pressure check**: rocprofv3's `VGPR_Count` is wrong above 128 architectural VGPRs and `Accum_VGPR_Count`
  read 0 on an earlier version and the rest of the allocation on 1.3.5 (`gemm/attribution.md` §9); the analyzer guards
  them only with the highest register the trace touches (`analysis/hotspot_analyzer.py:343-354`). Read `.amdhsa_accum_offset` and `.amdhsa_next_free_vgpr` from the dumped ISA
  (`FLYDSL_DUMP_IR=1`, `NN_final_isa.s`) and recompute occupancy; the same fixes the §Error Handling row "PMC
  `accum_vgpr=0` but kernel uses MFMA". `maxnreg` does not cap registers in v0.3.2, and a cap set through `amdgpu-num-vgpr` spills
  (`flydsl/language/limits.md`).
- **§L2 / HBM efficiency analysis**: a 32B fraction ≈ 0% means full-size requests, not full cache lines (128 B on
  gfx950: `gemm/datapath.md` §6). Judge bandwidth against a stream measured on the same machine with the same
  read/write ratio, not the HBM peak (`gemm/measurement.md` §7).

## bisect-perf-regression

FlyDSL's guide: https://raw.githubusercontent.com/ROCm/FlyDSL/v0.3.2/.claude/skills/bisect-perf-regression/SKILL.md: given
a benchmark command that prints the metric, it bisects a commit range with git. This book adds nothing.

## Scripts

`analysis/hotspot_analyzer.py` and `analysis/pmc_l2_analyzer.py` are copies of FlyDSL's kernel-trace-analysis
`scripts/`; run them from this folder with the same arguments:

```bash
python analysis/hotspot_analyzer.py <dispatch_dir> --topk 15 --mode both
python analysis/hotspot_analyzer.py <dispatch_dir> --topk 5 --mode src --detail --context 4
python analysis/pmc_l2_analyzer.py <l2_counters.csv> <ea_counters.csv> --kernel <kernel> --ideal-gb <GB> --ea-channels 2
```

`hotspot_analyzer.py` takes every trace to be gfx950 (160 KB LDS per CU), where FlyDSL's copy detects the
architecture; otherwise the copies differ only in formatting. Read `pmc_l2_analyzer.py`'s "~0% = full 64B lines" as
full-size requests (§ kernel-trace-analysis).

## gfx942 (MI300X)

FlyDSL's skills cover gfx942 (CDNA3) next to gfx950; this book has not re-measured them there.

- gfx942's occupancy inputs (64 KB LDS, 512-byte LDS blocks by CDNA3 §3.6.5, not 256), a PA decode register example: kernel-trace-analysis
  §Register pressure check. The PA decode L2 / HBM worked example: §L2 / HBM efficiency analysis. fp8 MFMA latencies:
  §MFMA latency reference.
- One hardware pass per PMC job (multi-pass collection hung gfx942): capture-kernel-trace §PMC Mode.

**Analyze a gfx942 trace with FlyDSL's `scripts/hotspot_analyzer.py`** (`curl -sSfL
https://raw.githubusercontent.com/ROCm/FlyDSL/v0.3.2/.claude/skills/kernel-trace-analysis/scripts/hotspot_analyzer.py
-o hotspot_analyzer.py`), which reports a trace without gfx950-only MFMAs as `gfx942 (CDNA3)` with 64 KB of LDS
(`scripts/hotspot_analyzer.py:355-356`, `:422`); ours labels every trace gfx950.

## Evidence

- E1 [2026-11, gfx950 (MI355X), rocprofv3 1.3.5 (ROCm 10.0.0), torch 2.11.0+rocm10.0.0, N=3 per rocprofv3 and mode] `python -c "import torch"` under the venv's and `/opt/rocm`'s rocprofv3, with `--kernel-trace` and with `--pmc SQ_WAVES`: `Option 'spirv-expand-step' registered more than once!`, `caught signal 6`, then a hang still alive 4 s after SIGTERM, 3 of 3 each
