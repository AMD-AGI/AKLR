---
title: CDNA5 (gfx1250, MI455X) — the machine from AMD's CDNA 5 white paper, its sizes and peak rates, and what changed from CDNA4
kind: topic
ops: [any]
dtypes: [any]
regimes: [any]
gens: [gfx1250, gfx950]
flydsl: 0.3.2
basis: source-semantics
sources:
  - https://www.amd.com/content/dam/amd/en/documents/products/technologies/cdna/amd-cdna5-whitepaper.pdf (AMD CDNA 5 architecture white paper, 24 pages; its PDF is dated 22 July 2026, its text's calculations June 2026)
  - https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna5-instruction-set-architecture.pdf (CDNA5 ISA reference guide, 27-July-2026)
  - ROCm/TheRock@fc68693a10796fb8709664bff12932b028955c48:SUPPORTED_GPUS.md:47 (CDNA5 is LLVM target gfx1250)
---

# The CDNA5 machine (MI455X)

> What AMD's CDNA 5 white paper says about the MI455X, with the ISA guide where both speak, for bounding or porting
> a kernel. **WP p.N** is the white paper's page N; **chNN §** is a chapter of the ISA guide in `cdna5/`; *estimated*
> numbers are arithmetic on cited ones, the arithmetic given. The white paper names products and the ISA guide names
> neither products nor gfx targets: the MI455X is "based on the AMD CDNA 5 architecture" (WP p.2), and ROCm lists
> CDNA5's LLVM target as gfx1250 (`ROCm/TheRock@fc68693a:SUPPORTED_GPUS.md:47`).

## Route here when
- You need the size of a WGP, its register files, LDS or caches, or the chip's L2 and HBM, to plan a tile or a
  number of resident waves.
- You need a peak rate or a bytes-to-flops ridge point to tell a compute-bound kernel from a memory-bound one.
- You are porting a CDNA4 (gfx950) kernel and want the list of what the machine changed before opening the ISA.
- Not here: instruction details → `lookup.md`; WMMA → `matrix_core.md`; counters, barriers, async loads and the
  Tensor Data Mover → `memory_and_sync.md`.

## 1. Compute hierarchy

| Level | CDNA5 (MI455X) | Source |
|---|---|---|
| Chip | 8 XCDs (accelerator complex dies), 2 FCDs (fabric and cache dies, each with half the L2), 2 IODs, 12 HBM4 stacks | WP p.6, p.10, p.14, Fig. 3, Fig. 8 |
| XCD | 2 shader engines (SE) of 16 WGPs: 32 active WGPs | WP p.6, Fig. 3 |
| Chip total | 256 active WGPs | WP p.6, p.21 |
| WGP (work-group processor) | 4 SIMD32 and 4 scalar units sharing a constant cache; two CUs of 2 SIMD32 that share one path to memory | WP p.6; ch01 §1.1 p.12–14 Table 2 |
| SIMD32 | one wave32 instruction started a clock ("a new 32-thread operation can be started in each clock period") | WP p.6 |
| Waves | wave32 only ("this device supports only wave32"); up to 64 resident waves a WGP | ch01; WP p.10 |
| Work-groups | up to 32 a WGP, up to 1024 work-items each; a single-wave work-group does not count against the 32 | ch02 §2.2 p.18–19 |
| Clusters | up to 16 work-groups on one SE, each on its own WGP; cluster barriers and multicast loads | ch02 §2.3 p.19–20 |
| Clock | 2,400 MHz peak engine clock | WP p.21 |

A WGP takes a CDNA4 CU's place one for one: "The 32 Active Compute Units per XCD of the AMD Instinct MI355X GPU have
been replaced by an equal number of Work Group Processors" (WP p.6).

## 2. Storage on a WGP

| Store | Size | Source |
|---|---|---|
| VGPR file | 128 KB a SIMD (4 × 128 KB a WGP); 1 to 1,024 VGPRs a thread (256 on MI355X), allocated 16 at a time; VGPRs 256–1023 through `S_SET_VGPR_MSB` | WP p.10; Fig. 7, WP p.11; ch03 §3.3.2.1 p.25, §3.3.2.3 p.26–27 |
| SGPRs | 128 a wave, 8 KB a SIMD, 32 KB a WGP (white paper); 106 user SGPRs + VCC + 16 trap temporaries (ISA) | WP p.10; ch03 §3.3.1.1 p.23–24 |
| LDS + vector cache | one 384 KB SRAM a WGP: 320 KB LDS and 64 KB vector (WGP$) cache; 96 MB a chip, "twice that of the previous generation"; banks and allocation: `memory_and_sync.md` §3 | WP p.10; Fig. 7, WP p.11; ch11 §11.1 p.157–158 |
| Constant cache | 16 KB a WGP | WP p.10 |
| Instruction cache | 64 KB a WGP | WP p.10 |
| Tensor Data Mover (TDM) | its own DMA unit, tensors up to 5 dimensions, descriptors from SGPRs, multicast loads | WP p.10; ch10 §10.11 p.148–156 |

*Estimated* occupancy from these numbers: 128 KB / (32 lanes × 4 bytes) = 1,024 VGPRs a lane on a SIMD, and 64 waves a
WGP / 4 SIMDs = 16 waves a SIMD, so all 16 fit only at 64 VGPRs or fewer a wave; a wave of 128 VGPRs leaves room for 8 a
SIMD, one of 512 for 2, one of 1,024 has its SIMD alone. This assumes the VGPR file is the binding limit (the LDS, the
work-group count and the 64 named barriers a WGP are the others), and that allocation granularity (16 VGPRs) adds
nothing.

The register file is reorganized for wave32 "while preserving the overall register file capacity" (WP p.10): what grew
is the per-thread address range, not the file. With the VGPRs binding, a kernel that moves from 256 to 512 VGPRs a
thread halves its resident waves, 4 to 2 a SIMD (*estimated*, as above).

## 3. Caches and memory

| Level | CDNA5 (MI455X) | Source |
|---|---|---|
| L2 | 192 MB: 96 blocks of 1 MB on each of the 2 FCDs; 27 TB/s an FCD, 54 TB/s a chip. Fig. 3 draws each FCD's 96 MB as one "GPU L2" under 4 of the 8 XCDs; the text does not say whether an XCD reaches the other FCD's half, or how addresses map to the halves | WP p.10, Fig. 3, Fig. 7 |
| HBM4 | 432 GB, 12 stacks of 2,048 bits, 23.3 TB/s peak | WP p.9, p.22 |
| Multicast | one memory read returned to several WGPs of a cluster | WP p.10; ch10 §10.7 p.143–144 |
| Partitions | 1, 2, 4 or 8 a GPU (SPX, DPX, QPX, CPX), each 1–8 XCDs with an equal share of HBM: CPX is 1 XCD and 54 GB | WP p.8, Fig. 5 |

The ISA's cache scopes are WGP, SE, DEV and SYS (`memory_and_sync.md` §5); Fig. 7 (WP p.11) draws an SE sharing
domain but no per-SE cache, while the guide calls scope 1 "coherent among all clients (threads) sharing a SE-cache"
(ch04 §4.1.1 p.44–46).

## 4. Peak rates and ridge points

Peak theoretical rates of one GPU (WP p.21): MXFP4 40.26 PF; MXFP6 20.13 PF; MXFP8 and FP8 20.13 PF; matrix FP16
and BF16 5.03 PF; vector FP16 315 TF; matrix and vector FP32 315 TF. Against MI355X, up to 4× on MXFP4 and MXFP8
and up to 2× on the other tensor and vector types, per clock (WP p.4, p.7).

*Estimated* per clock, dividing by 256 WGPs × 2.4 GHz, and per SIMD assuming the peak splits evenly over 4 SIMDs:

| Type | Flops a clock, a WGP | a SIMD | Flops per HBM byte (÷ 23.3 TB/s) | per L2 byte (÷ 54 TB/s) |
|---|---:|---:|---:|---:|
| MXFP4 | 65,527 (≈ 2^16) | 16,382 | 1,728 | 746 |
| MXFP6, MXFP8, FP8 | 32,764 | 8,191 | 864 | 373 |
| FP16, BF16 (matrix) | 8,187 | 2,047 | 216 | 93 |
| FP32 (matrix or vector) | 513 | 128 | 13.5 | 5.8 |

At these rates one `V_WMMA_F32_16X16X128_FP8_FP8` (2 × 16 × 16 × 128 = 65,536 flops) would occupy a SIMD's matrix
unit about 8 clocks, `V_WMMA_F32_16X16X32_F16` (16,384 flops) about 8, and `V_WMMA_SCALE_F32_32X16X128_F4`
(131,072 flops) about 8 — *estimated* from the peaks, not the instructions' own cycle counts. The ISA guide points
to AMD's matrix instruction calculator for those (ch07 §7.12 p.103–116) and gives one example of "a 16-cycle WMMA"
(ch05 §5.7.2.1 p.65).

## 5. What changed from CDNA4 (gfx950), for a port

| Area | CDNA4 (gfx950) | CDNA5 (gfx1250) | Where |
|---|---|---|---|
| Wave | wave64 | wave32 only ("the Wave64 implementation has been replaced by a Wave32 solution"); a wave32 uses bits 31:0 of the 64-bit EXEC and VCC and "may not use VCC_HI or EXEC_HI" | WP p.6; ch03 §3.2.2 p.23, §3.4.7 p.33 |
| Mnemonics | `GLOBAL_LOAD_DWORDX4`, `BUFFER_LOAD_DWORD`, `DS_READ_B128`, `DS_WRITE_B128`, `S_LOAD_DWORDX4` | `GLOBAL_LOAD_B128`, `BUFFER_LOAD_B32`, `DS_LOAD_B128`, `DS_STORE_B128`, `S_LOAD_B128`: sizes in bits | CDNA4 ch12, CDNA5 ch15 |
| Matrix | MFMA (VOP3P-MAI), AGPRs | WMMA, SWMMAC and block-scaled WMMA; no AGPRs anywhere in the guide | `matrix_core.md` |
| VGPRs a thread | 256 | 1,024, through VGPR-MSB mode bits | ch03 §3.3.2.3 p.26–27 |
| Waits | `s_waitcnt` vmcnt and lgkmcnt (expcnt unused) | one counter a kind: LOADcnt, STOREcnt, DScnt, KMcnt, ASYNCcnt, TENSORcnt, XCNT | `memory_and_sync.md` §1 |
| Barriers | `s_barrier` | signal and wait split; named, cluster and LDS barriers | `memory_and_sync.md` §4 |
| Global → LDS | buffer and global loads with LDS destination | async loads and stores, the Tensor Data Mover, multicast cluster loads | `memory_and_sync.md` §2–3 |
| LDS | 160 KB | 320 KB LDS + 64 KB WGP$ in one 384 KB SRAM | §2 |
| L2 and below | 4 MB a XCD, its own (32 MB); a 256 MiB MALL | 96 MB an FCD, drawn under 4 XCDs (192 MB); no MALL named | §3 |
| HBM | 288 GB HBM3E, 8 TB/s | 432 GB HBM4, 23.3 TB/s | WP p.9 |
| MX block scale | block of 32, E8M0 | block of 16 or 32; E8M0, and for FP4 also E5M3 or E4M3 (the white paper's "fractional scale") | ch07 §7.12.6 p.112–116; WP p.7 |
| Transcendentals | 1× | twice the CDNA4 rate; new `V_TANH_F32/F16/BF16` | WP p.7; ch15 |
| BF16 vector | the white paper lists it as new | native: `V_PK_ADD_BF16`, `V_PK_FMA_BF16`, `V_PK_MUL_BF16`, … | WP p.7; ch15 |

The CDNA4 column is from `../gfx950/cdna4/` (ch03 Table 2: LDS 160 KB; ch04 §4.4: EXP_CNT unused; ch07 §7.2: block size
32, E8M0 scales), its L2 and MALL from `../../attention/grid_dispatch.md`, its HBM from WP p.9. The front-end command
processor also starts kernels sooner after the previous one ("reducing kernel startup delays and delays between
kernels", WP p.8; no number given). VOPD/VOPD3 dual-issue two VALU operations a wave (ch07 §7.8 p.95–97).

## 6. Off the chip

36 UALoE links in the package, each two 200 Gb/s Ethernet lanes, 400 Gb/s a direction: 3.6 TB/s bidirectional a GPU
(MI355X: 7 Infinity Fabric links of 153 GB/s, 1.07 TB/s) (WP p.4, p.12). A 16-lane Infinity Fabric link to the host
CPU, 256 GB/s bidirectional, cache-coherent (WP p.14). Up to three 800 Gb/s AI NICs over UALink x8, or two over PCIe
Gen 6 x16: 600 GB/s bidirectional scale-out a GPU with three, each NIC "up to 800 Gbit/s or 200 GB/s bidirectionally"
(WP p.4, p.13); with two over PCIe, 400 GB/s (*estimated*). DMA is split: front-end units cut a transfer into
pieces and spread them over back-end units in the UALoE interfaces, so a communication library need not know the
link topology (WP p.12). In a 72-GPU rack, each of 12 switches reaches every GPU over three links, one switch hop
between any two GPUs (WP p.18).

## 7. Gaps and inconsistencies between the two documents

- **TDMs a WGP.** "Each WGP also has its own Tensor Data Mover (TDM) unit" (WP p.10) against "Each pair of SIMDs
  connects to the WGP$ and a Tensor Data Mover (TDM)" (ch01 §1.2.2.1 p.16–17), which may mean one TDM a CU. Neither
  gives a TDM rate.
- **SGPRs a wave.** 128 (WP p.10) against "106 normal SGPRs", VCC and 16 trap temporaries (ch03 §3.3.1.1 p.23–24);
  128 is the size of the guide's scalar address space 0–127 (p.24). Plan a kernel's scalars on the 106 and VCC.

## Related
`INDEX.md` · `lookup.md` · `matrix_core.md` · `memory_and_sync.md` · `../gfx950/INDEX.md`
