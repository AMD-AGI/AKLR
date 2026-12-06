---
title: CDNA4 ISA — memory instructions, LDS and synchronization for a GEMM data path on gfx950
kind: topic
ops: [gemm, moe, attention]
dtypes: [any]
regimes: [any]
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=3 (§2–§6 gfx950 results: lane and register counts of one-wave hipcc-built inline-asm probes, the assembler's accept/reject, LDS microkernel time, barrier wait in s_memrealtime ticks; every check an evidence line names run again on a second GPU); the rest is source-semantics, read from the CDNA4 ISA chapters"
sources:
  - cases/attn_residual_inplace_prefix_hidden7168.md
  - cases/attn_residual_prefix_out_hidden7168.md
  - cases/bmm_bf16_one_launch.md
  - cases/decoder_layer_one_call_flydsl_dim6144_tp8.md
  - cases/dsa_sparse_mla_8_heads.md
  - cases/kda_chain_verify_hip.md
  - cases/kda_chunked_flydsl.md
  - cases/mla_query_heads_fp8_pack.md
  - cases/mxfp4_moe_norm_per_route_dim4096.md
---

# Memory instructions and synchronization in the CDNA4 ISA

> Everything here comes from the ISA chapters in `cdna4/`, except the gfx950 measurements, which have `E` lines
> under Evidence. `chNN` / `ch12_NN` stand for `cdna4/chNN_*.md`, `p.N` for
> the `<!-- page N -->` marker. Quoted strings are exact. "Not in the ISA" means the chapters were searched and say
> nothing about it. Reading caveat: the page markers of tables that cross pages are not reliable and some tables
> are misaligned (`lookup.md` §6); check signs that matter, and the tables flagged below, against the PDF page.

## Route here when
- You are choosing or auditing an `s_waitcnt`: what `vmcnt`/`lgkmcnt` count, in what order they retire, their limits.
- A buffer descriptor, `soffset`/`voffset`/immediate, or out-of-range behaviour is the question.
- You are picking `sc0`/`sc1`/`nt` for an operand load or a C store.
- You are writing a global→LDS DMA (`buffer_load … lds`, `global_load_lds_*`) and its M0.
- LDS capacity, banks, `ds_read`/`ds_write` widths, transpose reads or LDS atomics.
- A wait state around M0, EXEC, VCC, an SGPR read by VMEM, or store data.

**Somewhere else if:** encodings, operand fields or opcode numbers → `lookup.md`; MFMA dependencies and
hazards → `matrix_core.md`; what to do about it in a FlyDSL GEMM → the cards in §7.

## 1. `s_waitcnt` and the counters

"Instructions of a given type return in order, but instructions of different types can complete
out-of-order." (ch04 §4.4). Widths are from ch03 §3.1 Table 2.

| Counter | Bits | Incremented | Decremented | Order |
|---|---|---|---|---|
| VM_CNT | 6 | "every time a vector-memory read or write (MUBUF, MTBUF, or FLAT format) instruction is issued" | "for reads when the data has been written back to the VGPRs, and for writes when the data has been written to the L2 cache" | "Memory reads and writes return in the order they were issued, including mixing reads and writes." |
| LGKM_CNT | 4 | 1 per LDS instruction; SMEM reads "1 for 1-dword loads, 2 for 2-dword or larger loads"; 1 per FLAT instruction; 1 per S_SENDMSG | LDS read or atomic-with-return: data returned to VGPRs; LDS write: data written to LDS; SMEM: "for each Dword returned"; message: when sent | same type in order, "except scalar-memory-reads, which can return out-of-order (in which case only S_WAITCNT 0 is the only legitimate value)" |
| EXP_CNT | 3 | — | — | "VGPR-export count: unused" |

- **SMEM.** "the only sensible way to use this counter is to implement S_WAITCNT 0" (ch08 §8.3). While an
  `s_load` is outstanding, the ISA admits only `lgkmcnt(0)`, even for LDS operations issued next to it.
- **FLAT** instructions "increment both VM_CNT and LGKM_CNT and are not considered done until both have been
  decremented", "can complete out of order with each other", and "the only sensible S_WAITCNT value to use
  after FLAT instructions is zero" (ch10 §10.2–§10.2.2). **GLOBAL and SCRATCH:** "only VM_CNT is used, not
  LGKM_CNT" (§10.4, §10.5).
- **Encoding** (ch12_05 S_WAITCNT, opcode 12): `SIMM16[3:0]` vmcnt low bits, `[6:4]` "export/mem-write-data
  count", `[11:8]` LGKMcnt, `[15:14]` vmcnt bits [5:4]. The ISA gives widths, not maxima; they give vmcnt ≤ 63,
  lgkmcnt ≤ 15, expcnt ≤ 7. The live counts can be read through `S_GETREG` hwreg 7 `IB_STS` (ch05 Tables 19–20).
- **No split counters.** The SOPP opcode table (ch13 §13.1.5 Table 74, opcodes 0–29) has one wait, S_WAITCNT;
  `s_waitcnt_vscnt` and `s_wait_*` are not in this ISA. Stores share VM_CNT and its issue order with loads.
  S_ENDPGM "implicitly executes S_WAITCNT 0"; S_BARRIER waits on no counter (§5 below).
- **Gap.** When VM_CNT decrements for a load whose data goes to LDS (ch04 §4.4 speaks only of "written back to
  the VGPRs"), and whether such a load touches LGKM_CNT, are not in the ISA (§3 below).

## 2. Buffer and global loads and stores

### 2.1 Buffer resource (V#)
128 bits in "four consecutive SGPRs (four aligned SGPRs)" (ch09 §9.1.8 Table 48):

| Bits | Field | ISA |
|---|---|---|
| 47:0 | Base address | "Byte address." |
| 61:48 | Stride | "Bytes 0 to 16383"; 18 bits with add-tid on non-format MUBUF (§9.1.5 Table 45) |
| 62 / 63 | Cache swizzle / Swizzle enable | swizzle "TC L1 cache banks" / swizzled AOS, else "linear (stride * index + offset)" |
| 95:64 | Num_records | "In units of stride or bytes." |
| 110:108, 114:111 | Num format, Data format | used by FORMAT ops; BUFFER_LOAD/STORE_<size> derive both from the opcode (§9.1.4 Table 43) |
| 119 / 127:126 | Add tid enable / Type | adds the lane id to the index / "Value == 0 for buffer." |

"A resource set to all zeros acts as an unbound texture or buffer (return 0,0,0,0)." And "The resource’s data
format must not be INVALID; that format has specific meaning (unbound resource)" — for that case the opcode's
implied format does not replace it (§9.1.4), so check Data format on a hand-built descriptor. On gfx950 a V#
with a valid base and `num_records` 256 but Data format (bits 114:111, word3 bits 18:15) 0 or 15 is unbound for
`buffer_load_dword`/`buffer_store_dword` too: 64 of 64 lanes read 0 and 64 of 64 stores were dropped. Data format
1, 4 and 14 read normally, among them word3 `0x00020000` (DFMT 4, which also stored) and `0x00027000` (DFMT 4,
NFMT 7, the word3 FlyDSL's buffer descriptors carry) *(field, E6)*. A kernel that reads only zeros and writes
nothing through a hand-built V# has its word3 left 0.

### 2.2 Address
§9.1.1 gives the formula only as an image (`cdna4/images/x346.png`, transcribed; every term is added):
`ADDR = Base(V#) + baseOffset(SGPR) + Inst_offset(instr) + Voffset(VGPR) + Stride(V#) * (Vindex(VGPR) + TID)`.
"Voffset is ignored when instruction bit "OFFEN" == 0"; Vindex is ignored when IDXEN == 0; TID (0..63) "is
ignored when resource bit ADD_TID_ENABLE == 0". Figure 4 in §9.1.5 has the same composition.
- Address VGPRs (Table 42): `offen` only → offset in VADDR; `idxen` only → index; both → index in VADDR,
  offset in VADDR+1. `inst_offset` is a 12-bit "Unsigned byte offset" (Table 41) and "is present, regardless
  of" OFFEN (Table 44). SOFFSET "Must be an SGPR, M0, or inline constant" (Table 41). SGPR and VGPR offsets are unsigned 32-bit (Table 46).
- **Hand-written MUBUF on gfx950.** The assembler (AMD LLVM 23, `-mcpu=gfx950`) accepts `offset:` 4096–65535
  with no error and encodes the value & 0xfff: `offset:4096` encodes 0, `offset:4100` encodes 4 and read dword 1 on
  the card; put anything ≥ 4096 into `soffset` or `voffset`. It accepts `soffset` s5, m0, 64, −16 and 0.5 and
  rejects the literal 0x1000 and a VGPR; −16 is the unsigned 0xFFFFFFF0. A `voffset` or `soffset` of 0xFFFFFFFC on
  a raw descriptor with `num_records` 256 read 0 (out of range), not the dword before the base: to address below
  the base, move the base in the V# *(field, E7)*.
- "For Dword or larger reads or writes, the two LSBs of the byte-address are ignored, thus forcing Dword
  alignment." (§9.1.7). No larger alignment is stated for `dwordx2`/`x4`. On the gfx950 stack tested this did not
  hold: a `buffer_load_dword` with `voffset` 6 read bytes 6..9 (the upper half of dword 1 and the lower half of
  dword 2), not dword 1 *(field, E7)*; do not rely on the hardware to align a dword address.

### 2.3 Out of range (§9.1.5.1)
"When an address is out of range, reads return zero, and writes and atomics are dropped."

| Buffer type | Used when | Out of range if |
|---|---|---|
| Raw | `AddTID==0 && SWizzleEn==0 && IdxEn==0` | `(InstOffset + (OffEN ? vgpr_offset : 0)) >= NumRecords` |
| Structured | `AddTID==0 && Stride!=0 && IdxEn==1` | `Index(vgpr) >= NumRecords` |
| Private (scratch) | `AddTID==1 && IdxEn==0` | "no range checking" |

- The formula leaves the base and `soffset` out, but on gfx950 the raw-buffer check is on the whole offset: dword c
  of a lane is out of range when `soffset + inst_offset + voffset + 4c + 4 > num_records`. Loads return 0, the `lds`
  forms write 0 to LDS, stores are dropped; with `soffset` = N/2 or 384 the wave split at the exact byte that rule
  names (`num_records` N 256 B, 1 KiB and 64 KiB, `offen`, `dword`/`dwordx4` loads and stores and both `lds` forms)
  *(field, E1)*. A per-wave base kept in `soffset` has to stay inside `num_records`; it does not skip the check.
  Structured (`idxen`) buffers, atomics and a nonzero `inst_offset` were not measured.
- "Load/store-format-* instruction and atomics are range-checked "all or nothing""; "Load/store-Dword-x{2,3,4}
  and range-check per component". On gfx950 `buffer_load/store_dword{,x2,x3,x4}` and the `lds` forms keep dword c
  of a lane only when all four of its bytes lie below `num_records` (`soffset` included), so a straddling `dwordx4`
  keeps its leading in-range dwords and a `num_records` that is not a multiple of 4 drops the partial last dword; a
  dword at a 2-byte-unaligned offset follows the same rule (the one at bytes 998..1001 read 0 at `num_records` 1000,
  the one at 994..997 read its bytes) (`num_records` 1000–1004, one wave) *(field, E5)*. To read a tail of n bytes
  with dword loads, set `num_records` to the end rounded up to 4 and mask the extra bytes in registers.
- Check p.86: Table 45 says num_records is "In units of: (inst_idxen == 1) ? Bytes : Stride", the reverse of the
  sentence before it ("Bytes for raw buffers, units of Stride for structured buffers") and of the checks above.

### 2.4 Cache-control bits (§9.1.10.2, Tables 49–50)
"SC[1:0] System Cache level: 0=wave, 1=group, 2=device, 3=system"; "NT Non-Temporal: 0=expect temporal reuse;
1=do not expect temporal reuse". This covers "Flat, Global, Scratch, and Buffer". Cells read CU / L2 / last level.

| Scope | SC1 SC0 | NT=0 load | NT=0 store | NT=1 (load and store) |
|---|---|---|---|---|
| Wave | 0 0 | Hit LRU / Hit LRU / Hit LRU | Miss LRU / Hit LRU / Hit LRU | Miss Evict / Hit Stream / Hit Evict |
| Group | 0 1 | Hit LRU / Hit LRU / Hit Evict | Miss LRU / Hit LRU / Hit LRU | Miss Evict / Hit Stream / Hit Evict |
| Device | 1 0 | Miss Evict / Hit LRU† / Hit LRU | as load | Miss Evict / Hit Stream† / Hit Evict |
| System | 1 1 | Miss Evict / Coherent Cache Bypass / Hit LRU | as load | Miss Evict / Coherent Cache Bypass / Hit Evict |

† "(1 L2 cache)"; with "(>1 L2 cache)" the L2 cell is "Coherent Cache Bypass". The ISA does not say which case
gfx950 is. Loads: "if TG_SPLIT mode is active, SC1==0, SC0==1, NT==0 case becomes: Miss LRU, Hit LRU, Hit LRU."
- Atomics: "SC0 indicates whether or not to return the "pre-op" memory value"; "SC1 : 0 = device scope
  atomic, 1 = system scope atomic"; "NT : 0 = last level cache "allocate" policy; 1 = "no Allocate" policy".
  ch10 §10.3.1 says FLAT/global float atomics "must set SC[0]=0 (no return value)", but the §12.15 entries return
  the pre-op value "iff the SC0 bit is set". On gfx950 the returning forms with `sc0` return the pre-op value and
  leave an exact final value: global and flat `add_f32`, `add_f64`, `pk_add_f16`, `pk_add_bf16`, `min_f64`,
  `max_f64`, with `sc1` and/or `nt` added or not, on `hipMalloc`, fine-grained and coherent host (`hipHostMalloc`)
  memory, from one wave on one address up to 262,144 threads on one address (256 for `pk_*`) and on 1024 distinct
  addresses; the non-returning forms with none, `sc1` or `nt` left exact finals; 0 wrong values *(field, E2)*. Read
  the ch10 sentence as not applying to gfx950. `sc1` and `nt` changed no result; what they cost or save in time was
  not measured, so time a variant before relying on them for speed. Buffer and scratch atomics and peer memory were
  not measured.
- BUFFER_WBL2 (opcode 40, Table 51): `SC1=0` NOP; `SC1=1` writes back dirty L2 data (with `SC0=0`, only with more
  than one L2). BUFFER_INV (41, Table 52): `SC1=1` invalidates the CU cache, and the L2's "non-coherently cached
  lines" when `SC0=1` or with more than one L2; `SC1=0`, `SC0=1` invalidates the CU cache in TG Split mode and is
  a NOP otherwise. Both "Returns ACK to shader" (ch12_13). Scalar memory has "a single memory control bit: GLC"
  (ch09 §9.1.10.1).

### 2.5 FLAT, GLOBAL, SCRATCH (ch10)

| | FLAT | GLOBAL | SCRATCH |
|---|---|---|---|
| Address | VGPR address; apertures decide global / scratch / LDS | "VGPR-address + instruction offset" or "SGPR-address + VGPR-offset + instruction offset" (32-bit VGPR offset; SADDR `0x7F` disables) | `flat_scratch.addr + swizzle(V/SGPR_offset + inst_offset, threadID)` |
| Immediate | "12-bit unsigned offset (MSB is ignored)" | "13-bit signed byte offset" | 13-bit signed |
| Counters | VM_CNT and LGKM_CNT; wait for zero | VM_CNT only | VM_CNT only |
| To LDS | none: the gfx950 assembler rejects every `flat_load_lds_*` and `flat_load_* … lds` *(field, E8)* | GLOBAL_LOAD_LDS_{UBYTE, SBYTE, USHORT, SSHORT, DWORD, DWORDX3, DWORDX4} | SCRATCH_LOAD_LDS_{UBYTE, SBYTE, USHORT, SSHORT, DWORD}; the assembler rejects `dwordx3`/`x4` *(field, E8)* |
| Bad address | unmapped region → "memory-violation error" | touching LDS "returns MEM_VIOL" | no aperture check; no descriptor, so no `num_records` check on any of the three |

To load a tile into LDS through a generic pointer, use the GLOBAL form (or MUBUF with `lds`), not FLAT; a 16-byte
per-lane direct-to-LDS load needs GLOBAL or MUBUF. On gfx950 `global_load_lds_dword` and `_dwordx4` and
`scratch_load_lds_dword`, with M0 set by `s_mov_b32 m0` in inline asm, put lane i's element at M0 + i × size with 0
mismatches *(field, E8)*.

## 3. Loading into LDS directly

| Path | Instructions that write LDS | Source |
|---|---|---|
| MUBUF, `LDS=1` | BUFFER_LOAD_{ubyte, sbyte, ushort, sshort, dword, dwordX3, dwordX4, format_x} | ch09 §9.1.9 |
| GLOBAL | GLOBAL_LOAD_LDS_{UBYTE, SBYTE, USHORT, SSHORT, DWORD, DWORDX3, DWORDX4} | ch10 Table 55; ch13 Table 103 |
| SCRATCH | SCRATCH_LOAD_LDS_{UBYTE, SBYTE, USHORT, SSHORT, DWORD} | ch10 Table 55 |
| FLAT | none | ch10 §10.2 |

- No path has an 8-byte (`dwordx2`) variant. Byte and short variants "zero extend [or sign extend] to 32 bits
  and store the result into a data share" (ch12_15). Only loads are described: no opcode table names a store
  from LDS, though the MUBUF LDS bit reads "transfer data between LDS and memory" (ch13 Table 99).
- **MUBUF** (§9.1.9 figure, `cdna4/images/x377.png`, p.92): `LDS_ADDR = LDSbase(HW-Alloc) + LDS_offset(M0) +
  inst_offset + TIDinWave*4`; `MEM_ADDR = Base(T#) + mem_offset(soffset) + inst_offset + off_vgpr + stride*(idx_vgpr
  + TIDinWave)`. "TIDinWave is only added if the resource (T#) has the ADD_TID_ENABLE field set to 1, whereas LDS
  adds it." "For loads to LDS with data-size of 3 or 4 dwords, the equation is modified to be: (TIDinWAve * 16).
  Note that LOAD_DWORDX3 writes 3 dwords and skips the 4th."
- **GLOBAL/SCRATCH** (ch10 §10.3): `LDS_ADDR = LDSbase(hw alloc) + LDSoffset(M0[17:2] * 4) + INST.OFFSET +
  ThreadID*4` (DWORDX1), `… + ThreadID*16` (DWORDX4). M0: "Implied use of M0 for SCRATCH and GLOBAL only when
  LDS=1. Provides the LDS address-offset." (Table 54). The ISA does not say how a negative 13-bit `INST.OFFSET`
  acts on the LDS side; on gfx950 it is signed there too: with M0 = 512 B, `offset:-64` put the block 64 B below M0
  and read memory 64 B lower, as `offset:64` moved both 64 B up (`global_load_lds_dword` and `_dwordx4`)
  *(field, E9)*. The SCRATCH form was not measured.
- **What the formulas imply.** The LDS side is lane-linear: lane *i* writes at +4·*i* (or +16·*i*) from the
  wave-uniform M0 + immediate, whatever address the lane reads from memory, so a dword load fills a contiguous
  256 B block and an x4 load a contiguous 1 KiB block; an x3 load writes 192 dwords over 1020 B at the same 16-byte
  stride and leaves the fourth dword of each slot with what it held before (gfx950, `global_load_lds_dword{,x3,x4}`,
  lanes reading memory in reverse order, immediates −64, 0, 64, one wave; 0 dwords written outside the block)
  *(field, E9)*. Per-lane freedom exists only on the memory side: an LDS swizzle is built by permuting the per-lane
  memory addresses and choosing M0 per wave or instruction; the immediate moves the LDS and the memory address
  together, so it cannot offset the LDS side alone.
- **M0 width: the ISA disagrees with itself.** §9.1.9 text "18-bit unsigned byte offset from M0[17:0]"; its
  figure `M0[15:0]`; ch03 §3.7 `{14'h0, lds_offset[17:0]} // in bytes`; §10.3 `M0[17:2] * 4`; Table 54 M0 "16" bits.
- **Clamping.** "the return data must not be written outside the LDS space allocated to this wave"; "Set the
  active-mask to limit buffer reads to those threads that return data to a legal LDS location" (§9.1.9.1).
  "Memory Buffer to LDS does NOT return a memory violation if the LDS address is out of range, but masks off
  EXEC bits of threads that would go out of range." (ch03 §3.11). On gfx950 the LDS bound is the workgroup's
  hardware allocation, its request rounded up to 1280 B, not the size it asked for: with 4096 B requested, M0 = 4096
  still wrote 256 dwords up to byte 5120, M0 = 4608 wrote 128, M0 = 8192 wrote none, for GLOBAL and MUBUF; with 4096
  workgroups each loading past its allocation, none found data not its own in its LDS *(field, E10)*. An array
  placed right after another inside the same 1280 B granule is not protected by this clamp. On the memory side, MUBUF
  lanes past `num_records` are not masked: they write 0 into their LDS slot, per dword (`num_records` 516 B, x4:
  129 data dwords and 127 zeros; 128 B, dword: 32 and 32), so a tail tile reads zeros, not stale LDS *(field, E10)*.
  GLOBAL_LOAD_LDS has no `num_records` check (§2.5).
- **Counters.** MUBUF and GLOBAL count in VM_CNT (§1). Not in the ISA: when that count retires for LDS data,
  whether a `ds_read` after `vmcnt` is guaranteed to see the DMA's data, and any M0 alignment beyond the dword
  granularity of `M0[17:2] * 4`. The M0-write wait state is in §6.

## 4. LDS (data share)

### 4.1 Capacity, allocation, clamping
- "There are 160 kB memory per compute unit, segmented into 64 banks of 640 Dwords, each bank being 32bits
  wide." "One work-group can request up to 160 kB memory." (ch11 §11.1). A work-group is up to "16 wavefronts
  (1024 work-items)" (ch04 §4.3).
- **Allocation.** LDS is allocated in "contiguous blocks of 1280 bytes on 1280-byte alignment" (ch03 §3.6.5). The
  `LDS_ALLOC` hwreg reports the size "in units of 64 Dwords" (ch05 Table 22), and ch09 §9.1.9.1 speaks of "units
  of 32 Dwords"; neither restates the allocation granule. On gfx950 the round-up is addressable LDS: a workgroup
  that requested 4096 B read and wrote bytes 0x1000–0x13FF with every DS form tested, and got 0 or a dropped write
  from 0x1400 on *(field, E3)*. An index that runs a tile past the request but inside the granule goes undetected.
- **M0 as clamp.** "M0[16:0] contains the byte-size of the LDS segment. This is used to clamp the final
  address."; "All LDS operations require that M0 be initialized prior to use. … If no clamping is wanted, set M0
  to 0xFFFFFFFF." (§11.3.1; Table 57's rows are column-shifted in the text, check p.105). Out of range is
  "addr < 0 or >= (MIN(lds_size, m0))": writes are discarded, reads return zero (ch03 §3.6.1). `M0[16:0]` cannot
  express 160 kB, and M0 is also the DMA offset (§3); the ISA reconciles neither. On gfx950 M0 does not clamp plain
  DS reads, writes or atomics: with M0 = 0, 0x400, 0x800 or 0xFFFFFFFF, all 12 plain forms tested (read and write
  b8 to b128, `read2`/`write2`, `ds_add` with and without return) reached bytes 0xC00–0xFFF, past M0 and inside the allocation, so M0
  cannot serve as an LDS bound, and M0 = 0 behaved as 0xFFFFFFFF. The bound is the hardware allocation: past it,
  reads return 0 and writes are dropped, and with 2048 co-resident 4 KiB workgroups (8 per CU) writing 1 KiB at
  +0x1400, +0x2000 and +0xF000, no workgroup's LDS changed. `ds_read/write_addtid_b32` take M0 as their base
  (M0 + 4 × lane), not a limit *(field, E3)*. One wave, 4096 B requests; M0 on the DMA path is §3.

### 4.2 Banks and conflicts
"Dwords are placed in the banks serially, but all banks can execute a store or load simultaneously." "Reads
across wavefront are dispatched over four cycles in waterfall." "it is possible to concurrently execute 32
write or read instructions, each nominally 32-bits; extended instructions, read2/write2, can be 64-bits each."
Conflicting "indexed and atomic operations" become "serial accesses" (§11.1) and take from "two cycles" to "64
cycles" (§11.3.1). **Not in the ISA:** which lanes are serviced together for `b64`, `b128` or transpose reads.

**Measured on gfx950** (lane l at the dword address given; 2048 back-to-back instructions per wave): what a
conflict costs depends on whether LDS throughput bounds the kernel, which waves per CU decide. At 4096 waves on 256
CUs (16 per CU) a 2-way conflict costs 1.58× on `ds_read_b32` (2l: 59.8 against 37.9 µs at l; 32l+(l>>1): 1.59×),
1.40× on `ds_read_b64` (4l: 66.6 against 47.7 µs at 2l) and 1.23× on `ds_write_b64` (4l: 113.5 against 92.3 µs),
and a 32-way one 23.3× on `ds_read_b32`, 13.9× on `ds_write_b32`. At 256 waves (1 per CU) no 2-way conflict of
`ds_read_b32` or `ds_write_b32` differs from conflict-free by 2% or more, and 32l costs 2.34× (read) and 2.35×
(write) *(field, E4)*. So remove 2-way read conflicts in loops that keep LDS busy; measure a latency-bound kernel
before spending registers or LDS on a swizzle.
- `ds_read_b32` and `ds_write_b32` behave as 32 banks, bank = dword address mod 32, with lanes 0–31 and 32–63 in
  separate passes: 32l and 64l show no difference (885.0 against 885.0 µs read, 884.0 against 884.0 µs write) and
  32l+(l&31) none from l. Derive b32 swizzles from 32 banks: 32l+(l>>1), conflict-free under 64 banks, read 1.59×
  slower *(field, E4)*.
- `ds_read_b64` behaves as 64 banks × 4 B with 32 lanes per pass (64l at 1.99× 32l), `ds_write_b64` as 32 banks with
  16 lanes per pass (32l and 64l show no difference) *(field, E4)*.
- A 2-way `ds_write_b32` conflict costs no time at 16 waves per CU: 2l and 32l+(l>>1) ran 2.8% and 2.4% faster than l
  (61.9 and 62.2 against 63.7 µs). A gain this small can differ by GPU; time it at your own kernel before relying on
  it. The conflict-free b32 write (63.7 µs) already takes 1.68× the b32 read (37.9 µs) *(field, E4)*.
- A `ds_read_b64` at a 4-byte-aligned address (lane l at dword l) took 885.6 µs, as long as the 32-way 64l pattern
  and 18.6× the 8-byte-aligned 2l: keep b64 LDS addresses 8-byte aligned *(field, E4)*.

### 4.3 Reads and writes (§11.3.1 Table 58, ch12_12)

| Op | Widths | Offset |
|---|---|---|
| DS_READ_* | B32, B64, B96, B128, U8, I8, U16, I16; U8/I8/U16 `_D16` and `_D16_HI` | 16-bit unsigned `{offset1, offset0}` |
| DS_WRITE_* | B8, B16, B32, B64, B96, B128; B8/B16 `_D16_HI` | same |
| DS_READ2 / WRITE2_{B32,B64} | two addresses | two 8-bit offsets × ADJ, "ADJ = 4 for 8, 16 and 32-bit data types; and ADJ = 8 for 64-bit" |
| …2ST64_{B32,B64} | two addresses | B32 pseudocode × 256 B; B64 pseudocode × 512 B (its prose says "64 elements (256 bytes)") |
| DS_READ/WRITE_ADDTID_B32 | lane-linear | `{OFFSET1, OFFSET0} + M0[15:0] + laneID * 4` |

- `LDS_Addr = LDS_BASE + VGPR[ADDR] + {InstrOffset1,InstrOffset0}`; "both ADDR and InstrOffset are byte
  addresses". LDS instructions obey EXEC (ch03 §3.3).
- "Any DS op reading or writing 64-bit or larger data must use an even-aligned VGPR" (§11.4); the same holds for
  AGPRs. The gfx950 assembler refuses every odd tuple of that size, `ds_read2_b32` and `ds_read2st64_b32` into
  v[1:2] included (`ds_read_b96_tr_b6` is exempt, §4.4) *(field, E11)*. Raw-encoded, `ds_read_b64`, `_b96` and
  `_b128` with an odd VDST drop its low bit and write the even register below with no fault (v41 → v40, a41 → a40,
  64 of 64 lanes), so a live neighbour register is overwritten silently; `ds_read2_b32`/`_b64` and
  `ds_write_b64`/`_b96`/`_b128` used the odd tuple as encoded in that probe, which is no licence to emit one
  *(field, E11)*. Keep every tuple even.
- The DS ACC bit is described only as "VDST is Accumulation VGPR" (ch13 Table 95). On gfx950 it selects AGPRs for
  DATA0/DATA1 of writes as well: `ds_write_b32`/`_b64` with ACC = 1 stored the AGPR contents, not the VGPRs of the
  same number, and the assembler refuses `ds_write2_b32` with one VGPR and one AGPR data operand *(field, E11)*.
- No address alignment is stated for non-transpose DS ops; ch03 §3.11 lists "LDS alignment error" as a
  memory violation.

### 4.4 Transpose reads (§11.4; opcodes 224–227)
"Prior to executing these instructions the EXEC mask must be set to all 1’s. It is required that the LDS
address be aligned to the data size." "DS_READ_B96_TR_B6 does not require even-VGPR alignment." "The operation
takes two instructions with different LDS addresses and VGPR destinations." Each is "Used for either column
major matrix A or row major matrix B data load". On gfx950 neither requirement is trapped, and breaking either
gives wrong data silently *(field, E12)*:
- **EXEC.** With EXEC partial, `DS_READ_*_TR_*` still execute for every lane: active lanes get the right data, and
  the destination VGPRs of inactive lanes are overwritten with what a full-EXEC read gives (EXEC = 0xFFFF: 96 of 96
  inactive dwords for TR_B16, TR_B8, TR_B4, 144 of 144 for TR_B6; a plain `ds_read_b64` wrote 0). Do not issue them
  in a divergent branch that relies on EXEC to keep registers; set EXEC to all ones and give every lane a valid
  address *(field, E12)*.
- **Alignment.** A misaligned address is rounded down with no fault: to 8 B for the B64_TR forms (at +1, +2, +4 B),
  to 16 B for B96_TR_B6 (at +1 to +12 B). For B96 the data size is not enough: 12-byte-aligned addresses gave 170
  dwords off the model, 0 once rounded to 16 B, so align B96_TR_B6 addresses to 16 B. A plain `ds_read_b64` read the
  same unaligned addresses exactly *(field, E12)*.
- **Registers.** `DS_READ_B96_TR_B6` at odd v[33:35] assembles and reads the same as at v[32:34]; the assembler
  rejects an odd first VGPR for the B64_TR forms *(field, E12)*.
- **Layout.** In each group of 16 lanes, with E = 64 / element bits elements per lane (16 for B96_TR_B6), element k of
  lane j is element j mod E of source lane 16·⌊j/16⌋ + ⌊(j mod 16)/E⌋ + (16/E)·k; this model matched all four
  opcodes bit for bit on linear and random per-lane addresses *(field, E12)*. For B16: if lane q + 4k addresses the 4
  consecutive N values 4q..4q+3 of K-row k, lane j receives B[K = 0..3][N = j], the row-major B (or column-major A)
  operand of an MFMA; the second instruction, at other addresses, fills the next K values.

| Instruction | Element | VGPRs | First instruction loads |
|---|---|---|---|
| DS_READ_B64_TR_B16 | 16 b | 2 | K=0..3 and K=8..11; "Each lane (one VGPR) holds 4 consecutive M or N values" |
| DS_READ_B64_TR_B8 | 8 b | 2 | K 0..7, 16..23, 32..39, 48..55 |
| DS_READ_B64_TR_B4 | 4 b | 2 | K 0..15, 32..47 |
| DS_READ_B96_TR_B6 | 6 b | 3 | K 0..15, 32..47 |

### 4.5 Atomics and counters
- "LDS atomics are performed in the LDS hardware" (§11.2), which "contains 32 integer atomic units" (ch02
  §2.2.1). RTN variants "return the value that was in memory before the operation was performed" (ch12_12).
  Float: DS_ADD_F32, DS_PK_ADD_F16/BF16, DS_ADD_F64, MIN/MAX/CMPST F32/F64; "round to nearest even"; denormals per
  MODE except DS_ADD_F64, which does not flush them (ch09 §9.2 Table 53). Data sources "can only be VGPRs or constant values, not SGPRs"
  (§11.3.1), but the DS encoding has only VGPR data fields (DATA0, DATA1: "First data VGPR", "Second data VGPR",
  ch13 Table 95), so a constant has to be put in a VGPR first.
- LDS ops count 1 each in LGKM_CNT and retire in issue order among themselves (§1). For a barrier to protect
  LDS writes, the ISA asks for the matching `s_waitcnt` before the S_BARRIER (ch12_05; §5 below).

## 5. Barriers and scheduling (ch12_05, ch04 §4.1)

| Instruction | Op | ISA |
|---|---|---|
| S_BARRIER | 10 | "If not all waves of the threadgroup have been created yet, waits for entire group before proceeding. If some waves in the threadgroup have already terminated, this waits on only the surviving waves." "Barrier instructions do not wait for any counters to go to zero before issuing. If the barrier is being used to protect an outstanding memory operation use the appropriate S_WAITCNT instruction before the barrier." |
| S_SETPRIO | 15 | "User settable wave priority is set to SIMM16[1:0]. 0 = lowest, 3 = highest. The overall wave priority is {SPIPrio[1:0], UserPrio[1:0], WaveAge[3:0]}." Not in the ISA: which arbitration the priority controls. |
| S_SLEEP | 14 | "(64*(SIMM16[6:0]-1) .. 64*SIMM16[6:0]) clocks"; 0 means no sleep; ch04 Table 9: "64 - 8128 clock cycles" |
| S_WAKEUP | 3 | wakes sleeping waves of the same threadgroup; "The ping is ignored if the waves are not sleeping." |
| S_NOP | 0 | `s_nop N` gives N+1 wait states: the entry's examples are `s_nop 0` "Wait 1 cycle" and `s_nop 0xf` "Wait 16 cycles"; its summary reads "Insert 0..15 wait states based on SIMM16[3:0]" |
| `sched_barrier`, `sched_group_barrier` | — | **Not in the ISA.** Table 74 lists every SOPP opcode and no chapter mentions them; they are compiler directives, and their masks are documented by the compiler. |

Measured on gfx950 with a raw `s_barrier` in inline asm, which gets no `s_waitcnt` from the compiler *(field, E13)*:
- **Exiting waves release it.** Waves that exit without reaching the barrier release the waiting wave when they
  terminate, with no hang: wave 0 stood at the barrier 0.12, 34.52 and 137.1 µs while waves 1–3 ran 0, 10 and 40
  `s_sleep 127` before exiting. An early `return` of whole waves before a barrier is safe, and costs the survivors
  the exiting waves' remaining run time *(field, E13)*.
- **It waits on no counter.** With another wave's 16 HBM loads per lane outstanding, a bare `s_barrier` released in
  0.32 µs, against 3.20 µs after `s_waitcnt vmcnt(0)` *(field, E13)*. Put the matching `s_waitcnt` (`vmcnt` for
  global memory, `lgkmcnt` for LDS) before every barrier that publishes memory. 16 global stores or 16
  `ds_write_b32` per lane followed by a bare barrier gave 0 stale reads in the other wave, as many as with the
  wait: an accuracy test does not show a missing wait, so keep it *(field, E13)*.

## 6. Software-inserted wait states for memory, M0, EXEC and VCC
"The hardware does not check for the following dependencies; they must be resolved by inserting NOPs or
independent instructions." (ch04 §4.5 Table 11, PDF pp.28–29). On gfx950 the VMEM rows are live hazards: without
the wait states, stale values are read or stored silently, with no fault (below). hipcc inserts them in compiled
code (5 wait states between a `v_readfirstlane` and the `buffer_load` using its SGPR), but its hazard recognizer
does not look inside an inline-asm block: there the author inserts the `s_nop`s *(field, E14)*. The M0, EXEC, DPP,
permlane and VCC rows were not probed. The rows that touch memory, M0, EXEC or VCC:

| First instruction | Second instruction | Wait | Note |
|---|---|---|---|
| FLAT_STORE_X3/X4, FLAT_ATOMIC_{F}CMPSWAP_X2 "(and global & scratch stores/atomics)", BUFFER_STORE_DWORD_X3/X4, BUFFER_STORE_FORMAT_XYZ/XYZW, BUFFER_ATOMIC_{F}CMPSWAP_X2 | "Write VGPRs holding writedata from those instructions." | 1 | the ISA exempts BUFFER_STORE_* with an SGPR `offset`; on gfx950 that exemption does not hold (below) |
| same list | "VALU writes VGPRs holding writedata from those instructions." | 2 | same |
| VALU writes SGPR | VMEM reads that SGPR | 5 | "If the VALU writes the SGPR that is used by a VMEM, the user must add five wait states." |
| SALU writes M0 | LDS "add-TID" instruction, buffer_store_LDS_dword, scratch or global with LDS = 1 | 1 | |
| SALU writes M0 | S_SENDMSG / S_MOVEREL | 1 | |
| VALU that sets VCC or EXEC | VALU that uses EXECZ or VCCZ as a data source | 5 | |
| VALU writes EXEC | VALU DPP op | 5 | "ALU does not forward EXEC to DPP." |
| v_cmpx | VALU reads EXEC as constant / V_readlane, v_readfirstlane, v_writelane / other VALU | 2 / 4 / 0 | |
| V_CMPX (writes exec) | V_PERMLANE* | 4 | |
| VALU* writes vdst | V_PERMLANE* reads vdst | 2 | |
| VALU writes SGPR/VCC (v_readlane, v_readfirstlane, v_cmp, v_add/sub, v_div_scale) | VALU reads it as constant / as carry-in / as readlane-writelane lane select | 2 / 0 / 4 | |
| VALU writes VCC (including v_div_scale) | V_DIV_FMAS | 4 | |
| VCC used both by name and as its SGPR number | "VALU which reads VCC as a constant (not as a carry-in which is 0 wait states)." | 1 | |

- **Store data.** On gfx950, a VALU overwrite of the data VGPRs right after a `global_store_dwordx4` stored the new
  value in 23% of lanes at 0 wait states and about 1.3 × 10⁻⁴ at 1, rare enough to pass a quick test; 2 were clean.
  `buffer_store_dwordx4` with an inline-constant `soffset` gave the same (23%, 1.3 × 10⁻⁴, 0). With an SGPR `soffset`
  it stored the new value in 0.17% of lanes at 0 wait states and none at 1 *(field, E14)*: insert the wait states
  whatever the offset form. The non-VALU writer (1 wait state) and the x3, `cmpswap_x2` and FLAT forms were not
  probed.
- `v_readfirstlane` is a VALU write of an SGPR: a descriptor field or `soffset` made that way needs 5 wait
  states before the VMEM that reads it. On gfx950, with 0–2 wait states about 53% of lanes loaded at the old
  `soffset`, with 3 about 33%; 4 and 5 were clean *(field, E15)*. Keep the manual's 5, which is what hipcc emits.
- ch03 §3.9 adds that an SALU write to the SGPR holding VCC, followed at once by a branch on VCCZ, must be
  prevented; the next sentence reads self-contradictory ("cannot detect this, and inserts the one required wait
  state"); check p.22.
- **Absent rows.** None for a VALU-written VGPR used as a VMEM or DS address or data, and none naming MUBUF
  loads with `LDS=1` after an M0 write; the M0 row names "buffer_store_LDS_dword", which has no opcode in ch13
  Table 100. A missing row is a gap, not proof that there is no hazard.

## 7. Where the GEMM cards use this

| Card | What the ISA adds |
|---|---|
| `../../gemm/datapath.md` §2–§4 (swizzle, banks, LDS waits) | §4.2: the ISA's 64 banks × 4 B, serial dword placement; measured b32 conflicts follow 32 banks (§4.2); the card's per-width lane phases are not from the ISA. §1: LDS ops in order by type; FLAT needs both counters at zero; SMEM out of order. |
| `../../gemm/datapath.md` §5–§6 (DMA, M0, offsets) | §3: byte/short/dword/x3/x4 only, no x2; the immediate moves both addresses; the M0 width statements disagree; §6 M0 row. §4.3 DS offset windows. Request sizes and per-line cost are not in the ISA. |
| `../../gemm/datapath.md` §8–§9 (descriptors, transpose) | §2.1–§2.3: the ISA's raw range check leaves `soffset` out, but on gfx950 it counts (§2.3); x2/x3/x4 are checked per dword; §6: 5 wait states after `readfirstlane`. §4.4 transpose rules. |
| `../../gemm/schedule_and_locality.md` §2–§4 (XCD order, hints, waits) | §5: `sched_*` are compiler directives. §1: one VM_CNT for loads and stores. XCD count and L2 size are not in the ISA. |
| `../../gemm/epilogue.md` §3–§5 (stores, permlanes, cache policy) | §6: 1–2 wait states before overwriting x3/x4 store data, and the permlane rows. §1: stores share VM_CNT. §2.4: scope tables; `aux` integers are the compiler's encoding, not ISA fields. |

## Related
`lookup.md` (encodings, operands, limits) · `matrix_core.md` (MFMA and its hazards) · `cdna4/ch04_program_flow_control.md` ·
`cdna4/ch09_vector_memory_operations.md` · `cdna4/ch10_flat_memory_instructions.md` · `cdna4/ch11_data_share_operations.md`

## Evidence
- E1 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, lane counts of one-wave hipcc-built inline-asm probes, run again on a second GPU] raw descriptor, `offen`, SGPR `soffset`: every dword of every lane obeyed `soffset + voffset + 4c + 4 <= num_records` (0 components off) at `num_records` 256, 1024 and 65536 with `soffset` 2N (whole wave out), N/2 and 384 with `voffset` 0..767 (the wave split at that byte); the rule without `soffset` mispredicts 32 to 256 components at each such place; twins at `num_records` 65536 read and wrote at 2N (`buffer_load_dword`/`dwordx4`, `buffer_store_dword`/`dwordx4`, both `lds` forms; one wave) check: checks/hardware__gfx950__memory_and_sync__05_2_3_out_of_range_9_1_5_1/check_1.py
- E2 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, bitwise returned and final values of inline-asm atomics against a host reference, run again on a second GPU] returning forms with `sc0`, alone or with `sc1` and/or `nt`, and non-returning forms with none, `sc1` or `nt`: 0 wrong returned or final values in every cell (global and flat `add_f32`, `add_f64`, `pk_add_f16`, `pk_add_bf16`, `min_f64`, `max_f64`; `hipMalloc` coarse, fine-grained and `hipHostMalloc` coherent host memory; one wave on one address, 4 work-groups on one address, 1024 distinct addresses, 1024×256 threads on one address, 256 for `pk_*`, host memory up to 4 work-groups) check: checks/hardware__gfx950__memory_and_sync__06_2_4_cache_control_bits_9_1_10_2_tables_4/check_1.py
- E3 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, lane counts of one-wave hipcc-built inline-asm probes, 3 launches each, run again on a second GPU] with M0 0, 0x400, 0x800 or 0xFFFFFFFF, 12 plain DS forms (read/write b8–b128, `read2`/`write2`, `ds_add_u32`, `ds_add_rtn_u32`) at bytes 0xC00–0xFFF returned the stored value or landed in 64 of 64 lanes; at 0x1000–0x13FF of a 4096 B request too; from 0x1400 on reads returned 0 and writes were dropped in 64 of 64 lanes; `ds_read/write_addtid_b32` addressed M0 + 4 × lane in 64 of 64 lanes; 2048 co-resident 4 KiB workgroups writing 1 KiB at +0x1400, +0x2000, +0xF000: 0 workgroups whose own LDS changed, against 2048 of 2048 for the control write at +0x1000 (4096 B dynamic LDS, one wave per probe) check: checks/hardware__gfx950__memory_and_sync__10_4_1_capacity_allocation_clamping/check_1.py
- E4 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, microkernel time in a graph, 48 paired rounds per pair, run again on a second GPU] 1024×256 threads (4096 waves, 16 per CU) × 2048 `ds_*` of one lane-address pattern: `ds_read_b32` l 37.9 µs, 2l 59.8 (1.58×), 32l+(l>>1) 60.1 (1.59×), 16l 443.7, 32l 885.0 (23.3×), 64l 885.0 (no difference from 32l), 32l+(l&31) 38.0 (no difference from l); `ds_write_b32` l 63.7, 2l 61.9 (0.972), 32l+(l>>1) 62.2 (0.976), 32l 884.0 (13.9×), 64l and 32l+(l&31) no difference from 32l and l; `ds_read_b64` 2l 47.7, 4l 66.6 (1.40×), 32l 444.5 (9.31×), 64l 885.7 (1.99× 32l), l 885.6; `ds_write_b64` 2l 92.3, 4l 113.5 (1.23×), 32l 884.4 (9.59×), 64l no difference; 256×64 threads (1 wave per CU): b32 read and write 2l and 32l+(l>>1) within 2% of l, 32l 2.34× (read), 2.35× (write), read 32l and 64l no difference (inline-asm LDS microkernel) check: checks/hardware__gfx950__memory_and_sync__11_4_2_banks_and_conflicts/check_1.py
- E5 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, lane counts of one-wave hipcc-built inline-asm probes, run again on a second GPU] one wave across the end of a raw descriptor, `offen`: 0 components off the rule "a dword is kept only when all four of its bytes are below `num_records`" at `num_records` 1000, 1001, 1002, 1003 and 1004, for `buffer_load_dword` to `_dwordx4`, the matching stores and both `lds` forms, with the end reached through `voffset` or `soffset` and at 2-byte-unaligned `voffset`; the rule "its first byte" is off by 1 component at 1001–1003 check: checks/hardware__gfx950__memory_and_sync__05_2_3_out_of_range_9_1_5_1/check_1.py
- E6 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, lane counts of one-wave hipcc-built probes, 3 launches each, run again on a second GPU] raw `offen` `buffer_load_dword`/`buffer_store_dword` through a V# in SGPRs: all-zero V#, and a valid base with `num_records` 256 and Data format 0 (word3 0x0 or 0x7000) or 15 (0x78000): 64 of 64 lanes read 0 and 64 of 64 stores dropped; Data format 4 with Num format 0 (0x00020000): 64 of 64 lanes read the data and 64 of 64 stores landed; Data format 4 with Num format 7 (0x00027000), 1 (0x8000) and 14 (0x70000): 64 of 64 lanes read the data check: checks/hardware__gfx950__memory_and_sync__03_2_1_buffer_resource_v/check_1.py
- E7 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, dword read back by hand-written `buffer_load_dword` probes, and the assembler's accept/reject and encoding, run again on a second GPU] `idxen`+`offen` takes the index from VADDR and the offset from VADDR+1 (stride 16, index 3, offset 8, inst 4 → dword 15; swapped → 34); `inst_offset` 8 added with OFFEN = 0, 4092 reached; `soffset` s5, m0, 64, −16, 0.5 accepted, 0x1000 and v2 rejected; `offset:4096` encoded 0, `offset:4100` encoded 4 and read dword 1; `voffset` or `soffset` 0xFFFFFFFC read 0 at `num_records` 256; `voffset` 6 read bytes 6..9 (0x03EA0000 from dwords 1001, 1002), not dword 1 (AMD LLVM 23, `-mcpu=gfx950`) check: checks/hardware__gfx950__memory_and_sync__04_2_2_address/check_1.py
- E8 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the assembler's accept/reject and LDS dumps of one-wave probes, run again on a second GPU] the gfx950 assembler accepts `global_load_lds_{ubyte, sbyte, ushort, sshort, dword, dwordx3, dwordx4}` and `scratch_load_lds_{ubyte, sbyte, ushort, sshort, dword}`, rejects `scratch_load_lds_dwordx3`/`x4`, `flat_load_lds_*` and `flat_load_dword … lds`; on the card `global_load_lds_dword`, `_dwordx4` and `scratch_load_lds_dword` with M0 = LDS base put lane i's element at M0 + i × size, 0 mismatches check: checks/hardware__gfx950__memory_and_sync__07_2_5_flat_global_scratch_ch10/check_1.py
- E9 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, LDS dumps of one-wave hipcc-built probes, run again on a second GPU] `global_load_lds_dword`, `_dwordx3`, `_dwordx4`, lanes reading memory in reverse order, M0 = 512 B, immediate −64, 0, 64: 64 / 192 / 256 dwords at M0 + imm + lane × 4 / 16 / 16 holding what lane-linear placement predicts, spans 256 / 1020 / 1024 B, 0 dwords written outside; the block shifted by −64 and +64 B with the immediate, the memory address with it check: checks/hardware__gfx950__memory_and_sync__08_3_loading_into_lds_directly/check_1.py
- E10 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, LDS dumps of one-wave hipcc-built probes, run again on a second GPU] `global_load_lds_dwordx4` and `buffer_load_dwordx4 … lds`, 4096 B requested: M0 3584 → 256 dwords written, M0 4096 → 256 (up to byte 5120), 4608 → 128, 8192 and 65536 → 0; 4352 B requested, M0 4352 → 192 (to 5120); 5120 B requested, M0 5120 → 0; 4096 blocks each loading past its allocation: 0 blocks with foreign data; MUBUF `lds` past `num_records`: dword, 128 B → 32 data and 32 zero dwords, 132 B → 33 and 31, 0 B → 0 and 64; x4, 512 B → 128 and 128, 516 B → 129 and 127, 0 B → 0 and 256 check: checks/hardware__gfx950__memory_and_sync__08_3_loading_into_lds_directly/check_1.py
- E11 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the assembler's accept/reject and registers dumped by one-wave raw-encoded DS probes, 3 launches each, run again on a second GPU] the gfx950 assembler rejects odd tuples for `ds_read_b64`/`b96`/`b128`, `ds_write_b64`/`b128`, `ds_write2_b64`, `ds_read2_b32`, `ds_read2st64_b32`, `ds_read2_b64`, in VGPRs and AGPRs, and `ds_write2_b32 v0, v1, a2`; on the card `ds_read_b64`/`b96`/`b128` encoded at v41 wrote from v40, `ds_read_b64` at a41 from a40 (64 of 64 lanes); `ds_read2_b32`/`b64` and `ds_write_b64`/`b96`/`b128` at v41 used v41; `ds_write_b32`/`b64` with ACC = 1 stored AGPR contents check: checks/hardware__gfx950__memory_and_sync__12_4_3_reads_and_writes_11_3_1_table_58_ch1/check_1.py
- E12 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, result dwords of one-wave hipcc-built probes against a byte model of the LDS, run again on a second GPU] DS_READ_B64_TR_B16/B8/B4 and DS_READ_B96_TR_B6: 0 dwords off the per-16-lane transpose model on linear and random addresses; EXEC 0xFFFF / 0x5555… / 0xFFFFFFFF / all but lane 0: active lanes 0 dwords off, every inactive-lane dword written with the full-EXEC result (96 / 64 / 64 / 2 for the B64 forms, 144 / 96 / 96 / 3 for B6), plain `ds_read_b64` 0 written; at +1, +2, +4 B the B64_TR forms 0 dwords off the address rounded down to 8 B, B96_TR_B6 at +1 to +12 B 0 off the address rounded down to 16 B, 12-byte-aligned B96 addresses 170 off as given and 0 rounded to 16 B; plain `ds_read_b64` 0 off at the unaligned address; B96_TR_B6 at v[33:35] 0 dwords off v[32:34]; the assembler rejects B64_TR forms at v[1:2] check: checks/hardware__gfx950__memory_and_sync__13_4_4_transpose_reads_11_4_opcodes_224_227/check_1.py
- E13 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, s_memrealtime ticks at the barrier and stale-read counts, 15 readings per arm, run again on a second GPU] 256-thread group, raw `s_barrier`: waves 1–3 sleeping 0, 10 or 40 × `s_sleep 127` then exiting held wave 0 at the barrier 0.12, 34.52, 137.1 µs; with wave 0's 16 HBM loads per lane outstanding wave 1 was held 0.32 µs without and 3.20 µs with `s_waitcnt vmcnt(0)` (ratio 9.6); 16 global stores or 16 `ds_write_b32` per lane before the barrier: 0% stale reads with and without the wait check: checks/hardware__gfx950__memory_and_sync__15_5_barriers_and_scheduling_ch12_05_ch04_4/check_1.py
- E14 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, share of stale lanes over 2048×256 lanes × 20 launches of inline-asm pairs with 0–5 `s_nop` wait states, and the wait states hipcc emits, run again on a second GPU] VALU overwrite of the data VGPRs after `global_store_dwordx4`: 0.232 / 1.27 × 10⁻⁴ / 0 at 0 / 1 / 2 wait states; after `buffer_store_dwordx4` with an inline-constant `soffset`: 0.234 / 1.31 × 10⁻⁴ / 0; with an SGPR `soffset`: 0.0017 / 0 / 0; hipcc emits 5 wait states between `v_readfirstlane` and the `buffer_load` that reads its SGPR check: checks/hardware__gfx950__memory_and_sync__16_6_software_inserted_wait_states_for_memo/check_1.py
- E15 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, share of stale lanes over 2048×256 lanes × 20 launches of inline-asm pairs with 0–5 `s_nop` wait states, run again on a second GPU] `v_readfirstlane` into the SGPR a `buffer_load` takes as `soffset`: 0.533 / 0.527 / 0.525 / 0.334 / 0 / 0 of lanes loaded at the old `soffset` with 0 / 1 / 2 / 3 / 4 / 5 wait states check: checks/hardware__gfx950__memory_and_sync__16_6_software_inserted_wait_states_for_memo/check_1.py
