---
title: CDNA5 ISA — counters and waits, async loads, the Tensor Data Mover, multicast, LDS and barriers on gfx1250
kind: topic
ops: [gemm, moe, attention]
dtypes: [any]
regimes: [any]
gens: [gfx1250]
flydsl: 0.3.2
basis: source-semantics
sources:
  - https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna5-instruction-set-architecture.pdf (CDNA5 ISA reference guide, 27-July-2026)
---

# Memory, data movement and synchronization in the CDNA5 ISA

> From the ISA chapters in `cdna5/`: `chNN` stands for `cdna5/chNN_*.md`, `ch15_NN` for its instruction sections.
> The white paper's cache sizes and rates are in `architecture.md`.

## Route here when
- You are choosing an `S_WAIT_*` or porting an `s_waitcnt`: which counter an instruction uses, in what order it
  retires, the counter's width.
- You are moving a tile from global memory to LDS: async loads, the Tensor Data Mover (TDM), multicast cluster
  loads, and how each reports completion.
- You need LDS capacity, banks, transposing reads, permutes, or a barrier kept in LDS.
- You are synchronizing waves: split, named and cluster barriers, sleep and wake-up, memory monitors.
- You are setting SCOPE, TH or NV on a load or store, or a release/acquire.
- Not here: WMMA operands and hazards → `matrix_core.md`; encodings and operand fields → `lookup.md`.

## 1. Counters and `S_WAIT_*`

One counter a kind of outstanding operation, each with its wait (ch03 §3.1 p.21–22 Table 4; ch05 §5.7.1 p.62–65;
ch15_05). "These counters count instructions, not threads", and issue stalls rather than let one overflow (ch05 §5.7.1
p.62–65).

| Counter (bits) | Incremented by | Retires | Wait (immediate) |
|---|---|---|---|
| LOADcnt (6) | VMEM loads and atomics with return (buffer, global, flat, scratch, image), `GLOBAL_INV`, `CLUSTER_LOAD_B{32,64,128}` | in issue order | `S_WAIT_LOADCNT` (SIMM16[5:0]) |
| STOREcnt (6) | VMEM stores and atomics without return (image, buffer, flat, scratch, global), `GLOBAL_WB`, `GLOBAL_WBINV` | when written at the instruction's SCOPE | `S_WAIT_STORECNT` ([5:0]) |
| DScnt (6) | LDS instructions; the LDS half of every FLAT instruction | in issue order | `S_WAIT_DSCNT` ([5:0]) |
| KMcnt (5) | scalar loads (1 up to a DWORD, 2 above), `S_SENDMSG*`, `S_GET_BARRIER_STATE`, the SCC of a work-group `S_BARRIER_SIGNAL_ISFIRST`, `S_BARRIER_LEAVE` | scalar loads out of order: wait for 0 only | `S_WAIT_KMCNT` ([4:0]) |
| ASYNCcnt (6) | async loads to and stores from LDS, `CLUSTER_LOAD_ASYNC_TO_LDS_*`, `DS_ATOMIC_ASYNC_BARRIER_ARRIVE_B64` | loads in order, stores in order, loads against stores out of order | `S_WAIT_ASYNCCNT` |
| TENSORcnt (6) | each TDM instruction, once | in order among the wave's tensor ops | `S_WAIT_TENSORCNT` |
| XCNT (6) | memory instructions not yet address-translated | VMEM in order, SMEM out of order | `S_WAIT_XCNT` ([5:0]) |

`S_WAIT_LOADCNT_DSCNT` and `S_WAIT_STORECNT_DSCNT` wait on two at once (SIMM16[13:8] for the memory counter, [5:0] for
DS); `S_WAIT_IDLE` waits for every counter to reach zero (ch15_05). The `vmcnt` of an `s_waitcnt` on the earlier CDNA
generations is now LOADcnt and STOREcnt, its `lgkmcnt` DScnt and KMcnt; ASYNCcnt, TENSORcnt and XCNT are new
(`architecture.md` §5).

- **Order** (ch05 §5.7.1–§5.7.1.4 p.62–65): instructions of one type complete in order (scalar loads excepted),
  different types out of order; "It is possible for load-data to be written to VGPRs out-of-order, but the
  counter-decrement still reflects in-order completion." A store followed by an instruction that overwrites its source
  VGPRs needs no wait, nor does a same-address load after a store of the same wave; stores to different addresses are
  not kept in order (p.62; p.64 says the opposite, §7).
- **FLAT** increments DScnt and LOADcnt or STOREcnt, and each half retires on its own: two FLAT loads into the same VGPR
  can complete in the wrong order (ch05 §5.7.1.3 p.64–65). Global instructions "should be used when possible (instead of
  'Flat') as Global does not tie up LDS resources" (ch10).
- **Skipping**: with EXEC = 0, a VMEM instruction is skipped only if LOADcnt, STOREcnt, ASYNCcnt and TENSORcnt are 0
  (FLAT also DScnt); an LDS one only if DScnt is 0 (ch03 §3.2.2.1 p.23).
- **XCNT** must be 0 before an `S_SLEEP` that sleeps forever and before any scalar prefetch (ch05 §5.2 p.49–51; ch08
  §8.5.1 p.121–122).

## 2. Moving a tile into LDS without VGPRs

Three ways to bring global data in without each wave loading it: the async and TDM rows write LDS directly (ch11
§11.1.1 p.157–158 lists them beside the DS instructions), the multicast row loads VGPRs (ch10 §10.7 p.143–144):

| Path | Instructions | Who supplies addresses | Counter | Multicast |
|---|---|---|---|---|
| Async load/store | `GLOBAL_LOAD_ASYNC_TO_LDS_B{8,32,64,128}`, `GLOBAL_STORE_ASYNC_FROM_LDS_B{8,32,64,128}` | each lane: a global address (VADDR, or SGPR base + VGPR offset) and an LDS address (VDST / VSRC) | ASYNCcnt | `CLUSTER_LOAD_ASYNC_TO_LDS_B{32,64,128}` (Table 116 also has `_B8`; §7) |
| Tensor Data Mover | `TENSOR_LOAD_TO_LDS`, `TENSOR_STORE_FROM_LDS` | a descriptor (D#) in SGPRs; no VGPRs, not per lane, EXEC ignored | TENSORcnt | D#.workgroup_mask |
| Multicast to VGPRs | `CLUSTER_LOAD_B{32,64,128}` | as a global load | LOADcnt | M0 mask |

**Async loads and stores** (ch10 §10.8 p.144–146). VGLOBAL encoding, GV mode (64-bit VGPR address) or GVS (SGPR base +
32-bit VGPR offset, scaled by the data size when SO = 1); the 24-bit signed IOFFSET is added to both the global and the
LDS address. Ordering: "Async loads and stores are kept in order with each other when accessing global memory. Async
Loads and stores may access LDS out-of-order (not just between loads & stores, but a pair of loads may write LDS out of
order)." Completion is known through ASYNCcnt; an async load's also through `DS_ATOMIC_ASYNC_BARRIER_ARRIVE_B64`, which
waits for the wave's earlier async loads (§3). An LDS address outside the wave's allocation drops the write (ch03 §3.3.3
p.27–28).

**Tensor Data Mover** (ch10 §10.11 p.148–156; how many a WGP: `architecture.md` §7). Moves a tile of an up-to-5D
tensor between memory and LDS, in parallel with the wave's other work.
- **Descriptor**: group 0 (4 SGPRs: LDS address, 57-bit global address of the tile's start, gather flags), group 1
  (8 SGPRs: data size 1/2/4/8 bytes, workgroup mask, padding, atomic-barrier address, tensor_dim0–1, tile_dim0–2,
  48-bit strides 0–1), groups 2–3 (4 SGPRs each, NULL for a tensor of 2 dimensions or fewer): 12 SGPRs for a 2D
  tile, 20 for up to 5D (*counted*; ch10 Tables 62–65).
- **Bounds**: tensor_dim* bound the tensor; reads past its positive end return zero and writes there are dropped.
- **Padding** (loads only): after every 2^(pad_interval + 1) DWORDs (2 to 256) skip pad_amount + 1 DWORDs (1 to 128) of
  LDS, to break bank conflicts or lay out a transpose (p.149, p.151; Table 63, p.154); tile_dim0 must be a multiple of 4
  bytes (p.155). pad_amount and pad_interval "must both be zero, or must both be non-zero; other values produce
  unpredictable results" (p.151).
- **Iteration** (2D, 3D): `iterate_count` + 1 (up to 256) passes with per-pass global and LDS increments, packing
  every Nth row into consecutive LDS tiles.
- **Gather** (2D only): groups 2–3 carry row indices, up to 16 of 16 bits or 8 of 32 bits an instruction; with a
  store, it scatters. Out-of-bounds handling is correct only for non-decreasing indices.
- **Completion**: TENSORcnt decrements once per instruction; tensor ops of one wave stay in order with each other but
  not with other memory instructions; with `atomic_barrier_enable` the TDM sends `DS_ATOMIC_ASYNC_BARRIER_ARRIVE` to
  an LDS barrier when done (§3). Tensor instructions may not be in a clause. XNACK is retried inside the TDM;
  an XNACK error is returned once for the whole operation and is not "precise" (the wave cannot rewind to it), and
  "MEMVIOL does not cause the TDM to abort" (p.156).

**Multicast cluster loads** (ch10 §10.7 p.143–144, ch02 §2.3 p.19–20). In a cluster (up to 16 work-groups on one SE),
M0[15:0] names the work-groups to receive the data and M0[16] asks for early timeout. Each named work-group is expected
to issue the same load with the same M0, one wave each; data goes out when all have asked or a timeout passes, and late
requesters get a second broadcast. They "bypass (force-miss) the WGP$", stay in order only with loads of the same
counter, and notify only the requesting wave: other waves learn of it through a barrier or an atomic. Outside a cluster
they are plain global loads; M0[15:0] = 0 returns only to the requester.

**Also**: `GLOBAL_LOAD_BLOCK` / `GLOBAL_STORE_BLOCK` and the scratch forms move up to 32 consecutive VGPRs a lane,
masked by M0, as one counted instruction (ch10 §10.6 p.142–143). `GLOBAL_PREFETCH_B8` / `FLAT_PREFETCH_B8` prefetch the
line of each lane's address into every level on a miss (SCOPE 0; a hit in the WGP$ stops it there) or only the L2 (SCOPE
≥ 1); no counter, and no error reaches the wave (ch10 §10.5 p.142), though a non-speculative prefetch's failed
page-table walk is reported to the host (ch04 p.45); `S_PREFETCH_DATA` / `S_PREFETCH_INST` fill the scalar and
instruction caches in 128-byte chunks when MODE.SCALAR_PREFETCH_EN is set (ch08 §8.5 p.121–122).

## 3. LDS

- **Size**: 320 KB (`architecture.md` §2); 64 banks of 4 bytes (ch11 §11.1 p.157–158). A work-group gets 0–320 KB
  in 2,048-byte blocks (ch03 §3.3.4 p.28–29).
- **Bank conflicts**: an indexed or atomic access "can complete in as little as one cycle, or take many more, depending
  upon the number of bank conflicts" (ch11 §11.2 p.158–164). Beyond "subsequent addresses going to different banks"
  (ch01 p.17) and same-bank accesses made serial (p.157), the guide gives no conflict rules (no broadcast, no cycle
  cost); with 64 4-byte banks, 32 lanes reading consecutive DWORDs touch 32 different banks (*counted*).
- **Out of range**: loads return zero (checked per DWORD, or per byte in unaligned mode), the in-range part of a
  store is written; MEMVIOL is reported (ch03 §3.3.4.1 p.28–29). Alignment is forced (B64: 8 bytes, B96/B128: 16) unless
  the alignment mode is "unaligned".
- **Instructions** (ch11 §11.2 p.158–164; ch15_15): `DS_LOAD_{U8,I8,U16,I16,B32,B64,B96,B128}` / `DS_STORE_B8` … `B128`,
  the `_2ADDR` forms (two 8-bit offsets × 4, or × 8 for 64-bit data; `_STRIDE64` × 64 more), `_ADDTID` (address from M0
  and the lane ID), D16 halves; `DS_PERMUTE_B32` / `DS_BPERMUTE_B32` (lane shuffles that need no LDS allocation; byte
  indices, bits [6:2] used); `DS_SWIZZLE_B32`; atomics, 32- and 64-bit, float add, packed F16/BF16 add;
  `DS_LOAD_TR{16,8,6,4}_B*` (transposing loads for WMMA operands, `matrix_core.md` §6).
- **Barriers in LDS** (ch11 §11.2.2 p.161–162): a 64-bit word: pending count [WIDTH−1:0], phase [31:WIDTH], init count
  [47:32], zeros [63:48] (p.161); the count's width configurable (21, 28, 29, 31 or 32 bits).
  `DS_ATOMIC_BARRIER_ARRIVE_RTN_B64` arrives in LDS order (DScnt) and returns the old value;
  `DS_ATOMIC_ASYNC_BARRIER_ARRIVE_B64` arrives only after the wave's earlier async loads have completed (ASYNCcnt), and
  the TDM sends the same arrive when a tensor op with `atomic_barrier_enable` finishes (p.151). When the count runs out
  the barrier decrements the phase and reloads the count from its init count, and sleeping waves of the work-group wake
  (with a 32-bit count there is no phase; p.161); a waiting wave compares its phase with the barrier's. Initialized with
  the thread count, or with the number of transfers to wait for, it lets consumers wait for data without a work-group
  barrier. "It is the shader program's responsibility to prevent the phases from drifting more than '1' apart."

## 4. Barriers between waves and work-groups

Signal and wait are separate instructions (ch05 §5.6 p.54–61): `S_BARRIER_SIGNAL` (or `_ISFIRST`: for a work-group
barrier it returns SCC = 0 or 1 to every signaler, tracked by KMcnt; for a cluster barrier it writes SCC = 1 for the
first wave only and leaves the others' SCC alone, so set SCC = 0 before it; read SCC only after the wait, p.57, p.60;
the instruction's entry disagrees, §7) marks arrival, `S_BARRIER_WAIT` blocks until every member has signaled, so
independent work can go between the two.

| ID | Barrier | Members |
|---|---|---|
| −1 | work-group | all waves of the work-group; completes only once all its waves exist, though waves may signal before (p.54) |
| −2 | work-group trap | trap handler only |
| −3 | cluster | the cluster's work-groups (one signal a work-group) |
| −4 | cluster trap | trap handler only |
| 0 | null | a no-op target |
| 1–16 | named | set by the shader |

- **Named barriers** (ch05 §5.6.2–§5.6.5 p.56–59): a work-group asks at dispatch for 0–16, in groups of 4, out of 64 a
  WGP. A wave sets the member count with `S_BARRIER_INIT` or with `S_BARRIER_SIGNAL` and M0[22:16], joins one named
  barrier at a time (`S_BARRIER_JOIN`) and waits only on the one it joined; `S_BARRIER_LEAVE` removes it and lowers the
  member count. Completion counts signals, not which waves sent them.
- **Cluster barrier** (ch05 §5.6.6 p.60–61): its member count is the number of work-groups. The guide recommends a
  work-group barrier first, then one signal a work-group; every wave of the cluster then waits.
- A work-group of one wave treats work-group barriers as `S_NOP`, a wave outside a cluster treats cluster barriers
  as `S_NOP`. A wave may end instead of signaling; "Waves should not signal then exit".
- **Sleeping** (ch05 §5.2 p.49–51, ch10 §10.10 p.148): `S_SLEEP` (about 64 × N clocks, or until `S_WAKEUP` from the
  work-group), `S_SLEEP_VAR`; `GLOBAL_LOAD_MONITOR_B*` + `S_MONITOR_SLEEP` sleep until the L2 sees the monitored line
  written or evicted (wake-ups can be false: re-read). `S_WAKEUP_BARRIER` wakes the waves waiting on a named barrier
  (ch05 §5.6.3 p.56–57); it is "just a S_WAKEUP", ending an `S_SLEEP` or `S_SLEEP_VAR` (p.50), and does not release a
  wave in `S_BARRIER_WAIT` (p.57). Give the monitor load a SCOPE that makes it miss the L0 and reach the L2 ("The user
  is responsible for setting ISA SCOPE", p.148); `S_MONITOR_SLEEP`'s "forever" value "is unsafe and should not be used"
  (its timeout reaches 8000 clocks).

## 5. Cache scope, temporal hints and NV

- **SCOPE** (ch04 §4.1.1 p.44–46): 0 WGP, 1 SE, 2 DEV, 3 SYS. A cache serves a request locally when the request's scope
  is at most its own, otherwise forwards it. A store retires (STOREcnt) once written at its scope. Release is a
  `GLOBAL_WB` with the scope to publish to, acquire a `GLOBAL_INV`: at scope SE or DEV they act on the WGP$ only, at SYS
  on the L2 too (Table 13).
- **TH** (Tables 10–12): loads RT (default), NT, HT, LU (last use, drop dirty on hit), and near/far mixes NT_RT, RT_NT,
  NT_HT; stores put WB (stay dirty in the far cache) where loads have LU (TH = 3) and NT_WB at 7; for atomics TH[0]
  returns the pre-op value, TH[1] marks non-temporal and TH[2] defers the scope of an atomic without return (TH[0] = 0;
  "cascading", for histograms). An L2 prefetch's (SCOPE > WGP) TH also says whether it is speculative (a failed
  translation drops it silently); a prefetch to the WGP$ is non-speculative (ch04 p.45).
- **NV** (ch04 §4.1.2 p.47–48): non-volatile lines survive a fine-grain WB or INV issued with NV = 0, for data that does
  not change within a dispatch; "'Volatile' is the safer mode".
- **Scalar loads**: same SCOPE field, a 2-bit TH; "SMEM loads of scope==WGP are not coherent with VMEM
  store/atomics" — use scope > 0 to pass data between vector stores and scalar loads (ch04 §4.1.1 p.44–46).

## 6. Clauses, priority and time

- `S_CLAUSE` keeps the next 2–63 same-type instructions on one wave (SIMM16[5:0] + 1, p.51): non-FLAT memory (async ops
  included), FLAT, LDS, or SMEM (ch05 §5.3 p.51–52). Barriers, `TENSOR_*`, SALU and branches may not appear in one;
  `S_DELAY_ALU`, `S_NOP`, `S_WAIT_*CNT`, `S_WAIT_IDLE` and `S_SET_VGPR_MSB` may, but not first. Clauses with VOP3PX2
  WMMAs have their own rules (`matrix_core.md` §3).
- `S_SETPRIO` sets a wave's user priority (0–3), `S_SETPRIO_INC_WG` adds to it for the work-group's waves on the
  same SIMD (ch05 §5.2 p.49–51).
- The `DEALLOC_VGPRS` message frees a wave's VGPRs while it waits for its stores, just before `S_ENDPGM` (ch05 §5.4
  p.52–53).
- Time: `S_GET_SHADER_CYCLES_U64` for shader-clock deltas within a wave; `S_SENDMSG_RTN_B64 … REALTIME` then
  `S_WAIT_KMCNT 0` for a constant-rate clock (typically 100 MHz) across waves (ch03 §3.4.11 p.37–38).

## 7. Gaps and inconsistencies in the guide

- **No numbers**: no latency, bandwidth or queue depth for async loads, the TDM, LDS (beyond §3's "as little as one
  cycle") or the L2, no multicast timeout value ("a configurable timeout"), and no LDS bank-conflict rules beyond those
  of §3.
- **VGPRs**: up to 1,024 a wave (ch03 §3.3.2.3 p.26–27), yet `S_SET_VGPR_MSB` also describes "architectures that only
  allow 512 VGPR allocation", on which MSB[1] makes the reference out of bounds (ch15_05, p.291).
- **Multicast async load sizes**: §10.7 p.143–144 lists `CLUSTER_LOAD_ASYNC_TO_LDS_B{32,64,128}` (p.144); the VGLOBAL
  opcode table (Table 116, p.215) also has `CLUSTER_LOAD_ASYNC_TO_LDS_B8` (opcode 106).
- **Store order**: "Stores from a wave are not kept in order with stores from that same wave when they write to
  different addresses" (p.62) against "stores are ordered against other stores" (p.64). §1 keeps the weaker one.
- **TDM padding**: the descriptor pseudocode adds pad_amount itself (`Laddr += D#.pad_amount`, p.151), Table 63
  encodes it as amount − 1 (p.154); §2 follows the table.
- **Clause types**: the clause type list (p.51–52) names non-FLAT, FLAT, LDS and SMEM, yet the same pages state rules
  for a VALU clause ("If the first instruction in a VALU clause has EXEC==0 …"), and VOP3PX2 clauses have their own
  (p.113).
- **LDS addresses**: 320 KB needs 19 address bits, but the alignment pseudocode masks 16 (`align = 0xffff`, p.29) and
  Table 68 gives `DS_LOAD_ADDTID`'s M0 offset as [15:0] (p.158), while the instruction's entry adds `M0[19 : 0]`
  (p.754).
- **ISFIRST on a cluster barrier**: p.57 and p.60 describe it (SCC = 1 to the first signaler only), while the
  instruction's entry says "BARRIER_ID_CLUSTER_USER is illegal to use with S_BARRIER_SIGNAL_ISFIRST" and its
  pseudocode sets SCC for every signaler (p.269). The context-save flow uses it on the cluster trap barrier (p.61), so
  what p.269 rules out is the user one (−3).
- **Early wake-ups**: `S_WAKEUP` leaves waves that are not sleeping unaffected (p.50), yet STATE_PRIV.SLEEP_WAKEUP
  gives a wave "one credit to skip the next S_SLEEP instruction due to previously receiving a S_WAKEUP or
  S_WAKEUP_BARRIER" (p.30).

## Related
`INDEX.md` · `lookup.md` · `matrix_core.md` · `architecture.md` · `../../gemm/datapath.md`
