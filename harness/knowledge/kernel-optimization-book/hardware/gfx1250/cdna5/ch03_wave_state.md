<!-- page 21 -->

# Chapter 3. Wave State

This chapter describes the state variables visible to the shader program. Each wave has a private copy of this state unless otherwise specified.

## 3.1. State Overview

The table below shows the hardware states readable or writable by a shader program. The registers below are unique to each wave except for TBA and TMA which are shared.

_Table 4. Commonly used Shader Wave State_

|**Abbrev.**|**Name**|**Size**<br>**(bits)**|**Description**|
|---|---|---|---|
|PC|Program Counter|57|Points to the memory address of the next shader instruction<br>to execute. Read/write only via scalar control flow<br>instructions and indirectly using branch._The 2 LSB’s are_<br>_forced to zero._|
|V0-V1023|VGPR|32|Vector general-purpose register. (32 bits per work-item x (32)<br>work-items per wave).|
|S0-S105|SGPR|32|Scalar general-purpose register. All waves are allocated 106<br>SGPRs + 16 TTMPs.|
|LDS|Local Data Share|320kB|Local data share is a scratch RAM with built-in arithmetic<br>capabilities that allows data to be shared between threads in<br>a work-group.|
|EXEC|Execute Mask|64|A bit mask with one bit per thread, that is applied to vector<br>instructions and controls which threads execute and which<br>ignore the instruction.|
|EXECZ|EXEC is zero|1|A single bit flag indicating that the EXEC mask is all zeros.<br>For wave32 it considers only EXEC[31:0].|
|VCC|Vector Condition Code|64|A bit mask with one bit per thread; it holds the result of a<br>vector compare operation or integer carry-out._Physically_<br>_VCC is stored in specific SGPRs._|
|VCCZ|VCC is zero|1|A single-bit flag indicating that the VCC mask is all zeros. For<br>wave32 it considers only VCC[31:0].|
|SCC|Scalar Condition Code|1|Result from a scalar ALU comparison instruction, carry-out<br>or other uses.|
|SCRATCH_BASE|Scratch memory address|57|The base address of scratch memory for this wave. Used by<br>Flat and Scratch instructions. Read-only by user shader;<br>writable by trap handler.|
|M0|Misc Reg|32|A temporary register that has various uses, including GPR<br>indexing and bounds checking.|
|STATUS|Status|32|Shader status bits (read-only).|
|STATE_PRIV|Privileged State|32|Shader state bits writable only by trap handler.|
|MODE|Mode|32|Writable shader mode bits.|
|TRAP_CTRL|Exception Mask|32|Mask of which exceptions cause a trap. Writable only by trap<br>handler; user shader can read.|
|EXCP_FLAG_PRIV|Privileged Exception Flags|32|Mask of exceptions that have occurred. Writable only by trap<br>handler; user shader can read.|

|**Abbrev.**|**Name**|**Size**<br>**(bits)**|**Description**|
|---|---|---|---|
|EXCP_FLAG_USER|User-clearable Exception<br>Flags|32|Mask of exceptions that have occurred. Writable by user<br>shader.|
|TBA|Trap Base Address|57|Holds the program address of the trap handler. Per-VMID<br>register. Bit [63] indicates if the trap handler is present (1) or<br>not (0) and is not considered part of the address (bit[62] is<br>replicated into address bit[63] to form a 64-bit address).<br>Accessed via S_SENDMSG_RTN.|
|TMA|Trap Memory Address|57|Temporary register for shader operations. For example, can<br>hold a pointer to data memory used by the trap handler.|
|TTMP0-TTMP15|Trap Temporary SGPRs|32|16 SGPRs available only to the Trap Handler for temporary<br>storage.|
|LOADcnt|Vector memory load<br>instruction count|6|Counts the number of VMEM load (and atomic with return<br>value) instructions issued but not yet completed.|
|STOREcnt|Vector memory store<br>instruction count|6|Counts the number of VMEM store (and atomic without<br>return) instructions issued but not yet completed.|
|DScnt|LDS instruction count|6|Counts the number of LDS instructions issued but not yet<br>completed.|
|KMcnt|Constant and Message count|5|Counts the number of constant-fetch (scalar memory read),<br>and message instructions issued but not yet completed.|
|ASYNCcnt|Async vector memory<br>instruction count|6|Counts the number of asynchronous loads and stores<br>outstanding but not yet completed.|
|TENSORcnt|Tensor operation instruction<br>count|6|Counts the number of matrix (tensor) transfers outstanding<br>but not yet completed.|
|XCNT|Memory op address<br>translation count|6|Counts the number of memory instructions issued but have<br>not yet translated addresses (responded with XACK or<br>XNACK). Decrements in issue-order for VMEM ops, but out<br>of order for SMEM ops.|

<!-- page 22 -->

## 3.2. Control State: PC and EXEC

### 3.2.1. Program Counter (PC)

The Program Counter is a DWORD-aligned byte address that points to the next instruction to execute. When a wave is created the PC is initialized to the first instruction in the program. _The address is DWORD-aligned so the two LSBs are forced to zero._

There are a few instructions that interact directly with the PC: S_GETPC_B64, S_SETPC_B64, S_CALL_B64, S_RFE_B64, S_ADD_PC_I64, and S_SWAP_PC_I64. These transfer the PC to and from an even-aligned SGPR pair (sign-extended).

Branches jump to (PC_of_the_instruction_after_the_branch + offset*4). _Branches, GET_PC and SWAP_PC are PC relative to the_ **_next_** _instruction, not the current one. S_TRAP, on the other hand, saves the PC of the S_TRAP instruction itself._

During wave debugging the program counter may be read. The PC points to the next instruction to issue. All prior instructions have been issued but may or may not have completed execution.

<!-- page 23 -->

### 3.2.2. EXECute Mask

The Execute mask (64-bit) controls which threads in the vector are executed. Each bit indicates how one thread behaves for vector instructions: 1 = execute, 0 = do not execute. EXEC can be read and written via scalar instructions, and can also be written as a result of a vector-alu compare. EXEC affects: vector-alu, vector-memory, LDS instructions. It does not affect scalar execution or branches.

Wave32 waves use only bits 31:0 and hardware does not act upon the upper bits.

There is a summary bit (EXECZ) that indicates that the entire execute mask is zero. It can be used as a condition for branches to skip code when EXEC is zero. For wave32, this reflects the state of EXEC[31:0].

#### 3.2.2.1. Instruction Skipping: EXEC==0

The shader hardware may skip vector instructions when EXEC==0.

Instructions that are skipped result in the same wave state as if they had executed with EXEC==0: no wave state changes.

Instructions that may be skipped are:

- VALU - skip if EXEC == 0

  - Not skipped if the instruction writes SGPRs/VCC

  - Does not skip WMMA ops

  - This skipping is timing-dependent and might not occur depending on timing after a V_CMPX.

- These are not skipped regardless of EXEC mask value

  - V_NOP, V_PIPEFLUSH, V_READLANE, V_READFIRSTLANE, V_WRITELANE

  - GLOBAL_INV, GLOBAL_WB, GLOBAL_WBINV

- LDS, Memory - typically do not skip

  - VMEM can be skipped only if: EXEC == 0 and LOADcnt / STOREcnt / ASYNCcnt / TENSORcnt == 0

     - FLAT also requires that DScnt==0 to be skipped.

  - LDS can be skipped only if: DScnt==0 and EXEC==0

## 3.3. Storage State: SGPR, VGPR, LDS

### 3.3.1. SGPRs

#### 3.3.1.1. SGPR Allocation and storage

Every wave is allocated a fixed number of SGPRs:

- 106 normal SGPRs

- VCC_LO and VCC_HI (stored in SGPRs 106 and 107)

- 16 Trap-temporary SGPRs, meant for use by the trap handler

<!-- page 24 -->

##### 3.3.1.1.1. VCC

The Vector Condition Code (VCC) is a named SGPR-pair that can be written by V_CMP and integer vector ADD/SUB instructions. VCC is implicitly read by V_ADD_CI, V_SUB_CI, V_CNDMASK and V_DIV_FMAS. VCC is subject to the same dependency checks as any other SGPR.

#### 3.3.1.2. SGPR Alignment

There are a few cases where even-aligned SGPRs are required:

1. any time 64-bit data is used

  - a. this includes moves to/from 64-bit registers, including PC

2. Scalar memory loads when the address-base comes from an SGPR-pair

When a 64-bit SGPR data value is used as a source to a VALU op, it must be even aligned regardless of size. In contrast, when a 32-bit SGPR data value is used as a source to a VALU op, it can be arbitrarily aligned regardless of wave size.

Quad-alignment of SGPRs is required for operations on more than 64-bits, and for the data SGPR when a scalar memory operation (read, write or atomic) operates on more than 2 DWORDs.

When a 64-bit quantity is stored in SGPRs, the LSB’s are in SGPR[n], and the MSB’s are in SGPR[n+1].

It is illegal to use mis-aligned source or destination SGPRs for data larger than 32 bits and results are unpredictable.

#### 3.3.1.3. SGPR Out of Range Behavior

Scalar sources and dests use a 7-bit encoding:

Scalar 0-105=SGPR; 106,107=VCC, 108-123=TTMP0-15, and 124-127={NULL, M0, EXEC_LO, EXEC_HI}.

It is illegal to use GPR indexing or a multi-DWORD operand to cross SGPR regions. The regions are:

- SGPRs 0 - 107 (includes VCC)

- Trap Temp SGPRs

- All other SGPR & Scalar-source addresses must not be indexed and no single operand can reference multiple register ranges.

General Rules:

- Out of range source SGPRs return zero (NULL, M0 or EXEC where not allowed)

- Writes to an out of range SGPR are ignored

TTMP0-15 can only be written while in the trap handler (STATUS.PRIV=1) but can be read by the user’s shader (STATUS.PRIV=0). Writes to TTMPs while outside the trap handler are ignored. SALU instructions that try but fail to write a TTMP also do not update SCC.

- SALU: Above rules apply.

  - WREXEC and SAVEEXEC write the EXEC mask even when the SDST is out-of-range

- VALU: Above rules apply.

<!-- page 25 -->

- VMEM: descriptors (such as S#, T#, V#) must be contained within one region.

  - T# (128b), V# or S#: no possible range violation exists (forced alignment puts all in one range).

  - T# (256b) starting at 104 and extending into TTMPs; or starting at TTMP12 and going past TTMP15 is a violation. If this occurs, force to use S0.

- SMEM ops return data starting in SGPRs/VCC and extending into TTMPs, or starting in TTMPs and extending outside TTMPs becomes out of range.

  - No data gets written to dest-SGPRs that are out-of-range

  - Addr and write-data are aligned and so cannot go out of range, except:

     - Referencing M0, NULL, or EXEC* returns zero, and SMEM loads cannot load into these registers.

- S_MOVREL:

  - Indexing is allowed only within SGPRs and TTMPs, and must not cross between the two. Indexing must stay within the "base" range (the operand type where index==0).

The ranges are: [ SGPRs 0-105 and VCC_LO, VCC_HI ], [ Trap Temps 0-15 ], [ all other values ]

- Indexing must not reach M0, exec or inline constants, the rule is:

  - Base is SGPR: addr > VCC_HI (or if 64-bit operand, addr > VCC_LO)

  - Base is TTMP: addr > TTMP15 (or if B64 if addr > TTMP14)

- If the source is out of range, S0 is used. If the dest is out of range, nothing is written.

### 3.3.2. VGPRs

#### 3.3.2.1. VGPR Allocation and Alignment

VGPRs are allocated in blocks of 16 for wave32, and a shader may have up to 1024 VGPRs. _In other words, VGPRs are allocated in units of (16*32 = 512 DWORDs)._

_A wave may not be created with zero VGPRs._

64-bit operands (source or dest) must be even-VGPR-aligned. This includes both VALU and memory instructions.

A wave may voluntarily deallocate all of its VGPRs via S_SENDMSG. Once this is done, the wave may not reallocate them and the only valid action is to terminate the wave. This can be useful if a wave has issued stores to memory and is waiting for the write-confirms before terminating. Releasing the VGPRs while waiting may allow a new wave to allocate them and start earlier. See the S_SENDMSG instruction messages: Dealloc All VGPRs.

VGPRs beyond 255 can be accessed using VGPR-MSB’s. See: Addressing 1024 VGPRs.

#### 3.3.2.2. VGPR Out of Range Behavior

Given an instruction operand that uses one or more DWORDs of VGPR data: "V"

Vs = the first VGPR DWORD (start) Ve = the last VGPR DWORD (end)

For a 32-bit operand, Vs==Ve; for a 64-bit operand Ve=Vs+1, etc.

<!-- page 26 -->

Operand is out of range if:

- Vs < 0 || Vs >= VGPR_SIZE

- Ve < 0 || Ve >= VGPR_SIZE

V_MOVREL indexed operand out of range if either:

- Index > 1023

- (Vs + M0) >= VGPR_SIZE

- (Ve + M0) >= VGPR_SIZE

Out of range consequences:

- If a dest VGPR is out of range, the instruction is ignored (treat as NOP). _VMEM instructions (including LDS) issue the instruction as if EXEC==0 to keep LOADcnt/STOREcnt/… correct._

- V_SWAP & V_SWAPREL : since both arguments are destinations, if either is out of range, discard the instruction.

  - VALU instructions with multiple destination (e.g. VGPR and SGPR): nothing is written to any GPR

- If a source VGPR is out of range in a VMEM instruction: VGPR0 is used for the out of range VGPR

  - Memory instructions that use a group of consecutive VGPRs that are out of range use VGPR0 for the individual out of range VGPRs.

- If a source VGPR in a VALU instruction is out of range: act as if the instruction’s source field is set to VGPR0. Operands > 32 bits use consecutive VGPRs: V0, V1, V2, …

  - VOPD has different rules: the source address forced to (VGPRaddr % 4).

Instructions with multiple destinations (e.g. V_ADD_CO): if any destination is out of range, no results are written.

#### 3.3.2.3. Waves with up to 1024 VGPRs

Compute waves (wave32) may be allocated up to 1024 VGPRs. Shader instructions can directly access VGPRs 0-255 per wave, and may access VGPRs 256-1023 through a form of VGPR-indexing.

There are 8 MODE register bits associated with each wave that are applied to vector instructions to supply the MSBits of the VGPR address:

- **MODE** . DST, SRC0, SRC1, SRC2

These bits can be set with S_SET_VGPR_MSB (as well as "S_SETREG_B32 MODE") and the updated bits apply to subsequent instructions.

VGPR addresses are computed by taking the 8-bit logical VGPR address from the instruction (ISA), and appending the VGPR_MSBs from this instruction into the MSB position. These bits are ignored for non-VGPR operands, but are applied to V_MOVREL operations.

|**MSB’s[1:0]**|**SRC[8]**|**SRC[7:0]**|**Meaning**|
|---|---|---|---|
|ignored|0|0..0xff|Scalar Operands|
|00|1|0..0xff|VGPR0..255|
|01|1|0..0xff|VGPR256..511|
|10|1|0..0xff|VGPR512..767|
|11|1|0..0xff|VGPR768..1023|

<!-- page 27 -->

```
  S_SET_VGPR_MSB    (SOPP)   immediate[7:0]
        {dst[1:0], src2[1:0], src1[1:0], src0[1:0]} = immediate[7:0]  // 4 sets of "MSBs"
  logicalVgprAddr[9:0] = { MSBs[1:0], ISA[7:0] }.
  This is the address of the first VGPR and sequential VGPRs may cross the 255/256 boundary.
  This logicalVgprAddress is used for out-of-range checking.
```

Instructions with non-standard operands

- FMAAK: uses SRC0 and SRC1 MSBs

- FMAMK: uses SRC0 and SRC2 MSBs

- Accumulation versions of instructions (e.g. V_FMAC) use the DST MSB for both VDST and SRC2

- V_LSHLREV, V_SUBREV: SRC0 and SRC1 apply to the operands in the order in the ISA (before "reversing") e.g. V_LSHLREV_B32 V0VDST, V1SRC0, V2SRC1 // V0 = V2 << V1

DST applies to V0, SRC0 applies to V1, and SRC1 applies to V2.

- Accumulation instructions apply DST to both the destination and one of the source VGPRs

S_SET_VGPR_MSB directly sets bits 9:8 of the VGPR address. When used with 16-bit VGPR-addressing, this means the following range of 16-bit VGPRs can be accessed: { v0..v127.[lh], v256..v383.[lh] }

|**VGPR_OFF**⇒<br>**Encoding**|**DST**|**SRC0**|**SRC1**|**SRC2**|**Not offset:**<br>**VGPRs 0-255**<br>**only**|**Notes**|
|---|---|---|---|---|---|---|
|**VOP1**|VDST|SRC0|-|-|-|-|
|**VOP2**|VDST|SRC0|SRC1|-|-|-|
|**VOPC**|-|SRC0|SRC1|-|-|-|
|**VOP3, VOP3P**|VDST|SRC0|SRC1|SRC2|-|-|
|**VOPD**|VDSTX<br>VDSTY|SRC0X<br>SRC0Y|VSRC1X<br>VSRC1Y|-|-|-|
|**VOPD3**|VDSTX<br>VDSTY|SRC0X<br>SRC0Y|VSRC1X<br>VSRC1Y|VSRC2X<br>VSRC2Y|-|-|
|**VDS**|VDST|ADDR|DATA0|DATA1|-|-|
|**VFLAT,**<br>**VGLOBAL,**<br>**VSCRATCH**|VDST|ADDR|VSRC|-|-|Also used for Async Load<br>to/from LDS|
|**VBUFFER**|VDATA|VADDR|-|-|RSRC|-|
|**VIMAGE**|VDATA|VADDR0|VADDR1|VADDR2|VADDR3-4|Also used for Tensor DMA|

V_WMMA_LD_SCALE ignores VGPR-MSB and instead acts as if they were zero.

### 3.3.3. Memory Alignment and Out-of-Range Behavior

This section defines the behavior when a source or destination GPR or memory address is outside the legal range for a wave. Except where noted, these rules apply to LDS, buffer, global, flat and scratch memory accesses.

Memory, LDS: Loads and Atomics with return:

- If any source VGPR or SGPR is out-of-range, the data value is undefined.

- If any destination VGPR is out-of-range, the operation is nullified by issuing the instruction as if the EXEC

<!-- page 28 -->

mask were cleared to 0.

  - This out-of-range test checks all VGPRs that could be returned (e.g. VDST to VDST+3 for a BUFFER_LOAD_B128)

  - Atomic operations with out-of-range destination VGPRs are nullified: issued, but with EXEC mask of zero.

- Image loads and stores consider DMASK bits when making an out-of-bounds determination.

- _Note: VDST is only checked for lds/mem-atomic that actually return a value._

- Async load to LDS: if the LDS address is out-of-range of the LDS space allocated to this wave or workgroup, the write to LDS is dropped.

VMEM memory alignment rules are defined using the config register: SH_MEM_CONFIG.alignment_mode. This setting also affects LDS, Flat/Scratch/Global operations.

**DWORD** Automatic alignment to multiple of the smaller of element size or a DWORD.

**UNALIGNED** No alignment requirements, except for atomics.

Atomics must be aligned to the data size, or they trigger a MEMVIOL.

### 3.3.4. Local Data Share (LDS)

LDS is a scratch-pad memory allocated to waves or workgroups (in which case it is sometimes referred to as "shared memory"). Waves may be allocated LDS memory, and waves in a work-group all share the same LDS memory allocation. All accesses to LDS are restricted to the space allocated to that wave/work-group.

LDS space is allocated in blocks of 2048 bytes. A wave, or a work-group of waves, may have 0kB - 320kB of LDS space allocated to it. Every SIMD in the WGP can access both LDS and WGP$.

#### 3.3.4.1. LDS Alignment and Out-of-Range

Any DS_LOAD or DS_STORE of any size can be byte aligned if the alignment mode is set to "unaligned". For all other alignment modes, LDS forces alignment by zeroing out address least significant bits.

- 32-bit Atomics must be aligned to a 4-byte address; 64-bit atomics to an 8-byte address, otherwise they return MEMVIOL.

- LDS operations report MEMVIOL if the LDS-address is out of range

Out Of Range

- If the LDS-ADDRESS is out of range (addr < 0 or >= LDS_size):

  - Address is also out of range if the address >= the physical size of LDS (partitioned out of WGP$).

  - Loads return the value zero. For multi-DWORD loads, this is checked per DWORD and when any portion of a DWORD is out of range, it returns zero.

  - Any portion of a store operation that is in range is written to LDS, and stored bytes out of range are discarded

  - For both loads and stores the out of bounds check is performed at byte granularity for UNALIGNED mode, and DWORD granularity for DWORD alignment mode.

- If any source-VGPR is out of range, the value from VGPR0 is used to supply the LDS address or data.

- If the dest-VGPR is out of range, nullify the instruction (issue with EXEC=0)

<!-- page 29 -->

"Native" Alignment in LDS is:

B8: byte aligned B16 or D16: 2 byte aligned B32: 4 byte aligned B64: 8 byte aligned B128 and B96: 16 byte aligned

If the alignment mode is set to "unaligned", the LDS disables its auto-alignment and doesn’t report error for misaligned loads & stores

```
        if (sh_alignment_mode == unaligned)     align = 0xffff
        else if (B32)                           align = 0xfffC
        else if (B64)                           align = 0xfff8
        else if (B96 or B128)                   align = 0xfff0
        LDSaddr = (addr + offset) & align
```

### 3.3.5. Scratch (Private) Memory

Waves may be allocated a block of global memory at wave-launch time that can be used for thread-private data. This memory is private to each thread (although this is not enforced) and memory swizzling is optimized for the case when each thread has the same index into its scratch space.

Scratch memory is allocated with 64-DWORD granularity and may be [0 - (16M-64)] DWORDs per wave.

## 3.4. Wave State Registers

The following registers are accessed infrequently, and are only readable/writable via S_GETREG_B32 and S_SETREG instructions. Some of these registers are read-only, some are writable and others are writable only when in the trap handler ("PRIV").

|**Index**|**Writable?**|**Register**||
|---|---|---|---|
|1|Yes|MODE|Wave mode bits|
|2|No|STATUS|Wave status bits|
|4|PRIV|STATE_PRIV|wave state bits writable by the trap handler (PRIV=1)|
|10|No|PERF_SNAPSHOT_DATA|Data captured during performance snapshot|
|11|No|PERF_SNAPSHOT_PC_LO|PC[31:0] of performance snapshot|
|12|No|PERF_SNAPSHOT_PC_HI|PC[63:32] of performance snapshot|
|15|No|PERF_SNAPSHOT_DATA1|Data captured during performance snapshot|
|16|No|PERF_SNAPSHOT_DATA2|Data captured during performance snapshot|
|17|PRIV|EXCP_FLAG_PRIV|Exception flags writable only by trap handler|
|18|Yes|EXCP_FLAG_USER|Exception flags writable by user|
|19|PRIV|TRAP_CTRL|Trap exception enables; writable only by trap handler|
|20|PRIV|SCRATCH_BASE_LO|user-read only; writable only by trap handler|
|21|PRIV|SCRATCH_BASE_HI|user-read only; writable only by trap handler|
|23|No|HW_ID1|read only._debug only - not predictable values_|
|24|No|HW_ID2|read only._debug only - not predictable values_|

|**Index**|**Writable?**|**Register**||
|---|---|---|---|
|28|No|IB_STS2|Cluster State|

<!-- page 30 -->

### 3.4.1. STATUS register

Status register fields can be read but not written to by the shader. These bits are initialized at wave-creation time or updated during execution.

_Table 5. Status Register Fields_

|**Field**|**Bit**<br>**Pos**|**Description**|
|---|---|---|
|PRIV|5|Privileged mode. Indicates that the wave is in the trap handler. Gives write access to TTMP<br>registers.|
|TRAP_EN|6|Indicates that a trap handler is present. When set to zero, traps are not taken.|
|EXECZ|9|Exec Mask is Zero.|
|VCCZ|10|Vector Condition Code is Zero.|
|IN_WG|11|Wave is a member of a work-group of more than one wave.|
|TRAP|14|Wave is flagged to enter the trap handler as soon as possible.|
|TRAP_BARRIER_<br>COMPLETE|15|Indicates that the trap-barrier has completed but wave has not yet waited on that barrier|
|VALID|16|Wave is valid (has been created and not yet ended)|
|CLUSTER_TRAP_<br>BARRIER_COMPLETE|17|Indicates that the cluster-trap-barrier has completed but wave has not yet waited on that<br>barrier|
|FATAL_HALT|23|Indicates that the wave has halted due to a fatal error:<br>• illegal instruction<br>The difference between halt and fatal_halt is that fatal_halt stops waves even when<br>PRIV=1.|
|NO_VGPRS|24|Indicates that this wave has released all of its VGPRs.|
|IDLE|28|Wave is idle (has no outstanding instructions). Used via register-read to determine if a<br>wave is valid, halted and idle - able to read other wave state.|
|WAVE64|29|Wave is 64 (0 = wave32)|

### 3.4.2. STATE_PRIV register

STATE_PRIV register fields can be read by the user shader and written while in the trap handler (PRIV=1). These bits are initialized at wave-creation time or updated during execution.

_Table 6. STATE_PRIV Register Fields_

|**Field**|**Bit**<br>**Pos**|**Description**|
|---|---|---|
|WG_RR_EN|0|Workgroup Round-robin arbitration requested.|
|SLEEP_WAKEUP|1|The wave has one credit to skip the next S_SLEEP instruction due to previously receiving<br>a S_WAKEUP or S_WAKEUP_BARRIER.|
|BARRIER_COMPLETE|2|has the barrier completed but wave has not yet waited on that barrier|
|NAMED_BARRIER_<br>COMPLETE|3|is the currently joined named barrier complete, but wave has not yet waited|

|**Field**|**Bit**<br>**Pos**|**Description**|
|---|---|---|
|NAMED_BARRIER_ID|8:4|ID (0-16) of the currently joined named barrier|
|SCC|9|Scalar condition code. Used as a carry-out bit. For a comparison instruction, this bit<br>indicates failure or success. For logical operations, this is 1 if the result is non-zero.|
|SYS_PRIO|11:10|Wave priority set at wave creation time. See S_SETPRIO instruction for details. 0 is<br>lowest, 3 is highest priority.|
|USER_PRIO|13:12|Wave’s priority set by shader program itself. See S_SETPRIO instruction for details.|
|HALT|14|Wave is halted or scheduled to halt.<br>HALT can be set by the host via wave-control messages, or by the shader. The HALT bit<br>is ignored while in the trap handler (PRIV = 1). HALT is also ignored if a host-initiated<br>trap is received (request to enter the trap handler).|
|CLUSTER_<br>BARRIER_COMPLETE|16|Indicates that the cluster-barrier has completed but wave has not yet waited on that<br>barrier|
|SCRATCH_EN|18|Indicate that the wave has scratch memory allocated. This bit gets set to 1 if the wave has<br>SCRATCH_BASE initialized; otherwise is zero.|

<!-- page 31 -->

### 3.4.3. MODE register

Mode register fields can be read from, and written to, by the shader through scalar instructions.

_Table 7. Mode Register Fields_

|**Field**|**Bit**<br>**Pos**|**Description**|
|---|---|---|
|FP_ROUND|3:0|Controls round modes for math operations<br>[1:0] Single precision round mode<br>[3:2] Double precision and half precision (FP16) round mode<br>Round Modes: 0=nearest even, 1= +infinity, 2= -infinity, 3= toward zero<br>Round mode affects float ops in VALU, but not LDS or memory.|
|FP_DENORM|7:4|Controls whether floating point denormals are flushed or not.<br>[5:4] Single precision denormal mode<br>[7:6] Double precision and FP16 denormal mode<br>Denormal modes: 2 bits = { allow_output_denorms, allow_input_denorms }<br>0 = flush input and output denorms<br>1 = allow input denorms, flush output denorms<br>2 = flush input denorms, allow output denorms<br>3 = allow input and output denorms<br>Denorm mode affects float ops in: VALU, LDS-atomics (DS ops, not flat).<br>Flat (including those serviced by LDS) and memory atomics ignore this mode and do not<br>flush denorms.|
|DST_VGPR_MSB|13:12|Destination VGPR most-significant-bits|
|SRC0_VGPR_MSB|15:14|Source 0 VGPR most-significant-bits|
|SRC1_VGPR_MSB|17:16|Source 1 VGPR most-significant-bits|
|SRC2_VGPR_MSB|19:18|Source 2 VGPR most-significant-bits|
|FP16_OVFL|23|If set, an overflowed FP16 VALU result is clamped to +/- MAX_FP16 regardless of round<br>mode. WMMA instructions saturate INF based on fp16_ovfl bit, and all other opcodes<br>preserve INF irrespective of fp16_ovfl bit.|
|SCALAR_PREFETCH_EN|24|1 = enable scalar prefetch instructions (both instruction & data); 0 = ignore them<br>(S_NOP).|
|REPLAY_MODE|25|0 = single-VMEM-group mode, 1 = multi-VMEM-group mode|

|**Field**|**Bit**<br>**Pos**|**Description**|
|---|---|---|
|FLAT_SCRATCH_IS_NV|26|0 = use ISA NV bit to indicate if scratch is non-volatile; 1 = force threads falling into<br>scratch space to be non-volatile (override ISA bit).|
|DISABLE_PERF|27|1 = temporarily disable performance counting for this wave.|

<!-- page 32 -->

### 3.4.4. M0 : Miscellaneous Register

There is one 32-bit M0 register per wave and is it used for:

_Table 8. M0 Register Fields_

|**Operation**|**M0 Contents**|**Notes**|
|---|---|---|
|S/V_MOVREL|GPR index|See S_MOVREL and V_MOVREL instructions|
|DS_LOAD_ADDTID_B32<br>DS_STORE_ADDTID_B32|{ 12’h0, lds_offset[19:0] }|offset is in bytes, must be 4-byte aligned|
|S_TTRACEDATA|data[7:0] or [23:0]|output user-defined thread trace data|
|S_SENDMSG / _RTN|varies|sendmsg data. See[SendMessageTypes]|
|Multicast loads|WGP mask|-|
|Various|Temporary data[31:0]|can be used as general temporary data storage|

M0 can only be written by the scalar ALU.

### 3.4.5. NULL

NULL is a scalar source and destination. Reading NULL returns zero, writing to NULL has no effect (write data is discarded).

NULL may be used anywhere scalar sources can normally be used:

- When NULL is used as the destination of an SALU instruction, the instruction executes: SDST is not written but SCC is updated (if the instruction normally updates SCC). Instructions like S_SWAP_PC_I64 with NULL as a DEST still execute, loading zero into the PC and not writing any other result.

- NULL may not be used as an descriptor (V#, T#, S#, etc) unless otherwise noted.

### 3.4.6. SCC: Scalar Condition Code

Many scalar ALU instructions set the Scalar Condition Code (SCC) bit, indicating the result of the operation.

Compare operations: 1 = true Arithmetic operations: 1 = carry out Bit/logical operations: 1 = result was not zero Move: does not alter SCC

The SCC can be used as the carry-in for extended-precision integer arithmetic, as well as the selector for conditional moves and branches.

<!-- page 33 -->

### 3.4.7. Vector Compares: VCC and VCCZ

Vector ALU comparison instructions (V_CMP) compare two values and return a bit-mask of the result, where each bit represents one lane (work-item) where: 1= pass, 0 = fail. This result mask is the Vector Condition Code (VCC). VCC is also set for selected integer ALU operations (carry-out).

These instructions write this mask either to VCC, an SGPR or to EXEC, but do not write to both EXEC and SGPRs. Wave32 writes only the low 32 bits of VCC, EXEC or a single SGPR.

Whenever any instruction writes a value to VCC, the hardware automatically updates a "VCC summary" bit called VCCZ. This bit indicates whether or not the entire VCC mask is zero for the current wave-size. _Wave32 ignores VCC[63:32] and only bits[31:0] contribute to VCCZ._ This is useful for early-exit branch tests. VCC is also set for certain integer ALU operations (carry-out).

The EXEC mask determines which threads execute an instruction. The VCC indicates which executing threads passed the conditional test, or which threads generated a carry-out from an integer add or subtract.

```
S_MOV_B64     EXEC, 0x00000001  // set just one thread active; others are inactive
V_CMP_EQ_B32  VCC, V0, V0    // compare (V0 == V0) and write result to VCC (all bits in VCC are updated)
```

VCC physically resides in the SGPR register file in a specific pair of SGPRs, so when an instruction sources VCC, that counts against the limit on the total number of SGPRs that can be sourced for a given instruction.

Wave32 waves may use any SGPR for mask/carry/borrow operations, but may not use VCC_HI or EXEC_HI.

### 3.4.8. SCRATCH_BASE

SCRATCH_BASE is a 64-bit register that holds a pointer to the base of scratch memory for this wave. For waves that have scratch space allocated, wave-launch hardware initializes the SCRATCH_BASE register with the scratch base address unique to this wave. This register is read-only, except while in the trap handler where it is writable. The value is a byte address and must be 256byte aligned. If the wave has no scratch space allocated, then reading SCRATCH_BASE returns zero.

### 3.4.9. Hardware Internal Registers

These registers are read-only and can be accessed by the S_GETREG_B32 instruction. They return information about hardware allocation and status. These registers are read-only unless otherwise specified.

**HW_ID1**

|**Field**|**Bits**|**Description**|
|---|---|---|
|WAVE_ID|4:0|Wave id within the SIMD.|
|SIMD_ID|9:8|SIMD_ID within the WGP: [0] = CU within WGP, [1] = SIMD within CU.|
|WGP_ID|13:10|Physical WGP ID.|
|SA_ID|16|Shader Array ID|

<!-- page 34 -->

**HW_ID2**

|**Field**|**Bits**|**Description**|
|---|---|---|
|QUEUE_ID|3:0|Queue_ID (also encodes shader stage)|
|PIPE_ID|5:4|Pipeline ID|
|ME_ID|9:8|MicroEngine ID: 0 = reserved, 1 & 2 = ACE compute|
|STATE_ID|14:12|State context ID|
|WG_ID|20:16|Work-group ID (0-31) within the WGP.|
|VM_ID|27:24|Virtual Memory ID|

**IB_STS2**

|**Field**|**Bits**|**Description**|
|---|---|---|
|CLUSTER_ID|9:6|Cluster ID 1..15; 0 = not in a cluster|
|WG_IN_CLUSTER|24:21|Workgroup ID within the cluster: 0..15|

**PERF_SNAPSHOT_DATA**

Note that all PERF_SNAPSHOT registers can only be read by the wave that was snapshot (others read zero). Users should read PERF_SNAPSHOT_PC_HI last, as reading this resets (unlocks) the perf_snapshot registers for the next snapshot to be taken, as does the wave terminating.

|**Field**|**Bits**|**Description**|
|---|---|---|
|VALID|0|1: snapshot data is written & recorded wave is reading it, 0: invalid or recorded<br>wave is not the targeted wave|
|WAVE_ISSUE|1|1: wave issued an instruction on the cycle it was snapshot; 0 = did not issue.|
|INST_TYPE|5:2|Instruction type that was issued or wave wanted to issue:|
||0|VALU|
||1|Scalar|
||2|VMEM|
||3|LDS|
||4|None|
||5|Export|
||6|Message|
||7|Barrier|
||8|Branch not taken|
||9|Branch taken|
||10|Jump|
||11|Other|
||12|None|
||13|Dual VALU|
||14|Flat|
||15|VALU-Matrix|
|NO_ISSUE_REASON|8:6|If an instruction was not issued, why?|
||0|no instructions available|
||1|waiting on ALU dependency|
||2|waiting on s_waitcnt|
||3|did not win arbitration vs. other waves|
||4|sleep|
||5|barrier wait|
||6|other causes|
||7|internal op|
|WAVE_ID|13:9|Wave ID of wave that had snapshot taken|
|Lock Error|14|A snapshot was not taken because the previous snapshot has not yet been read<br>(was locked out).|
|ASYNCcnt|25:20|value of wave’s ASYNCcnt|

|**Field**|**Bits**|**Description**|
|---|---|---|
|TENSORcnt|31:26|value of wave’s TENSORcnt|

<!-- page 35 -->

**PERF_SNAPSHOT_DATA1**

|**Field**|**Bits**|**Description**|
|---|---|---|
|WAVE_CNT|5:0|number of waves active on this CU with this VMID|
|Issued Instruction|16:9|SIMD issued an instruction of these types during the snapshot cycle|
||6|Branch/Message|
||7|Export|
||8|Reserved|
||9|LDS|
||10|Texture/Vmem|
||11|Scalar ALU/mem|
||12|Vector ALU|
|Issued Stalled|24:17|SIMD was stalled from issuing an instruction of these types during the snapshot<br>cycle<br>Same as above, +11.|

**PERF_SNAPSHOT_DATA2**

|**Field**|**Bits**|**Description**|
|---|---|---|
|LOADcnt|5:0|value of wave’s LOADcnt|
|STOREcnt|11:6|value of wave’s STOREcnt|
|DScnt|26:21|value of wave’s DScnt|
|KMcnt|31:27|value of wave’s KMcnt|

**PERF_SNAPSHOT_PC_LO**

|**Field**|**Bits**|**Description**|
|---|---|---|
|PC_LO|31:0|Program counter low bits of wave’s PC at the time of snapshot|

**PERF_SNAPSHOT_PC_HI**

|**Field**|**Bits**|**Description**|
|---|---|---|
|PC_HI|31:0|Program counter high bits of wave’s PC at the time of snapshot|

### 3.4.10. Trap and Exception registers

Each type of exception can be enabled or disabled independently by setting, or clearing, bits in the TRAP_CTRL register. This section describes the registers that control and report shader exceptions.

Trap temporary SGPRs (TTMP*) are privileged for writes - they can be written only when in the trap handler (STATUS.PRIV = 1). TTMPs can be read by the user shader. When the shader is not privileged (STATUS.PRIV==0), writes to these are ignored. TMA and TBA are read-only; they can be accessed through S_SENDMSG_RTN.

When a trap is taken (either user initiated, exception or host initiated), the shader hardware generates an S_TRAP instruction. TRAP_ID in TTMP1 is zero for exceptions, or the S_TRAP ID for S_TRAP instructions. This

<!-- page 36 -->

**loads trap information into a pair of SGPRs:**

```
<wait for outstanding instructions to finish>
{ TTMP1, TTMP0 } = {TrapID[3:0], zeros, PC[56:0]} // TrapID=0 unless the exception is "S_TRAP"
```

**STATUS . TRAP_EN**

This bit tells the shader whether or not a trap handler is present. When one is not present, traps are not taken no matter whether they’re floating point, user or host-initiated traps. When the trap handler is present, the wave may use TTMP0-15 for trap processing.

_If trap_en == 0, all traps and exceptions are ignored except for fatal ones, and S_TRAP is converted by hardware to NOP._

**TRAP_CTRL**

Exception enable mask. Defines which of the sources of exception cause the shader to jump to the trap handler when the exception occurs. 1 = enable traps; 0 = disable traps. MEMVIOL and Illegal-Instruction jump to the trap handler and cannot be masked off.

|**Bit**|**Exception**|**Cause**|**Result**|
|---|---|---|---|
|0|alu_invalid|INVALID: operand is invalid for operation: 0 * inf, 0/0, sqrt(-<br>x), any input is SNaN.|QNaN|
|1|alu_input_denorm|INPUT DENORMAL: one or more operands was subnormal|ordinary result|
|2|alu_float_div0|FLOAT DIVIDE BY ZERO: Float X / 0|correct signed infinity|
|3|alu_overflow|OVERFLOW: The rounded result would be larger than the<br>largest finite number.|Depends on rounding mode.<br>Signed max# or infinity.|
|4|alu_underflow|UNDERFLOW: The exact or rounded result is less than the<br>smallest normal (non-subnormal) representable number.|subnormal or zero|
|5|alu_inexact|INEXACT: The rounded result of a valid operation is different<br>from the infinitely precise result.|Operation result|
|6|alu_int_div0|INTEGER DIVIDE BY ZERO: Integer X / 0|undefined|
|7|addr_watch|ADDRESS WATCH: VMEM or SMEM has witnessed a thread<br>access an 'address of interest'||
|8|trap_on_wave_end|Trap before executing S_ENDPGM||
|9|trap_after_inst|Trap after every instruction (except S_ENDPGM)||

**EXCP_FLAG_PRIV Register**

EXCP_FLAG_PRIV contains flags of which exceptions have occurred. These flags are sticky - they accumulate (logical OR) exceptions as they occur regardless of TRAP_CTRL settings. This register can be written only in the trap handler; the user shader may read it. A few of the bits are status bits that do not trigger a trap.

|**Field**|**Bit Pos**|**Description**|
|---|---|---|
|addr_watch|3:0|Four bits that Indicate if address watch 0, 1, 2 or 3 have been hit.|
|memviol|4|A memory violation has occurred.|
|save_context|5|A bit set by the host command via GRBM (or context-save/restore unit) indicating that this<br>wave must jump to its trap handler and save its context. This bit should be cleared by the<br>trap handler using S_SETREG.|
|illegal_inst|6|An illegal instruction has been detected. If a trap handler is present and the wave is not in<br>the trap handler:jump to the trap handler; Otherwise, send an interrupt and halt.|

|**Field**|**Bit Pos**|**Description**|
|---|---|---|
|host_trap|7|Trap handler has been called to service a host trap._Trap may simultaneously have been_<br>_called to handle other traps as well._|
|wave_start|8|Trap handler has been called before the first instruction of a new wave.|
|wave_end|9|Trap handler has been called after the last instruction of a wave.|
|perf_snapshot|10|Trap handler has been called due to a stochastic performance snapshot|
|trap_after_inst|11|Trap handler has been called due to "trap after instruction" mode|
|xnack_error|12|An XNACK error has occurred (from the address translation cache). This bit may be read<br>and cleared by the trap handler. XNACK-error causes traps (it is not maskable). If an<br>xnack-error occurs inside the trap handler, or no trap handler is present, the wave sends<br>an interrupt and halts.|
|first_memviol_source|31:30|Indicates the source of the first MEMVIOL: 0=instruction cache, 1=SMEM, 2=LDS,<br>3=VMEM.|

<!-- page 37 -->

**EXCP_FLAG_USER Register**

EXCP_FLAG_USER contains flags of which exceptions have occurred. These flags are sticky - they accumulate (logical OR) exceptions as they occur regardless of TRAP_CTRL settings. This register can be written by the user shader. A few of the bits are status bits that do not trigger a trap.

|**Field**|**Bit Pos**|**Description**|
|---|---|---|
|alu_invalid|0|ALU float invalid|
|alu_input_denormal|1|ALU float input denormal|
|alu_float_div0|2|ALU float divide by zero|
|alu_overflow|3|ALU float overflow|
|alu_underflow|4|ALU float underflow|
|alu_inexact|5|ALU float inexact result|
|alu_int_div0|6|Integer divide by zero|
|buffer_oob|30|Buffer Out Of Bounds indicator.<br>Set when a buffer (VBUFFER) instruction requests an address that is out of bounds.<br>Does not cause a trap.|

### 3.4.11. Time

There are two methods for measuring time in the shader:

- "TIME" - measure cycles in shader core clocks (64 bit counter)

- "REALTIME" - measure time based on a fixed frequency, constantly running clock (typically 100MHz), providing a 64bit value.

Shader programs have access to a free-running clock counter in order to measure the duration of portions of a wave’s execution.

The method to read the time is to use: S_GET_SHADER_CYCLES_U64.

This counter is not synchronized across different SIMDs and should only be used to measure time-delta within one wave. Reading the counter is handled through the SALU which has a typical latency of around 8 cycles.

<!-- page 38 -->

#### 3.4.11.1. Fixed-Frequency Time

For measuring time between different waves or SIMDs, or to reference a clock that does not stop counting when the chip is idle, use "REALTIME". Real-time is a clock counter that comes from the clock-generator and runs at a constant speed, regardless of the shader or memory clock speeds. This counter can be read by:

```
    S_SENDMSG_RTN_B64 S[2:3] REALTIME
    S_WAIT_KMcnt == 0
```

## 3.5. Initial Wave State

Before a wave begins execution, some of the state registers including SGPRs and VGPRs are initialized with values derived either from state data, dynamic or derived data (e.g. unique per-wave data). The values are derived from register state and dynamic wave-launch state.

Note that some of this state is common across all waves in a dispatch, and other state is unique per wave.

This section describes what state is initialized per shader stage. Note that as usual in this spec, the shader stages refer to hardware shader stages and these often are not identical to software shader stages. **Shader state that is not explicitly listed as initialized in this section is not initialized.** This includes LDS, VGPRs and SGPRs not listed here as initialized.

### 3.5.1. EXEC initialization

Normally, EXEC is initialized with the mask of which threads are active in a wave. There are, however, cases where the EXEC mask is initialized to zero indicating that this wave should do no work and exit immediately. These are referred to as "Null waves" (EXEC==0) and exit immediately after starting execution.

### 3.5.2. SCRATCH_BASE Initialization

Waves that have scratch memory space allocated to them are initialized with their SCRATCH_BASE register having a pointer to the address in global memory. Waves without scratch have this initialized to zero.

### 3.5.3. SGPR Initialization

SGPRs are initialized based on various SPI_PGM_RSRC* or COMPUTE_PGM_* register settings. Note that only the enabled values are loaded, and they are packed into consecutive SGPRs, skipping over disabled values regardless of the number of user-constants loaded. No SGPRs are skipped for alignment.

The tables below show how to control that values are initialized prior to shader launch.

<!-- page 39 -->

#### 3.5.3.1. Compute Shader (CS)

Compute shaders initialize both user-SGPRs as well as trap-temp SGPRs.

_Table 9._ **CS SGPR Load**

|**SGPR #**|**Description**|**Enable**|
|---|---|---|
|First 0..<br>32 of|User data registers|COMPUTE_PGM_RSRC2.user_sgpr|
|then|{14’h0, ordered_append_term[11:0],<br>work_group_size_in_waves[5:0]}|COMPUTE_PGM_RSRC2.tg_size_en|
|TTMP6|{ flat_NWG[3:0], nwg_z[3:0], nwg_y[3:0], nwg_x[3:0],<br>wg_z[3:0], wg_y[3:0], wg_x[3:0] }|flat_NWG: number of workgroups in the cluster<br>[1..16].<br>NWG_X/Y/Z: number of of workgroups in the<br>cluster in the X, Y or Z dimension [1..16].<br>WG_X/Y/Z: workgroup ID within the cluster in the<br>X, Y or Z dimension.|
|TTMP7|workgroup Grid {Z[15:0], Y[15:0]}|Loaded if GridYZvalid==1|
|TTMP8|{DebugMark[0], GridYZvalid[0],<br>waveIDinGroup[4:0], dispatchIndex[24:0] }|All CS waves init this: DebugMark=0; GridYZvalid<br>indicates if GridY and GridZ are both valid or if<br>neither is valid. dispatchIndex is from<br>compute_dispatch_pkt_addr_lo[24:0]|
|TTMP9|work_group Grid X[31:0]|All CS waves init this.|

TTMP6 is not initialized when not using clusters; TTMP7 is not initialized when GRID is 1-dimensional.

Work-group Grid X, Y, Z are in units of "workgroup-dimension". Every wave in a given workgroup has the same work-group Grid X, Y and Z values. Finding the thread position within the grid is accomplished by:

When clusters are being used, "wg" and "nwg" hold the workgroup in cluster ID and number of workgroups in cluster, and Grid_XYZ are the Cluster ID XYZ (cluster position within grid).

```
thread_id_x = work_group_grid_X * work_group_dim_x + thread_idx_in_workgroup_X (VGPR0)
(similar for Y and Z if exists)
work_group_dim_x/y/z is a compile-time constant.
```

- If the shader references either GridY or GridZ, then both are initialized and GridYZvalid=1; if neither is used by the shader then neither is initialized and GridYZvalid=0.

  - If GridY is valid but GridZ is not, GridZ receives the value of zero.

- If a wave has no scratch space allocated, SCRATCH_BASE == 0

- "wave-id-in-work-group" is a 5 bit index (not x,y,z).

- The dispatch-index is a zero-based index of the 64-byte dispatch packet in the AQL user queue

- The trap handler can determine the dispatch grid dimensions by looking up into in the dispatch packet, referenced by the dispatch-index pointer.

|**Cluster size**|**Workgroup Size**|**ClusterID**|**inWG**|**has Cluster**<br>**Barriers**|**has Workgroup**<br>**Barriers**|
|---|---|---|---|---|---|
|not in cluster|1 wave|0|0|N|N|
||2+ waves|0|1|N|Y|
|1 workgroup|1 wave|>= 1|0|Y|N|
||2+ waves|>= 1|1|Y|Y|

|**Cluster size**|**Workgroup Size**|**ClusterID**|**inWG**|**has Cluster**<br>**Barriers**|**has Workgroup**<br>**Barriers**|
|---|---|---|---|---|---|
|2+ workgroups|1 wave|>= 1|0|Y|N|
||2+ waves|>= 1|1|Y|Y|

<!-- page 40 -->

### 3.5.4. VGPR Initialization

The section shows the VGPRs that may be initialized prior to wave launch.

|**Stage**|**CS**|
|---|---|
|**VGPR0**|{2’b0, Z[9:0], Y[9:0], X[9:0]}<br>X, Y, and Z work-item position within the workgroup. Work-item 0 is at (0,0,0).|
