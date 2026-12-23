<!-- page 134 -->

# Chapter 10. Global, Scratch and Flat Address Space Operations

Flat, Global and Scratch are a collection of VMEM instructions that allow per-thread access to global memory, shared memory and private memory. Unlike buffer and image instructions, these do not use a resource constant.

**Flat** is the most generic of the 3 types where per-thread the address may map to global, private or shared memory. Memory is addressed as a single flat address space where certain memory address apertures map these regions. The mapping from an address to a memory space is is controlled by a set of "memory aperture" base and size registers. Flat load/store/atomic instructions are effectively a simultaneous issue of an LDS and Global instruction at the same time with the same address. The address per-thread is read from the ADDR VGPR and then tested to see in which address space the data exists.

Flat Address Space ("flat") instructions allow load/store/atomic access to a generic memory address pointer that can resolve to any of the following physical memories:

- Global memory

- Scratch ("private")

- LDS ("shared")

- Invalid

- **But not to** : GPRs

**Global** is used when all of the address fall into global memory, not LDS or Scratch. This should be used when possible (instead of "Flat") as Global does not tie up LDS resources. Scratch is similar, but is used to access scratch (private) memory space.

**Scratch** (thread-private memory) is an allocation of memory private to a wave or workgroup in global memory. It can be accessed either via Scratch memory instructions, or using Flat instructions where the address falls into an area of memory defined by the aperture registers. When an address falls in scratch space, additional address computation is automatically performed by the hardware. For waves that are allocated scratch memory space, the 64-bit SCRATCH_BASE register is initialized with the a pointer to that wave’s private scratch memory. Waves that have no scratch memory have SCRATCH_BASE initialized to zero. SCRATCH_BASE is a 64-bit byte address that is implicitly used by Flat and Scratch memory instructions, and can be manually read via S_GETREG_B32.

The instruction specifies which VGPR supplies the address (per work-item), and that address for each work-item may be in any one of those address spaces.

**Instruction Fields**

![](images/x583.png)

![](images/x585.png)

<!-- page 135 -->

![](images/x587.png)

|**Field**|**Size**|**Description**|
|---|---|---|
|OP|8|Opcode:_see next table_|
|VADDR|8|VGPR that holds address or offset. For 64-bit addresses, ADDR has the LSB’s and ADDR+1 has the<br>MSBs. For offset a single VGPR has a 32 bit signed offset.<br>For Flat_*: specifies an address.<br>For Global_* when SADDR is NULL: specifies an address.<br>For Global_* when SADDR is not NULL: specifies an**unsigned**byte offset.<br>For Scratch, specifies a<br>**signed**byte offset if SVE=1|
|VSRC|8|VGPR that holds the first DWORD of store-data. Instructions can use 0-4 DWORDs.|
|VDST|8|VGPR destination for data returned to the shader, either from LOADs or Atomics that return the<br>pre-op value.|
|SCOPE<br>TH|2<br>3|Memory Scope and Memory Temporal Hint. For atomics, TH indicates whether or not to return the<br>pre-op value.<br>See Cache Controls: SCOPE and Temporal-Hint for more information about SCOPE and TH bits.|
|NV|1|Non-Volatile memory access|
|IOFFSET|24|Address immediate offset: 24-bit<br>**signed**<br>byte offset|
|SADDR|7|SGPR that provides an address or offset. To disable use, set this field to NULL. The meaning of this<br>field is different for Scratch and Global.<br>Flat: NULL=Normal addressing; non-NULL=GVS addressing (64-bit address)<br>Scratch: use an SGPR for the<br>**signed**32-bit.<br>Global: use the SGPR to provide a 64-bit unsigned base address and the VGPR provides a 32-bit byte<br>offset.|
|SVE|1|Scratch VGPR Enable<br>When set to 1, scratch instructions include a 32-bit offset from a VGPR;<br>when set to 0, scratch instructions do not use a VGPR for addressing.|
|SCALE_OFFSET<br>(SO)|1|Scale the address-offset GPR by the data size, or not.|

_Table 59. Instructions_

|**Flat**|**Global**|**Scratch**|
|---|---|---|
|FLAT_LOAD_U8|GLOBAL_LOAD_U8|SCRATCH_LOAD_U8|
|FLAT_LOAD_D16_U8|GLOBAL_LOAD_D16_U8|SCRATCH_LOAD_D16_U8|
|FLAT_LOAD_D16_HI_U8|GLOBAL_LOAD_D16_HI_U8|SCRATCH_LOAD_D16_HI_U8|
|FLAT_LOAD_I8|GLOBAL_LOAD_I8|SCRATCH_LOAD_I8|
|FLAT_LOAD_D16_I8|GLOBAL_LOAD_D16_I8|SCRATCH_LOAD_D16_I8|
|FLAT_LOAD_D16_HI_I8|GLOBAL_LOAD_D16_HI_I8|SCRATCH_LOAD_D16_HI_I8|
|FLAT_LOAD_U16|GLOBAL_LOAD_U16|SCRATCH_LOAD_U16|
|FLAT_LOAD_I16|GLOBAL_LOAD_I16|SCRATCH_LOAD_I16|
|FLAT_LOAD_D16_B16|GLOBAL_LOAD_D16_B16|SCRATCH_LOAD_D16_B16|
|FLAT_LOAD_D16_HI_B16|GLOBAL_LOAD_D16_HI_B16|SCRATCH_LOAD_D16_HI_B16|
|FLAT_LOAD_B32|GLOBAL_LOAD_B32|SCRATCH_LOAD_B32|
|FLAT_LOAD_B64|GLOBAL_LOAD_B64|SCRATCH_LOAD_B64|
|FLAT_LOAD_B96|GLOBAL_LOAD_B96|SCRATCH_LOAD_B96|
|FLAT_LOAD_B128|GLOBAL_LOAD_B128|SCRATCH_LOAD_B128|
|FLAT_STORE_B8|GLOBAL_STORE_B8|SCRATCH_STORE_B8|
|FLAT_STORE_D16_HI_B8|GLOBAL_STORE_D16_HI_B8|SCRATCH_STORE_D16_HI_B8|

|**Flat**|**Global**|**Scratch**|
|---|---|---|
|FLAT_STORE_B16|GLOBAL_STORE_B16|SCRATCH_STORE_B16|
|FLAT_STORE_D16_HI_B16|GLOBAL_STORE_D16_HI_B16|SCRATCH_STORE_D16_HI_B16|
|FLAT_STORE_B32|GLOBAL_STORE_B32|SCRATCH_STORE_B32|
|FLAT_STORE_B64|GLOBAL_STORE_B64|SCRATCH_STORE_B64|
|FLAT_STORE_B96|GLOBAL_STORE_B96|SCRATCH_STORE_B96|
|FLAT_STORE_B128|GLOBAL_STORE_B128|SCRATCH_STORE_B128|
|_none_|GLOBAL_LOAD_ADDTID_B32|_none_|
|_none_|GLOBAL_STORE_ADDTID_B32|_none_|
|FLAT_ATOMIC_SWAP_B32|GLOBAL_ATOMIC_SWAP_B32|_none_|
|FLAT_ATOMIC_CMPSWAP_B32|GLOBAL_ATOMIC_CMPSWAP_B32|_none_|
|FLAT_ATOMIC_ADD_U32|GLOBAL_ATOMIC_ADD_U32|_none_|
|FLAT_ATOMIC_ADD_F32|GLOBAL_ATOMIC_ADD_F32|_none_|
|FLAT_ATOMIC_ADD_F64|GLOBAL_ATOMIC_ADD_F64|_none_|
|FLAT_ATOMIC_PK_ADD_F16|GLOBAL_ATOMIC_PK_ADD_F16|_none_|
|FLAT_ATOMIC_PK_ADD_BF16|GLOBAL_ATOMIC_PK_ADD_BF16|_none_|
|FLAT_ATOMIC_SUB_U32|GLOBAL_ATOMIC_SUB_U32|_none_|
|FLAT_ATOMIC_MIN_I32|GLOBAL_ATOMIC_MIN_I32|_none_|
|FLAT_ATOMIC_MIN_U32|GLOBAL_ATOMIC_MIN_U32|_none_|
|FLAT_ATOMIC_MAX_I32|GLOBAL_ATOMIC_MAX_I32|_none_|
|FLAT_ATOMIC_MAX_U32|GLOBAL_ATOMIC_MAX_U32|_none_|
|FLAT_ATOMIC_AND_B32|GLOBAL_ATOMIC_AND_B32|_none_|
|FLAT_ATOMIC_OR_B32|GLOBAL_ATOMIC_OR_B32|_none_|
|FLAT_ATOMIC_XOR_B32|GLOBAL_ATOMIC_XOR_B32|_none_|
|FLAT_ATOMIC_INC_U32|GLOBAL_ATOMIC_INC_U32|_none_|
|FLAT_ATOMIC_DEC_U32|GLOBAL_ATOMIC_DEC_U32|_none_|
|FLAT_ATOMIC_MIN_NUM_F32|GLOBAL_ATOMIC_MIN_NUM_F32|_none_|
|FLAT_ATOMIC_MAX_NUM_F32|GLOBAL_ATOMIC_MAX_NUM_F32|_none_|
|FLAT_ATOMIC_MIN_NUM_F64|GLOBAL_ATOMIC_MIN_NUM_F64|_none_|
|FLAT_ATOMIC_MAX_NUM_F64|GLOBAL_ATOMIC_MAX_NUM_F64|_none_|
|FLAT_ATOMIC_SWAP_B64|GLOBAL_ATOMIC_SWAP_B64|_none_|
|FLAT_ATOMIC_ADD_U64|GLOBAL_ATOMIC_ADD_U64|_none_|
|FLAT_ATOMIC_SUB_U64|GLOBAL_ATOMIC_SUB_U64|_none_|
|FLAT_ATOMIC_MIN_I64|GLOBAL_ATOMIC_MIN_I64|_none_|
|FLAT_ATOMIC_MIN_U64|GLOBAL_ATOMIC_MIN_U64|_none_|
|FLAT_ATOMIC_MAX_I64|GLOBAL_ATOMIC_MAX_I64|_none_|
|FLAT_ATOMIC_MAX_U64|GLOBAL_ATOMIC_MAX_U64|_none_|
|FLAT_ATOMIC_AND_B64|GLOBAL_ATOMIC_AND_B64|_none_|
|FLAT_ATOMIC_OR_B64|GLOBAL_ATOMIC_OR_B64|_none_|
|FLAT_ATOMIC_XOR_B64|GLOBAL_ATOMIC_XOR_B64|_none_|
|FLAT_ATOMIC_INC_U64|GLOBAL_ATOMIC_INC_U64|_none_|
|FLAT_ATOMIC_DEC_U64|GLOBAL_ATOMIC_DEC_U64|_none_|
|FLAT_ATOMIC_COND_SUB_U32|GLOBAL_ATOMIC_COND_SUB_U32|_none_|
|_(Supports only "return preOp")_|_(Supports only "return preOp")_||
|_none_|GLOBAL_ATOMIC_SUB_CLAMP_U32<br>_(Supports only "return preOp")_|_none_|
|_none_|GLOBAL_ATOMIC_ORDERED_ADD_<br>B64<br>_(Supports only "return preOp")_|_none_|

<!-- page 136 -->

<!-- page 137 -->

|**Flat**|**Global**|**Scratch**|
|---|---|---|
|_none_|GLOBAL_INV|_none_|
|_none_|GLOBAL_WB|_none_|
|_none_|GLOBAL_WBINV|_none_|

## 10.1. Instructions

### 10.1.1. FLAT

The Flat instruction set consists of loads, stores and memory atomic operations. Flat instructions do not use or a resource constant (V#), but they make use of wave state (SCRATCH_BASE) that holds scratch-space information in case any threads' address resolves to scratch space. See Scratch section below.

Flat instructions are executed as both an LDS and a Global instruction, and so Flat instructions increment both LOADcnt (or STOREcnt) and DScnt and are not considered done until both have been decremented. Loads, atomics-with-return and GLOBAL_INV are tracked with LOADcnt. Stores, atomics-without-return, GLOBAL_WB and GLOBAL_WBINV are tracked with STOREcnt.

When the address from a Flat instruction falls into scratch (private) space, a different ("swizzled") addressing mechanism is used. The address (per thread) points to the memory space for a specific DWORD of scratch data owned by this thread. The hardware maps this address to the actual memory address that holds data for all of the threads in the wave. Flat atomics that map into scratch: 4-byte atomics are supported, and 8-byte atomics return MEMVIOL.

The wave calculates the address in flat memory space, incorporating the SCRATCH_BASE when accessing directly into scratch memory. The aperture check occurs on the final memory address, with invalid addresses being routed to the vector-memory-cache. The "aperture check" is performed after IOFFSET is added into the address. See Aperture Check.

For threads whose address fall into LDS space, the only address check applied is: Out of bounds = Logical_ADDR[31:0] >= Wave_allocated_LDS

If the thread is not out of bounds, the address is mapped into LDS space by discarding upper address bits. This means many virtual addresses may map to the same physical LDS storage.

**Ordering**

Flat instructions may complete out of order with each other. If one Flat instruction finds all of its data in WGP-cache, and the next finds all of its data in LDS, the second instruction might complete first. If the two fetches return data to the same VGPR, the result is unknown (order is not deterministic). Flat instructions decrement LOADcnt and STOREcnt in order for the threads that went to global memory and those are in order with other scratch, global, and buffer instructions. For stores and atomics-without-return, STOREcnt is used instead of LOADcnt and is not ordered with LOADcnt. Separately each Flat instruction increments and decrements DScnt. This is out-of-order with the LOADcnt/STOREcnt path but is in-order with other DS (LDS) instructions. Since the data for a Flat load can come from either LDS or the cache, and because these units have different latencies, there is a potential race condition with respect to the LOADcnt/STOREcnt and DScnt counters. Note that while the LOADcnt/STOREcnt/DScnt are decremented in-order, VGPRs may be written in any order. Any use of S_WAIT_*CNT after a Flat instruction must consider both LOADcnt/STOREcnt and also DScnt.

<!-- page 138 -->

**Global Shared Scratch :**

In high-level programming languages, pointers to stack-allocated variables can be passed between threads. On CDNA5 devices, stack-allocated variables can be stored in swizzled scratch memory. **Global Shared Scratch** allows waves to pass pointers to data in scratch space to each other. Scratch memory is commonly used to store the program stack and it is desirable to be able to share data in the swizzled scratch space. Shaders access scratch memory in one of two ways:

**Scratch_* instructions**

32-bit address thread-local stack offset. Scratch instructions can only reference a wave’s own scratch space. Hardware swizzles the addresses and adds SCRATCH_BASE and thread ID.

**Flat_* instructions**

64-bit address. Flat instructions take pointers to scratch space and can reference any wave’s data but have no specific way to access just the wave’s own scratch space. If it falls into the scratch aperture, hardware treats it as a thread-local stack offset and applies the same translation as for SCRATCH_*.

Scratch addressing is based off of a 4-byte swizzle pattern (4-byte element size), so only pointers to DWORDs are supported, and does not allow 8-byte atomics in flat-scratch space. An 8-byte atomic landing in this space returns MEMVIOL and fails to execute.

### 10.1.2. Global

Global operations transfer data between VGPR and global memory. Global instructions are similar to Flat, but the programmer is responsible to make sure that no threads access LDS or private space. Because of this, no LDS bandwidth is used by global instructions. Since these instructions do not access LDS, only LOADcnt (or STOREcnt) is used, not DScnt.

Global includes two instructions that do not use any VGPRs for addressing, just SGPRs and IOFFSET:

- GLOBAL_LOAD_ADDTID_B32

- GLOBAL_STORE_ADDTID_B32

### 10.1.3. Scratch

Scratch instructions are similar to global but they access a private (per-thread) memory space that is swizzled. Because of this, no LDS bandwidth is used by scratch instructions. Scratch instructions also support multi-DWORD access and mis-aligned access (although mis-aligned is slower).

Since these instructions do not access LDS, only LOADcnt (or STOREcnt) is used, not DScnt. It is not possible for a scratch instruction to access LDS, and so no error checking is done (and no aperture check is performed).

## 10.2. Addressing

Global, Flat and Scratch each have their own addressing modes. Flat addressing is a subset of the global and scratch modes. 64-bit addresses are stored with the LSB’s in the VGPR at _ADDR_ , and the MSBs in the VGPR at _ADDR_ +1.

There are 4 distinct shader instructions:

<!-- page 139 -->

- Global

- Scratch

- LDS

- Flat - based on per-thread address (VGPR), can load/store: global memory, LDS or scratch memory.

These instructions support multiple different addressing modes, combining per-thread, per-wave, and constant values to form a final address.

Shaders often use VALU instructions to compute simple memory addresses where there offset is a multiple of the data-payload size ("element size"). Scratch, Global and Flat instructions can perform this multiply automatically for small element sizes using the SCALE_OFFSET ISA bit. For Global, SCALE_OFFSET applies only to the "GVS" addressing mode, and not to GT or GV modes. For Scratch, SCALE_OFFSET applies only to "SV" and "SVS" modes, and not SS or ST modes. SCALE_OFFSET is ignored by unsupported addressing modes (treat as if "ScaleFactor" = 1). In the equations below, **ScaleFactor** is determined by:

```
  ScaleFactor = ISA.SCALE_OFFSET == 0 ? 1 : InstructionDataSize(bytes)
     InstructionDataSize = 1 for 8-bit data, 2 for 16-bit data, 4 for 32-bit, etc. up to 16 for 128-bits
```

_Table 60. Selecting Addressing Mode_

|**Instruction Type**|**Instruction Modes**|**SVE**|**SADDR**|
|---|---|---|---|
|**Scratch**|SV|1|NULL|
||SS|0|**!**NULL|
||ST|0|NULL|
||SVS|1|**!**NULL|
|**Flat and Global**|GVS|ignored|**!**NULL|
||GV|ignored|NULL|
||GT|Global only: Indicated by opcode||
|**LDS**|LDS|Indicated by opcode||

|**Global Addressing**||
|---|---|
|**GV**|mem_addr = VGPR<sub>U64</sub> + IOFFSET<sub>I24</sub>|
|**GVS**|mem_addr = SGPR<sub>U64</sub> + ( VGPR<sub>I32</sub> * ScaleFactor ) + IOFFSET<sub>I24</sub>|
|**GT**|mem_addr = SGPR<sub>U64</sub> + IOFFSET<sub>I24</sub> + ThreadID*4|

|**LDS Addressing (DS ops)**||
|---|---|
|**LDS**|LDS_ADDR = VGPR_addr<sub>U32</sub> + IOFFSET<sub>U16</sub><br>_LDS address is relative to the LDS space allocated to this wave._|

|**Scratch Addressing**||
|---|---|
|**SV**|mem_addr = SCRATCH_BASE<sub>U64</sub> + SWIZZLE(VGPR_offset<sub>I32</sub> * ScaleFactor + IOFFSET<sub>I24</sub>, ThreadID)|
|**SS**|mem_addr = SCRATCH_BASE<sub>U64</sub> + SWIZZLE(SGPR_offset<sub>I32</sub> + IOFFSET<sub>I24</sub>, ThreadID)|
|**SVS**|mem_addr = SCRATCH_BASE<sub>U64</sub> + SWIZZLE(SGPR_offset<sub>I32</sub> + VGPR_offset<sub>I32</sub> * ScaleFactor + IOFFSET<sub>I24</sub>,<br>ThreadID)|
|**ST**|mem_addr = SCRATCH_BASE<sub>U64</sub> + SWIZZLE(IOFFSET<sub>I24</sub>, ThreadID)|

The combined offsets inside SWIZZLE() must result in a non-negative number.

The offset value from SGPRs and VGPRs are **signed** 32-bit byte offsets.

IOFFSET: In Scratch ST mode, the IOFFSET must be aligned to the payload size: 4 byte aligned for 1-DWORD, 16-byte aligned for 4-DWORD.

<!-- page 140 -->

For reference, BUFFER_LOAD when using swizzled-addressing is:

```
BUFFER_LOAD: Addr = T#.base + Soffset + swizzle( (Vidx + TID) * stride + Ioff + Voff)
```

|**Flat Addressing**||
|---|---|
||Flat instructions may use one of these addressing modes: GVS, GV. Aperture test on the address<br>determines: Global/LDS/Scratch per thread.|
|Normal (GV)|addr[63:0] = VGPR<sub>U64</sub> + IOFFSET<sub>I24</sub>|
|GVS Mode|addr[63:0] = SGPR<sub>U64</sub> + (VGPR<sub>I32</sub> * ScaleFactor) + IOFFSET<sub>I24</sub>|

Next the aperture check is performed on each thread to determine which memory space it falls into, using "ADDR" from the previous table:

```
    Aperture check, given 64-bit address from VGPR:
        isLDS     = (ADDR[63:32] == { SH_MEM_BASES.SHARED_BASE[15:0], 16'b0000 }
        isScratch =  ADDR[63:58]  ==  SH_MEM_BASES.PRIVATE_BASE[15:10]
        isHole    =  ADDR[63:56]  != (all zeros or all ones) && !isLDS && !isScratch
        isGlobal  = !isLDS && !isScratch && !isHole
```

See Memory Aperture Query for the definition of the aperture ranges.

Depending on which memory space each thread falls into a different addressing calculation applies:

|**Aperture**|**Address Calculation**|
|---|---|
|GLOBAL|mem_addr = addr|
|SCRATCH|addr[57]==0: mem_addr = {addr[51:2], addr[56:52], addr[1:0]}     // Wave32 space|
|LDS|LDS_ADDR.U32 = addr[31:0]<br>LDS address math is truncated and may wrap around without being detected as out-of-range.<br>The only range check is: LDS_ADDR.U32 < LDS_SIZE (space allocated to wave), with the<br>LDS_ADDR zero-extended (not sign-extended) for the range-check.|
|Hole|Memory Violation|

### 10.2.1. Global Shared Scratch Addressing

Scratch space can be accessed directly by other waves using Flat instructions. The aperture range for flat address mapping into scratch space is shown below:

<!-- page 141 -->

![](images/x612.png)

Software must ensure that no allocations are mapped near the signed virtual address 0: no allocations can be mapped in the range [-2<sup>38</sup> , 2<sup>38</sup> ).

Hardware provides shaders the ability to read FLAT_SCRATCH_BASE as a source operand in ALU instructions - a per-wave constant provides the Flat address that maps to this wave’s scratch memory. This value is derived from "SCRATCH_BASE" which is the pointer to the virtual address of scratch space allocated to this wave (initialized at wave launch). When used as a 64-bit operand, FLAT_SCRATCH_BASE_LO produces all 64 bits of FLAT_SCRATCH_BASE.

```
  FLAT_SCRATCH_BASE = wave32 ?
      {SH_MEM_BASES.PRIVATE_BASE[63:58], 1’b0, 5’b0, SCRATCH_BASE[56:7], 2’b0} :
      {SH_MEM_BASES.PRIVATE_BASE[63:58], 1’b1, 6’b0, SCRATCH_BASE[56:8], 2’b0}
  FLAT_SCRATCH_BASE_LO = FLAT_SCRATCH_BASE[31:0]
  FLAT_SCRATCH_BASE_HI = FLAT_SCRATCH_BASE[63:32]
```

## 10.3. Memory Error Checking

Both Cache and LDS can report that an error occurred due to a bad address. This can occur due to:

- Invalid address (outside any aperture)

- Write to read-only global memory address (page is read-only)

- Misaligned data (scratch accesses may be misaligned)

- Out-of-range address:

  - LDS access with an address outside the range: [ 0, LDS_SIZE-1 ]

The policy for threads with bad addresses is: stores outside this range do not store a value, and reads return zero. The aperture check for invalid address occurs before adding any address offsets - it is based only on the base address; the other checks are performed after adding the offsets.

Addressing errors from either LDS or VMEM set the wave’s MEMVIOL bit, and also causes an exception (trap).

<!-- page 142 -->

## 10.4. Data

Flat instructions can use from zero to four consecutive DWORDs of data in VGPRs and/or memory. The DATA field determines which VGPR(s) supply source data (if any) and the VDST VGPRs hold return data (if any). There is no data-format conversion performed.

"D16" instructions use only 16-bit of the VGPR instead of the full 32bits. "D16_HI" instructions read or write only the high 16-bits, while "D16" use the low 16-bits.

## 10.5. VMEM Prefetch Instructions

These two instructions can be used to prefetch data into the WGP-cache or L2-cache:

**FLAT_PREFETCH_B8** null, V0, #inst_offset, Scope, Temporal **GLOBAL_PREFETCH_B8** null, V0, #inst_offset, Scope, Temporal

The SCOPE field is used to control which cache is prefetched in to:

- Scope = 0 (WGP)

  - Pulls in at all cache levels on miss

  - If it hits in WGP cache, then it may not be in higher-level caches (prefetch stops here on a hit)

- Scope = 1 (SE) or 2 (DEV)

  - Does not prefetch into WGP, but brings it into the GL2

- Scope = 3 (SYS)

  - Does not prefetch into WGP, but brings it into the GL2

Common Rules:

- Specifies 1 byte per lane to prefetch (bytes avoid any data alignment issues; fetches entire cacheline).

- Every lane enabled by EXEC mask prefetches the address specified by that lane.

- 1-2 source VGPRs are used to supply the address per lane: Global supports GV or GVS (not GT) modes

- Does not return any data to the wave or its VGPRs

- No errors or completion status is returned to the wave (LOADcnt is not incremented/decremented).

- Scope and temporal ISA bits affect caching in the usual ways (same as a GLOBAL_LOAD).

- The Flat version of the instruction does nothing for lanes that map to LDS memory.

## 10.6. Block VGPR Load & Store

These instructions can be used to efficiently move consecutive blocks of up to 32 VGPRs to and from memory:

|**GLOBAL_LOAD_BLOCK**|VDST, VADDR, SADDR, IOFFSET, (M0)|
|---|---|
|**GLOBAL_STORE_BLOCK**|VSRC, VADDR, SADDR, IOFFSET, (M0)|
|**SCRATCH_LOAD_BLOCK**|VDST, VADDR, SADDR, IOFFSET, (M0)|
|**SCRATCH_STORE_BLOCK**|VSRC, VADDR, SADDR, IOFFSET, (M0)|

Data is transferred from consecutive VGPRs to consecutive DWORDs in memory (per thread), with the option of skipping some VGPRs (but still skipping the memory location - not compacted in memory).

<!-- page 143 -->

The instruction fields are identical to Scratch and Global instructions except for the use of M0 to carry a bitmask of which VGPRs to load/store (1) or skip (0). The LSB of M0 is for the first VGPR.

GLOBAL_LOAD and GLOBAL_STORE support the "GV" and "GVS" addressing modes, but not "GT"; SCRATCH_LOAD and SCRATCH_STORE support the "SS", "SV" and "SVS" addressing modes, but not "ST".

The block load/store addresses memory _as if_ the IOFFSET field was incremented by 4 bytes for each VGPR, regardless of whether it was actually transferred or not (based on M0 bits).

Block loads must not load data into their own source VGPRs.

```
    for (n = 0..31)
        if (M0[n])
            load/store using IOFFSET and VGPR[vdst/vdata + n]
        IOFFSET += 4 bytes
```

_If M0==0, no data is transferred._

The entire block load/store is tracked with LOADcnt or STOREcnt: increments 1 for the entire block transfer, and decrements when the block transfer has completed.

### 10.6.1. Error Handling

Out-of-range address VGPRs follow the same rules as Global and Scratch.

Out-of-range dest VGPRs for loads:

each DWORD of the instruction is individually checked for out-of-range. Those that are in-range execute normally, and those that are out-of-range are ignored.

Out-of-range VSRC VGPRs for stores:

each DWORD of the instruction is individually checked for out-of-range. Those that are in-range supply data as specified, and those out of range read data from VGPR0.

## 10.7. Multicast Load

In GEMM applications, it is common to have multiple workgroups request the same data from memory. Multicast loads allow a single wave to request that data be loaded from memory and broadcast to multiple WGP’s in the same cluster.

Workgroups in a cluster are each assigned a workgroup-ID-within-cluster ID ("WGinCluster") with a value between 0 and the number of workgroups in the cluster, minus 1. Each wave in the workgroup is initialized with the WGinCluster for its workgroup. A multicast load specifies as a mask which workgroups within the cluster should receive the data from this load.

Each workgroup identified by the mask in the cluster is expected to make the same memory request (one wave per workgroup), and when they have all requested (or a configurable timeout occurs), data is returned to the waves which made requests. If some workgroups request but not all before the timeout, then only the waves which have requested receive the broadcast load. If the remaining workgroups request later, they receive a

<!-- page 144 -->

separate broadcast load targeted to only them.

Multicast loads bypass (force-miss) the WGP$ regardless of SCOPE/Temporal bits.

**Multicast Load Instructions**

|**Instruction**|**Dependency Counter**|
|---|---|
|CLUSTER_LOAD_B{32,64,128}|LOADcnt|
|CLUSTER_LOAD_ASYNC_TO_LDS_B{32,64,128}|ASYNCcnt|

These multicast load instructions work like GLOBAL loads (can be "GV" or "GVS" variants) except that they also use M0 to deliver the multicast mask and timeout control (see below).

The workgroup mask is specific in M0 and each bit corresponds to a workgroup:

- M0[0]: 1 = broadcast result to workgroup 0 within the cluster; 0 = workgroup 0 does not receive the data

- M0[1]: 1 = broadcast result to workgroup 1 within the cluster; 0 = workgroup 1 does not receive the data

- etc.

- M0[16]: 1 = early timeout (return data as soon as cache supplies it to whichever waves have requested), 0 = use standard timeout.

Each wave requesting the same data should have the same value in M0. _Without this, the loads may not be combined and instead return individually._

If M0[15:0] == 0, this is treated as a non-Cluster-multicast load: return only to the requesting WGP (it is not treated as "do not return to any wave").

Each requesting wave is notified of "done" (decrements LOADcnt or ASYNCcnt).

_If these cluster loads are used when not in a cluster, they are downgraded to global loads._

**Instruction Ordering**

Multicast loads can either be "normal" (return to VGPRs) or "async" (return to LDS). Multicast loads which return to VGPRs write to the VGPRs of each requesting wave; multicast loads which return to LDS write directly into LDS which can be read by all waves in the workgroup. This affects which memory-dependency counter is used and ordering of completion. Only the requesting wave is informed when the load completes; other waves can be informed of the completion via barriers or memory atomics initiated from the requesting wave.

Multicast Cluster-loads are kept in order with other loads which use the same memory-dependency counter (LOADcnt or ASYNCcnt), but are not ordered with other types of instructions.

## 10.8. Asynchronous Memory Load and Store

Asynchronous load and store instructions transfer data between cache/memory and LDS. No data is loaded into VGPRs or stored from VGPRs, but addresses are supplied by VGPRs (and optionally SGPRs).

**Order:**

Async loads and stores are both tracked with the memory dependency counter: **ASYNCcnt** . Async loads and stores are kept in order with each other when accessing global memory. Async Loads and stores may access LDS out-of-order (not just between loads & stores, but a pair of loads may write LDS out of order). Async loads

<!-- page 145 -->

return "done" (decrement ASYNCcnt) in order, and stores return done in order with other stores, but loads vs. stores return "done" out of order.

The shader checks for completion of these instructions with: **S_WAIT_ASYNCCNT** . ASYNCcnt is also used for DS_ATOMIC_ASYNC_BARRIER_ARRIVE_B64 and is kept in-order with async-loads.

**Instruction Fields**

These instructions use the VGLOBAL instruction encoding:

![](images/x585.png)

|**Field**|**Size**|**Description**|
|---|---|---|
|OP|8|GLOBAL_LOAD_ASYNC_TO_LDS_B{8,32,64,128}<br>GLOBAL_STORE_ASYNC_FROM_LDS_B{8,32,64,128}|
|VADDR|8|VGPR that holds the global memory address or offset for both loads and stores. For 64-bit addresses,<br>ADDR has the LSB’s and ADDR+1 has the MSBs. For offset a single VGPR has a 32 bit unsigned offset.<br>For GLOBAL_* when SADDR is NULL: specifies an address.<br>For GLOBAL_* when SADDR is not NULL: specifies an**unsigned**byte offset.|
|VSRC|8|Supplies the LDS address for STOREs.|
|VDST|8|Supplies the LDS address for LOADs.|
|SCOPE|2|Memory Scope|
|TH|3|Memory Temporal Hint|
|IOFFSET|24|Address immediate offset: 24-bit**signed**byte offset|
|SADDR|7|Scalar SGPR that provides an address of offset. To disable use, set this field to NULL. Use the SGPR to<br>provide a 64-bit unsigned base address and the VGPR provides a 32-bit byte offset.|
|SVE|1|Unused - set to zero.|
|SO|1|1 = Scale the address-offset GPR by the data size (apply the scaleFactor); 0 = do not apply scaleFactor.|

### 10.8.1. Addressing

These instructions use the global "GV" and "GVS" modes.

- GV: global_mem_addr = INST_OFFSET + VADDR[63:0]

- GVS: global_mem_addr = INST_OFFSET + SADDR[63:0] + VADDR[31:0]

```
GLOBAL_LOAD_ASYNC_TO_LDS_B{8,32,64,128} :
    GV addressing:
        for lane in 0 .. nlanes-1 // WAVE32=32
            for byte in 0 .. nbytes-1 // B8=1,B32=4,B64=8,B128=16
                LDS[VGPR[VDST][lane] + byte + INST_OFFSET] =
                  GLOBAL_MEMORY[VGPR[VADDR][lane] + INST_OFFSET + byte];
    GVS addressing:
        for lane in 0 .. nlanes-1 // WAVE32=32
            for byte in 0 .. nbytes-1 // B8=1,B32=4,B64=8,B128=16
                LDS[VGPR[VDST][lane] + byte + INST_OFFSET] =
                GLOBAL_MEMORY[(VGPR[VADDR][lane] * ScaleFactor) + SGPR[SADDR] + INST_OFFSET + byte];
GLOBAL_STORE_ASYNC_FROM_LDS_B{8,32,64,128} :
    GV:
       for (thread = 0..31 or 63)
           for (dword = 0 .. 3)
                GLOBAL_MEMORY[VGPR[VADDR][lane] + INST_OFFSET + byte] =
                  LDS[VGPR[VSRC][lane] + byte + INST_OFFSET]
    GVS:
        for (thread = 0..31 or 63)
           for (dword = 0 .. 3)
                GLOBAL_MEMORY[(VGPR[VADDR][lane] * ScaleFactor) + SGPR[SADDR] + INST_OFFSET + byte] =
                  LDS[VGPR[VSRC][lane] + byte + INST_OFFSET]
ScaleFactor = ISA.SCALE_OFFSET == 0 ? 1 : InstructionDataSize(bytes)
     InstructionDataSize = 1 for 8-bit data, 2 for 16-bit data, 4 for 32-bit, etc. up to 16 for 128-bits
```

<!-- page 146 -->

## 10.9. WMMA Matrix Load Ops with Transpose

Matrices are often stored in memory in a tiled manner. CDNA5 has instructions that simplify loading of 16x16 matrix tiles into VGPRs where the matrix in memory has the opposite major order (row vs. column) as required by the WMMA operations. The instructions load and transpose a block of memory into VGPRs.

See WMMA Ops for information on WMMA matrix storage in VGPRs and matrix multiply operations.

### 10.9.1. Dense Matrices

An "A-matrix" of (M rows x K columns) is composed of elements (1 or 2 bytes each for this discussion) arranged in memory in either row-major or column-major. The examples below show the layout for a 16x16 matrix.

**Row Major Data in memory for A-matrix (MxK)**

```
Memory_address = (col# + row# * K) * ElementSize (# of bytes)
```

**Column Major Data in memory for B-matrix (KxN)**

```
Memory_address = (col# * K + row#) * ElementSize (# of bytes)
```

### 10.9.2. WMMA Load-Transpose Instructions

These two instructions perform a load of an 8-bit or 16-bit 16x16 matrix and transpose row and column major order.

If EXEC==0, the instruction acts like an S_NOP; otherwise these instructions require that EXEC be set to all ones, else the operation is undefined.

The diagrams below show which matrix element each of the 32 lanes in a wave32 loads in a A-matrix. E.g. lane 0 loads 64 bits of contiguous memory and stores it in the matrix: K=0, M=0..7. B-matrix loads are similar: one

<!-- page 147 -->

lane loads multiple contiguous N-values along single K-dimension index.

![](images/x640.png)

**Note** these load-transpose instructions are wave32-only.

|**Instructions**|**Description**|
|---|---|
|GLOBAL_LOAD_TR16_B128|Load a 16x16 matrix of 16-bit data into VGPRs and transpose between row-major and<br>column-major order.<br>This instruction loads data into 4 consecutive VGPRs.|
|GLOBAL_LOAD_TR8_B64|Load a 16x16 matrix of 8-bit data into VGPRs and transpose between row-major and column-<br>major order.<br>This instruction loads data into 2 consecutive VGPRs.|
|GLOBAL_LOAD_TR6_B96|Load a 16x32 matrix of 6-bit data into VGPRs and transpose between row-major and column-<br>major order.<br>This instruction loads data into 3 consecutive VGPRs.|
|GLOBAL_LOAD_TR4_B64|Load a 16x32 matrix of 4-bit data into VGPRs and transpose between row-major and column-<br>major order.<br>This instruction loads data into 2 consecutive VGPRs.|

All fields of these instructions are identical to GLOBAL_LOAD_B64 and _B128, and as loads they are tracked with LOADcnt.

|**Memory order**|**Element**<br>**Size**|**VGPR Layout**|**Instruction to use**|
|---|---|---|---|
|Row Major|16|Row Major|GLOBAL_LOAD_B128|
|Column Major|16|Row Major|GLOBAL_LOAD_TR16_B128 — writes 128 bits per lane x 32 lanes|
|Row Major|8|Row Major|GLOBAL_LOAD_B64|
|Column Major|8|Row Major|GLOBAL_LOAD_TR8_B64 — writes 64 bits per lane x 32 lanes|
|Column Major|6|Row Major|GLOBAL_LOAD_TR6_B96 — writes 96 bits per lane x 32 lanes|
|Column Major|4|Row Major|GLOBAL_LOAD_TR4_B64 — writes 64 bits per lane x 32 lanes|

- The above table can also be used when "VGPR Layout" is column-major: simply reverse the "memory order" meaning between "Row" and "Column".

<!-- page 148 -->

## 10.10. Memory Monitor and Wait (MWAIT)

Waves can request that the L2 cache inform them when a memory location changes or is evicted from the L2 cache. This allows for potentially efficient synchronization mechanisms using memory.

"LOAD_MONITOR" is a global or flat memory load that returns data, but it also informs the L2 cache that a wave wants to be notified when the cacheline that holds this address changes (is written or evicted/invalidated). LOAD_MONITOR sets a wave-state bit ("mwait") to 1 when issued.

The L2 cache tracks which cachelines are being watched by using an "M" cache-tag bit. When a monitored cacheline is modified or evicted, it wakes all waiting waves (not just those waves waiting on this cacheline) and clears their MWAIT bits to zero. This can lead to false wake-ups and waves need to perform a memory-load to confirm they now have the value they need, or they can monitor and sleep again.

**GLOBAL_LOAD_MONITOR_{B32, B64, B128}**

A regular (global_load_b*) memory load that returns data immediately, and it also informs the GL2 that a wave wants to be notified when the cacheline that holds this address changes (is written) after this instruction is issued. LOAD_MONITOR sets the per-wave “mwait” bit to 1. The GL2 keeps a list of cachelines which are being watched. (cache tag has M bit)

**FLAT_LOAD_MONITOR_{B32, B64, B128}**

Similar to global load, but if the address falls into LDS, the WGP$ returns “mwait done” to the requesting wave and this clears the MWAIT bit. If the address is in the ‘hole’, it gets MEMVIOL.

**S_MONITOR_SLEEP**

Causes a wave to sleep (forever, or timeout up to s_sleep limit of 8000 clks) until the MWAIT bit becomes zero. This wait can be interrupted for debugging or CWSR. If this is interrupted for a context-save, on context-restore the wave resumes at the instruction after this one (as if the s_monitor_sleep completed). S_MONITOR_SLEEP behaves the same as S_SLEEP except it skips the sleep if MWAIT==0 and wakes up immediately if MWAIT becomes zero.

The "forever" value is unsafe and should not be used.

The LOAD_MONITOR instructions have the same data alignment rules as atomic instructions:

- Reports memviol if the address is not aligned to the payload size if in unaligned mode

- When in DWORD alignment mode, the address is forced to be aligned to the payload size

- FLAT_LOAD_MONITOR_B64 and _B128 reports memviol if the address falls into the scratch aperture

The user is responsible for setting ISA SCOPE to force the LOAD_MONITOR to miss in the L0 and be passed to the GL2.

The MWAIT bit is readable in IB_STS2. For CWSR, the MWAIT bit does not need to be saved or restored.

## 10.11. Tensor Data Mover Instructions

**Tensor** instructions cause the Tensor Data Mover (TDM) to move **tiles** of (up to) 5D tensor data between LDS and memory. A tile is a sub-region of the tensor to be moved to or from LDS. The tensor and tile are described by the Tensor DMA Descriptor ( **D#** ): a collection of SGPRs setup prior to the tensor instruction. Tensor data movement may occur in parallel with other shader instructions. Tensor instructions may perform multi-cast

<!-- page 149 -->

cluster loads to simultaneously read the data from memory into LDS units in multiple WGP’s. Cluster loading from multiple WGPs for TDM instructions is controlled via the DMA descriptor D#.workgroup_mask field and must be zero when not running in a cluster.

Tile data can be padded in LDS on a regular basis to facilitate matrix transpose operations or avoid LDS bank conflicts.

### 10.11.1. Tensor Instructions

Tensor instructions use a tensor and a tile that are described in the D#. Tensor instructions are encoded as VIMAGE or VGLOBAL instructions but use no VGPRs and are not performed per-lane. The EXEC mask is ignored: tensor instructions are issued no matter if EXEC==0 or not, and it makes no difference which lanes are enabled or disabled.

Tensor load/store instructions are tracked for completion with TENSORcnt, which can be enforced using S_WAIT_TENSORCNT. Tensor-Done is returned once per instruction, not per memory transfer. Tensor instructions complete in-order with other Tensor instructions from the same wave (both loads and stores stay in-order), but are unordered with instructions from other waves. Tensor instructions are unordered with respect to other types of memory instructions.

The D# can be either 2 sets of SGPRs (for tensors up to 2D), or 4 sets of SGPRs for tensors up to 5D. VADDR2 and VADDR3 must either both be NULL (for 2 sets of SGPRs) or both non-NULL (for 4 sets of SGPRs). _These fields recognize NULL as 0x7C._ Setting VADDR fields to NULL for instructions that expect to use those registers results in behavior equivalent to passing a block of SGPRs that are set to zero for that portion of the D#. If VADDR2 is used but VADDR3 is not, it is legal to set them to the same address.

Tensor instructions may not occur in a clause.

_Table 61. VIMAGE Encoding Field Descriptions for Tensor Ops_

|**Field**|**Size**|**Description**|
|---|---|---|
|OP|8|TENSOR_LOAD_TO_LDS<br>TENSOR_STORE_FROM_LDS|
|VADDR0|8|**SGPR**address of block of 4 SGPRs containing D# group 0.|
|VADDR1|8|**SGPR**address of block of 8 SGPRs containing D# group 1. SGPR[VADDR1][15:0] Must be zero when not<br>running in a cluster.|
|VADDR2|8|**SGPR**address of block of 4 SGPRs containing D# group 2. Set to NULL to not use.|
|VADDR3|8|**SGPR**address of block of 4 SGPRs containing D# group 3. Set to NULL to not use.|
|VADDR4|8|Unused - set to NULL (0x7C).|
|SCOPE|2|Memory Scope|
|TH|3|Memory Temporal Hint|
|NV|1|Non-Volatile memory access|
|TFE|1|Unused - set to zero.|
|DIM|3||
|R128|1||
|D16|1||
|A16|1||
|DMASK|4||
|VDATA|8||
|RSRC|9||

<!-- page 150 -->

There are TDM config registers to control arbitration and TDM policies:

- TDM_CONTROL

### 10.11.2. Tensor and Tile Addressing

These are the primary descriptor (D#) terms used to describe the tensor and tile in global memory and LDS:

|**Field**|**Description**|
|---|---|
|data_size|Size of the data elements: 1, 2, 4 or 8 bytes|
||**Tensor Description**|
|global_addr|Global memory address of the start of the tile within the tensor (not the start of the tensor).|
|tensor_dim[0-4]|Size of the tensor in "data_size" units. Used for detecting out-of-bounds.|
|tensor_dim[0-3]_stride|Stride between one line and the next. Can be larger than tensor_dim to include memory padding.|
||**Tile Description**|
|lds_addr|LDS memory address where the tile starts|
|tile_dim[0-4]|Size of the tile in data_size units, per dimension|

Reads from portions of a tile that extend beyond the right (positive address) end of a tensor dimension in global memory return zero, and writes to those portions of the tile are dropped.

This diagram shows a simple example of a 2D tensor and 2D tile in memory:

![](images/x651.png)

**Basic Global-memory address calculation**

```
global_addr[2d] = D#.global_addr + D#.data_size * (x + y * D#.tensor_dim0_stride)
global_addr[3d] = D#.global_addr + D#.data_size * (x + y * D#.tensor_dim0_stride + z *
D#.tensor_dim1_stride)
global_addr[4d] = D#.global_addr + D#.data_size * (x + y * D#.tensor_dim0_stride + z *
D#.tensor_dim1_stride + zz * D#.tensor_dim2_stride)
```

**Simplified Load Memory to LDS Addressing Example: 3D Tensor**

```
Laddr = D#.lds_addr    // LDS address
bytesStored = 0       // Number of LDS bytes written (for padding)
dataSize = (1 << D#.data_size) // Undo log2 storage of data size
for Z = 0..D#.tile_dim2
  for Y = 0..D#.tile_dim1
    Maddr = D#.global_addr + D#.data_size * (y * tensor_dim0_stride + z * tensor_dim1_stride)
    for X = 0..D#.tile_dim0
        LDS[Laddr] = Memory[Maddr]   // for "data_size" sequential bytes
        Maddr += dataSize
        Laddr += dataSize
        bytesStored += dataSize
        if (D#.pad_enable && (bytesStored >> 3) >= (1 << D#.pad_interval))
            bytesStored = 0
            Laddr += D#.pad_amount
```

<!-- page 151 -->

Padding can be applied to the LDS address when copying from memory to LDS, but not when copying from LDS to memory (there is no "de-padding" operation; padding is ignored). Padding skips LDS locations (does not write zeros) to lay out the data in a pattern that may be easier for matrix transpose or avoids LDS bank conflicts. Padding that would be out-of-bounds (beyond the allocated LDS size for this workgroup) is ignored. Both D#.pad_amount and D#.pad_interval must both be zero, or must both be non-zero; other values produce unpredictable results.

This diagram shows an example of a 2D tensor and 2D tile in memory where the tile being loaded into LDS has additional **padding** :

![](images/x654.png)

### 10.11.3. Tensor Instruction Variants and Optional Operations

A tensor op may optionally request that an LDS atomic occur after the tensor completes by setting D#.atomic_barrier_enable. When set, after a tensor operation completes it sends DS_ATOMIC_ASYNC_BARRIER_ARRIVE to signal its completion (controlled by the D#). The atomic operates on the 64-bit LDS data at address: D#.atomic_barrier_address.

The TDM sends DS_ATOMIC_ASYNC_BARRIER_ARRIVE to keep ordering of operations between descriptors of the same wave.

If the D#.workgroup_mask is non-zero and the tensor instruction is TENSOR_LOAD_TO_LDS, the TDM moves the data between global memory and LDS using CLUSTER_LOAD_ASYNC ops instead of the usual GLOBAL_LOAD_ASYNC. For stores (LDS to memory), D#.workgroup_mask is ignored. D#.workgroup_mask must be zero if wave is not part of a Cluster.

<!-- page 152 -->

#### 10.11.3.1. Descriptor Iteration

2D and 3D tensors may be iterated over using the same D# multiple times when the D#.iterate_enable flag is set to 1. Iteration allows pulling out every Nth row from the tensor and storing them compacted into LDS as multiple smaller consecutive tiles. This is repeated to produce multiple tiles that contain all of the input rows. The iteration and row skipping is setup using the normal D# stride fields, with the following unique fields:

**global_addr_increment**

how much to increment the starting Global memory address per iteration, in units of data_size

**lds_addr_increment**

how much to increment the starting LDS address per iteration, in units of data_size

**iterate_count**

how many times to iterate

#### 10.11.3.2. Tensor Gather Operation

Random index selection is supported; indices are not required to be strictly increasing and may repeat. However, correct handling of out-of-bounds (OOB) accesses only occurs when each index is greater than or equal to the previous index.

TDM gather mode operates only on 2D tiles, and also supports scatter from LDS to Global when using TDM-stores.

The D# descriptor groups 2 and 3 are redefined to carry a list of row indices to fetch. Row indices can be either 16-bit (allows 16 indices per instruction) or 32-bit (allows 8 indices per instruction). To fetch more rows than this, multiple TDM instruction can be issued. The tile_dim1 field is redefined in this mode to indicate how many rows to fetch: rows 0..Num-1.

The TDM fetches each valid row, with each row being: height=1 by width=tile_dim0. Tile_dim2 and tile_timd1_stride are ignored in this mode. Tensor_dim1 is used to do out-of-bounds checking, as usual.

Gather mode can also be used to perform a scatter from LDS to Global when gather indexes are supplied with a tensor_store_from_lds operation: Gather indices are used to generate the global memory addresses which are written to from LDS.

### 10.11.4. Tensor DMA Descriptor (D#)

The D# descriptor describes the tensor and tile in memory, up to 5 dimensions. It is divided into 4 parts, all of which are sourced from SGPRs.

_Table 62. Tensor DMA Resource Descriptor, Group 0_

<!-- page 153 -->

|**Bits**|**Size**|**Name**|**Description**|
|---|---|---|---|
|1:0|2|count|User:<br>Number of valid descriptors in the context-restore region<br>0: NULL Tensor, no memory is copied, no atomic_barrier sent<br>1: Valid Tensor<br>2-3: Reserved for context save and restore<br>Context-restore:<br>0: context-terminating null<br>1-3: number of valid descriptors in the context restore region|
|2|1|is_restore|User: must set to zero.<br>0: Not a context-restore descriptor. 1: This descriptor is from a<br>context-restore|
|3|1|is_store|User: must set to zero.<br>If is_restore is 1, then the ISA op is overridden as:<br>0: load, 1: store<br>This field is ignored if is_restore is 0|
|4<br>6:5<br>9:7|1<br>2<br>3|nv<br>scope<br>th|User: must set to zero.<br>If is_restore is 1, these bits override the equivalent ISA bits.<br>This field is ignored if is_restore is 0|
|10|1|User_null|Context-restore:<br>0: original user dispatched D# with valid tensor<br>1: original user dispatched D# with invalid tensor|
|29:11|19|reserved|Set to Zero|
|30|1|Gather index size|Gather mode index size: 0 = 16-bit row indices, 1 = 32-bit. Unused when not in<br>gather mode.|
|31|1|Gather Mode|0 = disabled, 1 = enabled|
|63:32|32|lds_addr|LDS Address to load/store tile, in bytes|
|120:64|57|global_addr|Global address of tile start in memory, in bytes|
|121|1|reserved|set to zero|
|125:122|4|reserved|Set to Zero|
|127:126|2|type|Set to 2 ("image")|

_Table 63. Tensor DMA Resource Descriptor, Group 1_

|**Bits**|**Size**|**Name**|**Description**|
|---|---|---|---|
|15:0|16|Workgroup_mask|Mask of workgroups in the cluster for the DMA op. Used for multicast.<br>This field must be zero when not in a cluster.|
|17:16|2|data_size|0: 1 byte<br>1: 2 byte<br>2: 4 byte<br>3: 8 byte|
|18|1|atomic_barrier_enable|0: Don't send an atomic barrier op<br>1: Send the atomic barrier op|
|19|1|iterate_enable|0: Tensor iteration disabled<br>1: Tensor iteration enabled, but ignored if gather-mode==1|
|20|1|pad_enable|0: Padding disabled<br>1: Add padding to LDS destination address (only for memory to LDS; ignored for<br>LDS to memory transfers).|
|21|1|early_timeout|Multicast timeout flag appended to Workgroup_mask when sending to GL1. This<br>flag is used to indicate to GL1 that it should timeout immediately and return<br>data to all requesters that have sent a request as soon as the data returns<br>from the GL2.|

|**Bits**|**Size**|**Name**|**Description**|
|---|---|---|---|
|24:22|3|pad_interval|This field only applies if pad_enable==1.<br>This defines the number of DWORDs to store into the destination before adding<br>padding.<br>0: 2 DWORD<br>1: 4 DWORDs<br>2: 8 DWORDs<br>...<br>7: 256 DWORDs|
|31:25|7|pad_amount|Amount of padding to add to destination address in DWORDs.<br>0: 1<br>1: 2<br>...<br>127: 128 DWORDs|
|47:32|16|atomic_barrier_address[<br>18:3]|64 bit aligned location for the barrier in LDS, missing 3 LSBs (assumed to be<br>zero)|
|79:48|32|tensor_dim0|Length of the tensor along dimension 0 in data_size elements. Can represent a<br>sub-portion of a larger tensor.<br>A tile dimension 0 greater than this dimension results in out of bounds<br>requests.|
|111:80|32|tensor_dim1|Length of the tensor along dimension 1. Can represent a sub-portion of a larger<br>tensor.<br>A tile dimension 1 greater than this dimension results in out of bounds<br>requests.|
|127:112|16|tile_dim0|tile dimension 0 in elements of data_size.<br>If 0, this tensor is a NOP.|
|143:128|16|tile_dim1|1 to Max: tile dimension 1.<br>If gather-mode==1, this instead specifies the number of indices that are valid<br>(0..16).<br>0: Dimension unused.|
|159:144|16|tile_dim2|1 to Max: tile dimension 2.<br>If gather-mode==1, this is ignored.<br>0: Dimension unused.|
|207:160|48|tensor_dim0_stride|Dimension 0 stride in elements of data_size|
|255:208|48|tensor_dim1_stride|Dimension 1 stride in elements of data_size. Represents the total stride across<br>the first two dimensions.<br>If gather-mode==1, this is ignored.|

<!-- page 154 -->

_Table 64. Tensor DMA Resource Descriptor, Group 2_

|**Bits**|**Size**|**Name**|**Description**|
|---|---|---|---|
|31:0|32|tensor_dim2|Length of the tensor along dimension 2. Can represent a sub-portion of a larger<br>tensor.<br>A tile dimension 2 greater than this dimension results in out of bounds<br>requests.|
|63:32|32|tensor_dim3 or<br>lds_addr_increment|if iterate_enable is 0, then this is tensor_dim3<br>Length of the tensor along dimension 3. Can represent a sub-portion of a larger<br>tensor. A tile dimension 3 greater than this dimension results in out of bounds<br>requests if iterate_enable is 1, the this is lds_addr_increment (and<br>tensor_dim3_stride is not required)<br>LDS address increment per iteration in elements of data_size|
|111:64|48|tensor_dim2_stride or<br>global_addr_increment|if iterate_enable is 0, then this is tensor_dim2_stride<br>Dimension 2 stride in elements of data_size. Represents the total stride<br>across the first three dimensions.<br>if iterate_enable is 1, the this is global_addr_increment (and<br>tensor_dim2_stride is not required)<br>Global address increment per iteration in elements of data_size|

|**Bits**|**Size**|**Name**|**Description**|
|---|---|---|---|
|127:112|16|tile_dim3 or<br>iterate_count|if iterate_enable is 0, then this field is tile_dim3<br>1 to Max: tile dimension 3.<br>0: Dimension unused.<br>if iterate_enable is 1, then this field is iterate_count and tile_dim3 is<br>treated as having a value of 0<br>represents the number of times to repeat the descriptor<br>0: 1 - iterate once (no different to not iterating)<br>1: 2 - iterate over the descriptor twice<br>255: 256 - iterate over the descriptor 256 times|

<!-- page 155 -->

_Table 65. Tensor DMA Resource Descriptor, Group 3_

|**Bits**|**Size**|**Name**|**Description**|
|---|---|---|---|
|47:0|48|tensor_dim3_stride|Dimension 3 stride in elements of data_size. Represents the total stride across<br>the first four dimensions.|
|79:48|32|tensor_dim4|Length of the tensor along dimension 4. Can represent a sub-portion of a larger<br>tensor.<br>A tile dimension 4 greater than this dimension results in out of bounds<br>requests.|
|95:80|16|tile_dim4|1 to Max: tile dimension 4.<br>0: Dimension unused.|
|127:96|32|reserved|reserved, set to zero.|

Note: D#.tile_dim0 must be a multiple of 4bytes for padding to work properly.

When **Gather Mode** is enabled, groups 2 and 3 are replaced with the definitions below:

_Table 66. Tensor DMA Resource Descriptor_ **Gather-mode** _, Group 2_

|**Bits**|**Size**|**Description**||
|---|---|---|---|
|31:0|32|**16-bit row-index mode**|**32-bit row-index mode**|
|||[15:0] row_index_0|31:0 row_index_0|
|||[31:16] row_index_1||
|63:32|32|**16-bit row-index mode**|**32-bit row-index mode**|
|||[47:32] row_index_2|63:32 row_index_1|
|||[63:48] row_index_3||
|95:64|32|**16-bit row-index mode**|**32-bit row-index mode**|
|||[79:64] row_index_4|95:64 row_index_2|
|||[95:80] row_index_5||
|127:96|32|**16-bit row-index mode**|**32-bit row-index mode**|
|||[111:96] row_index_6|127:96 row_index_3|
|||[127:112] row_index_7||

_Table 67. Tensor DMA Resource Descriptor_ **Gather-mode** _, Group 3_

|**Bits**|**Size**|**Description**||
|---|---|---|---|
|31:0|32|**16-bit row-index mode**|**32-bit row-index mode**|
|||[15:0] row_index_8|31:0 row_index_4|
|||[31:16] row_index_9||
|63:32|32|**16-bit row-index mode**|**32-bit row-index mode**|
|||[47:32] row_index_10|63:32 row_index_5|
|||[63:48] row_index_11||

|**Bits**|**Size**|**Description**||
|---|---|---|---|
|95:64|32|**16-bit row-index mode**|**32-bit row-index mode**|
|||[111:96] row_index_12|95:64 row_index_6|
|||[127:112] row_index_13||
|127:96|32|**16-bit row-index mode**|**32-bit row-index mode**|
|||[111:96] row_index_14|127:96 row_index_7|
|||[127:112] row_index_15||

<!-- page 156 -->

### 10.11.5. VMID KILL

VMID or pipeline kill stops all descriptors for the affected waves (including XNACK-replay). Killed TDM ops return "done" to the wave to decrement TENSORcnt.

### 10.11.6. Xnack, Memviol and Out-of-Bounds Behavior

When a tile extends beyond the tensor (past D#.tensor_dim) the value zero is read, or for stores from LDS to memory, the stores outside the tensor are dropped.

TDM does not return XNACK-retry to the wave - it is handled internally in the TDM unit. TDM can return XNACK-error, but it is not "precise" - the wave cannot rewind the PC to the faulting instructions. XNACK-error may be returned for "write to read-only memory page".

MEMVIOL is returned if a tile address falls outside the LDS space owned by this wave (and only if LDS_CONFIG.ADDR_OUT_OF_RANGE_REPORTING==1). It is also reported if the GLOBAL address falls outside the "global" aperture (e.g. scratch, LDS or "hole"). MEMVIOL does not cause the TDM to abort - it continues processing the entire descriptor and return MEMVIOL to the wave when it’s done.

Memviol and XNACK-error is reported once for the entire TDM operation, not per data transfer.
