<!-- page 41 -->

# Chapter 4. Shader Instruction Set

This chapter describes the shader instruction set. Instructions are divided into the following groups:

- Program Flow

- Scalar ALU

- Scalar memory read from constant cache

- Vector ALU

- Vector Memory read/write :

  - Buffers, Images

  - Flat, Global and Scratch

  - LDS

- Tensor Data Mover

Instructions are encoded in various microcode formats. The formats are defined by a set of "encoding" bits that define the family of instructions and the meaning of the rest of the bits in the instruction. Not every instruction uses every field in its encoding. Fields that can specify an SGPR as a source or dest are typically set to NULL when unused; other fields are typically set to zero.

## 4.1. Common Instruction Fields

**"inline constant"** - a constant hardwired into the processor that is specified in place of a source argument. E.g 1.0, -0.5, 32 etc.

Float constants work with single, double and 16bit float instructions, and when used in non-float instructions, the data is not converted (remains a float).

Float constants are encoded according to the size of the source operand. For 16-bit operations (both packed and non-packed), a float constant is treated as zero-extended 32-bit data, i.e. with the 16-bit floating point in the low bits and zeros in the high bits. BF16 instructions using inline constants must use OPSEL to select the upper 16 bits of the constant, as the inline constant supplied is the 32-bit float value. BF16 VALU instructions without an OPSEL field automatically select the upper 16 bits of the inline constant. Packed FP16 VALU instructions without an OPSEL field automatically replicate the lower 16 bits of the inline constant into the upper 16 bits.

Integer constants used with 32-bit or smaller operands are treated as 32-bit signed integers. Integer constants are sign-extended for 64-bit sources. Inline constants are not supported for floats smaller than 16 bits.

**"32-bit literal constant"** - a 32-bit constant in the instruction stream immediately after a 32- or 64-bit instruction.

A 32-bit literal constant can supply constant data to a larger or smaller operand.

- When used in a 64-bit signed integer operation, it is sign-extended to 64 bits.

- For unsigned 64-bit integer ops (and 64-bit binary ops) it is zero extended.

- When used in a double-float operation, the 32-bit literal is the most-significant bits, and the LSBs are zero.

- Other operations (32 bits or less, or packed math) treat it as 32-bit data and typically use the LSBs.

<!-- page 42 -->

**"64-bit Literal Constant"**

Some instructions may use a 64-bit literal constant as one of the arguments. The instruction specifies that one argument uses this by setting the SRC field to 254 "Literal64". This indicates that the instruction DWORD is followed by 64-bits of constant.

64-bit literal constants are only usable with 32-bit ALU instruction formats: VOP1, VOP2, VOPC, SOP2, SOP1 and SOPC encodings, but not VOP3, VOP3P or VOPD. The 64-bit literal may only be used in SRC0 with VALU instructions, or either source for SALU instructions. V_FMAAK_F64 and V_FMAMK_F64 imply the use of a 64-bit literal for the constant value.

If a 64-bit literal constant is used as an input to an instruction expecting 32-bits or less, the LSBs are used. It is illegal to have two types of literal constant in one SALU instruction, one is 32-bits literal and another is 64-bits literal.

<!-- page 43 -->

|||**Code**|**Meaning**||
|---|---|---|---|---|
|Scalar<br>Source<br>(8 bits)|Scalar Dest<br>(7 bits)|0-105|SGPR 0 .. 105|Scalar GPRs. One DWORD each.|
|||106|VCC_LO|VCC[31:0]|
|||107|VCC_HI|VCC[63:32]|
|||108-123|TTMP0 .. TTMP15|Trap handler temporary SGPRs (privileged)|
|||124|NULL|Reads return zero, writes are ignored. When used as an<br>SALU destination, nullifies the instruction.|
|||125|M0|Temporary register, use for a variety of functions|
|||126|EXEC_LO|EXEC[31:0]|
|||127|EXEC_HI|EXEC[63:32]|
||Integer<br>Inline<br>Constants|128|0|Inline constant zero|
|||129-192|int 1 .. 64|Integer inline constants|
|||193-208|int -1 .. -16||
|||209-229|Reserved|Reserved|
|||230|FLAT_SCRATCH_BASE_L<br>O|Flat scratch base address low bits|
|||231|FLAT_SCRATCH_BASE_H<br>I|Flat scratch base address high bits|
|||232|Reserved|Reserved|
|||233|DPP8|8-lane DPP (only valid as SRC0)|
|||234|DPP8FI|8-lane DPP with Fetch-Invalid (only valid as SRC0)|
|||235|SHARED_BASE|Memory Aperture Definition|
|||236|SHARED_LIMIT||
|||237|Reserved|Reserved|
|||238|Reserved|Reserved|
|||239|Reserved|Reserved|
||Float<br>Inline<br>Constants|240|0.5|Inline floating point constants. Can be used in 16, 32 and<br>64 bit floating point math. BF16 must use OPSEL to<br>select the upper 16bits. No support for floats <= 8 bits.<br>They may be used with non-float instructions but the<br>value is treated as an integer with the hex value of the<br>float.<br>1/(2*PI) is 0.15915494. The hex values are:<br>half: 0x3118<br>single: 0x3e22f983<br>double: 0x3fc45f306dc9c882|
|||241|-0.5||
|||242|1.0||
|||243|-1.0||
|||244|2.0||
|||245|-2.0||
|||246|4.0||
|||247|-4.0||
|||248|1.0 / (2 * PI)||
|||249|Reserved|Reserved|
|||250|DPP16|data parallel primitive (only valid as SRC0)|
|||251|Reserved|Reserved|
|||252|Reserved|Reserved|
|||253|SCC|{ 31’b0, SCC }|
|||254|Literal constant64|64 bit constant from instruction stream|
|||255|Literal constant32|32 bit constant from instruction stream|
|**Vector Src/Dst**<br>**(8 bits)**||256 - 511|VGPR 0 .. 255|Vector GPRs. One DWORD each.|

<!-- page 44 -->

### 4.1.1. Cache Controls: SCOPE and Temporal-Hint

Scalar and Vector memory instructions contain two fields that control cache scope (which level of cache to hold the data), and a temporal-hint to suggest how soon data might be reused.

See Cache System Hierarchy for a diagram of the cache hierarchy.

These bits also control memory atomic operations, indicating if they return the pre-op value or not.

The ISA **SCOPE** bits correspond to the 4 cache levels and indicates whether a given cache can do an operation locally or whether it needs to forward the operation to a next level in the cache hierarchy to complete the operation at the desired scope (coherence domain).

|**#**|**Name**|**Meaning**|
|---|---|---|
|0|WGP|WGP (Work-group) Scope - coherent among all VMEM threads in a WGP (work-group)|
|1|SE|Shader Engine - coherent among all clients (threads) sharing a SE-cache|
|2|DEV|Device - coherent among all threads on the same device|
|3|SYS|System|

At each level of the cache hierarchy:

- If the ISA.scope <= Cache-scope

  - Reads can hit into the cache

  - Writes into the cache and transaction is acknowledged from this level of cache

  - Read-modify-write operations can occur locally in this cache

- Else: must "forward" the operation to the next larger scope cache

  - Forward = load cannot hit in this cache, store must propagate to the next higher cache (but updates state of this cache level as well)

A cache may be part of a coherence domain for certain memory pools, and not other memory pools, which impacts how the CACHE_SCOPE is determined by the hardware for a given cache. For example, if a cache is part of a full coherent data fabric for local memory, but access to remote memory (e.g. IO space) is via a non-coherent fabric, then local memory could have CACHE_SCOPE = SYS, but remote memory is downgraded to CACHE_SCOPE = DEV.

**Acquire / Release and Scope**

**Release**

When a thread is producing / writing data, it can perform a release function which can promote all prior writes to a higher scope specified by the release. The hw ISA implementation of this is with a “WB” (write-back) op with a scope. A cache may get a “WB” op w/ ISA.Scope..

- If WB op and ISA.SCOPE > CACHE_SCOPE

  - Flush all dirty blocks to next level in hierarchy

  - Transaction completion is when all evicted dirty blocks have been acknowledged by next level in hierarchy

- Else If WB op and ISA.SCOPE <= CACHE_SCOPE

  - NOP – no flush is required, wb op is not forwarded to next level of hierarchy

**Acquire**

<!-- page 45 -->

Similarly, a consuming / reading thread can perform an acquire function which can promote all subsequent reads to the scope specified by the acquire. The hw ISA implementation of this is with a “INV” (invalidate) op with a scope. A cache may get a “INV” op w/ ISA.Scope..

- If INV op and ISA.SCOPE > CACHE_SCOPE

  - Invalidate all blocks such that subsequent reads re-read data from the next level cache

- Else If INV op and ISA.SCOPE <= CACHE_SCOPE

  - NOP – no invalidate is required

**Temporal Hint** (TH) ISA bits provide an indicator of expected data re-use and is used for prioritization in retention of data in the cache hierarchy.

Stores to a certain scope return 'done' from that scope (decrement STOREcnt).

_Table 10. TH Policies for Load Ops_

|**TH[2:0]**|**Code**|**Meaning**|
|---|---|---|
|0|RT|regular temporal (default) for both near and far caches|
|1|NT|non-temporal (re-use not expected) for both near and far caches|
|2|HT|High-priority temporal (precedence over RT) for both near and far caches|
|3|LU|Last-use (non-temporal AND discard dirty if it hits)|
|4|NT_RT|non-temporal for near cache(s) and regular for far caches|
|5|RT_NT|regular for near cache(s) and non-temporal for far caches|
|6|NT_HT|non-temporal for near cache(s) and high-priority temporal for far caches|
|7|reserved||

**Speculative Prefetch:** the address is not known to be valid. It first attempts to translate the address from logical to physical (UTC-L0). If this translation fails, the request is silently dropped with no errors reported to the wave or host, and no data prefetch occurs, and the translation request is not forwarded to the UTC-L1. If the address translation succeeds, data is prefetched into the cache (again, with no errors reported).

**Non-Speculative Prefetch:** the address is known to be valid by the user. It first attempts to translate the address from logical to physical (UTC-L0). If this translation fails, it requests to the UTC-L1 and L2, and can even attempt a page-table walk. If that succeeds, it goes on to prefetch data. If the page-table walk returns an error, the host is notified of the error but the wave does not receive an error.

L2 Prefetch (GLOBAL_PREFETCH_B8 with SCOPE > WGP):

|**TH[2:0]**|**Meaning of TH with Prefetch**|**TH code sent to GL2**|
|---|---|---|
|0|RT : speculative|0 (RT)|
|1|RT : non-speculative|1 (RT)|
|2|HT : speculative|2 (HT)|
|3|HT : non-speculative|3 (HT)|
|4|NT_RT : speculative|4|
|5|RT_NT : speculative|5|
|6|NT_HT : speculative|6|
|7|Reserved|7|

Prefetches to CU-scope are treated as non-speculative, as are loads, stores and atomics.

_Table 11. TH Policies for Store Ops_

<!-- page 46 -->

|**TH[2:0]**|**Code**|**Meaning**|
|---|---|---|
|0|RT|regular temporal (default) for both near and far caches (default wr-rinse)|
|1|NT|non-temporal (re-use not expected) for both near and far caches|
|2|HT|High-priority temporal (precedence over RT) for both near and far caches<br>(default wr-rinse)|
|3|WB|Same as “HT”, but also overrides wr-rinse in far cache where it forces to<br>stay dirty in cache|
|4|NT_RT|non-temporal for near cache(s) and regular for far caches|
|5|RT_NT|regular for near cache(s) and non-temporal for far caches|
|6|NT_HT|non-temporal for near cache(s) and HT for far caches|
|7|NT_WB|non-temporal for near cache(s) and WB for far cache|

For Read-Modify-Write Atomic operations, the TH field is split into 3 independent fields

_Table 12. TH Policies for RMW Atomic Ops_

|TH[0]|0 : non-returning atomic RMW operation (no data is returned to VGPR)<br>1 : returning atomic RMW operation (data is returned to VGPR)|
|---|---|
|TH[1]|0 : "RT" – Regular (or default) temporal re-use is expected.<br>1 : "NT" – Non-temporal where re-use is not expected. Also known as “stream”.|
|TH[2]|Cascade (deferred scope)<br>0 : regular atomic op, do not defer the scope (TH[0] == 1 atomics are not deferred)<br>1 – cascading atomic op, where scope is deferred if TH[0] == 0|

- Atomic operations have the option to return the value from memory before the atomic op is performed or not.

- A cascading atomic op is for histogram (non-returning) type atomic ops where the full specified scope of the op is not realized until a subsequent release “synchronization/fence/atomic-operation” of a matching or higher scope occurs.

_Table 13. VMEM Policies for Writeback and Invalidate Ops_

|**Scope**|**WGP$**|**L2$**|
|---|---|---|
|0-WGP|NOP|NOP|
|1-SE|wb/wbinv/inv|NOP|
|2-DEV|wb/wbinv/inv|NOP|
|3-SYS|wb/wbinv/inv|wb/wbinv/inv|

**SMEM Scope Field for Load Ops:**

SMEM ops have the same 2-bit SCOPE field with same definition as the VMEM-load op encoding. Note the "CU" scope only means it has scope with other scalar threads on the same WGP, not with vector threads. One must use scope > 0 for synchronizing scalar and vector memory threads of a WGP.

SMEM also supports a 2-bit TH field (same enums as TH[1:0] of VMEM TH[1:0] = 0 to 3); SMEM doesn’t support independent near-cache and far-cache temporal hint, and the hint is uniform across all caches in the hierarchy.

SMEM loads of scope==WGP are not coherent with VMEM store/atomics.

<!-- page 47 -->

### 4.1.2. Volatile and Non-Volatile Memory Access

Shader acquire (INV) and release (WB) operations operate on all data blocks allocated in caches if the ISA.SCOPE > CACHE_SCOPE. There are however memory allocations which are "constant" for the entire duration of a shader kernel dispatch which is generally only appropriate to operate on for acquire/release at coarser grain dispatch barrier granularity and would be undesirable to flush from caches at fine-grain acquire/release granularity. Such memory allocations might include thread private memory (not shared w/ other threads), read-only resources, etc. An optimization can be to mark "constant" data like this as "NV" (Non-Volatile) in cache such that fine-grain acquire/release operations do not flush/inv such lines in the cache. There is an ISA.NV bit to indicate non-volatile memory accesses, and a cache TAG.NV bit which is the status of an allocated cache block in cache. When a request has a hit or allocation on miss to a cache for a given read/write operation, the TAG.NV bit is set as shown below.

Then when fine-grain acquire/release ops (WB or INV ops) occur, then they only impact cache blocks with TAG.NV == 0.

Cache behavior on an address hit:

|**Request**<br>**NV**|**Tag**<br>**NV**|**Result**|
|---|---|---|
|0|0|Hit|
|0|1|Miss<br>Requested cache line sets Tag.NV=0|
|1|0|Hit<br>(tag stays NV=0)|
|1|1|Hit|

Memory accesses to the scalar or vector caches are characterized as:

Volatile: memory which is expected to change within a dispatch

Non-Volatile: memory which expected to not change within a dispatch

Volatile (“Vol”) or Non-Volatile (“NV”) state is recorded in the cache tags and is used when cache lines are invalidated or written-back due a “WB” operation. It allows the user to write-back or invalidate only the volatile cachelines but leave the NV ones in the cache. This may reduce the amount of data which is invalidated from the caches. If the same address is referenced as NV=1 and as NV=0, the cache records it as NV=0. _"Volatile" is the safer mode; non-volatile is a performance optimization._

Memory instructions have an NV bit to indicate if the request is for non-volatile or volatile data. Flat memory instructions have an addition per-wave MODE bit (FLAT_SCRATCH_IS_NV) to control NV behavior depending on whether the address (per thread) falls into scratch space or not.

FLAT_SCRATCH_IS_NV:

0 : Use the NV ISA bit as indication that scratch is NV or not

1 : Force threads falling into scratch to NV=1, even if ISA.NV = 0 if the address falls into scratch space (not global). This allows global.NV=0 and scratch.NV=1 for flat ops; other threads use the ISA bit value.

The I$, K$ and WGP$ hold clean data only.

- It isn’t safe to re-use an NV=1 allocated line by an NV=0 request since it may have been missed by an earlier wb/inv op w/ NV=0 so should re-read the line, and then set NV=0 for the line.

- It is safe to re-use an NV=0 allocated line by an NV=1 request, but the line remains NV=0.

<!-- page 48 -->

This is because WB/INV ops with NV=0 only touch NV=0 lines, but WB/INV ops with NV=1 touch all lines.

I-cache: has no volatile bits - all requests are treated as non-volatile

WB/INV rules:

WB/INV with NV=0: WB/Invalidate only the NV=0 lines, leaving the non-volatile lines in the cache. WB/INV with NV=1: WB/Invalidate all lines
