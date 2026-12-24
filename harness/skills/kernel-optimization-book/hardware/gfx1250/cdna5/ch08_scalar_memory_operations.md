<!-- page 117 -->

# Chapter 8. Scalar Memory Operations

Scalar Memory Loads (SMEM) instructions allow a shader program to load data from memory into SGPRs through the Constant Cache ("Kcache"). Instructions can load from 1 to 16 DWORDs. Data is loaded directly into SGPRs without any format conversion (no data formatting is supported).

The scalar unit loads consecutive DWORDs from memory to the SGPRs. One common use for SMEM loads is for loading ALU constants and for indirect T#/S#/V# lookup.

Loads come in two forms: one that simply takes a base-address pointer, and the other that uses a buffer resource (V#) to provide: base, size and stride.

## 8.1. Microcode Encoding

Scalar memory load instructions are encoded using the SMEM microcode format.

![](images/x512.png)

The fields are described in the table below:

_Table 45. SMEM Encoding Field Descriptions_

|**Field**|**Size**|**Description**|
|---|---|---|
|OP|6|Opcode._See the next table._|
|SDATA|7|SDATA specifies the SGPRs to load the data into.<br>• Loads of 2 DWORDs must have an even SDST-sgpr.<br>• Loads of 3 or more DWORDs must have their SDST-gpr aligned to a multiple of 4 SGPRs.<br>• SDATA must be: SGPR or VCC._Not: EXEC, or M0_.<br>NULL is allowed|
|SBASE|6|SGPR-pair (SBASE has an implied LSB of zero) that provides a base address, or for BUFFER<br>instructions, a set of 4 SGPRs (4-sgpr aligned) that hold the buffer resource.<br>For BUFFER instructions, the only resource fields used are: base, stride, num_records.|
|IOFFSET|24|Instruction Address Offset : An immediate**signed**byte offset.<br>Negative IOFFSETs only work with S_LOAD; a negative IOFFSETs applied to S_BUFFER results<br>in a MEMVIOL.|
|SOFFSET|7|SGPR that has the 32-bit unsigned byte offset. May only specify an SGPR, M0 or set to "NULL" to<br>not use (offset=0).|
|SCOPE|2|Memory Scope|
|TH|2|Memory Temporal Hint|
|SCALE_OFFSET<br>(SO)|1|Scale the address-offset SGPR by the data size, or not. Usable only with non-BUFFER load ops.|
|NV|1|Non-Volatile Memory Access|

See Cache Controls: SCOPE and Temporal-Hint for more information about SCOPE and TH bits.

_Table 46. SMEM Instructions_

|**Opcode #**|**Name**|**Opcode #**|**Name**|
|---|---|---|---|
|0|S_LOAD_B32|19|S_BUFFER_LOAD_B256|
|1|S_LOAD_B64|20|S_BUFFER_LOAD_B512|

|**Opcode #**|**Name**|**Opcode #**|**Name**|
|---|---|---|---|
|2|S_LOAD_B128|21|S_BUFFER_LOAD_B96|
|3|S_LOAD_B256|24|S_BUFFER_LOAD_I8|
|4|S_LOAD_B512|25|S_BUFFER_LOAD_U8|
|5|S_LOAD_B96|26|S_BUFFER_LOAD_I16|
|8|S_LOAD_I8|27|S_BUFFER_LOAD_U16|
|9|S_LOAD_U8|33|S_DCACHE_INV|
|10|S_LOAD_I16|36|S_PREFETCH_INST|
|11|S_LOAD_U16|37|S_PREFETCH_INST_PC_REL|
|16|S_BUFFER_LOAD_B32|38|S_PREFETCH_DATA|
|17|S_BUFFER_LOAD_B64|39|S_BUFFER_PREFETCH_DATA|
|18|S_BUFFER_LOAD_B128|40|S_PREFETCH_DATA_PC_REL|

<!-- page 118 -->

These instructions load 1-16 DWORDs from memory. The SDATA field indicates which SGPRs to load data into, and the address is composed of the SBASE, OFFSET, and SOFFSET fields.

SMEM loads may use NULL as a destination SGPR in order to achieve a "prefetch data with acknowledge".

### 8.1.1. Scalar Memory Addressing

Non-buffer S_LOAD instructions use the following formula to calculate the memory address:

```
  def alignToSize(addr): return (dataSize == 8bit ? addr :  dataSize == 16bit ? addr & ~1 :  addr & ~3)
    "dataSize" = size of data from the opcode (e.g. U8, B128)
  ADDR = alignToSize(SGPR[base]) +
         alignToSize(IOFFSET) + alignToSize({ M0 or SGPR[offset] or zero } * ScaleFactor)
      where ScaleFactor = 1,2,4,8,12,16,32,64, or 1 if SCALE_OFFSET==0
```

All components of the address (base, offset, IOFFSET, M0) are in bytes, but the two LSBs of each component are ignored and treated as if they were zero except for 8- and 16-bit loads. For 16-bit loads the one LSB of the each component is ignored and treated as zero. For 8-bit loads the full byte address of each component is used.

For S_LOAD (non-buffer) instructions, it is legal if (IOFFSET + (M0, SGPR[offset], or zero)) is negative.

For S_BUFFER_LOAD, it is illegal and undefined for IOFFSET to be negative.

Shaders often use ALU instructions to compute simple memory addresses where there offset is a multiple of the data-payload size ("element size"). SMEM instructions can perform this multiply automatically for small element sizes using the SCALE_OFFSET ISA bit. The ScaleFactor is determined by the instruction’s data size. E.g. B8 = 1, B16 = 2, B96 = 12, etc. This is supported only for simple loads, not S_BUFFER_LOAD nor prefetch ops.

### 8.1.2. Loads using Buffer Resource (V#)

S_BUFFER_LOAD instructions use a similar formula, but the base address comes from the buffer resource’s base_address field.

<!-- page 119 -->

Buffer resource fields used: base_address, stride, num_records; other fields are ignored.

Scalar memory load does not support "swizzled" buffers. **Stride** is used only for memory address bounds checking, not for computing the address to access.

The SMEM supplies only a SBASE address (byte) and an offset (byte). Any "index * stride" must be calculated manually in shader code and added to the offset prior to the SMEM. IOFFSET must be non-negative - a negative value of IOFFSET results in a MEMVIOL.

The two LSBs of V#.base are ignored and treated as if they were zero except for 8- and 16-bit loads. For 16-bit loads the one LSB of V#.base is ignored and treated as zero. For 8-bit loads the full byte address of V#.base is used.

```
"m_*" components come from the buffer resource (V#):
  def alignToSize(addr): return (dataSize == 8bit ? addr :  dataSize == 16bit ? addr & ~1 :  addr & ~3)
  resource  = { SGPR[SBASE * 2 +3], SGPR[SBASE * 2 +2], SGPR[SBASE * 2 +1], SGPR[SBASE * 2] }
  m_base        = alignToSize(resource[56:0], dataSize)
  m_stride      = resource[121:108]
  m_num_records = resource[101:57]
  offset     = alignToSize(IOFFSET) + alignToSize(SOFFSET)
  m_size     = alignToSize((m_stride == 0 ? 1 : m_stride) * m_num_records)
  addr       = m_base + offset
  SGPR[SDST] = load_dword_from_dcache(addr, m_size)
  If more than 1 DWORD is being loaded, it is returned to SDST+1, SDST+2, etc,
  and the offset is incremented by 4 bytes per DWORD.
  Note: the V#.stride_scale field is ignored.
```

### 8.1.3. Loads of 8 and 16-bit Data

- S_LOAD_U8: load 8-bit unsigned data, zero-extend to 32 bits

- S_LOAD_I8: load 8-bit signed data, sign-extend to 32 bits

- S_LOAD_U16: load 16-bit unsigned data, zero-extend to 32 bits

- S_LOAD_I16: load 16-bit signed data, sign-extend to 32 bits

Same for S_BUFFER_LOAD. 16-bit loads must be **16-bit aligned** in memory.

### 8.1.4. S_DCACHE_INV

These instructions invalidate the entire scalar constant cache. It does not return anything to SDST. S_DCACHE_INV does not have any address or data arguments.

## 8.2. Dependency Checking

Scalar memory loads can return data out-of-order from how they were issued; they can return partial results at different times when the load crosses two cache lines. The shader program uses the KMcnt counter to

<!-- page 120 -->

determine when the data has been returned to the SDST SGPRs. This is done as follows.

- KMcnt is incremented by 1 for every fetch of a single DWORD, or cache invalidates.

- KMcnt is incremented by 2 for every fetch of two or more DWORDs.

- KMcnt is decremented by an equal amount when each instruction completes.

Because the instructions can return out-of-order, the only sensible way to use this counter is to implement "S_WAIT_KMCNT 0"; this imposes a wait for all data to return from previous SMEMs before continuing.

Cache invalidate instructions are not known to have completed until the shader waits for KMcnt==0.

## 8.3. Scalar Memory Clauses and Groups

A **clause** is a sequence of instructions starting with S_CLAUSE and continuing for 2-63 instructions. Clauses lock the instruction arbiter onto this wave until the clause completes.

A **group** is a set of the same type of instruction that happen to occur in the code but are not necessarily executed as a clause. A group ends when a non-SMEM instruction is encountered. Scalar memory instructions are issued in groups. The hardware does not enforce that a single wave executes an entire group before issuing instructions from another wave.

**Group restrictions:**

- INV must be in a group by itself and may not be in a clause

## 8.4. Alignment and Bounds Checking

**SDST**

The value of SDST must be even for fetches of two DWORDs, or a multiple of four for larger fetches. If this rule is not followed, invalid data can result.

**SBASE**

The value of SBASE must be even for S_BUFFER_LOAD (specifying the address of an SGPR that is a multiple of four). If SBASE is out-of-range, the value from SGPR0 is used.

**OFFSET**

The value of OFFSET has no alignment restrictions.

### 8.4.1. Address and GPR Range Checking

The hardware checks for both the address being out of range (BUFFER instructions only), and for the source or destination SGPRs being out of range.

Memory addresses are forced into alignment:

The base address is forced to DWORD alignment; DWORD or larger loads force memory address to DWORD alignment; loads of 16-bit data force the address to 2-byte alignment, and byte loads have no forced alignment.

**Address Out-of-Range if**

offset >= ( (stride==0 ? 1 : stride) * num_records).

<!-- page 121 -->

where "offset" is: IOFFSET + {M0 or sgpr-offset} Any DWORDs that are out of range in memory from a buffer_load return zero. If a multi-DWORD request (e.g. S_BUFFER_LOAD_B256) is partially out of range, the DWORDs that are in range return data as normal, and the out-of-range DWORDs return zero.

**Source SGPR out of range** If any source data is out of the range of SGPRs (either partially or completely), the value 'zero' is used instead. **Destination SGPR out of range** If the destination SGPR is partially or fully out of range, no data is written back to SGPRs for this instruction.

## 8.5. Scalar Prefetch Instructions

The shader can request that instructions or data be prefetched into the first-level cache via shader instructions. These do not use KMcnt.

They also do not "xnack-retry".

The cache reuse policies are controlled through the SCOPE and TH bits and apply to data-prefetch, but not instruction prefetch.

These instructions are skipped (treated as S_NOP) if MODE.SCALAR_PREFETCH_EN == 0.

Prefetch Length: SOFFSET holds an SGPR/M0 (int) with the length, or set to NULL for zero, and SDATA carries a literal constant value (set to 0 to ignore). The sum is 0-31 (modulo 32 - upper bits dropped) representing a prefetch size of 1-32 chunks of 128Bytes.

All components of the address (base, offset, IOFFSET, M0) are in bytes, but the two LSBs of each component are ignored and treated as if they were zero.

### 8.5.1. Prefetching Data

These instructions prefetch data into the constant cache using either a simple address, a buffer resource (V#), or PC-relative address.

Shaders must s_wait_xcnt 0 before any s_prefetch (data and inst).

```
S_PREFETCH_DATA   SBASE(addr)  IOFFSET  SOFFSET(length)  SDATA(as immediate value)
    MemAddr = (SBASE[63:0].u64 + IOFFSET.i24) & ~0x07f       Forced to 128B alignment
    Length = SOFFSET + #SDATA : SGPR/M0 + immediate, limit to 1-32 chunks, units of 128B
S_BUFFER_PREFETCH_DATA   SBASE(V#)  IOFFSET  SOFFSET(length)
    MemAddr = (SBASE[{VIRTUAL_ADDR_MSB}:0].u64 + IOFFSET.i24) & ~0x07f
    Length = SOFFSET + #SDATA : SGPR/M0 + immediate, limit to 1-32 cacheline-pairs, units of 128B
    Note: S_BUFFER_PREFETCH_DATA does not perform bounds checking on the prefetch address.
S_PREFETCH_DATA_PC_REL  IOFFSET  SOFFSET(length)
    Addr = (PC + IOFFSET.i24) & ~0x07f.   Forced to 128B alignment.
    Length = SOFFSET + #SDATA : SGPR/M0 + immediate, limit to 1-32 chunks, units of 128B
    "PC" is pointing to the instruction after this one when the address is computed.
```

Note: S_BUFFER_PREFETCH_DATA does not perform bounds-checking on the prefetch address.

<!-- page 122 -->

S_BUFFER_PREFETCH_DATA does not support negative IOFFSET, but does not return MEMVIOL if IOFFSET is negative (and the prefetch request is dropped).

### 8.5.2. Prefetching Instructions

These instructions prefetch instructions into the instruction cache using either a simple address, or PC-relative address.

```
S_PREFETCH_INST   SBASE(addr)  IOFFSET  SOFFSET(length)  SDATA(as immediate value)
    MemAddr = (SBASE[63:0].u64 + IOFFSET.i24) & ~0x07f       Forced to 128B alignment
    Length = SOFFSET + #SDATA : SGPR/M0 + immediate, limit to 1-32 chunks, units of 128B
S_PREFETCH_INST_PC_REL  IOFFSET  SOFFSET(length)   SDATA(as immediate value)
    Addr = (PC + IOFFSET.i24) & ~0x07f.    Forced to 128B alignment.  SBASE is ignored.
    Length = SOFFSET + #SDATA : SGPR/M0 + immediate, limit to 1-32 chunks, units of 128B
    "PC" is pointing to the instruction after this one when the address is computed.
```
