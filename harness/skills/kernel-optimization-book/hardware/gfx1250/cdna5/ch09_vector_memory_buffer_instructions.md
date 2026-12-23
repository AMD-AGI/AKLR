<!-- page 123 -->

# Chapter 9. Vector Memory Buffer Instructions

Vector-memory (VM) buffer operations transfer data between the VGPRs and buffer objects in memory through the L0 cache. **Vector** means that one or more piece of data is transferred uniquely for every thread in the wave, in contrast to scalar memory loads that transfer only one value that is shared by all threads in the wave.

The instruction defines which VGPR(s) supply the addresses for the operation, which VGPRs supply or receive data from the operation, and a series of SGPRs that contain the memory buffer descriptor (V#). Buffer atomics have the option of returning the pre-op memory value to VGPRs.

Examples of buffer objects are buffers, raw buffers, stream-out buffers, and structured buffers.

Buffer objects support both homogeneous and heterogeneous data, but no filtering of load-data. Buffer instructions support:

**Untyped buffer objects**

- Data format is specified in the resource constant.

- Load, store, atomic operations, with or without data format conversion.

All buffer operations use a buffer resource constant (V#) that is a 128-bit value in SGPRs. This constant is sent when the instruction is executed. This constant defines the address and characteristics of the buffer in memory. Typically, these constants are fetched from memory using scalar memory loads prior to executing VM instructions, but these constants also can be generated within the shader.

Memory operations of different types (loads, stores) can complete out of order with respect to each other.

**Simplified view of buffer addressing**

The equation below shows how the memory address is calculated for a buffer access:

![](images/x539.png)

Memory instructions return MEMVIOL for any misaligned access when the alignment mode does not allow it.

## 9.1. Buffer Instructions

Buffer instructions allow the shader program to load from, and store to, linear buffers in memory. These operations can operate on data as small as one byte, and up to four DWORDs per work-item. Atomic operations take data from VGPRs and combine them arithmetically with data already in memory. Optionally, the value that was in memory before the operation took place can be returned to the shader.

The D16 instruction variants of buffer ops convert the results to and from packed 16-bit values. For example, BUFFER_LOAD_D16_FORMAT_XYZW stores two VGPRs with 4 16-bit values.

_Table 47. Buffer Instructions_

<!-- page 124 -->

|**Untyped Buffer Instructions**||
|---|---|
|BUFFER_LOAD_<**size**><br>BUFFER_STORE_<**size**>|Load from or store to an Untyped Buffer object<br><**size**> = I8, U8, I16, U16, B32, B64, B96, B128|
|BUFFER_ATOMIC_&lt;op>|Buffer object atomic operation. Automatically globally coherent.<br>Operates on 32bit or 64bit values.|

![](images/x544.png)

_Table 48. Microcode Formats_

|**Field**|**Bit Size**|**Description**|
|---|---|---|
|OP|8|Opcode|
|SOFFSET|7|SGPR to supply unsigned byte offset. SGPR, M0, NULL|
|VADDR|8|Address of VGPR to supply first component of address (offset or index). When both index<br>and offset are used, index is in the first VGPR, offset in the second.|
|VDATA|8|Address of VGPR to supply first component of store data or receive first component of load-<br>data.|
|IOFFSET|24|signed 24-bit byte offset, must be non-negative.|
|RSRC|9|Specifies which SGPR supplies V# (resource constant) in four consecutive SGPRs. Must be a<br>multiple of 4, in the range 0-120.|
|OFFEN|1|1 = Supply an offset from VGPR (VADDR). 0 = Do not (offset = 0).|
|IDXEN|1|1 = Supply an index from VGPR (VADDR). 0 = Do not (index = 0).|
|SCOPE|2|Memory Scope|
|TH|3|Memory Temporal Hint. For atomics, indicates whether or not to return the pre-op value.|
|NV|1|Non-Volatile memory access|

In the table below, "D16" means the data in the VGPR is 16-bits, not the usual 32 bits. "D16_HI" means that the upper 16-bits of the VGPR is used instead of "D16" that uses the lower 16 bits.

_Table 49._ **Untyped Buffer Instructions**

|**Opcode**|**Description - all address components for buffer ops are uint**|
|---|---|
|BUFFER_LOAD_U8|load unsigned byte (extend 0’s to MSB’s of DWORD VGPR)|
|BUFFER_LOAD_D16_U8|load unsigned byte into VGPR[15:0]|
|BUFFER_LOAD_D16_HI_U8|load unsigned byte into VGPR[31:16]|
|BUFFER_LOAD_I8|load signed byte (sign extend to MSB’s of DWORD VGPR)|
|BUFFER_LOAD_D16_I8|load signed byte into VGPR[15:0]|
|BUFFER_LOAD_D16_HI_I8|load signed byte into VGPR[31:16]|
|BUFFER_LOAD_U16|load unsigned short (extend 0’s to MSB’s of DWORD VGPR)|
|BUFFER_LOAD_I16|load signed short (sign extend to MSB’s of DWORD VGPR)|
|BUFFER_LOAD_D16_B16|load short into VGPR[15:0]|
|BUFFER_LOAD_D16_HI_B16|load short into VGPR[31:16]|
|BUFFER_LOAD_B32|load DWORD|
|BUFFER_LOAD_B64|load 2 DWORD per element|
|BUFFER_LOAD_B96|load 3 DWORD per element|
|BUFFER_LOAD_B128|load 4 DWORD per element|
|BUFFER_STORE_B8|store byte (ignore MSB’s of DWORD VGPR)|
|BUFFER_STORE_D16_HI_B8|store byte from VGPR bits [23:16]|
|BUFFER_STORE_B16|store short (ignore MSB’s of DWORD VGPR)|

|**Opcode**|**Description - all address components for buffer ops are uint**|
|---|---|
|BUFFER_STORE_D16_HI_B16|store short from VGPR bits [31:16]|
|BUFFER_STORE_B32|store DWORD|
|BUFFER_STORE_B64|store 2 DWORD per element|
|BUFFER_STORE_B96|store 3 DWORD per element|
|BUFFER_STORE_B128|store 4 DWORD per element|
|BUFFER_ATOMIC_ADD_U32|32b , dst += src, returns previous value if TH==RET|
|BUFFER_ATOMIC_ADD_F32|32b , dst += src, returns previous value if TH==RET|
|BUFFER_ATOMIC_PK_ADD_F16|32b , dst[15:0] += src[15:0]; dst[31:16] += src[31:16]. returns previous value if<br>TH==RET|
|BUFFER_ATOMIC_PK_ADD_BF16|32b , dst[15:0] += src[15:0]; dst[31:16] += src[31:16]. returns previous value if<br>TH==RET|
|BUFFER_ATOMIC_ADD_F64|64b , dst += src, returns previous value if TH==RET|
|BUFFER_ATOMIC_ADD_U64|64b , dst += src, returns previous value if TH==RET|
|BUFFER_ATOMIC_AND_B32|32b , dst &= src, returns previous value if TH==RET|
|BUFFER_ATOMIC_AND_B64|64b , dst &= src, returns previous value if TH==RET|
|BUFFER_ATOMIC_CMPSWAP_B32|32b , dst = (dst == cmp) ? src : dst, returns previous value if TH==RET. Src is from<br>vdata, cmp from vdata+1|
|BUFFER_ATOMIC_CMPSWAP_B64|64b , dst = (dst == cmp) ? src : dst, returns previous value if TH==RET|
|BUFFER_ATOMIC_DEC_U32|32b , dst = ( (dst == 0) \| (dst > src) ) ? src : dst-1, returns previous value if TH==RET|
|BUFFER_ATOMIC_DEC_U64|64b , dst = ( (dst == 0) \| (dst > src) ) ? src : dst-1, returns previous value if TH==RET|
|BUFFER_ATOMIC_MAX_NUM_F32|32b , dst = (src > dst) ? src : dst, (float) returns previous value if TH==RET|
|BUFFER_ATOMIC_MIN_NUM_F32|32b , dst = (src < dst) ? src : dst, (float) returns previous value if TH==RET|
|BUFFER_ATOMIC_MAX_NUM_F64|64b , dst = (src > dst) ? src : dst, (float) returns previous value if TH==RET|
|BUFFER_ATOMIC_MIN_NUM_F64|64b , dst = (src < dst) ? src : dst, (float) returns previous value if TH==RET|
|BUFFER_ATOMIC_INC_U32|32b , dst = (dst >= src) ? 0 : dst+1, returns previous value if TH==RET|
|BUFFER_ATOMIC_INC_U64|64b , dst = (dst >= src) ? 0 : dst+1, returns previous value if TH==RET|
|BUFFER_ATOMIC_OR_B32|32b , dst \|= src, returns previous value if TH==RET|
|BUFFER_ATOMIC_OR_B64|64b , dst \|= src, returns previous value if TH==RET|
|BUFFER_ATOMIC_MAX_I32|32b , dst = (src > dst) ? src : dst, (signed) returns previous value if TH==RET|
|BUFFER_ATOMIC_MAX_I64|64b , dst = (src > dst) ? src : dst, (signed) returns previous value if TH==RET|
|BUFFER_ATOMIC_MIN_I32|32b , dst = (src < dst) ? src : dst, (signed) returns previous value if TH==RET|
|BUFFER_ATOMIC_MIN_I64|64b , dst = (src < dst) ? src : dst, (signed) returns previous value if TH==RET|
|BUFFER_ATOMIC_SUB_U32|32b , dst -= src, returns previous value if TH==RET|
|BUFFER_ATOMIC_SUB_U64|64b , dst -= src, returns previous value if TH==RET|
|BUFFER_ATOMIC_SWAP_B32|32b , dst = src, returns previous value of dst if TH==RET|
|BUFFER_ATOMIC_SWAP_B64|64b , dst = src, returns previous value of dst if TH==RET|
|BUFFER_ATOMIC_MAX_U32|32b , dst = (src > dst) ? src : dst, (unsigned) returns previous value if TH==RET|
|BUFFER_ATOMIC_MAX_U64|64b , dst = (src > dst) ? src : dst, (unsigned) returns previous value if TH==RET|
|BUFFER_ATOMIC_MIN_U32|<br>32b , dst = (src < dst) ? src : dst, (unsigned) returns previous value if TH==RET|
|BUFFER_ATOMIC_MIN_U64|<br>64b , dst = (src < dst) ? src : dst, (unsigned) returns previous value if TH==RET|
|BUFFER_ATOMIC_XOR_B32|32b , dst ^= src, returns previous value if TH==RET|
|BUFFER_ATOMIC_XOR_B64|64b , dst ^= src, returns previous value if TH==RET|
|BUFFER_ATOMIC_CSUB_U32|32b , dst = (src > dst) ? 0 : dst - src, returns previous TH must be set to RET.|
|BUFFER_ATOMIC_CONDSUB_U32|32b, dst = (src > dst) ? dst : dst - src, returns previous|

<!-- page 125 -->

<!-- page 126 -->

## 9.2. VGPR Usage

VGPRs supply address and store-data, and they can be the destination for return data.

**Address**

Zero, one or two VGPRs are used, depending on the index-enable (IDXEN) and offset-enable (OFFEN) in the instruction word. These are unsigned ints.

For 64-bit addresses the LSBs are in VGPRn and the MSBs are in VGPRn+1.

_Table 50. Address VGPRs_

|**IDXEN**|**OFFEN**|**VGPRn**|**VGPRn+1**|
|---|---|---|---|
|0|0|nothing||
|0|1|uint offset||
|1|0|uint index||
|1|1|uint index|uint offset|

**Store Data** : N consecutive VGPRs, starting at VDATA. The data format specified in the instruction word’s opcode and D16 setting determines how many DWORDs the shader provides to store.

**Load Data** : Same as stores. Data is returned to consecutive VGPRs.

**Atomics with Return** : Data is read out of the VGPR(s) starting at VDATA to supply to the atomic operation. If the atomic returns a value to VGPRs, that data is returned to those same VGPRs starting at VDATA.

_Table 51._ **Data format in VGPRs and Memory**

|**Instruction**|**Memory Format**|**VGPR Format**|**Notes**|
|---|---|---|---|
|BUFFER_LOAD_U8|ubyte|V0[31:0] = {24’b0, byte}||
|BUFFER_LOAD_D16_U8|ubyte|V0[15:0] = {8’b0, byte}|writes only 16 bits|
|BUFFER_LOAD_D16_HI_U8|ubyte|V0[31:16] = {8’h0, byte}|writes only 16 bits|
|BUFFER_LOAD_I8|sbyte|V0[31:0] = { 24{sign}, byte}||
|BUFFER_LOAD_D16_I8|sbyte|V0[15:0] = {8{sign}, byte}|writes only 16 bits|
|BUFFER_LOAD_D16_HI_I8|sbyte|V0[31:16] = {8{sign}, byte}|writes only 16 bits|
|BUFFER_LOAD_U16|uint16|V0[31:0] = { 16’b0, short}||
|BUFFER_LOAD_I16|int16|V0[31:0] = { 16{sign}, short}||
|BUFFER_LOAD_D16_B16|short|V0[15:0] = short|writes only 16 bits|
|BUFFER_LOAD_D16_HI_B16|short|V0[31:16] = short|writes only 16 bits|
|BUFFER_LOAD_B32|DWORD|DWORD||

Where "V0" is the VDATA VGPR; V1 is the VDATA+1 VGPR, etc.

|**Instruction**|**VGPR Format**|**Memory Format**|**Notes**|
|---|---|---|---|
|BUFFER_STORE_B8|byte in [7:0]|byte||
|BUFFER_STORE_D16_HI_B8|byte in [23:16]|byte||
|BUFFER_STORE_B16|short in [15:0]|short||
|BUFFER_STORE_D16_HI_B16|short in [31:16]|short||
|BUFFER_STORE_B32|data in [31:0]|DWORD||

<!-- page 127 -->

## 9.3. Buffer Data

The amount and type of data that is loaded or stored is controlled by the following: the resource format field, destination-component-selects (dst_sel), and the opcode.

Data-format can come from the resource, instruction fields, or the opcode itself. Typed buffer ops derive data format from the instruction’s FORMAT field, untyped "format" instructions use FORMAT from the resource, and other buffer opcodes derive data-format from the instruction itself. DST_SEL comes from the resource, but is ignored for many operations.

_Table 52. Buffer Instructions_

|**Instruction**|**Data Format**|**DST SEL**|
|---|---|---|
|BUFFER_LOAD_&lt;type>|derived|identity|
|BUFFER_STORE_&lt;type>|derived|identity|
|BUFFER_ATOMIC_*|derived|identity|

**Instruction** : The instruction’s format field is used instead of the resource’s fields.

**Data format derived** : The data format is derived from the opcode and ignores the resource definition. For example, BUFFER_LOAD_U8 sets the data-format to uint-8.

The resource’s data format must not be INVALID; that format has specific meaning (unbound resource), and for that case the data format is not replaced by the instruction’s implied data format.

**DST_SEL identity** : Depending on the number of components in the data-format, this is: X000, XY00, XYZ0, or XYZW.

When the shader provides fewer components than the surface format, the first component is replicated to fill in the missing ones. E.g. if the surface has 4 components and the shader only supplies X and Y, the result is written with XYXX.

### 9.3.1. D16 Instructions

Load and store instructions also come in a "D16" variant. The D16 buffer instructions allow a shader program to load or store just 16 bits per work-item between VGPRs and memory. For stores, each 32bit VGPR holds two 16bit data elements that are passed to the VMEM unit which in turn, converts to the buffer format before writing to memory. For loads, data returned from the VMEM unit is converted to 16 bits and a pair of data are stored in each 32bit VGPR (LSBs first, then MSBs). Control over int vs. float is controlled by FORMAT. Conversion of float32 to float16 uses truncation; conversion of other input data formats uses round-to-nearest-even.

There are two variants of these instructions:

- D16 loads data into or stores data from the lower 16 bits of a VGPR.

- D16_HI loads data into or stores data from the upper 16 bits of a VGPR.

For example, BUFFER_LOAD_D16_U8 loads a byte per work-item from memory, converts it to a 16-bit integer, then loads it into the lower 16 bits of the data VGPR.

<!-- page 128 -->

## 9.4. Buffer Addressing

A **buffer** is a data structure in memory that is addressed with an **index** and an **offset** . The index points to a particular record of size **stride** bytes, and the offset is the byte-offset within the record. The **stride** comes from the resource, the index from a VGPR (or zero), and the offset from an SGPR or VGPR and also from the instruction itself.

_Table 53. BUFFER Instruction Fields for Addressing_

|**Field**|**Size**|**Description**|
|---|---|---|
|IOFFSET|24|Literal byte offset from the instruction.|
|IDXEN|1|Boolean: get per-lane index from VGPR when true, or no index when false.|
|OFFEN|1|Boolean: get per-lane offset from VGPR when true, or no offset when false. Note that IOFFSET is present<br>regardless of this bit.|

The "element size" for a buffer instruction is the amount of data the instruction transfers. It is determined by the FORMAT field for typed-buffer instructions, or from the opcode for untyped-buffer instructions, and is: 1, 2, 4, 8, 12 or 16 bytes. For example, format "16_16" has an element size of 4-bytes.

_Table 54. Buffer Resource Constant Fields for Addressing_

|**Field**|**Size**|**Description**|
|---|---|---|
|const_base|57|Base address of the buffer resource, in bytes.|
|const_stride|14|Stride of the record in bytes, then multiplied by stride_scale.|
|const_num_records|45|Number of records in the buffer.<br>In units of bytes. If num_records==0, considered an "unbound resource"; if<br>num_records==allOnes OOB checking is disabled.|
|const_swizzle_enable|1|Swizzle AOS according to stride, index_stride and element_size:<br>0: linear (stride * index + offset)<br>1: swizzle AOS according to stride, index_stride = 32, and element_size = 16B|
|const_index_stride|-|Implied by const_swizzle_enable to be 32.|

_Table 55. Address Components from GPRs_

|**Field**|**Size**|**Description**|
|---|---|---|
|SGPR_offset|32|An unsigned byte-offset to the address. Comes from an SGPR or M0.|
|VGPR_offset|32|An optional unsigned byte-offset. It is per-thread, and comes from a VGPR.|
|VGPR_index|32|An optional index value. It is per-thread and comes from a VGPR.|

The final buffer memory address is composed of three parts:

- the base address from the buffer resource (V#),

- the offset from the SGPR, and

- a buffer-offset that is calculated differently, depending on whether the buffer is linearly addressed (a simple Array-of-Structures calculation) or is swizzled.

**Address Calculation for a Linear Buffer**

```
ADDRESS = const_base + sgpr_offset + (0x1FFF_FFFF_FFFF &
   (IOFFSET + (inst_offen ? vgpr_offset : 0) + const_stride * (inst_idxen ? vgpr_index : 0)))
     ISA                      VGPR                 RSRC                      VGPR
```

<!-- page 129 -->

### 9.4.1. Range Checking

Buffer addresses are checked against the size of the memory buffer. Loads that are out of range return zero, and stores and atomics are dropped. Range checking is per-component for non-formatted loads and stores that are larger than one DWORD. Note that load/store_B64, B96 and B128 are considered "2-DWORD/3-DWORD/4-DWORD load/store", and each DWORD is bounds checked separately. The method of clamping is controlled by a 1-bit field in the buffer resource: OOB_SELECT (Out of Bounds select).

**Payload** below is the number of bytes the instruction transfers.

_Table 56. Buffer Out Of Bounds Selection_

|**Swizzle_EN**|**OOB Select**|**Out of Bounds if:**|
|---|---|---|
|0|0|(total_offset + payload) > numRecords|
|0|1|((total_offset + payload) > numRecords) \|\| ((offset + payload) > stride)|
|1|0,1|No bounds checking|

**Payload** is the size in bytes of the data transfer per lane. **offset** = sgpr_offset + inst_offset + vgpr_offset **stride** is the result of V#.stride after V#.stride_scale is applied **total_offset** = index*stride + offset, in bytes

**Notes:**

1. Loads that go out-of-range return zero (except for components with V#.dst_sel = SEL_1 that return 1).

2. Stores that are out-of-range do not store anything.

3. Load/store-B{64,96,128} and range-check per component. For typed-buffer, if any component of the thread is out of bounds, the whole thread is considered out of bounds and returns zero. For untyped-buffer, only the components that are out of bounds return zero.

#### 9.4.1.1. Structured Buffer

**The address calculation for swizzle_en==0 is:  (unswizzled structured buffer)**

```
   ADDR = Base  + baseOff + Ioff +  Stride * Vidx  + (OffEn ? Voff : 0)
          V#      SGPR      INST      V#     VGPR     INST    VGPR
```

NumRecords for structured buffer is in units of bytes.

#### 9.4.1.2. Raw Buffer

```
   ADDR = Base  + baseOff + Ioff +  (OffEn ? Voff : 0)
          V#      SGPR      INST      INST   VGPR
```

NumRecords for raw buffer is in units of bytes. This is an exact range check, meaning it includes the payload and handles multi-DWORD and unaligned correctly. The stride field is ignored.

<!-- page 130 -->

#### 9.4.1.3. Scratch Buffer

**The address calculation for swizzle_en = 0 is…(unswizzled scratch buffer)**

```
   ADDR = Base  + baseOffset + Ioff +  Stride * TID +  (OffEn ? Voff : 0)
          V#      SGPR          INST      V#    0..31    INST    VGPR
```

Swizzle of scratch buffer is also supported (and is typical). The MSBs of the TID (TID / 64) is folded into baseOffset. No range checking (using OOB mode 2).

#### 9.4.1.4. Scalar Memory

Scalar memory does the following, that works with RAW buffers and unswizzled structured buffers:

```
Addr =   Base  +   offset
           V#       SGPR or Inst
```

Address Out-of-Range if: offset >= num_records

**Notes**

1. Loads that go out-of-range return zero (except for components with V#.dst_sel = SEL_1 that return 1). Stores that are out of range do not store anything.

2. Atomics instruction are range-checked "all or nothing" - either entirely in or out.

3. Load/store-DWORD-x{2,3,4} perform range-check per component.

### 9.4.2. Swizzled Buffer Addressing

Swizzled addressing rearranges the data in the buffer that may improve cache locality for arrays of structures. A single fetch instruction must not fetch a unit larger than const_element_size. The buffer’s STRIDE must be a multiple of const_element_size.

**const_element_size is 16 bytes, depending on the setting of V#.swizzle_enable**

```
Index        = (IDXEN ? vgpr_index : 0)
index_msb      = index / const_index_stride
index_lsb      = index % const_index_stride
total_offset   = ( (OFFEN ? vgpr_offset : 0) + IOFFSET + sgpr_offset ) & 45'h1FFF_FFFF_FFFF
offset_msb     = total_offset / const_element_size
offset_lsb     = total_offset % const_element_size
buffer_offset  = (index_msb * const_stride + offset_msb * const_element_size) * const_index_stride +
                  index_lsb * const_element_size + offset_lsb
Final Address = const_base + buffer_offset
```

Restrictions and behavior with swizzled buffers:

<!-- page 131 -->

- 16-byte elements are not supported with const_element_size==3 (16byte)

- For 16-byte elements that are only DWORD-aligned, addresses to higher dwords are offset linearly from the address of the first dword

_Example of Buffer Swizzling_

![](images/x572.png)

## 9.5. Alignment

Atomics must be aligned to the data size, or they trigger a MEMVIOL.

Memory alignment enforcement is controlled by a configuration register: SH_MEM_CONFIG.alignment_mode.

Options are:

0. : DWORD - hardware automatically aligns request to the smaller of: element-size or DWORD.

<!-- page 132 -->

For DWORD or larger loads or stores of non-formatted ops (such as BUFFER_LOAD_DWORD), the two LSBs of the byte-address are ignored, thus forcing DWORD alignment. For ATOMICs this forces the required alignment by ignoring the LSBs until the atomic is payload aligned, this means 8-byte ATOMIC operations are forced to a greater alignment than DWORD.

1. : DWORD_STRICT - must be aligned to the smaller of: element-size or DWORD.

2. : STRICT - access must be aligned to data size

3. : UNALIGNED - any alignment is allowed (but atomics must still be aligned)

## 9.6. Buffer Resource

The buffer resource (V#) describes the location of a buffer in memory and the format of the data in the buffer. It is specified in four consecutive SGPRs (4-SGPR aligned) and sent to the texture cache with each buffer instruction.

_Table 57. Buffer Resource Descriptor_

|**Bits**|**Size**|**Name**|**Description**|
|---|---|---|---|
|56:0|57|Base address|Byte address.|
|101:57|45|Num_records|num_records is in bytes.<br>numRecords == all 1’s : OOB checking is disabled<br>numRecords == 0: “unbound resource”|
|107:102|6|Reserved|Reserved. set to zero.|
|121:108|14|Stride|In Bytes, 0-16383. (affected by"stride scale")|
|123:122|2|Stride Scale|Multiply the stride field by: 0: x1; 1: x4; 2: x8; 3: x32. Scale the stride field.<br>0 - Don’t apply a scale<br>1 - Stride x 4 - Multiply stride by 4. Maximum stride value 65,532, alignment is 4 bytes<br>i.e. Resultant possible stride values are: 0, 4, 8, 12, 16, ….. 65,532<br>2 - Stride x 8 - Multiply stride by 8. Maximum stride value 131,064, alignment is 8 bytes<br>3 - Stride x 32 - Multiply stride by 32. Maximum stride value 524,256, alignment is 32<br>bytes|
|124|1|swizzle Enable|0: linear (stride * index + offset)<br>1: swizzle AOS according to stride, index_stride = 32, and element_size = 16B|
|125|1|OOB Select|Sets the out of bounds determination rules:<br>0: oob = (total_offset + payload) > numRecords<br>1: oob = ( (total_offset + payload) > numRecords) \|\| ( (offset + payload) > stride)<br>Where:<br>- total_offset = index * stride + offset<br>- oob is only applied for swizzle_enable = 0<br>- numRecords is units of bytes|
|127:126|2|Type|Value == 0 for buffer. Overlaps upper two bits of four-bit TYPE field in 128-bit V#<br>resource.|

**Unbound Resources**

This is keyed off the "data-format" being set to zero (INVALID).

**Resource - Instruction mismatch**

If the resource type and instruction mismatch (e.g. a buffer resource with an image instruction, or an image resource with a buffer instruction), the instruction is ignored (loads return nothing and stores do not alter memory).

<!-- page 133 -->

_Table 58. Buffer and Image Data Formats_

|**#**|**Format**|**#**|**Format**|**#**|**Format**|
|---|---|---|---|---|---|
|0|INVALID|32|10_10_10_2_UNORM|64|8_SRGB|
|1|8_UNORM|33|10_10_10_2_SNORM|65|8_8_SRGB|
|2|8_SNORM|34|10_10_10_2_UINT|66|8_8_8_8_SRGB|
|3|8_USCALED|35|10_10_10_2_SINT|67|5_9_9_9_FLOAT|
|4|8_SSCALED|36|2_10_10_10_UNORM|68|5_6_5_UNORM|
|5|8_UINT|37|2_10_10_10_SNORM|69|1_5_5_5_UNORM|
|6|8_SINT|38|2_10_10_10_USCALED|70|5_5_5_1_UNORM|
|7|16_UNORM|39|2_10_10_10_SSCALED|71|4_4_4_4_UNORM|
|8|16_SNORM|40|2_10_10_10_UINT|72|4_4_UNORM|
|9|16_USCALED|41|2_10_10_10_SINT|73|1_UNORM|
|10|16_SSCALED|42|8_8_8_8_UNORM|74|1_REVERSED_UNORM|
|11|16_UINT|43|8_8_8_8_SNORM|75|32_FLOAT_CLAMP|
|12|16_SINT|44|8_8_8_8_USCALED|76|8_24_UNORM|
|13|16_FLOAT|45|8_8_8_8_SSCALED|77|8_24_UINT|
|14|8_8_UNORM|46|8_8_8_8_UINT|78|24_8_UNORM|
|15|8_8_SNORM|47|8_8_8_8_SINT|79|24_8_UINT|
|16|8_8_USCALED|48|32_32_UINT|80|X24_8_32_UINT|
|17|8_8_SSCALED|49|32_32_SINT|81|X24_8_32_FLOAT|
|18|8_8_UINT|50|32_32_FLOAT|82|GB_GR_UNORM|
|19|8_8_SINT|51|16_16_16_16_UNORM|83|GB_GR_SNORM|
|20|32_UINT|52|16_16_16_16_SNORM|84|GB_GR_UINT|
|21|32_SINT|53|16_16_16_16_USCALED|85|GB_GR_SRGB|
|22|32_FLOAT|54|16_16_16_16_SSCALED|86|BG_RG_UNORM|
|23|16_16_UNORM|55|16_16_16_16_UINT|87|BG_RG_SNORM|
|24|16_16_SNORM|56|16_16_16_16_SINT|88|BG_RG_UINT|
|25|16_16_USCALED|57|16_16_16_16_FLOAT|89|BG_RG_SRGB|
|26|16_16_SSCALED|58|32_32_32_UINT|||
|27|16_16_UINT|59|32_32_32_SINT||Compressed Formats|
|28|16_16_SINT|60|32_32_32_FLOAT|109|BC1_UNORM|
|29|16_16_FLOAT|61|32_32_32_32_UINT|110|BC1_SRGB|
|30|10_11_11_FLOAT|62|32_32_32_32_SINT|111|BC2_UNORM|
|31|11_11_10_FLOAT|63|32_32_32_32_FLOAT|112|BC2_SRGB|
|||||113|BC3_UNORM|
|||||114|BC3_SRGB|
|||||115|BC4_UNORM|
|||||116|BC4_SNORM|
|||||117|BC5_UNORM|
|||||118|BC5_SNORM|
|||||119|BC6_UFLOAT|
|||||120|BC6_SFLOAT|
|||||121|BC7_UNORM|
|||||122|BC7_SRGB|
|||||205|YCBCR_UNORM|
|||||206|YCBCR_SRGB|
|||||227|6E4_FLOAT|
