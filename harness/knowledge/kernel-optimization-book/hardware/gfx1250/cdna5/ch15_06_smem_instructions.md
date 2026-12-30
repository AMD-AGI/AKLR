<!-- page 304 -->

## 15.6. SMEM Instructions

![](images/x512.png)

#### S_LOAD_B32

Opcode: 0

Load 32 bits of data from the scalar memory into a scalar register.

**Expression**

```
calcAddr = CalcScalarGlobalAddr(SBASE.b32, SOFFSET.b32, IOFFSET.i32);
SDATA[31 : 0] = MEM[calcAddr].b32
```

**Notes**

If the offset is specified as an SGPR, the SGPR contains an UNSIGNED BYTE offset (the 2 LSBs are ignored). If the offset is specified as an immediate 24-bit constant, the constant is a SIGNED BYTE offset.

#### S_LOAD_B64

Opcode: 1

Load 64 bits of data from the scalar memory into a scalar register.

**Expression**

```
calcAddr = CalcScalarGlobalAddr(SBASE.b32, SOFFSET.b32, IOFFSET.i32);
SDATA[31 : 0] = MEM[calcAddr].b32;
SDATA[63 : 32] = MEM[calcAddr + 4U].b32
```

**Notes**

If the offset is specified as an SGPR, the SGPR contains an UNSIGNED BYTE offset (the 2 LSBs are ignored). If the offset is specified as an immediate 24-bit constant, the constant is a SIGNED BYTE offset.

#### S_LOAD_B128

Opcode: 2

Load 128 bits of data from the scalar memory into a scalar register.

**Expression**

```
calcAddr = CalcScalarGlobalAddr(SBASE.b32, SOFFSET.b32, IOFFSET.i32);
SDATA[31 : 0] = MEM[calcAddr].b32;
SDATA[63 : 32] = MEM[calcAddr + 4U].b32;
SDATA[95 : 64] = MEM[calcAddr + 8U].b32;
SDATA[127 : 96] = MEM[calcAddr + 12U].b32
```

<!-- page 305 -->

**Notes**

If the offset is specified as an SGPR, the SGPR contains an UNSIGNED BYTE offset (the 2 LSBs are ignored).

If the offset is specified as an immediate 24-bit constant, the constant is a SIGNED BYTE offset.

#### S_LOAD_B256

Opcode: 3

Load 256 bits of data from the scalar memory into a scalar register.

**Expression**

```
calcAddr = CalcScalarGlobalAddr(SBASE.b32, SOFFSET.b32, IOFFSET.i32);
SDATA[31 : 0] = MEM[calcAddr].b32;
SDATA[63 : 32] = MEM[calcAddr + 4U].b32;
SDATA[95 : 64] = MEM[calcAddr + 8U].b32;
SDATA[127 : 96] = MEM[calcAddr + 12U].b32;
SDATA[159 : 128] = MEM[calcAddr + 16U].b32;
SDATA[191 : 160] = MEM[calcAddr + 20U].b32;
SDATA[223 : 192] = MEM[calcAddr + 24U].b32;
SDATA[255 : 224] = MEM[calcAddr + 28U].b32
```

**Notes**

If the offset is specified as an SGPR, the SGPR contains an UNSIGNED BYTE offset (the 2 LSBs are ignored).

If the offset is specified as an immediate 24-bit constant, the constant is a SIGNED BYTE offset.

#### S_LOAD_B512

Opcode: 4

Load 512 bits of data from the scalar memory into a scalar register.

**Expression**

```
calcAddr = CalcScalarGlobalAddr(SBASE.b32, SOFFSET.b32, IOFFSET.i32);
SDATA[31 : 0] = MEM[calcAddr].b32;
SDATA[63 : 32] = MEM[calcAddr + 4U].b32;
SDATA[95 : 64] = MEM[calcAddr + 8U].b32;
SDATA[127 : 96] = MEM[calcAddr + 12U].b32;
SDATA[159 : 128] = MEM[calcAddr + 16U].b32;
SDATA[191 : 160] = MEM[calcAddr + 20U].b32;
SDATA[223 : 192] = MEM[calcAddr + 24U].b32;
SDATA[255 : 224] = MEM[calcAddr + 28U].b32;
SDATA[287 : 256] = MEM[calcAddr + 32U].b32;
SDATA[319 : 288] = MEM[calcAddr + 36U].b32;
SDATA[351 : 320] = MEM[calcAddr + 40U].b32;
SDATA[383 : 352] = MEM[calcAddr + 44U].b32;
SDATA[415 : 384] = MEM[calcAddr + 48U].b32;
SDATA[447 : 416] = MEM[calcAddr + 52U].b32;
SDATA[479 : 448] = MEM[calcAddr + 56U].b32;
SDATA[511 : 480] = MEM[calcAddr + 60U].b32
```

<!-- page 306 -->

**Notes**

If the offset is specified as an SGPR, the SGPR contains an UNSIGNED BYTE offset (the 2 LSBs are ignored).

If the offset is specified as an immediate 24-bit constant, the constant is a SIGNED BYTE offset.

#### S_LOAD_B96

Opcode: 5

Load 96 bits of data from the scalar memory into a scalar register.

**Expression**

```
calcAddr = CalcScalarGlobalAddr(SBASE.b32, SOFFSET.b32, IOFFSET.i32);
SDATA[31 : 0] = MEM[calcAddr].b32;
SDATA[63 : 32] = MEM[calcAddr + 4U].b32;
SDATA[95 : 64] = MEM[calcAddr + 8U].b32
```

**Notes**

If the offset is specified as an SGPR, the SGPR contains an UNSIGNED BYTE offset (the 2 LSBs are ignored).

If the offset is specified as an immediate 24-bit constant, the constant is a SIGNED BYTE offset.

#### S_LOAD_I8

Opcode: 8

Load 8 bits of signed data from the scalar memory, sign extend to 32 bits and store the result into a scalar register.

**Expression**

```
SDATA.i32 = 32'I(signext(MEM[ADDR].i8))
```

**Notes**

If the offset is specified as an SGPR, the SGPR contains an UNSIGNED BYTE offset .

If the offset is specified as an immediate 24-bit constant, the constant is a SIGNED BYTE offset.

<!-- page 307 -->

#### S_LOAD_U8

Opcode: 9

Load 8 bits of unsigned data from the scalar memory, zero extend to 32 bits and store the result into a scalar register.

**Expression**

```
SDATA.u32 = 32'U({ 24'0U, MEM[ADDR].u8 })
```

**Notes**

If the offset is specified as an SGPR, the SGPR contains an UNSIGNED BYTE offset .

If the offset is specified as an immediate 24-bit constant, the constant is a SIGNED BYTE offset.

#### S_LOAD_I16

Opcode: 10

Load 16 bits of signed data from the scalar memory, sign extend to 32 bits and store the result into a scalar register.

**Expression**

```
SDATA.i32 = 32'I(signext(MEM[ADDR].i16))
```

**Notes**

If the offset is specified as an SGPR, the SGPR contains an UNSIGNED BYTE offset (one LSB is ignored).

If the offset is specified as an immediate 24-bit constant, the constant is a SIGNED BYTE offset.

#### S_LOAD_U16

Opcode: 11

Load 16 bits of unsigned data from the scalar memory, zero extend to 32 bits and store the result into a scalar register.

**Expression**

```
SDATA.u32 = 32'U({ 16'0U, MEM[ADDR].u16 })
```

**Notes**

If the offset is specified as an SGPR, the SGPR contains an UNSIGNED BYTE offset (one LSB is ignored).

<!-- page 308 -->

If the offset is specified as an immediate 24-bit constant, the constant is a SIGNED BYTE offset.

#### S_BUFFER_LOAD_B32

Opcode: 16

Load 32 bits of data from a scalar buffer surface into a scalar register.

**Expression**

```
calcAddr = CalcScalarBufferAddr(SBASE.b32, SOFFSET.b32, IOFFSET.i32);
SDATA[31 : 0] = MEM[calcAddr].b32
```

**Notes**

If the offset is specified as an SGPR, the SGPR contains an UNSIGNED BYTE offset (the 2 LSBs are ignored).

If the offset is specified as an immediate 24-bit constant, the constant is a SIGNED BYTE offset.

#### S_BUFFER_LOAD_B64

Opcode: 17

Load 64 bits of data from a scalar buffer surface into a scalar register.

**Expression**

```
calcAddr = CalcScalarBufferAddr(SBASE.b32, SOFFSET.b32, IOFFSET.i32);
SDATA[31 : 0] = MEM[calcAddr].b32;
SDATA[63 : 32] = MEM[calcAddr + 4U].b32
```

**Notes**

If the offset is specified as an SGPR, the SGPR contains an UNSIGNED BYTE offset (the 2 LSBs are ignored).

If the offset is specified as an immediate 24-bit constant, the constant is a SIGNED BYTE offset.

#### S_BUFFER_LOAD_B128

Opcode: 18

Load 128 bits of data from a scalar buffer surface into a scalar register.

**Expression**

```
calcAddr = CalcScalarBufferAddr(SBASE.b32, SOFFSET.b32, IOFFSET.i32);
SDATA[31 : 0] = MEM[calcAddr].b32;
SDATA[63 : 32] = MEM[calcAddr + 4U].b32;
SDATA[95 : 64] = MEM[calcAddr + 8U].b32;
SDATA[127 : 96] = MEM[calcAddr + 12U].b32
```

<!-- page 309 -->

**Notes**

If the offset is specified as an SGPR, the SGPR contains an UNSIGNED BYTE offset (the 2 LSBs are ignored).

If the offset is specified as an immediate 24-bit constant, the constant is a SIGNED BYTE offset.

#### S_BUFFER_LOAD_B256

Opcode: 19

Load 256 bits of data from a scalar buffer surface into a scalar register.

**Expression**

```
calcAddr = CalcScalarBufferAddr(SBASE.b32, SOFFSET.b32, IOFFSET.i32);
SDATA[31 : 0] = MEM[calcAddr].b32;
SDATA[63 : 32] = MEM[calcAddr + 4U].b32;
SDATA[95 : 64] = MEM[calcAddr + 8U].b32;
SDATA[127 : 96] = MEM[calcAddr + 12U].b32;
SDATA[159 : 128] = MEM[calcAddr + 16U].b32;
SDATA[191 : 160] = MEM[calcAddr + 20U].b32;
SDATA[223 : 192] = MEM[calcAddr + 24U].b32;
SDATA[255 : 224] = MEM[calcAddr + 28U].b32
```

**Notes**

If the offset is specified as an SGPR, the SGPR contains an UNSIGNED BYTE offset (the 2 LSBs are ignored).

If the offset is specified as an immediate 24-bit constant, the constant is a SIGNED BYTE offset.

#### S_BUFFER_LOAD_B512

Opcode: 20

Load 512 bits of data from a scalar buffer surface into a scalar register.

**Expression**

```
calcAddr = CalcScalarBufferAddr(SBASE.b32, SOFFSET.b32, IOFFSET.i32);
SDATA[31 : 0] = MEM[calcAddr].b32;
SDATA[63 : 32] = MEM[calcAddr + 4U].b32;
SDATA[95 : 64] = MEM[calcAddr + 8U].b32;
SDATA[127 : 96] = MEM[calcAddr + 12U].b32;
SDATA[159 : 128] = MEM[calcAddr + 16U].b32;
SDATA[191 : 160] = MEM[calcAddr + 20U].b32;
SDATA[223 : 192] = MEM[calcAddr + 24U].b32;
SDATA[255 : 224] = MEM[calcAddr + 28U].b32;
SDATA[287 : 256] = MEM[calcAddr + 32U].b32;
SDATA[319 : 288] = MEM[calcAddr + 36U].b32;
SDATA[351 : 320] = MEM[calcAddr + 40U].b32;
SDATA[383 : 352] = MEM[calcAddr + 44U].b32;
SDATA[415 : 384] = MEM[calcAddr + 48U].b32;
SDATA[447 : 416] = MEM[calcAddr + 52U].b32;
SDATA[479 : 448] = MEM[calcAddr + 56U].b32;
SDATA[511 : 480] = MEM[calcAddr + 60U].b32
```

<!-- page 310 -->

**Notes**

If the offset is specified as an SGPR, the SGPR contains an UNSIGNED BYTE offset (the 2 LSBs are ignored).

If the offset is specified as an immediate 24-bit constant, the constant is a SIGNED BYTE offset.

#### S_BUFFER_LOAD_B96

Opcode: 21

Load 96 bits of data from a scalar buffer surface into a scalar register.

**Expression**

```
calcAddr = CalcScalarBufferAddr(SBASE.b32, SOFFSET.b32, IOFFSET.i32);
SDATA[31 : 0] = MEM[calcAddr].b32;
SDATA[63 : 32] = MEM[calcAddr + 4U].b32;
SDATA[95 : 64] = MEM[calcAddr + 8U].b32
```

**Notes**

If the offset is specified as an SGPR, the SGPR contains an UNSIGNED BYTE offset (the 2 LSBs are ignored).

If the offset is specified as an immediate 24-bit constant, the constant is a SIGNED BYTE offset.

#### S_BUFFER_LOAD_I8

Opcode: 24

Load 8 bits of signed data from a scalar buffer surface, sign extend to 32 bits and store the result into a scalar register.

**Expression**

```
SDATA.i32 = 32'I(signext(MEM[ADDR].i8))
```

**Notes**

If the offset is specified as an SGPR, the SGPR contains an UNSIGNED BYTE offset .

If the offset is specified as an immediate 24-bit constant, the constant is a SIGNED BYTE offset.

<!-- page 311 -->

#### S_BUFFER_LOAD_U8

Opcode: 25

Load 8 bits of unsigned data from a scalar buffer surface, zero extend to 32 bits and store the result into a scalar register.

**Expression**

```
SDATA.u32 = 32'U({ 24'0U, MEM[ADDR].u8 })
```

**Notes**

If the offset is specified as an SGPR, the SGPR contains an UNSIGNED BYTE offset .

If the offset is specified as an immediate 24-bit constant, the constant is a SIGNED BYTE offset.

#### S_BUFFER_LOAD_I16

Opcode: 26

Load 16 bits of signed data from a scalar buffer surface, sign extend to 32 bits and store the result into a scalar register.

**Expression**

```
SDATA.i32 = 32'I(signext(MEM[ADDR].i16))
```

**Notes**

If the offset is specified as an SGPR, the SGPR contains an UNSIGNED BYTE offset (one LSB is ignored).

If the offset is specified as an immediate 24-bit constant, the constant is a SIGNED BYTE offset.

#### S_BUFFER_LOAD_U16

Opcode: 27

Load 16 bits of unsigned data from a scalar buffer surface, zero extend to 32 bits and store the result into a scalar register.

**Expression**

```
SDATA.u32 = 32'U({ 16'0U, MEM[ADDR].u16 })
```

**Notes**

If the offset is specified as an SGPR, the SGPR contains an UNSIGNED BYTE offset (one LSB is ignored).

If the offset is specified as an immediate 24-bit constant, the constant is a SIGNED BYTE offset.

<!-- page 312 -->

#### S_DCACHE_INV

Opcode: 33

Invalidate the scalar data L0 cache.

#### S_PREFETCH_INST

Opcode: 36

Prefetch instructions into the shader instruction cache, relative to a base address provided. If SCALAR_PREFETCH_EN is 0 for this wavefront then this instruction is treated as a NOP. Scalar cache does not send completion or error status to the wave.

**Expression**

```
if MODE.SCALAR_PREFETCH_EN.u1 then
    mem_addr = (64'U(S0[63 : 0].i64 + 64'I(IOFFSET.i24)) & 0xffffffffffffff80ULL);
    // Force 128B alignment
    length = S2.u32;
    // SGPR or M0
    length += SDATA.u32;
    // SDATA is an immediate
    length = (length & 31U);
    // Length restricted to 0..31
    length = (length + 1U) * 128U;
    // Prefetch 1-32 cachelines, units of 128B
    PrefetchScalarInst(mem_addr, length)
endif
```

#### S_PREFETCH_INST_PC_REL

Opcode: 37

Prefetch instructions into the shader instruction cache, relative to the current PC address.

If SCALAR_PREFETCH_EN is 0 for this wavefront then this instruction is treated as a NOP. Scalar cache does not send completion or error status to the wave.

**Expression**

```
if MODE.SCALAR_PREFETCH_EN.u1 then
    mem_addr = (64'U(PC[63 : 0].i64 + 64'I(IOFFSET.i24) + 8LL) & 0xffffffffffffff80ULL);
    // Force 128B alignment
    length = S1.u32;
    // SGPR or M0
    length += SDATA.u32;
    // SDATA is an immediate
    length = (length & 31U);
    // Length restricted to 0..31
    length = (length + 1U) * 128U;
    // Prefetch 1-32 cachelines, units of 128B
    PrefetchScalarInst(mem_addr, length)
endif
```

<!-- page 313 -->

#### S_PREFETCH_DATA

Opcode: 38

Prefetch data into the scalar data cache, relative to a base address provided.

If SCALAR_PREFETCH_EN is 0 for this wavefront then this instruction is treated as a NOP.

Scalar cache does not send completion or error status to the wave.

**Expression**

```
if MODE.SCALAR_PREFETCH_EN.u1 then
    mem_addr = (64'U(S0[63 : 0].i64 + 64'I(IOFFSET.i24)) & 0xffffffffffffff80ULL);
    // Force 128B alignment
    length = S2.u32;
    // SGPR or M0
    length += SDATA.u32;
    // SDATA is an immediate
    length = (length & 31U);
    // Length restricted to 0..31
    length = (length + 1U) * 128U;
    // Prefetch 1-32 cachelines, units of 128B
    PrefetchScalarData(mem_addr, length)
endif
```

#### S_BUFFER_PREFETCH_DATA

Opcode: 39

Prefetch data into the scalar data cache, relative to a base address provided in a resource descriptor constant. If SCALAR_PREFETCH_EN is 0 for this wavefront then this instruction is treated as a NOP.

Scalar cache does not send completion or error status to the wave.

**Expression**

```
if MODE.SCALAR_PREFETCH_EN.u1 then
    mem_addr = (64'U(S0[47 : 0].i64 + 64'I(IOFFSET.i24)) & 0xffffffffffffff80ULL);
    // Force 128B alignment
    length = S2.u32;
    // SGPR or M0
    length += SDATA.u32;
    // SDATA is an immediate
    length = (length & 31U);
    // Length restricted to 0..31
    length = (length + 1U) * 128U;
    // Prefetch 1-32 cachelines, units of 128B
    PrefetchScalarData(mem_addr, length)
endif
```

<!-- page 314 -->

**Notes**

The scalar address operand is typically the first two dwords of a buffer resource constant. This instruction masks and shifts the value to construct the equivalent byte address.

#### S_PREFETCH_DATA_PC_REL

Opcode: 40

Prefetch data into the scalar data cache, relative to the current PC address.

If SCALAR_PREFETCH_EN is 0 for this wavefront then this instruction is treated as a NOP.

Scalar cache does not send completion or error status to the wave.

**Expression**

```
if MODE.SCALAR_PREFETCH_EN.u1 then
    mem_addr = (64'U(PC[63 : 0].i64 + 64'I(IOFFSET.i24) + 8LL) & 0xffffffffffffff80ULL);
    // Force 128B alignment
    length = S1.u32;
    // SGPR or M0
    length += SDATA.u32;
    // SDATA is an immediate
    length = (length & 31U);
    // Length restricted to 0..31
    length = (length + 1U) * 128U;
    // Prefetch 1-32 cachelines, units of 128B
    PrefetchScalarData(mem_addr, length)
endif
```
