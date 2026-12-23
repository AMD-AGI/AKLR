<!-- page 760 -->

## 15.16. VBUFFER Instructions

The bitfield map of the VBUFFER format is:

![](images/x544.png)

#### BUFFER_LOAD_U8

Opcode: 16

Load 8 bits of unsigned data from a buffer surface, zero extend to 32 bits and store the result into a vector register.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
VDATA.u32 = 32'U({ 24'0U, MEM[calcAddr].u8 })
```

#### BUFFER_LOAD_I8

Opcode: 17

Load 8 bits of signed data from a buffer surface, sign extend to 32 bits and store the result into a vector register.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
VDATA.i32 = 32'I(signext(MEM[calcAddr].i8))
```

#### BUFFER_LOAD_U16

Opcode: 18

Load 16 bits of unsigned data from a buffer surface, zero extend to 32 bits and store the result into a vector register.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
VDATA.u32 = 32'U({ 16'0U, MEM[calcAddr].u16 })
```

#### BUFFER_LOAD_I16

Opcode: 19

Load 16 bits of signed data from a buffer surface, sign extend to 32 bits and store the result into a vector

<!-- page 761 -->

register.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
VDATA.i32 = 32'I(signext(MEM[calcAddr].i16))
```

#### BUFFER_LOAD_B32

Opcode: 20

Load 32 bits of data from a buffer surface into a vector register.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
VDATA[31 : 0] = MEM[calcAddr].b32
```

#### BUFFER_LOAD_B64

Opcode: 21

Load 64 bits of data from a buffer surface into a vector register.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
VDATA[31 : 0] = MEM[calcAddr].b32;
VDATA[63 : 32] = MEM[calcAddr + 4U].b32
```

#### BUFFER_LOAD_B96

Opcode: 22

Load 96 bits of data from a buffer surface into a vector register.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
VDATA[31 : 0] = MEM[calcAddr].b32;
VDATA[63 : 32] = MEM[calcAddr + 4U].b32;
VDATA[95 : 64] = MEM[calcAddr + 8U].b32
```

#### BUFFER_LOAD_B128

Opcode: 23

Load 128 bits of data from a buffer surface into a vector register.

<!-- page 762 -->

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
VDATA[31 : 0] = MEM[calcAddr].b32;
VDATA[63 : 32] = MEM[calcAddr + 4U].b32;
VDATA[95 : 64] = MEM[calcAddr + 8U].b32;
VDATA[127 : 96] = MEM[calcAddr + 12U].b32
```

#### BUFFER_STORE_B8

Opcode: 24

Store 8 bits of data from a vector register into a buffer surface.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
MEM[calcAddr].b8 = VDATA[7 : 0]
```

#### BUFFER_STORE_B16

Opcode: 25

Store 16 bits of data from a vector register into a buffer surface.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
MEM[calcAddr].b16 = VDATA[15 : 0]
```

#### BUFFER_STORE_B32

Opcode: 26

Store 32 bits of data from vector input registers into a buffer surface.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
MEM[calcAddr].b32 = VDATA[31 : 0]
```

#### BUFFER_STORE_B64

Opcode: 27

Store 64 bits of data from vector input registers into a buffer surface.

**Expression**

<!-- page 763 -->

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
MEM[calcAddr].b32 = VDATA[31 : 0];
MEM[calcAddr + 4U].b32 = VDATA[63 : 32]
```

#### BUFFER_STORE_B96

Opcode: 28

Store 96 bits of data from vector input registers into a buffer surface.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
MEM[calcAddr].b32 = VDATA[31 : 0];
MEM[calcAddr + 4U].b32 = VDATA[63 : 32];
MEM[calcAddr + 8U].b32 = VDATA[95 : 64]
```

#### BUFFER_STORE_B128

Opcode: 29

Store 128 bits of data from vector input registers into a buffer surface.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
MEM[calcAddr].b32 = VDATA[31 : 0];
MEM[calcAddr + 4U].b32 = VDATA[63 : 32];
MEM[calcAddr + 8U].b32 = VDATA[95 : 64];
MEM[calcAddr + 12U].b32 = VDATA[127 : 96]
```

#### BUFFER_LOAD_D16_U8

Opcode: 30

Load 8 bits of unsigned data from a buffer surface, zero extend to 16 bits and store the result into the low 16 bits of a 32-bit vector register.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
VDATA[15 : 0].u16 = 16'U({ 8'0U, MEM[calcAddr].u8 });
// VDATA[31:16] is preserved.
```

#### BUFFER_LOAD_D16_I8

Opcode: 31

<!-- page 764 -->

Load 8 bits of signed data from a buffer surface, sign extend to 16 bits and store the result into the low 16 bits of a 32-bit vector register.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
VDATA[15 : 0].i16 = 16'I(signext(MEM[calcAddr].i8));
// VDATA[31:16] is preserved.
```

#### BUFFER_LOAD_D16_B16

Opcode: 32

Load 16 bits of unsigned data from a buffer surface and store the result into the low 16 bits of a 32-bit vector register.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
VDATA[15 : 0].b16 = MEM[calcAddr].b16;
// VDATA[31:16] is preserved.
```

#### BUFFER_LOAD_D16_HI_U8

Opcode: 33

Load 8 bits of unsigned data from a buffer surface, zero extend to 16 bits and store the result into the high 16 bits of a 32-bit vector register.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
VDATA[31 : 16].u16 = 16'U({ 8'0U, MEM[calcAddr].u8 });
// VDATA[15:0] is preserved.
```

#### BUFFER_LOAD_D16_HI_I8

Opcode: 34

Load 8 bits of signed data from a buffer surface, sign extend to 16 bits and store the result into the high 16 bits of a 32-bit vector register.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
VDATA[31 : 16].i16 = 16'I(signext(MEM[calcAddr].i8));
// VDATA[15:0] is preserved.
```

<!-- page 765 -->

#### BUFFER_LOAD_D16_HI_B16

Opcode: 35

Load 16 bits of unsigned data from a buffer surface and store the result into the high 16 bits of a 32-bit vector register.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
VDATA[31 : 16].b16 = MEM[calcAddr].b16;
// VDATA[15:0] is preserved.
```

#### BUFFER_STORE_D16_HI_B8

Opcode: 36

Store 8 bits of data from the high 16 bits of a 32-bit vector register into a buffer surface.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
MEM[calcAddr].b8 = VDATA[23 : 16]
```

#### BUFFER_STORE_D16_HI_B16

Opcode: 37

Store 16 bits of data from the high 16 bits of a 32-bit vector register into a buffer surface.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
MEM[calcAddr].b16 = VDATA[31 : 16]
```

#### BUFFER_ATOMIC_SWAP_B32

Opcode: 51

Swap an unsigned 32-bit integer value in the data register with a location in a buffer surface. Store the original value from buffer surface into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
tmp = MEM[calcAddr].b32;
MEM[calcAddr].b32 = DATA.b32;
RETURN_DATA.b32 = tmp
```

<!-- page 766 -->

#### BUFFER_ATOMIC_CMPSWAP_B32

Opcode: 52

Compare two unsigned 32-bit integer values stored in the data comparison register and a location in a buffer surface. Modify the memory location with a value in the data source register iff the comparison is equal. Store the original value from buffer surface into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u32;
src = DATA[31 : 0].u32;
cmp = DATA[63 : 32].u32;
MEM[calcAddr].u32 = tmp == cmp ? src : tmp;
RETURN_DATA.u32 = tmp
```

#### BUFFER_ATOMIC_ADD_U32

Opcode: 53

Add two unsigned 32-bit integer values stored in the data register and a location in a buffer surface. Store the original value from buffer surface into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u32;
MEM[calcAddr].u32 += DATA.u32;
RETURN_DATA.u32 = tmp
```

#### BUFFER_ATOMIC_SUB_U32

Opcode: 54

Subtract an unsigned 32-bit integer value stored in the data register from a value stored in a location in a buffer surface. Store the original value from buffer surface into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u32;
MEM[calcAddr].u32 -= DATA.u32;
RETURN_DATA.u32 = tmp
```

#### BUFFER_ATOMIC_SUB_CLAMP_U32

Opcode: 55

<!-- page 767 -->

Subtract an unsigned 32-bit integer location in a buffer surface from a value in the data register and clamp the result to zero. Store the original value from buffer surface into a vector register iff the temporal hint enables atomic return.

**Expression**

```
declare new_value : 32'U;
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
old_value = MEM[calcAddr].u32;
if old_value < DATA.u32 then
    new_value = 0U
else
    new_value = old_value - DATA.u32
endif;
MEM[calcAddr].u32 = new_value;
RETURN_DATA.u32 = old_value
```

#### BUFFER_ATOMIC_MIN_I32

Opcode: 56

Select the minimum of two signed 32-bit integer inputs, given two values stored in the data register and a location in a buffer surface. Update the buffer surface with the selected value. Store the original value from buffer surface into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
tmp = MEM[calcAddr].i32;
src = DATA.i32;
MEM[calcAddr].i32 = src < tmp ? src : tmp;
RETURN_DATA.i32 = tmp
```

#### BUFFER_ATOMIC_MIN_U32

Opcode: 57

Select the minimum of two unsigned 32-bit integer inputs, given two values stored in the data register and a location in a buffer surface. Update the buffer surface with the selected value. Store the original value from buffer surface into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u32;
src = DATA.u32;
MEM[calcAddr].u32 = src < tmp ? src : tmp;
RETURN_DATA.u32 = tmp
```

<!-- page 768 -->

#### BUFFER_ATOMIC_MAX_I32

Opcode: 58

Select the maximum of two signed 32-bit integer inputs, given two values stored in the data register and a location in a buffer surface. Update the buffer surface with the selected value. Store the original value from buffer surface into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
tmp = MEM[calcAddr].i32;
src = DATA.i32;
MEM[calcAddr].i32 = src >= tmp ? src : tmp;
RETURN_DATA.i32 = tmp
```

#### BUFFER_ATOMIC_MAX_U32

Opcode: 59

Select the maximum of two unsigned 32-bit integer inputs, given two values stored in the data register and a location in a buffer surface. Update the buffer surface with the selected value. Store the original value from buffer surface into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u32;
src = DATA.u32;
MEM[calcAddr].u32 = src >= tmp ? src : tmp;
RETURN_DATA.u32 = tmp
```

#### BUFFER_ATOMIC_AND_B32

Opcode: 60

Calculate bitwise AND given two unsigned 32-bit integer values stored in the data register and a location in a buffer surface. Store the original value from buffer surface into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
tmp = MEM[calcAddr].b32;
MEM[calcAddr].b32 = (tmp & DATA.b32);
RETURN_DATA.b32 = tmp
```

#### BUFFER_ATOMIC_OR_B32

Opcode: 61

<!-- page 769 -->

Calculate bitwise OR given two unsigned 32-bit integer values stored in the data register and a location in a buffer surface. Store the original value from buffer surface into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
tmp = MEM[calcAddr].b32;
MEM[calcAddr].b32 = (tmp | DATA.b32);
RETURN_DATA.b32 = tmp
```

#### BUFFER_ATOMIC_XOR_B32

Opcode: 62

Calculate bitwise XOR given two unsigned 32-bit integer values stored in the data register and a location in a buffer surface. Store the original value from buffer surface into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
tmp = MEM[calcAddr].b32;
MEM[calcAddr].b32 = (tmp ^ DATA.b32);
RETURN_DATA.b32 = tmp
```

#### BUFFER_ATOMIC_INC_U32

Opcode: 63

Increment an unsigned 32-bit integer value from a location in a buffer surface with wraparound to 0 if the value exceeds a value in the data register. Store the original value from buffer surface into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u32;
src = DATA.u32;
MEM[calcAddr].u32 = tmp >= src ? 0U : tmp + 1U;
RETURN_DATA.u32 = tmp
```

#### BUFFER_ATOMIC_DEC_U32

Opcode: 64

Decrement an unsigned 32-bit integer value from a location in a buffer surface with wraparound to a value in the data register if the decrement yields a negative value. Store the original value from buffer surface into a vector register iff the temporal hint enables atomic return.

<!-- page 770 -->

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u32;
src = DATA.u32;
MEM[calcAddr].u32 = ((tmp == 0U) || (tmp > src)) ? src : tmp - 1U;
RETURN_DATA.u32 = tmp
```

#### BUFFER_ATOMIC_SWAP_B64

Opcode: 65

Swap an unsigned 64-bit integer value in the data register with a location in a buffer surface. Store the original value from buffer surface into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
tmp = MEM[calcAddr].b64;
MEM[calcAddr].b64 = DATA.b64;
RETURN_DATA.b64 = tmp
```

#### BUFFER_ATOMIC_CMPSWAP_B64

Opcode: 66

Compare two unsigned 64-bit integer values stored in the data comparison register and a location in a buffer surface. Modify the memory location with a value in the data source register iff the comparison is equal. Store the original value from buffer surface into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u64;
src = DATA[63 : 0].u64;
cmp = DATA[127 : 64].u64;
MEM[calcAddr].u64 = tmp == cmp ? src : tmp;
RETURN_DATA.u64 = tmp
```

#### BUFFER_ATOMIC_ADD_U64

Opcode: 67

Add two unsigned 64-bit integer values stored in the data register and a location in a buffer surface. Store the original value from buffer surface into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u64;
MEM[calcAddr].u64 += DATA.u64;
RETURN_DATA.u64 = tmp
```

<!-- page 771 -->

#### BUFFER_ATOMIC_SUB_U64

Opcode: 68

Subtract an unsigned 64-bit integer value stored in the data register from a value stored in a location in a buffer surface. Store the original value from buffer surface into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u64;
MEM[calcAddr].u64 -= DATA.u64;
RETURN_DATA.u64 = tmp
```

#### BUFFER_ATOMIC_MIN_I64

Opcode: 69

Select the minimum of two signed 64-bit integer inputs, given two values stored in the data register and a location in a buffer surface. Update the buffer surface with the selected value. Store the original value from buffer surface into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
tmp = MEM[calcAddr].i64;
src = DATA.i64;
MEM[calcAddr].i64 = src < tmp ? src : tmp;
RETURN_DATA.i64 = tmp
```

#### BUFFER_ATOMIC_MIN_U64

Opcode: 70

Select the minimum of two unsigned 64-bit integer inputs, given two values stored in the data register and a location in a buffer surface. Update the buffer surface with the selected value. Store the original value from buffer surface into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u64;
src = DATA.u64;
MEM[calcAddr].u64 = src < tmp ? src : tmp;
RETURN_DATA.u64 = tmp
```

<!-- page 772 -->

#### BUFFER_ATOMIC_MAX_I64

Opcode: 71

Select the maximum of two signed 64-bit integer inputs, given two values stored in the data register and a location in a buffer surface. Update the buffer surface with the selected value. Store the original value from buffer surface into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
tmp = MEM[calcAddr].i64;
src = DATA.i64;
MEM[calcAddr].i64 = src >= tmp ? src : tmp;
RETURN_DATA.i64 = tmp
```

#### BUFFER_ATOMIC_MAX_U64

Opcode: 72

Select the maximum of two unsigned 64-bit integer inputs, given two values stored in the data register and a location in a buffer surface. Update the buffer surface with the selected value. Store the original value from buffer surface into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u64;
src = DATA.u64;
MEM[calcAddr].u64 = src >= tmp ? src : tmp;
RETURN_DATA.u64 = tmp
```

#### BUFFER_ATOMIC_AND_B64

Opcode: 73

Calculate bitwise AND given two unsigned 64-bit integer values stored in the data register and a location in a buffer surface. Store the original value from buffer surface into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
tmp = MEM[calcAddr].b64;
MEM[calcAddr].b64 = (tmp & DATA.b64);
RETURN_DATA.b64 = tmp
```

<!-- page 773 -->

#### BUFFER_ATOMIC_OR_B64

Opcode: 74

Calculate bitwise OR given two unsigned 64-bit integer values stored in the data register and a location in a buffer surface. Store the original value from buffer surface into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
tmp = MEM[calcAddr].b64;
MEM[calcAddr].b64 = (tmp | DATA.b64);
RETURN_DATA.b64 = tmp
```

#### BUFFER_ATOMIC_XOR_B64

Opcode: 75

Calculate bitwise XOR given two unsigned 64-bit integer values stored in the data register and a location in a buffer surface. Store the original value from buffer surface into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
tmp = MEM[calcAddr].b64;
MEM[calcAddr].b64 = (tmp ^ DATA.b64);
RETURN_DATA.b64 = tmp
```

#### BUFFER_ATOMIC_INC_U64

Opcode: 76

Increment an unsigned 64-bit integer value from a location in a buffer surface with wraparound to 0 if the value exceeds a value in the data register. Store the original value from buffer surface into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u64;
src = DATA.u64;
MEM[calcAddr].u64 = tmp >= src ? 0ULL : tmp + 1ULL;
RETURN_DATA.u64 = tmp
```

#### BUFFER_ATOMIC_DEC_U64

Opcode: 77

<!-- page 774 -->

Decrement an unsigned 64-bit integer value from a location in a buffer surface with wraparound to a value in the data register if the decrement yields a negative value. Store the original value from buffer surface into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u64;
src = DATA.u64;
MEM[calcAddr].u64 = ((tmp == 0ULL) || (tmp > src)) ? src : tmp - 1ULL;
RETURN_DATA.u64 = tmp
```

#### BUFFER_ATOMIC_COND_SUB_U32

Opcode: 80

Subtract an unsigned 32-bit integer value in the data register from a location in a buffer surface only if the memory value is greater than or equal to the data register value. Store the original value from buffer surface into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u32;
src = DATA.u32;
MEM[calcAddr].u32 = tmp >= src ? tmp - src : tmp;
RETURN_DATA.u32 = tmp
```

#### BUFFER_ATOMIC_MIN_NUM_F32

Opcode: 81

Select the IEEE minimumNumber() of two single-precision float inputs, given two values stored in the data register and a location in a buffer surface. Update the buffer surface with the selected value. Store the original value from buffer surface into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
tmp = MEM[calcAddr].f32;
src = DATA.f32;
if (isNAN(64'F(src.f32)) && isNAN(64'F(tmp.f32))) then
    MEM[calcAddr].f32 = 32'F(cvtToQuietNAN(64'F(src.f32)))
elsif isNAN(64'F(src.f32)) then
    MEM[calcAddr].f32 = tmp.f32
elsif isNAN(64'F(tmp.f32)) then
    MEM[calcAddr].f32 = src.f32
elsif ((src.f32 < tmp.f32) || ((abs(src.f32) == 0.0F) && (abs(tmp.f32) == 0.0F) && sign(src.f32) &&
!sign(tmp.f32))) then
    // NOTE: -0<+0 is TRUE in this comparison
    MEM[calcAddr].f32 = src.f32
else
    MEM[calcAddr].f32 = tmp.f32
endif;
RETURN_DATA.f32 = tmp
```

<!-- page 775 -->

**Notes**

Floating-point compare handles NAN/INF/denorm.

#### BUFFER_ATOMIC_MAX_NUM_F32

Opcode: 82

Select the IEEE maximumNumber() of two single-precision float inputs, given two values stored in the data register and a location in a buffer surface. Update the buffer surface with the selected value. Store the original value from buffer surface into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
tmp = MEM[calcAddr].f32;
src = DATA.f32;
if (isNAN(64'F(src.f32)) && isNAN(64'F(tmp.f32))) then
    MEM[calcAddr].f32 = 32'F(cvtToQuietNAN(64'F(src.f32)))
elsif isNAN(64'F(src.f32)) then
    MEM[calcAddr].f32 = tmp.f32
elsif isNAN(64'F(tmp.f32)) then
    MEM[calcAddr].f32 = src.f32
elsif ((src.f32 > tmp.f32) || ((abs(src.f32) == 0.0F) && (abs(tmp.f32) == 0.0F) && !sign(src.f32) &&
sign(tmp.f32))) then
    // NOTE: +0>-0 is TRUE in this comparison
    MEM[calcAddr].f32 = src.f32
else
    MEM[calcAddr].f32 = tmp.f32
endif;
RETURN_DATA.f32 = tmp
```

**Notes**

Floating-point compare handles NAN/INF/denorm.

#### BUFFER_ATOMIC_ADD_F64

Opcode: 85

Add two double-precision float values stored in the data register and a location in a buffer surface. Store the original value from buffer surface into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
tmp = MEM[calcAddr].f64;
MEM[calcAddr].f64 += DATA.f64;
RETURN_DATA.f64 = tmp
```

<!-- page 776 -->

**Notes**

Floating-point addition handles NAN/INF/denorm.

#### BUFFER_ATOMIC_ADD_F32

Opcode: 86

Add two single-precision float values stored in the data register and a location in a buffer surface. Store the original value from buffer surface into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
tmp = MEM[calcAddr].f32;
MEM[calcAddr].f32 += DATA.f32;
RETURN_DATA.f32 = tmp
```

**Notes**

Floating-point addition handles NAN/INF/denorm.

#### BUFFER_ATOMIC_PK_ADD_F16

Opcode: 89

Add a packed 2-component half-precision float value from the data register to a location in a buffer surface. Store the original value from buffer surface into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
tmp = MEM[calcAddr].b32;
src = DATA.b32;
dst[15 : 0].f16 = src[15 : 0].f16 + tmp[15 : 0].f16;
dst[31 : 16].f16 = src[31 : 16].f16 + tmp[31 : 16].f16;
MEM[calcAddr].b32 = dst.b32;
RETURN_DATA.b32 = tmp.b32
```

#### BUFFER_ATOMIC_PK_ADD_BF16

Opcode: 90

Add a packed 2-component BF16 float value from the data register to a location in a buffer surface. Store the original value from buffer surface into a vector register iff the temporal hint enables atomic return.

**Expression**

<!-- page 777 -->

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
tmp = MEM[calcAddr].b32;
src = DATA.b32;
dst[15 : 0].bf16 = src[15 : 0].bf16 + tmp[15 : 0].bf16;
dst[31 : 16].bf16 = src[31 : 16].bf16 + tmp[31 : 16].bf16;
MEM[calcAddr].b32 = dst.b32;
RETURN_DATA.b32 = tmp.b32
```

#### BUFFER_ATOMIC_MIN_NUM_F64

Opcode: 91

Select the IEEE minimumNumber() of two double-precision float inputs, given two values stored in the data register and a location in a buffer surface. Update the buffer surface with the selected value. Store the original value from buffer surface into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
tmp = MEM[calcAddr].f64;
src = DATA.f64;
if (isNAN(src.f64) && isNAN(tmp.f64)) then
    MEM[calcAddr].f64 = cvtToQuietNAN(src.f64)
elsif isNAN(src.f64) then
    MEM[calcAddr].f64 = tmp.f64
elsif isNAN(tmp.f64) then
    MEM[calcAddr].f64 = src.f64
elsif ((src.f64 < tmp.f64) || ((abs(src.f64) == 0.0) && (abs(tmp.f64) == 0.0) && sign(src.f64) &&
!sign(tmp.f64))) then
    // NOTE: -0<+0 is TRUE in this comparison
    MEM[calcAddr].f64 = src.f64
else
    MEM[calcAddr].f64 = tmp.f64
endif;
RETURN_DATA.f64 = tmp
```

**Notes**

Floating-point compare handles NAN/INF/denorm.

#### BUFFER_ATOMIC_MAX_NUM_F64

Opcode: 92

Select the IEEE maximumNumber() of two double-precision float inputs, given two values stored in the data register and a location in a buffer surface. Update the buffer surface with the selected value. Store the original value from buffer surface into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcBufferAddr(VADDR.b32, RSRC.b32, SOFFSET.b32, IOFFSET.b32);
tmp = MEM[calcAddr].f64;
src = DATA.f64;
if (isNAN(src.f64) && isNAN(tmp.f64)) then
    MEM[calcAddr].f64 = cvtToQuietNAN(src.f64)
elsif isNAN(src.f64) then
    MEM[calcAddr].f64 = tmp.f64
elsif isNAN(tmp.f64) then
    MEM[calcAddr].f64 = src.f64
elsif ((src.f64 > tmp.f64) || ((abs(src.f64) == 0.0) && (abs(tmp.f64) == 0.0) && !sign(src.f64) &&
sign(tmp.f64))) then
    // NOTE: +0>-0 is TRUE in this comparison
    MEM[calcAddr].f64 = src.f64
else
    MEM[calcAddr].f64 = tmp.f64
endif;
RETURN_DATA.f64 = tmp
```

<!-- page 778 -->

**Notes**

Floating-point compare handles NAN/INF/denorm.
