<!-- page 780 -->

## 15.18. FLAT, Scratch and Global Instructions

The bitfield map of the FLAT format is:

![](images/x583.png)

![](images/x587.png)

![](images/x585.png)

### 15.18.1. VFLAT Instructions

Flat instructions look at the per work-item address and determine for each work-item if the target memory address is in global, private or scratch memory.

#### FLAT_LOAD_U8

Opcode: 16

Load 8 bits of unsigned data from the flat aperture, zero extend to 32 bits and store the result into a vector register.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
VDATA.u32 = 32'U({ 24'0U, MEM[calcAddr].u8 })
```

#### FLAT_LOAD_I8

Opcode: 17

Load 8 bits of signed data from the flat aperture, sign extend to 32 bits and store the result into a vector register.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
VDATA.i32 = 32'I(signext(MEM[calcAddr].i8))
```

<!-- page 781 -->

#### FLAT_LOAD_U16

Opcode: 18

Load 16 bits of unsigned data from the flat aperture, zero extend to 32 bits and store the result into a vector register.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
VDATA.u32 = 32'U({ 16'0U, MEM[calcAddr].u16 })
```

#### FLAT_LOAD_I16

Opcode: 19

Load 16 bits of signed data from the flat aperture, sign extend to 32 bits and store the result into a vector register.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
VDATA.i32 = 32'I(signext(MEM[calcAddr].i16))
```

#### FLAT_LOAD_B32

Opcode: 20

Load 32 bits of data from the flat aperture into a vector register.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
VDATA[31 : 0] = MEM[calcAddr].b32
```

#### FLAT_LOAD_B64

Opcode: 21

Load 64 bits of data from the flat aperture into a vector register.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
VDATA[31 : 0] = MEM[calcAddr].b32;
VDATA[63 : 32] = MEM[calcAddr + 4U].b32
```

<!-- page 782 -->

#### FLAT_LOAD_B96

Opcode: 22

Load 96 bits of data from the flat aperture into a vector register.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
VDATA[31 : 0] = MEM[calcAddr].b32;
VDATA[63 : 32] = MEM[calcAddr + 4U].b32;
VDATA[95 : 64] = MEM[calcAddr + 8U].b32
```

#### FLAT_LOAD_B128

Opcode: 23

Load 128 bits of data from the flat aperture into a vector register.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
VDATA[31 : 0] = MEM[calcAddr].b32;
VDATA[63 : 32] = MEM[calcAddr + 4U].b32;
VDATA[95 : 64] = MEM[calcAddr + 8U].b32;
VDATA[127 : 96] = MEM[calcAddr + 12U].b32
```

#### FLAT_STORE_B8

Opcode: 24

Store 8 bits of data from a vector register into the flat aperture.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
MEM[calcAddr].b8 = VDATA[7 : 0]
```

#### FLAT_STORE_B16

Opcode: 25

Store 16 bits of data from a vector register into the flat aperture.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
MEM[calcAddr].b16 = VDATA[15 : 0]
```

<!-- page 783 -->

#### FLAT_STORE_B32

Opcode: 26

Store 32 bits of data from vector input registers into the flat aperture.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
MEM[calcAddr].b32 = VDATA[31 : 0]
```

#### FLAT_STORE_B64

Opcode: 27

Store 64 bits of data from vector input registers into the flat aperture.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
MEM[calcAddr].b32 = VDATA[31 : 0];
MEM[calcAddr + 4U].b32 = VDATA[63 : 32]
```

#### FLAT_STORE_B96

Opcode: 28

Store 96 bits of data from vector input registers into the flat aperture.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
MEM[calcAddr].b32 = VDATA[31 : 0];
MEM[calcAddr + 4U].b32 = VDATA[63 : 32];
MEM[calcAddr + 8U].b32 = VDATA[95 : 64]
```

#### FLAT_STORE_B128

Opcode: 29

Store 128 bits of data from vector input registers into the flat aperture.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
MEM[calcAddr].b32 = VDATA[31 : 0];
MEM[calcAddr + 4U].b32 = VDATA[63 : 32];
MEM[calcAddr + 8U].b32 = VDATA[95 : 64];
MEM[calcAddr + 12U].b32 = VDATA[127 : 96]
```

<!-- page 784 -->

#### FLAT_LOAD_D16_U8

Opcode: 30

Load 8 bits of unsigned data from the flat aperture, zero extend to 16 bits and store the result into the low 16 bits of a 32-bit vector register.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
VDATA[15 : 0].u16 = 16'U({ 8'0U, MEM[calcAddr].u8 });
// VDATA[31:16] is preserved.
```

#### FLAT_LOAD_D16_I8

Opcode: 31

Load 8 bits of signed data from the flat aperture, sign extend to 16 bits and store the result into the low 16 bits of a 32-bit vector register.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
VDATA[15 : 0].i16 = 16'I(signext(MEM[calcAddr].i8));
// VDATA[31:16] is preserved.
```

#### FLAT_LOAD_D16_B16

Opcode: 32

Load 16 bits of unsigned data from the flat aperture and store the result into the low 16 bits of a 32-bit vector register.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
VDATA[15 : 0].b16 = MEM[calcAddr].b16;
// VDATA[31:16] is preserved.
```

#### FLAT_LOAD_D16_HI_U8

Opcode: 33

Load 8 bits of unsigned data from the flat aperture, zero extend to 16 bits and store the result into the high 16 bits of a 32-bit vector register.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
VDATA[31 : 16].u16 = 16'U({ 8'0U, MEM[calcAddr].u8 });
// VDATA[15:0] is preserved.
```

<!-- page 785 -->

#### FLAT_LOAD_D16_HI_I8

Opcode: 34

Load 8 bits of signed data from the flat aperture, sign extend to 16 bits and store the result into the high 16 bits of a 32-bit vector register.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
VDATA[31 : 16].i16 = 16'I(signext(MEM[calcAddr].i8));
// VDATA[15:0] is preserved.
```

#### FLAT_LOAD_D16_HI_B16

Opcode: 35

Load 16 bits of unsigned data from the flat aperture and store the result into the high 16 bits of a 32-bit vector register.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
VDATA[31 : 16].b16 = MEM[calcAddr].b16;
// VDATA[15:0] is preserved.
```

#### FLAT_STORE_D16_HI_B8

Opcode: 36

Store 8 bits of data from the high 16 bits of a 32-bit vector register into the flat aperture.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
MEM[calcAddr].b8 = VDATA[23 : 16]
```

#### FLAT_STORE_D16_HI_B16

Opcode: 37

Store 16 bits of data from the high 16 bits of a 32-bit vector register into the flat aperture.

**Expression**

<!-- page 786 -->

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
MEM[calcAddr].b16 = VDATA[31 : 16]
```

#### FLAT_ATOMIC_SWAP_B32

Opcode: 51

Swap an unsigned 32-bit integer value in the data register with a location in the flat aperture. Store the original value from flat aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].b32;
MEM[calcAddr].b32 = DATA.b32;
RETURN_DATA.b32 = tmp
```

#### FLAT_ATOMIC_CMPSWAP_B32

Opcode: 52

Compare two unsigned 32-bit integer values stored in the data comparison register and a location in the flat aperture. Modify the memory location with a value in the data source register iff the comparison is equal. Store the original value from flat aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u32;
src = DATA[31 : 0].u32;
cmp = DATA[63 : 32].u32;
MEM[calcAddr].u32 = tmp == cmp ? src : tmp;
RETURN_DATA.u32 = tmp
```

#### FLAT_ATOMIC_ADD_U32

Opcode: 53

Add two unsigned 32-bit integer values stored in the data register and a location in the flat aperture. Store the original value from flat aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u32;
MEM[calcAddr].u32 += DATA.u32;
RETURN_DATA.u32 = tmp
```

<!-- page 787 -->

#### FLAT_ATOMIC_SUB_U32

Opcode: 54

Subtract an unsigned 32-bit integer value stored in the data register from a value stored in a location in the flat aperture. Store the original value from flat aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u32;
MEM[calcAddr].u32 -= DATA.u32;
RETURN_DATA.u32 = tmp
```

#### FLAT_ATOMIC_SUB_CLAMP_U32

Opcode: 55

Subtract an unsigned 32-bit integer location in the flat aperture from a value in the data register and clamp the result to zero. Store the original value from flat aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
declare new_value : 32'U;
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
old_value = MEM[calcAddr].u32;
if old_value < DATA.u32 then
    new_value = 0U
else
    new_value = old_value - DATA.u32
endif;
MEM[calcAddr].u32 = new_value;
RETURN_DATA.u32 = old_value
```

#### FLAT_ATOMIC_MIN_I32

Opcode: 56

Select the minimum of two signed 32-bit integer inputs, given two values stored in the data register and a location in the flat aperture. Update the flat aperture with the selected value. Store the original value from flat aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].i32;
src = DATA.i32;
MEM[calcAddr].i32 = src < tmp ? src : tmp;
RETURN_DATA.i32 = tmp
```

<!-- page 788 -->

#### FLAT_ATOMIC_MIN_U32

Opcode: 57

Select the minimum of two unsigned 32-bit integer inputs, given two values stored in the data register and a location in the flat aperture. Update the flat aperture with the selected value. Store the original value from flat aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u32;
src = DATA.u32;
MEM[calcAddr].u32 = src < tmp ? src : tmp;
RETURN_DATA.u32 = tmp
```

#### FLAT_ATOMIC_MAX_I32

Opcode: 58

Select the maximum of two signed 32-bit integer inputs, given two values stored in the data register and a location in the flat aperture. Update the flat aperture with the selected value. Store the original value from flat aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].i32;
src = DATA.i32;
MEM[calcAddr].i32 = src >= tmp ? src : tmp;
RETURN_DATA.i32 = tmp
```

#### FLAT_ATOMIC_MAX_U32

Opcode: 59

Select the maximum of two unsigned 32-bit integer inputs, given two values stored in the data register and a location in the flat aperture. Update the flat aperture with the selected value. Store the original value from flat aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u32;
src = DATA.u32;
MEM[calcAddr].u32 = src >= tmp ? src : tmp;
RETURN_DATA.u32 = tmp
```

<!-- page 789 -->

#### FLAT_ATOMIC_AND_B32

Opcode: 60

Calculate bitwise AND given two unsigned 32-bit integer values stored in the data register and a location in the flat aperture. Store the original value from flat aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].b32;
MEM[calcAddr].b32 = (tmp & DATA.b32);
RETURN_DATA.b32 = tmp
```

#### FLAT_ATOMIC_OR_B32

Opcode: 61

Calculate bitwise OR given two unsigned 32-bit integer values stored in the data register and a location in the flat aperture. Store the original value from flat aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].b32;
MEM[calcAddr].b32 = (tmp | DATA.b32);
RETURN_DATA.b32 = tmp
```

#### FLAT_ATOMIC_XOR_B32

Opcode: 62

Calculate bitwise XOR given two unsigned 32-bit integer values stored in the data register and a location in the flat aperture. Store the original value from flat aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].b32;
MEM[calcAddr].b32 = (tmp ^ DATA.b32);
RETURN_DATA.b32 = tmp
```

#### FLAT_ATOMIC_INC_U32

Opcode: 63

Increment an unsigned 32-bit integer value from a location in the flat aperture with wraparound to 0 if the value exceeds a value in the data register. Store the original value from flat aperture into a vector register iff

<!-- page 790 -->

the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u32;
src = DATA.u32;
MEM[calcAddr].u32 = tmp >= src ? 0U : tmp + 1U;
RETURN_DATA.u32 = tmp
```

#### FLAT_ATOMIC_DEC_U32

Opcode: 64

Decrement an unsigned 32-bit integer value from a location in the flat aperture with wraparound to a value in the data register if the decrement yields a negative value. Store the original value from flat aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u32;
src = DATA.u32;
MEM[calcAddr].u32 = ((tmp == 0U) || (tmp > src)) ? src : tmp - 1U;
RETURN_DATA.u32 = tmp
```

#### FLAT_ATOMIC_SWAP_B64

Opcode: 65

Swap an unsigned 64-bit integer value in the data register with a location in the flat aperture. Store the original value from flat aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].b64;
MEM[calcAddr].b64 = DATA.b64;
RETURN_DATA.b64 = tmp
```

#### FLAT_ATOMIC_CMPSWAP_B64

Opcode: 66

Compare two unsigned 64-bit integer values stored in the data comparison register and a location in the flat aperture. Modify the memory location with a value in the data source register iff the comparison is equal. Store the original value from flat aperture into a vector register iff the temporal hint enables atomic return.

NOTE: RETURN_DATA[2:3] is not modified.

<!-- page 791 -->

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u64;
src = DATA[63 : 0].u64;
cmp = DATA[127 : 64].u64;
MEM[calcAddr].u64 = tmp == cmp ? src : tmp;
RETURN_DATA.u64 = tmp
```

#### FLAT_ATOMIC_ADD_U64

Opcode: 67

Add two unsigned 64-bit integer values stored in the data register and a location in the flat aperture. Store the original value from flat aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u64;
MEM[calcAddr].u64 += DATA.u64;
RETURN_DATA.u64 = tmp
```

#### FLAT_ATOMIC_SUB_U64

Opcode: 68

Subtract an unsigned 64-bit integer value stored in the data register from a value stored in a location in the flat aperture. Store the original value from flat aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u64;
MEM[calcAddr].u64 -= DATA.u64;
RETURN_DATA.u64 = tmp
```

#### FLAT_ATOMIC_MIN_I64

Opcode: 69

Select the minimum of two signed 64-bit integer inputs, given two values stored in the data register and a location in the flat aperture. Update the flat aperture with the selected value. Store the original value from flat aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].i64;
src = DATA.i64;
MEM[calcAddr].i64 = src < tmp ? src : tmp;
RETURN_DATA.i64 = tmp
```

<!-- page 792 -->

#### FLAT_ATOMIC_MIN_U64

Opcode: 70

Select the minimum of two unsigned 64-bit integer inputs, given two values stored in the data register and a location in the flat aperture. Update the flat aperture with the selected value. Store the original value from flat aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u64;
src = DATA.u64;
MEM[calcAddr].u64 = src < tmp ? src : tmp;
RETURN_DATA.u64 = tmp
```

#### FLAT_ATOMIC_MAX_I64

Opcode: 71

Select the maximum of two signed 64-bit integer inputs, given two values stored in the data register and a location in the flat aperture. Update the flat aperture with the selected value. Store the original value from flat aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].i64;
src = DATA.i64;
MEM[calcAddr].i64 = src >= tmp ? src : tmp;
RETURN_DATA.i64 = tmp
```

#### FLAT_ATOMIC_MAX_U64

Opcode: 72

Select the maximum of two unsigned 64-bit integer inputs, given two values stored in the data register and a location in the flat aperture. Update the flat aperture with the selected value. Store the original value from flat aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u64;
src = DATA.u64;
MEM[calcAddr].u64 = src >= tmp ? src : tmp;
RETURN_DATA.u64 = tmp
```

<!-- page 793 -->

#### FLAT_ATOMIC_AND_B64

Opcode: 73

Calculate bitwise AND given two unsigned 64-bit integer values stored in the data register and a location in the flat aperture. Store the original value from flat aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].b64;
MEM[calcAddr].b64 = (tmp & DATA.b64);
RETURN_DATA.b64 = tmp
```

#### FLAT_ATOMIC_OR_B64

Opcode: 74

Calculate bitwise OR given two unsigned 64-bit integer values stored in the data register and a location in the flat aperture. Store the original value from flat aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].b64;
MEM[calcAddr].b64 = (tmp | DATA.b64);
RETURN_DATA.b64 = tmp
```

#### FLAT_ATOMIC_XOR_B64

Opcode: 75

Calculate bitwise XOR given two unsigned 64-bit integer values stored in the data register and a location in the flat aperture. Store the original value from flat aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].b64;
MEM[calcAddr].b64 = (tmp ^ DATA.b64);
RETURN_DATA.b64 = tmp
```

<!-- page 794 -->

#### FLAT_ATOMIC_INC_U64

Opcode: 76

Increment an unsigned 64-bit integer value from a location in the flat aperture with wraparound to 0 if the value exceeds a value in the data register. Store the original value from flat aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u64;
src = DATA.u64;
MEM[calcAddr].u64 = tmp >= src ? 0ULL : tmp + 1ULL;
RETURN_DATA.u64 = tmp
```

#### FLAT_ATOMIC_DEC_U64

Opcode: 77

Decrement an unsigned 64-bit integer value from a location in the flat aperture with wraparound to a value in the data register if the decrement yields a negative value. Store the original value from flat aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u64;
src = DATA.u64;
MEM[calcAddr].u64 = ((tmp == 0ULL) || (tmp > src)) ? src : tmp - 1ULL;
RETURN_DATA.u64 = tmp
```

#### FLAT_ATOMIC_COND_SUB_U32

Opcode: 80

Subtract an unsigned 32-bit integer value in the data register from a location in the flat aperture only if the memory value is greater than or equal to the data register value. Store the original value from flat aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u32;
src = DATA.u32;
MEM[calcAddr].u32 = tmp >= src ? tmp - src : tmp;
RETURN_DATA.u32 = tmp
```

#### FLAT_ATOMIC_MIN_NUM_F32

Opcode: 81

<!-- page 795 -->

Select the IEEE minimumNumber() of two single-precision float inputs, given two values stored in the data register and a location in the flat aperture. Update the flat aperture with the selected value. Store the original value from flat aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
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

**Notes**

Floating-point compare handles NAN/INF/denorm.

#### FLAT_ATOMIC_MAX_NUM_F32

Opcode: 82

Select the IEEE maximumNumber() of two single-precision float inputs, given two values stored in the data register and a location in the flat aperture. Update the flat aperture with the selected value. Store the original value from flat aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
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

<!-- page 796 -->

**Notes**

Floating-point compare handles NAN/INF/denorm.

#### FLAT_ATOMIC_ADD_F64

Opcode: 85

Add two double-precision float values stored in the data register and a location in the flat aperture. Store the original value from flat aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].f64;
MEM[calcAddr].f64 += DATA.f64;
RETURN_DATA.f64 = tmp
```

**Notes**

Floating-point addition handles NAN/INF/denorm.

#### FLAT_ATOMIC_ADD_F32

Opcode: 86

Add two single-precision float values stored in the data register and a location in the flat aperture. Store the original value from flat aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].f32;
MEM[calcAddr].f32 += DATA.f32;
RETURN_DATA.f32 = tmp
```

**Notes**

Floating-point addition handles NAN/INF/denorm.

#### FLAT_ATOMIC_PK_ADD_F16

Opcode: 89

Add a packed 2-component half-precision float value from the data register to a location in the flat aperture. Store the original value from flat aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

<!-- page 797 -->

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].b32;
src = DATA.b32;
dst[15 : 0].f16 = src[15 : 0].f16 + tmp[15 : 0].f16;
dst[31 : 16].f16 = src[31 : 16].f16 + tmp[31 : 16].f16;
MEM[calcAddr].b32 = dst.b32;
RETURN_DATA.b32 = tmp.b32
```

#### FLAT_ATOMIC_PK_ADD_BF16

Opcode: 90

Add a packed 2-component BF16 float value from the data register to a location in the flat aperture. Store the original value from flat aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].b32;
src = DATA.b32;
dst[15 : 0].bf16 = src[15 : 0].bf16 + tmp[15 : 0].bf16;
dst[31 : 16].bf16 = src[31 : 16].bf16 + tmp[31 : 16].bf16;
MEM[calcAddr].b32 = dst.b32;
RETURN_DATA.b32 = tmp.b32
```

#### FLAT_ATOMIC_MIN_NUM_F64

Opcode: 91

Select the IEEE minimumNumber() of two double-precision float inputs, given two values stored in the data register and a location in the flat aperture. Update the flat aperture with the selected value. Store the original value from flat aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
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

<!-- page 798 -->

**Notes**

Floating-point compare handles NAN/INF/denorm.

#### FLAT_ATOMIC_MAX_NUM_F64

Opcode: 92

Select the IEEE maximumNumber() of two double-precision float inputs, given two values stored in the data register and a location in the flat aperture. Update the flat aperture with the selected value. Store the original value from flat aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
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

**Notes**

Floating-point compare handles NAN/INF/denorm.

#### FLAT_PREFETCH_B8

Opcode: 93

Load byte into L1 cache. Does not return any data to VGPRs. Does **not** alter shader dependency counters.

#### FLAT_LOAD_MONITOR_B32

Opcode: 112

Load 32 bits of data from the flat aperture into a vector register.

In architectures with monitor hardware, this instruction also notifies the GL2 cache that the wave should be notified when the cacheline holding the data accessed is written.

<!-- page 799 -->

In architectures without monitor hardware, this instruction behaves equivalently to the non-MONITOR form of the instruction.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
VDATA[31 : 0] = MEM[calcAddr].b32
```

#### FLAT_LOAD_MONITOR_B64

Opcode: 113

Load 64 bits of data from the flat aperture into a vector register.

In architectures with monitor hardware, this instruction also notifies the GL2 cache that the wave should be notified when the cacheline holding the data accessed is written.

In architectures without monitor hardware, this instruction behaves equivalently to the non-MONITOR form of the instruction.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
VDATA[31 : 0] = MEM[calcAddr].b32;
VDATA[63 : 32] = MEM[calcAddr + 4U].b32
```

#### FLAT_LOAD_MONITOR_B128

Opcode: 114

Load 128 bits of data from the flat aperture into a vector register.

In architectures with monitor hardware, this instruction also notifies the GL2 cache that the wave should be notified when the cacheline holding the data accessed is written.

In architectures without monitor hardware, this instruction behaves equivalently to the non-MONITOR form of the instruction.

**Expression**

```
calcAddr = CalcFlatAddr(VADDR.b32, IOFFSET.b32);
VDATA[31 : 0] = MEM[calcAddr].b32;
VDATA[63 : 32] = MEM[calcAddr + 4U].b32;
VDATA[95 : 64] = MEM[calcAddr + 8U].b32;
VDATA[127 : 96] = MEM[calcAddr + 12U].b32
```

<!-- page 800 -->

### 15.18.2. VSCRATCH Instructions

Scratch instructions are like Flat, but assume all work-item addresses fall in scratch (private) space.

#### SCRATCH_LOAD_U8

Opcode: 16

Load 8 bits of unsigned data from the scratch aperture, zero extend to 32 bits and store the result into a vector register.

**Expression**

```
calcAddr = CalcScratchAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
VDATA.u32 = 32'U({ 24'0U, MEM[calcAddr].u8 })
```

#### SCRATCH_LOAD_I8

Opcode: 17

Load 8 bits of signed data from the scratch aperture, sign extend to 32 bits and store the result into a vector register.

**Expression**

```
calcAddr = CalcScratchAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
VDATA.i32 = 32'I(signext(MEM[calcAddr].i8))
```

#### SCRATCH_LOAD_U16

Opcode: 18

Load 16 bits of unsigned data from the scratch aperture, zero extend to 32 bits and store the result into a vector register.

**Expression**

```
calcAddr = CalcScratchAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
VDATA.u32 = 32'U({ 16'0U, MEM[calcAddr].u16 })
```

#### SCRATCH_LOAD_I16

Opcode: 19

Load 16 bits of signed data from the scratch aperture, sign extend to 32 bits and store the result into a vector register.

**Expression**

<!-- page 801 -->

```
calcAddr = CalcScratchAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
VDATA.i32 = 32'I(signext(MEM[calcAddr].i16))
```

#### SCRATCH_LOAD_B32

Opcode: 20

Load 32 bits of data from the scratch aperture into a vector register.

**Expression**

```
calcAddr = CalcScratchAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
VDATA[31 : 0] = MEM[calcAddr].b32
```

#### SCRATCH_LOAD_B64

Opcode: 21

Load 64 bits of data from the scratch aperture into a vector register.

**Expression**

```
calcAddr = CalcScratchAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
VDATA[31 : 0] = MEM[calcAddr].b32;
VDATA[63 : 32] = MEM[calcAddr + 4U].b32
```

#### SCRATCH_LOAD_B96

Opcode: 22

Load 96 bits of data from the scratch aperture into a vector register.

**Expression**

```
calcAddr = CalcScratchAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
VDATA[31 : 0] = MEM[calcAddr].b32;
VDATA[63 : 32] = MEM[calcAddr + 4U].b32;
VDATA[95 : 64] = MEM[calcAddr + 8U].b32
```

#### SCRATCH_LOAD_B128

Opcode: 23

Load 128 bits of data from the scratch aperture into a vector register.

**Expression**

<!-- page 802 -->

```
calcAddr = CalcScratchAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
VDATA[31 : 0] = MEM[calcAddr].b32;
VDATA[63 : 32] = MEM[calcAddr + 4U].b32;
VDATA[95 : 64] = MEM[calcAddr + 8U].b32;
VDATA[127 : 96] = MEM[calcAddr + 12U].b32
```

#### SCRATCH_STORE_B8

Opcode: 24

Store 8 bits of data from a vector register into the scratch aperture.

**Expression**

```
calcAddr = CalcScratchAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
MEM[calcAddr].b8 = VDATA[7 : 0]
```

#### SCRATCH_STORE_B16

Opcode: 25

Store 16 bits of data from a vector register into the scratch aperture.

**Expression**

```
calcAddr = CalcScratchAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
MEM[calcAddr].b16 = VDATA[15 : 0]
```

#### SCRATCH_STORE_B32

Opcode: 26

Store 32 bits of data from vector input registers into the scratch aperture.

**Expression**

```
calcAddr = CalcScratchAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
MEM[calcAddr].b32 = VDATA[31 : 0]
```

#### SCRATCH_STORE_B64

Opcode: 27

Store 64 bits of data from vector input registers into the scratch aperture.

**Expression**

<!-- page 803 -->

```
calcAddr = CalcScratchAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
MEM[calcAddr].b32 = VDATA[31 : 0];
MEM[calcAddr + 4U].b32 = VDATA[63 : 32]
```

#### SCRATCH_STORE_B96

Opcode: 28

Store 96 bits of data from vector input registers into the scratch aperture.

**Expression**

```
calcAddr = CalcScratchAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
MEM[calcAddr].b32 = VDATA[31 : 0];
MEM[calcAddr + 4U].b32 = VDATA[63 : 32];
MEM[calcAddr + 8U].b32 = VDATA[95 : 64]
```

#### SCRATCH_STORE_B128

Opcode: 29

Store 128 bits of data from vector input registers into the scratch aperture.

**Expression**

```
calcAddr = CalcScratchAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
MEM[calcAddr].b32 = VDATA[31 : 0];
MEM[calcAddr + 4U].b32 = VDATA[63 : 32];
MEM[calcAddr + 8U].b32 = VDATA[95 : 64];
MEM[calcAddr + 12U].b32 = VDATA[127 : 96]
```

#### SCRATCH_LOAD_D16_U8

Opcode: 30

Load 8 bits of unsigned data from the scratch aperture, zero extend to 16 bits and store the result into the low 16 bits of a 32-bit vector register.

**Expression**

```
calcAddr = CalcScratchAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
VDATA[15 : 0].u16 = 16'U({ 8'0U, MEM[calcAddr].u8 });
// VDATA[31:16] is preserved.
```

#### SCRATCH_LOAD_D16_I8

Opcode: 31

<!-- page 804 -->

Load 8 bits of signed data from the scratch aperture, sign extend to 16 bits and store the result into the low 16 bits of a 32-bit vector register.

**Expression**

```
calcAddr = CalcScratchAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
VDATA[15 : 0].i16 = 16'I(signext(MEM[calcAddr].i8));
// VDATA[31:16] is preserved.
```

#### SCRATCH_LOAD_D16_B16

Opcode: 32

Load 16 bits of unsigned data from the scratch aperture and store the result into the low 16 bits of a 32-bit vector register.

**Expression**

```
calcAddr = CalcScratchAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
VDATA[15 : 0].b16 = MEM[calcAddr].b16;
// VDATA[31:16] is preserved.
```

#### SCRATCH_LOAD_D16_HI_U8

Opcode: 33

Load 8 bits of unsigned data from the scratch aperture, zero extend to 16 bits and store the result into the high 16 bits of a 32-bit vector register.

**Expression**

```
calcAddr = CalcScratchAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
VDATA[31 : 16].u16 = 16'U({ 8'0U, MEM[calcAddr].u8 });
// VDATA[15:0] is preserved.
```

#### SCRATCH_LOAD_D16_HI_I8

Opcode: 34

Load 8 bits of signed data from the scratch aperture, sign extend to 16 bits and store the result into the high 16 bits of a 32-bit vector register.

**Expression**

```
calcAddr = CalcScratchAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
VDATA[31 : 16].i16 = 16'I(signext(MEM[calcAddr].i8));
// VDATA[15:0] is preserved.
```

<!-- page 805 -->

#### SCRATCH_LOAD_D16_HI_B16

Opcode: 35

Load 16 bits of unsigned data from the scratch aperture and store the result into the high 16 bits of a 32-bit vector register.

**Expression**

```
calcAddr = CalcScratchAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
VDATA[31 : 16].b16 = MEM[calcAddr].b16;
// VDATA[15:0] is preserved.
```

#### SCRATCH_STORE_D16_HI_B8

Opcode: 36

Store 8 bits of data from the high 16 bits of a 32-bit vector register into the scratch aperture.

**Expression**

```
calcAddr = CalcScratchAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
MEM[calcAddr].b8 = VDATA[23 : 16]
```

#### SCRATCH_STORE_D16_HI_B16

Opcode: 37

Store 16 bits of data from the high 16 bits of a 32-bit vector register into the scratch aperture.

**Expression**

```
calcAddr = CalcScratchAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
MEM[calcAddr].b16 = VDATA[31 : 16]
```

#### SCRATCH_LOAD_BLOCK

Opcode: 83

Load a block of data from the scratch aperture.

**Expression**

```
for i in 0 : 31 do
    // Algorithm can skip over "holes" both in the memory block and VGPR block.
    if M0[i].u1 then
        VGPR[laneId][VDST.u32 + i.u32] = MEM[VGPR[laneId][ADDR].i32 + i * 4].b32
    endif
endfor
```

<!-- page 806 -->

#### SCRATCH_STORE_BLOCK

Opcode: 84

Store a block of data to the scratch aperture.

**Expression**

```
for i in 0 : 31 do
    // Algorithm can skip over "holes" both in the memory block and VGPR block.
    if M0[i].u1 then
        MEM[VGPR[laneId][ADDR].i32 + i * 4] = VGPR[laneId][VDATA.u32 + i.u32].b32
    endif
endfor
```

### 15.18.3. VGLOBAL Instructions

Global instructions are like Flat, but assume all work-item addresses fall in global memory space.

#### GLOBAL_LOAD_U8

Opcode: 16

Load 8 bits of unsigned data from the global aperture, zero extend to 32 bits and store the result into a vector register.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
VDATA.u32 = 32'U({ 24'0U, MEM[calcAddr].u8 })
```

#### GLOBAL_LOAD_I8

Opcode: 17

Load 8 bits of signed data from the global aperture, sign extend to 32 bits and store the result into a vector register.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
VDATA.i32 = 32'I(signext(MEM[calcAddr].i8))
```

#### GLOBAL_LOAD_U16

Opcode: 18

<!-- page 807 -->

Load 16 bits of unsigned data from the global aperture, zero extend to 32 bits and store the result into a vector register.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
VDATA.u32 = 32'U({ 16'0U, MEM[calcAddr].u16 })
```

#### GLOBAL_LOAD_I16

Opcode: 19

Load 16 bits of signed data from the global aperture, sign extend to 32 bits and store the result into a vector register.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
VDATA.i32 = 32'I(signext(MEM[calcAddr].i16))
```

#### GLOBAL_LOAD_B32

Opcode: 20

Load 32 bits of data from the global aperture into a vector register.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
VDATA[31 : 0] = MEM[calcAddr].b32
```

#### GLOBAL_LOAD_B64

Opcode: 21

Load 64 bits of data from the global aperture into a vector register.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
VDATA[31 : 0] = MEM[calcAddr].b32;
VDATA[63 : 32] = MEM[calcAddr + 4U].b32
```

#### GLOBAL_LOAD_B96

Opcode: 22

<!-- page 808 -->

Load 96 bits of data from the global aperture into a vector register.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
VDATA[31 : 0] = MEM[calcAddr].b32;
VDATA[63 : 32] = MEM[calcAddr + 4U].b32;
VDATA[95 : 64] = MEM[calcAddr + 8U].b32
```

#### GLOBAL_LOAD_B128

Opcode: 23

Load 128 bits of data from the global aperture into a vector register.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
VDATA[31 : 0] = MEM[calcAddr].b32;
VDATA[63 : 32] = MEM[calcAddr + 4U].b32;
VDATA[95 : 64] = MEM[calcAddr + 8U].b32;
VDATA[127 : 96] = MEM[calcAddr + 12U].b32
```

#### GLOBAL_STORE_B8

Opcode: 24

Store 8 bits of data from a vector register into the global aperture.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
MEM[calcAddr].b8 = VDATA[7 : 0]
```

#### GLOBAL_STORE_B16

Opcode: 25

Store 16 bits of data from a vector register into the global aperture.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
MEM[calcAddr].b16 = VDATA[15 : 0]
```

#### GLOBAL_STORE_B32

Opcode: 26

<!-- page 809 -->

Store 32 bits of data from vector input registers into the global aperture.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
MEM[calcAddr].b32 = VDATA[31 : 0]
```

#### GLOBAL_STORE_B64

Opcode: 27

Store 64 bits of data from vector input registers into the global aperture.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
MEM[calcAddr].b32 = VDATA[31 : 0];
MEM[calcAddr + 4U].b32 = VDATA[63 : 32]
```

#### GLOBAL_STORE_B96

Opcode: 28

Store 96 bits of data from vector input registers into the global aperture.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
MEM[calcAddr].b32 = VDATA[31 : 0];
MEM[calcAddr + 4U].b32 = VDATA[63 : 32];
MEM[calcAddr + 8U].b32 = VDATA[95 : 64]
```

#### GLOBAL_STORE_B128

Opcode: 29

Store 128 bits of data from vector input registers into the global aperture.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
MEM[calcAddr].b32 = VDATA[31 : 0];
MEM[calcAddr + 4U].b32 = VDATA[63 : 32];
MEM[calcAddr + 8U].b32 = VDATA[95 : 64];
MEM[calcAddr + 12U].b32 = VDATA[127 : 96]
```

<!-- page 810 -->

#### GLOBAL_LOAD_D16_U8

Opcode: 30

Load 8 bits of unsigned data from the global aperture, zero extend to 16 bits and store the result into the low 16 bits of a 32-bit vector register.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
VDATA[15 : 0].u16 = 16'U({ 8'0U, MEM[calcAddr].u8 });
// VDATA[31:16] is preserved.
```

#### GLOBAL_LOAD_D16_I8

Opcode: 31

Load 8 bits of signed data from the global aperture, sign extend to 16 bits and store the result into the low 16 bits of a 32-bit vector register.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
VDATA[15 : 0].i16 = 16'I(signext(MEM[calcAddr].i8));
// VDATA[31:16] is preserved.
```

#### GLOBAL_LOAD_D16_B16

Opcode: 32

Load 16 bits of unsigned data from the global aperture and store the result into the low 16 bits of a 32-bit vector register.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
VDATA[15 : 0].b16 = MEM[calcAddr].b16;
// VDATA[31:16] is preserved.
```

#### GLOBAL_LOAD_D16_HI_U8

Opcode: 33

Load 8 bits of unsigned data from the global aperture, zero extend to 16 bits and store the result into the high 16 bits of a 32-bit vector register.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
VDATA[31 : 16].u16 = 16'U({ 8'0U, MEM[calcAddr].u8 });
// VDATA[15:0] is preserved.
```

<!-- page 811 -->

#### GLOBAL_LOAD_D16_HI_I8

Opcode: 34

Load 8 bits of signed data from the global aperture, sign extend to 16 bits and store the result into the high 16 bits of a 32-bit vector register.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
VDATA[31 : 16].i16 = 16'I(signext(MEM[calcAddr].i8));
// VDATA[15:0] is preserved.
```

#### GLOBAL_LOAD_D16_HI_B16

Opcode: 35

Load 16 bits of unsigned data from the global aperture and store the result into the high 16 bits of a 32-bit vector register.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
VDATA[31 : 16].b16 = MEM[calcAddr].b16;
// VDATA[15:0] is preserved.
```

#### GLOBAL_STORE_D16_HI_B8

Opcode: 36

Store 8 bits of data from the high 16 bits of a 32-bit vector register into the global aperture.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
MEM[calcAddr].b8 = VDATA[23 : 16]
```

#### GLOBAL_STORE_D16_HI_B16

Opcode: 37

Store 16 bits of data from the high 16 bits of a 32-bit vector register into the global aperture.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
```

<!-- page 812 -->

```
MEM[calcAddr].b16 = VDATA[31 : 16]
```

#### GLOBAL_LOAD_ADDTID_B32

Opcode: 40

Load 32 bits of data from the global aperture into a vector register. The memory base address is provided in a scalar register and the lane ID is used as an offset.

**Expression**

```
RETURN_DATA.u32 = MEM[SGPR_ADDR[63 : 0] + INST_OFFSET[11 : 0].b64 + 64'B(laneID.i32 * 4)].u32
```

#### GLOBAL_STORE_ADDTID_B32

Opcode: 41

Store 32 bits of data from a vector input register into the global aperture. The memory base address is provided as an immediate value and the lane ID is used as an offset.

**Expression**

```
MEM[SGPR_ADDR[63 : 0] + INST_OFFSET[11 : 0].b64 + 64'B(laneID.i32 * 4)].u32 = DATA.u32
```

#### GLOBAL_INV

Opcode: 43

Invalidate cache lines based on the SCOPE field. Increments/decrements LOAD_CNT.

#### GLOBAL_WB

Opcode: 44

Write back dirty cache lines based on the SCOPE field. Increments/decrements STORE_CNT.

#### GLOBAL_ATOMIC_SWAP_B32

Opcode: 51

Swap an unsigned 32-bit integer value in the data register with a location in the global aperture. Store the original value from global aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].b32;
MEM[calcAddr].b32 = DATA.b32;
```

<!-- page 813 -->

```
RETURN_DATA.b32 = tmp
```

#### GLOBAL_ATOMIC_CMPSWAP_B32

Opcode: 52

Compare two unsigned 32-bit integer values stored in the data comparison register and a location in the global aperture. Modify the memory location with a value in the data source register iff the comparison is equal. Store the original value from global aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u32;
src = DATA[31 : 0].u32;
cmp = DATA[63 : 32].u32;
MEM[calcAddr].u32 = tmp == cmp ? src : tmp;
RETURN_DATA.u32 = tmp
```

#### GLOBAL_ATOMIC_ADD_U32

Opcode: 53

Add two unsigned 32-bit integer values stored in the data register and a location in the global aperture. Store the original value from global aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u32;
MEM[calcAddr].u32 += DATA.u32;
RETURN_DATA.u32 = tmp
```

#### GLOBAL_ATOMIC_SUB_U32

Opcode: 54

Subtract an unsigned 32-bit integer value stored in the data register from a value stored in a location in the global aperture. Store the original value from global aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u32;
MEM[calcAddr].u32 -= DATA.u32;
RETURN_DATA.u32 = tmp
```

<!-- page 814 -->

#### GLOBAL_ATOMIC_SUB_CLAMP_U32

Opcode: 55

Subtract an unsigned 32-bit integer location in the global aperture from a value in the data register and clamp the result to zero. Store the original value from global aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
declare new_value : 32'U;
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
old_value = MEM[calcAddr].u32;
if old_value < DATA.u32 then
    new_value = 0U
else
    new_value = old_value - DATA.u32
endif;
MEM[calcAddr].u32 = new_value;
RETURN_DATA.u32 = old_value
```

#### GLOBAL_ATOMIC_MIN_I32

Opcode: 56

Select the minimum of two signed 32-bit integer inputs, given two values stored in the data register and a location in the global aperture. Update the global aperture with the selected value. Store the original value from global aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].i32;
src = DATA.i32;
MEM[calcAddr].i32 = src < tmp ? src : tmp;
RETURN_DATA.i32 = tmp
```

#### GLOBAL_ATOMIC_MIN_U32

Opcode: 57

Select the minimum of two unsigned 32-bit integer inputs, given two values stored in the data register and a location in the global aperture. Update the global aperture with the selected value. Store the original value from global aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u32;
src = DATA.u32;
MEM[calcAddr].u32 = src < tmp ? src : tmp;
RETURN_DATA.u32 = tmp
```

<!-- page 815 -->

#### GLOBAL_ATOMIC_MAX_I32

Opcode: 58

Select the maximum of two signed 32-bit integer inputs, given two values stored in the data register and a location in the global aperture. Update the global aperture with the selected value. Store the original value from global aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].i32;
src = DATA.i32;
MEM[calcAddr].i32 = src >= tmp ? src : tmp;
RETURN_DATA.i32 = tmp
```

#### GLOBAL_ATOMIC_MAX_U32

Opcode: 59

Select the maximum of two unsigned 32-bit integer inputs, given two values stored in the data register and a location in the global aperture. Update the global aperture with the selected value. Store the original value from global aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u32;
src = DATA.u32;
MEM[calcAddr].u32 = src >= tmp ? src : tmp;
RETURN_DATA.u32 = tmp
```

#### GLOBAL_ATOMIC_AND_B32

Opcode: 60

Calculate bitwise AND given two unsigned 32-bit integer values stored in the data register and a location in the global aperture. Store the original value from global aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].b32;
MEM[calcAddr].b32 = (tmp & DATA.b32);
RETURN_DATA.b32 = tmp
```

<!-- page 816 -->

#### GLOBAL_ATOMIC_OR_B32

Opcode: 61

Calculate bitwise OR given two unsigned 32-bit integer values stored in the data register and a location in the global aperture. Store the original value from global aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].b32;
MEM[calcAddr].b32 = (tmp | DATA.b32);
RETURN_DATA.b32 = tmp
```

#### GLOBAL_ATOMIC_XOR_B32

Opcode: 62

Calculate bitwise XOR given two unsigned 32-bit integer values stored in the data register and a location in the global aperture. Store the original value from global aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].b32;
MEM[calcAddr].b32 = (tmp ^ DATA.b32);
RETURN_DATA.b32 = tmp
```

#### GLOBAL_ATOMIC_INC_U32

Opcode: 63

Increment an unsigned 32-bit integer value from a location in the global aperture with wraparound to 0 if the value exceeds a value in the data register. Store the original value from global aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u32;
src = DATA.u32;
MEM[calcAddr].u32 = tmp >= src ? 0U : tmp + 1U;
RETURN_DATA.u32 = tmp
```

#### GLOBAL_ATOMIC_DEC_U32

Opcode: 64

Decrement an unsigned 32-bit integer value from a location in the global aperture with wraparound to a value

<!-- page 817 -->

in the data register if the decrement yields a negative value. Store the original value from global aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u32;
src = DATA.u32;
MEM[calcAddr].u32 = ((tmp == 0U) || (tmp > src)) ? src : tmp - 1U;
RETURN_DATA.u32 = tmp
```

#### GLOBAL_ATOMIC_SWAP_B64

Opcode: 65

Swap an unsigned 64-bit integer value in the data register with a location in the global aperture. Store the original value from global aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].b64;
MEM[calcAddr].b64 = DATA.b64;
RETURN_DATA.b64 = tmp
```

#### GLOBAL_ATOMIC_CMPSWAP_B64

Opcode: 66

Compare two unsigned 64-bit integer values stored in the data comparison register and a location in the global aperture. Modify the memory location with a value in the data source register iff the comparison is equal. Store the original value from global aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u64;
src = DATA[63 : 0].u64;
cmp = DATA[127 : 64].u64;
MEM[calcAddr].u64 = tmp == cmp ? src : tmp;
RETURN_DATA.u64 = tmp
```

#### GLOBAL_ATOMIC_ADD_U64

Opcode: 67

Add two unsigned 64-bit integer values stored in the data register and a location in the global aperture. Store the original value from global aperture into a vector register iff the temporal hint enables atomic return.

<!-- page 818 -->

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u64;
MEM[calcAddr].u64 += DATA.u64;
RETURN_DATA.u64 = tmp
```

#### GLOBAL_ATOMIC_SUB_U64

Opcode: 68

Subtract an unsigned 64-bit integer value stored in the data register from a value stored in a location in the global aperture. Store the original value from global aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u64;
MEM[calcAddr].u64 -= DATA.u64;
RETURN_DATA.u64 = tmp
```

#### GLOBAL_ATOMIC_MIN_I64

Opcode: 69

Select the minimum of two signed 64-bit integer inputs, given two values stored in the data register and a location in the global aperture. Update the global aperture with the selected value. Store the original value from global aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].i64;
src = DATA.i64;
MEM[calcAddr].i64 = src < tmp ? src : tmp;
RETURN_DATA.i64 = tmp
```

#### GLOBAL_ATOMIC_MIN_U64

Opcode: 70

Select the minimum of two unsigned 64-bit integer inputs, given two values stored in the data register and a location in the global aperture. Update the global aperture with the selected value. Store the original value from global aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u64;
src = DATA.u64;
MEM[calcAddr].u64 = src < tmp ? src : tmp;
RETURN_DATA.u64 = tmp
```

<!-- page 819 -->

#### GLOBAL_ATOMIC_MAX_I64

Opcode: 71

Select the maximum of two signed 64-bit integer inputs, given two values stored in the data register and a location in the global aperture. Update the global aperture with the selected value. Store the original value from global aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].i64;
src = DATA.i64;
MEM[calcAddr].i64 = src >= tmp ? src : tmp;
RETURN_DATA.i64 = tmp
```

#### GLOBAL_ATOMIC_MAX_U64

Opcode: 72

Select the maximum of two unsigned 64-bit integer inputs, given two values stored in the data register and a location in the global aperture. Update the global aperture with the selected value. Store the original value from global aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u64;
src = DATA.u64;
MEM[calcAddr].u64 = src >= tmp ? src : tmp;
RETURN_DATA.u64 = tmp
```

#### GLOBAL_ATOMIC_AND_B64

Opcode: 73

Calculate bitwise AND given two unsigned 64-bit integer values stored in the data register and a location in the global aperture. Store the original value from global aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].b64;
MEM[calcAddr].b64 = (tmp & DATA.b64);
RETURN_DATA.b64 = tmp
```

<!-- page 820 -->

#### GLOBAL_ATOMIC_OR_B64

Opcode: 74

Calculate bitwise OR given two unsigned 64-bit integer values stored in the data register and a location in the global aperture. Store the original value from global aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].b64;
MEM[calcAddr].b64 = (tmp | DATA.b64);
RETURN_DATA.b64 = tmp
```

#### GLOBAL_ATOMIC_XOR_B64

Opcode: 75

Calculate bitwise XOR given two unsigned 64-bit integer values stored in the data register and a location in the global aperture. Store the original value from global aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].b64;
MEM[calcAddr].b64 = (tmp ^ DATA.b64);
RETURN_DATA.b64 = tmp
```

#### GLOBAL_ATOMIC_INC_U64

Opcode: 76

Increment an unsigned 64-bit integer value from a location in the global aperture with wraparound to 0 if the value exceeds a value in the data register. Store the original value from global aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u64;
src = DATA.u64;
MEM[calcAddr].u64 = tmp >= src ? 0ULL : tmp + 1ULL;
RETURN_DATA.u64 = tmp
```

<!-- page 821 -->

#### GLOBAL_ATOMIC_DEC_U64

Opcode: 77

Decrement an unsigned 64-bit integer value from a location in the global aperture with wraparound to a value in the data register if the decrement yields a negative value. Store the original value from global aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u64;
src = DATA.u64;
MEM[calcAddr].u64 = ((tmp == 0ULL) || (tmp > src)) ? src : tmp - 1ULL;
RETURN_DATA.u64 = tmp
```

#### GLOBAL_WBINV

Opcode: 79

Write back and invalidate cache lines based on the SCOPE field. Increments/decrements STORE_CNT.

#### GLOBAL_ATOMIC_COND_SUB_U32

Opcode: 80

Subtract an unsigned 32-bit integer value in the data register from a location in the global aperture only if the memory value is greater than or equal to the data register value. Store the original value from global aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].u32;
src = DATA.u32;
MEM[calcAddr].u32 = tmp >= src ? tmp - src : tmp;
RETURN_DATA.u32 = tmp
```

#### GLOBAL_ATOMIC_MIN_NUM_F32

Opcode: 81

Select the IEEE minimumNumber() of two single-precision float inputs, given two values stored in the data register and a location in the global aperture. Update the global aperture with the selected value. Store the original value from global aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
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

<!-- page 822 -->

**Notes**

Floating-point compare handles NAN/INF/denorm.

#### GLOBAL_ATOMIC_MAX_NUM_F32

Opcode: 82

Select the IEEE maximumNumber() of two single-precision float inputs, given two values stored in the data register and a location in the global aperture. Update the global aperture with the selected value. Store the original value from global aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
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

#### GLOBAL_LOAD_BLOCK

Opcode: 83

<!-- page 823 -->

Load a block of data from the global aperture.

**Expression**

```
for i in 0 : 31 do
    // Algorithm can skip over "holes" both in the memory block and VGPR block.
    if M0[i].u1 then
        VGPR[laneId][VDST.u32 + i.u32] = MEM[VGPR[laneId][ADDR].i32 + i * 4].b32
    endif
endfor
```

#### GLOBAL_STORE_BLOCK

Opcode: 84

Store a block of data to the global aperture.

**Expression**

```
for i in 0 : 31 do
    // Algorithm can skip over "holes" both in the memory block and VGPR block.
    if M0[i].u1 then
        MEM[VGPR[laneId][ADDR].i32 + i * 4] = VGPR[laneId][VDATA.u32 + i.u32].b32
    endif
endfor
```

#### GLOBAL_ATOMIC_ADD_F64

Opcode: 85

Add two double-precision float values stored in the data register and a location in the global aperture. Store the original value from global aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].f64;
MEM[calcAddr].f64 += DATA.f64;
RETURN_DATA.f64 = tmp
```

**Notes**

Floating-point addition handles NAN/INF/denorm.

#### GLOBAL_ATOMIC_ADD_F32

Opcode: 86

Add two single-precision float values stored in the data register and a location in the global aperture. Store the original value from global aperture into a vector register iff the temporal hint enables atomic return.

<!-- page 824 -->

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].f32;
MEM[calcAddr].f32 += DATA.f32;
RETURN_DATA.f32 = tmp
```

**Notes**

Floating-point addition handles NAN/INF/denorm.

#### GLOBAL_LOAD_TR16_B128

Opcode: 87

Load a 16x16 matrix of 16-bit data from the global aperture, transpose data between row-major and column-major order, and store the result into a 128-bit vector register.

#### GLOBAL_LOAD_TR8_B64

Opcode: 88

Load a 16x16 matrix of 8-bit data from the global aperture, transpose data between row-major and column-major order, and store the result into a 64-bit vector register.

#### GLOBAL_ATOMIC_PK_ADD_F16

Opcode: 89

Add a packed 2-component half-precision float value from the data register to a location in the global aperture. Store the original value from global aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].b32;
src = DATA.b32;
dst[15 : 0].f16 = src[15 : 0].f16 + tmp[15 : 0].f16;
dst[31 : 16].f16 = src[31 : 16].f16 + tmp[31 : 16].f16;
MEM[calcAddr].b32 = dst.b32;
RETURN_DATA.b32 = tmp.b32
```

#### GLOBAL_ATOMIC_PK_ADD_BF16

Opcode: 90

Add a packed 2-component BF16 float value from the data register to a location in the global aperture. Store the original value from global aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

<!-- page 825 -->

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
tmp = MEM[calcAddr].b32;
src = DATA.b32;
dst[15 : 0].bf16 = src[15 : 0].bf16 + tmp[15 : 0].bf16;
dst[31 : 16].bf16 = src[31 : 16].bf16 + tmp[31 : 16].bf16;
MEM[calcAddr].b32 = dst.b32;
RETURN_DATA.b32 = tmp.b32
```

#### GLOBAL_ATOMIC_MIN_NUM_F64

Opcode: 91

Select the IEEE minimumNumber() of two double-precision float inputs, given two values stored in the data register and a location in the global aperture. Update the global aperture with the selected value. Store the original value from global aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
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

#### GLOBAL_ATOMIC_MAX_NUM_F64

Opcode: 92

Select the IEEE maximumNumber() of two double-precision float inputs, given two values stored in the data register and a location in the global aperture. Update the global aperture with the selected value. Store the original value from global aperture into a vector register iff the temporal hint enables atomic return.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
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

<!-- page 826 -->

**Notes**

Floating-point compare handles NAN/INF/denorm.

#### GLOBAL_PREFETCH_B8

Opcode: 93

Load byte into L1 cache. Does not return any data to VGPRs. Does **not** alter shader dependency counters.

#### GLOBAL_LOAD_ASYNC_TO_LDS_B8

Opcode: 95

Load data asynchronously from global memory to LDS. Dependencies are managed with ASYNCCNT.

**Expression**

```
dsaddr = LDS_BASE.b32 + VGPR[laneId][VDST.u32] + INST_OFFSET.b32;
memaddr = ADDR;
// Address computed the same as for other GLOBAL instructions
LDS[dsaddr].b8 = MEM[memaddr].b8
```

#### GLOBAL_LOAD_ASYNC_TO_LDS_B32

Opcode: 96

Load data asynchronously from global memory to LDS. Dependencies are managed with ASYNCCNT.

**Expression**

```
dsaddr = LDS_BASE.b32 + VGPR[laneId][VDST.u32] + INST_OFFSET.b32;
memaddr = ADDR;
// Address computed the same as for other GLOBAL instructions
LDS[dsaddr].b32 = MEM[memaddr].b32
```

<!-- page 827 -->

#### GLOBAL_LOAD_ASYNC_TO_LDS_B64

Opcode: 97

Load data asynchronously from global memory to LDS. Dependencies are managed with ASYNCCNT.

**Expression**

```
dsaddr = LDS_BASE.b32 + VGPR[laneId][VDST.u32] + INST_OFFSET.b32;
memaddr = ADDR;
// Address computed the same as for other GLOBAL instructions
LDS[dsaddr].b32 = MEM[memaddr].b32;
LDS[dsaddr.u32 + 4U].b32 = MEM[memaddr + 4U].b32
```

#### GLOBAL_LOAD_ASYNC_TO_LDS_B128

Opcode: 98

Load data asynchronously from global memory to LDS. Dependencies are managed with ASYNCCNT.

**Expression**

```
dsaddr = LDS_BASE.b32 + VGPR[laneId][VDST.u32] + INST_OFFSET.b32;
memaddr = ADDR;
// Address computed the same as for other GLOBAL instructions
LDS[dsaddr].b32 = MEM[memaddr].b32;
LDS[dsaddr.u32 + 4U].b32 = MEM[memaddr + 4U].b32;
LDS[dsaddr.u32 + 8U].b32 = MEM[memaddr + 8U].b32;
LDS[dsaddr.u32 + 12U].b32 = MEM[memaddr + 12U].b32
```

#### GLOBAL_STORE_ASYNC_FROM_LDS_B8

Opcode: 99

Store data asynchronously from LDS to global memory. Dependencies are managed with ASYNCCNT.

**Expression**

```
dsaddr = LDS_BASE.b32 + VGPR[laneId][VSRC.u32] + INST_OFFSET.b32;
memaddr = ADDR;
// Address computed the same as for other GLOBAL instructions
MEM[memaddr].b8 = LDS[dsaddr].b8
```

#### GLOBAL_STORE_ASYNC_FROM_LDS_B32

Opcode: 100

<!-- page 828 -->

Store data asynchronously from LDS to global memory. Dependencies are managed with ASYNCCNT.

**Expression**

```
dsaddr = LDS_BASE.b32 + VGPR[laneId][VSRC.u32] + INST_OFFSET.b32;
memaddr = ADDR;
// Address computed the same as for other GLOBAL instructions
MEM[memaddr].b32 = LDS[dsaddr].b32
```

#### GLOBAL_STORE_ASYNC_FROM_LDS_B64

Opcode: 101

Store data asynchronously from LDS to global memory. Dependencies are managed with ASYNCCNT.

**Expression**

```
dsaddr = LDS_BASE.b32 + VGPR[laneId][VSRC.u32] + INST_OFFSET.b32;
memaddr = ADDR;
// Address computed the same as for other GLOBAL instructions
MEM[memaddr].b32 = LDS[dsaddr].b32;
MEM[memaddr + 4U].b32 = LDS[dsaddr.u32 + 4U].b32
```

#### GLOBAL_STORE_ASYNC_FROM_LDS_B128

Opcode: 102

Store data asynchronously from LDS to global memory. Dependencies are managed with ASYNCCNT.

**Expression**

```
dsaddr = LDS_BASE.b32 + VGPR[laneId][VSRC.u32] + INST_OFFSET.b32;
memaddr = ADDR;
// Address computed the same as for other GLOBAL instructions
MEM[memaddr].b32 = LDS[dsaddr].b32;
MEM[memaddr + 4U].b32 = LDS[dsaddr.u32 + 4U].b32;
MEM[memaddr + 8U].b32 = LDS[dsaddr.u32 + 8U].b32;
MEM[memaddr + 12U].b32 = LDS[dsaddr.u32 + 12U].b32
```

#### CLUSTER_LOAD_B32

Opcode: 103

Load 32 bits of data from the global aperture into a vector register.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
VDATA[31 : 0] = MEM[calcAddr].b32
```

<!-- page 829 -->

#### CLUSTER_LOAD_B64

Opcode: 104

Load 64 bits of data from the global aperture into a vector register.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
VDATA[31 : 0] = MEM[calcAddr].b32;
VDATA[63 : 32] = MEM[calcAddr + 4U].b32
```

#### CLUSTER_LOAD_B128

Opcode: 105

Load 128 bits of data from the global aperture into a vector register.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
VDATA[31 : 0] = MEM[calcAddr].b32;
VDATA[63 : 32] = MEM[calcAddr + 4U].b32;
VDATA[95 : 64] = MEM[calcAddr + 8U].b32;
VDATA[127 : 96] = MEM[calcAddr + 12U].b32
```

#### CLUSTER_LOAD_ASYNC_TO_LDS_B8

Opcode: 106

Load data asynchronously from global memory to LDS. Dependencies are managed with ASYNCCNT.

**Expression**

```
dsaddr = LDS_BASE.b32 + VGPR[laneId][VDST.u32] + INST_OFFSET.b32;
memaddr = ADDR;
// Address computed the same as for other GLOBAL instructions
LDS[dsaddr].b8 = MEM[memaddr].b8
```

#### CLUSTER_LOAD_ASYNC_TO_LDS_B32

Opcode: 107

Load data asynchronously from global memory to LDS. Dependencies are managed with ASYNCCNT.

**Expression**

<!-- page 830 -->

```
dsaddr = LDS_BASE.b32 + VGPR[laneId][VDST.u32] + INST_OFFSET.b32;
memaddr = ADDR;
// Address computed the same as for other GLOBAL instructions
LDS[dsaddr].b32 = MEM[memaddr].b32
```

#### CLUSTER_LOAD_ASYNC_TO_LDS_B64

Opcode: 108

Load data asynchronously from global memory to LDS. Dependencies are managed with ASYNCCNT.

**Expression**

```
dsaddr = LDS_BASE.b32 + VGPR[laneId][VDST.u32] + INST_OFFSET.b32;
memaddr = ADDR;
// Address computed the same as for other GLOBAL instructions
LDS[dsaddr].b32 = MEM[memaddr].b32;
LDS[dsaddr.u32 + 4U].b32 = MEM[memaddr + 4U].b32
```

#### CLUSTER_LOAD_ASYNC_TO_LDS_B128

Opcode: 109

Load data asynchronously from global memory to LDS. Dependencies are managed with ASYNCCNT.

**Expression**

```
dsaddr = LDS_BASE.b32 + VGPR[laneId][VDST.u32] + INST_OFFSET.b32;
memaddr = ADDR;
// Address computed the same as for other GLOBAL instructions
LDS[dsaddr].b32 = MEM[memaddr].b32;
LDS[dsaddr.u32 + 4U].b32 = MEM[memaddr + 4U].b32;
LDS[dsaddr.u32 + 8U].b32 = MEM[memaddr + 8U].b32;
LDS[dsaddr.u32 + 12U].b32 = MEM[memaddr + 12U].b32
```

#### GLOBAL_LOAD_MONITOR_B32

Opcode: 112

Load 32 bits of data from the global aperture into a vector register.

In architectures with monitor hardware, this instruction also notifies the GL2 cache that the wave should be notified when the cacheline holding the data accessed is written.

In architectures without monitor hardware, this instruction behaves equivalently to the non-MONITOR form of the instruction.

**Expression**

<!-- page 831 -->

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
VDATA[31 : 0] = MEM[calcAddr].b32
```

#### GLOBAL_LOAD_MONITOR_B64

Opcode: 113

Load 64 bits of data from the global aperture into a vector register.

In architectures with monitor hardware, this instruction also notifies the GL2 cache that the wave should be notified when the cacheline holding the data accessed is written.

In architectures without monitor hardware, this instruction behaves equivalently to the non-MONITOR form of the instruction.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
VDATA[31 : 0] = MEM[calcAddr].b32;
VDATA[63 : 32] = MEM[calcAddr + 4U].b32
```

#### GLOBAL_LOAD_MONITOR_B128

Opcode: 114

Load 128 bits of data from the global aperture into a vector register.

In architectures with monitor hardware, this instruction also notifies the GL2 cache that the wave should be notified when the cacheline holding the data accessed is written.

In architectures without monitor hardware, this instruction behaves equivalently to the non-MONITOR form of the instruction.

**Expression**

```
calcAddr = CalcGlobalAddr(VADDR.b32, SADDR.b32, IOFFSET.b32);
VDATA[31 : 0] = MEM[calcAddr].b32;
VDATA[63 : 32] = MEM[calcAddr + 4U].b32;
VDATA[95 : 64] = MEM[calcAddr + 8U].b32;
VDATA[127 : 96] = MEM[calcAddr + 12U].b32
```

#### GLOBAL_LOAD_TR4_B64

Opcode: 115

Load a 16x32 or 32x16 matrix of 4-bit data from the global aperture, transpose data between row-major and column-major order, and store the result into a 64-bit vector register.

<!-- page 832 -->

#### GLOBAL_LOAD_TR6_B96

Opcode: 116

Load a 16x32 or 32x16 matrix of 6-bit data from the global aperture, transpose data between row-major and column-major order, and store the result into a 96-bit vector register.

main:48e14dd8
