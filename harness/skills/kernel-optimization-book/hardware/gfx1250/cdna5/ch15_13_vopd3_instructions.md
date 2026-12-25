<!-- page 490 -->

## 15.13. VOPD3 Instructions

![](images/x360.png)

The VOPD3 encoded describes two VALU opcodes that are executed in parallel.

For instruction definitions, refer to the VOP1, VOP2 and VOP3 sections.

### 15.13.1. VOPD3 X-Instructions

#### V_DUAL_FMA_F64

Opcode: 32

Multiply two double-precision float inputs and add a third input using fused multiply add, and store the result into a vector register.

**Expression**

```
D0.f64 = fma(S0.f64, S1.f64, S2.f64)
```

**Notes**

0.5ULP accuracy, denormals are supported.

#### V_DUAL_ADD_F64

Opcode: 33

Add two floating point inputs and store the result into a vector register.

**Expression**

```
D0.f64 = S0.f64 + S1.f64
```

**Notes**

0.5ULP precision, denormals are supported.

#### V_DUAL_MUL_F64

Opcode: 34

Multiply two floating point inputs and store the result into a vector register.

**Expression**

<!-- page 491 -->

```
D0.f64 = S0.f64 * S1.f64
```

**Notes**

0.5ULP precision, denormals are supported.

#### V_DUAL_MAX_NUM_F64

Opcode: 35

Select the IEEE maximumNumber() of two double-precision float inputs and store the selected value into a vector register.

A numeric argument is favoured over NaN when determining which argument to return.

**Expression**

```
if (isSignalNAN(S0.f64) || isSignalNAN(S1.f64)) then
    TRAPSTS.INVALID = 1
endif;
if (isNAN(S0.f64) && isNAN(S1.f64)) then
    D0.f64 = cvtToQuietNAN(S0.f64)
elsif isNAN(S0.f64) then
    D0.f64 = S1.f64
elsif isNAN(S1.f64) then
    D0.f64 = S0.f64
elsif ((S0.f64 > S1.f64) || ((abs(S0.f64) == 0.0) && (abs(S1.f64) == 0.0) && !sign(S0.f64) &&
sign(S1.f64))) then
    // NOTE: +0>-0 is TRUE in this comparison
    D0.f64 = S0.f64
else
    D0.f64 = S1.f64
endif
```

**Notes**

IEEE compliant. Supports denormals, round mode, exception flags, saturation.

Denorm flushing for this operation is effectively controlled by the input denorm mode control: If input denorm mode is disabling denorm, the internal result of a min/max operation cannot be a denorm value, so output denorm mode is irrelevant. If input denorm mode is _enabling_ denorm, the internal min/max result can be a denorm and this operation outputs as a denorm regardless of output denorm mode.

#### V_DUAL_MIN_NUM_F64

Opcode: 36

Select the IEEE minimumNumber() of two double-precision float inputs and store the selected value into a vector register.

A numeric argument is favoured over NaN when determining which argument to return.

<!-- page 492 -->

**Expression**

```
if (isSignalNAN(S0.f64) || isSignalNAN(S1.f64)) then
    TRAPSTS.INVALID = 1
endif;
if (isNAN(S0.f64) && isNAN(S1.f64)) then
    D0.f64 = cvtToQuietNAN(S0.f64)
elsif isNAN(S0.f64) then
    D0.f64 = S1.f64
elsif isNAN(S1.f64) then
    D0.f64 = S0.f64
elsif ((S0.f64 < S1.f64) || ((abs(S0.f64) == 0.0) && (abs(S1.f64) == 0.0) && sign(S0.f64) &&
!sign(S1.f64))) then
    // NOTE: -0<+0 is TRUE in this comparison
    D0.f64 = S0.f64
else
    D0.f64 = S1.f64
endif
```

**Notes**

IEEE compliant. Supports denormals, round mode, exception flags, saturation.

Denorm flushing for this operation is effectively controlled by the input denorm mode control: If input denorm mode is disabling denorm, the internal result of a min/max operation cannot be a denorm value, so output denorm mode is irrelevant. If input denorm mode is _enabling_ denorm, the internal min/max result can be a denorm and this operation outputs as a denorm regardless of output denorm mode.

#### V_DUAL_FMAC_F32

Opcode: 0

Multiply two single-precision float inputs and accumulate the result into the destination register using fused multiply add.

**Expression**

```
D0.f32 = fma(S0.f32, S1.f32, D0.f32)
```

#### V_DUAL_MUL_F32

Opcode: 3

Multiply two floating point inputs and store the result into a vector register.

**Expression**

```
D0.f32 = S0.f32 * S1.f32
```

**Notes**

<!-- page 493 -->

**0.5ULP precision, denormals are supported.**

#### V_DUAL_ADD_F32

Opcode: 4

Add two floating point inputs and store the result into a vector register.

**Expression**

```
D0.f32 = S0.f32 + S1.f32
```

**Notes**

0.5ULP precision, denormals are supported.

#### V_DUAL_SUB_F32

Opcode: 5

Subtract the second floating point input from the first input and store the result into a vector register.

**Expression**

```
D0.f32 = S0.f32 - S1.f32
```

**Notes**

0.5ULP precision, denormals are supported.

#### V_DUAL_SUBREV_F32

Opcode: 6

Subtract the _first_ floating point input from the _second_ input and store the result into a vector register.

**Expression**

```
D0.f32 = S1.f32 - S0.f32
```

**Notes**

0.5ULP precision, denormals are supported.

#### V_DUAL_MUL_DX9_ZERO_F32

Opcode: 7

Multiply two floating point inputs and store the result into a vector register. Follows DX9 rules where 0.0 times

<!-- page 494 -->

anything produces 0.0 (this differs from other APIs when the other input is infinity or NaN).

**Expression**

```
if ((64'F(S0.f32) == 0.0) || (64'F(S1.f32) == 0.0)) then
    // DX9 rules, 0.0 * x = 0.0
    D0.f32 = 0.0F
else
    D0.f32 = S0.f32 * S1.f32
endif
```

#### V_DUAL_MOV_B32

Opcode: 8

Move 32-bit data from a vector input into a vector register.

**Expression**

```
D0.b32 = S0.b32
```

**Notes**

Floating-point modifiers are valid for this instruction if S0 is a 32-bit floating point value. This instruction is suitable for negating or taking the absolute value of a floating-point value.

Functional examples:

```
v_mov_b32 v0, v1        // Move into v0 from v1
v_mov_b32 v0, -v1       // Set v0 to the negation of v1
v_mov_b32 v0, abs(v1)   // Set v0 to the absolute value of v1
```

#### V_DUAL_CNDMASK_B32

Opcode: 9

Copy data from one of two inputs based on the per-lane condition code and store the result into a vector register.

**Expression**

```
D0.u32 = VCC.u64[laneId] ? S1.u32 : S0.u32
```

**Notes**

In VOP3 the VCC source may be a scalar GPR specified in S2.

Floating-point modifiers are valid for this instruction if S0 and S1 are 32-bit floating point values. This

<!-- page 495 -->

instruction is suitable for negating or taking the absolute value of a floating-point value.

#### V_DUAL_MAX_NUM_F32

Opcode: 10

Select the IEEE maximumNumber() of two single-precision float inputs and store the selected value into a vector register.

A numeric argument is favoured over NaN when determining which argument to return.

**Expression**

```
if (isSignalNAN(64'F(S0.f32)) || isSignalNAN(64'F(S1.f32))) then
    TRAPSTS.INVALID = 1
endif;
if (isNAN(64'F(S0.f32)) && isNAN(64'F(S1.f32))) then
    D0.f32 = 32'F(cvtToQuietNAN(64'F(S0.f32)))
elsif isNAN(64'F(S0.f32)) then
    D0.f32 = S1.f32
elsif isNAN(64'F(S1.f32)) then
    D0.f32 = S0.f32
elsif ((S0.f32 > S1.f32) || ((abs(S0.f32) == 0.0F) && (abs(S1.f32) == 0.0F) && !sign(S0.f32) &&
sign(S1.f32))) then
    // NOTE: +0>-0 is TRUE in this comparison
    D0.f32 = S0.f32
else
    D0.f32 = S1.f32
endif
```

**Notes**

IEEE compliant. Supports denormals, round mode, exception flags, saturation.

Denorm flushing for this operation is effectively controlled by the input denorm mode control: If input denorm mode is disabling denorm, the internal result of a min/max operation cannot be a denorm value, so output denorm mode is irrelevant. If input denorm mode is _enabling_ denorm, the internal min/max result can be a denorm and this operation outputs as a denorm regardless of output denorm mode.

#### V_DUAL_MIN_NUM_F32

Opcode: 11

Select the IEEE minimumNumber() of two single-precision float inputs and store the selected value into a vector register.

A numeric argument is favoured over NaN when determining which argument to return.

**Expression**

```
if (isSignalNAN(64'F(S0.f32)) || isSignalNAN(64'F(S1.f32))) then
    TRAPSTS.INVALID = 1
endif;
if (isNAN(64'F(S0.f32)) && isNAN(64'F(S1.f32))) then
    D0.f32 = 32'F(cvtToQuietNAN(64'F(S0.f32)))
elsif isNAN(64'F(S0.f32)) then
    D0.f32 = S1.f32
elsif isNAN(64'F(S1.f32)) then
    D0.f32 = S0.f32
elsif ((S0.f32 < S1.f32) || ((abs(S0.f32) == 0.0F) && (abs(S1.f32) == 0.0F) && sign(S0.f32) &&
!sign(S1.f32))) then
    // NOTE: -0<+0 is TRUE in this comparison
    D0.f32 = S0.f32
else
    D0.f32 = S1.f32
endif
```

<!-- page 496 -->

**Notes**

IEEE compliant. Supports denormals, round mode, exception flags, saturation.

Denorm flushing for this operation is effectively controlled by the input denorm mode control: If input denorm mode is disabling denorm, the internal result of a min/max operation cannot be a denorm value, so output denorm mode is irrelevant. If input denorm mode is _enabling_ denorm, the internal min/max result can be a denorm and this operation outputs as a denorm regardless of output denorm mode.

#### V_DUAL_ADD_NC_U32

Opcode: 16

Add two unsigned 32-bit integer inputs and store the result into a vector register. No carry-in or carry-out support.

**Expression**

```
D0.u32 = S0.u32 + S1.u32
```

**Notes**

Supports saturation (unsigned 32-bit integer domain).

#### V_DUAL_LSHLREV_B32

Opcode: 17

Given a shift count in the _first_ vector input, calculate the logical shift left of the _second_ vector input and store the result into a vector register.

**Expression**

```
D0.u32 = (S1.u32 << S0[4 : 0].u32)
```

<!-- page 497 -->

**Notes**

DPP operates on the shift count, not the data being shifted.

#### V_DUAL_FMA_F32

Opcode: 19

Multiply two single-precision float inputs and add a third input using fused multiply add, and store the result into a vector register.

**Expression**

```
D0.f32 = fma(S0.f32, S1.f32, S2.f32)
```

**Notes**

0.5ULP accuracy, denormals are supported.

#### V_DUAL_SUB_NC_U32

Opcode: 20

Subtract the second unsigned 32-bit integer input from the first input and store the result into a vector register. No carry-in or carry-out support.

**Expression**

```
D0.u32 = S0.u32 - S1.u32
```

**Notes**

Supports saturation (unsigned 32-bit integer domain).

#### V_DUAL_LSHRREV_B32

Opcode: 21

Given a shift count in the _first_ vector input, calculate the logical shift right of the _second_ vector input and store the result into a vector register.

**Expression**

```
D0.u32 = (S1.u32 >> S0[4 : 0].u32)
```

**Notes**

DPP operates on the shift count, not the data being shifted.

<!-- page 498 -->

#### V_DUAL_ASHRREV_I32

Opcode: 22

Given a shift count in the _first_ vector input, calculate the arithmetic shift right (preserving sign bit) of the _second_ vector input and store the result into a vector register.

**Expression**

```
D0.i32 = (S1.i32 >> S0[4 : 0].u32)
```

**Notes**

DPP operates on the shift count, not the data being shifted.

### 15.13.2. VOPD3 Y-Instructions

#### V_DUAL_FMAC_F32

Opcode: 0

Multiply two single-precision float inputs and accumulate the result into the destination register using fused multiply add.

**Expression**

```
D0.f32 = fma(S0.f32, S1.f32, D0.f32)
```

#### V_DUAL_MUL_F32

Opcode: 3

Multiply two floating point inputs and store the result into a vector register.

**Expression**

```
D0.f32 = S0.f32 * S1.f32
```

**Notes**

0.5ULP precision, denormals are supported.

#### V_DUAL_ADD_F32

Opcode: 4

Add two floating point inputs and store the result into a vector register.

<!-- page 499 -->

**Expression**

```
D0.f32 = S0.f32 + S1.f32
```

**Notes**

0.5ULP precision, denormals are supported.

#### V_DUAL_SUB_F32

Opcode: 5

Subtract the second floating point input from the first input and store the result into a vector register.

**Expression**

```
D0.f32 = S0.f32 - S1.f32
```

**Notes**

0.5ULP precision, denormals are supported.

#### V_DUAL_SUBREV_F32

Opcode: 6

Subtract the _first_ floating point input from the _second_ input and store the result into a vector register.

**Expression**

```
D0.f32 = S1.f32 - S0.f32
```

**Notes**

0.5ULP precision, denormals are supported.

#### V_DUAL_MUL_DX9_ZERO_F32

Opcode: 7

Multiply two floating point inputs and store the result into a vector register. Follows DX9 rules where 0.0 times anything produces 0.0 (this differs from other APIs when the other input is infinity or NaN).

**Expression**

```
if ((64'F(S0.f32) == 0.0) || (64'F(S1.f32) == 0.0)) then
    // DX9 rules, 0.0 * x = 0.0
    D0.f32 = 0.0F
else
    D0.f32 = S0.f32 * S1.f32
endif
```

<!-- page 500 -->

#### V_DUAL_MOV_B32

Opcode: 8

Move 32-bit data from a vector input into a vector register.

**Expression**

```
D0.b32 = S0.b32
```

**Notes**

Floating-point modifiers are valid for this instruction if S0 is a 32-bit floating point value. This instruction is suitable for negating or taking the absolute value of a floating-point value.

Functional examples:

```
v_mov_b32 v0, v1        // Move into v0 from v1
v_mov_b32 v0, -v1       // Set v0 to the negation of v1
v_mov_b32 v0, abs(v1)   // Set v0 to the absolute value of v1
```

#### V_DUAL_CNDMASK_B32

Opcode: 9

Copy data from one of two inputs based on the per-lane condition code and store the result into a vector register.

**Expression**

```
D0.u32 = VCC.u64[laneId] ? S1.u32 : S0.u32
```

**Notes**

In VOP3 the VCC source may be a scalar GPR specified in S2.

Floating-point modifiers are valid for this instruction if S0 and S1 are 32-bit floating point values. This instruction is suitable for negating or taking the absolute value of a floating-point value.

#### V_DUAL_MAX_NUM_F32

Opcode: 10

Select the IEEE maximumNumber() of two single-precision float inputs and store the selected value into a

<!-- page 501 -->

**vector register.**

A numeric argument is favoured over NaN when determining which argument to return.

**Expression**

```
if (isSignalNAN(64'F(S0.f32)) || isSignalNAN(64'F(S1.f32))) then
    TRAPSTS.INVALID = 1
endif;
if (isNAN(64'F(S0.f32)) && isNAN(64'F(S1.f32))) then
    D0.f32 = 32'F(cvtToQuietNAN(64'F(S0.f32)))
elsif isNAN(64'F(S0.f32)) then
    D0.f32 = S1.f32
elsif isNAN(64'F(S1.f32)) then
    D0.f32 = S0.f32
elsif ((S0.f32 > S1.f32) || ((abs(S0.f32) == 0.0F) && (abs(S1.f32) == 0.0F) && !sign(S0.f32) &&
sign(S1.f32))) then
    // NOTE: +0>-0 is TRUE in this comparison
    D0.f32 = S0.f32
else
    D0.f32 = S1.f32
endif
```

**Notes**

IEEE compliant. Supports denormals, round mode, exception flags, saturation.

Denorm flushing for this operation is effectively controlled by the input denorm mode control: If input denorm mode is disabling denorm, the internal result of a min/max operation cannot be a denorm value, so output denorm mode is irrelevant. If input denorm mode is _enabling_ denorm, the internal min/max result can be a denorm and this operation outputs as a denorm regardless of output denorm mode.

#### V_DUAL_MIN_NUM_F32

Opcode: 11

Select the IEEE minimumNumber() of two single-precision float inputs and store the selected value into a vector register.

A numeric argument is favoured over NaN when determining which argument to return.

**Expression**

```
if (isSignalNAN(64'F(S0.f32)) || isSignalNAN(64'F(S1.f32))) then
    TRAPSTS.INVALID = 1
endif;
if (isNAN(64'F(S0.f32)) && isNAN(64'F(S1.f32))) then
    D0.f32 = 32'F(cvtToQuietNAN(64'F(S0.f32)))
elsif isNAN(64'F(S0.f32)) then
    D0.f32 = S1.f32
elsif isNAN(64'F(S1.f32)) then
    D0.f32 = S0.f32
elsif ((S0.f32 < S1.f32) || ((abs(S0.f32) == 0.0F) && (abs(S1.f32) == 0.0F) && sign(S0.f32) &&
!sign(S1.f32))) then
    // NOTE: -0<+0 is TRUE in this comparison
    D0.f32 = S0.f32
else
    D0.f32 = S1.f32
endif
```

<!-- page 502 -->

**Notes**

IEEE compliant. Supports denormals, round mode, exception flags, saturation.

Denorm flushing for this operation is effectively controlled by the input denorm mode control: If input denorm mode is disabling denorm, the internal result of a min/max operation cannot be a denorm value, so output denorm mode is irrelevant. If input denorm mode is _enabling_ denorm, the internal min/max result can be a denorm and this operation outputs as a denorm regardless of output denorm mode.

#### V_DUAL_ADD_NC_U32

Opcode: 16

Add two unsigned 32-bit integer inputs and store the result into a vector register. No carry-in or carry-out support.

**Expression**

```
D0.u32 = S0.u32 + S1.u32
```

**Notes**

Supports saturation (unsigned 32-bit integer domain).

#### V_DUAL_LSHLREV_B32

Opcode: 17

Given a shift count in the _first_ vector input, calculate the logical shift left of the _second_ vector input and store the result into a vector register.

**Expression**

```
D0.u32 = (S1.u32 << S0[4 : 0].u32)
```

**Notes**

DPP operates on the shift count, not the data being shifted.

#### V_DUAL_BITOP2_B32

Opcode: 18

<!-- page 503 -->

Compute a 2-operand generic bitwise operation using a truth table encoded into the instruction.

**Expression**

```
TTBL.u32 = INST.VSRCY2.u32;
tmp = 0U;
tmp = (tmp | ((TTBL.u32 & 1U) != 0U ? (~S0.u32 & ~S1.u32) : 0U));
tmp = (tmp | ((TTBL.u32 & 4U) != 0U ? (~S0.u32 & S1.u32) : 0U));
tmp = (tmp | ((TTBL.u32 & 16U) != 0U ? (S0.u32 & ~S1.u32) : 0U));
tmp = (tmp | ((TTBL.u32 & 64U) != 0U ? (S0.u32 & S1.u32) : 0U));
D.b32 = tmp.b32
```

**Notes**

The truth table is encoded as a SIMM8 value in VSRCY2. The truth table is the same format that is used for V_BITOP3_B32. The S2 input is hardcoded to inline constant 0.

Given the _i_ 'th bit of inputs S0 and S1, the _i_ 'th bit of the result D0 can be determined by looking up a bit in TTBL:

```
D0[i] = TTBL[{S0[i], S1[i], 1'b0}]
```

#### V_DUAL_FMA_F32

Opcode: 19

Multiply two single-precision float inputs and add a third input using fused multiply add, and store the result into a vector register.

**Expression**

```
D0.f32 = fma(S0.f32, S1.f32, S2.f32)
```

**Notes**

0.5ULP accuracy, denormals are supported.

#### V_DUAL_SUB_NC_U32

Opcode: 20

Subtract the second unsigned 32-bit integer input from the first input and store the result into a vector register. No carry-in or carry-out support.

**Expression**

```
D0.u32 = S0.u32 - S1.u32
```

**Notes**

<!-- page 504 -->

Supports saturation (unsigned 32-bit integer domain).

#### V_DUAL_LSHRREV_B32

Opcode: 21

Given a shift count in the _first_ vector input, calculate the logical shift right of the _second_ vector input and store the result into a vector register.

**Expression**

```
D0.u32 = (S1.u32 >> S0[4 : 0].u32)
```

**Notes**

DPP operates on the shift count, not the data being shifted.

#### V_DUAL_ASHRREV_I32

Opcode: 22

Given a shift count in the _first_ vector input, calculate the arithmetic shift right (preserving sign bit) of the _second_ vector input and store the result into a vector register.

**Expression**

```
D0.i32 = (S1.i32 >> S0[4 : 0].u32)
```

**Notes**

DPP operates on the shift count, not the data being shifted.

#### V_DUAL_MAX_I32

Opcode: 23

Select the maximum of two signed 32-bit integer inputs and store the selected value into a vector register.

**Expression**

```
D0.i32 = S0.i32 >= S1.i32 ? S0.i32 : S1.i32
```

#### V_DUAL_MIN_I32

Opcode: 24

Select the minimum of two signed 32-bit integer inputs and store the selected value into a vector register.

**Expression**

<!-- page 505 -->

```
D0.i32 = S0.i32 < S1.i32 ? S0.i32 : S1.i32
```
