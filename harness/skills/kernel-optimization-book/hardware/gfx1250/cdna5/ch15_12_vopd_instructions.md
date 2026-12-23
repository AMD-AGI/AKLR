<!-- page 478 -->

## 15.12. VOPD Instructions

![](images/x358.png)

The VOPD encoded describes two VALU opcodes that are executed in parallel.

For instruction definitions, refer to the VOP1, VOP2 and VOP3 sections.

### 15.12.1. VOPD X-Instructions

#### V_DUAL_FMAC_F32

Opcode: 0

Multiply two single-precision float inputs and accumulate the result into the destination register using fused multiply add.

**Expression**

```
D0.f32 = fma(S0.f32, S1.f32, D0.f32)
```

#### V_DUAL_FMAAK_F32

Opcode: 1

Multiply two single-precision float inputs and add a literal constant using fused multiply add, and store the result into a vector register.

**Expression**

```
D0.f32 = fma(S0.f32, S1.f32, SIMM32.f32)
```

**Notes**

This opcode cannot use the VOP3 encoding and cannot use input/output modifiers.

#### V_DUAL_FMAMK_F32

Opcode: 2

Multiply a single-precision float input with a literal constant and add a second single-precision float input using fused multiply add, and store the result into a vector register.

**Expression**

<!-- page 479 -->

```
D0.f32 = fma(S0.f32, SIMM32.f32, S1.f32)
```

**Notes**

This opcode cannot use the VOP3 encoding and cannot use input/output modifiers.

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

**Expression**

```
D0.f32 = S0.f32 + S1.f32
```

**Notes**

- 0.5ULP precision, denormals are supported.

#### V_DUAL_SUB_F32

Opcode: 5

Subtract the second floating point input from the first input and store the result into a vector register.

**Expression**

```
D0.f32 = S0.f32 - S1.f32
```

**Notes**

- 0.5ULP precision, denormals are supported.

<!-- page 480 -->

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

<!-- page 481 -->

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

<!-- page 482 -->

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

**Notes**

IEEE compliant. Supports denormals, round mode, exception flags, saturation.

Denorm flushing for this operation is effectively controlled by the input denorm mode control: If input denorm mode is disabling denorm, the internal result of a min/max operation cannot be a denorm value, so output denorm mode is irrelevant. If input denorm mode is _enabling_ denorm, the internal min/max result can be a denorm and this operation outputs as a denorm regardless of output denorm mode.

### 15.12.2. VOPD Y-Instructions

#### V_DUAL_FMAC_F32

Opcode: 0

Multiply two single-precision float inputs and accumulate the result into the destination register using fused

<!-- page 483 -->

multiply add.

**Expression**

```
D0.f32 = fma(S0.f32, S1.f32, D0.f32)
```

#### V_DUAL_FMAAK_F32

Opcode: 1

Multiply two single-precision float inputs and add a literal constant using fused multiply add, and store the result into a vector register.

**Expression**

```
D0.f32 = fma(S0.f32, S1.f32, SIMM32.f32)
```

**Notes**

This opcode cannot use the VOP3 encoding and cannot use input/output modifiers.

#### V_DUAL_FMAMK_F32

Opcode: 2

Multiply a single-precision float input with a literal constant and add a second single-precision float input using fused multiply add, and store the result into a vector register.

**Expression**

```
D0.f32 = fma(S0.f32, SIMM32.f32, S1.f32)
```

**Notes**

This opcode cannot use the VOP3 encoding and cannot use input/output modifiers.

#### V_DUAL_MUL_F32

Opcode: 3

Multiply two floating point inputs and store the result into a vector register.

**Expression**

```
D0.f32 = S0.f32 * S1.f32
```

**Notes**

<!-- page 484 -->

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

<!-- page 485 -->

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

<!-- page 486 -->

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

<!-- page 487 -->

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

<!-- page 488 -->

**Notes**

DPP operates on the shift count, not the data being shifted.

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

#### V_DUAL_ASHRREV_I32

Opcode: 22

Given a shift count in the _first_ vector input, calculate the arithmetic shift right (preserving sign bit) of the _second_ vector input and store the result into a vector register.

**Expression**

```
D0.i32 = (S1.i32 >> S0[4 : 0].u32)
```

**Notes**

DPP operates on the shift count, not the data being shifted.

<!-- page 489 -->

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

```
D0.i32 = S0.i32 < S1.i32 ? S0.i32 : S1.i32
```
