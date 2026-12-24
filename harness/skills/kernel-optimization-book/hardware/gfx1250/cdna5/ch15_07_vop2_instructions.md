<!-- page 315 -->

## 15.7. VOP2 Instructions

![](images/x346.png)

Instructions in this format may use a 32-bit literal constant or DPP that occurs immediately after the instruction.

#### V_CNDMASK_B32

Opcode: 1

Copy data from one of two inputs based on the per-lane condition code and store the result into a vector register.

**Expression**

```
D0.u32 = VCC.u64[laneId] ? S1.u32 : S0.u32
```

**Notes**

In VOP3 the VCC source may be a scalar GPR specified in S2.

Floating-point modifiers are valid for this instruction if S0 and S1 are 32-bit floating point values. This instruction is suitable for negating or taking the absolute value of a floating-point value.

#### V_ADD_F64

Opcode: 2

Add two floating point inputs and store the result into a vector register.

**Expression**

```
D0.f64 = S0.f64 + S1.f64
```

**Notes**

0.5ULP precision, denormals are supported.

#### V_ADD_F32

Opcode: 3

Add two floating point inputs and store the result into a vector register.

**Expression**

<!-- page 316 -->

```
D0.f32 = S0.f32 + S1.f32
```

**Notes**

0.5ULP precision, denormals are supported.

#### V_SUB_F32

Opcode: 4

Subtract the second floating point input from the first input and store the result into a vector register.

**Expression**

```
D0.f32 = S0.f32 - S1.f32
```

**Notes**

0.5ULP precision, denormals are supported.

#### V_SUBREV_F32

Opcode: 5

Subtract the _first_ floating point input from the _second_ input and store the result into a vector register.

**Expression**

```
D0.f32 = S1.f32 - S0.f32
```

**Notes**

0.5ULP precision, denormals are supported.

#### V_MUL_F64

Opcode: 6

Multiply two floating point inputs and store the result into a vector register.

**Expression**

```
D0.f64 = S0.f64 * S1.f64
```

**Notes**

- 0.5ULP precision, denormals are supported.

<!-- page 317 -->

#### V_MUL_DX9_ZERO_F32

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

#### V_MUL_F32

Opcode: 8

Multiply two floating point inputs and store the result into a vector register.

**Expression**

```
D0.f32 = S0.f32 * S1.f32
```

**Notes**

0.5ULP precision, denormals are supported.

#### V_MUL_I32_I24

Opcode: 9

Multiply two signed 24-bit integer inputs and store the result as a signed 32-bit integer into a vector register.

**Expression**

```
D0.i32 = 32'I(S0.i24) * 32'I(S1.i24)
```

**Notes**

This opcode is expected to be as efficient as basic single-precision opcodes since it utilizes the single-precision floating point multiplier. See also V_MUL_HI_I32_I24.

#### V_MUL_HI_I32_I24

Opcode: 10

<!-- page 318 -->

Multiply two signed 24-bit integer inputs and store the high 32 bits of the result as a signed 32-bit integer into a vector register.

**Expression**

```
D0.i32 = 32'I((64'I(S0.i24) * 64'I(S1.i24)) >> 32U)
```

**Notes**

See also V_MUL_I32_I24.

#### V_MUL_U32_U24

Opcode: 11

Multiply two unsigned 24-bit integer inputs and store the result as an unsigned 32-bit integer into a vector register.

**Expression**

```
D0.u32 = 32'U(S0.u24) * 32'U(S1.u24)
```

**Notes**

This opcode is expected to be as efficient as basic single-precision opcodes since it utilizes the single-precision floating point multiplier. See also V_MUL_HI_U32_U24.

#### V_MUL_HI_U32_U24

Opcode: 12

Multiply two unsigned 24-bit integer inputs and store the high 32 bits of the result as an unsigned 32-bit integer into a vector register.

**Expression**

```
D0.u32 = 32'U((64'U(S0.u24) * 64'U(S1.u24)) >> 32U)
```

**Notes**

See also V_MUL_U32_U24.

#### V_MIN_NUM_F64

Opcode: 13

Select the IEEE minimumNumber() of two double-precision float inputs and store the selected value into a vector register.

<!-- page 319 -->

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

#### V_MAX_NUM_F64

Opcode: 14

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

<!-- page 320 -->

**Notes**

IEEE compliant. Supports denormals, round mode, exception flags, saturation.

Denorm flushing for this operation is effectively controlled by the input denorm mode control: If input denorm mode is disabling denorm, the internal result of a min/max operation cannot be a denorm value, so output denorm mode is irrelevant. If input denorm mode is _enabling_ denorm, the internal min/max result can be a denorm and this operation outputs as a denorm regardless of output denorm mode.

#### V_MIN_I32

Opcode: 17

Select the minimum of two signed 32-bit integer inputs and store the selected value into a vector register.

**Expression**

```
D0.i32 = S0.i32 < S1.i32 ? S0.i32 : S1.i32
```

#### V_MAX_I32

Opcode: 18

Select the maximum of two signed 32-bit integer inputs and store the selected value into a vector register.

**Expression**

```
D0.i32 = S0.i32 >= S1.i32 ? S0.i32 : S1.i32
```

#### V_MIN_U32

Opcode: 19

Select the minimum of two unsigned 32-bit integer inputs and store the selected value into a vector register.

**Expression**

```
D0.u32 = S0.u32 < S1.u32 ? S0.u32 : S1.u32
```

#### V_MAX_U32

Opcode: 20

<!-- page 321 -->

Select the maximum of two unsigned 32-bit integer inputs and store the selected value into a vector register.

**Expression**

```
D0.u32 = S0.u32 >= S1.u32 ? S0.u32 : S1.u32
```

#### V_MIN_NUM_F32

Opcode: 21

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

#### V_MAX_NUM_F32

Opcode: 22

Select the IEEE maximumNumber() of two single-precision float inputs and store the selected value into a vector register.

A numeric argument is favoured over NaN when determining which argument to return.

<!-- page 322 -->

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

#### V_FMAC_F64

Opcode: 23

Multiply two double-precision float inputs and accumulate the result into the destination register using fused multiply add.

**Expression**

```
D0.f64 = fma(S0.f64, S1.f64, D0.f64)
```

#### V_LSHLREV_B32

Opcode: 24

Given a shift count in the _first_ vector input, calculate the logical shift left of the _second_ vector input and store the result into a vector register.

**Expression**

```
D0.u32 = (S1.u32 << S0[4 : 0].u32)
```

<!-- page 323 -->

**Notes**

DPP operates on the shift count, not the data being shifted.

#### V_LSHRREV_B32

Opcode: 25

Given a shift count in the _first_ vector input, calculate the logical shift right of the _second_ vector input and store the result into a vector register.

**Expression**

```
D0.u32 = (S1.u32 >> S0[4 : 0].u32)
```

**Notes**

DPP operates on the shift count, not the data being shifted.

#### V_ASHRREV_I32

Opcode: 26

Given a shift count in the _first_ vector input, calculate the arithmetic shift right (preserving sign bit) of the _second_ vector input and store the result into a vector register.

**Expression**

```
D0.i32 = (S1.i32 >> S0[4 : 0].u32)
```

**Notes**

DPP operates on the shift count, not the data being shifted.

#### V_AND_B32

Opcode: 27

Calculate bitwise AND on two vector inputs and store the result into a vector register.

**Expression**

```
D0.u32 = (S0.u32 & S1.u32)
```

**Notes**

Input and output modifiers not supported.

<!-- page 324 -->

#### V_OR_B32

Opcode: 28

Calculate bitwise OR on two vector inputs and store the result into a vector register.

**Expression**

```
D0.u32 = (S0.u32 | S1.u32)
```

**Notes**

Input and output modifiers not supported.

#### V_XOR_B32

Opcode: 29

Calculate bitwise XOR on two vector inputs and store the result into a vector register.

**Expression**

```
D0.u32 = (S0.u32 ^ S1.u32)
```

**Notes**

Input and output modifiers not supported.

#### V_XNOR_B32

Opcode: 30

Calculate bitwise XNOR on two vector inputs and store the result into a vector register.

**Expression**

```
D0.u32 = ~(S0.u32 ^ S1.u32)
```

**Notes**

Input and output modifiers not supported.

#### V_LSHLREV_B64

Opcode: 31

Given a shift count in the _first_ vector input, calculate the logical shift left of the _second_ vector input and store the result into a vector register.

**Expression**

<!-- page 325 -->

```
D0.u64 = (S1.u64 << S0[5 : 0].u32)
```

**Notes**

DPP operates on the shift count, not the data being shifted. Only one scalar broadcast constant is allowed.

#### V_ADD_CO_CI_U32

Opcode: 32

Add two unsigned 32-bit integer inputs and a bit from a carry-in mask, store the result into a vector register and store the carry-out mask into a scalar register.

**Expression**

```
tmp = 64'U(S0.u32) + 64'U(S1.u32) + VCC.u64[laneId].u64;
VCC.u64[laneId] = tmp >= 0x100000000ULL ? 1'1U : 1'0U;
// VCC is an UNSIGNED overflow/carry-out for V_ADD_CO_CI_U32.
D0.u32 = tmp.u32
```

**Notes**

In VOP3 the VCC destination may be an arbitrary SGPR-pair, and the VCC source comes from the SGPR-pair at S2.u.

Supports saturation (unsigned 32-bit integer domain).

#### V_SUB_CO_CI_U32

Opcode: 33

Subtract the second unsigned 32-bit integer input from the first input, subtract a bit from the carry-in mask, store the result into a vector register and store the carry-out mask into a scalar register.

**Expression**

```
tmp = S0.u32 - S1.u32 - VCC.u64[laneId].u32;
VCC.u64[laneId] = 64'U(S1.u32) + VCC.u64[laneId].u64 > 64'U(S0.u32) ? 1'1U : 1'0U;
// VCC is an UNSIGNED overflow/carry-out for V_SUB_CO_CI_U32.
D0.u32 = tmp.u32
```

**Notes**

In VOP3 the VCC destination may be an arbitrary SGPR-pair, and the VCC source comes from the SGPR-pair at S2.u.

Supports saturation (unsigned 32-bit integer domain).

<!-- page 326 -->

#### V_SUBREV_CO_CI_U32

Opcode: 34

Subtract the _first_ unsigned 32-bit integer input from the _second_ input, subtract a bit from the carry-in mask, store the result into a vector register and store the carry-out mask into a scalar register.

**Expression**

```
tmp = S1.u32 - S0.u32 - VCC.u64[laneId].u32;
VCC.u64[laneId] = 64'U(S0.u32) + VCC.u64[laneId].u64 > 64'U(S1.u32) ? 1'1U : 1'0U;
// VCC is an UNSIGNED overflow/carry-out for V_SUB_CO_CI_U32.
D0.u32 = tmp.u32
```

**Notes**

In VOP3 the VCC destination may be an arbitrary SGPR-pair, and the VCC source comes from the SGPR-pair at S2.u.

Supports saturation (unsigned 32-bit integer domain).

#### V_FMAMK_F64

Opcode: 35

Multiply a double-precision float input with a literal constant and add a second double-precision float input using fused multiply add, and store the result into a vector register.

**Expression**

```
D0.f64 = fma(S0.f64, SIMM64.f64, S1.f64)
```

**Notes**

This opcode cannot use the VOP3 encoding and cannot use input/output modifiers.

#### V_FMAAK_F64

Opcode: 36

Multiply two double-precision float inputs and add a literal constant using fused multiply add, and store the result into a vector register.

**Expression**

```
D0.f64 = fma(S0.f64, S1.f64, SIMM64.f64)
```

**Notes**

This opcode cannot use the VOP3 encoding and cannot use input/output modifiers.

<!-- page 327 -->

#### V_ADD_NC_U32

Opcode: 37

Add two unsigned 32-bit integer inputs and store the result into a vector register. No carry-in or carry-out support.

**Expression**

```
D0.u32 = S0.u32 + S1.u32
```

**Notes**

Supports saturation (unsigned 32-bit integer domain).

#### V_SUB_NC_U32

Opcode: 38

Subtract the second unsigned 32-bit integer input from the first input and store the result into a vector register. No carry-in or carry-out support.

**Expression**

```
D0.u32 = S0.u32 - S1.u32
```

**Notes**

Supports saturation (unsigned 32-bit integer domain).

#### V_SUBREV_NC_U32

Opcode: 39

Subtract the _first_ unsigned 32-bit integer input from the _second_ input and store the result into a vector register. No carry-in or carry-out support.

**Expression**

```
D0.u32 = S1.u32 - S0.u32
```

**Notes**

Supports saturation (unsigned 32-bit integer domain).

#### V_ADD_NC_U64

Opcode: 40

Add two unsigned 64-bit integer inputs and store the result into a vector register. No carry-in or carry-out

<!-- page 328 -->

support.

**Expression**

```
D0.u64 = S0.u64 + S1.u64
```

**Notes**

Supports saturation (unsigned 64-bit integer domain).

#### V_SUB_NC_U64

Opcode: 41

Subtract the second unsigned 64-bit integer input from the first input and store the result into a vector register. No carry-in or carry-out support.

**Expression**

```
D0.u64 = S0.u64 - S1.u64
```

**Notes**

Supports saturation (unsigned 64-bit integer domain).

#### V_MUL_U64

Opcode: 42

Multiply two unsigned 64-bit integer inputs and store the result into a vector register.

**Expression**

```
D0.u64 = S0.u64 * S1.u64
```

#### V_FMAC_F32

Opcode: 43

Multiply two single-precision float inputs and accumulate the result into the destination register using fused multiply add.

**Expression**

```
D0.f32 = fma(S0.f32, S1.f32, D0.f32)
```

<!-- page 329 -->

#### V_FMAMK_F32

Opcode: 44

Multiply a single-precision float input with a literal constant and add a second single-precision float input using fused multiply add, and store the result into a vector register.

**Expression**

```
D0.f32 = fma(S0.f32, SIMM32.f32, S1.f32)
```

**Notes**

This opcode cannot use the VOP3 encoding and cannot use input/output modifiers.

#### V_FMAAK_F32

Opcode: 45

Multiply two single-precision float inputs and add a literal constant using fused multiply add, and store the result into a vector register.

**Expression**

```
D0.f32 = fma(S0.f32, S1.f32, SIMM32.f32)
```

**Notes**

This opcode cannot use the VOP3 encoding and cannot use input/output modifiers.

#### V_CVT_PK_RTZ_F16_F32

Opcode: 47

Convert two single-precision float inputs to a packed half-precision float value using round toward zero semantics (ignore the current rounding mode), and store the result into a vector register.

**Expression**

```
prev_mode = ROUND_MODE;
ROUND_MODE = ROUND_TOWARD_ZERO;
tmp[15 : 0].f16 = f32_to_f16(S0.f32);
tmp[31 : 16].f16 = f32_to_f16(S1.f32);
D0 = tmp.b32;
ROUND_MODE = prev_mode;
// Round-toward-zero regardless of current round mode setting in hardware.
```

**Notes**

<!-- page 330 -->

#### V_MIN_NUM_F16

Opcode: 48

Select the IEEE minimumNumber() of two half-precision float inputs and store the selected value into a vector register.

A numeric argument is favoured over NaN when determining which argument to return.

**Expression**

```
if (isSignalNAN(64'F(S0.f16)) || isSignalNAN(64'F(S1.f16))) then
    TRAPSTS.INVALID = 1
endif;
if (isNAN(64'F(S0.f16)) && isNAN(64'F(S1.f16))) then
    D0.f16 = 16'F(cvtToQuietNAN(64'F(S0.f16)))
elsif isNAN(64'F(S0.f16)) then
    D0.f16 = S1.f16
elsif isNAN(64'F(S1.f16)) then
    D0.f16 = S0.f16
elsif ((S0.f16 < S1.f16) || ((abs(S0.f16) == 16'0.0) && (abs(S1.f16) == 16'0.0) && sign(S0.f16) &&
!sign(S1.f16))) then
    // NOTE: -0<+0 is TRUE in this comparison
    D0.f16 = S0.f16
else
    D0.f16 = S1.f16
endif
```

**Notes**

IEEE compliant. Supports denormals, round mode, exception flags, saturation.

Denorm flushing for this operation is effectively controlled by the input denorm mode control: If input denorm mode is disabling denorm, the internal result of a min/max operation cannot be a denorm value, so output denorm mode is irrelevant. If input denorm mode is _enabling_ denorm, the internal min/max result can be a denorm and this operation outputs as a denorm regardless of output denorm mode.

#### V_MAX_NUM_F16

Opcode: 49

Select the IEEE maximumNumber() of two half-precision float inputs and store the selected value into a vector register.

A numeric argument is favoured over NaN when determining which argument to return.

**Expression**

```
if (isSignalNAN(64'F(S0.f16)) || isSignalNAN(64'F(S1.f16))) then
    TRAPSTS.INVALID = 1
endif;
if (isNAN(64'F(S0.f16)) && isNAN(64'F(S1.f16))) then
    D0.f16 = 16'F(cvtToQuietNAN(64'F(S0.f16)))
elsif isNAN(64'F(S0.f16)) then
    D0.f16 = S1.f16
elsif isNAN(64'F(S1.f16)) then
    D0.f16 = S0.f16
elsif ((S0.f16 > S1.f16) || ((abs(S0.f16) == 16'0.0) && (abs(S1.f16) == 16'0.0) && !sign(S0.f16) &&
sign(S1.f16))) then
    // NOTE: +0>-0 is TRUE in this comparison
    D0.f16 = S0.f16
else
    D0.f16 = S1.f16
endif
```

<!-- page 331 -->

**Notes**

IEEE compliant. Supports denormals, round mode, exception flags, saturation.

Denorm flushing for this operation is effectively controlled by the input denorm mode control: If input denorm mode is disabling denorm, the internal result of a min/max operation cannot be a denorm value, so output denorm mode is irrelevant. If input denorm mode is enabling denorm, the internal min/max result can be a denorm and this operation outputs as a denorm regardless of output denorm mode.

#### V_ADD_F16

Opcode: 50

Add two floating point inputs and store the result into a vector register.

**Expression**

```
D0.f16 = S0.f16 + S1.f16
```

**Notes**

0.5ULP precision. Supports denormals, round mode, exception flags and saturation.

#### V_SUB_F16

Opcode: 51

Subtract the second floating point input from the first input and store the result into a vector register.

**Expression**

```
D0.f16 = S0.f16 - S1.f16
```

**Notes**

0.5ULP precision. Supports denormals, round mode, exception flags and saturation.

#### V_SUBREV_F16

Opcode: 52

<!-- page 332 -->

Subtract the _first_ floating point input from the _second_ input and store the result into a vector register.

**Expression**

```
D0.f16 = S1.f16 - S0.f16
```

**Notes**

0.5ULP precision. Supports denormals, round mode, exception flags and saturation.

#### V_MUL_F16

Opcode: 53

Multiply two floating point inputs and store the result into a vector register.

**Expression**

```
D0.f16 = S0.f16 * S1.f16
```

**Notes**

0.5ULP precision. Supports denormals, round mode, exception flags and saturation.

#### V_FMAC_F16

Opcode: 54

Multiply two half-precision float inputs and accumulate the result into the destination register using fused multiply add.

**Expression**

```
D0.f16 = fma(S0.f16, S1.f16, D0.f16)
```

**Notes**

0.5ULP precision. Supports denormals, round mode, exception flags and saturation.

#### V_FMAMK_F16

Opcode: 55

Multiply a half-precision float input with a literal constant and add a second half-precision float input using fused multiply add, and store the result into a vector register.

**Expression**

<!-- page 333 -->

```
D0.f16 = fma(S0.f16, SIMM16.f16, S1.f16)
```

**Notes**

This opcode cannot use the VOP3 encoding and cannot use input/output modifiers.

#### V_FMAAK_F16

Opcode: 56

Multiply two half-precision float inputs and add a literal constant using fused multiply add, and store the result into a vector register.

**Expression**

```
D0.f16 = fma(S0.f16, S1.f16, SIMM16.f16)
```

**Notes**

This opcode cannot use the VOP3 encoding and cannot use input/output modifiers.

#### V_LDEXP_F16

Opcode: 59

Multiply the first input, a floating point value, by an integral power of 2 specified in the second input, a signed integer value, and store the floating point result into a vector register.

**Expression**

```
D0.f16 = S0.f16 * 16'F(2.0F ** 32'I(S1.i16))
```

**Notes**

Compare with the ldexp() function in C.

#### V_PK_FMAC_F16

Opcode: 60

Multiply two packed half-precision float inputs component-wise and accumulate the result into the destination register using fused multiply add.

**Expression**

```
declare tmp : 32'B;
tmp[15 : 0].f16 = fma(S0[15 : 0].f16, S1[15 : 0].f16, D0[15 : 0].f16);
tmp[31 : 16].f16 = fma(S0[31 : 16].f16, S1[31 : 16].f16, D0[31 : 16].f16);
D0.b32 = tmp
```

<!-- page 334 -->

**Notes**

VOP2 version of V_PK_FMA_F16 with third source VGPR address is the destination.

### 15.7.1. VOP2 using VOP3 or VOP3SD encoding

Instructions in this format may also be encoded as VOP3. VOP3 allows access to the extra control bits (e.g. ABS, OMOD) at the expense of a larger instruction word. The VOP3 opcode is: VOP2 opcode + 0x100.

![](images/x352.png)

![](images/x354.png)
