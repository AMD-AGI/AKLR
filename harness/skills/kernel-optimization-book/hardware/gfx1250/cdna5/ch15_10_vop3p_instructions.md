<!-- page 435 -->

## 15.10. VOP3P Instructions

![](images/x356.png)

#### V_PK_MAD_I16

Opcode: 0

Multiply two packed signed 16-bit integer inputs component-wise, add a packed signed 16-bit integer value from a third input component-wise, and store the result into a vector register.

**Expression**

```
declare tmp : 32'B;
tmp[15 : 0].i16 = S0[15 : 0].i16 * S1[15 : 0].i16 + S2[15 : 0].i16;
tmp[31 : 16].i16 = S0[31 : 16].i16 * S1[31 : 16].i16 + S2[31 : 16].i16;
D0.b32 = tmp
```

#### V_PK_MUL_LO_U16

Opcode: 1

Multiply two packed unsigned 16-bit integer inputs component-wise and store the low bits of each resulting component into a vector register.

**Expression**

```
declare tmp : 32'B;
tmp[15 : 0].u16 = S0[15 : 0].u16 * S1[15 : 0].u16;
tmp[31 : 16].u16 = S0[31 : 16].u16 * S1[31 : 16].u16;
D0.b32 = tmp
```

#### V_PK_ADD_I16

Opcode: 2

Add two packed signed 16-bit integer inputs component-wise and store the result into a vector register. No carry-in or carry-out support.

**Expression**

```
declare tmp : 32'B;
tmp[15 : 0].i16 = S0[15 : 0].i16 + S1[15 : 0].i16;
tmp[31 : 16].i16 = S0[31 : 16].i16 + S1[31 : 16].i16;
D0.b32 = tmp
```

<!-- page 436 -->

#### V_PK_SUB_I16

Opcode: 3

Subtract the second packed signed 16-bit integer input from the first input component-wise and store the result into a vector register. No carry-in or carry-out support.

**Expression**

```
declare tmp : 32'B;
tmp[15 : 0].i16 = S0[15 : 0].i16 - S1[15 : 0].i16;
tmp[31 : 16].i16 = S0[31 : 16].i16 - S1[31 : 16].i16;
D0.b32 = tmp
```

#### V_PK_LSHLREV_B16

Opcode: 4

Given a packed shift count in the _first_ vector input, calculate the component-wise logical shift left of the _second_ packed vector input and store the result into a vector register.

**Expression**

```
tmp[31 : 16].u16 = (S1[31 : 16].u16 << S0.u32[19 : 16].u32);
tmp[15 : 0].u16 = (S1[15 : 0].u16 << S0.u32[3 : 0].u32);
D0.b32 = tmp.b32
```

#### V_PK_LSHRREV_B16

Opcode: 5

Given a packed shift count in the _first_ vector input, calculate the component-wise logical shift right of the _second_ packed vector input and store the result into a vector register.

**Expression**

```
tmp[31 : 16].u16 = (S1[31 : 16].u16 >> S0.u32[19 : 16].u32);
tmp[15 : 0].u16 = (S1[15 : 0].u16 >> S0.u32[3 : 0].u32);
D0.b32 = tmp.b32
```

#### V_PK_ASHRREV_I16

Opcode: 6

Given a packed shift count in the _first_ vector input, calculate the component-wise arithmetic shift right (preserving sign bit) of the _second_ packed vector input and store the result into a vector register.

**Expression**

```
tmp[31 : 16].i16 = (S1[31 : 16].i16 >> S0.u32[19 : 16].u32);
tmp[15 : 0].i16 = (S1[15 : 0].i16 >> S0.u32[3 : 0].u32);
D0.b32 = tmp.b32
```

<!-- page 437 -->

#### V_PK_MAX_I16

Opcode: 7

Select the component-wise maximum of two packed signed 16-bit integer inputs and store the selected values into a vector register.

**Expression**

```
declare tmp : 32'B;
tmp[15 : 0].i16 = S0[15 : 0].i16 >= S1[15 : 0].i16 ? S0[15 : 0].i16 : S1[15 : 0].i16;
tmp[31 : 16].i16 = S0[31 : 16].i16 >= S1[31 : 16].i16 ? S0[31 : 16].i16 : S1[31 : 16].i16;
D0.b32 = tmp
```

#### V_PK_MIN_I16

Opcode: 8

Select the component-wise minimum of two packed signed 16-bit integer inputs and store the selected values into a vector register.

**Expression**

```
declare tmp : 32'B;
tmp[15 : 0].i16 = S0[15 : 0].i16 < S1[15 : 0].i16 ? S0[15 : 0].i16 : S1[15 : 0].i16;
tmp[31 : 16].i16 = S0[31 : 16].i16 < S1[31 : 16].i16 ? S0[31 : 16].i16 : S1[31 : 16].i16;
D0.b32 = tmp
```

#### V_PK_MAD_U16

Opcode: 9

Multiply two packed unsigned 16-bit integer inputs component-wise, add a packed unsigned 16-bit integer value from a third input component-wise, and store the result into a vector register.

**Expression**

```
declare tmp : 32'B;
tmp[15 : 0].u16 = S0[15 : 0].u16 * S1[15 : 0].u16 + S2[15 : 0].u16;
tmp[31 : 16].u16 = S0[31 : 16].u16 * S1[31 : 16].u16 + S2[31 : 16].u16;
D0.b32 = tmp
```

#### V_PK_ADD_U16

Opcode: 10

<!-- page 438 -->

Add two packed unsigned 16-bit integer inputs component-wise and store the result into a vector register. No carry-in or carry-out support.

**Expression**

```
declare tmp : 32'B;
tmp[15 : 0].u16 = S0[15 : 0].u16 + S1[15 : 0].u16;
tmp[31 : 16].u16 = S0[31 : 16].u16 + S1[31 : 16].u16;
D0.b32 = tmp
```

#### V_PK_SUB_U16

Opcode: 11

Subtract the second packed unsigned 16-bit integer input from the first input component-wise and store the result into a vector register. No carry-in or carry-out support.

**Expression**

```
declare tmp : 32'B;
tmp[15 : 0].u16 = S0[15 : 0].u16 - S1[15 : 0].u16;
tmp[31 : 16].u16 = S0[31 : 16].u16 - S1[31 : 16].u16;
D0.b32 = tmp
```

#### V_PK_MAX_U16

Opcode: 12

Select the component-wise maximum of two packed unsigned 16-bit integer inputs and store the selected values into a vector register.

**Expression**

```
declare tmp : 32'B;
tmp[15 : 0].u16 = S0[15 : 0].u16 >= S1[15 : 0].u16 ? S0[15 : 0].u16 : S1[15 : 0].u16;
tmp[31 : 16].u16 = S0[31 : 16].u16 >= S1[31 : 16].u16 ? S0[31 : 16].u16 : S1[31 : 16].u16;
D0.b32 = tmp
```

#### V_PK_MIN_U16

Opcode: 13

Select the component-wise minimum of two packed unsigned 16-bit integer inputs and store the selected values into a vector register.

**Expression**

```
declare tmp : 32'B;
tmp[15 : 0].u16 = S0[15 : 0].u16 < S1[15 : 0].u16 ? S0[15 : 0].u16 : S1[15 : 0].u16;
tmp[31 : 16].u16 = S0[31 : 16].u16 < S1[31 : 16].u16 ? S0[31 : 16].u16 : S1[31 : 16].u16;
D0.b32 = tmp
```

<!-- page 439 -->

#### V_PK_FMA_F16

Opcode: 14

Multiply two packed half-precision float inputs component-wise and add a third input component-wise using fused multiply add, and store the result into a vector register.

**Expression**

```
declare tmp : 32'B;
tmp[15 : 0].f16 = fma(S0[15 : 0].f16, S1[15 : 0].f16, S2[15 : 0].f16);
tmp[31 : 16].f16 = fma(S0[31 : 16].f16, S1[31 : 16].f16, S2[31 : 16].f16);
D0.b32 = tmp
```

#### V_PK_ADD_F16

Opcode: 15

Add two packed half-precision float inputs component-wise and store the result into a vector register. No carry-in or carry-out support.

**Expression**

```
declare tmp : 32'B;
tmp[15 : 0].f16 = S0[15 : 0].f16 + S1[15 : 0].f16;
tmp[31 : 16].f16 = S0[31 : 16].f16 + S1[31 : 16].f16;
D0.b32 = tmp
```

#### V_PK_MUL_F16

Opcode: 16

Multiply two packed half-precision float inputs component-wise and store the result into a vector register.

**Expression**

```
declare tmp : 32'B;
tmp[15 : 0].f16 = S0[15 : 0].f16 * S1[15 : 0].f16;
tmp[31 : 16].f16 = S0[31 : 16].f16 * S1[31 : 16].f16;
D0.b32 = tmp
```

#### V_PK_FMA_BF16

Opcode: 17

Multiply two packed BF16 float inputs component-wise and add a third input component-wise using fused

<!-- page 440 -->

multiply add, and store the result into a vector register.

**Expression**

```
declare tmp : 32'B;
tmp[15 : 0].bf16 = fma(S0[15 : 0].bf16, S1[15 : 0].bf16, S2[15 : 0].bf16);
tmp[31 : 16].bf16 = fma(S0[31 : 16].bf16, S1[31 : 16].bf16, S2[31 : 16].bf16);
D0.b32 = tmp
```

#### V_PK_ADD_MAX_I16

Opcode: 20

Add two packed signed 16-bit integer inputs component-wise with clamping enabled, then select the maximum of those values and the third packed input. Store the selected packed values into a vector register.

**Expression**

```
declare tmp : 32'B;
tmp[15 : 0].i16 = v_max_i16(v_add_nc_i16(S0[15 : 0].i16, S1[15 : 0].i16), S2[15 : 0].i16);
tmp[31 : 16].i16 = v_max_i16(v_add_nc_i16(S0[31 : 16].i16, S1[31 : 16].i16), S2[31 : 16].i16);
D0.b32 = tmp
```

**Notes**

The result of addition is clamped, ignoring the setting of the CLAMP bit. The CLAMP bit is used to control RELU of the final result.

#### V_PK_ADD_MAX_U16

Opcode: 21

Add two packed unsigned 16-bit integer inputs component-wise with clamping enabled, then select the maximum of those values and the third packed input. Store the selected packed values into a vector register.

**Expression**

```
declare tmp : 32'B;
tmp[15 : 0].u16 = v_max_u16(v_add_nc_u16(S0[15 : 0].u16, S1[15 : 0].u16), S2[15 : 0].u16);
tmp[31 : 16].u16 = v_max_u16(v_add_nc_u16(S0[31 : 16].u16, S1[31 : 16].u16), S2[31 : 16].u16);
D0.b32 = tmp
```

**Notes**

The result of addition is clamped, ignoring the setting of the CLAMP bit. The CLAMP bit is used to control RELU of the final result.

<!-- page 441 -->

#### V_DOT4_I32_IU8

Opcode: 22

Compute the dot product of two packed 4-D signed or unsigned 8-bit integer inputs in the signed 32-bit integer domain, add a signed 32-bit integer value from the third input and store the result into a vector register.

The NEG modifier is used to specify whether each input is signed or unsigned: 0=unsigned input, 1=signed input.

**Expression**

```
declare A : 32'I[4];
declare B : 32'I[4];
// Figure out whether inputs are signed/unsigned.
for i in 0 : 3 do
    A8 = S0[i * 8 + 7 : i * 8];
    B8 = S1[i * 8 + 7 : i * 8];
    A[i] = NEG[0].u1 ? 32'I(signext(A8.i8)) : 32'I(32'U(A8.u8));
    B[i] = NEG[1].u1 ? 32'I(signext(B8.i8)) : 32'I(32'U(B8.u8))
endfor;
C = S2.i32;
// Signed multiplier/adder. Extend unsigned inputs with leading 0.
tmp = C.i32;
tmp += A[0] * B[0];
tmp += A[1] * B[1];
tmp += A[2] * B[2];
tmp += A[3] * B[3];
D0.i32 = tmp
```

**Notes**

This opcode does not depend on the inference or deep learning features being enabled.

#### V_DOT4_U32_U8

Opcode: 23

Compute the dot product of two packed 4-D unsigned 8-bit integer inputs in the unsigned 32-bit integer domain, add an unsigned 32-bit integer value from the third input and store the result into a vector register.

**Expression**

```
tmp = S2.u32;
tmp += u8_to_u32(S0[7 : 0].u8) * u8_to_u32(S1[7 : 0].u8);
tmp += u8_to_u32(S0[15 : 8].u8) * u8_to_u32(S1[15 : 8].u8);
tmp += u8_to_u32(S0[23 : 16].u8) * u8_to_u32(S1[23 : 16].u8);
tmp += u8_to_u32(S0[31 : 24].u8) * u8_to_u32(S1[31 : 24].u8);
D0.u32 = tmp
```

**Notes**

This opcode does not depend on the inference or deep learning features being enabled.

<!-- page 442 -->

#### V_DOT8_I32_IU4

Opcode: 24

Compute the dot product of two packed 8-D signed or unsigned 4-bit integer inputs in the signed 32-bit integer domain, add a signed 32-bit integer value from the third input and store the result into a vector register.

The NEG modifier is used to specify whether each input is signed or unsigned: 0=unsigned input, 1=signed input.

**Expression**

```
declare A : 32'I[8];
declare B : 32'I[8];
// Figure out whether inputs are signed/unsigned.
for i in 0 : 7 do
    A4 = S0[i * 4 + 3 : i * 4];
    B4 = S1[i * 4 + 3 : i * 4];
    A[i] = NEG[0].u1 ? 32'I(signext(A4.i4)) : 32'I(32'U(A4.u4));
    B[i] = NEG[1].u1 ? 32'I(signext(B4.i4)) : 32'I(32'U(B4.u4))
endfor;
C = S2.i32;
// Signed multiplier/adder. Extend unsigned inputs with leading 0.
tmp = C.i32;
tmp += A[0] * B[0];
tmp += A[1] * B[1];
tmp += A[2] * B[2];
tmp += A[3] * B[3];
tmp += A[4] * B[4];
tmp += A[5] * B[5];
tmp += A[6] * B[6];
tmp += A[7] * B[7];
D0.i32 = tmp
```

#### V_DOT8_U32_U4

Opcode: 25

Compute the dot product of two packed 8-D unsigned 4-bit integer inputs in the unsigned 32-bit integer domain, add an unsigned 32-bit integer value from the third input and store the result into a vector register.

**Expression**

```
tmp = S2.u32;
tmp += u4_to_u32(S0[3 : 0].u4) * u4_to_u32(S1[3 : 0].u4);
tmp += u4_to_u32(S0[7 : 4].u4) * u4_to_u32(S1[7 : 4].u4);
tmp += u4_to_u32(S0[11 : 8].u4) * u4_to_u32(S1[11 : 8].u4);
tmp += u4_to_u32(S0[15 : 12].u4) * u4_to_u32(S1[15 : 12].u4);
tmp += u4_to_u32(S0[19 : 16].u4) * u4_to_u32(S1[19 : 16].u4);
tmp += u4_to_u32(S0[23 : 20].u4) * u4_to_u32(S1[23 : 20].u4);
tmp += u4_to_u32(S0[27 : 24].u4) * u4_to_u32(S1[27 : 24].u4);
tmp += u4_to_u32(S0[31 : 28].u4) * u4_to_u32(S1[31 : 28].u4);
D0.u32 = tmp
```

<!-- page 443 -->

#### V_PK_MIN_NUM_F16

Opcode: 27

Select the component-wise IEEE minimumNumber() of two packed half-precision float inputs and store the selected values into a vector register.

A numeric argument is favoured over NaN when determining which argument to return.

**Expression**

```
declare tmp : 32'B;
tmp[15 : 0].f16 = v_min_num_f16(S0[15 : 0].f16, S1[15 : 0].f16);
tmp[31 : 16].f16 = v_min_num_f16(S0[31 : 16].f16, S1[31 : 16].f16);
D0.b32 = tmp
```

#### V_PK_MAX_NUM_F16

Opcode: 28

Select the component-wise IEEE maximumNumber() of two packed half-precision float inputs and store the selected values into a vector register.

A numeric argument is favoured over NaN when determining which argument to return.

**Expression**

```
declare tmp : 32'B;
tmp[15 : 0].f16 = v_max_num_f16(S0[15 : 0].f16, S1[15 : 0].f16);
tmp[31 : 16].f16 = v_max_num_f16(S0[31 : 16].f16, S1[31 : 16].f16);
D0.b32 = tmp
```

#### V_PK_MINIMUM_F16

Opcode: 29

Select the component-wise IEEE minimum() of two packed half-precision float inputs and store the selected values into a vector register.

A signaling NaN in either argument is propagated to the result.

**Expression**

```
declare tmp : 32'B;
tmp[15 : 0].f16 = v_minimum_f16(S0[15 : 0].f16, S1[15 : 0].f16);
tmp[31 : 16].f16 = v_minimum_f16(S0[31 : 16].f16, S1[31 : 16].f16);
D0.b32 = tmp
```

<!-- page 444 -->

#### V_PK_MAXIMUM_F16

Opcode: 30

Select the component-wise IEEE maximum() of two packed half-precision float inputs and store the selected values into a vector register.

A signaling NaN in either argument is propagated to the result.

**Expression**

```
declare tmp : 32'B;
tmp[15 : 0].f16 = v_maximum_f16(S0[15 : 0].f16, S1[15 : 0].f16);
tmp[31 : 16].f16 = v_maximum_f16(S0[31 : 16].f16, S1[31 : 16].f16);
D0.b32 = tmp
```

#### V_PK_FMA_F32

Opcode: 31

Multiply two packed single-precision float inputs component-wise and add a third input component-wise using fused multiply add, and store the result into a vector register.

**Expression**

```
declare tmp : 64'B;
tmp[31 : 0].f32 = fma(S0[31 : 0].f32, S1[31 : 0].f32, S2[31 : 0].f32);
tmp[63 : 32].f32 = fma(S0[63 : 32].f32, S1[63 : 32].f32, S2[63 : 32].f32);
D0.b64 = tmp
```

#### V_FMA_MIX_F32

Opcode: 32

Multiply two inputs and add a third input using fused multiply add where the inputs are a mix of half-precision float and single-precision float values. Store the result into a vector register.

Size and location of the three inputs are controlled by { OPSEL_HI[i], OPSEL[i] }: 0=src[31:0], 1=src[31:0], 2=src[15:0], 3=src[31:16]. For MIX opcodes the NEG_HI instruction field acts as an absolute-value modifier for the three inputs.

**Expression**

```
declare in : 32'F[3];
declare S : 32'B[3];
for i in 0 : 2 do
    if !OPSEL_HI.u3[i] then
        in[i] = S[i].f32
    elsif OPSEL.u3[i] then
        in[i] = f16_to_f32(S[i][31 : 16].f16)
    else
        in[i] = f16_to_f32(S[i][15 : 0].f16)
    endif
endfor;
D0[31 : 0].f32 = fma(in[0], in[1], in[2])
```

<!-- page 445 -->

#### V_FMA_MIXLO_F16

Opcode: 33

Multiply two inputs and add a third input using fused multiply add where the inputs are a mix of half-precision float and single-precision float values. Convert the result to a half-precision float. Store the result into the low bits of a vector register.

Size and location of the three inputs are controlled by { OPSEL_HI[i], OPSEL[i] }: 0=src[31:0], 1=src[31:0], 2=src[15:0], 3=src[31:16]. For MIX opcodes the NEG_HI instruction field acts as an absolute-value modifier for the three inputs.

**Expression**

```
declare in : 32'F[3];
declare S : 32'B[3];
for i in 0 : 2 do
    if !OPSEL_HI.u3[i] then
        in[i] = S[i].f32
    elsif OPSEL.u3[i] then
        in[i] = f16_to_f32(S[i][31 : 16].f16)
    else
        in[i] = f16_to_f32(S[i][15 : 0].f16)
    endif
endfor;
D0[15 : 0].f16 = f32_to_f16(fma(in[0], in[1], in[2]))
```

#### V_FMA_MIXHI_F16

Opcode: 34

Multiply two inputs and add a third input using fused multiply add where the inputs are a mix of half-precision float and single-precision float values. Convert the result to a half-precision float. Store the result into the high bits of a vector register.

Size and location of the three inputs are controlled by { OPSEL_HI[i], OPSEL[i] }: 0=src[31:0], 1=src[31:0], 2=src[15:0], 3=src[31:16]. For MIX opcodes the NEG_HI instruction field acts as an absolute-value modifier for the three inputs.

**Expression**

```
declare in : 32'F[3];
declare S : 32'B[3];
for i in 0 : 2 do
    if !OPSEL_HI.u3[i] then
        in[i] = S[i].f32
    elsif OPSEL.u3[i] then
        in[i] = f16_to_f32(S[i][31 : 16].f16)
    else
        in[i] = f16_to_f32(S[i][15 : 0].f16)
    endif
endfor;
D0[31 : 16].f16 = f32_to_f16(fma(in[0], in[1], in[2]))
```

<!-- page 446 -->

#### V_PK_ADD_BF16

Opcode: 35

Add two packed BF16 float inputs component-wise and store the result into a vector register. No carry-in or carry-out support.

**Expression**

```
declare tmp : 32'B;
tmp[15 : 0].bf16 = S0[15 : 0].bf16 + S1[15 : 0].bf16;
tmp[31 : 16].bf16 = S0[31 : 16].bf16 + S1[31 : 16].bf16;
D0.b32 = tmp
```

#### V_PK_MUL_F32

Opcode: 40

Multiply two packed single-precision float inputs component-wise and store the result into a vector register.

**Expression**

```
declare tmp : 64'B;
tmp[31 : 0].f32 = S0[31 : 0].f32 * S1[31 : 0].f32;
tmp[63 : 32].f32 = S0[63 : 32].f32 * S1[63 : 32].f32;
D0.b64 = tmp
```

#### V_PK_ADD_F32

Opcode: 41

Add two packed single-precision float inputs component-wise and store the result into a vector register. No carry-in or carry-out support.

**Expression**

```
declare tmp : 64'B;
tmp[31 : 0].f32 = S0[31 : 0].f32 + S1[31 : 0].f32;
tmp[63 : 32].f32 = S0[63 : 32].f32 + S1[63 : 32].f32;
D0.b64 = tmp
```

<!-- page 447 -->

#### V_PK_MUL_BF16

Opcode: 42

Multiply two packed BF16 float inputs component-wise and store the result into a vector register.

**Expression**

```
declare tmp : 32'B;
tmp[15 : 0].bf16 = S0[15 : 0].bf16 * S1[15 : 0].bf16;
tmp[31 : 16].bf16 = S0[31 : 16].bf16 * S1[31 : 16].bf16;
D0.b32 = tmp
```

#### V_PK_MIN_NUM_BF16

Opcode: 43

Select the component-wise IEEE minimumNumber() of two packed BF16 float inputs and store the selected values into a vector register.

A numeric argument is favoured over NaN when determining which argument to return.

**Expression**

```
declare tmp : 32'B;
tmp[15 : 0].bf16 = v_min_num_bf16(S0[15 : 0].bf16, S1[15 : 0].bf16);
tmp[31 : 16].bf16 = v_min_num_bf16(S0[31 : 16].bf16, S1[31 : 16].bf16);
D0.b32 = tmp
```

#### V_PK_MAX_NUM_BF16

Opcode: 44

Select the component-wise IEEE maximumNumber() of two packed BF16 float inputs and store the selected values into a vector register.

A numeric argument is favoured over NaN when determining which argument to return.

**Expression**

```
declare tmp : 32'B;
tmp[15 : 0].bf16 = v_max_num_bf16(S0[15 : 0].bf16, S1[15 : 0].bf16);
tmp[31 : 16].bf16 = v_max_num_bf16(S0[31 : 16].bf16, S1[31 : 16].bf16);
D0.b32 = tmp
```

#### V_PK_ADD_MIN_I16

Opcode: 45

Add two packed signed 16-bit integer inputs component-wise with clamping enabled, then select the minimum of those values and the third packed input. Store the selected packed values into a vector register.

<!-- page 448 -->

**Expression**

```
declare tmp : 32'B;
tmp[15 : 0].i16 = v_min_i16(v_add_nc_i16(S0[15 : 0].i16, S1[15 : 0].i16), S2[15 : 0].i16);
tmp[31 : 16].i16 = v_min_i16(v_add_nc_i16(S0[31 : 16].i16, S1[31 : 16].i16), S2[31 : 16].i16);
D0.b32 = tmp
```

**Notes**

The result of addition is clamped, ignoring the setting of the CLAMP bit. The CLAMP bit is used to control RELU of the final result.

#### V_PK_ADD_MIN_U16

Opcode: 46

Add two packed unsigned 16-bit integer inputs component-wise with clamping enabled, then select the minimum of those values and the third packed input. Store the selected packed values into a vector register.

**Expression**

```
declare tmp : 32'B;
tmp[15 : 0].u16 = v_min_u16(v_add_nc_u16(S0[15 : 0].u16, S1[15 : 0].u16), S2[15 : 0].u16);
tmp[31 : 16].u16 = v_min_u16(v_add_nc_u16(S0[31 : 16].u16, S1[31 : 16].u16), S2[31 : 16].u16);
D0.b32 = tmp
```

**Notes**

The result of addition is clamped, ignoring the setting of the CLAMP bit. The CLAMP bit is used to control RELU of the final result.

#### V_PK_MAX3_I16

Opcode: 47

Select the component-wise maximum of three packed signed 16-bit integer inputs and store the selected values into a vector register.

**Expression**

```
declare tmp : 32'B;
tmp[15 : 0].i16 = v_max_i16(v_max_i16(S0[15 : 0].i16, S1[15 : 0].i16), S2[15 : 0].i16);
tmp[31 : 16].i16 = v_max_i16(v_max_i16(S0[31 : 16].i16, S1[31 : 16].i16), S2[31 : 16].i16);
D0.b32 = tmp
```

**Notes**

If the instruction CLAMP bit is set then RELU clamping is performed; a negative result is clamped to 0.

<!-- page 449 -->

#### V_PK_MAX3_U16

Opcode: 48

Select the component-wise maximum of three packed unsigned 16-bit integer inputs and store the selected values into a vector register.

**Expression**

```
declare tmp : 32'B;
tmp[15 : 0].u16 = v_max_u16(v_max_u16(S0[15 : 0].u16, S1[15 : 0].u16), S2[15 : 0].u16);
tmp[31 : 16].u16 = v_max_u16(v_max_u16(S0[31 : 16].u16, S1[31 : 16].u16), S2[31 : 16].u16);
D0.b32 = tmp
```

#### V_PK_MIN3_I16

Opcode: 49

Select the component-wise minimum of three packed signed 16-bit integer inputs and store the selected values into a vector register.

**Expression**

```
declare tmp : 32'B;
tmp[15 : 0].i16 = v_min_i16(v_min_i16(S0[15 : 0].i16, S1[15 : 0].i16), S2[15 : 0].i16);
tmp[31 : 16].i16 = v_min_i16(v_min_i16(S0[31 : 16].i16, S1[31 : 16].i16), S2[31 : 16].i16);
D0.b32 = tmp
```

**Notes**

If the instruction CLAMP bit is set then RELU clamping is performed; a negative result is clamped to 0.

#### V_PK_MIN3_U16

Opcode: 50

Select the component-wise minimum of three packed unsigned 16-bit integer inputs and store the selected values into a vector register.

**Expression**

```
declare tmp : 32'B;
tmp[15 : 0].u16 = v_min_u16(v_min_u16(S0[15 : 0].u16, S1[15 : 0].u16), S2[15 : 0].u16);
tmp[31 : 16].u16 = v_min_u16(v_min_u16(S0[31 : 16].u16, S1[31 : 16].u16), S2[31 : 16].u16);
D0.b32 = tmp
```

#### V_WMMA_F32_16X16X128_F8F6F4

Opcode: 51

<!-- page 450 -->

Multiply the 16x128 matrix in the first input by the 128x16 matrix in the second input and add the 16x16 matrix in the third input using fused multiply add. Store the resulting matrix into vector registers.

```
D = A (16x128) * B (128x16) + C (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrix A may be one of several small float formats determined by OPSEL. Matrix B may be one of several small float formats determined by OPSEL_HI. The formats are selected via the following table:

|Value|Format|
|---|---|
|0|FP8 E4M3|
|1|FP8 E5M2|
|2|FP6 E2M3|
|3|FP6 E3M2|
|4|FP4 E2M1|

Matrices C and D are single-precision float format.

**Notes**

OPSEL[2:0] and OPSEL_HI[2:0] are overridden to control the A and B matrix formats. NEG[1:0] and NEG_HI[1:0] must be zero. NEG[2] may be used to negate matrix C and NEG_HI[2] may be used to take the _absolute value_ of matrix C. CLAMP and OMOD are not supported. Round toward nearest even semantics.

#### V_PK_MINIMUM3_F16

Opcode: 54

Select the component-wise IEEE minimum() of three half-precision float inputs and store the selected values into a vector register.

A signaling NaN in either argument is propagated to the result.

**Expression**

```
declare tmp : 32'B;
tmp[15 : 0].f16 = v_minimum3_f16(S0[15 : 0].f16, S1[15 : 0].f16, S2[15 : 0].f16);
tmp[31 : 16].f16 = v_minimum3_f16(S0[31 : 16].f16, S1[31 : 16].f16, S2[31 : 16].f16);
D0.b32 = tmp
```

#### V_PK_MAXIMUM3_F16

Opcode: 55

Select the component-wise IEEE maximum() of three half-precision float inputs and store the selected values into a vector register.

<!-- page 451 -->

A signaling NaN in either argument is propagated to the result.

**Expression**

```
declare tmp : 32'B;
tmp[15 : 0].f16 = v_maximum3_f16(S0[15 : 0].f16, S1[15 : 0].f16, S2[15 : 0].f16);
tmp[31 : 16].f16 = v_maximum3_f16(S0[31 : 16].f16, S1[31 : 16].f16, S2[31 : 16].f16);
D0.b32 = tmp
```

#### V_PK_MIN3_NUM_F16

Opcode: 56

Select the component-wise IEEE minimumNumber() of three half-precision float inputs and store the selected values into a vector register.

A numeric argument is favoured over NaN when determining which argument to return.

**Expression**

```
declare tmp : 32'B;
tmp[15 : 0].f16 = v_min3_num_f16(S0[15 : 0].f16, S1[15 : 0].f16, S2[15 : 0].f16);
tmp[31 : 16].f16 = v_min3_num_f16(S0[31 : 16].f16, S1[31 : 16].f16, S2[31 : 16].f16);
D0.b32 = tmp
```

#### V_PK_MAX3_NUM_F16

Opcode: 57

Select the component-wise IEEE maximumNumber() of three half-precision float inputs and store the selected values into a vector register.

A numeric argument is favoured over NaN when determining which argument to return.

**Expression**

```
declare tmp : 32'B;
tmp[15 : 0].f16 = v_max3_num_f16(S0[15 : 0].f16, S1[15 : 0].f16, S2[15 : 0].f16);
tmp[31 : 16].f16 = v_max3_num_f16(S0[31 : 16].f16, S1[31 : 16].f16, S2[31 : 16].f16);
D0.b32 = tmp
```

#### V_FMA_MIX_F32_BF16

Opcode: 61

Multiply two inputs and add a third input using fused multiply add where the inputs are a mix of BF16 float and single-precision float values. Store the result into a vector register.

Size and location of the three inputs are controlled by { OPSEL_HI[i], OPSEL[i] }: 0=src[31:0], 1=src[31:0],

<!-- page 452 -->

2=src[15:0], 3=src[31:16]. For MIX opcodes the NEG_HI instruction field acts as an absolute-value modifier for the three inputs.

**Expression**

```
declare in : 32'F[3];
declare S : 32'B[3];
for i in 0 : 2 do
    if !OPSEL_HI.u3[i] then
        in[i] = S[i].f32
    elsif OPSEL.u3[i] then
        in[i] = bf16_to_f32(S[i][31 : 16].bf16)
    else
        in[i] = bf16_to_f32(S[i][15 : 0].bf16)
    endif
endfor;
D0[31 : 0].f32 = fma(in[0], in[1], in[2])
```

#### V_FMA_MIXLO_BF16

Opcode: 62

Multiply two inputs and add a third input using fused multiply add where the inputs are a mix of BF16 float and single-precision float values. Convert the result to a BF16 float. Store the result into the low bits of a vector register.

Size and location of the three inputs are controlled by { OPSEL_HI[i], OPSEL[i] }: 0=src[31:0], 1=src[31:0], 2=src[15:0], 3=src[31:16]. For MIX opcodes the NEG_HI instruction field acts as an absolute-value modifier for the three inputs.

**Expression**

```
declare in : 32'F[3];
declare S : 32'B[3];
for i in 0 : 2 do
    if !OPSEL_HI.u3[i] then
        in[i] = S[i].f32
    elsif OPSEL.u3[i] then
        in[i] = bf16_to_f32(S[i][31 : 16].bf16)
    else
        in[i] = bf16_to_f32(S[i][15 : 0].bf16)
    endif
endfor;
D0[15 : 0].bf16 = f32_to_bf16(fma(in[0], in[1], in[2]))
```

#### V_FMA_MIXHI_BF16

Opcode: 63

Multiply two inputs and add a third input using fused multiply add where the inputs are a mix of BF16 float and single-precision float values. Convert the result to a BF16 float. Store the result into the high bits of a vector register.

<!-- page 453 -->

Size and location of the three inputs are controlled by { OPSEL_HI[i], OPSEL[i] }: 0=src[31:0], 1=src[31:0], 2=src[15:0], 3=src[31:16]. For MIX opcodes the NEG_HI instruction field acts as an absolute-value modifier for the three inputs.

**Expression**

```
declare in : 32'F[3];
declare S : 32'B[3];
for i in 0 : 2 do
    if !OPSEL_HI.u3[i] then
        in[i] = S[i].f32
    elsif OPSEL.u3[i] then
        in[i] = bf16_to_f32(S[i][31 : 16].bf16)
    else
        in[i] = bf16_to_f32(S[i][15 : 0].bf16)
    endif
endfor;
D0[31 : 16].bf16 = f32_to_bf16(fma(in[0], in[1], in[2]))
```

#### V_WMMA_F32_16X16X4_F32

Opcode: 93

Multiply the 16x4 matrix in the first input by the 4x16 matrix in the second input and add the 16x16 matrix in the third input using fused multiply add. Store the resulting matrix into vector registers.

```
D = A (16x4) * B (4x16) + C (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrices A and B are single-precision float format.

Matrices C and D are single-precision float format.

**Expression**

```
saved_exec = EXEC;
EXEC = 0xffffffffffffffffLL;
eval "D0.f32(16x16) = S0.f32(16x4) * S1.f32(4x16) + S2.f32(16x16)";
EXEC = saved_exec
```

#### V_WMMA_F32_16X16X32_F16

Opcode: 96

Multiply the 16x32 matrix in the first input by the 32x16 matrix in the second input and add the 16x16 matrix in the third input using fused multiply add. Store the resulting matrix into vector registers.

<!-- page 454 -->

```
D = A (16x32) * B (32x16) + C (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrices A and B are half-precision float format.

Matrices C and D are single-precision float format.

**Expression**

```
saved_exec = EXEC;
EXEC = 0xffffffffffffffffLL;
eval "D0.f32(16x16) = S0.f16(16x32) * S1.f16(32x16) + S2.f32(16x16)";
EXEC = saved_exec
```

#### V_WMMA_F16_16X16X32_F16

Opcode: 97

Multiply the 16x32 matrix in the first input by the 32x16 matrix in the second input and add the 16x16 matrix in the third input using fused multiply add. Store the resulting matrix into vector registers.

```
D = A (16x32) * B (32x16) + C (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrices A and B are half-precision float format.

Matrices C and D are half-precision float format.

**Expression**

```
saved_exec = EXEC;
EXEC = 0xffffffffffffffffLL;
eval "D0.f16(16x16) = S0.f16(16x32) * S1.f16(32x16) + S2.f16(16x16)";
EXEC = saved_exec
```

#### V_WMMA_F32_16X16X32_BF16

Opcode: 98

Multiply the 16x32 matrix in the first input by the 32x16 matrix in the second input and add the 16x16 matrix in the third input using fused multiply add. Store the resulting matrix into vector registers.

<!-- page 455 -->

```
D = A (16x32) * B (32x16) + C (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrices A and B are BF16 float format.

Matrices C and D are single-precision float format.

**Expression**

```
saved_exec = EXEC;
EXEC = 0xffffffffffffffffLL;
eval "D0.f32(16x16) = S0.bf16(16x32) * S1.bf16(32x16) + S2.f32(16x16)";
EXEC = saved_exec
```

#### V_WMMA_BF16_16X16X32_BF16

Opcode: 99

Multiply the 16x32 matrix in the first input by the 32x16 matrix in the second input and add the 16x16 matrix in the third input using fused multiply add. Store the resulting matrix into vector registers.

```
D = A (16x32) * B (32x16) + C (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrices A and B are BF16 float format.

Matrices C and D are BF16 float format.

**Expression**

```
saved_exec = EXEC;
EXEC = 0xffffffffffffffffLL;
eval "D0.bf16(16x16) = S0.bf16(16x32) * S1.bf16(32x16) + S2.bf16(16x16)";
EXEC = saved_exec
```

#### V_WMMA_BF16F32_16X16X32_BF16

Opcode: 100

Multiply the 16x32 matrix in the first input by the 32x16 matrix in the second input and add the 16x16 matrix in the third input using fused multiply add. Store the resulting matrix into vector registers.

<!-- page 456 -->

```
D = A (16x32) * B (32x16) + C (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrices A and B are BF16 float format.

Matrix C is single-precision float format. Matrix D is BF16 float format.

**Expression**

```
saved_exec = EXEC;
EXEC = 0xffffffffffffffffLL;
eval "D0.bf16(16x16) = S0.bf16(16x32) * S1.bf16(32x16) + S2.f32(16x16)";
EXEC = saved_exec
```

#### V_SWMMAC_F32_16X16X64_F16

Opcode: 101

Multiply the 16x64 matrix in the first input by the 64x16 matrix in the second input and accumulate the result into the 16x16 matrix in the destination registers using fused multiply add. Sparse indexes for the first matrix are given in the third input.

```
D = A (sparse 16x64) * B (64x16) + D (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrix A is a sparse matrix in half-precision float format, consuming half the physical storage of a dense matrix with same dimensions. 2 out of every 4 elements on the K axis of matrix A are zero. The sparse indexes are used to determine which 2 elements are zero. Matrix B is a dense matrix in half-precision float format.

Matrix D is single-precision float format and is both the output and the accumulate input.

**Expression**

```
saved_exec = EXEC;
EXEC = 0xffffffffffffffffLL;
eval "tmp(32x16) = extract non-sparse entries from matrix S1.f16(64x16) using index set from S2";
eval "D0.f32(16x16) = S0.f16(16x32) * tmp(32x16) + D0.f32(16x16)";
EXEC = saved_exec
```

<!-- page 457 -->

#### V_SWMMAC_F32_16X16X64_BF16

Opcode: 102

Multiply the 16x64 matrix in the first input by the 64x16 matrix in the second input and accumulate the result into the 16x16 matrix in the destination registers using fused multiply add. Sparse indexes for the first matrix are given in the third input.

```
D = A (sparse 16x64) * B (64x16) + D (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrix A is a sparse matrix in BF16 float format, consuming half the physical storage of a dense matrix with same dimensions. 2 out of every 4 elements on the K axis of matrix A are zero. The sparse indexes are used to determine which 2 elements are zero. Matrix B is a dense matrix in BF16 float format.

Matrix D is single-precision float format and is both the output and the accumulate input.

**Expression**

```
saved_exec = EXEC;
EXEC = 0xffffffffffffffffLL;
eval "tmp(32x16) = extract non-sparse entries from matrix S1.bf16(64x16) using index set from S2";
eval "D0.f32(16x16) = S0.bf16(16x32) * tmp(32x16) + D0.f32(16x16)";
EXEC = saved_exec
```

#### V_SWMMAC_F16_16X16X64_F16

Opcode: 103

Multiply the 16x64 matrix in the first input by the 64x16 matrix in the second input and accumulate the result into the 16x16 matrix in the destination registers using fused multiply add. Sparse indexes for the first matrix are given in the third input.

```
D = A (sparse 16x64) * B (64x16) + D (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrix A is a sparse matrix in half-precision float format, consuming half the physical storage of a dense matrix with same dimensions. 2 out of every 4 elements on the K axis of matrix A are zero. The sparse indexes are used to determine which 2 elements are zero. Matrix B is a dense matrix in half-precision float format.

Matrix D is half-precision float format and is both the output and the accumulate input.

**Expression**

<!-- page 458 -->

```
saved_exec = EXEC;
EXEC = 0xffffffffffffffffLL;
eval "tmp(32x16) = extract non-sparse entries from matrix S1.f16(64x16) using index set from S2";
eval "D0.f16(16x16) = S0.f16(16x32) * tmp(32x16) + D0.f16(16x16)";
EXEC = saved_exec
```

#### V_SWMMAC_BF16_16X16X64_BF16

Opcode: 104

Multiply the 16x64 matrix in the first input by the 64x16 matrix in the second input and accumulate the result into the 16x16 matrix in the destination registers using fused multiply add. Sparse indexes for the first matrix are given in the third input.

```
D = A (sparse 16x64) * B (64x16) + D (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrix A is a sparse matrix in BF16 float format, consuming half the physical storage of a dense matrix with same dimensions. 2 out of every 4 elements on the K axis of matrix A are zero. The sparse indexes are used to determine which 2 elements are zero. Matrix B is a dense matrix in BF16 float format.

Matrix D is BF16 float format and is both the output and the accumulate input.

**Expression**

```
saved_exec = EXEC;
EXEC = 0xffffffffffffffffLL;
eval "tmp(32x16) = extract non-sparse entries from matrix S1.bf16(64x16) using index set from S2";
eval "D0.bf16(16x16) = S0.bf16(16x32) * tmp(32x16) + D0.bf16(16x16)";
EXEC = saved_exec
```

#### V_SWMMAC_BF16F32_16X16X64_BF16

Opcode: 105

Multiply the 16x64 matrix in the first input by the 64x16 matrix in the second input and accumulate the result into the 16x16 matrix in the destination registers using fused multiply add. Sparse indexes for the first matrix are given in the third input.

```
D = A (sparse 16x64) * B (64x16) + D (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

<!-- page 459 -->

Matrix A is a sparse matrix in BF16 float format, consuming half the physical storage of a dense matrix with same dimensions. 2 out of every 4 elements on the K axis of matrix A are zero. The sparse indexes are used to determine which 2 elements are zero. Matrix B is a dense matrix in BF16 float format.

Matrix D is single-precision float format and is both the output and the accumulate input.

**Expression**

```
saved_exec = EXEC;
EXEC = 0xffffffffffffffffLL;
eval "tmp(32x16) = extract non-sparse entries from matrix S1.bf16(64x16) using index set from S2";
eval "D0.f32(16x16) = S0.bf16(16x32) * tmp(32x16) + D0.f32(16x16)";
EXEC = saved_exec
```

**Notes**

The D/C operand size and matrix type specified here is the input type containing F32 elements. The output matrix is BF16 and requires only half the VGPRs but this cannot be encoded due to current limitations in the data model's operand layout. The ISA design rule is to encode the largest possible type an operand can take on; users must add code to address the true size of the destination.

#### V_WMMA_F32_16X16X64_FP8_FP8

Opcode: 106

Multiply the 16x64 matrix in the first input by the 64x16 matrix in the second input and add the 16x16 matrix in the third input using fused multiply add. Store the resulting matrix into vector registers.

```
D = A (16x64) * B (64x16) + C (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrices A and B are FP8 float format.

Matrices C and D are single-precision float format.

**Expression**

```
saved_exec = EXEC;
EXEC = 0xffffffffffffffffLL;
eval "D0.f32(16x16) = S0.fp8(16x64) * S1.fp8(64x16) + S2.f32(16x16)";
EXEC = saved_exec
```

#### V_WMMA_F32_16X16X64_FP8_BF8

Opcode: 107

<!-- page 460 -->

Multiply the 16x64 matrix in the first input by the 64x16 matrix in the second input and add the 16x16 matrix in the third input using fused multiply add. Store the resulting matrix into vector registers.

```
D = A (16x64) * B (64x16) + C (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrix A is FP8 float format. Matrix B is BF8 float format.

Matrices C and D are single-precision float format.

**Expression**

```
saved_exec = EXEC;
EXEC = 0xffffffffffffffffLL;
eval "D0.f32(16x16) = S0.fp8(16x64) * S1.bf8(64x16) + S2.f32(16x16)";
EXEC = saved_exec
```

#### V_WMMA_F32_16X16X64_BF8_FP8

Opcode: 108

Multiply the 16x64 matrix in the first input by the 64x16 matrix in the second input and add the 16x16 matrix in the third input using fused multiply add. Store the resulting matrix into vector registers.

```
D = A (16x64) * B (64x16) + C (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrix A is BF8 float format. Matrix B is FP8 float format.

Matrices C and D are single-precision float format.

**Expression**

```
saved_exec = EXEC;
EXEC = 0xffffffffffffffffLL;
eval "D0.f32(16x16) = S0.bf8(16x64) * S1.fp8(64x16) + S2.f32(16x16)";
EXEC = saved_exec
```

#### V_WMMA_F32_16X16X64_BF8_BF8

Opcode: 109

<!-- page 461 -->

Multiply the 16x64 matrix in the first input by the 64x16 matrix in the second input and add the 16x16 matrix in the third input using fused multiply add. Store the resulting matrix into vector registers.

```
D = A (16x64) * B (64x16) + C (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrices A and B are BF8 float format.

Matrices C and D are single-precision float format.

**Expression**

```
saved_exec = EXEC;
EXEC = 0xffffffffffffffffLL;
eval "D0.f32(16x16) = S0.bf8(16x64) * S1.bf8(64x16) + S2.f32(16x16)";
EXEC = saved_exec
```

#### V_WMMA_F16_16X16X64_FP8_FP8

Opcode: 110

Multiply the 16x64 matrix in the first input by the 64x16 matrix in the second input and add the 16x16 matrix in the third input using fused multiply add. Store the resulting matrix into vector registers.

```
D = A (16x64) * B (64x16) + C (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrices A and B are FP8 float format.

Matrices C and D are half-precision float format.

**Expression**

```
saved_exec = EXEC;
EXEC = 0xffffffffffffffffLL;
eval "D0.f16(16x16) = S0.fp8(16x64) * S1.fp8(64x16) + S2.f16(16x16)";
EXEC = saved_exec
```

#### V_WMMA_F16_16X16X64_FP8_BF8

Opcode: 111

<!-- page 462 -->

Multiply the 16x64 matrix in the first input by the 64x16 matrix in the second input and add the 16x16 matrix in the third input using fused multiply add. Store the resulting matrix into vector registers.

```
D = A (16x64) * B (64x16) + C (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrix A is FP8 float format. Matrix B is BF8 float format.

Matrices C and D are half-precision float format.

**Expression**

```
saved_exec = EXEC;
EXEC = 0xffffffffffffffffLL;
eval "D0.f16(16x16) = S0.fp8(16x64) * S1.bf8(64x16) + S2.f16(16x16)";
EXEC = saved_exec
```

#### V_WMMA_F16_16X16X64_BF8_FP8

Opcode: 112

Multiply the 16x64 matrix in the first input by the 64x16 matrix in the second input and add the 16x16 matrix in the third input using fused multiply add. Store the resulting matrix into vector registers.

```
D = A (16x64) * B (64x16) + C (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrix A is BF8 float format. Matrix B is FP8 float format.

Matrices C and D are half-precision float format.

**Expression**

```
saved_exec = EXEC;
EXEC = 0xffffffffffffffffLL;
eval "D0.f16(16x16) = S0.bf8(16x64) * S1.fp8(64x16) + S2.f16(16x16)";
EXEC = saved_exec
```

#### V_WMMA_F16_16X16X64_BF8_BF8

Opcode: 113

<!-- page 463 -->

Multiply the 16x64 matrix in the first input by the 64x16 matrix in the second input and add the 16x16 matrix in the third input using fused multiply add. Store the resulting matrix into vector registers.

```
D = A (16x64) * B (64x16) + C (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrices A and B are BF8 float format.

Matrices C and D are half-precision float format.

**Expression**

```
saved_exec = EXEC;
EXEC = 0xffffffffffffffffLL;
eval "D0.f16(16x16) = S0.bf8(16x64) * S1.bf8(64x16) + S2.f16(16x16)";
EXEC = saved_exec
```

#### V_WMMA_I32_16X16X64_IU8

Opcode: 114

Multiply the 16x64 matrix in the first input by the 64x16 matrix in the second input and add the 16x16 matrix in the third input using fused multiply add. Store the resulting matrix into vector registers.

```
D = A (16x64) * B (64x16) + C (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrices A and B are signed or unsigned 8-bit integer format.

Matrices C and D are signed 32-bit integer format.

**Expression**

```
saved_exec = EXEC;
EXEC = 0xffffffffffffffffLL;
eval "D0.i32(16x16) = S0.iu8(16x64) * S1.iu8(64x16) + S2.i32(16x16)";
EXEC = saved_exec
```

#### V_SWMMAC_F32_16X16X128_FP8_FP8

Opcode: 115

<!-- page 464 -->

Multiply the 16x128 matrix in the first input by the 128x16 matrix in the second input and accumulate the result into the 16x16 matrix in the destination registers using fused multiply add. Sparse indexes for the first matrix are given in the third input.

```
D = A (sparse 16x128) * B (128x16) + D (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrix A is a sparse matrix in FP8 float format, consuming half the physical storage of a dense matrix with same dimensions. 2 out of every 4 elements on the K axis of matrix A are zero. The sparse indexes are used to determine which 2 elements are zero. Matrix B is a dense matrix in FP8 float format.

Matrix D is single-precision float format and is both the output and the accumulate input.

**Expression**

```
saved_exec = EXEC;
EXEC = 0xffffffffffffffffLL;
eval "tmp(64x16) = extract non-sparse entries from matrix S1.fp8(128x16) using index set from S2";
eval "D0.f32(16x16) = S0.fp8(16x64) * tmp(64x16) + D0.f32(16x16)";
EXEC = saved_exec
```

#### V_SWMMAC_F32_16X16X128_FP8_BF8

Opcode: 116

Multiply the 16x128 matrix in the first input by the 128x16 matrix in the second input and accumulate the result into the 16x16 matrix in the destination registers using fused multiply add. Sparse indexes for the first matrix are given in the third input.

```
D = A (sparse 16x128) * B (128x16) + D (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrix A is a sparse matrix in FP8 float format, consuming half the physical storage of a dense matrix with same dimensions. 2 out of every 4 elements on the K axis of matrix A are zero. The sparse indexes are used to determine which 2 elements are zero. Matrix B is a dense matrix in BF8 float format.

Matrix D is single-precision float format and is both the output and the accumulate input.

**Expression**

```
saved_exec = EXEC;
EXEC = 0xffffffffffffffffLL;
eval "tmp(64x16) = extract non-sparse entries from matrix S1.bf8(128x16) using index set from S2";
eval "D0.f32(16x16) = S0.fp8(16x64) * tmp(64x16) + D0.f32(16x16)";
EXEC = saved_exec
```

<!-- page 465 -->

#### V_SWMMAC_F32_16X16X128_BF8_FP8

Opcode: 117

Multiply the 16x128 matrix in the first input by the 128x16 matrix in the second input and accumulate the result into the 16x16 matrix in the destination registers using fused multiply add. Sparse indexes for the first matrix are given in the third input.

```
D = A (sparse 16x128) * B (128x16) + D (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrix A is a sparse matrix in BF8 float format, consuming half the physical storage of a dense matrix with same dimensions. 2 out of every 4 elements on the K axis of matrix A are zero. The sparse indexes are used to determine which 2 elements are zero. Matrix B is a dense matrix in FP8 float format.

Matrix D is single-precision float format and is both the output and the accumulate input.

**Expression**

```
saved_exec = EXEC;
EXEC = 0xffffffffffffffffLL;
eval "tmp(64x16) = extract non-sparse entries from matrix S1.fp8(128x16) using index set from S2";
eval "D0.f32(16x16) = S0.bf8(16x64) * tmp(64x16) + D0.f32(16x16)";
EXEC = saved_exec
```

#### V_SWMMAC_F32_16X16X128_BF8_BF8

Opcode: 118

Multiply the 16x128 matrix in the first input by the 128x16 matrix in the second input and accumulate the result into the 16x16 matrix in the destination registers using fused multiply add. Sparse indexes for the first matrix are given in the third input.

```
D = A (sparse 16x128) * B (128x16) + D (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrix A is a sparse matrix in BF8 float format, consuming half the physical storage of a dense matrix with same dimensions. 2 out of every 4 elements on the K axis of matrix A are zero. The sparse indexes are used to

<!-- page 466 -->

determine which 2 elements are zero. Matrix B is a dense matrix in BF8 float format.

Matrix D is single-precision float format and is both the output and the accumulate input.

**Expression**

```
saved_exec = EXEC;
EXEC = 0xffffffffffffffffLL;
eval "tmp(64x16) = extract non-sparse entries from matrix S1.bf8(128x16) using index set from S2";
eval "D0.f32(16x16) = S0.bf8(16x64) * tmp(64x16) + D0.f32(16x16)";
EXEC = saved_exec
```

#### V_SWMMAC_F16_16X16X128_FP8_FP8

Opcode: 119

Multiply the 16x128 matrix in the first input by the 128x16 matrix in the second input and accumulate the result into the 16x16 matrix in the destination registers using fused multiply add. Sparse indexes for the first matrix are given in the third input.

```
D = A (sparse 16x128) * B (128x16) + D (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrix A is a sparse matrix in FP8 float format, consuming half the physical storage of a dense matrix with same dimensions. 2 out of every 4 elements on the K axis of matrix A are zero. The sparse indexes are used to determine which 2 elements are zero. Matrix B is a dense matrix in FP8 float format.

Matrix D is half-precision float format and is both the output and the accumulate input.

**Expression**

```
saved_exec = EXEC;
EXEC = 0xffffffffffffffffLL;
eval "tmp(64x16) = extract non-sparse entries from matrix S1.fp8(128x16) using index set from S2";
eval "D0.f16(16x16) = S0.fp8(16x64) * tmp(64x16) + D0.f16(16x16)";
EXEC = saved_exec
```

#### V_SWMMAC_F16_16X16X128_FP8_BF8

Opcode: 120

Multiply the 16x128 matrix in the first input by the 128x16 matrix in the second input and accumulate the result into the 16x16 matrix in the destination registers using fused multiply add. Sparse indexes for the first matrix are given in the third input.

<!-- page 467 -->

```
D = A (sparse 16x128) * B (128x16) + D (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrix A is a sparse matrix in FP8 float format, consuming half the physical storage of a dense matrix with same dimensions. 2 out of every 4 elements on the K axis of matrix A are zero. The sparse indexes are used to determine which 2 elements are zero. Matrix B is a dense matrix in BF8 float format.

Matrix D is half-precision float format and is both the output and the accumulate input.

**Expression**

```
saved_exec = EXEC;
EXEC = 0xffffffffffffffffLL;
eval "tmp(64x16) = extract non-sparse entries from matrix S1.bf8(128x16) using index set from S2";
eval "D0.f16(16x16) = S0.fp8(16x64) * tmp(64x16) + D0.f16(16x16)";
EXEC = saved_exec
```

#### V_SWMMAC_F16_16X16X128_BF8_FP8

Opcode: 121

Multiply the 16x128 matrix in the first input by the 128x16 matrix in the second input and accumulate the result into the 16x16 matrix in the destination registers using fused multiply add. Sparse indexes for the first matrix are given in the third input.

```
D = A (sparse 16x128) * B (128x16) + D (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrix A is a sparse matrix in BF8 float format, consuming half the physical storage of a dense matrix with same dimensions. 2 out of every 4 elements on the K axis of matrix A are zero. The sparse indexes are used to determine which 2 elements are zero. Matrix B is a dense matrix in FP8 float format.

Matrix D is half-precision float format and is both the output and the accumulate input.

**Expression**

```
saved_exec = EXEC;
EXEC = 0xffffffffffffffffLL;
eval "tmp(64x16) = extract non-sparse entries from matrix S1.fp8(128x16) using index set from S2";
eval "D0.f16(16x16) = S0.bf8(16x64) * tmp(64x16) + D0.f16(16x16)";
EXEC = saved_exec
```

<!-- page 468 -->

#### V_SWMMAC_F16_16X16X128_BF8_BF8

Opcode: 122

Multiply the 16x128 matrix in the first input by the 128x16 matrix in the second input and accumulate the result into the 16x16 matrix in the destination registers using fused multiply add. Sparse indexes for the first matrix are given in the third input.

```
D = A (sparse 16x128) * B (128x16) + D (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrix A is a sparse matrix in BF8 float format, consuming half the physical storage of a dense matrix with same dimensions. 2 out of every 4 elements on the K axis of matrix A are zero. The sparse indexes are used to determine which 2 elements are zero. Matrix B is a dense matrix in BF8 float format.

Matrix D is half-precision float format and is both the output and the accumulate input.

**Expression**

```
saved_exec = EXEC;
EXEC = 0xffffffffffffffffLL;
eval "tmp(64x16) = extract non-sparse entries from matrix S1.bf8(128x16) using index set from S2";
eval "D0.f16(16x16) = S0.bf8(16x64) * tmp(64x16) + D0.f16(16x16)";
EXEC = saved_exec
```

#### V_SWMMAC_I32_16X16X128_IU8

Opcode: 123

Multiply the 16x128 matrix in the first input by the 128x16 matrix in the second input and accumulate the result into the 16x16 matrix in the destination registers using fused multiply add. Sparse indexes for the first matrix are given in the third input.

```
D = A (sparse 16x128) * B (128x16) + D (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrix A is a sparse matrix in signed or unsigned 8-bit integer format, consuming half the physical storage of a dense matrix with same dimensions. 2 out of every 4 elements on the K axis of matrix A are zero. The sparse indexes are used to determine which 2 elements are zero. Matrix B is a dense matrix in signed or unsigned 8-bit integer format.

Matrix D is signed 32-bit integer format and is both the output and the accumulate input.

<!-- page 469 -->

**Expression**

```
saved_exec = EXEC;
EXEC = 0xffffffffffffffffLL;
eval "tmp(64x16) = extract non-sparse entries from matrix S1.iu8(128x16) using index set from S2";
eval "D0.i32(16x16) = S0.iu8(16x64) * tmp(64x16) + D0.i32(16x16)";
EXEC = saved_exec
```

#### V_WMMA_F32_16X16X128_FP8_FP8

Opcode: 128

Multiply the 16x128 matrix in the first input by the 128x16 matrix in the second input and add the 16x16 matrix in the third input using fused multiply add. Store the resulting matrix into vector registers.

```
D = A (16x128) * B (128x16) + C (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrices A and B are FP8 float format.

Matrices C and D are single-precision float format.

**Expression**

```
saved_exec = EXEC;
EXEC = 0xffffffffffffffffLL;
eval "D0.f32(16x16) = S0.fp8(16x128) * S1.fp8(128x16) + S2.f32(16x16)";
EXEC = saved_exec
```

#### V_WMMA_F32_16X16X128_FP8_BF8

Opcode: 129

Multiply the 16x128 matrix in the first input by the 128x16 matrix in the second input and add the 16x16 matrix in the third input using fused multiply add. Store the resulting matrix into vector registers.

```
D = A (16x128) * B (128x16) + C (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrix A is FP8 float format. Matrix B is BF8 float format.

<!-- page 470 -->

Matrices C and D are single-precision float format.

**Expression**

```
saved_exec = EXEC;
EXEC = 0xffffffffffffffffLL;
eval "D0.f32(16x16) = S0.fp8(16x128) * S1.bf8(128x16) + S2.f32(16x16)";
EXEC = saved_exec
```

#### V_WMMA_F32_16X16X128_BF8_FP8

Opcode: 130

Multiply the 16x128 matrix in the first input by the 128x16 matrix in the second input and add the 16x16 matrix in the third input using fused multiply add. Store the resulting matrix into vector registers.

```
D = A (16x128) * B (128x16) + C (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrix A is BF8 float format. Matrix B is FP8 float format.

Matrices C and D are single-precision float format.

**Expression**

```
saved_exec = EXEC;
EXEC = 0xffffffffffffffffLL;
eval "D0.f32(16x16) = S0.bf8(16x128) * S1.fp8(128x16) + S2.f32(16x16)";
EXEC = saved_exec
```

#### V_WMMA_F32_16X16X128_BF8_BF8

Opcode: 131

Multiply the 16x128 matrix in the first input by the 128x16 matrix in the second input and add the 16x16 matrix in the third input using fused multiply add. Store the resulting matrix into vector registers.

```
D = A (16x128) * B (128x16) + C (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrices A and B are BF8 float format.

<!-- page 471 -->

Matrices C and D are single-precision float format.

**Expression**

```
saved_exec = EXEC;
EXEC = 0xffffffffffffffffLL;
eval "D0.f32(16x16) = S0.bf8(16x128) * S1.bf8(128x16) + S2.f32(16x16)";
EXEC = saved_exec
```

#### V_WMMA_F16_16X16X128_FP8_FP8

Opcode: 132

Multiply the 16x128 matrix in the first input by the 128x16 matrix in the second input and add the 16x16 matrix in the third input using fused multiply add. Store the resulting matrix into vector registers.

```
D = A (16x128) * B (128x16) + C (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrices A and B are FP8 float format.

Matrices C and D are half-precision float format.

**Expression**

```
saved_exec = EXEC;
EXEC = 0xffffffffffffffffLL;
eval "D0.f16(16x16) = S0.fp8(16x128) * S1.fp8(128x16) + S2.f16(16x16)";
EXEC = saved_exec
```

#### V_WMMA_F16_16X16X128_FP8_BF8

Opcode: 133

Multiply the 16x128 matrix in the first input by the 128x16 matrix in the second input and add the 16x16 matrix in the third input using fused multiply add. Store the resulting matrix into vector registers.

```
D = A (16x128) * B (128x16) + C (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrix A is FP8 float format. Matrix B is BF8 float format.

<!-- page 472 -->

Matrices C and D are half-precision float format.

**Expression**

```
saved_exec = EXEC;
EXEC = 0xffffffffffffffffLL;
eval "D0.f16(16x16) = S0.fp8(16x128) * S1.bf8(128x16) + S2.f16(16x16)";
EXEC = saved_exec
```

#### V_WMMA_F16_16X16X128_BF8_FP8

Opcode: 134

Multiply the 16x128 matrix in the first input by the 128x16 matrix in the second input and add the 16x16 matrix in the third input using fused multiply add. Store the resulting matrix into vector registers.

```
D = A (16x128) * B (128x16) + C (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrix A is BF8 float format. Matrix B is FP8 float format.

Matrices C and D are half-precision float format.

**Expression**

```
saved_exec = EXEC;
EXEC = 0xffffffffffffffffLL;
eval "D0.f16(16x16) = S0.bf8(16x128) * S1.fp8(128x16) + S2.f16(16x16)";
EXEC = saved_exec
```

#### V_WMMA_F16_16X16X128_BF8_BF8

Opcode: 135

Multiply the 16x128 matrix in the first input by the 128x16 matrix in the second input and add the 16x16 matrix in the third input using fused multiply add. Store the resulting matrix into vector registers.

```
D = A (16x128) * B (128x16) + C (16x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrices A and B are BF8 float format.

<!-- page 473 -->

Matrices C and D are half-precision float format.

**Expression**

```
saved_exec = EXEC;
EXEC = 0xffffffffffffffffLL;
eval "D0.f16(16x16) = S0.bf8(16x128) * S1.bf8(128x16) + S2.f16(16x16)";
EXEC = saved_exec
```

#### V_WMMA_F32_32X16X128_F4

Opcode: 136

Multiply the 32x128 matrix in the first input by the 128x16 matrix in the second input and add the 32x16 matrix in the third input using fused multiply add. Store the resulting matrix into vector registers.

```
D = A (32x128) * B (128x16) + C (32x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrices A and B are FP4 float format.

Matrices C and D are single-precision float format.

**Notes**

OPSEL[2:0] and OPSEL_HI[2:0] must be zero. NEG[1:0] and NEG_HI[1:0] must be zero. NEG[2] may be used to negate matrix C and NEG_HI[2] may be used to take the _absolute value_ of matrix C. CLAMP and OMOD are not supported. Round toward nearest even semantics.
