<!-- page 474 -->

## 15.11. VOP3PX2 Instructions

![](images/x832.png)

#### V_WMMA_SCALE_F32_16X16X128_F8F6F4

Opcode: 51

Multiply the 16x128 matrix in the first input by the 128x16 matrix in the second input and add the 16x16 matrix in the third input using fused multiply add. Scale values are applied with a block size of 32. Store the resulting matrix into vector registers.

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

Scale values are loaded from S3 and S4. The scale inputs consist of four sets of scale values distributed across multiple lanes. SCALE_OPSEL and SCALE_OPSEL_HI are used to determine which set of scale values are used for Matrix A and Matrix B.

If a scale input is a scalar operand then a single scale value is used for all matrix values. The scale value comes from bits [7:0] of the scalar input. The inline constant SRC_0 is treated as 0x7f.

S3 contains the scales for Matrix A, a 16x4 matrix. Each scale value is used for 32 K-values and is stored as an 8-bit component in the scale VGPR. SCALE_OPSEL[0] determines which parts of S3 are used; when SCALE_OPSEL[0] is zero then lanes 0..15 are used, otherwise lanes 16..31 are used. SCALE_OPSEL[1] is not used and should be set to zero.

S4 contains the scales for Matrix B, a 4x16 matrix. The encoding is the same as for Matrix A. SCALE_OPSEL_HI[0] determines which parts of S4 are used. SCALE_OPSEL_HI[1] is not used and should be set to zero.

<!-- page 475 -->

**Notes**

OPSEL[2:0] and OPSEL_HI[2:0] are overridden to control the A and B matrix formats. NEG[1:0] and NEG_HI[1:0] must be zero. NEG[2] may be used to negate matrix C and NEG_HI[2] may be used to take the _absolute value_ of matrix C. CLAMP and OMOD are not supported. Round toward nearest even semantics.

SCALE_OPSEL and SCALE_OPSEL_HI are overridden to control the selection of scale values.

#### V_WMMA_SCALE_F32_32X16X128_F4

Opcode: 136

Multiply the 32x128 matrix in the first input by the 128x16 matrix in the second input and add the 32x16 matrix in the third input using fused multiply add. Scale values are applied with a block size of 32. Store the resulting matrix into vector registers.

```
D = A (32x128) * B (128x16) + C (32x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrices A and B are FP4 float format.

Matrices C and D are single-precision float format.

Scale values are loaded from S3 and S4. The scale inputs consist of four sets of scale values distributed across multiple lanes. SCALE_OPSEL and SCALE_OPSEL_HI are used to determine which set of scale values are used for Matrix A and Matrix B.

If a scale input is a scalar operand then a single scale value is used for all matrix values. The scale value comes from bits [7:0] of the scalar input. The inline constant SRC_0 is treated as 0x7f.

S3 contains the scales for Matrix A, a 32x4 matrix. Each scale value is used for 32 K-values and is stored as an 8-bit component in the scale VGPR.

S4 contains the scales for Matrix B, a 4x16 matrix. The encoding is the same as for Matrix A. SCALE_OPSEL_HI[0] determines which parts of S4 are used. SCALE_OPSEL_HI[1] is not used and should be set to zero.

**Notes**

OPSEL[2:0] and OPSEL_HI[2:0] must be zero. NEG[1:0] and NEG_HI[1:0] must be zero. NEG[2] may be used to negate matrix C and NEG_HI[2] may be used to take the _absolute value_ of matrix C. CLAMP and OMOD are not supported. Round toward nearest even semantics.

SCALE_OPSEL and SCALE_OPSEL_HI are overridden to control the selection of scale values.

#### V_WMMA_SCALE16_F32_16X16X128_F8F6F4

Opcode: 51

<!-- page 476 -->

Multiply the 16x128 matrix in the first input by the 128x16 matrix in the second input and add the 16x16 matrix in the third input using fused multiply add. Scale values are applied with a block size of 16. Store the resulting matrix into vector registers.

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

Scale values are loaded from S3 and S4. The scale inputs consist of four sets of scale values distributed across multiple lanes. SCALE_OPSEL and SCALE_OPSEL_HI are used to determine which set of scale values are used for Matrix A and Matrix B.

If a scale input is a scalar operand then a single scale value is used for all matrix values. The scale value comes from bits [7:0] of the scalar input. The inline constant SRC_0 is treated as 0x7f.

S3 contains the scales for Matrix A, a 16x8 matrix. Each scale value is used for 16 K-values and is stored as an 8-bit component in the scale VGPR. SCALE_OPSEL[0] determines which parts of S3 are used; when SCALE_OPSEL[0] is zero then lanes 0..15 are used, otherwise lanes 16..31 are used. SCALE_OPSEL[1] is not used and should be set to zero.

S4 contains the scales for Matrix B, a 8x16 matrix. The encoding is the same as for Matrix A. SCALE_OPSEL_HI[0] determines which parts of S4 are used. SCALE_OPSEL_HI[1] is not used and should be set to zero.

**Notes**

OPSEL[2:0] and OPSEL_HI[2:0] are overridden to control the A and B matrix formats. NEG[1:0] and NEG_HI[1:0] must be zero. NEG[2] may be used to negate matrix C and NEG_HI[2] may be used to take the _absolute value_ of matrix C. CLAMP and OMOD are not supported. Round toward nearest even semantics.

SCALE_OPSEL and SCALE_OPSEL_HI are overridden to control the selection of scale values.

#### V_WMMA_SCALE16_F32_32X16X128_F4

Opcode: 136

Multiply the 32x128 matrix in the first input by the 128x16 matrix in the second input and add the 32x16 matrix

<!-- page 477 -->

in the third input using fused multiply add. Scale values are applied with a block size of 16. Store the resulting matrix into vector registers.

```
D = A (32x128) * B (128x16) + C (32x16)
```

Each operand contains a single matrix whose elements are distributed across all lanes of the wave. A single matrix multiply is computed and the row-column dot products are distributed across the vector ALU for higher performance.

Matrices A and B are FP4 float format.

Matrices C and D are single-precision float format.

Scale values are loaded from S3 and S4. The scale inputs consist of four sets of scale values distributed across multiple lanes. SCALE_OPSEL and SCALE_OPSEL_HI are used to determine which set of scale values are used for Matrix A and Matrix B.

If a scale input is a scalar operand then a single scale value is used for all matrix values. The scale value comes from bits [7:0] of the scalar input. The inline constant SRC_0 is treated as 0x7f.

S3 contains the scales for Matrix A, a 32x8 matrix. Each scale value is used for 16 K-values and is stored as an 8-bit component in the scale VGPR.

S4 contains the scales for Matrix B, a 8x16 matrix. The encoding is the same as for Matrix A. SCALE_OPSEL_HI[0] determines which parts of S4 are used. SCALE_OPSEL_HI[1] is not used and should be set to zero.

**Notes**

OPSEL[2:0] and OPSEL_HI[2:0] must be zero. NEG[1:0] and NEG_HI[1:0] must be zero. NEG[2] may be used to negate matrix C and NEG_HI[2] may be used to take the _absolute value_ of matrix C. CLAMP and OMOD are not supported. Round toward nearest even semantics.

SCALE_OPSEL and SCALE_OPSEL_HI are overridden to control the selection of scale values.
