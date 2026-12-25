<!-- page 76 -->

# Chapter 7. Vector ALU Operations

Vector ALU instructions (VALU) perform an arithmetic or logical operation on data for each of 32 lanes and write results back to VGPRs, SGPRs or the EXEC mask.

Vector ALU instructions control the SIMD32’s math unit and operate on 32 work-items of data at a time. Each instruction may take input from either VGPRs, SGPRs or constants and typically returns results to VGPRs. Mask results and carry-out are returned to SGPRs. The ALU provides operations that work on 16, 32 and 64-bit data of both integer and float types. The ALU also supports "packed" data types that pack 2 16-bit values into one VGPR, or 4 8-bit values into a VGPR.

## 7.1. Microcode Encodings

VALU instructions are encoded in one of 6 ways:

![](images/x346.png)

![](images/x348.png)

![](images/x350.png)

![](images/x352.png)

![](images/x354.png)

![](images/x356.png)

![](images/x358.png)

![](images/x360.png)

|**Name**|**Size**|**Function**|**Modifiers**|
|---|---|---|---|
|VOP2|32 bit|VALU op with 2 inputs|-|
|VOP1|32 bit|VALU op with 1 input|-|
|VOPC|32 bit|VALU compare op with 2 inputs, writes to VCC/EXEC|-|
|VOP3|64 bit|VALU op with 3 inputs, or a VOP1,2,C instruction|abs, neg, omod, clamp|
|VOP3SD|64 bit|VALU op with 3 inputs and scalar dest|neg, omod, clamp|
|VOP3P|64 bit|VALU op with 3 inputs using packed math or requiring larger<br>VGPR range|neg, clamp|

|**Name**|**Size**|**Function**|**Modifiers**|
|---|---|---|---|
|VOPD|64 bit|VALU dual opcode : 2 operations in one instruction|-|
|VOPD3|96 bit|VALU dual opcode : 2 operations in one instruction|-|

<!-- page 77 -->

Many VALU instructions are available in two encodings: VOP3 that uses 64-bits of instruction, and one of three 32-bit encodings that offer a restricted set of capabilities but smaller code size. Some instructions are only available in the VOP3 encoding. When an instruction is available in two microcode formats, it is up to the user to decide which to use. It is recommended to use the 32-bit encoding whenever possible. VOP2 can also be used for "ACCUM" type ops where the third input is implied to be the same as the dest.

Advantages of using VOP3 include:

- More flexibility in source addressing (all source fields are 9 bits)

- NEG, ABS, and OMOD fields (for floating point only)

- CLAMP field for output range limiting

- Ability to select alternate source and destination registers for VCC (carry in and out)

The following VOP1 and VOP2 instructions may not be promoted to VOP3:

- SWAP and SWAPREL,

- FMAMK, FMAAK, PK_FMAC

The VOP3 encoding has two variants:

- VOP3 - used for most instructions including V_CMP*; has OPSEL and ABS fields

- VOP3SD - has an SDST field instead of OPSEL and ABS. This encoding is used only for:

  - V_{ADD,SUB,SUBREV}_CO_CI_U32, V_{ADD,SUB,SUBREV}_CO_U32 (adds with carry-out)

  - V_DIV_SCALE_{F32, F64}, V_MAD_CO_U64_U32, V_MAD_CO_I64_I32.

  - _VOP3SD is not used for V_CMP*._

Any of the VALU 32-bit or 64-bit microcode formats may use a 32-bit literal constant, and 32-bit microcode formats may use a 64-bit literal constant. Note however that VOP3 plus a literal makes a 96-bit instruction and excessive use of this combination may reduce performance.

**VOP3P** is for instructions that use "packed math": instructions that performs an operation on a pair of input values that are packed into the high and low 16-bits of each operand; the two 16-bit results are written to a single VGPR as two packed values. See Packed Math for details.

**DPP** (Data Parallel Primitives) is an optional extension instruction DWORD that can be used with some instructions to allow a limited set of permutations of SRC0 data between different lanes. DPP is specified by setting SRC0 to the dedicated ENUM values: DPP8, DPP8FI or DPP16.

|**Field**|**Size**|**Description**|
|---|---|---|
|OP|varies|instruction opcode|
|SRC0|9|first instruction argument. May come from: VGPR, SGPR, VCC, M0, EXEC, SCC, or a constant|
|SRC1|9|second instruction argument. May come from: VGPR, SGPR, VCC, M0, EXEC, SCC, or a constant.<br>Instructions that do not use this field should set it to 0x80 (inline-zero).|
|VSRC1|8|second instruction argument. May come from: VGPR only|
|SRC2|9|third instruction argument. May come from: VGPR, SGPR, VCC, M0, EXEC, SCC, or a constant.<br>Instructions that do not use this field should set it to 0x80 (inline-zero).|
|VDST|8|VGPR that takes the result.<br>For V_READLANE and V_CMP, indicates the SGPR that receives the result. This cannot be M0 or EXEC.|

|**Field**|**Size**|**Description**|
|---|---|---|
|SDST|8|VOP3SD encoding only. Holds the SGPR that takes the result of operations that produce a scalar output.<br>Can’t be M0 or EXEC. Supports NULL to not write any SDST.|
|OMOD|2|output modifier. for float results only.<br>0=no modifier, 1=multiply result by 2, 2=multiply result by 4, 3=divide result by 2|
|NEG|3|negate the input (invert sign bit). float inputs only.<br>bit 0 is for src0, bit 1 is for src1 and bit 2 is for src2.|
|ABS|3|Apply absolute value on input. Supported for float inputs only, and is applied before 'neg'.<br>bit 0 is for src0, bit 1 is for src1 and bit 2 is for src2.|
|CM|1|clamp or compare-signal (depends on opcode):<br>V_CMP: CM=1 means signaling-compare when qNaN detected; 0=non-signaling<br>Float arithmetic: clamp result to [0, 1.0]; -0 is clamped to +0.<br>Signed integer arithmetic: clamp result to [INT_MIN, INT_MAX]<br>Unsigned integer arithmetic: clamp result to [0, +UINT_MAX]<br>Where "INT_MIN" and "INT_MAX" are the largest negative and positive representable integers for the<br>size of integer being used (16, 32 or 64 bit). "UINT_MAX" is the largest unsigned int.<br>Some individual instructions have different clamp behavior.|
|OPSEL|4|Operation select for 16-bit math: 1=select high half, 0=select low half<br>[0]=src0, [1]=src1, [2]=src2, [3]=dest<br>For dest=0, dest_vgpr[31:0] = {prev_dst_vgpr[31:16], result[15:0] }<br>For dest=1, dest_vgpr[31:0] = {result[15:0], prev_dst_vgpr[15:0] }<br>OPSEL may only be used for 16-bit operands, and must be zero for any other operands/results.<br>Uniquely for V_PERMLANE*: OPSEL[0] is "fetch invalid"; OPSEL[1] is "bounds control" (like DPP8).<br>OPSEL may be used to select upper or lower halves of an SGPR data input.<br>Certain operations described in later sections overload OPSEL to have a different meaning.|

<!-- page 78 -->

## 7.2. Operands

Most VALU instructions take at least one input operand. The data-size of the operands is explicitly defined in the name of the instruction. For example, V_FMA_F32 operates on 32-bit floating point data.

VGPR Alignment: 64-bit or larger operands (source or dest) in VALU instructions must be even-VGPR-aligned.

_Table 33. VALU Instruction Operands_

<!-- page 79 -->

|||**Code**|**Meaning**||
|---|---|---|---|---|
|Scalar<br>Source<br>(8 bits)|Scalar Dest<br>(7 bits)|0-105|SGPR 0 .. 105|Scalar GPRs. One DWORD each.|
|||106|VCC_LO|VCC[31:0]|
|||107|VCC_HI|VCC[63:32]|
|||108-123|TTMP0 .. TTMP15|Trap handler temporary SGPRs (privileged)|
|||124|NULL|Reads return zero, writes are ignored. When used as an<br>SALU destination, nullifies the instruction.|
|||125|M0|Temporary register, use for a variety of functions|
|||126|EXEC_LO|EXEC[31:0]|
|||127|EXEC_HI|EXEC[63:32]|
||Integer<br>Inline<br>Constants|128|0|Inline constant zero|
|||129-192|int 1 .. 64|Integer inline constants|
|||193-208|int -1 .. -16||
|||209-229|Reserved|Reserved|
|||230|FLAT_SCRATCH_BASE_L<br>O|Flat scratch base address low bits|
|||231|FLAT_SCRATCH_BASE_H<br>I|Flat scratch base address high bits|
|||232|Reserved|Reserved|
|||233|DPP8|8-lane DPP (only valid as SRC0)|
|||234|DPP8FI|8-lane DPP with Fetch-Invalid (only valid as SRC0)|
|||235|SHARED_BASE|Memory Aperture Definition|
|||236|SHARED_LIMIT||
|||237|Reserved|Reserved|
|||238|Reserved|Reserved|
|||239|Reserved|Reserved|
||Float<br>Inline<br>Constants|240|0.5|Inline floating point constants. Can be used in 16, 32 and<br>64 bit floating point math. BF16 must use OPSEL to<br>select the upper 16bits. No support for floats <= 8 bits.<br>They may be used with non-float instructions but the<br>value is treated as an integer with the hex value of the<br>float.<br>1/(2*PI) is 0.15915494. The hex values are:<br>half: 0x3118<br>single: 0x3e22f983<br>double: 0x3fc45f306dc9c882|
|||241|-0.5||
|||242|1.0||
|||243|-1.0||
|||244|2.0||
|||245|-2.0||
|||246|4.0||
|||247|-4.0||
|||248|1.0 / (2 * PI)||
|||249|Reserved|Reserved|
|||250|DPP16|data parallel primitive (only valid as SRC0)|
|||251|Reserved|Reserved|
|||252|Reserved|Reserved|
|||253|SCC|{ 31’b0, SCC }|
|||254|Literal constant64|64 bit constant from instruction stream|
|||255|Literal constant32|32 bit constant from instruction stream|
|**Vector Src/Dst**<br>**(8 bits)**||256 - 511|VGPR 0 .. 255|Vector GPRs. One DWORD each.|

<!-- page 80 -->

### 7.2.1. Non-Standard Uses of Operand Fields

A few instructions use the operand fields in non-standard ways:

|**Opcode**|**Encoding**|**VDST**|**SDST**|**VSRC0**|**VSRC1**|**VSRC2**|
|---|---|---|---|---|---|---|
|V_{ADD,SUB,SUBREV}<br>_CO_U32,|VOP2|add result<br>(VCC=carry-out)|n/a|in0|in1|unused<br>(carry-in=VCC)|
|V_{ADD,SUB,SUBREV}<br>_CO_CI_U32|VOP3SD|add result|carry-out|in0|in1|carry-in|
|V_MAD_*_CO|VOP3SD|result|carry-out|in0|in1|in2|
|V_DIV_SCALE|VOP3SD|result|carry-out|in0|in1|in2|
|V_READLANE|VOP3|scalar dst (SGPR<br>only)|n/a|vgpr#|lane-sel: sgpr, M0,<br>inline|n/a|
|V_READFIRSTLANE|VOP1|scalar dst (SGPR<br>only)|n/a|vgpr#|n/a (lane-sel = exec)|n/a|
|V_WRITELANE|VOP3|dest vgpr|n/a|sgpr#, const,<br>M0|lane-sel: sgpr, M0,<br>inline|n/a|
|V_CMP*|VOPC|"VCC" implied|n/a|in0|in1|n/a|
||VOP3SD|cmp-result (sgpr)|unused|in0|in1|unused|
|V_CNDMASK|VOP2|dest vgpr|n/a|in0|in1|unused (implied:<br>VCC)|
||VOP3|dest vgpr|unused|in0|in1|select sgpr (e.g.<br>VCC)|

The readlane lane-select is limited to the valid range of lanes (0-31 for wave32) by ignoring upper bits of the lane number.

### 7.2.2. Input Operands

VALU instructions can use any of the following sources for input, subject to restrictions listed below:

- VOP1, VOP2, VOPC:

  - SRC0 is 9 bits and may be a VGPR, SGPR (including TTMPs and VCC), M0, EXEC, inline or literal constant.

     - VOP1 SRC0 with a BF16 input cannot be an inline constant. Use VOP3 (with OPSEL[0]=1) instead when using inline constants.

  - VSRC1 is 8 bits and may specify only a VGPR

- VOP3 : all 3 sources are 9 bits but still have restrictions:

  - Not all VOPC/1/2 instructions are available in VOP3 (only those that benefit from VOP3 encoding).

- See complete operand list: VALU Instruction Operands

#### 7.2.2.1. Input Operand Modifiers

The **input modifiers** ABS and NEG apply to floating point inputs and are undefined for any other type of input. In addition, input modifiers are supported for: V_MOV_B32, V_MOV_B16, V_MOVREL*_B32 and V_CNDMASK. ABS returns the absolute value, and NEG negates the input.

**Input modifiers are not supported for :**

- READLANE, READFIRSTLANE, WRITELANE

<!-- page 81 -->

- Integer arithmetic or bitwise operations

- PERMLANE

- Ops that cannot be promoted to VOP3

- QSAD

- SWAP

- CVT*_F32_{FP8,BF8}

#### 7.2.2.2. Source Operand Restrictions

Not every combination of source operands that can be expressed in the microcode format is legal. This section describes the legal and illegal settings.

Terminology for this section:

"scalar value" = SGPR, VCC, M0, EXEC, SCC or literal constant

and also: shared_base, shared_limit, flat_scratch_base_lo, flat_scratch_base_hi

- Instructions may use at most two Scalar Values: SGPR, VCC, M0, EXEC, SCC, Literal

- All instruction formats including VOP3 and VOP3P may use one literal constant

  - Inline constants are free (do not count against 2 scalar value limit).

  - Literals may not be used with DPP

  - It is permissible for both scalar values to be SGPRs, although VCC counts as an SGPR.

     - VCC when used implicitly counts against this limit: ADD*_CI, SUB*_CI, DIV_FMAS, CNDMASK

  - 64-bit shift instructions can use only one scalar value input, _and can’t use the same one twice_ (inlines don’t count against this limit)

  - Using the same scalar value twice only counts as a single scalar value, however using the same scalar value twice, but with different sizes has specific rules and limits:

     - Using the same literal with different sizes counts as 2 scalar values, not 1.

     - S[0] and S[0:1] can be considered as 1 scalar value, but S[1] and S[0:1] count as 2. _In general, these rules apply to any S[2n] and S[2n:2n+1] count as one, but S[2n+1] and S[2n:2n+1] count as 2._

#### 7.2.2.3. OPSEL Field Restrictions

The OPSEL field (of VOP3) is usable only for a subset of VOP3 instructions, as well as VOP1/2/C instructions promoted to VOP3.

_Table 34. Opcodes usable with OPSEL_

|V_ADD_F16|V_ADD_NC_I16|V_ADD_NC_U16|V_CMP*_{I16,U16,F16}|
|---|---|---|---|
|V_SUBREV_F16|V_SUB_F16|V_SUB_NC_I16|V_SUB_NC_U16|
|V_MAD_I16|V_MAD_I32_I16|V_MAD_U16|V_MAD_U32_U16|
|V_MUL_F16|V_MUL_LO_U16|V_FMAC_F16|V_FMA_F16|
|V_ALIGNBIT_B32|V_ALIGNBYTE_B32||V_PACK_B32_F16|
|V_ASHRREV_I16|V_ASHR_PK_I8_I32|V_ASHR_PK_U8_I32|V_LSHLREV_B16|
|V_LSHRREV_B16|V_MIN*16|V_MAX*16|V_MED3_*16|
|V_AND_B16|V_NOT_B16|V_OR_B16|V_XOR_B16|
|V_MOV_B16|V_SWAP_B16|V_CNDMASK_B16||
|V_SAT_PK4_I4_I8|V_SAT_PK4_U4_U8|V_SAT_PK_U8_I16|V_LDEXP_F16|

|V_RNDNE_F16|V_TRUNC_F16|V_CEIL_F16|V_DIV_FIXUP_F16|
|---|---|---|---|
|V_FLOOR_F16|V_FRACT_F16|V_FREXP_EXP_I16_F16|V_FREXP_MANT_F16|
|V_COS_{F16,BF16}|V_SIN_{F16,BF16}|V_EXP_{F16,BF16}|V_LOG_{F16,BF16}|
|V_RCP_{F16,BF16}|V_RSQ_{F16,BF16}|V_SQRT_{F16,BF16}|V_TANH_{F16,BF16}|
|V_CVT_F16_*|V_CVT_*_{F16, BF16, U16}|V_CVT_PK_*_{F16, BF8, FP8}|V_CVT_PK_{F16, BF8, FP8}_*|
|V_CVT_PK*|V_CVT_SR*||V_BITOP3_B16|
|V_PK_FMA_F32|V_PK_MUL_F32|V_PK_ADD_F32||

<!-- page 82 -->

### 7.2.3. Output Operands

VALU instructions typically write their results to VGPRs specified in the VDST field of the microcode word. A thread only writes a result if the associated bit in the EXEC mask is set to 1, except for certain instructions which declare they are an exception to this rule.

V_CMPX instructions write the result of their comparison (one bit per thread) to the EXEC mask. Both V_CMP and V_CMPX write a full mask of results (32-bits for wave32 ) regardless of the value of EXEC. Inactive lanes write zero into the result mask.

Instructions producing a carry-out (integer add and subtract) write their result to VCC when used in the VOP2 form, and to an arbitrary SGPR-pair when used in the VOP3 form. Inactive lanes write zero into this carry-out.

When the VOP3 form is used, instructions with a floating-point result may apply an output modifier (OMOD field) that multiplies the result by: 0.5, 2.0, or 4.0. Optionally, the result can be clamped (CLAMP field) to the min and max representable range (see next section).

#### 7.2.3.1. Output Operand Modifiers

**Output modifiers** (OMOD) apply to half, single and double floating point results only and scale the result by : 0.5, 2.0, 4.0 or do not scale. Integer and packed float 16 results ignore the OMOD setting.

OMOD is allowed regardless of MODE.denorm setting, but flushes output denorms when OMOD!=0. It has the result of: -0 * OMOD = +0.

Instructions with OMOD!=0 report exceptions, but not: underflow, or inexact. It reports: invalid, input-denormal, divide-by-zero, overflow.

A few opcodes force output denorms to be disabled. _See individual instruction descriptions._

**Output Modifiers are not supported for :**

- V_SWAP_*

- V_PERMLANE

- Integer and bitwise ops

- V_CMP*

- Converts from any integer type

- Converts from FP8/BF8/FP6/BF6/FP4 types

- Packed and/or scaled converts

The **clamp** bit has multiple uses. For V_CMP instructions, setting the clamp bit to 1 indicates that the compare signals if a floating point exception occurs. For integer operations, it clamps the result to the largest and smallest representable value. For floating point operations, it clamps the result to the range: [0.0, 1.0].

<!-- page 83 -->

When CLAMP==1, any NaN result is clamped to zero, and exceptions are reported on the result before CLAMP is applied.

All operands that can produce exceptions quiet SNaNs. _E.g. V_ADD_F32 quiets SNaN but V_MOV_B32 does not._

**Output Clamping** : The clamp instruction bit applies to the following operations and data types:

- Float clamp to [0.0, 1.0]

- Signed Int [INT_MIN, INT_MAX]

- Unsigned int [0, UINT_MAX]

- Bool (V_CMP) enables signaling compare when clamp==1

The clamp bit is not supported for (ignored):

|Bitwise ops|V_MUL/MAD on integers|Min/Max/Med on integers|
|---|---|---|
|V_PERMLANE*|V_PERM_B32|Float DOT instructions|
|V_SWAP and V_SWAPREL|WMMA ops|V_ADD3_NC|
|V_MOV|V_CVT*F32_{BF8,FP8}|V_CNDMASK|
|V_DOT4_I32_IU8|V_DOT4_U32_U8|V_MOVREL|
|V_ADD_LSHL|V_ALIGN*|Bitwise ops|
|V_CMP*_CLASS|V_CMP on integers||
|V_READLANE|V_READFIRSTLANE|V_WRITELANE|
|V_FREXP_EXP|||
|V_MAD_U32|V_MUL_U64|V_PERM_PK*|
|BF16 trans ops|V_CVT_NEAREST||
|Packed and scaled converts||V_CVT_NORM|

### 7.2.4. Denormal and Rounding Modes

The shader program has explicit control over the rounding mode applied and the handling of denormalized inputs and results. The MODE register is set using the S_SETREG instruction; it has separate bits for controlling the behavior of single and double-precision floating-point numbers.

Round and denormal modes can also be set using S_ROUND_MODE and S_DENORM_MODE.

16-bit floats support denormals, infinity and NaN.

_Table 35. Round and Denormal Modes_

|**Field**|**Bit Position**|**Description**|
|---|---|---|
|FP_ROUND|3:0|[1:0] Single-precision round mode.<br>[3:2] Double and Half-precision (FP16) round mode.<br>Round Modes:<br>0=nearest even<br>1= +infinity<br>2= -infinity<br>3= toward zero|

|**Field**|**Bit Position**|**Description**|
|---|---|---|
|FP_DENORM|7:4|[5:4] Single-precision denormal mode.<br>[7:6] Double and Half-precision (FP16) denormal mode.<br>Denormal modes:<br>0 = Flush input and output denorms<br>1 = Allow input denorms, flush output denorms<br>2 = Flush input denorms, allow output denorms<br>3 = Allow input and output denorms|

<!-- page 84 -->

These mode bits do not affect rounding and denormal handling of float global memory atomics.

### 7.2.5. Instructions using SGPRs as Mask or Carry

Every VALU instruction can use SGPRs as a constant, but the following can read or write SGPRs as masks or carry:

|**Read Mask or Carry in**|**Write Carry out**|**Implicitly Reads VCC**|**Implicitly Writes VCC**|
|---|---|---|---|
|V_CNDMASK_B32|V_CMP*|V_DIV_FMAS_F32|V_CMP (_not V_CMPX)_|
|V_CNDMASK_B16|V_ADD_CO_CI_U32|V_DIV_FMAS_F64||
|V_ADD_CO_CI_U32|V_SUB_CO_CI_U32|(fmas reads 3 operands + VCC)||
|V_SUB_CO_CI_U32|V_SUBREV_CO_CI_U32|V_CNDMASK in VOP2||
|V_SUBREV_CO_CI_U32|V_ADD_CO_U32|V_{ADD,SUB,SUBREV}_CO_CI_U<br>32 in VOP2||
||V_SUB_CO_U32<br>V_SUBREV_CO_U32|||
||V_MAD_U64_U32|||
||V_MAD_I64_I32|||
||**Write Data out (not carry)**||**Write Carry out / mask**|
||V_READLANE<br>V_READFIRSTLANE||V_DIV_SCALE_F32<br>V_DIV_SCALE_F64|

"VCC" in the above table refers to VCC in a VOP2 or VOPC encoding.

V_CMPX is the only VALU instruction that writes EXEC.

### 7.2.6. Out-of-Range GPRs

When a source VGPR is out-of-range, it acts as if the instruction indicated VGPR0.

When the destination GPR is out-of-range, the instruction issues to the VALU but does not write the results or report exceptions.

See VGPR Out Of Range Behavior for more information.

### 7.2.7. PERMLANE Specific Rules

V_PERMLANE* may not occur immediately after a V_CMPX. To prevent this, any other VALU opcode may be inserted (e.g. V_NOP).

<!-- page 85 -->

## 7.3. Instructions

The table below lists the complete VALU instruction set by microcode encoding, except for VOP3P instructions which are listed in a later section.

|**VOP3**|**VOP3 - 2 operands**|**VOP2**|**VOP1**|
|---|---|---|---|
|V_ADD3_U32|V_ADD_CO_U32|V_ADD_CO_CI_U32|V_BFREV_B32|
|V_ADD_LSHL_U32|V_ADD_NC_I16|V_ADD_F16|V_CEIL_F16|
|V_ADD_MAX_I32|V_ADD_NC_I32|V_ADD_F32|V_CEIL_F32|
|V_ADD_MAX_U32|V_ADD_NC_U16|V_ADD_F64|V_CEIL_F64|
|V_ADD_MIN_I32|V_AND_B16|V_ADD_NC_U32|V_CLS_I32|
|V_ADD_MIN_U32|V_ASHRREV_I16|V_ADD_NC_U64|V_CLZ_I32_U32|
|V_ALIGNBIT_B32|V_ASHRREV_I64|V_AND_B32|V_COS_BF16|
|V_ALIGNBYTE_B32|V_BCNT_U32_B32|V_ASHRREV_I32|V_COS_F16|
|V_AND_OR_B32|V_BFM_B32|V_CNDMASK_B32|V_COS_F32|
|V_ASHR_PK_I8_I32|V_CVT_PK_BF16_F32|V_CVT_PK_RTZ_F16_F32|V_CTZ_I32_B32|
|V_ASHR_PK_U8_I32|V_CVT_PK_BF8_F32|V_FMAAK_F16|V_CVT_F16_BF8|
|V_BFE_I32|V_CVT_PK_F16_F32|V_FMAAK_F32|V_CVT_F16_F32|
|V_BFE_U32|V_CVT_PK_FP8_F32|V_FMAAK_F64|V_CVT_F16_FP8|
|V_BFI_B32|V_CVT_PK_I16_F32|V_FMAC_F16|V_CVT_F16_I16|
|V_BITOP3_B16|V_CVT_PK_I16_I32|V_FMAC_F32|V_CVT_F16_U16|
|V_BITOP3_B32|V_CVT_PK_NORM_I16_F16|V_FMAC_F64|V_CVT_F32_BF16|
|V_CNDMASK_B16|V_CVT_PK_NORM_I16_F32|V_FMAMK_F16|V_CVT_F32_BF8|
|V_CUBEID_F32|V_CVT_PK_NORM_U16_F16|V_FMAMK_F32|V_CVT_F32_F16|
|V_CUBEMA_F32|V_CVT_PK_NORM_U16_F32|V_FMAMK_F64|V_CVT_F32_F64|
|V_CUBESC_F32|V_CVT_PK_U16_F32|V_LDEXP_F16|V_CVT_F32_FP8|
|V_CUBETC_F32|V_CVT_PK_U16_U32|V_LSHLREV_B32|V_CVT_F32_I32|
|V_CVT_PK_U8_F32|V_CVT_SCALEF32_PK16_BF6_BF16|V_LSHLREV_B64|V_CVT_F32_U32|
|V_CVT_SCALEF32_SR_PK16_BF6_BF16|V_CVT_SCALEF32_PK16_BF6_F16|V_LSHRREV_B32|V_CVT_F32_UBYTE0|
|V_CVT_SCALEF32_SR_PK16_BF6_F16|V_CVT_SCALEF32_PK16_BF6_F32|V_MAX_I32|V_CVT_F32_UBYTE1|
|V_CVT_SCALEF32_SR_PK16_BF6_F32|V_CVT_SCALEF32_PK16_FP6_BF16|V_MAX_NUM_F16|V_CVT_F32_UBYTE2|
|V_CVT_SCALEF32_SR_PK16_FP6_BF16|V_CVT_SCALEF32_PK16_FP6_F16|V_MAX_NUM_F32|V_CVT_F32_UBYTE3|
|V_CVT_SCALEF32_SR_PK16_FP6_F16|V_CVT_SCALEF32_PK16_FP6_F32|V_MAX_NUM_F64|V_CVT_F64_F32|
|V_CVT_SCALEF32_SR_PK16_FP6_F32|V_CVT_SCALEF32_PK8_BF8_BF16|V_MAX_U32|V_CVT_F64_I32|
|V_CVT_SCALEF32_SR_PK8_BF8_BF16|V_CVT_SCALEF32_PK8_BF8_F16|V_MIN_I32|V_CVT_F64_U32|
|V_CVT_SCALEF32_SR_PK8_BF8_F16|V_CVT_SCALEF32_PK8_BF8_F32|V_MIN_NUM_F16|V_CVT_FLOOR_I32_F32|
|V_CVT_SCALEF32_SR_PK8_BF8_F32|V_CVT_SCALEF32_PK8_FP4_BF16|V_MIN_NUM_F32|V_CVT_I16_F16|
|V_CVT_SCALEF32_SR_PK8_FP4_BF16|V_CVT_SCALEF32_PK8_FP4_F16|V_MIN_NUM_F64|V_CVT_I32_F32|
|V_CVT_SCALEF32_SR_PK8_FP4_F16|V_CVT_SCALEF32_PK8_FP4_F32|V_MIN_U32|V_CVT_I32_F64|
|V_CVT_SCALEF32_SR_PK8_FP4_F32|V_CVT_SCALEF32_PK8_FP8_BF16|V_MUL_DX9_ZERO_F32|V_CVT_I32_I16|
|V_CVT_SCALEF32_SR_PK8_FP8_BF16|V_CVT_SCALEF32_PK8_FP8_F16|V_MUL_F16|V_CVT_NEAREST_I32_F32|
|V_CVT_SCALEF32_SR_PK8_FP8_F16|V_CVT_SCALEF32_PK8_FP8_F32|V_MUL_F32|V_CVT_NORM_I16_F16|
|V_CVT_SCALEF32_SR_PK8_FP8_F32|V_CVT_SCALE_PK16_BF16_BF6|V_MUL_F64|V_CVT_NORM_U16_F16|
|V_CVT_SR_PK_BF16_F32|V_CVT_SCALE_PK16_BF16_FP6|V_MUL_HI_I32_I24|V_CVT_OFF_F32_I4|
|V_CVT_SR_PK_F16_F32|V_CVT_SCALE_PK16_F16_BF6|V_MUL_HI_U32_U24|V_CVT_PK_F16_BF8|
|V_DIV_FIXUP_F16|V_CVT_SCALE_PK16_F16_FP6|V_MUL_I32_I24|V_CVT_PK_F16_FP8|
|V_DIV_FIXUP_F32|V_CVT_SCALE_PK16_F32_BF6|V_MUL_U32_U24|V_CVT_PK_F32_BF8|
|V_DIV_FIXUP_F64|V_CVT_SCALE_PK16_F32_FP6|V_MUL_U64|V_CVT_PK_F32_FP8|
|V_DIV_FMAS_F32|V_CVT_SCALE_PK8_BF16_BF8|V_OR_B32|V_CVT_U16_F16|
|V_DIV_FMAS_F64|V_CVT_SCALE_PK8_BF16_FP4|V_PK_FMAC_F16|V_CVT_U32_F32|
|V_DIV_SCALE_F32|V_CVT_SCALE_PK8_BF16_FP8|V_SUBREV_CO_CI_U32|V_CVT_U32_F64|
|V_DIV_SCALE_F64|V_CVT_SCALE_PK8_F16_BF8|V_SUBREV_F16|V_CVT_U32_U16|
|V_FMA_DX9_ZERO_F32|V_CVT_SCALE_PK8_F16_FP4|V_SUBREV_F32|V_EXP_BF16|

|**VOP3**|**VOP3 - 2 operands**|**VOP2**|**VOP1**|
|---|---|---|---|
|V_FMA_F16|V_CVT_SCALE_PK8_F16_FP8|V_SUBREV_NC_U32|V_EXP_F16|
|V_FMA_F32|V_CVT_SCALE_PK8_F32_BF8|V_SUB_CO_CI_U32|V_EXP_F32|
|V_FMA_F64|V_CVT_SCALE_PK8_F32_FP4|V_SUB_F16|V_FLOOR_F16|
|V_LERP_U8|V_CVT_SCALE_PK8_F32_FP8|V_SUB_F32|V_FLOOR_F32|
|V_LSHL_ADD_U32|V_CVT_SR_BF8_F16|V_SUB_NC_U32|V_FLOOR_F64|
|V_LSHL_ADD_U64|V_CVT_SR_BF8_F32|V_SUB_NC_U64|V_FRACT_F16|
|V_LSHL_OR_B32|V_CVT_SR_FP8_F16|V_XNOR_B32|V_FRACT_F32|
|V_MAD_CO_I64_I32|V_CVT_SR_FP8_F32|V_XOR_B32|V_FRACT_F64|
|V_MAD_CO_U64_U32|V_LDEXP_F32||V_FREXP_EXP_I16_F16|
|V_MAD_I16|V_LDEXP_F64||V_FREXP_EXP_I32_F32|
|V_MAD_I32_I16|V_LSHLREV_B16||V_FREXP_EXP_I32_F64|
|V_MAD_I32_I24|V_LSHRREV_B16||V_FREXP_MANT_F16|
|V_MAD_NC_I64_I32|V_LSHRREV_B64||V_FREXP_MANT_F32|
|V_MAD_NC_U64_U32|V_MAXIMUM_F16||V_FREXP_MANT_F64|
|V_MAD_U16|V_MAXIMUM_F32||V_LOG_BF16|
|V_MAD_U32|V_MAXIMUM_F64||V_LOG_F16|
|V_MAD_U32_U16|V_MAX_I16||V_LOG_F32|
|V_MAD_U32_U24|V_MAX_I64||V_MOVRELD_B32|
|V_MAX3_I16|V_MAX_U16||V_MOVRELSD_2_B32|
|V_MAX3_I32|V_MAX_U64||V_MOVRELSD_B32|
|V_MAX3_NUM_F16|V_MBCNT_HI_U32_B32||V_MOVRELS_B32|
|V_MAX3_NUM_F32|V_MBCNT_LO_U32_B32||V_MOV_B16|
|V_MAX3_U16|V_MINIMUM_F16||V_MOV_B32|
|V_MAX3_U32|V_MINIMUM_F32||V_MOV_B64|
|V_MAXIMUM3_F16|V_MINIMUM_F64||V_NOP|
|V_MAXIMUM3_F32|V_MIN_I16|||
|V_MAXIMUMMINIMUM_F16|V_MIN_I64||V_NOT_B16|
|V_MAXIMUMMINIMUM_F32|V_MIN_U16||V_NOT_B32|
|V_MAXMIN_I32|V_MIN_U64||V_PERMLANE16_SWAP_B32|
|V_MAXMIN_NUM_F16|V_MUL_HI_I32||V_PIPEFLUSH|
|V_MAXMIN_NUM_F32|V_MUL_HI_U32||V_PRNG_B32|
|V_MAXMIN_U32|V_MUL_LO_U16||V_RCP_BF16|
|V_MED3_I16|V_MUL_LO_U32||V_RCP_F16|
|V_MED3_I32|V_OR_B16||V_RCP_F32|
|V_MED3_NUM_F16|V_PACK_B32_F16||V_RCP_F64|
|V_MED3_NUM_F32|V_PERMLANE16_VAR_B32||V_RCP_IFLAG_F32|
|V_MED3_U16|V_PERMLANEX16_VAR_B32||V_READFIRSTLANE_B32|
|V_MED3_U32|V_PERMLANE_IDX_GEN_B32||V_RNDNE_F16|
|V_MIN3_I16|V_READLANE_B32||V_RNDNE_F32|
|V_MIN3_I32|V_SUBREV_CO_U32||V_RNDNE_F64|
|V_MIN3_NUM_F16|V_SUB_CO_U32||V_RSQ_BF16|
|V_MIN3_NUM_F32|V_SUB_NC_I16||V_RSQ_F16|
|V_MIN3_U16|V_SUB_NC_I32||V_RSQ_F32|
|V_MIN3_U32|V_SUB_NC_U16||V_RSQ_F64|
|V_MINIMUM3_F16|V_TRIG_PREOP_F64||V_SAT_PK4_I4_I8|
|V_MINIMUM3_F32|V_WRITELANE_B32||V_SAT_PK4_U4_U8|
|V_MINIMUMMAXIMUM_F16|V_XOR_B16||V_SAT_PK_U8_I16|
|V_MINIMUMMAXIMUM_F32|||V_SIN_BF16|
|V_MINMAX_I32|||V_SIN_F16|
|V_MINMAX_NUM_F16|**One Operand:**||V_SIN_F32|
|V_MINMAX_NUM_F32|V_CVT_PK_BF8_F16||V_SQRT_BF16|
|V_MINMAX_U32|V_CVT_PK_FP8_F16||V_SQRT_F16|

<!-- page 86 -->

<!-- page 87 -->

|**VOP3**|**VOP3 - 2 operands**|**VOP2**|**VOP1**|
|---|---|---|---|
|V_MQSAD_PK_U16_U8|V_S_EXP_F16||V_SQRT_F32|
|V_MQSAD_U32_U8|V_S_EXP_F32||V_SQRT_F64|
|V_MSAD_U8|V_S_LOG_F16||V_SWAPREL_B32|
|V_MULLIT_F32|V_S_LOG_F32||V_SWAP_B16|
|V_OR3_B32|V_S_RCP_F16||V_SWAP_B32|
|V_PERMLANE16_B32|V_S_RCP_F32||V_TANH_BF16|
|V_PERMLANEX16_B32|V_S_RSQ_F16||V_TANH_F16|
|V_PERMLANE_BCAST_B32|V_S_RSQ_F32||V_TANH_F32|
|V_PERMLANE_DOWN_B32|V_S_SQRT_F16||V_TRUNC_F16|
|V_PERMLANE_UP_B32|V_S_SQRT_F32||V_TRUNC_F32|
|V_PERMLANE_XOR_B32|||V_TRUNC_F64|
|V_PERM_B32||||
|V_PERM_PK16_B4_U4||||
|V_PERM_PK16_B6_U4||||
|V_PERM_PK16_B8_U4||||
|V_QSAD_PK_U16_U8||||
|V_SAD_HI_U8||||
|V_SAD_U16||||
|V_SAD_U32||||
|V_SAD_U8||||
|V_XAD_U32||||
|V_XOR3_B32||||

**VOPC - Compare Ops**

||_VOPC writes to VCC, VOP3 writes compare result to any SGPR_|||
|---|---|---|---|
|V_CMP<br>V_CMPX|I16, I32, I64, U16, U32, U64|F, LT, EQ, LE, GT, LG, GE, T|write VCC<br>write exec|
|V_CMP<br>V_CMPX|F16, F32, F64|F, LT, EQ, LE, GT, LG, GE, T,<br>O, U, NGE, NLG, NGT, NLE, NEQ, NLT<br>(T = True, F = False, O = total order, U = unordered, "N"<br>= Not (inverse) compare)|write VCC<br>write exec|
|V_CMP_CLASS<br>V_CMPX_CLASS|F16, F32, F64|Test for any combination of: signaling-NaN, quiet-NaN,<br>positive or negative: infinity, normal, subnormal, zero.|write VCC<br>write exec|

## 7.4. 16-bit Math and VGPRs

VALU instructions that operate on 16-bit data (non-packed) can separately address the two halves of a 32-bit VGPR.

16-bit VGPR-pairs are packed into a 32-bit VGPRs: the 32-bit VGPR "V0" contains two 16-bit VGPRs: "V0.L" representing V0[15:0] and "V0.H" representing V0[31:16].

How this addressing is encoded in the ISA varies by the instruction encoding: The 16-bit instructions can be encoded using VOP1/2/C as well as VOP3 / VOP3P.

**16-bit VGPR Naming**

The 32-bit VGPR is "V0". The two halves are called "V0.L" and "V0.H".

**VOP1, VOP2, VOPC Encoding of 16-bit VGPRs**

SRC/DST[6:0] = 32-bit VGPR address;

<!-- page 88 -->

SRC/DST[7] = (1=hi, 0=lo half)

In this encoding, only 256 16-bit VGPRs can be addressed.

**VOP3, VOP3P Encoding of 16-bit VGPRs**

SRC/DST[7:0] = 32-bit VGPR address, OPSEL = high/low.

In this encoding, a wave can address 512 16-bit VGPRs.

The packing shown below allows reading or writing in one cycle:

- 32 lanes of one 32-bit VGPR: V0

- 32 lanes of two 16-bit VGPRs (a pair, as used by packed math): V0.L and V0.H

![](images/x405.png)

## 7.5. 8-bit Math

These formats are supported in DOT, WMMA and CVT operations. The ISA does not allow directly addressing individual 8-bit quantities in VGPRs. The following table provides the numeric ranges based on the data format and bias selection.

Terminology: "S.11.111" (Max normal for FP6) describes 6 binary bits: sign bit, 2 bits of exponent (all set to 1), and 3 bits of mantissa all set to 1.

|**Fmt**|**Sign-Exp-**<br>**Mant**|**Bias**|**+0**<br>**-0**|**INF,**<br>**-INF**|**NaN,**<br>**-NaN**|**Max**|**Min**<br>**(norm)**|**Min (subnorm)**|
|---|---|---|---|---|---|---|---|---|
|FP16|E5M10|15|+: 0x0000<br>-: 0x8000|+: 0x7C00<br>-: 0xFC00|(normal)|65504|6.10352E-05|5.96046E-08|
|FP8|E4M3|7|+: 0x00<br>-: 0x80|N/A|+: 0x7F<br>-: 0xFF|448|2.0E-06|2.0E-09|
|BF8|E5M2|15|+: 0x00<br>-: 0x80|+: 0x7C<br>-: 0xFC|+: 0x7D-7F<br>-: 0xFD-FF|57344|2E-14|2.0E-16|
|FP6|E2M3|1|0|N/A|N/A|S.11.111 = +/-<br>7.5|<br>S.01.000 = +/-<br>1.0|S.00.001 = +/-<br>0.125|
|BF6|E3M2|3|0|N/A|N/A|S.111.11 = +/-<br>28.0|<br>S.001.00 = +/-<br>0.25|S.000.01 = +/-<br>0.0625|
|FP4|E2M1|1|0|N/A|N/A|S.11.1 = +/-<br>6.0|S01.0 = +/-1.0|S.00.1 = +/- 0.5|

## 7.6. Data Conversion Operations

Common restrictions on data conversion operations:

- Input modifiers (neg, abs) are not supported

- Rounding is RNE (except for "SR" ops, which truncate)

- OMOD is not supported

- CLAMP is not supported for conversions from BF8/FP8 or smaller floats

- FP16_OVFL applies when the destination is FP16 or BF16

<!-- page 89 -->

- OPSEL has limited support in convert operations: see next section for specifics

### 7.6.1. Data Convert Instruction Types

**Normal / Single** Convert one value in a source register into one value in a destination register

**Packed ("PK")** Convert two consecutive values in source register(s) into two values in destination register(s)

**Stochastic Rounded** add a pseudo-random value (unique per lane) to each source value, then truncate

Stochastic rounding adds bits from a source VGPR supplying a random value to the input data value and then truncates to the smaller precision result type. Due to the small range of F8, the result of conversion from FP32 to F8 has an option to be clamped +/-MAX normal value instead of +/-INF.

Convert with Stochastic Round:

- one source has the number to convert and the other has a random number used in rounding

- These ops add a random value from the specified VGPR and then truncate to the smaller result data type

- For convert ops requiring a Stochastic Rounding Value over multiple passes, an updated random number is generated every pass.

  - Multipass: FP32, FP16 or BF16 to FP4 or FP6

  - The VGPR holding the PRNG is not updated; the new pseudo-random value is created internally via V_PRNG_B32 but not written

### 7.6.2. OPSEL with FP8 and BF8 Conversions

|V_CVT_PK_FP8_F32<br>V_CVT_PK_BF8_F32|16-bits of data written represents two packed 8-bit values.<br>case OPSEL[3]:<br>0: write DST[15:0], preserve DST[31:16]<br>1: write DST[31:16], preserve DST[15:0]|
|---|---|
|V_CVT_SR_FP8_F32<br>V_CVT_SR_BF8_F32|case OPSEL[3:2]:<br>0: write DST[7:0], preserve other DST bits<br>1: write DST[15:8], preserve other DST bits<br>2: write DST[23:16], preserve other DST bits<br>3: write DST[31:24], preserve other DST bits|
|V_CVT_PK_F32_FP8<br>V_CVT_PK_F32_BF8|SourceData[15:0] = (SRC0 >> (16 * OPSEL[0])) & 0xFFFF|
|V_CVT_F32_FP8<br>V_CVT_F32_BF8|SourceData[7:0] = (SRC0 >> (8 * OPSEL[0:1])) & 0xFF|
|V_CVT_PK_FP8_F16<br>V_CVT_PK_BF8_F16|OPSEL[3]==0: write DST[15:0]; else write DST[31:16] and preserve other DST bits.<br>opsel[2:0] must be zero.|
|V_CVT_SR_FP8_F16<br>V_CVT_SR_BF8_F16|OPSEL[3:2]: 0=write [7:0], 1=[15:8], 2=[23:16], 3=[31:24]; and preserve other DST bits.<br>opsel[1] must be zero.|
|V_CVT_PK_BF16_F32<br>V_CVT_PK_F16_F32|Convert 2 source-VGPRs into one packed VGPR|
|V_CVT_PK_F16_FP8<br>V_CVT_PK_F16_BF8|SourceData[15:0] = OPSEL[0] ? Src0[31:16] : Src0[15:0]; write full 32-bits.|
|V_CVT_F16_FP8<br>V_CVT_F16_BF8|OPSEL[0:1] selects source byte; writes Dest = {16’h0, F8_to_F16(source selected)}|

|V_CVT_PK_FP8_F16<br>V_CVT_PK_BF8_F16|OPSEL[3] controls dest. 0: write to DST[15:0], 1: write to DST[31:16]; preserve other<br>bits|
|---|---|
|V_CVT_PK_F16_FP8<br>V_CVT_PK_F16_BF8|tmp[15:0] = (opsel[0] ? src0[31:16] : src0[15:0] )<br>Result[31:16] = FP8_to_FP16( tmp[7:0] )<br>Result[15:0] = FP8_to_FP16( tmp[15:8] )|
|V_ASHR_PK_I8_I32<br>V_ASHR_PK_U8_I32|Convert 32-bit to 8-bit integer with saturation.<br>Result[15:8] = SAT_UI8(src1 >>> src2[4:0])<br>Result[7:0] = SAT_UI8(src0 >>> src2[4:0])|
|V_SAT_PK4_U4_U8<br>V_SAT_PK4_I4_I8|Convert 8-bit to 4-bit integer, saturating to max representable value. Result is in<br>[15:0]|

<!-- page 90 -->

These instructions do not support ABS, NEG, OMOD or CLAMP. CVT_PK_*_F32 uses round-to-nearest-even; others do not need rounding (except CVT_SR opcodes: uses truncate). CVT_PK_F16_* does not support DPP.

The FP16_OVFL flag is applied to data conversions from F32 to FP8/BF8 formats. The overflow behaviour is specified in the table below:

||**Destination Value**||||
|---|---|---|---|---|
||FP8||BF8||
|**Source Value**|FP16_OVFL=1|FP16_OVFL=0|FP16_OVFL=1|FP16_OVFL=0|
|NaN|NaN|NaN|NaN|NaN|
|±Inf for CVT_SCALE ops|NaN|NaN|NaN|±Inf|
|±Inf for other convert ops|±max_E4M3|NaN|±max_E5M2|±Inf|
|Greater than max FP8 magnitude|±max_E4M3|NaN|±max_E5M2|±Inf|

### 7.6.3. Conversion with Scale

The V_CVT_SCALE_* opcodes perform a conversion between 4-, 6-, or 8-bit floating point values and 16- or 32-bit floats. These instructions source a block shared exponent scale value which is applied to the 4/6/8-bit value’s exponent. The scale is in E8M0 (bias 127) format and is shared by each group of 16 values along the K-dimension.

Conversions from 4/6/8-bit to 16/32-bit ("*_SCALE_*") use 4 8-bit scales per VGPR lane and uses OPSEL is used to select which set of 4 scales to use. If an inline constant is used for the scale factor, the 8-bit value must be replicated to 16 bits. Conversions from 16/32-bit to 4/6/8-bit ("*_SCALEF32*_") store 1 scale per VGPR lane as a float32 (scale is the exponent field, bits[30:23]).

The tables below show which sets of scale factors (Vscale) apply to which lanes of data (SRC0).

_Table 36. Scale selection for convert from F4 and F6, 16x16 matrix_

||Block32 (opsel[2]==0)||Block16 (opsel[2]==1)||
|---|---|---|---|---|
|OPSEL[1:0]|Lane0..15 of SRC0|Lane16..31 of SRC0|Lane0..15 of SRC0|Lane16..31 of SRC0|
|00|Lane0..15 of Vscale[7:0]|Lane 0..15 of<br>Vscale[15:8]|Lane0..15 of Vscale[7:0]|Lane 0..15 of<br>Vscale[23:16]|
|01|Lane16..31 of Vscale[7:0]|Lane 16..31 of<br>Vscale[15:8]|Lane16..31 of Vscale[7:0]|Lane 16..31 of<br>Vscale[23:16]|
|10|Lane0..15 of<br>Vscale[23:16]|Lane 0..15 of<br>Vscale[31:24]|Lane0..15 of Vscale[15:8]|Lane 0..15 of<br>Vscale[31:24]|
|11|Lane16..31 of<br>Vscale[23:16]|Lane 16..31 of<br>Vscale[31:24]|Lane16..31 of<br>Vscale[15:8]|Lane 16..31 of<br>Vscale[31:24]|

<!-- page 91 -->

- The above conversions ignore OPSEL[3].

**Conversion to/from E5M3:**

These instructions use the CLAMP=1 bit to indicate "E5M3" instead of FP8:

- V_CVT_PK_FP8_F32

- V_CVT_SR_FP8_F32

- V_CVT_F32_FP8

_Table 37. Scale selection for convert from F8_

||Block32 (opsel[3]==0)||Block16 (opsel[3]==1)||
|---|---|---|---|---|
|OPSEL[2:0]|Lane0..15 of SRC0|Lane16..31 of SRC0|Lane0..15 of SRC0|Lane16..31 of SRC0|
|000|Lane0..15 of Vscale[7:0]|← same|Lane0..15 of Vscale[7:0]|Lane 0..15 of<br>Vscale[15:8]|
|001|Lane16..31 of Vscale[7:0]|← same|Lane0..15 of Vscale[7:0]|Lane 0..15 of<br>Vscale[15:8]|
|010|Lane0..15 of<br>Vscale[23:16]|← same|Lane16..31 of<br>Vscale[23:16]|Lane 16..31 of<br>Vscale[31:24]|
|011|Lane16..31 of<br>Vscale[23:16]|← same|Lane16..31 of<br>Vscale[23:16]|Lane 16..31 of<br>Vscale[31:24]|
|100|Lane0..15 of Vscale[15:8]|← same|reserved|reserved|
|101|Lane16..31 of<br>Vscale[15:8]|← same|reserved|reserved|
|110|Lane0..15 of<br>Vscale[31:24]|← same|reserved|reserved|
|111|Lane16..31 of<br>Vscale[31:24]|← same|reserved|reserved|

The opcodes in this family of convert ops indicate how many values are packed into the result: PK8 or PK16.

All convert opcodes operating on FP6/BF6/FP4 data must use only VGPR sources for any operand slots > 32 bit. V_CVT_SCALE_* instructions may use only VGPRs for SRC0, not scalar inputs. V_CVT_SCALE_* instructions destination VGPR(s) must not overlap any of its source VGPR(s).

V_CVT_SCALE_PK* can also convert from FP32/FP16/BF16 into FP4/6/8.

Example: V_CVT_SCALEF32_PK16_F32_FP6

- Input data is 16 VGPRs with each lane holding one column (M=0..31), and each VGPR holding 1 row (N=0..15) across lanes 0..31.

- Input Exponent scales are in one VGPR across all lanes in bits [30:23]. Each exponent scale is used for 32 M-dimension values.

- Output data is 3 VGPRs x 32 lanes: N=0, M=0..31 is in lane0 VGPRs0..2; N=1, M=0..31 in lane1 etc. In the VGPR, the lowest M is in the lowest bit position.

## 7.7. Packed Math

**Packed math** is a form of operation that accelerates arithmetic on two values packed into the same VGPR. It performs operations on two 16-bit values within a DWORD as if they were separate threads. For example, a packed add of V0=V1+V2 is really two separate adds: adding the low 16 bits of each DWORD and storing the

<!-- page 92 -->

result in the low 16 bits of V0, and adding the high halves and storing the result in the high 16 bits of V0.

Packed math uses the instructions below and the microcode format "VOP3P". This format has OPSEL and NEG fields for both the low and high operands, and does not have ABS and OMOD.

_Table 38. Packed Math Opcodes:_

||**Packed Math ops**||
|---|---|---|
|V_PK_MUL_F16|V_PK_MINIMUM_F16|V_PK_FMA_F16|
|V_PK_ADD_F16|V_PK_MAXIMUM_F16|V_PK_FMAC_F16|
|V_PK_MIN_NUM_F16|V_PK_MAX_NUM_F16||
|V_PK_ADD_I16|V_PK_MIN_I16|V_PK_MAD_I16|
|V_PK_ADD_U16|V_PK_MIN_U16|V_PK_MAD_U16|
|V_PK_SUB_I16|V_PK_MAX_I16|V_PK_MUL_LO_U16|
|V_PK_SUB_U16|V_PK_MAX_U16||
|V_FMA_MIX_F32|V_FMA_MIXHI_F16|V_FMA_MIXLO_F16|
|V_PK_LSHLREV_B16|V_PK_LSHRREV_B16|V_PK_ASHRREV_I16|
|V_DOT4_I32_IU8|V_DOT4_U32_U8|V_DOT8_I32_IU4|
|V_DOT8_U32_U4|||
|V_PK_ADD_F32|V_PK_MUL_F32||
|V_PK_FMA_F32|V_PK_ADD_BF16|V_PK_MUL_BF16|
|V_PK_FMA_BF16|V_PK_MIN_BF16|V_PK_MAX_BF16|
|V_PK_ADD_{MIN,MAX}_{I16,U16}|V_ADD_{MIN,MAX}_{I32,U32}|V_PK_{MIN,MAX}3_{I16,U16}|
|V_PK_MIN3_NUM_F16|V_PK_MAX3_NUM_F16||
|V_PK_MINIMUM3_F16|V_PK_MAXIMUM3_F16||
|V_FMA_MIXHI_BF16|V_FMA_MIXLO_BF16|V_FMA_MIX_F32_BF16|

PK_*_BF16 ops:

- supports Round-to-nearest-even only (ignoring MODE.round).

- PK_{FMA, ADD, MUL}_BF16 use FP16_OVFL to control clamping the result to +/- MAX or infinity.

- ignores DENORM controls from the MODE register and preserves denorms (does not flush input or output denorms.

- BF16 using inline constants must use OPSEL to select the upper 16-bits

- does not report arithmetic exceptions

Packed Min3 and Max3 ops:

- No OMOD support

- No ABS support

- CLAMP is RELU for MIN3/MAX3 on I16 data, and ignored for V_PK_MAX3_U16 and V_PK_MIN3_U16

- Supports OPSEL using OPSEL[2:0] and OPSEL_HI[2:0]

V_FMA_MIX* and WMMA instructions are not packed math, but perform a single FMA operation on a mixture of 16- and 32-bit inputs. They are listed here because they use the VOP3P encoding. Matrix multiply operations are described in a later section.

**VOP3P Instruction Fields**

![](images/x356.png)

<!-- page 93 -->

|**Field**|**Size**|**Description**|
|---|---|---|
|OP|8|instruction opcode|
|SRC0|9|first instruction argument. May come from: VGPR, SGPR, VCC, M0, exec or a constant|
|SRC1|9|second instruction argument. May come from: VGPR, SGPR, VCC, M0, exec or a constant .<br>Instructions that do not use this field should set it to 0x80 (inline-zero).|
|SRC2|9|third instruction argument. May come from: VGPR, SGPR, VCC, M0, exec or a constant .<br>Instructions that do not use this field should set it to 0x80 (inline-zero).|
|VDST|8|VGPR that takes the result.|
|NEG|3|negate the input (invert sign bit) for the lower-16-bit operand. float inputs only.<br>bit 0 is for src0, bit 1 is for src1 and bit 2 is for src2.<br>For V_FMA_MIX* opcodes, this modifies all inputs.<br>For DOT…IU… and WMMA: see the wmma section and NEG[2] behavior is undefined.|
|NEG_HI|3|negate the input (invert sign bit) for the higher-16-bit operand. float inputs only.<br>bit 0 is for src0, bit 1 is for src1 and bit 2 is for src2.<br>For V_FMA_MIX* opcodes, this acts as an ABS (absolute value) modifier.<br>For DOT…IU… and WMMA: see the wmma section|
|OPSEL|3|Select the high (1) or low (0) operand as input to the operation that results in the lower-half of the<br>destination. [0] = src0, [1] = src1, [2] = src2<br>If either the source operand or destination operand is 32bits, the corresponding OPSEL bit must set<br>to zero. V_PK_*_F32 is the exception to that rule, and OPSEL is allowed and selects the high or low<br>DWORD._This rule does not apply to_**_MIX_**_instructions, which have a unique interpretation of OPSEL. See_<br>_notes below._<br>OPSEL works for 16-bit VGPR, SGPR and literal-constant sources; for inline constant sources OPSEL<br>must be zero (value only exists in lower 16 bits), except for BF16 sources that use OPSEL to select the<br>upper 16 bits.|
|OPSEL_HI|3|Select the high (1) or low (0) operand as input to the operation that results in the upper-half of the<br>destination. [0] = src0, [1] = src1, [2] = src2. Concatenation of ISA fields {OPSLH2, OPSLH}. If either<br>the source operand or destination operand is 32bits, the corresponding OPSEL_HI bit must set to<br>zero. V_PK_*_F32 is the exception to that rule, and OPSEL_HI is allowed and selects the high or low<br>DWORD._This rule does not apply to_**_MIX_**_instructions, which have a unique interpretation of OPSEL. See_<br>_notes below._|
|CM|1|clamp result.<br>Float arithmetic: clamp result to [0, 1.0]; -0 is clamped to +0.<br>Signed integer arithmetic: clamp result to [INT_MIN, INT_MAX]<br>Unsigned integer arithmetic: clamp result to [0, UINT_MAX]<br>Where "INT_MIN" and "INT_MAX" are the largest negative and positive representable integers for<br>the size of integer being used (16, 32 or 64 bit). "UINT_MAX" is the largest unsigned int.<br>V_PK_ADD_{MIN,MAX}_I16, V_ADD_{MIN,MAX}_I32: overflow values are clamped before<br>comparison (regardless of clamp bit), and clamp bit control RELU.<br>V_PK_ADD_{MIN,MAX}_U16, V_ADD_{MIN,MAX}_U32: overflow values are clamped before<br>comparison (regardless of clamp bit), and clamp bit is ignored.<br>Some individual instructions have different clamp behavior.|

OPSEL for MIX instructions

MIX, MIXLO and MIXHI interpret OPSEL and OPSEL_HI as three 2-bit fields, one per source operand: { OPSEL_HI[0], OPSEL[0] } controls source0;

{ OPSEL_HI[1], OPSEL[1] } controls source1;

{ OPSEL_HI[2], OPSEL[2] } controls source2.

These 2-bit fields control source-selection for each of the 3 source operands:

2’b00: Src[31:0] as FP32

2’b01: Src[31:0] as FP32

<!-- page 94 -->

2’b10: Src[15:0] as FP16
2’b11: Src[31:16] as FP16

V_WMMA…**IU**… and V_DOT4…**IU**… with NEG:

These instructions use the NEG[1:0] bits to indicate signed (0=unsigned, 1=signed) per input source instead of meaning "negate". NEG[2] and NEG_HI must be set to zero (behavior is undefined).

**WMMA_***

No OPSEL (SWMMA uses for sparsity-set select) , ABS, NEG, OMOD, DPP, FP16_OVFL or clamp support. Matrix sources A and B must come from VGPRs; C may be a VGPR or inline constant. Exceptions are not reported.

### 7.7.1. Scalar Constants with Packed Math

This section defines the rules for scalar constants in packed math operations and how much data is read per operand.

|**Input Type**|**PK_F16**|**PK_F32**|
|---|---|---|
||All cases use OPSEL to select high<br>or low 16 bits per op.||
|VGPR|1 VGPR|2 VGPRs. OPSEL selects high/low<br>dword|
|SGPR|1 SGPR|1 SGPR (replicated 2x, OPSEL not<br>used)|
|Literal32<br>M0<br>{31’h0, SCC}|like SGPR|replicates literal to 64 bits. no<br>OPSEL (redundant)|
|Literal64|Invalid|Invalid|
|EXEC|invalid|invalid|
|Inline Const|{16’h0, const}|32-bit const. no OPSEL|

V_PK_*_F32 when a source operand is a scalar: the SGPR address must be an even SGPR.

### 7.7.2. Inline Constants with Packed Math

Inline constants may be used with packed math, but they require the use of OPSEL. Inline constants produce a value in only the low 16-bits of the 32-bit constant value. Inline constants used with float 16-bit sources produce an F16 constant value. Without using OPSEL, only the lower half of the source would contain the constant. To use the inline constant in both halves, use OPSEL to select the lower input for both low and high sources.

BF16 uses 32-bit float constants and then the BF16 operand selects the upper 16 bits of the FP32 constant (matches the definition of BF16).

For WMMA and DOT instructions sourcing 16-bit data, the LSBs of the inline constant value are used.

Any packed math instructions (excluding WMMA) that have source float data sizes less than 16 bits do not work with inline constants. 8-bit and 4-bit integer inlines constants work as expected.

<!-- page 95 -->

|**Opcode**|**inline**|**OPSEL**|
|---|---|---|
|DOT4_I32_IU8|use 32bit inline src0/1 (ignore OPSEL)|OPSEL/OPSEL_HI on src0/1|
|DOT8_I32_IU4|use 32bit inline src0/1 (ignore OPSEL)|OPSEL/OPSEL_HI on src0/1|
|DOT4_U32_U8|use 32bit inline src0/1 (ignore OPSEL)|OPSEL/OPSEL_HI on src0/1|
|DOT8_U32_U4|use 32bit inline src0/1 (ignore OPSEL)|OPSEL/OPSEL_HI on src0/1|

## 7.8. Dual Issue VALU (VOPD)

The VOPD instruction encoding allows a single shader instruction to encode two separate VALU operations that are executed in parallel. The two operations must be independent of each other. This instruction has certain restrictions that must be met - hardware **does not function correctly** if they are not. This instruction format is legal only for wave32.

The instruction defines 2 operations, named "X" and "Y", each with their own source and destination VGPRs. The two instructions packed into this one encoding are referred to as OpcodeX and OpcodeY.

- OpcodeX sources data from SRCX0 (a VGPR, SGPR or constant), and VSRCX1 (a VGPR);

- OpcodeY sources data from SRCY0 (a VGPR, SGPR or constant), and VSRCY1 (a VGPR).

**Restrictions :**

- Must not use DPP

- Each of the two instructions may use up to 2 VGPRs

- Each instruction in the pair may use at most 1 SGPR or they may share a single literal

  - Legal combinations for the dual-op: at most 2 SGPRs, or 1 SGPR + 1 literal, or share a literal.

     - SCC and EXEC as data count as one SGPR

- Instructions must not exceed the VGPR source-cache port limits

  - SRCX0 and SRCY0 must come from different VGPR banks (bank# = SRC % 4), or be the same VGPR and same sized operand. Same for SRC1.

  - Each cache has 3 read ports: one dedicated to SRC0, one dedicated to SRC1 and one for SRC2

     - A cache can read all 3 of them at once, but it can’t read two SRC0’s at once (or SRC1/2).

  - VSRCX1 and VSRCY1 must use different banks (or be the same VGPR and same size operand). ▪ SRC0 and SRC1 may come from the same VGPR only if they have the same operand size

     - FMAMK is an exception : V = S0 + K * S1 ("S1" uses the SRC2 read port)

     - V_MOV_B32 when in OPY uses SRC2 (not SRC0) if OPX is also a V_MOV_B32.

  - If both operations use the SRC2 input, then one SRC2 input must be even and the other SRC2 input must be odd. The following operations use SRC2: FMAMK_F32 (second input operand)

  - These are hard rules - the instruction does not function if these rules are broken

- The pair of instructions combined have the following restrictions:

  - At most one 32-bit literal constant (64-bit literal is not allowed), or they may share the same literal

  - Dest VGPRs: one must be even and the other odd

  - If the VOPD is multi-cycle, the OPX instruction must not overwrite sources of the OPY instruction.

     - VOPD is multi-cycle if the OPX instruction is multicycle (in certain products): fma_f64, add_f64, mul_f64, min_num_f64, max_num_f64

**VOPD Instruction Fields**

<!-- page 96 -->

![](images/x358.png)

|**Field**|**Size**|**Description**|
|---|---|---|
|OPX|4|instruction opcode for the X operation|
|OPY|5|instruction opcode for the Y operation|
|SRCX0|9|Source 0 for X operation. May be a VGPR, SGPR, exec, inline or literal constant|
|SRCY0|9|Source 0 for Y operation. May be a VGPR, SGPR, exec, inline or literal constant|
|VSRCX1|8|Source 1 for X operation. Must be a VGPR._Ignored for V_MOV_B32_|
|VSRCY1|8|Source 1 for Y operation. Must be a VGPR._Ignored for V_MOV_B32_|
|VDSTX|8|Destination VGPR for X operation.|
|VDSTY|7|Destination VGPR for Y operation. vdstY specifies bits [7:1]. The LSB of the destination address is:<br>~vdstX[0]. vdstX and vdstY: one must be even and the other is an odd VGPR.|

**OPX Opcodes :**

|**#**|**Opcode**|**#**|**Opcode**|
|---|---|---|---|
|0|V_DUAL_FMAC_F32|6|V_DUAL_SUBREV_F32|
|1|V_DUAL_FMAAK_F32|7|V_DUAL_MUL_DX9_ZERO_F32|
|2|V_DUAL_FMAMK_F32|8|V_DUAL_MOV_B32|
|3|V_DUAL_MUL_F32|9|V_DUAL_CNDMASK_B32|
|4|V_DUAL_ADD_F32|10|V_DUAL_MAX_NUM_F32|
|5|V_DUAL_SUB_F32|11|V_DUAL_MIN_NUM_F32|

**OPY Opcodes :**

|**#**|**Opcode**|**#**|**Opcode**|
|---|---|---|---|
|0|V_DUAL_FMAC_F32|10|V_DUAL_MAX_NUM_F32|
|1|V_DUAL_FMAAK_F32|11|V_DUAL_MIN_NUM_F32|
|2|V_DUAL_FMAMK_F32|16|V_DUAL_ADD_NC_U32|
|3|V_DUAL_MUL_F32|17|V_DUAL_LSHLREV_B32|
|4|V_DUAL_ADD_F32|20|V_DUAL_SUB_NC_U32|
|5|V_DUAL_SUB_F32|21|V_DUAL_LSHRREV_B32|
|6|V_DUAL_SUBREV_F32|22|V_DUAL_ASHRREV_I32|
|7|V_DUAL_MUL_DX9_ZERO_F32|23|V_DUAL_MAX_I32|
|8|V_DUAL_MOV_B32|24|V_DUAL_MIN_I32|
|9|V_DUAL_CNDMASK_B32|||

VOPD instruction pairs generate only a single exception if either or both raise an exception.

### 7.8.1. Dual Issue VALU with 3 sources (VOPD3)

The VOPD3 encoding is similar to VOPD but has larger opcode fields, and has 3 source operands per instruction but due to being a 96-bit encoding, cannot use a literal constant. It also has NEGX and NEGY fields. Most VOPD instructions may be promoted to VOPD3.

**VOPD3 Restrictions** : _Same as VOPD except as listed below_

- Each destination VGPR can be to any bank (no bank restrictions), but cannot be the same destination or

<!-- page 97 -->

**overlapping destination VGPRs**

- May not use a literal constant

- Supports 3 sources per instruction, not just 2

- Similar SRCx vs. SRCy requirements: must be same VGPR (and same operand size) or come from different VGPR banks

  - Any of SRC0, SRC1 and SRC2 may come from the same VGPR

- V_FMAMK and V_FMAAK are not legal instructions in VOPD3

V_DUAL_CNDMASK_B32 supports VCC or an arbitrary SGPR as the select, and it counts as one SGPR read.

![](images/x360.png)

**OP3X Opcodes :**

|**#**|**Opcode**|**#**|**Opcode**|
|---|---|---|---|
|0|V_DUAL_FMAC_F32|17|V_DUAL_LSHLREV_B32|
|3|V_DUAL_MUL_F32|19|V_DUAL_FMA_F32|
|4|V_DUAL_ADD_F32|20|V_DUAL_SUB_NC_U32|
|5|V_DUAL_SUB_F32|21|V_DUAL_LSHRREV_B32|
|6|V_DUAL_SUBREV_F32|22|V_DUAL_ASHRREV_I32|
|7|V_DUAL_MUL_DX9_ZERO_F32|32|V_DUAL_FMA_F64|
|8|V_DUAL_MOV_B32|33|V_DUAL_ADD_F64|
|9|V_DUAL_CNDMASK_B32|34|V_DUAL_MUL_F64|
|10|V_DUAL_MAX_NUM_F32|35|V_DUAL_MAX_NUM_F64|
|11|V_DUAL_MIN_NUM_F32|36|V_DUAL_MIN_NUM_F64|
|16|V_DUAL_ADD_NC_U32|||

**OP3Y Opcodes :**

|**#**|**Opcode**|**#**|**Opcode**|
|---|---|---|---|
|0|V_DUAL_FMAC_F32|16|V_DUAL_ADD_NC_U32|
|3|V_DUAL_MUL_F32|17|V_DUAL_LSHLREV_B32|
|4|V_DUAL_ADD_F32|18|V_DUAL_BITOP2_B32|
|5|V_DUAL_SUB_F32|19|V_DUAL_FMA_F32|
|6|V_DUAL_SUBREV_F32|20|V_DUAL_SUB_NC_U32|
|7|V_DUAL_MUL_DX9_ZERO_F32|21|V_DUAL_LSHRREV_B32|
|8|V_DUAL_MOV_B32|22|V_DUAL_ASHRREV_I32|
|9|V_DUAL_CNDMASK_B32|23|V_DUAL_MAX_I32|
|10|V_DUAL_MAX_NUM_F32|24|V_DUAL_MIN_I32|
|11|V_DUAL_MIN_NUM_F32|||

## 7.9. Cross-Lane and Data Parallel Processing (DPP)

The VALU offers a number of capabilities for transferring data between different lanes of a wave:

<!-- page 98 -->

|**Instruction**|**Function**|
|---|---|
|V_PERM_B32|Byte swizzle within 64-bits of source data; unique swizzle per lane (not cross-lane)|
|V_PERMLANE16_B32|Arbitrary gather-style lane swizzle with group of 16-lanes (0-15, 16-31, etc) with uniform<br>swizzle control|
|V_PERMLANE16_VAR_B32|Same as above, but unique lane-select per lane.|
|V_PERMLANEX16_B32|Same as V_PERMLANE16_B32, but access opposite group of 16-lanes: lanes 0-15 read from<br>lanes 16-31, and lanes 16-31 read from lanes 0-15.|
|V_PERMLANEX16_VAR_B32|Same as above, but unique lane-select per lane.|
|DPP8|ALU instruction that also has an arbitrary 8 lane swizzle within groups of 8 lanes (0..7, 8..15,<br>etc)|
|DPP16|ALU instruction that also has a swizzle selected from a menu of swizzles, selecting one<br>input within groups of 16-lanes.|
|V_PERMLANE_IDX_GEN|Used to generate indices for non-uniform lane permutes, feeding into DS_BPERMUTE.|
|V_PERMLANE_BCAST_B32|Broadcast value from one lane to the others in a group of lanes; group-size comes from a<br>SGPR/const.|
|V_PERMLANE_UP_B32|Rotate values from threads "up" (higher numbered lane) within a group of lanes.|
|V_PERMLANE_DOWN_B32|Rotate values from threads "down" (lower numbered lane) within a group of lanes.|
|V_PERMLANE_XOR_B32|Swizzle values within lanes indicated by XORing lane ID with a mask, within a group of<br>lanes.|
|V_PERM_PK16_B4_U4<br>V_PERM_PK16_B6_U4<br>V_PERM_PK16_B8_U4|Dequantize / convert using a user-supplied lookup table. _Both src0 and src1 must be VGPRs or_<br>_be SGPRs, not a mix._|
|DS_SWIZZLE|LDS operation: swizzles within a group of 32 lanes from a fixed menu of swizzles (rotate,<br>broadcast, swap)|
|DS_PERMUTE / BPERMUTE|LDS operation: permute or backwards-permute across all lanes|

_Permutes are opcodes, and DPP is specified as an operand._

PERMLANE16_SWAP, PERMLANE_BCAST, _UP, _DOWN and _XOR use the EXEC mask to control writes, but ignore it for reads ("fetch invalid": act as if EXEC is all ones for reads).

Data Parallel Processing (DPP) operations allow VALU instruction to select operands from different lanes (threads) rather than just using a thread’s own data. DPP operations are indicated by the use of the inline constant: **DPP8** , **DPP8FI** , or **DPP16** in the SRC0 operand. Note that since SRC0 is set to the DPP value, the actual VGPR address for SRC0 comes from the DPP DWORD. Using DPP takes the place of a literal constant - it is not possible to use both in one instruction.

**Example: V_ADD_F32 v24 = dpp(v4) + v7**

```
V_ADD_F32  vdst=V24, src0="DPP8", vsrc1=V7
    DPP8 dword: vsrc0=V4, sel0=3, sel1=2, sel2=0, ... sel7=4  // sel0..7 select which lane within a group
of 8 lanes
```

One example of using DPP is for scan operations. A scan operation is one that computes a value per thread that is based on the values of the previous threads and possibly itself. E.g. a running sum is the sum of the values from previous threads in the vector. A reduction operation is essentially a scan that returns a single value from the highest numbered active thread. A scan operation requires that the EXEC mask to be set to all 1’s for proper operation. Unused threads (lanes) should be set prior to the scan to a value that does not affect the result.

There are two forms of the DPP instruction word:

<!-- page 99 -->

**DPP8** allows arbitrary swizzling between groups of 8 lanes

**DPP16** allows a set of predefined swizzles between groups of 16 lanes

DPP may be used only with: VOP1, VOP2, VOPC, VOP3 and VOP3P (only FMA_MIX ops).

_Table 39. DPMACC instruction support for DPP_

|**The opcodes below do not support any form of DPP.**||||
|---|---|---|---|
|V_CVT_I32_F64|V_FREXP_MANT_F64|V_MUL_F64|V_ASHRREV_I64|
|V_CVT_F64_I32|V_FRACT_F64|V_MINIMUM_F64|V_MOV_B64|
|V_CVT_F32_F64|V_FMA_F64|V_MAXIMUM_F64|V_LSHL_ADD_U64|
|V_CVT_F64_F32|V_FMAC_F64|V_MIN_NUM_F64|V_ADD_NC_U64|
|V_CVT_U32_F64|V_DIV_FIXUP_F64|V_MAX_NUM_F64|V_SUB_NC_U64|
|V_CVT_F64_U32|V_DIV_FMAS_F64|V_LDEXP_F64|V_MAX_I64|
|V_TRUNC_F64|V_DIV_SCALE_F64|V_MUL_LO_U32|V_MAX_U64|
|V_CEIL_F64|V_MAD_NC_U64_U32|V_MUL_HI_U32|V_MIN_I64|
|V_RNDNE_F64|V_MAD_NC_I64_I32|V_MUL_HI_I32|V_MIN_U64|
|V_FLOOR_F64|V_MAD_CO_U64_U32|V_MAD_U32||
|V_FREXP_EXP_I32_F64|V_MAD_CO_I64_I32<br>V_ADD_F64|V_LSHLREV_B64<br>V_LSHRREV_B64||
|**These DPMACC opcodes may not use DPP.**||||
|V_CMP*64|V_FMAAK_F64|V_FMAMK_F64<br>V_TRIG_PREOP_F64|V_MUL_U64|
|**These Trans-MACC opcodes may not use DPP.**||||
|V_SQRT_F64|V_RCP_F64|V_RSQ_F64||

64bit DPP is not supported.

_Table 40. DPMACC instruction DPP support_

|**Encoding**|**Opcodes**|**Rule**|
|---|---|---|
|VOP1|64-bit opcodes|See previous table|
||READFIRSTLANE_B32|NO DPP|
||SWAP|NO DPP|
||V_NOP|NO DPP|
||PERMLANE|NO DPP|
||All Others|Allow DPP|
|VOP2|64-bit opcodes|See previous table|
||FMAMK/AK_F32/F16|NO DPP|
||All Others|Allow DPP|
|VOP3P|V_DOT4_I32_IU8<br>V_DOT4_U32_U8<br>V_DOT8_I32_IU4<br>V_DOT8_U32_U4<br>V_PK_*<br>WMMA|NO DPP|
||V_FMA_MIX*|Allow DPP|
|VOPD , VOPD3|ALL|NO DPP|

|**Encoding**|**Opcodes**|**Rule**|
|---|---|---|
|VOP3|V_TRIG_PREOP_F64|NO DPP|
||64-bit opcodes|See previous table|
||CVT_PK_F16_*<br>CVT_SCALE_*|NO DPP|
||CVT_PK_F32_*|NO DPP|
||MUL_LO_U32<br>MUL_HI_{U32, I32}|NO DPP except<br>DPP_ROW_SHARE{0:15}|
||QSAD_PK_*|NO DPP|
||MQSAD_*|NO DPP|
||READLANE*|NO DPP|
||WRITELANE*|NO DPP|
||PERMLANE*|NO DPP|
||SWAP*|NO DPP|
||Others|Allow DPP|
|VOPC|All 64-bit opcodes|NO DPP|
||Others|Allow DPP|

<!-- page 100 -->

### 7.9.1. DPP16

DPP16 allows selection of data within groups of 16 lanes with a fixed set of possible swizzle patterns.

When using DPP with VOP3/VOP3P, the OPSEL must be set such that the low result only uses low inputs, and the high result only uses high inputs.

The DPP16 DWORD has ABS and NEG controls in the SRC*_IMOD fields. When DPP16 is used in a VOP3 (has ABS and NEG) or VOP3P (has NEG), these rules dictate which fields are applied:

- VOP3’s ABS & NEG fields are used, and DPP16’s are ignored

- VOP3P’s NEG/NEG_HI fields are used and DPP16’s ABS & NEG are ignored.

![](images/x445.png)

**DPP16 Instruction Fields**

|**Field**|**BITS**|**Description**|
|---|---|---|
|row_mask|31:28|Applies to the VGPR destination write only, does not impact the thread mask when fetching<br>source VGPR data. For VOPC, the SGPR/VCC bit associated with the disabled lane receives<br>zero.<br>31==0: lanes[63:48] are disabled (wave 64 only)<br>30==0: lanes[47:32] are disabled (wave 64 only)<br>29==0: lanes[31:16] are disabled<br>28==0: lanes[15:0] are disabled|

|**Field**|**BITS**|**Description**|
|---|---|---|
|bank_mask|27:24|Applies to the VGPR destination write only, does not impact the thread mask when fetching<br>source VGPR data. For VOPC, the SGPR/VCC bit associated with the disabled lane receives<br>zero.<br>In wave32 mode:<br>27==0: lanes[12:15, 28:31] are disabled<br>26==0: lanes[8:11, 24:27] are disabled<br>25==0: lanes[4:7, 20:23] are disabled<br>24==0: lanes[0:3, 16:19] are disabled<br>Notice: the term "bank" here is not the same as was used for the VGPR bank.|
|src1_imod|23:22|23: Apply Absolute value to SRC1<br>22: Apply Negate to SRC1 (done after absolute value)|
|src0_imod|21:20|21: Apply Absolute value to SRC0<br>20: Apply Negate to SRC0 (done after absolute value)|
|BC|19|Bound_ctrl is used to determine what a thread should do if its source operand is from a<br>disabled thread or invalid input: use the value zero, or disable the write. _For example, a right_<br>_shift into lane 0 is an invalid input, so the VALU uses Bound_ctrl to decide if lane 0’s src0 should_<br>_be 0 or if it’s VGPR write enable should be disabled._<br>19==0: Do not write when source is invalid or out-of-range (DPP_BOUND_OFF)<br>19==1: Use zero as input if source is invalid or out-of-range. (DPP_BOUND_ZERO)|
|FI|18|Fetch inactive lane behavior:<br>18 == 0: If source lane is invalid (disabled thread or out-of-range), use "bound_ctrl" to<br>determine the source value.<br>18 == 1: If the source lane is disabled, fetch the source value anyway (ignoring the<br>bound_ctrl bit). If the source lane is out-of-range, behavior is decided by the bound_ctrl bit.|
|_rsvd_|_17_|Reserved|
|dpp_ctrl|16:8|Data Share control word.|
||000-0FF|DPP_QUAD_PERM{00:FF}|
||100|DPP_UNUSED|
||101-10F|DPP_ROW_SL{1:15}|
||111-11F|DPP_ROW_SR{1:15}|
||121-12F|DPP_ROW_RR{1:15}|
||140|DPP_ROW_MIRROR|
||141|DPP_ROW_HALF_MIRROR|
||150 - 15F|DPP_ROW_SHARE{0:15}|
||160 - 16F|DPP_ROW_XMASK{0:15}|
|Src0|7:0|VGPR address of srcA operand|

<!-- page 101 -->

_Table 41. BC and FI Behavior_

|**BC**|**FI**|**Source lane out-of-**<br>**range**|**Source lane in-range**<br>**but disabled**|**Source lane in-range**<br>**and active**|
|---|---|---|---|---|
|0|0|Disable write|Disable write|Normal|
|1|0|Src0 = 0|Src0 = 0|Normal|
|0|1|Src0 = 0|Normal|Normal|
|1|1|Normal|Normal|Normal|

Where "out of range" means the lane offset goes outside a group of 16 lanes (e.g. 0..15, or 16..31).

When using DPP with V_CMP or V_CMPX and setting bound_ctrl=0, lanes that have their EXEC mask bit set to zero instead of not writing the bit, a zero bit is written. "FI" (Fetch Inactive) with DPP16 causes a lane to act as if it is active when supplying data, but the compare result for that lane is still zero for V_CMPX (V_CMPX with

<!-- page 102 -->

FI=1 does not turn on a lane that was off).

### 7.9.2. DPP8

DPP8 allows arbitrary cross-lane swizzling within groups of 8 lanes. There are two forms of DPP8: normal, which reads zero from lanes whose EXEC mask bit is zero, and DPP8FI, which fetches data from inactive lanes instead of using the value zero.

When using DPP8 with VOP3/VOP3P, the OPSEL field must be set such that the low result only uses low inputs, and the high result only uses high inputs. DPP8 follows DPP16’s "BC = 1" behavior and assumes all source lanes are in-range.

![](images/x452.png)

**DPP8 Instruction Fields**

|**Field**|**Size**|**Description**|
|---|---|---|
|SRC|8|Source 0 (VGPR). Since the VOP1/VOP2 source0 slot was filled with the constant "DPP" or<br>"DPPFI", this field provides the actual source0 vgpr.|
|SEL0<br>SEL1<br>SEL2<br>SEL3<br>SEL4<br>SEL5<br>SEL6<br>SEL7|3|Selects which lane to pull data from, within a group of 8 lanes.<br>SEL0 selects which lane to read from to supply data into lane 0.<br>SEL1 selects which lane to read from to supply data into lane 1.<br>etc.<br>0 = read from lane 0, 1 = read from lane 1, … 7 = read from lane 7.<br>_Lanes 0-7 can pull from any of lanes 0-7; lanes 8-15 can pull from lanes 8-15, etc._|

## 7.10. Pseudo-scalar Transcendental ALU ops

This is a collection of VALU ops that operate on a single lane of data where both the destination is an SGPR, and the source is an SGPR or constant. These use the VALU pipeline like any other VALU op, and are encoded in the VOP3 format.

|**Pseudo-Scalar F32 Trans ops**|**Pseudo-Scalar F16 Trans ops**|
|---|---|
|V_S_EXP_F32|V_S_EXP_F16|
|V_S_LOG_F32|V_S_LOG_F16|
|V_S_RCP_F32|V_S_RCP_F16|
|V_S_RSQ_F32|V_S_RSQ_F16|
|V_S_SQRT_F32|V_S_SQRT_F16|

Notes

- Half-SGPRs are not supported for 16-bit data. The data is expected to be in bits[15:0], and the full 32-bits are written with the upper half receiving zeros.

- These use the usual DENORMAL and ROUND mode bits

- These produce exceptions like their VALU equivalent instructions

- Value of EXEC is ignored and the instructions execute even when EXEC==0.

- OPSEL[3] must be set to zero (write to LSBs of SGPR); setting to 1 may result in garbage data.

<!-- page 103 -->

- The destination is specified in VDST, not in the SDST field.

## 7.11. VGPR Indexing

The VALU provides a set of instructions that move or swap VGPRs where the source, dest or both are indexed by a value in the M0 register. Indices are unsigned.

_Table 42. VGPR Indexing Instructions_

|**Instruction**|**Index**|**Function**|
|---|---|---|
|V_MOVRELD_B32|M0[31:0]|Move with relative destination:<br>VGPR[dst + M0[31:0]] = VGPR[src]|
|V_MOVRELS_B32||Move with relative source:<br>VGPR[dst] = VGPR[src + M0[31:0]]|
|V_MOVRELSD_B32||Move with relative source and destination:<br>VGPR[dst + M0[31:0]] = VGPR[src + M0[31:0]]|
|V_MOVRELSD_2_B32|Src: M0[9:0]<br>Dst: M0[25:16]|Move with relative source and destination, each different:<br>VGPR[dst + M0[25:16]] = VGPR[src + M0[9:0]]|
|V_SWAPREL_B32||Swap two VGPRs, each relative to a separate index:<br>tmp = VGPR[src + M0[9:0]]<br>VGPR[src + M0[9:0]] = VGPR[dst + M0[25:16]]<br>VGPR[dst + M0[25:16]] = tmp|

## 7.12. Wave Matrix Multiply Accumulate (WMMA)

Wave Matrix Multiply-Accumulate (WMMA) instructions provide acceleration for matrix-multiplication operations. Each WMMA or SWMMAC (Sparse WMMA) instruction performs a single matrix multiply operation with the data in VGPRs holding one each of the A, B, C and D-matrices. _One matrix is striped across all of the lanes - it’s not one matrix per lane._ The instructions are encoded using the VOP3P encoding.

These perform: A * B + C ⇒ D, where A, B, C and D are matrices.

Simplified example of matrix multiplication on 4x4 matrices:

![](images/x459.png)

The AMD Matrix Instruction Calculator: (https://github.com/ROCm/amd_matrix_instruction_calculator) contains a helper tool that allows developers to view detailed information about the matrix instructions in the CDNA5 architecture. It allows users to query instruction-level information such as computational

<!-- page 104 -->

throughput and register usage. It also allows users to generate mappings between matrix element and hardware registers for each matrix instruction and their modifiers.

SWMMAC instructions take a **sparse matrix** for matrix A (matrix B must be dense). Sparse matrices consume half the storage space by requiring that two out of every 4 elements be zero. Index sets are included to specify which 2 elements out of every 4 are zero.

_Table 43. WMMA Instructions_

|**Instruction**|**Matrix A**|**Matrix B**|**Matrix C & Result**|
|---|---|---|---|
|V_WMMA_F32_16X16X4_F32|16x4 F32|4x16 F32|16x16 F32|
|V_WMMA_F32_16X16X32_BF16|16x32 BF16|32x16 BF16|16x16 F32|
|V_WMMA_F32_16X16X32_F16|16x32 F16|32x16 F16|16x16 F32|
|V_WMMA_F16_16X16X32_F16|16x32 F16|32x16 F16|16x16 F16|
|V_WMMA_BF16_16X16X32_BF16|16x32 BF16|32x16 BF16|16x16 BF16|
|V_WMMA_BF16F32_16X16X32_BF16|16x32 BF16|32x16 BF16|16x16 C = F32,<br>Result = BF16|
|V_WMMA_F32_16X16X64_FP8_FP8|16x64 FP8|64x16 FP8|16x16 F32|
|V_WMMA_F32_16X16X64_FP8_BF8|16x64 FP8|64x16 BF8|16x16 F32|
|V_WMMA_F32_16X16X64_BF8_FP8|16x64 BF8|64x16 FP8|16x16 F32|
|V_WMMA_F32_16X16X64_BF8_BF8|16x64 BF8|64x16 BF8|16x16 F32|
|V_WMMA_F16_16X16X64_FP8_FP8|16x64 FP8|64x16 FP8|16x16 F16|
|V_WMMA_F16_16X16X64_FP8_BF8|16x64 FP8|64x16 BF8|16x16 F16|
|V_WMMA_F16_16X16X64_BF8_FP8|16x64 BF8|64x16 FP8|16x16 F16|
|V_WMMA_F16_16X16X64_BF8_BF8|16x64 BF8|64x16 BF8|16x16 F16|
|V_WMMA_F32_16X16X128_FP8_FP8|16x128 FP8|128x16 FP8|16x16 F32|
|V_WMMA_F32_16X16X128_FP8_BF8|16x128 FP8|128x16 BF8|16x16 F32|
|V_WMMA_F32_16X16X128_BF8_FP8|16x128 BF8|128x16 FP8|16x16 F32|
|V_WMMA_F32_16X16X128_BF8_BF8|16x128 BF8|128x16 BF8|16x16 F32|
|V_WMMA_F16_16X16X128_FP8_FP8|16x128 FP8|128x16 FP8|16x16 F16|
|V_WMMA_F16_16X16X128_FP8_BF8|16x128 FP8|128x16 BF8|16x16 F16|
|V_WMMA_F16_16X16X128_BF8_FP8|16x128 BF8|128x16 FP8|16x16 F16|
|V_WMMA_F16_16X16X128_BF8_BF8|16x128 BF8|128x16 BF8|16x16 F16|
|V_WMMA_I32_16X16X64_IU8|16x64 IU8|64x16 IU8|16x16 I32|
|Sparse Matrix Operations<br>_(A-Matrix size shown is after sparse data expansion)_||||
|V_SWMMAC_F32_16X16X64_F16|16x64 F16|64x16 F16|16x16 F32|
|V_SWMMAC_F32_16X16X64_BF16|16x64 BF16|64x16 BF16|16x16 F32|
|V_SWMMAC_F16_16X16X64_F16|16x64 F16|64x16 F16|16x16 F16|
|V_SWMMAC_BF16_16X16X64_BF16|16x64 BF16|64x16 BF16|16x16 BF16|
|V_SWMMAC_BF16F32_16X16X64_BF16|16x64 BF16|64x16 BF16|16x16 C = F32,<br>Result = BF16|
|V_SWMMAC_F32_16X16X128_FP8_FP8|16x128 FP8|128x16 FP8|16x16 F32|
|V_SWMMAC_F32_16X16X128_FP8_BF8|16x128 FP8|128x16 BF8|16x16 F32|
|V_SWMMAC_F32_16X16X128_BF8_FP8|16x128 BF8|128x16 FP8|16x16 F32|
|V_SWMMAC_F32_16X16X128_BF8_BF8|16x128 BF8|128x16 BF8|16x16 F32|
|V_SWMMAC_F16_16X16X128_FP8_FP8|16x128 FP8|128x16 FP8|16x16 F16|
|V_SWMMAC_F16_16X16X128_FP8_BF8|16x128 FP8|128x16 BF8|16x16 F16|
|V_SWMMAC_F16_16X16X128_BF8_FP8|16x128 BF8|128x16 FP8|16x16 F16|
|V_SWMMAC_F16_16X16X128_BF8_BF8|16x128 BF8|128x16 BF8|16x16 F16|

|**Instruction**|**Matrix A**|**Matrix B**|**Matrix C & Result**|
|---|---|---|---|
|V_SWMMAC_I32_16X16X128_IU8|16x128 IU8|128x16 IU8|16x16 I32|
|Small Floating Point Matrix Operations with Block-Scale||||
|V_WMMA_SCALE_F32_16X16X128_F8F6F4|16x128 FP4/6/8|128x16 FP4/6/8|16x16 F32|
|V_WMMA_SCALE16_F32_16X16X128_F8F6F4|16x128 FP4/6/8|128x16 FP4/6/8|16x16 F32|
|V_WMMA_SCALE_F32_32X16X128_F4|32x128 FP4|128x16 FP4|32x16 F32|
|V_WMMA_SCALE16_F32_32X16X128_F4|32x128 FP4|128x16 FP4|32x16 F32|

<!-- page 105 -->

"IU8" means that the operand is either signed or unsigned (4 or 8 bits) as indicated by the NEG bits instead of performing negation.

The NEG[1:0] field is repurposed for the "IU" integer types to indicate whether the inputs are signed or not (0=unsigned, 1=signed). For WMMA using IU8 NEG[0] indicates if the A-matrix is signed, NEG[1] indicates if the B-matrix is signed; NEG[2] and NEG_HI[2:0] must be zero. The destination and C-matrix are signed for the integer types.

{NEG_HI[2], NEG[2]} is applied on SRC2, and acts as {ABS, NEG}.

For WMMA using FP8/BF8, NEG and NEG_HI must be set to zero for the A- and B-matrices.

**VOP3P Instruction Fields**

![](images/x356.png)

|**Field**|**Size**|**Description**|
|---|---|---|
|OP|8|instruction opcode|
|SRC0|9|first instruction argument. WMMA/SWMMAC: must be an even VGPR|
|SRC1|9|second instruction argument. WMMA/SWMMAC: must be an even VGPR|
|SRC2|9|third instruction argument. For WMMA, this can be either an even VGPR or inline constant zero.<br>For V_SWMMAC_* instructions this specifies the VGPR holding the index values (Matrix C data<br>comes from VDST).|
|VDST|8|VGPRs that take the result. must be even.|
|NEG<br>NEG_HI|3<br>3|The behavior of NEG and NEG_HI differs for WMMA/SWMMAC ops based on their source-operand<br>size:|

|**Opcodes**|**NEG[2:0]**|||**NEG_HI[2:0]**|||
|---|---|---|---|---|---|---|
|IU8|0|BSgn|ASgn|0|0|0|
|FP8/BF8|CNeg|0|0|CAbs|0|0|
|FP16/BF16|CNeg|0|0|Cabs|0|0|
|F32 / F64|CNeg|0|0|CAbs|0|0|
|F8F6F4 / F4|CNeg|0|0|CAbs|0|0|
|LD_SCALE|0|0|0|0|0|0|

- "0" = unused and must be set to zero

- Cneg = negate for C-matrix

- Cabs = absolute value for C-matrix

- ASgn/BSgn = signed: 1=signed, 0=unsigned for integer types for A and B matrices

<!-- page 106 -->

|**Field**|**Size**|**Description**|
|---|---|---|
|OPSEL<br>OPSEL_HI|3<br>3|OPSEL and OPSEL use (rows after V_SWMMAC are for V_WMMA opcodes)|

|**Opcodes**|**OPSEL[2:0]**|||**OPSEL_HI[2:0]**|||
|---|---|---|---|---|---|---|
|V_SWMMAC_*|RA|0|0|RB|0|0|
|IU8|RA|0|0|RB|0|0|
|FP8/BF8|RA|0|0|RB|0|0|
|FP16/BF16|RA|0|0|RB|0|0|
|F32 / F64|RA|0|0|RB|0|0|
|F8F6F4 / F4|Atype[2:0]|||Btype[2:0]|||
|LD_SCALE|RA|0|AscSel|RB|0|BscSel|

- "0" = must be set to zero.
- "RA", RB" = reuse matrix-A, reuse B. F8F6F4 has reuse bits in LD_SCALE part of VOP3PX2.
- Atype, Btype: A and B matrix data types for F8F6F4. See Enums
- AscSel, BscSel: select scale bits

|**Field**|**Size**|**Description**|
|---|---|---|
|CM|1|clamp result. 1=clamp, 0=no_clamp<br>Must be set to zero for WMMA/SWMMAC producing a float result.<br>For WMMA/SWMMAC producing an integer result: clamp result to [INT_MIN, INT_MAX]|

**V_WMMA_SCALE_F32_16X16X128_F8F6F4** and **V_WMMA_SCALE16_F32_16X16X128_F8F6F4** are encoded in a different 4-DWORD instruction encoding. See VOP3PX2 for details. This also applies to: **V_WMMA_SCALE_F32_32X16X128_F4** and **V_WMMA_SCALE16_F32_32X16X128_F4**.

"A/B matrix Reuse": hints that either matrix is likely to be used again in the next instruction and should be cached. Reuse should only be set to 1 if the current instruction is the same as the previous instruction, otherwise results are undefined.

**WMMA Instruction Capabilities and Restrictions:**

Common to all WMMA ops:

- WMMA instructions are supported only for wave32
- Float format WMMA support only Round to Nearest Even; Integer types do not round
- Mode.Denorm is ignored, and denorms are preserved (not flushed)
- Any NaN input produces a NaN output, and 0*Inf produces NaN.
- Exceptions are not generated for WMMA/SWMMAC ops
- EXEC must be set to all 1’s
- DPP is not supported.
- FP16_OVFL = 1
  - F64, F32: unused
  - F16, BF16, FP8, BF8, FP6, BF6, FP4: overflow to +/- MAX instead of infinity
  - IU8: saturate rather than overflow result

For WMMA/SWMMAC instruction operating of 16-bit or smaller data, the FP16_OVFL mode bit controls whether a large result becomes: FP16_OVFL==0: +/- infinity; FP16_OVFL==1: +/- maxValue.

<!-- page 107 -->

### 7.12.1. Requirements for WMMA data hazards

In the table below " **V_NOP** " means either a V_NOP instruction or another unrelated (independent) VALU instruction in between the first and second instruction in the table. " **Same** " implies either source and dest are the exact same VGPRs, or partially overlapping sets of VGPRs.

|**1st instruction**|**2nd instruction**|**Software Requirement**|
|---|---|---|
|Dense WMMA Instructions:<br>WMMA_*F16, WMMA_*BF16,|Any XDL WMMA/SWMMAC instruction with Matrix<br>A/B/Index same as previous instruction's<br>Matrix D (RAW)|5 V_NOP instruction is needed<br>1 NOP + 4 Coexec Slots.<br>If co-exec is disabled: 1 V_NOP<br>required.|
|Dense WMMA Instructions:<br>WMMA_*FP8FP8 (16x16x64)<br>WMMA_*BF8FP8 (16x16x64)<br>WMMA_*FP8BF8 (16x16x64)<br>WMMA_*BF8BF8 (16x16x64)<br>WMMA_*F8F6F4 and SRCA & SRCB == F4|Any XDL WMMA/SWMMAC instruction with Matrix<br>A/B/Index same as previous instruction's<br>Matrix D (RAW)|2 V_NOP instruction is needed<br>1 NOP + 1 Coexec Slots.<br>If co-exec is disabled: 1 V_NOP<br>required.|
|Dense WMMA Instructions:<br>WMMA_*FP8FP8 (16x16x128)<br>WMMA_*BF8FP8 (16x16x128)<br>WMMA_*FP8BF8 (16x16x128)<br>WMMA_*BF8BF8 (16x16x128)<br>WMMA_*F8F6F4 and SRCA \| SRCB != F4<br>WMMA_*F4 (32x16x128)|Any XDL WMMA/SWMMAC instruction with Matrix<br>A/B/Index same as previous instruction's<br>Matrix D (RAW)|4 V_NOP instruction is needed<br>1 NOP + 3 Coexec Slots.<br>If co-exec is disabled: 1 V_NOP<br>required.|
|Dense WMMA Instructions:<br>WMMA_IU8|Any XDL WMMA/SWMMAC instruction with Matrix<br>A/B/Index same as previous instruction's<br>Matrix D (RAW)|9 V_NOP instruction is needed<br>1 NOP + 8 Coexec Slots.<br>If co-exec is disabled: 1 V_NOP<br>required.|
|Dense SWMMAC Instructions:<br>SWMMAC_*F16, SWMMAC_*BF16,<br>SWMMAC_*FP8FP8<br>SWMMAC_*BF8FP8<br>SWMMAC_*FP8BF8<br>SWMMAC_*BF8BF8|Any XDL WMMA/SWMMAC instruction with Matrix<br>A/B/Index same as previous instruction's<br>Matrix D (RAW)|3 V_NOP instruction is needed<br>1 NOP + 2 Coexec Slots.<br>If co-exec is disabled: 1 V_NOP<br>required.|
|Sparse WMMA Instructions:<br>SWMMAC_IU8|Any XDL WMMA/SWMMAC instruction with Matrix<br>A/B/Index same as previous instruction's<br>Matrix D (RAW)|5 V_NOP instruction is needed<br>1 NOP + 4 Coexec Slots.<br>If co-exec is disabled: 1 V_NOP<br>required.|
|Dense WMMA Instructions:<br>WMMA_*F16, WMMA_*BF16,|VALU instruction with source same as the<br>previous XDL WMMA instruction's Matrix D<br>(RAW)<br>VALU instruction with same vdst as the<br>previous XDL S/WMMA instruction's Matrix D<br>(WAW)<br>VALU instruction with same vdst as the<br>previous XDL S/WMMA instruction's Matrix<br>A/B/Index (WAR)|4 V_NOP instruction is needed<br>4 Coexec Slots.<br>If co-exec is disabled: no V_NOP's<br>required.|
|Dense WMMA Instructions:<br>WMMA_*FP8FP8 (16x16x64)<br>WMMA_*BF8FP8 (16x16x64)<br>WMMA_*FP8BF8 (16x16x64)<br>WMMA_*BF8BF8 (16x16x64)<br>WMMA_*F8F6F4 and SRCA & SRCB == F4|VALU instruction with source same as the<br>previous XDL WMMA instruction's Matrix D<br>(RAW)<br>VALU instruction with same vdst as the<br>previous XDL S/WMMA instruction's Matrix D<br>(WAW)<br>VALU instruction with same vdst as the<br>previous XDL S/WMMA instruction's Matrix<br>A/B/Index (WAR)|1 V_NOP instruction is needed<br>1 Coexec Slots.<br>If co-exec is disabled: no V_NOP's<br>required.|

|**1st instruction**|**2nd instruction**|**Software Requirement**|
|---|---|---|
|Dense WMMA Instructions:<br>WMMA_*FP8FP8 (16x16x128)<br>WMMA_*BF8FP8 (16x16x128)<br>WMMA_*FP8BF8 (16x16x128)<br>WMMA_*BF8BF8 (16x16x128)<br>WMMA_*F8F6F4 and SRCA \| SRCB != F4<br>WMMA_*F4 (32x16x128)|VALU instruction with source same as the<br>previous XDL WMMA instruction's Matrix D<br>(RAW)<br>VALU instruction with same vdst as the<br>previous XDL S/WMMA instruction's Matrix D<br>(WAW)<br>VALU instruction with same vdst as the<br>previous XDL S/WMMA instruction's Matrix<br>A/B/Index (WAR)|3 V_NOP instruction is needed<br>3 Coexec Slots.<br>If co-exec is disabled: no V_NOP's<br>required.|
|WMMA_IU8|VALU instruction with source same as the<br>previous XDL S/WMMA instruction's Matrix D<br>(RAW)<br>VALU instruction with same vdst as the<br>previous XDL S/WMMA instruction's Matrix D<br>(WAW)<br>VALU instruction with same vdst as the<br>previous XDL S/WMMA instruction's Matrix<br>A/B/Index (WAR)|8 V_NOP instruction is needed<br>8 Coexec Slots.<br>If co-exec is disabled: no V_NOP's<br>required.|
|Dense SWMMAC Instructions:<br>SWMMAC_*F16, SWMMAC_*BF16,<br>SWMMAC_*FP8FP8<br>SWMMAC_*BF8FP8<br>SWMMAC_*FP8BF8<br>SWMMAC_*BF8BF8|VALU instruction with source same as the<br>previous XDL S/WMMA instruction's Matrix D<br>(RAW)<br>VALU instruction with same vdst as the<br>previous XDL S/WMMA instruction's Matrix D<br>(WAW)<br>VALU instruction with same vdst as the<br>previous XDL S/WMMA instruction's Matrix<br>A/B/Index (WAR)|2 V_NOP instruction is needed<br>2 Coexec Slots.<br>If co-exec is disabled: no V_NOP's<br>required.|
|Sparse WMMA Instructions:<br>SWMMAC_IU8|VALU instruction with source same as the<br>previous XDL S/WMMA instruction's Matrix D<br>(RAW)<br>VALU instruction with same vdst as the<br>previous XDL S/WMMA instruction's Matrix D<br>(WAW)<br>VALU instruction with same vdst as the<br>previous XDL S/WMMA instruction's Matrix<br>A/B/Index (WAR)|4 V_NOP instruction is needed<br>4 Coexec Slots.<br>If co-exec is disabled: no V_NOP's<br>required.|

<!-- page 108 -->

### 7.12.2. Matrix Element Storage in VGPRs

This section describes in detail where each element in a matrix is stored: which lane and which VGPR. The tables below shows how matrix elements are stored in VGPRs for various data-sizes and wave-sizes. Verilog-style notation is used to represent bit extractions.

**Simplified view of matrix layout in VGPRs:**

The A matrix is laid out in VGPRs such that one row of data is striped across VGPRs within one lane (although due to storage limitations it may wrap into another lane). The B, C and D matrices are laid out in the opposite manner: one row of the matrix is striped across the lanes within one VGPR.

The next section provides the details of this layout.

All layouts follow the below procedure to map a matrix element referenced by its row and column to a specific VGPR address, lane index and bit offset within the VGPR. For sparse matrices this procedure is applied on the pre-expanded matrix data.

In the tables below that describe an A-matrix (MxK) they also describe the layout of a B-matrix: substitute "M" for "N". _Note however that the diagrams appear transposed from the typical way of viewing an A-matrix._

<!-- page 109 -->

**32-bit C/D-Matrix 16x16 (MxN):**

|32-bit|Lane: 0|1|2|3|…|15|.|16|17|…|30|31|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|VGPR|N = 0|1|2|3|…|15|.|0|1|…|14|15|
|0|M=0|||||||M=8|||||
|1|M=1|||||||M=9|||||
|2|M=2|||||||M=10|||||
|…|…|||||||…|||||
|7|M=7|||||||M=15|||||

A 32x16 F32 C/D matrix is double the above matrix: M=0..15 in VGPRs 0..7, and M=16..31 in VGPRs 8..15.

A 16x16 matrix multiply producing a 32-bit result uses the "32-bit C/D matrix" format. The 16-bit C/D matrix is similar but uses half as many VGPRs with each VGPR storing [M,N] in bits [15:0] and [M+1,N] in [31:16]:

**16-bit C/D-Matrix 16x16 (MxN):**

||Lane: 0|1|2|3|…|15|.|16|17|…|30|31|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|VGPR|N = 0|1|2|3|…|15|.|0|1|…|14|15|
|0|M=0 in [15:0], M=1 in [31:16]||||||.|M=8, 9|||||
|1|M=2, 3||||||.|M=10, 11|||||
|2|M=4, 5||||||.|M=12, 13|||||
|3|M=6, 7||||||.|M=14, 15|||||

**32-bit A-Matrix 16x4 (MxK):**

||Lane: 0|1|2|3|…|15|.|16|17|…|30|31|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|VGPR|M = 0|1|2|3|…|15|.|0|1|…|14|15|
|0|K=0||||||.|K=2|||||
|1|K=1||||||.|K=3|||||

**16-bit A-Matrix 16x32 (MxK):**

||Lane: 0|1|2|3|…|15|.|16|17|…|30|31|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|VGPR|M = 0|1|2|3|…|15|.|0|1|…|14|15|
|0|K=0 in [15:0], K=1 in [31:16]||||||.|K=8, 9|||||
|1|K=2, 3||||||.|K=10, 11|||||
|2|K=4, 5||||||.|K=12, 13|||||
|3|K=6, 7||||||.|K=14, 15|||||
|4 - 7|K=16-23||||||.|K=24-31|||||

**8-bit A-Matrix 16x64 (MxK):**

||Lane: 0|1|2|3|…|15|.|16|17|…|30|31|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|VGPR|M = 0|1|2|3|…|15|.|0|1|…|14|15|
|0|K=0 in [7:0], K=1 in [15:8], K=2 in [23:16], K=3 in [31:24]||||||.|K=8-11|||||
|1|K=4-7||||||.|K=12-15|||||
|2|K=16-19||||||.|K=24-27|||||
|3|K=20-23||||||.|K=28-31|||||
|4 - 7|K=(Above +32)||||||.|K=(Above +32)|||||

<!-- page 110 -->

_A 16x128 8-bit matrix is just two 16x64 matrices in consecutive VGPRs._

**4-bit A-Matrix 16x128 (MxK):**

||Lane: 0|1|2|3|…|15|.|16|17|…|30|31|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|VGPR|M = 0|1|2|3|…|15|.|0|1|…|14|15|
|0|K=0 in [3:0], K=1 in [7:4], …, K=7 in [31:28]||||||.|K=32-39|||||
|1|K=8-15||||||.|K=40-47|||||
|2|K=16-23||||||.|K=48-55|||||
|3|K=24-31||||||.|K=56-63|||||
|4 - 7|K=(Above +64)||||||.|K=(Above +64)|||||

A 32x128 matrix is just two 16x128 matrices in consecutive VGPRs, with M=16..31 in the second set of VGPRs.

**Matrix Layouts for block-shared exponent formats** : See next section.

_Table 44. ISA Operand Fields_

|**Instruction Type**|**Operand**|**Meaning**|
|---|---|---|
|WMMA / SWMMAC|SRC0|A-Matrix|
|WMMA / SWMMAC|SRC1|B-Matrix|
|WMMA|SRC2|C-Matrix|
|SWMMAC|SRC2|Sparse Index Data|
|WMMA|VDST|D-Matrix|
|SWMMAC|VDST|C-Matrix and D-Matrix.<br>SWMMAC reads VDST and accumulates into it.|

### 7.12.3. Structured Sparse Matrices

A-matrices may be sparse, where a packed 16-bit 16x32 (M x K) A-matrix represents a 16x64 matrix in which 2 out of every 4 entries in the "K" dimension are zero. Sparse matrices use a set of index data which has two 2-bit index values to define the expansion from packed to unpacked format. When the A-matrix is a 4:2 sparse matrix, the corresponding B-matrix must be 64x16 (KxN), and loaded in column-major order.

Sparsity information is loaded into a single VGPR (SRC2) and each 2-bit index entry identifies which 2 out 4 entries are non-zero. The two indices have the rule: **Idx0 < Idx1** . Sparse matrix index bits are arranged in the VGPR in the same way as columns are arranged in the A-matrix: the values that can be found in the lane-0 VGPRs are the same ones controlled by the index values in lane 0 of the index VGPR.

Loads (with or without transpose) are the same as the 16x16 matrix load, except that two load instructions are used and they load into the next consecutive group of VGPRs.

### 7.12.4. 16-bit Sparse Matrices

Matrices using 16-bit source data are arranged as: M=16, N=16, K=64. The A-matrix is 4:2 structured-sparse and stored as M=16, K=32, and is then expanded to M=16, K=64.

VGPR SRC2 contains the index (sparsity control) info and all fits into one VGPR.

<!-- page 111 -->

```
B matrix 64x16 (wave32) : 2 groups of K=32
    Vn: lanes0-15 hold K=0 and K=1; lanes 16-31 hold K=16, K=17
    Vn+1: lanes0-15 hold K=2 and K=3; lanes 16-31 hold K=18, K=19
    ...
    Vn+7: lanes0-15 hold K=14 and K=15; lanes 16-31 hold K=30, K=31
    Vn+8: lanes0-15 hold K=32 and K=33; lanes 16-31 hold K=48, K=49
    ...
    Vn+15: lanes0-15 hold K=46 and K=47; lanes 16-31 hold K=62, K=63
```

**Index layout**

Every unpacked set of four elements needs two 2-bit index values, so the sparsity for K=16 packed elements can be described in a single lane (32-bits). Each lane holds 16 2-bit codes to expand 16 entries in the K-dimension to 32 entries. Lane0 holds K=0..15 for M=0; lane1 for M=1; lane15 for M=15; lane16 holds K=16..31 for M=0; etc. Index bits[1:0] apply to V0[15:0], bits[3:2] to V0[31:16], bits[5:4] to V1[15:0], etc.

```
  For row = 0..15
    For col = 0..64, step=4    // step through groups of 4 columns (K) in the expanded A matrix
        // Idx0 & idx1 indicate which 2 of 4 A-matrix entries are non-zero
        idxFirstBit = (col[4:2]*4)
        lane = col[5]*16 + row
        idx0 =  VGPR[SRC2][lane][idxFirstBit+1 : idxFirstBit+0]
        idx1 =  VGPR[SRC2][lane][idxFirstBit+3 : idxFirstBit+2]
        idx0_value = Packed_A_matrix[row][col/2]
        idx1_value = Packed_A_matrix[row][col/2 + 1]
        Unpacked_A_Matrix[row][col+0] = idx0==0 ? idx0_value : 0
        Unpacked_A_Matrix[row][col+1] = idx0==1 ? idx0_value :
                                        idx1==1 ? idx1_value : 0;
        Unpacked_A_Matrix[row][col+2] = idx0==2 ? idx0_value :
                                        idx1==2 ? idx1_value : 0;
        Unpacked_A_Matrix[row][col+3] = idx1==3 ? idx1_value : 0;
```

### 7.12.5. 8-bit Sparse Matrices

The sparse A-matrix is 16x64 and it expands to 16x128 8-bit values. The matrix is stored in 8 VGPRs for wave32.

```
B matrix 128x16 (wave32):
    Vn: lanes0-15 hold K=0..3; lanes 16-31 hold K=16..19
    ...
    Vn+3: lanes0-15 hold K=12..15; lanes 16-31 hold K=28..31
    Vn+4: lanes0-15 hold K=32..35; lanes 16-31 hold K=48..51
    Vn+7: lanes0-15 hold K=44..47; lanes 16-31 hold K=60..63
    Then Vn+8 - Vn+15 have the same pattern but for K=64..127
```

**Index layout**

Index bits[1:0] apply to V0[7:0]; bits[3:2] apply to V0[15:8], etc up to bits[31:30] apply to V3[31:24] for lanes 0..31.

<!-- page 112 -->

### 7.12.6. WMMA Operations with Block-Scale: F4, F6, F8

The V_WMMA_SCALE16_F32_16X16X128_F8F6F4 and V_WMMA_SCALE_F32_16X16X128_F8F6F4 opcodes can operate on a mix of FP4, FP6 and FP8 for the A-matrix and B-matrix. The

V_WMMA_SCALE16_F32_32X16X128_F4 and V_WMMA_SCALE_F32_32X16X128_F4 opcodes operate on FP4 data for A and B matrix.

These matrix operations do not supported structured sparsity.

These are encoding using a 4-DWORD encoding. See VOP3PX2 for details.

Matrix block scaling associates a unique scale factor for a block size of 16 or 32 in the A or B matrices. The scale factor is an 8bit value, in one of a few data formats: E8M0, E5M3 or E4M3. One scale value applies to a 1x32 (K=32) set of values on the A or B matrices, or 1x16 (K=16) set of values. Block scaling is valid only with FP8/BF8, FP6/BF6 and FP4 formats.

The figure below gives an illustrative example of block scaling, showing a tiled matrix multiplication operation of D = A x B, where A is of shape (M x K), B is of shape (K x N), and D is of shape M x N. The row and column scale factors, Ax and Bx, are vectors of dimension M and N, respectively, that store the scale factors that are needed for computing D. In the example below where M=K=N=4, scale factors are provided with every 1x4 row of matrix A and every 4x1 column of matrix B. During dot product operations, the scales are applied after the normal dot product prior to output/accumulation.

![](images/x493.png)

The data type of Matrix A is determined by OPSEL[2:0], and Matrix B by OPSEL_HI[2:0]:

0. FP8: E4M3

1. BF8: E5M2

2. FP6: E2M3

3. BF6: E3M2

4. FP4: E2M1

The data type of Matrix A block-scale factor is controlled by NEG[1:0], and Matrix B by NEG_HI[1:0] in the scale ISA DWORDS:

0. E8M0

1. E5M3

<!-- page 113 -->

**2. E4M3**

||**E4M3 scale**|**E5M3 scale**|**E8M0 scale**|
|---|---|---|---|
|Exponent Bias|7|15|127|
|Inf|N/A|N/A|N/A|
|NaN|111_1111|1111_1111|11111111|
|Zero|000_0000|0000_0000|N/A|
|Max Normal|111_1110 = 1.75 * 2<sup>8</sup>|1111_1110 = 114688|11111110<sub>2</sub> = 2<sup>127</sup>|
|Min Normal|000_1000 = 2<sup>-6</sup>|0000_1000 = 2<sup>-14</sup>|00000000<sub>2</sub> = 2<sup>-127</sup>|
|Max Denorm|000_0111 = 0.875 * 2<sup>-6</sup>|0000_0111 = 0.875 * 2<sup>-14</sup>|N/A|
|Min Denorm|000_0001 = 2<sup>-9</sup>|0000_0001 = 2<sup>-17</sup>|N/A|

**The table below shows the legal combinations of A and B matrix data and scale types**

|**Matrix A**|**Matrix A Scale**|**Matrix B**|**Matrix B Scale**|
|---|---|---|---|
|F8, F6, F4|E8M0|F8, F6, F4|E8M0|
|F8, F6|E8M0|F4|E5M3, E4M3|
|F4|E5M3, E4M3|F8, F6|E8M0|
|F4|E5M3|F4|E5M3|
|F4|E4M3|F4|E4M3|

It is legal to select any value from a table cell above that has multiple values. E.g., A-matrix F8-E8M0 with B-matrix F6-E8M0 is valid.

To convert from FP32 to E5M3 scale, use V_CVT_PK_FP8_F32, V_CVT_F32_FP8, or V_CVT_SR_FP8_F32. These instructions use the CLAMP ISA bit to indicate:

0: normal convert operation to E4M3.

1: convert F32 into E5M3, with FP16_OVFL controlling overflow behavior. Result is in bits [7:0].

**Clauses and WMMA with block-scale**

- Clauses with VOP3PX2 instructions must be at least 3 instructions long (the 4-dword instruction counts as 2 instructions)

- Clause must not end with a VOP3PX2 instruction

- Clauses that contain VOP3PX2 instructions must not have EXEC==0 at the start or change to zero while running (e.g. due to a previous V_CMPX that has not yet completed and is going to set EXEC to zero). Software needs to ensure this via either knowing no EXEC changes via VALU instructions are in-flight, or waiting by using an SALU instruction that reads EXEC.

#### 7.12.6.1. Matrix Data Layout

In all layouts below, 16 or 32 contiguous values along the K-dimension share a single SCALE value. This referred to as the "block size" (16 or 32), or "values per scale".

The tables below show the A-matrix layout. The B-matrix layout is identical except it uses the N dimension instead of the M dimension.

<!-- page 114 -->

##### 7.12.6.1.1. 8-bit Floats

Matrix data is stored in 16 contiguous VGPRs for wave32.

||Lane: 0|1|2|3|…|15|16|17|…|30|31|
|---|---|---|---|---|---|---|---|---|---|---|---|
||M = 0|1|2|3|…|15|0|1|…|14|15|
|V0|K=0..3<br>Lane0 holds M=0, Lane1 holds M=1, etc.<br>(K=0 in [7:0], K=3 in [31:24])||||||K=16..19|||||
|V1|K=4..7||||||K=20..23|||||
|V2|K=8..11||||||K=24..27|||||
|V3|K=12..15||||||K=28..31|||||
|V4|K=32..35||||||K=48..51|||||
|…|…|||||||||||
|V7|K=44..47||||||K=60..63|||||
|V8|K=64..67||||||K=80..83|||||
|…|…|||||||||||
|V12|K=96..99||||||K=112..115|||||
|…|…|||||||||||
|V15|K=108..111||||||K=124..127|||||

##### 7.12.6.1.2. 6-bit Floats

Matrix data is stored in 12 contiguous VGPRs for wave32.

Concatenate the 6 VGPRs of Lane 0 {V5, V4, V3, V2, V1, V0} = { K=31, K=30, K=29, … K=1, K=0 }.

||Lane: 0|1|2|3|…|15|16|17|…|30|31|
|---|---|---|---|---|---|---|---|---|---|---|---|
||M = 0|1|2|3|…|15|0|1|…|14|15|
|V0..V5|K=0..31<br>Lane0 holds M=0, lane1 holds M=1, etc.||||||K=32..63|||||
|V6..V11|K=64..95||||||K=96..127|||||

##### 7.12.6.1.3. 4-bit Floats

Matrix data is stored in 8 contiguous VGPRs for wave32.

||Lane: 0|1|2|3|…|15|16|17|…|30|31|
|---|---|---|---|---|---|---|---|---|---|---|---|
||M = 0|1|2|3|…|15|0|1|…|14|15|
|V0..V3|K=0..31<br>Lane0 holds M=0, lane1 holds M=1, etc.||||||K=32..63|||||
|V4..V7|K=64..95||||||K=96..127|||||

#### 7.12.6.2. Matrix Scale Values

The V_WMMA_SCALE* instruction provide two sets of scale factors: one for the A-matrix and one for the B-matrix. Each scale value is shared by 16 or 32 matrix entries along the K dimension (i.e., "block size").

<!-- page 115 -->

|**Instruction**|**Block**<br>**size**|**A matrix**|**B matrix**|
|---|---|---|---|
|V_WMMA_SCALE_F32_16X16X128_F8F6F4|32|16x128: 64 scales in 1/2 of 1 VGPR,<br>selected by SCL_OPSEL[0]|16x128: 64 scales in 1/2 of 1 VGPR,<br>selected by SCL_OPSEL_HI[0]|
|V_WMMA_SCALE_F32_32X16X128_F4|32|32x128: 128 scales in 1 VGPR, OPSEL<br>unused||
|V_WMMA_SCALE16_F32_16x16x128_F8F6F4|16|16x128: 128 scales in 1/2 of 2 VGPRs,<br>selected by SCL_OPSEL[0]|16x128: 128 scales in 1/2 of 2 VGPRs,<br>selected by SCL_OPSEL_HI[0]|
|V_WMMA_SCALE16_F32_32x16x128_F4|16|32x128: 256 scales in 2 VGPRs, OPSEL<br>unused||

**SCL_OPSEL[0], SCL_OPSEL_HI[0]** : 0 = use lanes 0..15; 1 = use lanes 16..31 for scale values. "2 VGPRs" must be even-aligned.

The SRC0 and SRC1 ISA fields that holds the SCALE factors do not use the VGPR-MSB’s, and instead treat them as if they were zero.

When a source is an SGPR, only bits [7:0] are used, and when the inline constant zero is used, the value supplied is 0x7F (scale by 1.0).

**F8 A-Matrix with SCL_OPSEL[0]==0 with 32-values per scale:**

(when SCL_OPSEL[0]==1, lanes 16..31 are used instead)

|**Bits**|**Lane 0**|**Lane 1**|**…**|**Lane 15**|**Lane 16 … Lane 31**|
|---|---|---|---|---|---|
|[7:0]|M=0, K=0..31|M=1, K=0..31|…|M=15, K=0..31|Unused|
|[15:8]|M=0, K=32..63|M=1, K=32..63|…|M=15, K=32..63|Unused|
|[23:16]|M=0, K=64..95|M=1, K=64..95|…|M=15, K=64..95|Unused|
|[31:24]|M=0, K=96..127|M=1, K=96..127|…|M=15, K=96..127|Unused|

**F8 A-Matrix with 16-values per scale:**

(when SCL_OPSEL[0]==1, lanes 16..31 are used instead)

||**M/N = 0..7**|**M/N = 8..15**|**M/N = 0..7**|**M/N = 8..15**|
|---|---|---|---|---|
||Lane 0..7|Lane 8..15|Lane 16..23|Lane 24..31|
|v0[7:0]|scale k = 0..15|scale k = 0..15|Unused|Unused|
|v0[15:8]|scale k = 16..31|scale k = 16..31|Unused|Unused|
|v0[23:16]|scale k = 32..47|scale k = 32..47|Unused|Unused|
|v0[31:24]|scale k = 48..63|scale k = 48..63|Unused|Unused|
|v1[7:0]|scale k = 64..79|scale k = 64..79|Unused|Unused|
|v1[15:8]|scale k = 80..95|scale k = 80..95|Unused|Unused|
|v1[23:16]|scale k = 96..111|scale k = 96..111|Unused|Unused|
|v1[31:24]|scale k = 112..127|scale k = 112..127|Unused|Unused|

**F4 A-matrix (32x128) with 32 values per scale** (1 VGPR holds all scales)

|**Bits**|**Lane 0**|**Lane 1**|**…**|**Lane 15**|**Lane 16 … Lane 31**|
|---|---|---|---|---|---|
|[7:0]|M=0, K=0..31|M=1, K=0..31|…|M=15, K=0..31|M=16..31, K=0..31|
|[15:8]|M=0, K=32..63|M=1, K=32..63|…|M=15, K=32..63|M=16..31, K=32..63|
|[23:16]|M=0, K=64..95|M=1, K=64..95|…|M=15, K=64..95|M=16..31, K=64..95|
|[31:24]|M=0, K=96..127|M=1, K=96..127|…|M=15, K=96..127|M=16..31, K=96..127|

<!-- page 116 -->

**F4 A-matrix (32x128) with 16 values per scale (2 VGPRs hold all scales)**

||**Lane 0..7**|**Lane 8..15**|**Lane 16..23**|**Lane 24..31**|
|---|---|---|---|---|
||M=0..7|M=8..15|M=16..23|M=24..31|
|v0[7:0]|scale k = 0..15|scale k = 0..15|scale k = 0..15|scale k = 0..15|
|v0[15:8]|scale k = 16..31|scale k = 16..31|scale k = 16..31|scale k = 16..31|
|v0[23:16]|scale k = 32..47|scale k = 32..47|scale k = 32..47|scale k = 32..47|
|v0[31:24]|scale k = 48..63|scale k = 48..63|scale k = 48..63|scale k = 48..63|
|v1[7:0]|scale k = 64..79|scale k = 64..79|scale k = 64..79|scale k = 64..79|
|v1[15:8]|scale k = 80..95|scale k = 80..95|scale k = 80..95|scale k = 80..95|
|v1[23:16]|scale k = 96..111|scale k = 96..111|scale k = 96..111|scale k = 96..111|
|v1[31:24]|scale k = 112..127|scale k = 112..127|scale k = 112..127|scale k = 112..127|

The load-scale portion of VOP3PX2 uses the OPSEL[2] and OPSEL_HI[2] fields to indicate that it is likely that the A or B matrix from this instruction is going to be reused in the next instruction: OPSEL[2] = A matrix (1 = reuse, 0 = normal)

OPSEL_HI[2] = B matrix (1 = reuse, 0 = normal)
