<!-- page 68 -->

# Chapter 6. Scalar ALU Operations

Scalar ALU (SALU) instructions operate on values that are common to all work-items in the wave. These operations consist of 32-bit integer or float arithmetic, and 32- or 64-bit bit-wise operations. The SALU also can perform operations directly on the Program Counter, allowing the program to create a call stack in SGPRs. Many operations also set the Scalar Condition Code bit (SCC) to indicate the result of a comparison, a carry-out, or whether the instruction result was zero.

## 6.1. SALU Instruction Formats

SALU instructions are encoded in one of five microcode formats, shown below:

![](images/x233.png)

![](images/x311.png)

![](images/x313.png)

![](images/x315.png)

![](images/x231.png)

|**Name**|**Size**|**Function**|
|---|---|---|
|SOP1|32 bit|SALU op with 1 input|
|SOP2|32 bit|SALU op with 2 inputs|
|SOPK|32 bit|SALU op with 1 constant signed 16-bit integer input|
|SOPC|32 bit|SALU compare op|
|SOPP|32 bit|SALU program control op|

Each of these instruction formats uses some of these fields:

|**Field**|**Description**|
|---|---|
|OP|Opcode: instruction to be executed.|
|SDST|Destination SGPR, M0, NULL or EXEC.|
|SSRC0|First source operand.|
|SSRC1|Second source operand.|
|SIMM16|Signed immediate 16-bit integer constant.|

## 6.2. Scalar ALU Operands

The table below lists the operands available to SALU instructions. In the table below, 0-127 can be used as scalar sources or destinations; 128-255 can only be used as sources.

_Table 27. Scalar Operands_

<!-- page 69 -->

|||**Code**|**Meaning**||
|---|---|---|---|---|
|Scalar<br>Source (8<br>bits)|Scalar Dest<br>(7 bits)|0-105|SGPR 0 .. 105|Scalar GPRs. One DWORD each.|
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
|||230|FLAT_SCRATCH_BASE_LO|Flat scratch base address low bits|
|||231|FLAT_SCRATCH_BASE_HI|Flat scratch base address high bits|
|||232-234|Reserved|Reserved|
|||235|SHARED_BASE|Memory Aperture Definition|
|||236|SHARED_LIMIT||
|||237|Reserved|Reserved|
|||238|Reserved|Reserved|
|||239|Reserved|Reserved|
||Float Inline<br>Constants|240|0.5|Inline floating point constants. Can be used in 16, 32 and<br>64 bit floating point math. BF16 must use OPSEL to select<br>the upper 16bits. No support for floats <= 8 bits. They may<br>be used with non-float instructions but the value is treated<br>as an integer with the hex value of the float.<br>1/(2*PI) is 0.15915494. The hex values are:<br>half: 0x3118<br>single: 0x3e22f983<br>double: 0x3fc45f306dc9c882|
|||241|-0.5||
|||242|1.0||
|||243|-1.0||
|||244|2.0||
|||245|-2.0||
|||246|4.0||
|||247|-4.0||
|||248|1.0 / (2 * PI)||
|||249-252|Reserved|Reserved|
|||253|SCC|{ 31’b0, SCC }|
|||254|Literal constant64|64 bit constant from instruction stream|
|||255|Literal constant32|32 bit constant from instruction stream|

SALU destinations are in the range 0-127.

SALU instructions can use a 32-bit or 64-bit literal constant. This constant is part of the instruction stream and is available to all SALU microcode formats except SOPP and SOPK (except literal is allowed in S_SETREG_IMM32_B32). Literal constants are used by setting the source instruction field to "literal" (255), and then the following instruction DWORD is used as the source value.

If the destination SGPR is out-of-range, no SGPR is written with the result and SCC is not updated.

If an instruction uses 64-bit data in SGPRs, the SGPR pair must be aligned to an even boundary. For example, it is legal to use SGPRs 2 and 3 or 8 and 9 (but not 11 and 12) to represent 64-bit data.

<!-- page 70 -->

## 6.3. Scalar Condition Code (SCC)

The scalar condition code (SCC) is written as a result of executing most SALU instructions. For integer arithmetic it is used as carry/borrow in for extended integer arithmetic.

The SCC is set by many instructions:

- Compare operations: 1 = true.

- Arithmetic operations: 1 = carry out.

  - SCC = overflow for signed add and subtract operations. For add ops, overflow = both operands are of the same sign, and the MSB (sign bit) of the result is different than the sign of the operands. For subtract (A - B), overflow = A and B have opposite signs and the resulting sign is not the same as the sign of A.

- Bit/logical operations: 1 = result was not zero.

## 6.4. Integer Arithmetic Instructions

This section describes the arithmetic operations supplied by the SALU. The table below shows the scalar integer arithmetic instructions:

_Table 28. Integer Arithmetic Instructions_

|**Instruction**|**Encoding**|**Sets SCC?**|**Operation**|
|---|---|---|---|
|S_ADD_CO_I32|SOP2|Overflow|D = S0 + S1, SCC = overflow.|
|S_ADD_CO_U32|SOP2|Carryout|D = S0 + S1, SCC = carry out.|
|S_ADD_U64|SOP2|No|D = S0 + S1|
|S_SUB_U64|SOP2|No|D = S0 - S1|
|S_ADD_CO_CI_U32|SOP2|Carryout|D = S0 + S1 + SCC, SCC = carry out|
|S_SUB_CO_I32|SOP2|Overflow|D = S0 - S1, SCC = overflow.|
|S_SUB_CO_U32|SOP2|Carryout|D = S0 - S1, SCC = carry out.|
|S_SUB_CO_CI_U32|SOP2|Carryout|D = S0 - S1 - SCC, SCC = carry out.|
|S_ADD_LSH{1,2,3,4}_U32|SOP2|D!=0|D = S0 + (S1 << {1,2,3,4})|
|S_ABSDIFF_I32|SOP2|D!=0|D = abs (S0 - S1), SCC = result not zero.|
|S_MIN_I32<br>S_MIN_U32|SOP2|(S0 < S1)|D = (S0 < S1) ? S0 : S1|
|S_MAX_I32<br>S_MAX_U32|SOP2|(S0 >= S1)|D = (S0 >= S1) ? S0 : S1|
|S_MUL_I32|SOP2|No|D = S0 * S1 low 32bits of result<br>_works identically for unsigned data_|
|S_MUL_U64|SOP2|No|D = S0 * S1|
|S_ADDK_I32|SOPK|Overflow|D = D + SIMM16, SCC = overflow.|
|S_MULK_I32|SOPK|No|D = D * SIMM16. Return low 32bits. Sign extended version of<br>SIMM16.|
|S_ABS_I32|SOP1|D!=0|D.i = abs (S0.i). SCC=result not zero.|
|S_SEXT_I32_I8|SOP1|No|D = { 24{S0[7]}, S0[7:0] }.|
|S_SEXT_I32_I16|SOP1|No|D = { 16{S0[15]}, S0[15:0] }.|
|S_MUL_HI_I32|SOP2|No|D = S0 * S1 high 32bits of result|
|S_MUL_HI_U32|SOP2|No|D = S0 * S1 high 32bits of result|
|S_PACK_LL_B32_B16|SOP2|No|D = { S1[15:0], S0[15:0] }|

|**Instruction**|**Encoding**|**Sets SCC?**|**Operation**|
|---|---|---|---|
|S_PACK_LH_B32_B16|SOP2|No|D = { S1[31:16], S0[15:0] }|
|S_PACK_HL_B32_B16|SOP2|No|D = { S1[15:0], S0[31:16] }|
|S_PACK_HH_B32_B16|SOP2|No|D = { S1[31:16], S0[31:16] }|

<!-- page 71 -->

## 6.5. Conditional Move Instructions

Conditional instructions use the SCC flag to determine whether to perform the operation, or (for CSELECT) which source operand to use.

_Table 29. Conditional Instructions_

|**Instruction**|**Encoding**|**Sets SCC?**|**Operation**|
|---|---|---|---|
|S_CSELECT_{B32, B64}|SOP2|No|D = SCC ? S0 : S1.|
|S_CMOVK_I32|SOPK|No|if (SCC) D = signext(SIMM16); else NOP.|
|S_CMOV_{B32,B64}|SOP1|No|if (SCC) D = S0; else NOP.|

## 6.6. Comparison Instructions

These instructions compare two values and set the SCC to 1 if the comparison yielded a TRUE result.

_Table 30. Comparison Instructions_

|**Instruction**|**Encoding**|**Sets SCC?**|**Operation**|
|---|---|---|---|
|S_CMP_EQ_U64, S_CMP_LG_U64|SOPC|Test|Compare two 64-bit source values. SCC = S0 &lt;cond> S1.|
|S_CMP_{EQ,LG,GT,GE,LE,LT}_{I32<br>,U32}|SOPC|Test|Compare two source values. SCC = S0 &lt;cond> S1.|
|S_BITCMP0_{B32,B64}|SOPC|Test|Test for "is a bit zero". SCC = !S0[S1].|
|S_BITCMP1_{B32,B64}|SOPC|Test|Test for "is a bit one". SCC = S0[S1].|

## 6.7. Bit-Wise Instructions

Bit-wise instructions operate on 32- or 64-bit data without interpreting it has having a type. For bit-wise operations if noted in the table below, SCC is set if the result is nonzero.

_Table 31. Bit-Wise Instructions_

|**Instruction**|**Encoding**|**Sets SCC?**|**Operation**|
|---|---|---|---|
|S_MOV_{B32,B64}|SOP1|No|D = S0|
|S_MOVK_I32|SOPK|No|D = signext(SIMM16)|
|S_{AND,OR,XOR}_{B32,B64}|SOP2|D!=0|D = S0 & S1, S0 \| S1, S0 ^ S1|
|S_{AND_NOT1,OR_NOT1}_{B32,B64}|SOP2|D!=0|D = S0 & ~S1, S0 \| ~S1|
|S_{NAND,NOR,XNOR}_{B32,B64}|SOP2|D!=0|D = ~(S0 & S1), ~(S0 \| S1), ~(S0 ^ S1)|
|S_LSHL_{B32,B64}|SOP2|D!=0|D = S0 << S1[4:0], [5:0] for B64.|
|S_LSHR_{B32,B64}|SOP2|D!=0|D = S0 >> S1[4:0], [5:0] for B64.|
|S_ASHR_{I32,I64}|SOP2|D!=0|D = signext(S0 >> S1[4:0]) ([5:0] for I64).|

<!-- page 72 -->

|**Instruction**|**Encoding**|**Sets SCC?**|**Operation**|
|---|---|---|---|
|S_BFM_{B32,B64}|SOP2|No|Bit field mask<br>D = ( (1 << S0[4:0]) - 1) << S1[4:0]<br>(uses [5:0] for the B64 version)|
|S_BFE_U32, S_BFE_U64<br>S_BFE_I32, S_BFE_I64<br>(signed/unsigned)|SOP2|D!=0|Bit Field Extract, then sign extend result for I32/64 instructions.<br>S0 = data, S1[22:16]= width<br>I32/U32: S1[4:0] = offset<br>I64/U64: S1[5:0] = offset|
|S_NOT_{B32,B64}|SOP1|D!=0|D = ~S0.|
|S_WQM_{B32,B64}|SOP1|D!=0|D = wholeQuadMode(S0)<br>Per quad (4 bits): set the result to 1111 if any of the 4 bits in the corresponding source mask are set to 1.<br>D[n*4+0] = (S[n*4] \|\| S[n*4+1] \|\| S[n*4+2] \|\| S[n*4+3] )<br>D[n*4+1] = (S[n*4] \|\| S[n*4+1] \|\| S[n*4+2] \|\| S[n*4+3] )<br>D[n*4+2] = (S[n*4] \|\| S[n*4+1] \|\| S[n*4+2] \|\| S[n*4+3] )<br>D[n*4+3] = (S[n*4] \|\| S[n*4+1] \|\| S[n*4+2] \|\| S[n*4+3] )|
|S_QUADMASK_{B32,B64}|SOP1|D!=0|Create a 1-bit per quad mask from a 1-bit per pixel mask.<br>Creates an 8-bit mask from 32-bits, or 16 bits from 64.<br>D[0] = (S0[3:0] != 0),<br>D[1] = (S0[7:4] != 0), …|
|S_BITREPLICATE_B64_B32|SOP1|No|Replicate each bit in 32-bit S0:<br>D = { … S0[1], S0[1], S0[0], S0[0] }.<br>Two of these instructions is the inverse of S_QUADMASK.<br>Two of these instructions expands a quad mask into a thread-mask.|
|S_BREV_{B32,B64}|SOP1|No|D[31:0] = S0[0:31] are reverse bits.|
|S_BCNT0_I32_{B32,B64}|SOP1|D!=0|D = CountZeroBits(S0).|
|S_BCNT1_I32_{B32,B64}|SOP1|D!=0|D = CountOneBits(S0).|
|S_CTZ_I32_{B32,B64}|SOP1|No|Count Trailing zeroes: Find-first One from LSB.<br>D = Bit position of first one in S0 starting from LSB. -1 if not found|
|S_CLZ_I32_{B32,B64}|SOP1|No|Count Leading zeroes. D = "how many zeros before the first one starting from the MSB".<br>Returns -1 if none.|
|S_CLS_I32_{B32,B64}|SOP1|No|Count Leading Sign-bits: Count how many bits in a row (from MSB to LSB) are the same as the sign bit.<br>Return -1 if the input is zero or all 1’s (-1). 32-bit pseudo-code:<br><pre><code>if (S0 == 0 \|\| S0 == -1) D = -1<br>else<br>    D = 0<br>    for (I = 31 .. 0)<br>      if (S0[I] == S0[31])<br>         D++<br>      else break</code></pre>|
|S_BITSET0_{B32,B64}|SOP1|No|D[S0[4:0], [5:0] for B64] = 0|
|S_BITSET1_{B32,B64}|SOP1|No|D[S0[4:0], [5:0] for B64] = 1|

<!-- page 73 -->

|**Instruction**|**Encoding**|**Sets SCC?**|**Operation**|
|---|---|---|---|
|S_{AND, OR, XOR, AND_NOT0,<br>AND_NOT1,OR_NOT0, OR_NOT1, NAND,<br>NOR, XNOR}_SAVEEXEC_{B32,B64}|SOP1|Yes|Save the EXEC mask, then apply a bit-wise operation<br>to it.<br>D = EXEC<br>EXEC = S0 &lt;op> EXEC<br>SCC = (EXEC != 0)<br>("not1" version inverts EXEC)<br>("not0" version inverts SGPR)|
|S_{AND_NOT{0,1}_WREXEC_B{32,64}}|SOP1|D!=0|NOT0: EXEC = D = ~S0 & EXEC<br>NOT1: EXEC = D = S0 & ~EXEC<br>Both D and EXEC get the same result. SCC = (result !=<br>0). D cannot be EXEC.|
|S_MOVRELS_{B32,B64}<br>S_MOVRELD_{B32,B64}|SOP1|No|Move a value into an SGPR relative to the value in M0.<br>MOVRELS: D = SGPR[S0+M0]<br>MOVRELD: SGPR[D+M0] = S0<br>Index must be even for B64. M0 is an unsigned index.|

## 6.8. SALU Floating Point

The SALU supports a set of floating point operations to offload uniform value calculation from the VALU pipe. The table below shows the scalar float instructions. These scalar instructions produce identical results with their VALU counterparts but with some limitations: The scalar instructions do not support operand modifiers. The compiler can emulate such modifiers with additional instructions.

|**Scalar F32 Arithmetic Instructions**|**Scalar F32 Compare Instructions**|**Scalar Float Conversion Instructions**|
|---|---|---|
|S_ADD_F32|S_CMP_LT_F32|S_CVT_F32_I32|
|S_SUB_F32|S_CMP_EQ_F32|S_CVT_F32_U32|
|S_MIN_NUM_F32|S_CMP_LE_F32|S_CVT_I32_F32|
|S_MAX_NUM_F32|S_CMP_GT_F32|S_CVT_U32_F32|
|S_MINIMUM_F32|S_CMP_LG_F32|S_CVT_F16_F32|
|S_MAXIMUM_F32|S_CMP_GE_F32|S_CVT_PK_RTZ_F16_F32|
|S_MUL_F32|S_CMP_O_F32|S_CVT_F32_F16|
|S_FMAC_F32|S_CMP_U_F32|S_CVT_HI_F32_F16|
|S_CEIL_F32|S_CMP_NGE_F32||
|S_FLOOR_F32|S_CMP_NLG_F32||
|S_TRUNC_F32|S_CMP_NGT_F32||
|S_RNDNE_F32|S_CMP_NLE_F32||
|S_FMAAK_F32|S_CMP_NEQ_F32||
|S_FMAMK_F32|S_CMP_NLT_F32||
|**Scalar F16 Arithmetic Instructions**|**Scalar F16 Compare Instructions**||
|S_ADD_F16|S_CMP_LT_F16|S_CMP_U_F16|
|S_SUB_F16|S_CMP_EQ_F16|S_CMP_NGE_F16|
|S_MIN_NUM_F16|S_CMP_LE_F16|S_CMP_NLG_F16|
|S_MAX_NUM_F16|S_CMP_GT_F16|S_CMP_NGT_F16|
|S_MINIMUM_F16|S_CMP_LG_F16|S_CMP_NLE_F16|
|S_MAXIMUM_F16|S_CMP_GE_F16|S_CMP_NEQ_F16|
|S_FMAC_F16|S_CMP_O_F16|S_CMP_NLT_F16|
|S_MUL_F16|||
|S_CEIL_F16|||
|S_FLOOR_F16|||
|S_TRUNC_F16|||
|S_RNDNE_F16|||

<!-- page 74 -->

The S_CMP ops set SCC as usual (SCC=1 indicates comparison condition is met); other ops do not set SCC.

S_CVT_HI_F32_F16 does not have an associated VALU counterpart instruction - it is a variant of S_CVT_F32_F16 to convert the upper 16 bits of the SGPR source from F16 to F32.

Rounding and denormal handling follow the MODE.round and MODE.denorm settings.

These scalar floating point arithmetic instructions can trigger floating point exceptions. These exceptions are handled in the same manner as exceptions occurring in the VALU pipe.

Scalar F16 instructions do not support encoding half SGPRs in their source/destination operand fields. All scalar F16 instructions operate on the low part (bit[15:0]) of the SGPR specified, and set the high part (bit[31:16]) of its SGPR destination to 0.

## 6.9. State Access Instructions

These instructions access hardware internal registers.

_Table 32. Hardware Internal Registers_

|**Instruction**|**Encoding**|**Sets SCC?**|**Operation**|
|---|---|---|---|
|S_GETREG_B32|SOPK|No|Read a hardware register into the LSBs of SDST.|
|S_SETREG_B32|SOPK|No|Write the LSBs of SDST into a hardware register. (Note that SDST is used as a source SGPR).|
|S_SETREG_IMM32_B32|SOPK|No|S_SETREG where 32-bit data comes from a literal constant (so this is a 64-bit instruction format).|
|GETREG/SETREG : #SIMM16 = { Size[4:0], Offset[4:0], hwRegId[5:0] }<br>Offset is 0..31. Size is 1..32.||||

For hardware register index values, see Hardware Registers.

Note that S_SETREG should only write entire register fields, not partial fields. Each bit of MODE.FP_ROUND and FP_DENORM may be set individually. For instance fields like STATE_PRIV.NAMED_BARRIER_ID should not be partially written.

## 6.10. Memory Aperture Query

Shaders can query the memory aperture base and size for shared and private space through scalar operands:

- FLAT_SCRATCH_BASE_LO
- FLAT_SCRATCH_BASE_HI
- SHARED_BASE
- SHARED_LIMIT

These values originate from the SH_MEM_BASES register ("SMB"), and are used primarily with FLAT memory

<!-- page 75 -->

instructions. Setting Shared Base (LDS) or Private (scratch) Base to zero disables that aperture. The table below shows that starting address ("base") and ending address ("limit") of each of: memory segment0, memory segment1, and the "hole" in the address map.

|**Seg1**|Limit|0xFFFF_FFFF_FFFF_FFFF|
|---|---|---|
||Base|0xFF00_0000_0000_0000|
|**Hole**|Limit|0xFEFF_FFFF_FFFF_FFFF|
||Base|0x0100_0000_0000_0000|
|**Seg0**|Limit|0x00FF_FFFF_FFFF_FFFF|
||Base|0x0000_0000_0000_0000|

These constants can be used by SALU and VALU ops, and are 64-bit unsigned integers:

```
    SHARED_BASE   = {SMB.shared_base[15:0],  48'h000000000000}
    SHARED_LIMIT  = {SMB.shared_base[15:0],  48'h0000FFFFFFFF}
    FLAT_SCRATCH_BASE = wave32 ?
        {SMB.PRIVATE_BASE[63:58], 1’b0, 5’b0, SCRATCH_BASE[56:7], 2’b0} :
        {SMB.PRIVATE_BASE[63:58], 1’b1, 6’b0, SCRATCH_BASE[56:8], 2’b0}
    FLAT_SCRATCH_BASE_LO = FLAT_SCRATCH_BASE[31:0]
    FLAT_SCRATCH_BASE_HI = FLAT_SCRATCH_BASE[63:32]
    When FLAT_SCRATCH_BASE_LO/HI is used as a source operand in an instruction expecting a 64-bit source
value, this supplies
    the entire 64-bit FLAT_SCRATCH_BASE value: {BASE_HI, BASE_LO}.
    When FLAT_SCRATCH_BASE_LO is used as a source operand in an instruction expecting a 32-bit source
value, it supplies {32'b0, BASE_LO}
    Using FLAT_SCRATCH_BASE_HI as a source operand in an instruction expecting a 32-bit source value
produces undefined behavior.
    "Hole" = (addr[63:56] != all zeros or all ones and not in the shared or private aperture)  and is the
illegal address section of memory
```
