<!-- page 170 -->

# Chapter 14. Microcode Formats

This section specifies the microcode formats. The definitions can be used to simplify compilation by providing standard templates and enumeration names for the various instruction formats.

Endian Order - The CDNA5 architecture addresses memory and registers using little-endian byte-ordering and bit-ordering. Multi-byte values are stored with their least-significant (low-order) byte at the lowest byte address, and they are illustrated with their least-significant byte at the right side. Byte values are stored with their least-significant (low-order) bit (LSB) at the lowest bit address, and they are illustrated with their LSB at the right side.

SALU and VALU instructions may optionally include a 32-bit literal constant, and some VALU instructions may include a 32-bit DPP control DWORD at the end of the instructions. No instruction may use both DPP and a literal constant.

The table below summarizes the microcode formats and their widths, not including extra literal or DPP instruction words. The sections that follow provide details.

_Table 71. Summary of Microcode Formats_

|**Microcode Formats**|**Reference**|**Width (bits)**|
|---|---|---|
|**Scalar ALU and Control Formats**|||
|SOP2|SOP2|32|
|SOP1|SOP1||
|SOPK|SOPK||
|SOPP|SOPP||
|SOPC|SOPC||
|**Scalar Memory Format**|||
|SMEM|SMEM|64|
|**Vector ALU Format**|||
|VOP1|VOP1|32|
|VOP2|VOP2|32|
|VOPC|VOPC|32|
|VOP3|VOP3|64|
|VOP3SD|VOP3SD|64|
|VOP3P|VOP3P|64|
|VOP3PX2|VOP3PX2|128|
|VOPD|VOPD|64|
|VOPD3|VOPD3|96|
|DPP16|DPP16|32|
|DPP8|DPP8|32|
|**Data Share Format**|||
|VDS|VDS|64|
|**Vector Memory Buffer Format**|||
|VBUFFER|VBUFFER|96|
|**Vector Memory Image Formats**|||
|VIMAGE|VIMAGE|96|
|**Flat, Global and Scratch Formats**|||
|VFLAT|VFLAT|96|

|**Microcode Formats**|**Reference**|**Width (bits)**|
|---|---|---|
|VGLOBAL|VGLOBAL|96|
|VSCRATCH|VSCRATCH|96|

<!-- page 171 -->

Any instruction field marked as "Reserved" must be set to zero.

**Instruction Suffixes**

Most instructions include a suffix that indicates the data type the instruction handles. This suffix may also include a number that indicates the size of the data.

For example: "F32" indicates "32-bit floating point data", or "B16" is "16-bit binary data".

- B = Binary

- F = Floating point

- BF = "brain-float" floating point

- I = Signed integer

- U = Unsigned integer

- IU = Signed or Unsigned integer

When more than one data-type specifier occurs in an instruction, the first one is the result type and size, and the later one(s) is/are input data type and size.

E.g. V_CVT_F32_I32 reads an integer and writes a float.

<!-- page 172 -->

## 14.1. Scalar ALU and Control Formats

### 14.1.1. SOP2

![](images/x311.png)

**Description** This is a scalar instruction with two inputs and one output. Can be followed by a 32-bit literal constant.

_Table 72. SOP2 Fields_

|**Field Name**|**Bits**|**Format or Description**|
|---|---|---|
|SSRC0|[7:0]|Source 0. First operand for the instruction.|
||0-105|SGPR0 - SGPR105: Scalar general-purpose registers.|
||106|VCC_LO: VCC[31:0].|
||107|VCC_HI: VCC[63:32].|
||108-123|TTMP0 - TTMP15: Trap handler temporary register.|
||124|NULL|
||125|M0. Misc register 0.|
||126|EXEC_LO: EXEC[31:0].|
||127|EXEC_HI: EXEC[63:32].|
||128|0.|
||129-192|Signed integer 1 to 64.|
||193-208|Signed integer -1 to -16.|
||209-229|Reserved.|
||230|FLAT_SCRATCH_BASE_LO|
||231|FLAT_SCRATCH_BASE_HI|
||232-234|Reserved.|
||235|SHARED_BASE (Memory Aperture definition).|
||236|SHARED_LIMIT (Memory Aperture definition).|
||237|Reserved.|
||238|Reserved.|
||239|Reserved.|
||240|0.5.|
||241|-0.5.|
||242|1.0.|
||243|-1.0.|
||244|2.0.|
||245|-2.0.|
||246|4.0.|
||247|-4.0.|
||248|1/(2*PI).|
||249 - 252|Reserved.|
||253|SCC.|
||254|64-bit Literal constant.|
||255|32-bit Literal constant.|
|SSRC1|[15:8]|Second scalar source operand.<br>Same codes as SSRC0, above.|
|SDST|[22:16]|Scalar destination.<br>Same codes as SSRC0, above except only codes 0-127 are valid.|
|OP|[29:23]|See Opcode table below.|
|ENCODING|[31:30]|'b10|

<!-- page 173 -->

_Table 73. SOP2 Opcodes_

|**Opcode #**|**Name**|**Opcode #**|**Name**|
|---|---|---|---|
|0|S_ADD_CO_U32|38|S_BFE_U32|
|1|S_SUB_CO_U32|39|S_BFE_I32|
|2|S_ADD_CO_I32|40|S_BFE_U64|
|3|S_SUB_CO_I32|41|S_BFE_I64|
|4|S_ADD_CO_CI_U32|42|S_BFM_B32|
|5|S_SUB_CO_CI_U32|43|S_BFM_B64|
|6|S_ABSDIFF_I32|44|S_MUL_I32|
|8|S_LSHL_B32|45|S_MUL_HI_U32|
|9|S_LSHL_B64|46|S_MUL_HI_I32|
|10|S_LSHR_B32|48|S_CSELECT_B32|
|11|S_LSHR_B64|49|S_CSELECT_B64|
|12|S_ASHR_I32|50|S_PACK_LL_B32_B16|
|13|S_ASHR_I64|51|S_PACK_LH_B32_B16|
|14|S_LSHL1_ADD_U32|52|S_PACK_HH_B32_B16|
|15|S_LSHL2_ADD_U32|53|S_PACK_HL_B32_B16|
|16|S_LSHL3_ADD_U32|64|S_ADD_F32|
|17|S_LSHL4_ADD_U32|65|S_SUB_F32|
|18|S_MIN_I32|66|S_MIN_NUM_F32|
|19|S_MIN_U32|67|S_MAX_NUM_F32|
|20|S_MAX_I32|68|S_MUL_F32|
|21|S_MAX_U32|69|S_FMAAK_F32|
|22|S_AND_B32|70|S_FMAMK_F32|
|23|S_AND_B64|71|S_FMAC_F32|
|24|S_OR_B32|72|S_CVT_PK_RTZ_F16_F32|
|25|S_OR_B64|73|S_ADD_F16|
|26|S_XOR_B32|74|S_SUB_F16|
|27|S_XOR_B64|75|S_MIN_NUM_F16|
|28|S_NAND_B32|76|S_MAX_NUM_F16|
|29|S_NAND_B64|77|S_MUL_F16|
|30|S_NOR_B32|78|S_FMAC_F16|
|31|S_NOR_B64|79|S_MINIMUM_F32|
|32|S_XNOR_B32|80|S_MAXIMUM_F32|
|33|S_XNOR_B64|81|S_MINIMUM_F16|
|34|S_AND_NOT1_B32|82|S_MAXIMUM_F16|
|35|S_AND_NOT1_B64|83|S_ADD_NC_U64|
|36|S_OR_NOT1_B32|84|S_SUB_NC_U64|
|37|S_OR_NOT1_B64|85|S_MUL_U64|

### 14.1.2. SOPK

![](images/x313.png)

**Description** This is a scalar instruction with one 16-bit signed immediate (SIMM16) input and a single destination. Instructions that take 2 inputs use the destination as the first input and the SIMM16 as the second input.

<!-- page 174 -->

**E.g. "S_ADDK_I32 S0, 1" means "S0 = S0 + 1".**

_Table 74. SOPK Fields_

|**Field Name**|**Bits**|**Format or Description**|
|---|---|---|
|SIMM16|[15:0]|Signed immediate 16-bit value.|
|SDST|[22:16]|Scalar destination, and can provide second source operand.|
||0-105|SGPR0 - SGPR105: Scalar general-purpose registers.|
||106|VCC_LO: VCC[31:0].|
||107|VCC_HI: VCC[63:32].|
||108-123|TTMP0 - TTMP15: Trap handler temporary register.|
||124|NULL|
||125|M0. Misc register 0.|
||126|EXEC_LO: EXEC[31:0].|
||127|EXEC_HI: EXEC[63:32].|
|OP|[27:23]|See Opcode table below.|
|ENCODING|[31:28]|'b1011|

_Table 75. SOPK Opcodes_

|**Opcode #**|**Name**|**Opcode #**|**Name**|
|---|---|---|---|
|0|S_MOVK_I32|17|S_GETREG_B32|
|1|S_VERSION|18|S_SETREG_B32|
|2|S_CMOVK_I32|19|S_SETREG_IMM32_B32|
|15|S_ADDK_CO_I32|20|S_CALL_I64|
|16|S_MULK_I32|||

### 14.1.3. SOP1

![](images/x233.png)

**Description** This is a scalar instruction with one input and one output. Can be followed by a 32-bit literal constant.

_Table 76. SOP1 Fields_

<!-- page 175 -->

|**Field Name**|**Bits**|**Format or Description**|
|---|---|---|
|SSRC0|[7:0]|Source 0. First operand for the instruction.|
||0-105|SGPR0 - SGPR105: Scalar general-purpose registers.|
||106|VCC_LO: VCC[31:0].|
||107|VCC_HI: VCC[63:32].|
||108-123|TTMP0 - TTMP15: Trap handler temporary register.|
||124|NULL|
||125|M0. Misc register 0.|
||126|EXEC_LO: EXEC[31:0].|
||127|EXEC_HI: EXEC[63:32].|
||128|0.|
||129-192|Signed integer 1 to 64.|
||193-208|Signed integer -1 to -16.|
||209-229|Reserved.|
||230|FLAT_SCRATCH_BASE_LO|
||231|FLAT_SCRATCH_BASE_HI|
||232-234|Reserved.|
||235|SHARED_BASE (Memory Aperture definition).|
||236|SHARED_LIMIT (Memory Aperture definition).|
||237|Reserved.|
||238|Reserved.|
||239|Reserved.|
||240|0.5.|
||241|-0.5.|
||242|1.0.|
||243|-1.0.|
||244|2.0.|
||245|-2.0.|
||246|4.0.|
||247|-4.0.|
||248|1/(2*PI).|
||249 - 252|Reserved.|
||253|SCC.|
||254|64-bit Literal constant.|
||255|32-bit Literal constant.|
|OP|[15:8]|See Opcode table below.|
|SDST|[22:16]|Scalar destination.<br>Same codes as SSRC0, above except only codes 0-127 are valid.|
|ENCODING|[31:23]|'b10_1111101|

_Table 77. SOP1 Opcodes_

|**Opcode #**|**Name**|**Opcode #**|**Name**|
|---|---|---|---|
|0|S_MOV_B32|46|S_OR_NOT0_SAVEEXEC_B32|
|1|S_MOV_B64|47|S_OR_NOT0_SAVEEXEC_B64|
|2|S_CMOV_B32|48|S_AND_NOT1_SAVEEXEC_B32|
|3|S_CMOV_B64|49|S_AND_NOT1_SAVEEXEC_B64|
|4|S_BREV_B32|50|S_OR_NOT1_SAVEEXEC_B32|
|5|S_BREV_B64|51|S_OR_NOT1_SAVEEXEC_B64|
|6|S_GET_SHADER_CYCLES_U64|52|S_AND_NOT0_WREXEC_B32|
|8|S_CTZ_I32_B32|53|S_AND_NOT0_WREXEC_B64|
|9|S_CTZ_I32_B64|54|S_AND_NOT1_WREXEC_B32|
|10|S_CLZ_I32_U32|55|S_AND_NOT1_WREXEC_B64|
|11|S_CLZ_I32_U64|64|S_MOVRELS_B32|

|**Opcode #**|**Name**|**Opcode #**|**Name**|
|---|---|---|---|
|12|S_CLS_I32|65|S_MOVRELS_B64|
|13|S_CLS_I32_I64|66|S_MOVRELD_B32|
|14|S_SEXT_I32_I8|67|S_MOVRELD_B64|
|15|S_SEXT_I32_I16|68|S_MOVRELSD_2_B32|
|16|S_BITSET0_B32|71|S_GET_PC_I64|
|17|S_BITSET0_B64|72|S_SET_PC_I64|
|18|S_BITSET1_B32|73|S_SWAP_PC_I64|
|19|S_BITSET1_B64|74|S_RFE_I64|
|20|S_BITREPLICATE_B64_B32|76|S_SENDMSG_RTN_B32|
|21|S_ABS_I32|77|S_SENDMSG_RTN_B64|
|22|S_BCNT0_I32_B32|78|S_BARRIER_SIGNAL|
|23|S_BCNT0_I32_B64|79|S_BARRIER_SIGNAL_ISFIRST|
|24|S_BCNT1_I32_B32|80|S_GET_BARRIER_STATE|
|25|S_BCNT1_I32_B64|81|S_BARRIER_INIT|
|26|S_QUADMASK_B32|82|S_BARRIER_JOIN|
|27|S_QUADMASK_B64|83|Reserved|
|28|S_WQM_B32|87|S_WAKEUP_BARRIER|
|29|S_WQM_B64|88|S_SLEEP_VAR|
|30|S_NOT_B32|96|S_CEIL_F32|
|31|S_NOT_B64|97|S_FLOOR_F32|
|32|S_AND_SAVEEXEC_B32|98|S_TRUNC_F32|
|33|S_AND_SAVEEXEC_B64|99|S_RNDNE_F32|
|34|S_OR_SAVEEXEC_B32|100|S_CVT_F32_I32|
|35|S_OR_SAVEEXEC_B64|101|S_CVT_F32_U32|
|36|S_XOR_SAVEEXEC_B32|102|S_CVT_I32_F32|
|37|S_XOR_SAVEEXEC_B64|103|S_CVT_U32_F32|
|38|S_NAND_SAVEEXEC_B32|104|S_CVT_F16_F32|
|39|S_NAND_SAVEEXEC_B64|105|S_CVT_F32_F16|
|40|S_NOR_SAVEEXEC_B32|106|S_CVT_HI_F32_F16|
|41|S_NOR_SAVEEXEC_B64|107|S_CEIL_F16|
|42|S_XNOR_SAVEEXEC_B32|108|S_FLOOR_F16|
|43|S_XNOR_SAVEEXEC_B64|109|S_TRUNC_F16|
|44|S_AND_NOT0_SAVEEXEC_B32|110|S_RNDNE_F16|
|45|S_AND_NOT0_SAVEEXEC_B64|||

<!-- page 176 -->

### 14.1.4. SOPC

![](images/x315.png)

**Description** This is a scalar instruction with two inputs that are compared and produces SCC as a result. Can be followed by a 32-bit literal constant.

_Table 78. SOPC Fields_

<!-- page 177 -->

|**Field Name**|**Bits**|**Format or Description**|
|---|---|---|
|SSRC0|[7:0]|Source 0. First operand for the instruction.|
||0-105|SGPR0 - SGPR105: Scalar general-purpose registers.|
||106|VCC_LO: VCC[31:0].|
||107|VCC_HI: VCC[63:32].|
||108-123|TTMP0 - TTMP15: Trap handler temporary register.|
||124|NULL|
||125|M0. Misc register 0.|
||126|EXEC_LO: EXEC[31:0].|
||127|EXEC_HI: EXEC[63:32].|
||128|0.|
||129-192|Signed integer 1 to 64.|
||193-208|Signed integer -1 to -16.|
||209-229|Reserved.|
||230|FLAT_SCRATCH_BASE_LO|
||231|FLAT_SCRATCH_BASE_HI|
||232-234|Reserved.|
||235|SHARED_BASE (Memory Aperture definition).|
||236|SHARED_LIMIT (Memory Aperture definition).|
||237|Reserved.|
||238|Reserved.|
||239|Reserved.|
||240|0.5.|
||241|-0.5.|
||242|1.0.|
||243|-1.0.|
||244|2.0.|
||245|-2.0.|
||246|4.0.|
||247|-4.0.|
||248|1/(2*PI).|
||249 - 252|Reserved.|
||253|SCC.|
||254|64-bit Literal constant.|
||255|32-bit Literal constant.|
|SSRC1|[15:8]|Second scalar source operand.<br>Same codes as SSRC0, above.|
|OP|[22:16]|See Opcode table below.|
|ENCODING|[31:23]|'b10_1111110|

_Table 79. SOPC Opcodes_

|**Opcode #**|**Name**|**Opcode #**|**Name**|
|---|---|---|---|
|0|S_CMP_EQ_I32|70|S_CMP_GE_F32|
|1|S_CMP_LG_I32|71|S_CMP_O_F32|
|2|S_CMP_GT_I32|72|S_CMP_U_F32|
|3|S_CMP_GE_I32|73|S_CMP_NGE_F32|
|4|S_CMP_LT_I32|74|S_CMP_NLG_F32|
|5|S_CMP_LE_I32|75|S_CMP_NGT_F32|
|6|S_CMP_EQ_U32|76|S_CMP_NLE_F32|
|7|S_CMP_LG_U32|77|S_CMP_NEQ_F32|
|8|S_CMP_GT_U32|78|S_CMP_NLT_F32|
|9|S_CMP_GE_U32|81|S_CMP_LT_F16|
|10|S_CMP_LT_U32|82|S_CMP_EQ_F16|

|**Opcode #**|**Name**|**Opcode #**|**Name**|
|---|---|---|---|
|11|S_CMP_LE_U32|83|S_CMP_LE_F16|
|12|S_BITCMP0_B32|84|S_CMP_GT_F16|
|13|S_BITCMP1_B32|85|S_CMP_LG_F16|
|14|S_BITCMP0_B64|86|S_CMP_GE_F16|
|15|S_BITCMP1_B64|87|S_CMP_O_F16|
|16|S_CMP_EQ_U64|88|S_CMP_U_F16|
|17|S_CMP_LG_U64|89|S_CMP_NGE_F16|
|65|S_CMP_LT_F32|90|S_CMP_NLG_F16|
|66|S_CMP_EQ_F32|91|S_CMP_NGT_F16|
|67|S_CMP_LE_F32|92|S_CMP_NLE_F16|
|68|S_CMP_GT_F32|93|S_CMP_NEQ_F16|
|69|S_CMP_LG_F32|94|S_CMP_NLT_F16|

<!-- page 178 -->

### 14.1.5. SOPP

![](images/x231.png)

**Description** This is a scalar instruction with one 16-bit signed immediate (SIMM16) input.

_Table 80. SOPP Fields_

|**Field Name**|**Bits**|**Format or Description**|
|---|---|---|
|SIMM16|[15:0]|Signed immediate 16-bit value.|
|OP|[22:16]|See Opcode table below.|
|ENCODING|[31:23]|'b10_1111111|

_Table 81. SOPP Opcodes_

|**Opcode #**|**Name**|**Opcode #**|**Name**|
|---|---|---|---|
|0|S_NOP|38|S_CBRANCH_EXECNZ|
|2|S_SETHALT|48|S_ENDPGM|
|3|S_SLEEP|49|S_ENDPGM_SAVED|
|4|S_MONITOR_SLEEP|52|S_WAKEUP|
|5|S_CLAUSE|53|S_SETPRIO|
|6|S_SET_VGPR_MSB|54|S_SENDMSG|
|7|S_DELAY_ALU|55|S_SENDMSGHALT|
|8|S_WAIT_ALU|56|S_INCPERFLEVEL|
|10|S_WAIT_IDLE|57|S_DECPERFLEVEL|
|16|S_TRAP|58|S_TTRACEDATA|
|17|S_ROUND_MODE|59|S_TTRACEDATA_IMM|
|18|S_DENORM_MODE|60|S_ICACHE_INV|
|19|Reserved|62|S_SETPRIO_INC_WG|
|20|S_BARRIER_WAIT|64|S_WAIT_LOADCNT|
|21|S_BARRIER_LEAVE|65|S_WAIT_STORECNT|
|31|S_CODE_END|69|S_WAIT_XCNT|
|32|S_BRANCH|70|S_WAIT_DSCNT|
|33|S_CBRANCH_SCC0|71|S_WAIT_KMCNT|
|34|S_CBRANCH_SCC1|72|S_WAIT_LOADCNT_DSCNT|

|**Opcode #**|**Name**|**Opcode #**|**Name**|
|---|---|---|---|
|35|S_CBRANCH_VCCZ|73|S_WAIT_STORECNT_DSCNT|
|36|S_CBRANCH_VCCNZ|74|S_WAIT_ASYNCCNT|
|37|S_CBRANCH_EXECZ|75|S_WAIT_TENSORCNT|

<!-- page 179 -->

<!-- page 180 -->

## 14.2. Scalar Memory Format

### 14.2.1. SMEM

![](images/x512.png)

**Description Scalar Memory data load**

_Table 82. SMEM Fields_

|**Field Name**|**Bits**|**Format or Description**|
|---|---|---|
|SBASE|[5:0]|SGPR-pair that provides base address or SGPR-quad that provides V#. (LSB of SGPR<br>address is omitted).|
|SDATA|[12:6]|SGPR that provides write data or accepts return data.|
|OP|[18:13]|See Opcode table below.|
|NV|[20]|Non-Volatile memory access|
|SCOPE|[22:21]|Memory Scope|
|TH|[24:23]|Memory Temporal Hint|
|ENCODING|[31:26]|'b111101|
|SCALE_OFFSET|[56]|Scale the address-offset SGPR by the data size, or not.|
|IOFFSET|[55:32]|An immediate signed byte offset. Ignored for cache invalidations.|
|SOFFSET|[63:57]|SGPR that supplies an unsigned byte offset. Disabled if set to NULL.|

_Table 83. SMEM Opcodes_

|**Opcode #**|**Name**|**Opcode #**|**Name**|
|---|---|---|---|
|0|S_LOAD_B32|19|S_BUFFER_LOAD_B256|
|1|S_LOAD_B64|20|S_BUFFER_LOAD_B512|
|2|S_LOAD_B128|21|S_BUFFER_LOAD_B96|
|3|S_LOAD_B256|24|S_BUFFER_LOAD_I8|
|4|S_LOAD_B512|25|S_BUFFER_LOAD_U8|
|5|S_LOAD_B96|26|S_BUFFER_LOAD_I16|
|8|S_LOAD_I8|27|S_BUFFER_LOAD_U16|
|9|S_LOAD_U8|33|S_DCACHE_INV|
|10|S_LOAD_I16|36|S_PREFETCH_INST|
|11|S_LOAD_U16|37|S_PREFETCH_INST_PC_REL|
|16|S_BUFFER_LOAD_B32|38|S_PREFETCH_DATA|
|17|S_BUFFER_LOAD_B64|39|S_BUFFER_PREFETCH_DATA|
|18|S_BUFFER_LOAD_B128|40|S_PREFETCH_DATA_PC_REL|

<!-- page 181 -->

## 14.3. Vector ALU Formats

### 14.3.1. VOP2

![](images/x346.png)

**Description** Vector ALU format with two input operands. Can be followed by a 32-bit literal constant or DPP instruction DWORD when the instruction allows it.

_Table 84. VOP2 Fields_

|**Field Name**|**Bits**|**Format or Description**|
|---|---|---|
|SRC0|[8:0]|Source 0. First operand for the instruction.|
||0-105|SGPR0 - SGPR105: Scalar general-purpose registers.|
||106|VCC_LO: VCC[31:0].|
||107|VCC_HI: VCC[63:32].|
||108-123|TTMP0 - TTMP15: Trap handler temporary register.|
||124|NULL|
||125|M0. Misc register 0.|
||126|EXEC_LO: EXEC[31:0].|
||127|EXEC_HI: EXEC[63:32].|
||128|0.|
||129-192|Signed integer 1 to 64.|
||193-208|Signed integer -1 to -16.|
||209-229|Reserved.|
||230|FLAT_SCRATCH_BASE_LO|
||231|FLAT_SCRATCH_BASE_HI|
||232|Reserved.|
||233|DPP8 (only valid as SRC0)|
||234|DPP8FI (only valid as SRC0)|
||235|SHARED_BASE (Memory Aperture definition).|
||236|SHARED_LIMIT (Memory Aperture definition).|
||237|Reserved.|
||238|Reserved.|
||239|Reserved.|
||240|0.5.|
||241|-0.5.|
||242|1.0.|
||243|-1.0.|
||244|2.0.|
||245|-2.0.|
||246|4.0.|
||247|-4.0.|
||248|1/(2*PI).|
||250|DPP16 (only valid as SRC0)|
||253|SCC.|
||254|64-bit Literal constant.|
||255|32-bit Literal constant.|
||256 - 511|VGPR 0 - 255|
|VSRC1|[16:9]|VGPR that provides the second operand.|
|VDST|[24:17]|Destination VGPR.|
|OP|[30:25]|See Opcode table below.|

|**Field Name**|**Bits**|**Format or Description**|
|---|---|---|
|ENCODING|[31]|'b0|

<!-- page 182 -->

_Table 85. VOP2 Opcodes_

|**Opcode #**|**Name**|**Opcode #**|**Name**|
|---|---|---|---|
|1|V_CNDMASK_B32|31|V_LSHLREV_B64|
|2|V_ADD_F64|32|V_ADD_CO_CI_U32|
|3|V_ADD_F32|33|V_SUB_CO_CI_U32|
|4|V_SUB_F32|34|V_SUBREV_CO_CI_U32|
|5|V_SUBREV_F32|35|V_FMAMK_F64|
|6|V_MUL_F64|36|V_FMAAK_F64|
|7|V_MUL_DX9_ZERO_F32|37|V_ADD_NC_U32|
|8|V_MUL_F32|38|V_SUB_NC_U32|
|9|V_MUL_I32_I24|39|V_SUBREV_NC_U32|
|10|V_MUL_HI_I32_I24|40|V_ADD_NC_U64|
|11|V_MUL_U32_U24|41|V_SUB_NC_U64|
|12|V_MUL_HI_U32_U24|42|V_MUL_U64|
|13|V_MIN_NUM_F64|43|V_FMAC_F32|
|14|V_MAX_NUM_F64|44|V_FMAMK_F32|
|17|V_MIN_I32|45|V_FMAAK_F32|
|18|V_MAX_I32|47|V_CVT_PK_RTZ_F16_F32|
|19|V_MIN_U32|48|V_MIN_NUM_F16|
|20|V_MAX_U32|49|V_MAX_NUM_F16|
|21|V_MIN_NUM_F32|50|V_ADD_F16|
|22|V_MAX_NUM_F32|51|V_SUB_F16|
|23|V_FMAC_F64|52|V_SUBREV_F16|
|24|V_LSHLREV_B32|53|V_MUL_F16|
|25|V_LSHRREV_B32|54|V_FMAC_F16|
|26|V_ASHRREV_I32|55|V_FMAMK_F16|
|27|V_AND_B32|56|V_FMAAK_F16|
|28|V_OR_B32|59|V_LDEXP_F16|
|29|V_XOR_B32|60|V_PK_FMAC_F16|
|30|V_XNOR_B32|||

### 14.3.2. VOP1

![](images/x348.png)

**Description** Vector ALU format with one input operand. Can be followed by a 32-bit literal constant or DPP instruction DWORD when the instruction allows it.

_Table 86. VOP1 Fields_

<!-- page 183 -->

|**Field Name**|**Bits**|**Format or Description**|
|---|---|---|
|SRC0|[8:0]|Source 0. First operand for the instruction.|
||0-105|SGPR0 - SGPR105: Scalar general-purpose registers.|
||106|VCC_LO: VCC[31:0].|
||107|VCC_HI: VCC[63:32].|
||108-123|TTMP0 - TTMP15: Trap handler temporary register.|
||124|NULL|
||125|M0. Misc register 0.|
||126|EXEC_LO: EXEC[31:0].|
||127|EXEC_HI: EXEC[63:32].|
||128|0.|
||129-192|Signed integer 1 to 64.|
||193-208|Signed integer -1 to -16.|
||209-229|Reserved.|
||230|FLAT_SCRATCH_BASE_LO|
||231|FLAT_SCRATCH_BASE_HI|
||232|Reserved.|
||233|DPP8 (only valid as SRC0)|
||234|DPP8FI (only valid as SRC0)|
||235|SHARED_BASE (Memory Aperture definition).|
||236|SHARED_LIMIT (Memory Aperture definition).|
||237|Reserved.|
||238|Reserved.|
||239|Reserved.|
||240|0.5.|
||241|-0.5.|
||242|1.0.|
||243|-1.0.|
||244|2.0.|
||245|-2.0.|
||246|4.0.|
||247|-4.0.|
||248|1/(2*PI).|
||250|DPP16 (only valid as SRC0)|
||253|SCC.|
||254|64-bit Literal constant.|
||255|32-bit Literal constant.|
||256 - 511|VGPR 0 - 255|
|OP|[15:9]|See Opcode table below.|
|VDST|[24:17]|Destination VGPR.|
|ENCODING|[31:25]|'b0_111111|

_Table 87. VOP1 Opcodes_

|**Opcode #**|**Name**|**Opcode #**|**Name**|
|---|---|---|---|
|0|V_NOP|63|V_FREXP_EXP_I32_F32|
|1|V_MOV_B32|64|V_FREXP_MANT_F32|
|2|V_READFIRSTLANE_B32|66|V_MOVRELD_B32|
|3|V_CVT_I32_F64|67|V_MOVRELS_B32|
|4|V_CVT_F64_I32|68|V_MOVRELSD_B32|
|5|V_CVT_F32_I32|69|Reserved|
|6|V_CVT_F32_U32|72|V_MOVRELSD_2_B32|
|7|V_CVT_U32_F32|73|V_PERMLANE16_SWAP_B32|
|8|V_CVT_I32_F32|74|V_TANH_BF16|

|**Opcode #**|**Name**|**Opcode #**|**Name**|
|---|---|---|---|
|10|V_CVT_F16_F32|75|V_PRNG_B32|
|11|V_CVT_F32_F16|80|V_CVT_F16_U16|
|12|V_CVT_NEAREST_I32_F32|81|V_CVT_F16_I16|
|13|V_CVT_FLOOR_I32_F32|82|V_CVT_U16_F16|
|14|V_CVT_OFF_F32_I4|83|V_CVT_I16_F16|
|15|V_CVT_F32_F64|84|V_RCP_F16|
|16|V_CVT_F64_F32|85|V_SQRT_F16|
|17|V_CVT_F32_UBYTE0|86|V_RSQ_F16|
|18|V_CVT_F32_UBYTE1|87|V_LOG_F16|
|19|V_CVT_F32_UBYTE2|88|V_EXP_F16|
|20|V_CVT_F32_UBYTE3|89|V_FREXP_MANT_F16|
|21|V_CVT_U32_F64|90|V_FREXP_EXP_I16_F16|
|22|V_CVT_F64_U32|91|V_FLOOR_F16|
|23|V_TRUNC_F64|92|V_CEIL_F16|
|24|V_CEIL_F64|93|V_TRUNC_F16|
|25|V_RNDNE_F64|94|V_RNDNE_F16|
|26|V_FLOOR_F64|95|V_FRACT_F16|
|27|V_PIPEFLUSH|96|V_SIN_F16|
|28|V_MOV_B16|97|V_COS_F16|
|29|V_MOV_B64|98|V_SAT_PK_U8_I16|
|30|V_TANH_F32|99|V_CVT_NORM_I16_F16|
|31|V_TANH_F16|100|V_CVT_NORM_U16_F16|
|32|V_FRACT_F32|101|V_SWAP_B32|
|33|V_TRUNC_F32|102|V_SWAP_B16|
|34|V_CEIL_F32|104|V_SWAPREL_B32|
|35|V_RNDNE_F32|105|V_NOT_B16|
|36|V_FLOOR_F32|106|V_CVT_I32_I16|
|37|V_EXP_F32|107|V_CVT_U32_U16|
|39|V_LOG_F32|108|V_CVT_F32_FP8|
|42|V_RCP_F32|109|V_CVT_F32_BF8|
|43|V_RCP_IFLAG_F32|110|V_CVT_PK_F32_FP8|
|46|V_RSQ_F32|111|V_CVT_PK_F32_BF8|
|47|V_RCP_F64|114|V_CVT_F32_BF16|
|49|V_RSQ_F64|115|V_SAT_PK4_I4_I8|
|51|V_SQRT_F32|116|V_SAT_PK4_U4_U8|
|52|V_SQRT_F64|117|V_CVT_PK_F16_FP8|
|53|V_SIN_F32|118|V_CVT_PK_F16_BF8|
|54|V_COS_F32|119|V_CVT_F16_FP8|
|55|V_NOT_B32|120|V_CVT_F16_BF8|
|56|V_BFREV_B32|121|V_RCP_BF16|
|57|V_CLZ_I32_U32|122|V_SQRT_BF16|
|58|V_CTZ_I32_B32|123|V_RSQ_BF16|
|59|V_CLS_I32|124|V_LOG_BF16|
|60|V_FREXP_EXP_I32_F64|125|V_EXP_BF16|
|61|V_FREXP_MANT_F64|126|V_SIN_BF16|
|62|V_FRACT_F64|127|V_COS_BF16|

<!-- page 184 -->

<!-- page 185 -->

### 14.3.3. VOPC

![](images/x350.png)

**Description** Vector instruction taking two inputs and producing a comparison result. Can be followed by a 32-bit literal constant or DPP control DWORD. Vector Comparison operations are divided into three groups:

- those that can use any one of 16 comparison operations,

- those that can use any one of 8, and

- those that have a single comparison operation.

The final opcode number is determined by adding the base for the opcode family plus the offset from the compare op. Compare instructions write a result to VCC (for VOPC) or an SGPR (for VOP3). Additionally, compare instructions have variants that writes to the EXEC mask instead of VCC or SGPR. The destination of the compare result is VCC or EXEC when encoded using the VOPC format, and can be an arbitrary SGPR (indicated in the VDST field) when only encoded in the VOP3 format.

**Comparison Operations**

_Table 88. Comparison Operations_

|**Compare Operation**|**Opcode**<br>**Offset**|**Description**|
|---|---|---|
|Sixteen Compare Operations (COMPF)|||
|F|0|D.u = 0|
|LT|1|D.u = (S0 < S1)|
|EQ|2|D.u = (S0 == S1)|
|LE|3|D.u = (S0 <= S1)|
|GT|4|D.u = (S0 > S1)|
|LG|5|D.u = (S0 <> S1)|
|GE|6|D.u = (S0 >= S1)|
|O|7|D.u = (!isNaN(S0) && !isNaN(S1))|
|U|8|D.u = (isNaN(S0)\|\|isNaN(S1))|
|NGE|9|D.u = !(S0 >= S1)|
|NLG|10|D.u = !(S0 <> S1)|
|NGT|11|D.u = !(S0 > S1)|
|NLE|12|D.u = !(S0 <= S1)|
|NEQ|13|D.u = !(S0 == S1)|
|NLT|14|D.u = !(S0 < S1)|
|TRU|15|D.u = 1|
|Eight Compare Operations (COMPI)|||
|F|0|D.u = 0|
|LT|1|D.u = (S0 < S1)|
|EQ|2|D.u = (S0 == S1)|
|LE|3|D.u = (S0 <= S1)|
|GT|4|D.u = (S0 > S1)|
|NE|5|D.u = (S0 <> S1)|
|GE|6|D.u = (S0 >= S1)|

|**Compare Operation**|**Opcode**<br>**Offset**|**Description**|
|---|---|---|
|TRU|7|D.u = 1|

<!-- page 186 -->

_Table 89. VOPC Fields_

|**Field Name**|**Bits**|**Format or Description**|
|---|---|---|
|SRC0|[8:0]|Source 0. First operand for the instruction.|
||0-105|SGPR0 - SGPR105: Scalar general-purpose registers.|
||106|VCC_LO: VCC[31:0].|
||107|VCC_HI: VCC[63:32].|
||108-123|TTMP0 - TTMP15: Trap handler temporary register.|
||124|NULL|
||125|M0. Misc register 0.|
||126|EXEC_LO: EXEC[31:0].|
||127|EXEC_HI: EXEC[63:32].|
||128|0.|
||129-192|Signed integer 1 to 64.|
||193-208|Signed integer -1 to -16.|
||209-229|Reserved.|
||230|FLAT_SCRATCH_BASE_LO|
||231|FLAT_SCRATCH_BASE_HI|
||232|Reserved.|
||233|DPP8 (only valid as SRC0)|
||234|DPP8FI (only valid as SRC0)|
||235|SHARED_BASE (Memory Aperture definition).|
||236|SHARED_LIMIT (Memory Aperture definition).|
||237|Reserved.|
||238|Reserved.|
||239|Reserved.|
||240|0.5.|
||241|-0.5.|
||242|1.0.|
||243|-1.0.|
||244|2.0.|
||245|-2.0.|
||246|4.0.|
||247|-4.0.|
||248|1/(2*PI).|
||250|DPP16 (only valid as SRC0)|
||253|SCC.|
||254|64-bit Literal constant.|
||255|32-bit Literal constant.|
||256 - 511|VGPR 0 - 255|
|VSRC1|[16:9]|VGPR that provides the second operand.|
|OP|[24:17]|See Opcode table below.|
|ENCODING|[31:25]|'b0_111110|

_Table 90. VOPC Opcodes_

|**Opcode #**|**Name**|**Opcode #**|**Name**|
|---|---|---|---|
|1|V_CMP_LT_F16|129|V_CMPX_LT_F16|
|2|V_CMP_EQ_F16|130|V_CMPX_EQ_F16|
|3|V_CMP_LE_F16|131|V_CMPX_LE_F16|
|4|V_CMP_GT_F16|132|V_CMPX_GT_F16|

|**Opcode #**|**Name**|**Opcode #**|**Name**|
|---|---|---|---|
|5|V_CMP_LG_F16|133|V_CMPX_LG_F16|
|6|V_CMP_GE_F16|134|V_CMPX_GE_F16|
|7|V_CMP_O_F16|135|V_CMPX_O_F16|
|8|V_CMP_U_F16|136|V_CMPX_U_F16|
|9|V_CMP_NGE_F16|137|V_CMPX_NGE_F16|
|10|V_CMP_NLG_F16|138|V_CMPX_NLG_F16|
|11|V_CMP_NGT_F16|139|V_CMPX_NGT_F16|
|12|V_CMP_NLE_F16|140|V_CMPX_NLE_F16|
|13|V_CMP_NEQ_F16|141|V_CMPX_NEQ_F16|
|14|V_CMP_NLT_F16|142|V_CMPX_NLT_F16|
|17|V_CMP_LT_F32|145|V_CMPX_LT_F32|
|18|V_CMP_EQ_F32|146|V_CMPX_EQ_F32|
|19|V_CMP_LE_F32|147|V_CMPX_LE_F32|
|20|V_CMP_GT_F32|148|V_CMPX_GT_F32|
|21|V_CMP_LG_F32|149|V_CMPX_LG_F32|
|22|V_CMP_GE_F32|150|V_CMPX_GE_F32|
|23|V_CMP_O_F32|151|V_CMPX_O_F32|
|24|V_CMP_U_F32|152|V_CMPX_U_F32|
|25|V_CMP_NGE_F32|153|V_CMPX_NGE_F32|
|26|V_CMP_NLG_F32|154|V_CMPX_NLG_F32|
|27|V_CMP_NGT_F32|155|V_CMPX_NGT_F32|
|28|V_CMP_NLE_F32|156|V_CMPX_NLE_F32|
|29|V_CMP_NEQ_F32|157|V_CMPX_NEQ_F32|
|30|V_CMP_NLT_F32|158|V_CMPX_NLT_F32|
|33|V_CMP_LT_F64|161|V_CMPX_LT_F64|
|34|V_CMP_EQ_F64|162|V_CMPX_EQ_F64|
|35|V_CMP_LE_F64|163|V_CMPX_LE_F64|
|36|V_CMP_GT_F64|164|V_CMPX_GT_F64|
|37|V_CMP_LG_F64|165|V_CMPX_LG_F64|
|38|V_CMP_GE_F64|166|V_CMPX_GE_F64|
|39|V_CMP_O_F64|167|V_CMPX_O_F64|
|40|V_CMP_U_F64|168|V_CMPX_U_F64|
|41|V_CMP_NGE_F64|169|V_CMPX_NGE_F64|
|42|V_CMP_NLG_F64|170|V_CMPX_NLG_F64|
|43|V_CMP_NGT_F64|171|V_CMPX_NGT_F64|
|44|V_CMP_NLE_F64|172|V_CMPX_NLE_F64|
|45|V_CMP_NEQ_F64|173|V_CMPX_NEQ_F64|
|46|V_CMP_NLT_F64|174|V_CMPX_NLT_F64|
|49|V_CMP_LT_I16|177|V_CMPX_LT_I16|
|50|V_CMP_EQ_I16|178|V_CMPX_EQ_I16|
|51|V_CMP_LE_I16|179|V_CMPX_LE_I16|
|52|V_CMP_GT_I16|180|V_CMPX_GT_I16|
|53|V_CMP_NE_I16|181|V_CMPX_NE_I16|
|54|V_CMP_GE_I16|182|V_CMPX_GE_I16|
|57|V_CMP_LT_U16|185|V_CMPX_LT_U16|
|58|V_CMP_EQ_U16|186|V_CMPX_EQ_U16|
|59|V_CMP_LE_U16|187|V_CMPX_LE_U16|

<!-- page 187 -->

<!-- page 188 -->

|**Opcode #**|**Name**|**Opcode #**|**Name**|
|---|---|---|---|
|60|V_CMP_GT_U16|188|V_CMPX_GT_U16|
|61|V_CMP_NE_U16|189|V_CMPX_NE_U16|
|62|V_CMP_GE_U16|190|V_CMPX_GE_U16|
|65|V_CMP_LT_I32|193|V_CMPX_LT_I32|
|66|V_CMP_EQ_I32|194|V_CMPX_EQ_I32|
|67|V_CMP_LE_I32|195|V_CMPX_LE_I32|
|68|V_CMP_GT_I32|196|V_CMPX_GT_I32|
|69|V_CMP_NE_I32|197|V_CMPX_NE_I32|
|70|V_CMP_GE_I32|198|V_CMPX_GE_I32|
|73|V_CMP_LT_U32|201|V_CMPX_LT_U32|
|74|V_CMP_EQ_U32|202|V_CMPX_EQ_U32|
|75|V_CMP_LE_U32|203|V_CMPX_LE_U32|
|76|V_CMP_GT_U32|204|V_CMPX_GT_U32|
|77|V_CMP_NE_U32|205|V_CMPX_NE_U32|
|78|V_CMP_GE_U32|206|V_CMPX_GE_U32|
|81|V_CMP_LT_I64|209|V_CMPX_LT_I64|
|82|V_CMP_EQ_I64|210|V_CMPX_EQ_I64|
|83|V_CMP_LE_I64|211|V_CMPX_LE_I64|
|84|V_CMP_GT_I64|212|V_CMPX_GT_I64|
|85|V_CMP_NE_I64|213|V_CMPX_NE_I64|
|86|V_CMP_GE_I64|214|V_CMPX_GE_I64|
|89|V_CMP_LT_U64|217|V_CMPX_LT_U64|
|90|V_CMP_EQ_U64|218|V_CMPX_EQ_U64|
|91|V_CMP_LE_U64|219|V_CMPX_LE_U64|
|92|V_CMP_GT_U64|220|V_CMPX_GT_U64|
|93|V_CMP_NE_U64|221|V_CMPX_NE_U64|
|94|V_CMP_GE_U64|222|V_CMPX_GE_U64|
|125|V_CMP_CLASS_F16|253|V_CMPX_CLASS_F16|
|126|V_CMP_CLASS_F32|254|V_CMPX_CLASS_F32|
|127|V_CMP_CLASS_F64|255|V_CMPX_CLASS_F64|

### 14.3.4. VOP3

![](images/x352.png)

**Description** Vector ALU format with three input operands. Can be followed by a 32-bit literal constant or DPP instruction DWORD when the instruction allows it.

_Table 91. VOP3 Fields_

|**Field Name**|**Bits**|**Format or Description**|
|---|---|---|
|VDST|[7:0]|Destination VGPR|
|ABS|[10:8]|Absolute value of input. [8] = src0, [9] = src1, [10] = src2|
|OPSEL|[14:11]|Operand select for 16-bit data. 0 = select low half, 1 = select high half. [11] = src0,<br>[12] = src1, [13] = src2, [14] = dest.|
|CM|[15]|Clamp output|

|**Field Name**|**Bits**|**Format or Description**|
|---|---|---|
|OP|[25:16]|Opcode. See next table.|
|ENCODING|[31:26]|'b110101|
|SRC0|[40:32]|Source 0. First operand for the instruction.|
||0-105|SGPR0 - SGPR105: Scalar general-purpose registers.|
||106|VCC_LO: VCC[31:0].|
||107|VCC_HI: VCC[63:32].|
||108-123|TTMP0 - TTMP15: Trap handler temporary register.|
||124|NULL|
||125|M0. Misc register 0.|
||126|EXEC_LO: EXEC[31:0].|
||127|EXEC_HI: EXEC[63:32].|
||128|0.|
||129-192|Signed integer 1 to 64.|
||193-208|Signed integer -1 to -16.|
||209-229|Reserved.|
||230|FLAT_SCRATCH_BASE_LO|
||231|FLAT_SCRATCH_BASE_HI|
||232|Reserved.|
||233|DPP8 (only valid as SRC0)|
||234|DPP8FI (only valid as SRC0)|
||235|SHARED_BASE (Memory Aperture definition).|
||236|SHARED_LIMIT (Memory Aperture definition).|
||237|Reserved.|
||238|Reserved.|
||239|Reserved.|
||240|0.5.|
||241|-0.5.|
||242|1.0.|
||243|-1.0.|
||244|2.0.|
||245|-2.0.|
||246|4.0.|
||247|-4.0.|
||248|1/(2*PI).|
||250|DPP16 (only valid as SRC0)|
||253|SCC.|
||254|Reserved.|
||255|Literal constant.|
||256 - 511|VGPR 0 - 255|
|SRC1|[49:41]|Second input operand. Same options as SRC0.|
|SRC2|[58:50]|Third input operand. Same options as SRC0.|
|OMOD|[60:59]|Output Modifier: 0=none, 1=*2, 2=*4, 3=*0.5|
|NEG|[63:61]|Negate input. [61] = src0, [62] = src1, [63] = src2|

<!-- page 189 -->

_Table 92. VOP3 Opcodes_

|**Opcode #**|**Name**|**Opcode #**|**Name**|
|---|---|---|---|
|1|V_CMP_LT_F16|456|V_MOVRELSD_2_B32|
|2|V_CMP_EQ_F16|457|V_PERMLANE16_SWAP_B32|
|3|V_CMP_LE_F16|458|V_TANH_BF16|
|4|V_CMP_GT_F16|459|V_PRNG_B32|
|5|V_CMP_LG_F16|464|V_CVT_F16_U16|
|6|V_CMP_GE_F16|465|V_CVT_F16_I16|

|**Opcode #**|**Name**|**Opcode #**|**Name**|
|---|---|---|---|
|7|V_CMP_O_F16|466|V_CVT_U16_F16|
|8|V_CMP_U_F16|467|V_CVT_I16_F16|
|9|V_CMP_NGE_F16|468|V_RCP_F16|
|10|V_CMP_NLG_F16|469|V_SQRT_F16|
|11|V_CMP_NGT_F16|470|V_RSQ_F16|
|12|V_CMP_NLE_F16|471|V_LOG_F16|
|13|V_CMP_NEQ_F16|472|V_EXP_F16|
|14|V_CMP_NLT_F16|473|V_FREXP_MANT_F16|
|17|V_CMP_LT_F32|474|V_FREXP_EXP_I16_F16|
|18|V_CMP_EQ_F32|475|V_FLOOR_F16|
|19|V_CMP_LE_F32|476|V_CEIL_F16|
|20|V_CMP_GT_F32|477|V_TRUNC_F16|
|21|V_CMP_LG_F32|478|V_RNDNE_F16|
|22|V_CMP_GE_F32|479|V_FRACT_F16|
|23|V_CMP_O_F32|480|V_SIN_F16|
|24|V_CMP_U_F32|481|V_COS_F16|
|25|V_CMP_NGE_F32|482|V_SAT_PK_U8_I16|
|26|V_CMP_NLG_F32|483|V_CVT_NORM_I16_F16|
|27|V_CMP_NGT_F32|484|V_CVT_NORM_U16_F16|
|28|V_CMP_NLE_F32|489|V_NOT_B16|
|29|V_CMP_NEQ_F32|490|V_CVT_I32_I16|
|30|V_CMP_NLT_F32|491|V_CVT_U32_U16|
|33|V_CMP_LT_F64|492|V_CVT_F32_FP8|
|34|V_CMP_EQ_F64|493|V_CVT_F32_BF8|
|35|V_CMP_LE_F64|494|V_CVT_PK_F32_FP8|
|36|V_CMP_GT_F64|495|V_CVT_PK_F32_BF8|
|37|V_CMP_LG_F64|498|V_CVT_F32_BF16|
|38|V_CMP_GE_F64|499|V_SAT_PK4_I4_I8|
|39|V_CMP_O_F64|500|V_SAT_PK4_U4_U8|
|40|V_CMP_U_F64|501|V_CVT_PK_F16_FP8|
|41|V_CMP_NGE_F64|502|V_CVT_PK_F16_BF8|
|42|V_CMP_NLG_F64|503|V_CVT_F16_FP8|
|43|V_CMP_NGT_F64|504|V_CVT_F16_BF8|
|44|V_CMP_NLE_F64|505|V_RCP_BF16|
|45|V_CMP_NEQ_F64|506|V_SQRT_BF16|
|46|V_CMP_NLT_F64|507|V_RSQ_BF16|
|49|V_CMP_LT_I16|508|V_LOG_BF16|
|50|V_CMP_EQ_I16|509|V_EXP_BF16|
|51|V_CMP_LE_I16|510|V_SIN_BF16|
|52|V_CMP_GT_I16|511|V_COS_BF16|
|53|V_CMP_NE_I16|521|V_FMA_DX9_ZERO_F32|
|54|V_CMP_GE_I16|522|V_MAD_I32_I24|
|57|V_CMP_LT_U16|523|V_MAD_U32_U24|
|58|V_CMP_EQ_U16|524|V_CUBEID_F32|
|59|V_CMP_LE_U16|525|V_CUBESC_F32|
|60|V_CMP_GT_U16|526|V_CUBETC_F32|
|61|V_CMP_NE_U16|527|V_CUBEMA_F32|

<!-- page 190 -->

<!-- page 191 -->

|**Opcode #**|**Name**|**Opcode #**|**Name**|
|---|---|---|---|
|62|V_CMP_GE_U16|528|V_BFE_U32|
|65|V_CMP_LT_I32|529|V_BFE_I32|
|66|V_CMP_EQ_I32|530|V_BFI_B32|
|67|V_CMP_LE_I32|531|V_FMA_F32|
|68|V_CMP_GT_I32|532|V_FMA_F64|
|69|V_CMP_NE_I32|533|V_LERP_U8|
|70|V_CMP_GE_I32|534|V_ALIGNBIT_B32|
|73|V_CMP_LT_U32|535|V_ALIGNBYTE_B32|
|74|V_CMP_EQ_U32|536|V_MULLIT_F32|
|75|V_CMP_LE_U32|538|V_MIN3_I32|
|76|V_CMP_GT_U32|539|V_MIN3_U32|
|77|V_CMP_NE_U32|541|V_MAX3_I32|
|78|V_CMP_GE_U32|542|V_MAX3_U32|
|81|V_CMP_LT_I64|544|V_MED3_I32|
|82|V_CMP_EQ_I64|545|V_MED3_U32|
|83|V_CMP_LE_I64|546|V_SAD_U8|
|84|V_CMP_GT_I64|547|V_SAD_HI_U8|
|85|V_CMP_NE_I64|548|V_SAD_U16|
|86|V_CMP_GE_I64|549|V_SAD_U32|
|89|V_CMP_LT_U64|550|V_CVT_PK_U8_F32|
|90|V_CMP_EQ_U64|551|V_DIV_FIXUP_F32|
|91|V_CMP_LE_U64|552|V_DIV_FIXUP_F64|
|92|V_CMP_GT_U64|553|V_MIN3_NUM_F32|
|93|V_CMP_NE_U64|554|V_MAX3_NUM_F32|
|94|V_CMP_GE_U64|555|V_MIN3_NUM_F16|
|125|V_CMP_CLASS_F16|556|V_MAX3_NUM_F16|
|126|V_CMP_CLASS_F32|557|V_MINIMUM3_F32|
|127|V_CMP_CLASS_F64|558|V_MAXIMUM3_F32|
|129|V_CMPX_LT_F16|559|V_MINIMUM3_F16|
|130|V_CMPX_EQ_F16|560|V_MAXIMUM3_F16|
|131|V_CMPX_LE_F16|561|V_MED3_NUM_F32|
|132|V_CMPX_GT_F16|562|V_MED3_NUM_F16|
|133|V_CMPX_LG_F16|563|V_BITOP3_B16|
|134|V_CMPX_GE_F16|564|V_BITOP3_B32|
|135|V_CMPX_O_F16|565|V_MAD_U32|
|136|V_CMPX_U_F16|567|V_DIV_FMAS_F32|
|137|V_CMPX_NGE_F16|568|V_DIV_FMAS_F64|
|138|V_CMPX_NLG_F16|569|V_MSAD_U8|
|139|V_CMPX_NGT_F16|570|V_QSAD_PK_U16_U8|
|140|V_CMPX_NLE_F16|571|V_MQSAD_PK_U16_U8|
|141|V_CMPX_NEQ_F16|573|V_MQSAD_U32_U8|
|142|V_CMPX_NLT_F16|575|V_PERM_PK16_B4_U4|
|145|V_CMPX_LT_F32|576|V_XOR3_B32|
|146|V_CMPX_EQ_F32|577|V_MAD_U16|
|147|V_CMPX_LE_F32|578|V_PERM_PK16_B6_U4|
|148|V_CMPX_GT_F32|579|V_PERM_PK16_B8_U4|
|149|V_CMPX_LG_F32|580|V_PERM_B32|

|**Opcode #**|**Name**|**Opcode #**|**Name**|
|---|---|---|---|
|150|V_CMPX_GE_F32|581|V_XAD_U32|
|151|V_CMPX_O_F32|582|V_LSHL_ADD_U32|
|152|V_CMPX_U_F32|583|V_ADD_LSHL_U32|
|153|V_CMPX_NGE_F32|584|V_FMA_F16|
|154|V_CMPX_NLG_F32|586|V_MIN3_I16|
|155|V_CMPX_NGT_F32|587|V_MIN3_U16|
|156|V_CMPX_NLE_F32|589|V_MAX3_I16|
|157|V_CMPX_NEQ_F32|590|V_MAX3_U16|
|158|V_CMPX_NLT_F32|592|V_MED3_I16|
|161|V_CMPX_LT_F64|593|V_MED3_U16|
|162|V_CMPX_EQ_F64|594|V_LSHL_ADD_U64|
|163|V_CMPX_LE_F64|595|V_MAD_I16|
|164|V_CMPX_GT_F64|596|V_DIV_FIXUP_F16|
|165|V_CMPX_LG_F64|597|V_ADD3_U32|
|166|V_CMPX_GE_F64|598|V_LSHL_OR_B32|
|167|V_CMPX_O_F64|599|V_AND_OR_B32|
|168|V_CMPX_U_F64|600|V_OR3_B32|
|169|V_CMPX_NGE_F64|601|V_MAD_U32_U16|
|170|V_CMPX_NLG_F64|602|V_MAD_I32_I16|
|171|V_CMPX_NGT_F64|603|V_PERMLANE16_B32|
|172|V_CMPX_NLE_F64|604|V_PERMLANEX16_B32|
|173|V_CMPX_NEQ_F64|605|V_CNDMASK_B16|
|174|V_CMPX_NLT_F64|606|V_ADD_MAX_I32|
|177|V_CMPX_LT_I16|607|V_ADD_MAX_U32|
|178|V_CMPX_EQ_I16|608|V_ADD_MIN_I32|
|179|V_CMPX_LE_I16|609|V_ADD_MIN_U32|
|180|V_CMPX_GT_I16|610|V_MAXMIN_U32|
|181|V_CMPX_NE_I16|611|V_MINMAX_U32|
|182|V_CMPX_GE_I16|612|V_MAXMIN_I32|
|185|V_CMPX_LT_U16|613|V_MINMAX_I32|
|186|V_CMPX_EQ_U16|616|V_MINMAX_NUM_F32|
|187|V_CMPX_LE_U16|617|V_MAXMIN_NUM_F32|
|188|V_CMPX_GT_U16|618|V_MINMAX_NUM_F16|
|189|V_CMPX_NE_U16|619|V_MAXMIN_NUM_F16|
|190|V_CMPX_GE_U16|620|V_MINIMUMMAXIMUM_F32|
|193|V_CMPX_LT_I32|621|V_MAXIMUMMINIMUM_F32|
|194|V_CMPX_EQ_I32|622|V_MINIMUMMAXIMUM_F16|
|195|V_CMPX_LE_I32|623|V_MAXIMUMMINIMUM_F16|
|196|V_CMPX_GT_I32|624|V_PERMLANE_BCAST_B32|
|197|V_CMPX_NE_I32|625|V_PERMLANE_UP_B32|
|198|V_CMPX_GE_I32|626|V_PERMLANE_DOWN_B32|
|201|V_CMPX_LT_U32|627|V_PERMLANE_XOR_B32|
|202|V_CMPX_EQ_U32|640|V_S_EXP_F32|
|203|V_CMPX_LE_U32|641|V_S_EXP_F16|
|204|V_CMPX_GT_U32|642|V_S_LOG_F32|
|205|V_CMPX_NE_U32|643|V_S_LOG_F16|
|206|V_CMPX_GE_U32|644|V_S_RCP_F32|

<!-- page 192 -->

<!-- page 193 -->

|**Opcode #**|**Name**|**Opcode #**|**Name**|
|---|---|---|---|
|209|V_CMPX_LT_I64|645|V_S_RCP_F16|
|210|V_CMPX_EQ_I64|646|V_S_RSQ_F32|
|211|V_CMPX_LE_I64|647|V_S_RSQ_F16|
|212|V_CMPX_GT_I64|648|V_S_SQRT_F32|
|213|V_CMPX_NE_I64|649|V_S_SQRT_F16|
|214|V_CMPX_GE_I64|656|V_ASHR_PK_I8_I32|
|217|V_CMPX_LT_U64|657|V_ASHR_PK_U8_I32|
|218|V_CMPX_EQ_U64|663|V_CVT_SCALEF32_SR_PK8_FP4_F32|
|219|V_CMPX_LE_U64|664|V_CVT_SCALEF32_SR_PK8_FP8_F32|
|220|V_CMPX_GT_U64|665|V_CVT_SCALEF32_SR_PK8_BF8_F32|
|221|V_CMPX_NE_U64|671|V_CVT_SCALE_PK8_F16_FP4|
|222|V_CMPX_GE_U64|672|V_CVT_SCALE_PK8_BF16_FP4|
|253|V_CMPX_CLASS_F16|673|V_CVT_SCALE_PK8_F32_FP4|
|254|V_CMPX_CLASS_F32|680|V_CVT_SCALE_PK8_F16_FP8|
|255|V_CMPX_CLASS_F64|681|V_CVT_SCALE_PK8_BF16_FP8|
|257|V_CNDMASK_B32|682|V_CVT_SCALE_PK8_F32_FP8|
|258|V_ADD_F64|683|V_CVT_SCALE_PK8_F16_BF8|
|259|V_ADD_F32|684|V_CVT_SCALE_PK8_BF16_BF8|
|260|V_SUB_F32|685|V_CVT_SCALE_PK8_F32_BF8|
|261|V_SUBREV_F32|688|V_CVT_SCALEF32_PK8_FP4_F32|
|262|V_MUL_F64|691|V_CVT_SCALEF32_PK8_FP4_F16|
|263|V_MUL_DX9_ZERO_F32|692|V_CVT_SCALEF32_PK8_FP8_BF16|
|264|V_MUL_F32|693|V_CVT_SCALEF32_PK8_BF8_BF16|
|265|V_MUL_I32_I24|696|V_CVT_SCALEF32_PK8_FP4_BF16|
|266|V_MUL_HI_I32_I24|697|V_CVT_SCALEF32_SR_PK8_FP4_F16|
|267|V_MUL_U32_U24|700|V_CVT_SCALEF32_SR_PK8_FP4_BF16|
|268|V_MUL_HI_U32_U24|703|V_CVT_SCALEF32_SR_PK8_FP8_F16|
|269|V_MIN_NUM_F64|704|V_CVT_SCALEF32_SR_PK8_FP8_BF16|
|270|V_MAX_NUM_F64|705|V_CVT_SCALEF32_SR_PK8_BF8_F16|
|273|V_MIN_I32|706|V_CVT_SCALEF32_SR_PK8_BF8_BF16|
|274|V_MAX_I32|707|V_CVT_SCALEF32_PK8_FP8_F32|
|275|V_MIN_U32|708|V_CVT_SCALEF32_PK8_FP8_F16|
|276|V_MAX_U32|709|V_CVT_SCALEF32_PK8_BF8_F32|
|277|V_MIN_NUM_F32|710|V_CVT_SCALEF32_PK8_BF8_F16|
|278|V_MAX_NUM_F32|711|V_CVT_SCALE_PK16_F16_FP6|
|279|V_FMAC_F64|712|V_CVT_SCALE_PK16_BF16_FP6|
|280|V_LSHLREV_B32|713|V_CVT_SCALE_PK16_F32_FP6|
|281|V_LSHRREV_B32|714|V_CVT_SCALE_PK16_F16_BF6|
|282|V_ASHRREV_I32|715|V_CVT_SCALE_PK16_BF16_BF6|
|283|V_AND_B32|716|V_CVT_SCALE_PK16_F32_BF6|
|284|V_OR_B32|717|V_CVT_SCALEF32_PK16_FP6_F32|
|285|V_XOR_B32|718|V_CVT_SCALEF32_PK16_BF6_F32|
|286|V_XNOR_B32|719|V_CVT_SCALEF32_PK16_FP6_F16|
|287|V_LSHLREV_B64|720|V_CVT_SCALEF32_PK16_BF6_F16|
|293|V_ADD_NC_U32|721|V_CVT_SCALEF32_PK16_FP6_BF16|
|294|V_SUB_NC_U32|722|V_CVT_SCALEF32_PK16_BF6_BF16|
|295|V_SUBREV_NC_U32|723|V_CVT_SCALEF32_SR_PK16_FP6_F32|

|**Opcode #**|**Name**|**Opcode #**|**Name**|
|---|---|---|---|
|296|V_ADD_NC_U64|724|V_CVT_SCALEF32_SR_PK16_BF6_F32|
|297|V_SUB_NC_U64|725|V_CVT_SCALEF32_SR_PK16_FP6_F16|
|298|V_MUL_U64|726|V_CVT_SCALEF32_SR_PK16_BF6_F16|
|299|V_FMAC_F32|727|V_CVT_SCALEF32_SR_PK16_FP6_BF16|
|303|V_CVT_PK_RTZ_F16_F32|728|V_CVT_SCALEF32_SR_PK16_BF6_BF16|
|304|V_MIN_NUM_F16|762|V_MAD_NC_U64_U32|
|305|V_MAX_NUM_F16|763|V_MAD_NC_I64_I32|
|306|V_ADD_F16|771|V_ADD_NC_U16|
|307|V_SUB_F16|772|V_SUB_NC_U16|
|308|V_SUBREV_F16|773|V_MUL_LO_U16|
|309|V_MUL_F16|774|V_CVT_PK_I16_F32|
|310|V_FMAC_F16|775|V_CVT_PK_U16_F32|
|315|V_LDEXP_F16|777|V_MAX_U16|
|384|V_NOP|778|V_MAX_I16|
|385|V_MOV_B32|779|V_MIN_U16|
|386|V_READFIRSTLANE_B32|780|V_MIN_I16|
|387|V_CVT_I32_F64|781|V_ADD_NC_I16|
|388|V_CVT_F64_I32|782|V_SUB_NC_I16|
|389|V_CVT_F32_I32|783|V_PERMLANE16_VAR_B32|
|390|V_CVT_F32_U32|784|V_PERMLANEX16_VAR_B32|
|391|V_CVT_U32_F32|785|V_PACK_B32_F16|
|392|V_CVT_I32_F32|786|V_CVT_PK_NORM_I16_F16|
|394|V_CVT_F16_F32|787|V_CVT_PK_NORM_U16_F16|
|395|V_CVT_F32_F16|788|V_PERMLANE_IDX_GEN_B32|
|396|V_CVT_NEAREST_I32_F32|792|V_MIN_U64|
|397|V_CVT_FLOOR_I32_F32|793|V_MAX_U64|
|398|V_CVT_OFF_F32_I4|794|V_MIN_I64|
|399|V_CVT_F32_F64|795|V_MAX_I64|
|400|V_CVT_F64_F32|796|V_LDEXP_F32|
|401|V_CVT_F32_UBYTE0|797|V_BFM_B32|
|402|V_CVT_F32_UBYTE1|798|V_BCNT_U32_B32|
|403|V_CVT_F32_UBYTE2|799|V_MBCNT_LO_U32_B32|
|404|V_CVT_F32_UBYTE3|800|V_MBCNT_HI_U32_B32|
|405|V_CVT_U32_F64|801|V_CVT_PK_NORM_I16_F32|
|406|V_CVT_F64_U32|802|V_CVT_PK_NORM_U16_F32|
|407|V_TRUNC_F64|803|V_CVT_PK_U16_U32|
|408|V_CEIL_F64|804|V_CVT_PK_I16_I32|
|409|V_RNDNE_F64|805|V_SUB_NC_I32|
|410|V_FLOOR_F64|806|V_ADD_NC_I32|
|411|V_PIPEFLUSH|811|V_LDEXP_F64|
|412|V_MOV_B16|812|V_MUL_LO_U32|
|413|V_MOV_B64|813|V_MUL_HI_U32|
|414|V_TANH_F32|814|V_MUL_HI_I32|
|415|V_TANH_F16|815|V_TRIG_PREOP_F64|
|416|V_FRACT_F32|824|V_LSHLREV_B16|
|417|V_TRUNC_F32|825|V_LSHRREV_B16|
|418|V_CEIL_F32|826|V_ASHRREV_I16|

<!-- page 194 -->

<!-- page 195 -->

|**Opcode #**|**Name**|**Opcode #**|**Name**|
|---|---|---|---|
|419|V_RNDNE_F32|829|V_LSHRREV_B64|
|420|V_FLOOR_F32|830|V_ASHRREV_I64|
|421|V_EXP_F32|833|V_MINIMUM_F64|
|423|V_LOG_F32|834|V_MAXIMUM_F64|
|426|V_RCP_F32|864|V_READLANE_B32|
|427|V_RCP_IFLAG_F32|865|V_WRITELANE_B32|
|430|V_RSQ_F32|866|V_AND_B16|
|431|V_RCP_F64|867|V_OR_B16|
|433|V_RSQ_F64|868|V_XOR_B16|
|435|V_SQRT_F32|869|V_MINIMUM_F32|
|436|V_SQRT_F64|870|V_MAXIMUM_F32|
|437|V_SIN_F32|871|V_MINIMUM_F16|
|438|V_COS_F32|872|V_MAXIMUM_F16|
|439|V_NOT_B32|873|V_CVT_PK_FP8_F32|
|440|V_BFREV_B32|874|V_CVT_PK_BF8_F32|
|441|V_CLZ_I32_U32|875|V_CVT_SR_FP8_F32|
|442|V_CTZ_I32_B32|876|V_CVT_SR_BF8_F32|
|443|V_CLS_I32|877|V_CVT_PK_BF16_F32|
|444|V_FREXP_EXP_I32_F64|878|V_CVT_SR_PK_BF16_F32|
|445|V_FREXP_MANT_F64|879|V_CVT_PK_F16_F32|
|446|V_FRACT_F64|880|V_CVT_SR_PK_F16_F32|
|447|V_FREXP_EXP_I32_F32|882|V_CVT_PK_FP8_F16|
|448|V_FREXP_MANT_F32|883|V_CVT_PK_BF8_F16|
|450|V_MOVRELD_B32|884|V_CVT_SR_FP8_F16|
|451|V_MOVRELS_B32|885|V_CVT_SR_BF8_F16|
|452|V_MOVRELSD_B32|||

### 14.3.5. VOP3SD

![](images/x354.png)

**Description** Vector ALU format with three operands and a scalar result. This encoding is used only for a few opcodes. Can be followed by a 32-bit literal constant or DPP instruction DWORD when the instruction allows it.

This encoding allows specifying a unique scalar destination, and is used only for the opcodes listed below. All other opcodes use VOP3.

_Table 93. VOP3SD Fields_

|**Field Name**|**Bits**|**Format or Description**|
|---|---|---|
|VDST|[7:0]|Destination VGPR|
|SDST|[14:8]|Scalar destination|
|CM|[15]|Clamp result|
|OP|[25:16]|Opcode. see next table.|
|ENCODING|[31:26]|'b110101|

|**Field Name**|**Bits**|**Format or Description**|
|---|---|---|
|SRC0|[40:32]|Source 0. First operand for the instruction.|
||0-105|SGPR0 - SGPR105: Scalar general-purpose registers.|
||106|VCC_LO: VCC[31:0].|
||107|VCC_HI: VCC[63:32].|
||108-123|TTMP0 - TTMP15: Trap handler temporary register.|
||124|NULL|
||125|M0. Misc register 0.|
||126|EXEC_LO: EXEC[31:0].|
||127|EXEC_HI: EXEC[63:32].|
||128|0.|
||129-192|Signed integer 1 to 64.|
||193-208|Signed integer -1 to -16.|
||209-229|Reserved.|
||230|FLAT_SCRATCH_BASE_LO|
||231|FLAT_SCRATCH_BASE_HI|
||232|Reserved.|
||233|DPP8 (only valid as SRC0)|
||234|DPP8FI (only valid as SRC0)|
||235|SHARED_BASE (Memory Aperture definition).|
||236|SHARED_LIMIT (Memory Aperture definition).|
||237|Reserved.|
||238|Reserved.|
||239|Reserved.|
||240|0.5.|
||241|-0.5.|
||242|1.0.|
||243|-1.0.|
||244|2.0.|
||245|-2.0.|
||246|4.0.|
||247|-4.0.|
||248|1/(2*PI).|
||250|DPP16 (only valid as SRC0)|
||253|SCC.|
||254|Reserved.|
||255|Literal constant.|
||256 - 511|VGPR 0 - 255|
|SRC1|[49:41]|Second input operand. Same options as SRC0.|
|SRC2|[58:50]|Third input operand. Same options as SRC0.|
|OMOD|[60:59]|Output Modifier: 0=none, 1=*2, 2=*4, 3=*0.5|
|NEG|[63:61]|Negate input. [61] = src0, [62] = src1, [63] = src2|

<!-- page 196 -->

_Table 94. VOP3SD Opcodes_

|**Opcode #**|**Name**|**Opcode #**|**Name**|
|---|---|---|---|
|288|V_ADD_CO_CI_U32|766|V_MAD_CO_U64_U32|
|289|V_SUB_CO_CI_U32|767|V_MAD_CO_I64_I32|
|290|V_SUBREV_CO_CI_U32|768|V_ADD_CO_U32|
|764|V_DIV_SCALE_F32|769|V_SUB_CO_U32|
|765|V_DIV_SCALE_F64|770|V_SUBREV_CO_U32|

<!-- page 197 -->

### 14.3.6. VOP3P

![](images/x356.png)

**Description** Vector ALU format taking one, two or three pairs of 16 bit inputs and producing two 16-bit outputs (packed into 1 DWORD). WMMA instructions have larger input and output VGPR sets. Can be followed by a 32-bit literal constant or DPP instruction DWORD when the instruction allows it.

_Table 95. VOP3P Fields_

|**Field Name**|**Bits**|**Format or Description**|
|---|---|---|
|VDST|[7:0]|Destination VGPR|
|NEG_HI|[10:8]|Negate sources 0,1,2 of the high 16-bits.|
|OPSEL|[13:11]|Select low or high for low sources 0=[11], 1=[12], 2=[13].|
|OPSEL_HI2|[14]|Bit[2] of OPSEL_HI. Select low or high for high sources 2=[14], 1=[60], 0=[59].|
|CM|[15]|1 = clamp result.|
|OP|[23:16]|Opcode. see next table.|
|ENCODING|[31:24]|'b11001100|

|**Field Name**|**Bits**|**Format or Description**|
|---|---|---|
|SRC0|[40:32]|Source 0. First operand for the instruction.|
||0-105|SGPR0 - SGPR105: Scalar general-purpose registers.|
||106|VCC_LO: VCC[31:0].|
||107|VCC_HI: VCC[63:32].|
||108-123|TTMP0 - TTMP15: Trap handler temporary register.|
||124|NULL|
||125|M0. Misc register 0.|
||126|EXEC_LO: EXEC[31:0].|
||127|EXEC_HI: EXEC[63:32].|
||128|0.|
||129-192|Signed integer 1 to 64.|
||193-208|Signed integer -1 to -16.|
||209-229|Reserved.|
||230|FLAT_SCRATCH_BASE_LO|
||231|FLAT_SCRATCH_BASE_HI|
||232|Reserved.|
||233|DPP8 (only valid as SRC0)|
||234|DPP8FI (only valid as SRC0)|
||235|SHARED_BASE (Memory Aperture definition).|
||236|SHARED_LIMIT (Memory Aperture definition).|
||237|Reserved.|
||238|Reserved.|
||239|Reserved.|
||240|0.5.|
||241|-0.5.|
||242|1.0.|
||243|-1.0.|
||244|2.0.|
||245|-2.0.|
||246|4.0.|
||247|-4.0.|
||248|1/(2*PI).|
||250|DPP16 (only valid as SRC0)|
||253|SCC.|
||254|Reserved.|
||255|Literal constant.|
||256 - 511|VGPR 0 - 255|
|SRC1|[49:41]|Second input operand. Same options as SRC0.|
|SRC2|[58:50]|Third input operand. Same options as SRC0.|
|OPSEL_HI|[60:59]|Bits [1:0] of OPSEL_HI. See OPSEL_HI2.|
|NEG|[63:61]|Negate input for low 16-bits of sources. [61] = src0, [62] = src1, [63] = src2|

<!-- page 198 -->

_Table 96. VOP3P Opcodes_

|**Opcode #**|**Name**|**Opcode #**|**Name**|
|---|---|---|---|
|0|V_PK_MAD_I16|54|V_PK_MINIMUM3_F16|
|1|V_PK_MUL_LO_U16|55|V_PK_MAXIMUM3_F16|
|2|V_PK_ADD_I16|56|V_PK_MIN3_NUM_F16|
|3|V_PK_SUB_I16|57|V_PK_MAX3_NUM_F16|
|4|V_PK_LSHLREV_B16|61|V_FMA_MIX_F32_BF16|
|5|V_PK_LSHRREV_B16|62|V_FMA_MIXLO_BF16|
|6|V_PK_ASHRREV_I16|63|V_FMA_MIXHI_BF16|
|7|V_PK_MAX_I16|93|V_WMMA_F32_16X16X4_F32|

|**Opcode #**|**Name**|**Opcode #**|**Name**|
|---|---|---|---|
|8|V_PK_MIN_I16|96|V_WMMA_F32_16X16X32_F16|
|9|V_PK_MAD_U16|97|V_WMMA_F16_16X16X32_F16|
|10|V_PK_ADD_U16|98|V_WMMA_F32_16X16X32_BF16|
|11|V_PK_SUB_U16|99|V_WMMA_BF16_16X16X32_BF16|
|12|V_PK_MAX_U16|100|V_WMMA_BF16F32_16X16X32_BF16|
|13|V_PK_MIN_U16|101|V_SWMMAC_F32_16X16X64_F16|
|14|V_PK_FMA_F16|102|V_SWMMAC_F32_16X16X64_BF16|
|15|V_PK_ADD_F16|103|V_SWMMAC_F16_16X16X64_F16|
|16|V_PK_MUL_F16|104|V_SWMMAC_BF16_16X16X64_BF16|
|17|V_PK_FMA_BF16|105|V_SWMMAC_BF16F32_16X16X64_BF16|
|20|V_PK_ADD_MAX_I16|106|V_WMMA_F32_16X16X64_FP8_FP8|
|21|V_PK_ADD_MAX_U16|107|V_WMMA_F32_16X16X64_FP8_BF8|
|22|V_DOT4_I32_IU8|108|V_WMMA_F32_16X16X64_BF8_FP8|
|23|V_DOT4_U32_U8|109|V_WMMA_F32_16X16X64_BF8_BF8|
|24|V_DOT8_I32_IU4|110|V_WMMA_F16_16X16X64_FP8_FP8|
|25|V_DOT8_U32_U4|111|V_WMMA_F16_16X16X64_FP8_BF8|
|27|V_PK_MIN_NUM_F16|112|V_WMMA_F16_16X16X64_BF8_FP8|
|28|V_PK_MAX_NUM_F16|113|V_WMMA_F16_16X16X64_BF8_BF8|
|29|V_PK_MINIMUM_F16|114|V_WMMA_I32_16X16X64_IU8|
|30|V_PK_MAXIMUM_F16|115|V_SWMMAC_F32_16X16X128_FP8_FP8|
|31|V_PK_FMA_F32|116|V_SWMMAC_F32_16X16X128_FP8_BF8|
|32|V_FMA_MIX_F32|117|V_SWMMAC_F32_16X16X128_BF8_FP8|
|33|V_FMA_MIXLO_F16|118|V_SWMMAC_F32_16X16X128_BF8_BF8|
|34|V_FMA_MIXHI_F16|119|V_SWMMAC_F16_16X16X128_FP8_FP8|
|35|V_PK_ADD_BF16|120|V_SWMMAC_F16_16X16X128_FP8_BF8|
|40|V_PK_MUL_F32|121|V_SWMMAC_F16_16X16X128_BF8_FP8|
|41|V_PK_ADD_F32|122|V_SWMMAC_F16_16X16X128_BF8_BF8|
|42|V_PK_MUL_BF16|123|V_SWMMAC_I32_16X16X128_IU8|
|43|V_PK_MIN_NUM_BF16|128|V_WMMA_F32_16X16X128_FP8_FP8|
|44|V_PK_MAX_NUM_BF16|129|V_WMMA_F32_16X16X128_FP8_BF8|
|45|V_PK_ADD_MIN_I16|130|V_WMMA_F32_16X16X128_BF8_FP8|
|46|V_PK_ADD_MIN_U16|131|V_WMMA_F32_16X16X128_BF8_BF8|
|47|V_PK_MAX3_I16|132|V_WMMA_F16_16X16X128_FP8_FP8|
|48|V_PK_MAX3_U16|133|V_WMMA_F16_16X16X128_FP8_BF8|
|49|V_PK_MIN3_I16|134|V_WMMA_F16_16X16X128_BF8_FP8|
|50|V_PK_MIN3_U16|135|V_WMMA_F16_16X16X128_BF8_BF8|
|51|V_WMMA_F32_16X16X128_F8F6F4|136|V_WMMA_F32_32X16X128_F4|

<!-- page 199 -->

### 14.3.7. VOP3PX2

![](images/x832.png)

**Description** a 4 DWORD instruction format used only for V_WMMA_SCALE_F32_16X16X128_F8F6F4

<!-- page 200 -->

**and V_WMMA_SCALE16_F32_16X16X128_F8F6F4**

_Table 97. VOP3PX2 Fields for bits [63:0]  (the "load scale" portion)_

|**Field Name**|**Bits**|**Format or Description**|
|---|---|---|
|SCL_NEG_HI|[10:8]|[9:8] = B-matrix scale data format: 0=E8M0, 1=E5M3, 2=E4M3<br>[10] is unused and must be set to zero|
|SCL_OPSEL|[13:11]|[13] = Reuse A-matrix<br>[12] = Reserved. set to zero.<br>[11] = A-matrix scale select|
|SCL_OPSEL_HI[2]|[14]|[14] = Reuse B-matrix; other bits unused and must be set to zero.|
|SCL_CM|[15]|Unused. must be set to zero|
|SCLOP|[19:16]|'b0101 V_WMMA_SCALE_F32_16X16X128_F8F6F4<br>'b1010 V_WMMA_SCALE16_F32_16X16X128_F8F6F4|
|ENCODING|[31:20]|'b11001100_0011|
|SCL_SRC0|[40:32]|First scale input: VGPR, SGPR or inline zero. Ignores "VGPR MSB bits".|
|SCL_SRC1|[49:41]|Second scale input: VGPR, SGPR or inline zero. Ignores "VGPR MSB bits".|
|Constant|[58:50]|Must be set to 0x100|
|SCL_OPSEL_HI[1:0]|[60:59]|[60] = Reserved. set to zero<br>[59] = B-matrix scale select|
|SCL_NEG|[63:61]|[62:61] = A-matrix scale data format: 0=E8M0, 1=E5M3, 2=E4M3<br>[63] is unused and must be set to zero|

Bits not listed above must be set to zero.

_Table 98. VOP3PX2 Fields for bits [127:64]  (the "WMMA" portion)_

|**Field Name**|**Bits**|**Format or Description**|
|---|---|---|
|VDST|[7:0]|Destination VGPR|
|NEG_HI|[10:8]|[10] = Absolute value on C-matrix; [9:8] unused and must be set to zero|
|OPSEL|[13:11]|A-matrix data type|
|OPSEL_HI2|[14]|B-matrix data type, bit[2]|
|CM|[15]|Unused. must be set to zero|
|OP|[23:16]|0x33 V_WMMA_SCALE_F32_16X16X128_F8F6F4<br>0x33 V_WMMA_SCALE16_F32_16X16X128_F8F6F4<br>(these are distinguished by the SCLOP field in the first 64-bits)|
|ENCODING|[31:24]|'b11001100|

|**Field Name**|**Bits**|**Format or Description**|
|---|---|---|
|SRC0|[40:32]|Source 0. First operand for the instruction.|
||0-105|SGPR0 - SGPR105: Scalar general-purpose registers.|
||106|VCC_LO: VCC[31:0].|
||107|VCC_HI: VCC[63:32].|
||108-123|TTMP0 - TTMP15: Trap handler temporary register.|
||124|NULL|
||125|M0. Misc register 0.|
||126|EXEC_LO: EXEC[31:0].|
||127|EXEC_HI: EXEC[63:32].|
||128|0.|
||129-192|Signed integer 1 to 64.|
||193-208|Signed integer -1 to -16.|
||209-229|Reserved.|
||230|FLAT_SCRATCH_BASE_LO|
||231|FLAT_SCRATCH_BASE_HI|
||232|Reserved.|
||233|DPP8 (only valid as SRC0)|
||234|DPP8FI (only valid as SRC0)|
||235|SHARED_BASE (Memory Aperture definition).|
||236|SHARED_LIMIT (Memory Aperture definition).|
||237|Reserved.|
||238|Reserved.|
||239|Reserved.|
||240|0.5.|
||241|-0.5.|
||242|1.0.|
||243|-1.0.|
||244|2.0.|
||245|-2.0.|
||246|4.0.|
||247|-4.0.|
||248|1/(2*PI).|
||250|DPP16 (only valid as SRC0)|
||253|SCC.|
||254|Reserved.|
||255|Literal constant.|
||256 - 511|VGPR 0 - 255|
|SRC1|[49:41]|Second input operand. Same options as SRC0.|
|SRC2|[58:50]|Third input operand. Same options as SRC0.|
|OPSEL_HI|[60:59]|B-matrix data type, bits [1:0]|
|NEG|[63:61]|[63] = Negate on C-matrix; [62:61] unused and must be set to zero|

<!-- page 201 -->

### 14.3.8. VOPD

![](images/x358.png)

**Description** Vector ALU format describing two instructions to be executed in parallel. Can be followed by a 32-bit literal constant, but not a DPP control DWORD.

This instruction format describe two opcodes: X and Y.

<!-- page 202 -->

_Table 99. VOPD Fields_

|**Field Name**|**Bits**|**Format or Description**|
|---|---|---|
|SRCX0|[8:0]|Source 0 for opcode X. First operand for the instruction.|
||0-105|SGPR0 - SGPR105: Scalar general-purpose registers.|
||106|VCC_LO: VCC[31:0].|
||107|VCC_HI: VCC[63:32].|
||108-123|TTMP0 - TTMP15: Trap handler temporary register.|
||124|NULL|
||125|M0. Misc register 0.|
||126|EXEC_LO: EXEC[31:0].|
||127|EXEC_HI: EXEC[63:32].|
||128|0.|
||129-192|Signed integer 1 to 64.|
||193-208|Signed integer -1 to -16.|
||209-229|Reserved.|
||230|FLAT_SCRATCH_BASE_LO|
||231|FLAT_SCRATCH_BASE_HI|
||232|Reserved.|
||233|DPP8 (only valid as SRC0)|
||234|DPP8FI (only valid as SRC0)|
||235|SHARED_BASE (Memory Aperture definition).|
||236|SHARED_LIMIT (Memory Aperture definition).|
||237|Reserved.|
||238|Reserved.|
||239|Reserved.|
||240|0.5.|
||241|-0.5.|
||242|1.0.|
||243|-1.0.|
||244|2.0.|
||245|-2.0.|
||246|4.0.|
||247|-4.0.|
||248|1/(2*PI).|
||250|DPP16 (only valid as SRC0)|
||253|SCC.|
||254|Reserved.|
||255|Literal constant.|
||256 - 511|VGPR 0 - 255|
|VSRCX1|[16:9]|Source VGPR 1 for opcode X.|
|OPY|[21:17]|Opcode Y. see next table.|
|OPX|[25:22]|Opcode X. see next table.|
|ENCODING|[31:26]|'b110010|
|SRCY0|[40:32]|Source 0 for opcode Y. _See SRCX0 for enumerations_|
|VSRCY1|[48:41]|Source VGPR 1 for opcode Y.|
|VDSTY|[55:49]|Instruction Y destination VGPR, excluding LSB. LSB is the opposite of VDSTX[0].|
|VDSTX|[63:56]|Instruction X destination VGPR|

_Table 100. VOPD X-Opcodes_

|||||
|---|---|---|---|
|0|V_DUAL_FMAC_F32|6|V_DUAL_SUBREV_F32|
|1|V_DUAL_FMAAK_F32|7|V_DUAL_MUL_DX9_ZERO_F32|
|2|V_DUAL_FMAMK_F32|8|V_DUAL_MOV_B32|
|3|V_DUAL_MUL_F32|9|V_DUAL_CNDMASK_B32|
|4|V_DUAL_ADD_F32|10|V_DUAL_MAX_NUM_F32|
|5|V_DUAL_SUB_F32|11|V_DUAL_MIN_NUM_F32|

<!-- page 203 -->

_Table 101. VOPD Y-Opcodes_

|||||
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

### 14.3.9. VOPD3

![](images/x360.png)

**Description** Vector ALU format describing two instructions to be executed in parallel. Cannot be followed by a 32-bit literal constant, and cannot use a DPP control DWORD.

This instruction format describe two opcodes: X and Y.

_Table 102. VOPD3 Fields_

<!-- page 204 -->

|**Field Name**|**Bits**|**Format or Description**|
|---|---|---|
|SRCX0|[8:0]|Source 0 for opcode X. First operand for the instruction.|
||0-105|<br>SGPR0 - SGPR105: Scalar general-purpose registers.|
||106|VCC_LO: VCC[31:0].|
||107|VCC_HI: VCC[63:32].|
||108-123|TTMP0 - TTMP15: Trap handler temporary register.|
||124|NULL|
||125|M0. Misc register 0.|
||126|EXEC_LO: EXEC[31:0].<br>|
||127|EXEC_HI: EXEC[63:32].|
||128|0.|
||129-192|Signed integer 1 to 64.|
||193-208|Signed integer -1 to -16.|
||209-229|Reserved.|
||230|FLAT_SCRATCH_BASE_LO|
||231|FLAT_SCRATCH_BASE_HI|
||232|Reserved.|
||233|DPP8 (only valid as SRC0)|
||234|DPP8FI (only valid as SRC0)|
||235|SHARED_BASE (Memory Aperture definition).|
||236|SHARED_LIMIT (Memory Aperture definition).|
||237|Reserved.|
||238|Reserved.|
||239|Reserved.|
||240|0.5.|
||241|-0.5.|
||242|1.0.|
||243|-1.0.|
||244|2.0.|
||245|-2.0.|
||246|4.0.|
||247|-4.0.|
||248|1/(2*PI).|
||250|DPP16 (only valid as SRC0)|
||253|SCC.|
||254|Reserved.|
||255|Literal constant.|
||256 - 511|VGPR 0 - 255|
|OPY|[17:12]|Opcode Y. see next table.|
|OPX|[23:18]|Opcode X. see next table.|
|ENCODING|[31:24]|'b11001111|
|SRCY0|[40:32]|Source 0 for opcode Y. _See SRCX0 for enumerations_|
|NEGX|[43:41]|OPX Neg bits for sources 0, 1 and 2|
|NEGY|[46:44]|OPY Neg bits for sources 0, 1 and 2|
|VSRCX1|[55:48]|Source VGPR 1 for opcode X.|
|VSRCX2|[63:56]|Source VGPR 2 for opcode X.|
|VDSTX|[71:64]|Instruction X destination VGPR|
|VSRCY1|[79:72]|Source VGPR 1 for opcode Y.|
|VSRCY2|[87:80]|Source VGPR 2 for opcode Y.|
|VDSTY|[95:88]|Instruction Y destination VGPR.|

_Table 103. VOPD3 X-Opcodes_

|||||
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

<!-- page 205 -->

_Table 104. VOPD3 Y-Opcodes_

|||||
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

### 14.3.10. DPP16

![](images/x445.png)

**Description** Data Parallel Primitives over 16 lanes. This is an additional DWORD that can follow VOP1, VOP2, VOPC, VOP3 or VOP3P instructions (in place of a literal constant) to control selection of data from other lanes.

_Table 105. DPP16 Fields_

|**Field Name**|**Bits**|**Format or Description**|
|---|---|---|
|SRC0|[39:32]|Real SRC0 operand (VGPR).|
|DPP_CTRL|[48:40]|See next table: "DPP_CTRL Enumeration"|
|FI|[50]|Fetch invalid data: 0 = read zero for any inactive lanes; 1 = read VGPRs even for<br>invalid lanes.|
|BC|[51]|Bounds Control: 0 = do not write when source is out of range, 1 = write.|
|SRC0_NEG|[52]|1 = negate source 0.|
|SRC0_ABS|[53]|1 = Absolute value of source 0.|
|SRC1_NEG|[54]|1 = negate source 1.|
|SRC1_ABS|[55]|1 = Absolute value of source 1.|

|**Field Name**|**Bits**|**Format or Description**|
|---|---|---|
|BANK_MASK|[59:56]|Bank Mask Applies to the VGPR destination write only, does not impact the thread<br>mask when fetching source VGPR data.<br>27==0: lanes[12:15, 28:31, 44:47, 60:63] are disabled<br>26==0: lanes[8:11, 24:27, 40:43, 56:59] are disabled<br>25==0: lanes[4:7, 20:23, 36:39, 52:55] are disabled<br>24==0: lanes[0:3, 16:19, 32:35, 48:51] are disabled<br>Notice: the term "bank" here is not the same as was used for the VGPR bank.|
|ROW_MASK|[63:60]|Row Mask Applies to the VGPR destination write only, does not impact the thread<br>mask when fetching source VGPR data.<br>31==0: lanes[63:48] are disabled (wave 64 only)<br>30==0: lanes[47:32] are disabled (wave 64 only)<br>29==0: lanes[31:16] are disabled<br>28==0: lanes[15:0] are disabled|

<!-- page 206 -->

_Table 106. DPP_CTRL Enumeration_

|**DPP_Cntl**<br>**Enumeration**|**Hex**<br>**Value**|**Function**|**Description**|
|---|---|---|---|
|DPP_QUAD_PE<br>RM*|000-<br>0FF|pix[n].srca = pix[(n&0x3c)+ dpp_cntl[n%4*2+1 :<br>n%4*2]].srca|Permute of four threads.|
|DPP_UNUSED|100|Undefined|Reserved.|
|DPP_ROW_SL*|101-<br>10F|if ((n&0xf) < (16-cntl[3:0])) pix[n].srca = pix[n+<br>cntl[3:0]].srca else use bound_cntl|Row shift left by 1-15 threads.|
|DPP_ROW_SR*|111-<br>11F|if ((n&0xf) >= cntl[3:0]) pix[n].srca = pix[n -<br>cntl[3:0]].srca else use bound_cntl|Row shift right by 1-15 threads.|
|DPP_ROW_RR*|121-<br>12F|if ((n&0xf) >= cntl[3:0]) pix[n].srca = pix[n -<br>cntl[3:0]].srca else pix[n].srca = pix[n + 16 -<br>cntl[3:0]].srca|Row rotate right by 1-15 threads.|
|DPP_ROW_MIR<br>ROR*|140|pix[n].srca = pix[15-(n&f)].srca|Mirror threads within row.|
|DPP_ROW_HA<br>LF_MIRROR*|141|pix[n].srca = pix[7-(n&7)].srca|Mirror threads within row (8 threads).|
|DPP_ROW_SHA<br>RE*|150-<br>15F|lanesel = DPP_CTRL & 0xf;<br>lane[n].src0 = lane[(n & 0x30) + lanesel].src0.|Select one lane within each row and share<br>the result with all lanes in the row.|
|DPP_ROW_XM<br>ASK*|160-<br>16F|lane[n].src0 = lane[(n & 0x30) + ((n & 0xf) ^<br>mask)].src0.|Fetch lane ID is the current lane ID XOR’d<br>with a mask specified by DPP_CTRL[3:0].|

### 14.3.11. DPP8

![](images/x452.png)

**Description** Data Parallel Primitives over 8 lanes. This is a second DWORD that can follow VOP1, VOP2, VOPC, VOP3 or VOP3P instructions (in place of a literal constant) to control selection of data from other lanes.

_Table 107. DPP8 Fields_

|**Field Name**|**Bits**|**Format or Description**|
|---|---|---|
|SRC0|[39:32]|Real SRC0 operand (VGPR).|
|LANE_SEL0|[42:40]|Which lane to read for 1st output lane per 8-lane group|
|LANE_SEL1|[45:43]|Which lane to read for 2nd output lane per 8-lane group|

|**Field Name**|**Bits**|**Format or Description**|
|---|---|---|
|LANE_SEL2|[48:46]|Which lane to read for 3rd output lane per 8-lane group|
|LANE_SEL3|[51:49]|Which lane to read for 4th output lane per 8-lane group|
|LANE_SEL4|[54:52]|Which lane to read for 5th output lane per 8-lane group|
|LANE_SEL5|[57:55]|Which lane to read for 6th output lane per 8-lane group|
|LANE_SEL6|[60:58]|Which lane to read for 7th output lane per 8-lane group|
|LANE_SEL7|[63:61]|Which lane to read for 8th output lane per 8-lane group|

<!-- page 207 -->

<!-- page 208 -->

## 14.4. Data-Share Format

### 14.4.1. VDS

![](images/x684.png)

**Description Local Data Sharing instructions**

_Table 108. DS Fields_

|**Field Name**|**Bits**|**Format or Description**|
|---|---|---|
|OFFSET0|[7:0]|First address offset|
|OFFSET1|[15:8]|Second address offset. For some opcodes this is concatenated with OFFSET0.|
|OP|[25:18]|See Opcode table below.|
|ENCODING|[31:26]|'b110110|
|ADDR|[39:32]|VGPR that supplies the address.|
|DATA0|[47:40]|First data VGPR.|
|DATA1|[55:48]|Second data VGPR.|
|VDST|[63:56]|Destination VGPR when results returned to VGPRs.|

_Table 109. DS Opcodes_

|**Opcode #**|**Name**|**Opcode #**|**Name**|
|---|---|---|---|
|0|DS_ADD_U32|76|DS_MSKOR_B64|
|1|DS_SUB_U32|77|DS_STORE_B64|
|2|DS_RSUB_U32|78|DS_STORE_2ADDR_B64|
|3|DS_INC_U32|79|DS_STORE_2ADDR_STRIDE64_B64|
|4|DS_DEC_U32|80|DS_CMPSTORE_B64|
|5|DS_MIN_I32|82|DS_MIN_NUM_F64|
|6|DS_MAX_I32|83|DS_MAX_NUM_F64|
|7|DS_MIN_U32|84|DS_ADD_F64|
|8|DS_MAX_U32|86|DS_ATOMIC_ASYNC_BARRIER_ARRIVE_B64|
|9|DS_AND_B32|96|DS_ADD_RTN_U64|
|10|DS_OR_B32|97|DS_SUB_RTN_U64|
|11|DS_XOR_B32|98|DS_RSUB_RTN_U64|
|12|DS_MSKOR_B32|99|DS_INC_RTN_U64|
|13|DS_STORE_B32|100|DS_DEC_RTN_U64|
|14|DS_STORE_2ADDR_B32|101|DS_MIN_RTN_I64|
|15|DS_STORE_2ADDR_STRIDE64_B32|102|DS_MAX_RTN_I64|
|16|DS_CMPSTORE_B32|103|DS_MIN_RTN_U64|
|18|DS_MIN_NUM_F32|104|DS_MAX_RTN_U64|
|19|DS_MAX_NUM_F32|105|DS_AND_RTN_B64|
|20|DS_NOP|106|DS_OR_RTN_B64|
|21|DS_ADD_F32|107|DS_XOR_RTN_B64|
|30|DS_STORE_B8|108|DS_MSKOR_RTN_B64|
|31|DS_STORE_B16|109|DS_STOREXCHG_RTN_B64|
|32|DS_ADD_RTN_U32|110|DS_STOREXCHG_2ADDR_RTN_B64|

|**Opcode #**|**Name**|**Opcode #**|**Name**|
|---|---|---|---|
|33|DS_SUB_RTN_U32|111|DS_STOREXCHG_2ADDR_STRIDE64_RTN_B64|
|34|DS_RSUB_RTN_U32|112|DS_CMPSTORE_RTN_B64|
|35|DS_INC_RTN_U32|114|DS_MIN_NUM_RTN_F64|
|36|DS_DEC_RTN_U32|115|DS_MAX_NUM_RTN_F64|
|37|DS_MIN_RTN_I32|116|DS_ADD_RTN_F64|
|38|DS_MAX_RTN_I32|117|DS_ATOMIC_BARRIER_ARRIVE_RTN_B64|
|39|DS_MIN_RTN_U32|118|DS_LOAD_B64|
|40|DS_MAX_RTN_U32|119|DS_LOAD_2ADDR_B64|
|41|DS_AND_RTN_B32|120|DS_LOAD_2ADDR_STRIDE64_B64|
|42|DS_OR_RTN_B32|121|DS_ADD_RTN_F32|
|43|DS_XOR_RTN_B32|126|DS_CONDXCHG32_RTN_B64|
|44|DS_MSKOR_RTN_B32|152|DS_COND_SUB_U32|
|45|DS_STOREXCHG_RTN_B32|153|DS_SUB_CLAMP_U32|
|46|DS_STOREXCHG_2ADDR_RTN_B32|154|DS_PK_ADD_F16|
|47|DS_STOREXCHG_2ADDR_STRIDE64_RTN_B32|155|DS_PK_ADD_BF16|
|48|DS_CMPSTORE_RTN_B32|160|DS_STORE_B8_D16_HI|
|50|DS_MIN_NUM_RTN_F32|161|DS_STORE_B16_D16_HI|
|51|DS_MAX_NUM_RTN_F32|162|DS_LOAD_U8_D16|
|53|DS_SWIZZLE_B32|163|DS_LOAD_U8_D16_HI|
|54|DS_LOAD_B32|164|DS_LOAD_I8_D16|
|55|DS_LOAD_2ADDR_B32|165|DS_LOAD_I8_D16_HI|
|56|DS_LOAD_2ADDR_STRIDE64_B32|166|DS_LOAD_U16_D16|
|57|DS_LOAD_I8|167|DS_LOAD_U16_D16_HI|
|58|DS_LOAD_U8|168|DS_COND_SUB_RTN_U32|
|59|DS_LOAD_I16|169|DS_SUB_CLAMP_RTN_U32|
|60|DS_LOAD_U16|170|DS_PK_ADD_RTN_F16|
|61|DS_CONSUME|171|DS_PK_ADD_RTN_BF16|
|62|DS_APPEND|176|DS_STORE_ADDTID_B32|
|64|DS_ADD_U64|177|DS_LOAD_ADDTID_B32|
|65|DS_SUB_U64|178|DS_PERMUTE_B32|
|66|DS_RSUB_U64|179|DS_BPERMUTE_B32|
|67|DS_INC_U64|205|DS_BPERMUTE_FI_B32|
|68|DS_DEC_U64|222|DS_STORE_B96|
|69|DS_MIN_I64|223|DS_STORE_B128|
|70|DS_MAX_I64|250|DS_LOAD_TR4_B64|
|71|DS_MIN_U64|251|DS_LOAD_TR6_B96|
|72|DS_MAX_U64|252|DS_LOAD_TR16_B128|
|73|DS_AND_B64|253|DS_LOAD_TR8_B64|
|74|DS_OR_B64|254|DS_LOAD_B96|
|75|DS_XOR_B64|255|DS_LOAD_B128|

<!-- page 209 -->

<!-- page 210 -->

## 14.5. Vector Memory Buffer Formats

There are two memory buffer instruction formats:

**VBUFFER**

typed buffer access (data type is defined by the instruction) or untyped (defined by the resource-constant)

### 14.5.1. VBUFFER

![](images/x544.png)

**Description Memory Typed-Buffer Instructions**

_Table 110. VBUFFER Fields_

|**Field Name**|**Bits**|**Format or Description**|
|---|---|---|
|SOFFSET|[6:0]|Address offset from SGPR or NULL, unsigned byte.|
|NV|[7]|Non-Volatile memory access|
|OP|[21:14]|Opcode. See table below.|
|TFE|[22]|Partially resident texture, texture fault enable.|
|ENCODING|[31:26]|'b110001|
|VDATA|[39:32]|Address of VGPR to supply first component of write data or receive first component of<br>read-data.|
|RSRC|[49:41]|SGPR to supply V# (resource constant) in 4 or 8 consecutive SGPRs. Must be multiple of 4 in<br>the range 0-120.|
|SCOPE|[51:50]|Memory Scope|
|TH|[54:52]|Memory Temporal Hint|
|FORMAT|[61:55]|Data Format of data in memory buffer. See Buffer Image format Table|
|OFFEN|[62]|1 = enable offset VGPR, 0 = use zero for address offset|
|IDXEN|[63]|1 = enable index VGPR, 0 = use zero for address index|
|VADDR|[71:64]|Address of VGPR to supply first component of address (offset or index). When both index<br>and offset are used, index is in the first VGPR and offset in the second.|
|IOFFSET|[95:72]|Address offset, signed byte; must be non-negative.|

_Table 111. VBUFFER Opcodes_

|**Opcode #**|**Name**|**Opcode #**|**Name**|
|---|---|---|---|
|16|BUFFER_LOAD_U8|58|BUFFER_ATOMIC_MAX_I32|
|17|BUFFER_LOAD_I8|59|BUFFER_ATOMIC_MAX_U32|
|18|BUFFER_LOAD_U16|60|BUFFER_ATOMIC_AND_B32|
|19|BUFFER_LOAD_I16|61|BUFFER_ATOMIC_OR_B32|
|20|BUFFER_LOAD_B32|62|BUFFER_ATOMIC_XOR_B32|
|21|BUFFER_LOAD_B64|63|BUFFER_ATOMIC_INC_U32|
|22|BUFFER_LOAD_B96|64|BUFFER_ATOMIC_DEC_U32|
|23|BUFFER_LOAD_B128|65|BUFFER_ATOMIC_SWAP_B64|
|24|BUFFER_STORE_B8|66|BUFFER_ATOMIC_CMPSWAP_B64|
|25|BUFFER_STORE_B16|67|BUFFER_ATOMIC_ADD_U64|

|**Opcode #**|**Name**|**Opcode #**|**Name**|
|---|---|---|---|
|26|BUFFER_STORE_B32|68|BUFFER_ATOMIC_SUB_U64|
|27|BUFFER_STORE_B64|69|BUFFER_ATOMIC_MIN_I64|
|28|BUFFER_STORE_B96|70|BUFFER_ATOMIC_MIN_U64|
|29|BUFFER_STORE_B128|71|BUFFER_ATOMIC_MAX_I64|
|30|BUFFER_LOAD_D16_U8|72|BUFFER_ATOMIC_MAX_U64|
|31|BUFFER_LOAD_D16_I8|73|BUFFER_ATOMIC_AND_B64|
|32|BUFFER_LOAD_D16_B16|74|BUFFER_ATOMIC_OR_B64|
|33|BUFFER_LOAD_D16_HI_U8|75|BUFFER_ATOMIC_XOR_B64|
|34|BUFFER_LOAD_D16_HI_I8|76|BUFFER_ATOMIC_INC_U64|
|35|BUFFER_LOAD_D16_HI_B16|77|BUFFER_ATOMIC_DEC_U64|
|36|BUFFER_STORE_D16_HI_B8|80|BUFFER_ATOMIC_COND_SUB_U32|
|37|BUFFER_STORE_D16_HI_B16|81|BUFFER_ATOMIC_MIN_NUM_F32|
|51|BUFFER_ATOMIC_SWAP_B32|82|BUFFER_ATOMIC_MAX_NUM_F32|
|52|BUFFER_ATOMIC_CMPSWAP_B32|85|BUFFER_ATOMIC_ADD_F64|
|53|BUFFER_ATOMIC_ADD_U32|86|BUFFER_ATOMIC_ADD_F32|
|54|BUFFER_ATOMIC_SUB_U32|89|BUFFER_ATOMIC_PK_ADD_F16|
|55|BUFFER_ATOMIC_SUB_CLAMP_U32|90|BUFFER_ATOMIC_PK_ADD_BF16|
|56|BUFFER_ATOMIC_MIN_I32|91|BUFFER_ATOMIC_MIN_NUM_F64|
|57|BUFFER_ATOMIC_MIN_U32|92|BUFFER_ATOMIC_MAX_NUM_F64|

<!-- page 211 -->

<!-- page 212 -->

## 14.6. Vector Memory Image Format

![](images/x870.png)

**Description** Memory Image Instructions - image load, store and atomics

_Table 112. VIMAGE Fields_

|**Field Name**|**Bits**|**Format or Description**|
|---|---|---|
|DIM|[2:0]|Dimensionality of the resource constant. Set to bits [3:1] of the resource type field.|
|R128|[4]|Resource constant size: 1 = 128bit, 0 = 256bit|
|D16|[5]|Data components are 16-bits (instead of the usual 32 bits).|
|A16|[6]|Address components are 16-bits (instead of the usual 32 bits).|
|NV|[7]|Non-Volatile memory access|
|OP|[21:14]|Opcode. See table below.|
|DMASK|[25:22]|Data VGPR enable mask: 1 .. 4 consecutive VGPRs<br>Reads: defines which components are returned:<br>0=red,1=green,2=blue,3=alpha<br>Writes: defines which components are written with data from VGPRs (missing components<br>replicate first component).<br>Enabled components come from consecutive VGPRs.<br>E.G. dmask=1001 : Red is in VGPRn and alpha in VGPRn+1.<br>For D16 writes, DMASK is only used as a word count: each bit represents 16 bits of data to<br>be written starting at the LSB’s of VDATA, then MSBs, then VDATA+1 etc. Bit position is<br>ignored.|
|ENCODING|[31:26]|'b110100|
|VDATA|[39:32]|Address of VGPR to supply first component of write data or receive first component of<br>read-data.|
|RSRC|[49:41]|SGPR to supply T# (resource constant) in 4 or 8 consecutive SGPRs. Must be multiple of 4 in<br>the range 0-120.|
|SCOPE|[51:50]|Memory Scope|
|TH|[54:52]|Memory Temporal Hint|
|TFE|[55]|Partially resident texture, texture fault enable.|
|VADDR4|[63:56]|Address of VGPR to supply fifth component of address.|
|VADDR0|[71:64]|Address of VGPR to supply first component of address.|
|VADDR1|[79:72]|Address of VGPR to supply second component of address.|
|VADDR2|[87:80]|Address of VGPR to supply third component of address.|
|VADDR3|[95:88]|Address of VGPR to supply fourth component of address.|

_Table 113. VIMAGE Opcodes_

|**Opcode #**|**Name**|**Opcode #**|**Name**|
|---|---|---|---|
|196|TENSOR_LOAD_TO_LDS|197|TENSOR_STORE_FROM_LDS|

<!-- page 213 -->

## 14.7. Flat, Global and Scratch Formats

_Flat memory instructions come in three versions:_

**FLAT**

memory address (per work-item) may be in global memory, scratch (private) memory or shared memory (LDS)

**GLOBAL**

same as FLAT, but assumes all memory addresses are global memory.

**SCRATCH**

same as FLAT, but assumes all memory addresses are scratch (private) memory.

![](images/x583.png)

![](images/x585.png)

![](images/x587.png)

**Description** FLAT Memory Access

_Table 114. FLAT, GLOBAL and SCRATCH Fields_

|**Field Name**|**Bits**|**Format or Description**|
|---|---|---|
|SADDR|[6:0]|SGPR that provides an address or offset (signed). Set this field to NULL to disable use.<br>Meaning of this field is different for Scratch and Global:<br>FLAT: NULL=Normal addressing; non-NULL=GVS addressing.<br>Scratch: use an SGPR for the address instead of a VGPR<br>Global: use the SGPR to provide a base address and the VGPR provides a 32-bit byte offset.|
|NV|[7]|Non-Volatile memory access|
|OP|[20:13]|Opcode. See tables below for FLAT, SCRATCH and GLOBAL opcodes.|
|ENCODING|[31:24]|Flat='b11101100, Global='b11101110, Scratch='b11101101|
|VDST|[39:32]|Destination VGPR for data returned from memory to VGPRs.|
|SCALE_OFFSET|[48]|Scale the address-offset GPR by the data size, or not.|
|SVE|[49]|Scratch VGPR Enable. 1 = scratch address includes a VGPR to provide an offset; 0 = no<br>VGPR used.|
|SCOPE|[51:50]|Memory Scope|
|TH|[54:52]|Memory Temporal Hint|
|VSRC|[62:55]|Source VGPR for data sent from VGPRs to memory.|
|VADDR|[71:64]|VGPR that holds address or offset. For 64-bit addresses, ADDR has the LSBs and ADDR+1<br>has the MSBs. For offset a single VGPR has a 32 bit signed offset.<br>For FLAT_*: specifies an address.<br>For GLOBAL_* and SCRATCH_* when SADDR is NULL or 0x7f: specifies an address.<br>For GLOBAL_* and SCRATCH_* when SADDR is not NULL or 0x7f: specifies an offset.|

|**Field Name**|**Bits**|**Format or Description**|
|---|---|---|
|IOFFSET|[95:72]|Address offset, signed byte.|

<!-- page 214 -->

### 14.7.1. VFLAT

_Table 115. VFLAT Opcodes_

|**Opcode #**|**Name**|**Opcode #**|**Name**|
|---|---|---|---|
|16|FLAT_LOAD_U8|60|FLAT_ATOMIC_AND_B32|
|17|FLAT_LOAD_I8|61|FLAT_ATOMIC_OR_B32|
|18|FLAT_LOAD_U16|62|FLAT_ATOMIC_XOR_B32|
|19|FLAT_LOAD_I16|63|FLAT_ATOMIC_INC_U32|
|20|FLAT_LOAD_B32|64|FLAT_ATOMIC_DEC_U32|
|21|FLAT_LOAD_B64|65|FLAT_ATOMIC_SWAP_B64|
|22|FLAT_LOAD_B96|66|FLAT_ATOMIC_CMPSWAP_B64|
|23|FLAT_LOAD_B128|67|FLAT_ATOMIC_ADD_U64|
|24|FLAT_STORE_B8|68|FLAT_ATOMIC_SUB_U64|
|25|FLAT_STORE_B16|69|FLAT_ATOMIC_MIN_I64|
|26|FLAT_STORE_B32|70|FLAT_ATOMIC_MIN_U64|
|27|FLAT_STORE_B64|71|FLAT_ATOMIC_MAX_I64|
|28|FLAT_STORE_B96|72|FLAT_ATOMIC_MAX_U64|
|29|FLAT_STORE_B128|73|FLAT_ATOMIC_AND_B64|
|30|FLAT_LOAD_D16_U8|74|FLAT_ATOMIC_OR_B64|
|31|FLAT_LOAD_D16_I8|75|FLAT_ATOMIC_XOR_B64|
|32|FLAT_LOAD_D16_B16|76|FLAT_ATOMIC_INC_U64|
|33|FLAT_LOAD_D16_HI_U8|77|FLAT_ATOMIC_DEC_U64|
|34|FLAT_LOAD_D16_HI_I8|80|FLAT_ATOMIC_COND_SUB_U32|
|35|FLAT_LOAD_D16_HI_B16|81|FLAT_ATOMIC_MIN_NUM_F32|
|36|FLAT_STORE_D16_HI_B8|82|FLAT_ATOMIC_MAX_NUM_F32|
|37|FLAT_STORE_D16_HI_B16|85|FLAT_ATOMIC_ADD_F64|
|51|FLAT_ATOMIC_SWAP_B32|86|FLAT_ATOMIC_ADD_F32|
|52|FLAT_ATOMIC_CMPSWAP_B32|89|FLAT_ATOMIC_PK_ADD_F16|
|53|FLAT_ATOMIC_ADD_U32|90|FLAT_ATOMIC_PK_ADD_BF16|
|54|FLAT_ATOMIC_SUB_U32|91|FLAT_ATOMIC_MIN_NUM_F64|
|55|FLAT_ATOMIC_SUB_CLAMP_U32|92|FLAT_ATOMIC_MAX_NUM_F64|
|56|FLAT_ATOMIC_MIN_I32|93|FLAT_PREFETCH_B8|
|57|FLAT_ATOMIC_MIN_U32|112|FLAT_LOAD_MONITOR_B32|
|58|FLAT_ATOMIC_MAX_I32|113|FLAT_LOAD_MONITOR_B64|
|59|FLAT_ATOMIC_MAX_U32|114|FLAT_LOAD_MONITOR_B128|

### 14.7.2. VGLOBAL

_Table 116. VGLOBAL Opcodes_

|**Opcode #**|**Name**|**Opcode #**|**Name**|
|---|---|---|---|
|16|GLOBAL_LOAD_U8|70|GLOBAL_ATOMIC_MIN_U64|
|17|GLOBAL_LOAD_I8|71|GLOBAL_ATOMIC_MAX_I64|
|18|GLOBAL_LOAD_U16|72|GLOBAL_ATOMIC_MAX_U64|

|**Opcode #**|**Name**|**Opcode #**|**Name**|
|---|---|---|---|
|19|GLOBAL_LOAD_I16|73|GLOBAL_ATOMIC_AND_B64|
|20|GLOBAL_LOAD_B32|74|GLOBAL_ATOMIC_OR_B64|
|21|GLOBAL_LOAD_B64|75|GLOBAL_ATOMIC_XOR_B64|
|22|GLOBAL_LOAD_B96|76|GLOBAL_ATOMIC_INC_U64|
|23|GLOBAL_LOAD_B128|77|GLOBAL_ATOMIC_DEC_U64|
|24|GLOBAL_STORE_B8|79|GLOBAL_WBINV|
|25|GLOBAL_STORE_B16|80|GLOBAL_ATOMIC_COND_SUB_U32|
|26|GLOBAL_STORE_B32|81|GLOBAL_ATOMIC_MIN_NUM_F32|
|27|GLOBAL_STORE_B64|82|GLOBAL_ATOMIC_MAX_NUM_F32|
|28|GLOBAL_STORE_B96|83|GLOBAL_LOAD_BLOCK|
|29|GLOBAL_STORE_B128|84|GLOBAL_STORE_BLOCK|
|30|GLOBAL_LOAD_D16_U8|85|GLOBAL_ATOMIC_ADD_F64|
|31|GLOBAL_LOAD_D16_I8|86|GLOBAL_ATOMIC_ADD_F32|
|32|GLOBAL_LOAD_D16_B16|87|GLOBAL_LOAD_TR16_B128|
|33|GLOBAL_LOAD_D16_HI_U8|88|GLOBAL_LOAD_TR8_B64|
|34|GLOBAL_LOAD_D16_HI_I8|89|GLOBAL_ATOMIC_PK_ADD_F16|
|35|GLOBAL_LOAD_D16_HI_B16|90|GLOBAL_ATOMIC_PK_ADD_BF16|
|36|GLOBAL_STORE_D16_HI_B8|91|GLOBAL_ATOMIC_MIN_NUM_F64|
|37|GLOBAL_STORE_D16_HI_B16|92|GLOBAL_ATOMIC_MAX_NUM_F64|
|40|GLOBAL_LOAD_ADDTID_B32|93|GLOBAL_PREFETCH_B8|
|41|GLOBAL_STORE_ADDTID_B32|95|GLOBAL_LOAD_ASYNC_TO_LDS_B8|
|43|GLOBAL_INV|96|GLOBAL_LOAD_ASYNC_TO_LDS_B32|
|44|GLOBAL_WB|97|GLOBAL_LOAD_ASYNC_TO_LDS_B64|
|51|GLOBAL_ATOMIC_SWAP_B32|98|GLOBAL_LOAD_ASYNC_TO_LDS_B128|
|52|GLOBAL_ATOMIC_CMPSWAP_B32|99|GLOBAL_STORE_ASYNC_FROM_LDS_B8|
|53|GLOBAL_ATOMIC_ADD_U32|100|GLOBAL_STORE_ASYNC_FROM_LDS_B32|
|54|GLOBAL_ATOMIC_SUB_U32|101|GLOBAL_STORE_ASYNC_FROM_LDS_B64|
|55|GLOBAL_ATOMIC_SUB_CLAMP_U32|102|GLOBAL_STORE_ASYNC_FROM_LDS_B128|
|56|GLOBAL_ATOMIC_MIN_I32|103|CLUSTER_LOAD_B32|
|57|GLOBAL_ATOMIC_MIN_U32|104|CLUSTER_LOAD_B64|
|58|GLOBAL_ATOMIC_MAX_I32|105|CLUSTER_LOAD_B128|
|59|GLOBAL_ATOMIC_MAX_U32|106|CLUSTER_LOAD_ASYNC_TO_LDS_B8|
|60|GLOBAL_ATOMIC_AND_B32|107|CLUSTER_LOAD_ASYNC_TO_LDS_B32|
|61|GLOBAL_ATOMIC_OR_B32|108|CLUSTER_LOAD_ASYNC_TO_LDS_B64|
|62|GLOBAL_ATOMIC_XOR_B32|109|CLUSTER_LOAD_ASYNC_TO_LDS_B128|
|63|GLOBAL_ATOMIC_INC_U32|110|Reserved|
|64|GLOBAL_ATOMIC_DEC_U32|111|Reserved|
|65|GLOBAL_ATOMIC_SWAP_B64|112|GLOBAL_LOAD_MONITOR_B32|
|66|GLOBAL_ATOMIC_CMPSWAP_B64|113|GLOBAL_LOAD_MONITOR_B64|
|67|GLOBAL_ATOMIC_ADD_U64|114|GLOBAL_LOAD_MONITOR_B128|
|68|GLOBAL_ATOMIC_SUB_U64|115|GLOBAL_LOAD_TR4_B64|
|69|GLOBAL_ATOMIC_MIN_I64|116|GLOBAL_LOAD_TR6_B96|

<!-- page 215 -->

### 14.7.3. VSCRATCH

_Table 117. VSCRATCH Opcodes_

<!-- page 216 -->

|**Opcode #**|**Name**|**Opcode #**|**Name**|
|---|---|---|---|
|16|SCRATCH_LOAD_U8|28|SCRATCH_STORE_B96|
|17|SCRATCH_LOAD_I8|29|SCRATCH_STORE_B128|
|18|SCRATCH_LOAD_U16|30|SCRATCH_LOAD_D16_U8|
|19|SCRATCH_LOAD_I16|31|SCRATCH_LOAD_D16_I8|
|20|SCRATCH_LOAD_B32|32|SCRATCH_LOAD_D16_B16|
|21|SCRATCH_LOAD_B64|33|SCRATCH_LOAD_D16_HI_U8|
|22|SCRATCH_LOAD_B96|34|SCRATCH_LOAD_D16_HI_I8|
|23|SCRATCH_LOAD_B128|35|SCRATCH_LOAD_D16_HI_B16|
|24|SCRATCH_STORE_B8|36|SCRATCH_STORE_D16_HI_B8|
|25|SCRATCH_STORE_B16|37|SCRATCH_STORE_D16_HI_B16|
|26|SCRATCH_STORE_B32|83|SCRATCH_LOAD_BLOCK|
|27|SCRATCH_STORE_B64|84|SCRATCH_STORE_BLOCK|
