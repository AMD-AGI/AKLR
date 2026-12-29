<!-- page 168 -->

# Chapter 13. Error Correction Codes (ECC)

Error Correction Codes (ECC) are a method to protect memories from errors and in products in which this is present, is part of the overall Error Detection and Correction (EDC) strategy. CDNA5 has ECC protection on: SGPRs, VGPRs, LDS, and cache data.

Devices with ECC have slightly different behavior for memory and ALU instructions as described below.

Poison data can be propagated through memories and caches, but when a wave consumes (uses) poison data, the wave detects the error, halts and informs the host of the error. _This is referred to as a "fatal_halt" wave state, and the wave also reports POISON_ERR._ If a data bit in an internal SRAM spontaneously becomes corrupted (e.g. alpha particle strike), this can also be detected and is a system fatal event, requiring the device to be reset to recover.

## 13.1. Shader Programming and Behavior with ECC

When ECC is present on a device, shaders must be compiled differently to accommodate small changes in data handling that ECC cause. The difference is that when ECC is present, VGPRs can write only full DWORDs.

Additional wave state:

- STATUS . FATAL_HALT is set by a wave consuming poison data

- STATE_PRIV . POISON_ERR is set by a wave consuming poison data. Halts the wave.

If a wave is halted (normal halt, not fatal halt), and it receives a poison-consumption indication, the wave may un-halt in order to send report poison-error (as a message).

### 13.1.1. VALU

- VALU: the VALU allows instructions to write less than 32 bits into a VGPR, but this operation may be slower (half rate). The VALU converts these into read-modify-write operations to preserve the non-written VGPR bits.

### 13.1.2. VMEM Loads

- VMEM: memory loads that return less than 32 bits to a VGPR write the entire VGPR, with the portion of the VGPR that did not receive data from memory receiving the value "zero".

### 13.1.3. Buffer Load/Store

**For chips with ECC present, all memory-load instructions store the full 32 bits into VGPRs.**

ECC present:

- All loads write full 32-bit VGPRs, writing the undefined bits with zero.

- 8-bit or 16-bit loads from global memory write the full 32-bits writing zeros into the other bits.

<!-- page 169 -->

### 13.1.4. LDS

**ECC/EDC** : when ECC exists, 16-bit indexed stores and atomics function normally and preserve the other 16 bits of data without running slower. 8-bit or 16-bit loads from global memory to LDS however store zero to the other bits, writing a full 32-bits.

### 13.1.5. Flat / Global / Scratch

In chips with ECC present, "D16" and "D16_HI" loads write the full 32-bits of the VGPR, filling in the unused portion with zero.

### 13.1.6. Performance

When ECC is present, the VALU runs at half rate for instructions that write 16-bits or less. This is because in order to preserve the other bits in the VGPR, the hardware needs to perform a read-modify-write of the VGPR which it does by inserting a V_MOV_PRSV_B32 instruction before the 8/16-bit operation.
