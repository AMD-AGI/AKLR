<!-- page 287 -->

## 15.5. SOPP Instructions

![](images/x231.png)

#### S_NOP

Opcode: 0

Do nothing. Delay issue of next instruction by a small, fixed amount.

Insert 0..127 wait states based on SIMM16[6:0]. 0x0 means the next instruction can issue on the next clock, 0xf means the next instruction can issue 16 clocks later.

**Expression**

```
for i in 0U : SIMM16.u16[6 : 0].u32 do
    nop()
endfor
```

**Notes**

This instruction may be used to introduce wait states to resolve hazards; see the shader programming guide for details. Compare with S_SLEEP.

Examples:

```
s_nop 0     // Wait 1 cycle.
s_nop 0xf   // Wait 16 cycles.
```

#### S_SETHALT

Opcode: 2

Set or clear the HALT or FATAL_HALT status bits.

The particular status bit is chosen by halt type control as indicated in SIMM16[2]; 0 = HALT bit select; 1 = FATAL_HALT bit select.

When halt type control is set to 0 (HALT bit select): Set HALT bit to value of SIMM16[0]; 1 = halt, 0 = clear HALT bit. The halt flag is ignored while PRIV == 1 (inside trap handlers) but the shader halts after the handler returns if HALT is still set at that time.

When halt type control is set to 1 (FATAL HALT bit select): Set FATAL_HALT bit to value of SIMM16[0]; 1 = fatal_halt, 0 = clear FATAL_HALT bit. Setting the fatal_halt flag halts the shader in or outside of the trap handlers.

#### S_SLEEP

Opcode: 3

<!-- page 288 -->

Cause a wave to sleep for up to ~8000 clocks, or to sleep until an external event wakes the wave up.

SIMM16[6:0] determines the sleep duration. The wave sleeps for (64*(SIMM16[6:0]-1) … 64*SIMM16[6:0]) clocks. The exact amount of delay is approximate. Compare with S_NOP. When SIMM16[6:0] is zero then no sleep occurs.

"Sleep Forever" mode may also be enabled to cause a wave to sleep until an external event wakes it up.

The SIMM16 argument is encoded as follows:

**DURATION**

DURATION = SIMM16[6:0]

Determines the sleep duration. The wave sleeps for (64*(SIMM16[6:0]-1) .. 64*SIMM16[6:0]) clocks. The exact amount of delay is approximate. Compare with S_NOP. When set to zero, no sleep occurs.

**SLEEP_FOREVER**

SLEEP_FOREVER = SIMM16[15]

If set to 1, enables "sleep forever" mode. The wave sleeps until woken up by one of the following:

- S_WAKEUP

- S_WAKEUP_BARRIER

- An exception

- Host trap

- Other trap events

- Wave KILL

See also S_SLEEP_VAR.

**Notes**

Examples:

```
s_sleep { duration: 0 }   // Wait for 0 clocks.
s_sleep { duration: 1 }   // Wait for 1-64 clocks.
s_sleep { duration: 2 }   // Wait for 65-128 clocks.
s_sleep { sleep_forever: 1 }    // Wait until an event occurs.
```

#### S_MONITOR_SLEEP

Opcode: 4

Cause a wave to sleep for up to ~8000 clocks, or to sleep until an external event wakes the wave up, or until the wave's MWAIT bit is cleared to zero.

The SIMM16 argument is encoded as follows:

**DURATION**

DURATION = SIMM16[6:0]

<!-- page 289 -->

Determines the sleep duration. The wave sleeps for (64*(SIMM16[6:0]-1) .. 64*SIMM16[6:0]) clocks. The exact amount of delay is approximate. Compare with S_NOP. When set to zero, no sleep occurs.

**SLEEP_FOREVER**

SLEEP_FOREVER = SIMM16[15]

If set to 1, enables "sleep forever" mode. The wave sleeps until woken up by one of the following:

- S_WAKEUP

- S_WAKEUP_BARRIER

- An exception

- Host trap

- Other trap events

- Wave KILL

In architectures without monitor hardware, this instruction is converted to S_NOP(1). No sleep is performed.

**Notes**

This instruction is a NOP on architectures that do not support hardware monitors.

#### S_CLAUSE

Opcode: 5

Mark the beginning of a clause.

The next instruction determines the clause type, which may be one of the following types.

- Image Load

- Image Store

- Image Atomic

- Buffer/Global/Scratch Load

- Buffer/Global/Scratch Store

- Buffer/Global/Scratch Atomic

- Flat Load

- Flat Store

- Flat Atomic

- LDS (loads, stores, atomics may be in same clause)

- Scalar Memory

- Vector ALU

- Image BVH

Once the clause type is determined, any instruction encountered within the clause that is not of the same type (and not an internal instruction described below) is illegal and may lead to undefined behaviour. Attempting to issue S_CLAUSE while inside a clause is also illegal.

Instructions that are processed internally do not interrupt the clause. The following instructions are internal:

- S_NOP,

<!-- page 290 -->

- S_WAIT_*CNT,

- S_DELAY_ALU.

Halting or killing a wave breaks the clause. VALU exceptions and other traps that cause the shader to enter its trap handler breaks the clause. The single-step debug mode breaks the clause.

The clause length must be between 2 and 63 instructions, inclusive. Clause breaks may be from 1 to 15, or may be disabled entirely. Clause length and breaks are encoded in the SIMM16 argument as follows:

**LENGTH**

LENGTH = SIMM16[5:0]

This field is set to the logical number of instructions in the clause, minus 1 (e.g. if a clause has 4 instructions, program this field to **3** ). The minimum number of instructions required for a clause is 2 and the maximum number of instructions is 63, therefore this field must be programmed in the range [1, 62] inclusive.

**BREAK_SPAN**

BREAK_SPAN = SIMM16[11:8]

This field is set to the number of instructions to issue before each clause break. If set to zero then there are no clause breaks. If set to nonzero value then the maximum number of instructions between clause breaks is 15.

The following instruction types cannot appear in a clause. If they appear within a clause then ILLEGAL trap is asserted.

- Instructions of a different type than the clause type, as determined by the first instruction in the clause

- S_CLAUSE

- S_ENDPGM

- SALU

- Branch

- Message

- S_SLEEP

- S_SLEEP_VAR

- S_MONITOR_SLEEP

- S_SETHALT

- S_BARRIER_WAIT

- VDSDIR

- Export

To schedule an S_WAIT_* or S_DELAY_ALU instruction for the first instruction in the clause, the waitcnt/delay instruction must appear _before_ the S_CLAUSE instruction so that S_CLAUSE can accurately determine the clause type.

S_DELAY_ALU is orthogonal to S_CLAUSE; ALU clauses should be structured to avoid any stalling.

#### S_SET_VGPR_MSB

Opcode: 6

<!-- page 291 -->

Set the MSBs of the logical VGPR address for subsequent vector instructions that use VGPRs. The operand is an immediate value that sets the MSBs as follows:

**SRC0_MSB**

SRC0_MSB = SIMM16[1:0]

MSBs of logical VGPR address for src0 operands.

**SRC1_MSB**

SRC1_MSB = SIMM16[3:2]

MSBs of logical VGPR address for src1 operands.

**SRC2_MSB**

SRC2_MSB = SIMM16[5:4]

MSBs of logical VGPR address for src2 operands.

**DST_MSB**

DST_MSB = SIMM16[7:6]

MSBs of logical VGPR address for dst operands.

The MSBs only applies to operands that are VGPRs. They are ignored for SGPR, inline constant and other operand types.

There are two MSB bits per operand type. For architectures that only allow 512 VGPR allocation, MSB[0] sets logical address bit 8 and setting MSB[1] causes VGPR references to be treated as out of bounds. For architectures that support 1024 VGPR allocation MSB[1:0] sets logical address bits 9:8.

These VGPR MSBs remain in effect until the next S_SET_VGPR_MSB instruction or modification of the MODE hardware register. The current settings can be accessed or modified in the MODE hardware register. Setting these bits directly with S_SETREG_B32 MODE, … is slower than S_SET_VGPR_MSB.

The mapping of MSB bits to operands depends on the instruction encoding:

|Encoding|vdstMsbs|vsrc0Msbs|vsrc1Msbs|vsrc2Msbs|Notes|
|---|---|---|---|---|---|
|VOP1|VDST|SRC0|-|-||
|VOP2|VDST|SRC0|VSRC1|-||
|VOPC|-|SRC0|VSRC1|||
|VOP3, VOP3P|VDST|SRC0|SRC1|SRC2||
|VOPD, VOPD3|VDST{X,Y}|SRC0{X,Y}|VSRC1{X,Y}|VSRC2{X,Y}||
|VINTERP|VDST|SRC0|SRC1|SRC2||
|VDSDIR|VDST|-|-|-||
|VDS|VDST|ADDR|DATA0|DATA1||
|VFLAT, VGLOBAL,<br>VSCRATCH|VDST|ADDR|VSRC|-||
|VBUFFER|VDATA|VADDR|-|-||
|VIMAGE|VDATA|VADDR0|VADDR1|VADDR2|VADDR3-4 require<br>MSB=0|
|VSAMPLE|VDATA|VADDR0|VADDR1|VADDR2|VADDR3 requires<br>MSB=0|
|VEXPORT|-|-|-|-|Ignores MSB|

<!-- page 292 -->

There are several unusual cases to consider with this mode:

- V_MOVREL is affected by the MSB settings.

#### S_DELAY_ALU

Opcode: 7

Insert delay between dependent SALU/VALU instructions.

The SIMM16 argument is encoded as:

**INSTID0**

INSTID0 = SIMM16[3:0]

Hazard to delay for with the _next_ VALU instruction.

**INSTSKIP**

INSTSKIP = SIMM16[6:4]

Identify the VALU instruction that the second delay condition applies to.

**INSTID1**

INSTID1 = SIMM16[10:7]

Hazard to delay for with the VALU instruction identified by INSTSKIP.

Legal values for the InstID0 and InstID1 fields are:

**INSTID_NO_DEP**

INSTID_NO_DEP = 0x0

No dependency on any prior instruction.

**INSTID_VALU_DEP_1**

INSTID_VALU_DEP_1 = 0x1

Dependent on previous VALU instruction, 1 instruction back.

**INSTID_VALU_DEP_2**

INSTID_VALU_DEP_2 = 0x2

Dependent on previous VALU instruction, 2 instructions back.

**INSTID_VALU_DEP_3**

INSTID_VALU_DEP_3 = 0x3

Dependent on previous VALU instruction, 3 instructions back.

<!-- page 293 -->

**INSTID_VALU_DEP_4**

INSTID_VALU_DEP_4 = 0x4

Dependent on previous VALU instruction, 4 instructions back.

**INSTID_TRANS32_DEP_1**

INSTID_TRANS32_DEP_1 = 0x5

Dependent on previous TRANS32 instruction, 1 instruction back.

**INSTID_TRANS32_DEP_2**

INSTID_TRANS32_DEP_2 = 0x6

Dependent on previous TRANS32 instruction, 2 instructions back.

**INSTID_TRANS32_DEP_3**

INSTID_TRANS32_DEP_3 = 0x7

Dependent on previous TRANS32 instruction, 3 instructions back.

**INSTID_FMA_ACCUM_CYCLE_1**

INSTID_FMA_ACCUM_CYCLE_1 = 0x8

Single cycle penalty for FMA accumulation (reserved).

**INSTID_SALU_CYCLE_1**

INSTID_SALU_CYCLE_1 = 0x9

1 cycle penalty for a prior SALU instruction.

**INSTID_SALU_CYCLE_2**

INSTID_SALU_CYCLE_2 = 0xa

2 cycle penalty for a prior SALU instruction.

**INSTID_SALU_CYCLE_3**

INSTID_SALU_CYCLE_3 = 0xb

3 cycle penalty for a prior SALU instruction.

Legal values for the InstSkip field are:

**INSTSKIP_SAME**

INSTSKIP_SAME = 0x0

Apply second dependency to same instruction (2 dependencies on one instruction).

**INSTSKIP_NEXT**

INSTSKIP_NEXT = 0x1

Apply second dependency to next instruction (no skip).

<!-- page 294 -->

**INSTSKIP_SKIP_1**

INSTSKIP_SKIP_1 = 0x2

Skip 1 instruction then apply dependency.

**INSTSKIP_SKIP_2**

INSTSKIP_SKIP_2 = 0x3

Skip 2 instructions then apply dependency.

**INSTSKIP_SKIP_3**

INSTSKIP_SKIP_3 = 0x4

Skip 3 instructions then apply dependency.

**INSTSKIP_SKIP_4**

INSTSKIP_SKIP_4 = 0x5

Skip 4 instructions then apply dependency.

This instruction describes dependencies for two instructions, directing the hardware to insert delay if the dependent instruction was issued too recently to forward data to the second.

S_DELAY_ALU instructions record the required delay with respect to a previous VALU instruction and indicate data dependencies that benefit from having extra idle cycles inserted between them. These instructions are optional: without them the program still functions correctly but performance may suffer when multiple waves are in flight; IB may issue dependent instructions that stall in the ALU, preventing those cycles from being utilized by other wavefronts.

If enough independent instructions are between dependent ones then no delay is necessary and this instruction may be omitted. For wave64 the compiler may not know the status of the EXEC mask and hence does not know if instructions require 1 or 2 passes to issue. S_DELAY_ALU encodes the type of dependency so that hardware may apply the correct delay depending on the number of active passes.

S_DELAY_ALU may execute in zero cycles.

To reduce instruction stream overhead the S_DELAY_ALU instructions packs two delay values into one instruction, with a "skip" indicator so the two delayed instructions don't need to be back-to-back.

S_DELAY_ALU is illegal inside of a clause created by S_CLAUSE.

Example:

```
v_mov_b32 v3, v0
v_lshlrev_b32   v30, 1, v31
v_lshlrev_b32   v24, 1, v25
s_delay_alu { instid0: INSTID_VALU_DEP_3, instskip: INSTSKIP_SKIP_1, instid1: INSTID_VALU_DEP_1 }
    // 1 cycle delay here
v_add_f32  v0, v1, v3
v_sub_f32  v11, v9, v9
    // 2 cycles delay here
```

<!-- page 295 -->

```
v_mul_f32  v10, v13, v11
```

#### S_WAIT_IDLE

Opcode: 10

Wait for all activity in the wave to be complete (all dependency and memory counters at zero).

#### S_TRAP

Opcode: 16

Enter the trap handler.

This instruction may be generated internally as well in response to a host trap (TrapID = 0) or an exception. TrapID 0 is reserved for hardware use and should not be used in a shader-generated trap.

**Expression**

```
TrapID = SIMM16.u16[3 : 0].u8;
"Wait for all instructions to complete";
// PC passed into trap handler points to S_TRAP itself,
// *not* to the next instruction.
{ TTMP[1], TTMP[0] } = { TrapID[3 : 0], 12'0, PC[47 : 0] };
PC = TBA.i64;
// trap base address
WAVE_STATUS.PRIV = 1'1U
```

#### S_ROUND_MODE

Opcode: 17

Set floating point round mode using an immediate constant.

Avoids wait state penalty that would be imposed by S_SETREG.

#### S_DENORM_MODE

Opcode: 18

Set floating point denormal mode using an immediate constant.

Avoids wait state penalty that would be imposed by S_SETREG.

#### S_BARRIER_WAIT

Opcode: 20

Wait for a barrier to complete. The SIMM16 argument specifies which barrier to wait on.

**Expression**

<!-- page 296 -->

```
if ((WAVE.namedBarId.i32 == 0) && (SIMM16.i32 >= 0)) then
    s_nop(16'0U)
else
    // barrierBit 0: named
    // barrierBit 1: workgroup
    // barrierBit 2: workgroup trap
    // barrierBit 3: cluster
    // barrierBit 4: cluster trap
    barrierBit = 32'I(SIMM16.i16) >= 0 ? 0 : -32'I(SIMM16.i16);
    while !WAVE_BARRIER_COMPLETE[barrierBit] do
        // Implemented as a power-saving idle
        s_nop(16'0U)
    endwhile;
    WAVE_BARRIER_COMPLETE[barrierBit] = 1'0U
endif
```

#### S_BARRIER_LEAVE

Opcode: 21

Leave a named barrier that this wave has previously joined. Increments KMCNT on issue and decrements KMCNT when operation completes. Returns nonzero to SCC if this is the last wave to leave the named barrier.

**Expression**

```
barrierNumber = 32'I(NAMED_BARRIER.u32);
if !InWorkgroup() then
    // Must be in a workgroup to create a barrier.
    SCC = 1'0U
elsif ((barrierNumber <= 0) || (barrierNumber > NUM_NAMED_BARRIERS.i32)) then
    // Must be a named barrier.
    SCC = 1'0U
else
    NAMED_BARRIER = 5'0U;
    BARRIER_STATE[barrierNumber & 63].memberCnt -= 7'1U;
    SCC = BARRIER_STATE[barrierNumber & 63].memberCnt.u32 == 0U;
    // Check for barrier completion. Leaving a named barrier can allow
    // remaining waves to clear the barrier now.
    CheckBarrierComplete(barrierNumber)
endif
```

**Notes**

Use S_WAIT_KMCNT to determine when SCC can be read.

Compare with S_BARRIER_JOIN.

#### S_CODE_END

Opcode: 31

Generate an illegal instruction interrupt. This instruction is used to mark the end of a shader buffer for debug tools.

<!-- page 297 -->

This instruction should not appear in typical shader code. It is used to pad the end of a shader program to make it easier for analysis programs to locate the end of a shader program buffer. Use of this opcode in an embedded shader block may cause analysis tools to fail.

To unambiguously mark the end of a shader buffer, this instruction must be specified five times in a row (total of 20 bytes) and analysis tools must ensure the opcode occurs at least five times to be certain they are at the end of the buffer. This is because the bit pattern generated by this opcode could incidentally appear in a valid instruction's second dword, literal constant or as part of a multi-DWORD image instruction.

In short: do not embed this opcode in the middle of a valid shader program. DO use this opcode 5 times at the end of a shader program to clearly mark the end of the program.

Example:

```
...
s_endpgm    // last real instruction in shader buffer
s_code_end  // 1
s_code_end  // 2
s_code_end  // 3
s_code_end  // 4
s_code_end  // done!
```

#### S_BRANCH

Opcode: 32

Jump to a constant offset relative to the current PC.

The literal argument is a signed DWORD offset relative to the PC of the next instruction.

**Expression**

```
PC = PC + signext(SIMM16.i16 * 16'4) + 4LL;
// short jump.
```

**Notes**

For a long jump or an indirect jump use S_SET_PC_I64.

Examples:

```
s_branch label  // Set SIMM16 = +1 = 0x0001
s_nop 0         // 4 bytes
label:
s_nop 0         // 4 bytes
s_branch label  // Set SIMM16 = -2 = 0xfffe
```

<!-- page 298 -->

#### S_CBRANCH_SCC0

Opcode: 33

If SCC is 0 then jump to a constant offset relative to the current PC.

The literal argument is a signed DWORD offset relative to the PC of the next instruction.

**Expression**

```
if SCC == 1'0U then
    PC = PC + signext(SIMM16.i16 * 16'4) + 4LL
else
    PC = PC + 4LL
endif
```

#### S_CBRANCH_SCC1

Opcode: 34

If SCC is 1 then jump to a constant offset relative to the current PC.

The literal argument is a signed DWORD offset relative to the PC of the next instruction.

**Expression**

```
if SCC == 1'1U then
    PC = PC + signext(SIMM16.i16 * 16'4) + 4LL
else
    PC = PC + 4LL
endif
```

#### S_CBRANCH_VCCZ

Opcode: 35

If VCCZ is 1 then jump to a constant offset relative to the current PC.

The literal argument is a signed DWORD offset relative to the PC of the next instruction.

**Expression**

```
if VCCZ.u1 == 1'1U then
    PC = PC + signext(SIMM16.i16 * 16'4) + 4LL
else
    PC = PC + 4LL
endif
```

#### S_CBRANCH_VCCNZ

Opcode: 36

<!-- page 299 -->

If VCCZ is 0 then jump to a constant offset relative to the current PC.

The literal argument is a signed DWORD offset relative to the PC of the next instruction.

**Expression**

```
if VCCZ.u1 == 1'0U then
    PC = PC + signext(SIMM16.i16 * 16'4) + 4LL
else
    PC = PC + 4LL
endif
```

#### S_CBRANCH_EXECZ

Opcode: 37

If EXECZ is 1 then jump to a constant offset relative to the current PC.

The literal argument is a signed DWORD offset relative to the PC of the next instruction.

**Expression**

```
if EXECZ.u1 == 1'1U then
    PC = PC + signext(SIMM16.i16 * 16'4) + 4LL
else
    PC = PC + 4LL
endif
```

#### S_CBRANCH_EXECNZ

Opcode: 38

If EXECZ is 0 then jump to a constant offset relative to the current PC.

The literal argument is a signed DWORD offset relative to the PC of the next instruction.

**Expression**

```
if EXECZ.u1 == 1'0U then
    PC = PC + signext(SIMM16.i16 * 16'4) + 4LL
else
    PC = PC + 4LL
endif
```

#### S_ENDPGM

Opcode: 48

End of program; terminate wavefront.

<!-- page 300 -->

The hardware implicitly executes S_WAIT_IDLE before executing this instruction. See S_ENDPGM_SAVED for the context-switch version of this instruction.

#### S_ENDPGM_SAVED

Opcode: 49

End of program; signal that a wave has been saved by the context-switch trap handler and terminate wavefront.

The hardware implicitly executes S_WAIT_IDLE before executing this instruction. See S_ENDPGM for additional variants.

#### S_WAKEUP

Opcode: 52

Allow a wave to 'ping' all the other waves in its threadgroup to force them to wake up early from an S_SLEEP instruction.

The ping is ignored if the waves are not sleeping. This allows for efficient polling on a memory location. The waves which are polling can sit in a long S_SLEEP between memory reads, but the wave which writes the value can tell them all to wake up early now that the data is available. This method is also safe from races since any waves that miss the ping resume when they complete their S_SLEEP.

If the wave executing S_WAKEUP is in a threadgroup (in_wg set), then it wakes up all waves associated with the same threadgroup ID. Otherwise, S_WAKEUP is treated as an S_NOP.

#### S_SETPRIO

Opcode: 53

Change wave user priority.

User settable wave priority is set to SIMM16[1:0]. 0 is the lowest priority and 3 is the highest. The overall wave priority is:

```
Priority = {SysUserPrio[1:0], WaveAge[3:0]}
SysUserPrio = MIN(3, SysPrio[1:0] + UserPrio[1:0]).
```

The system priority cannot be modified from within the wave.

#### S_SENDMSG

Opcode: 54

Send a message upstream to graphics control hardware .

SIMM16[7:0] contains the message type.

**Notes**

<!-- page 301 -->

#### S_SENDMSGHALT

Opcode: 55

Send a message upstream to graphics control hardware and then HALT the wavefront.

SIMM16[7:0] contains the message type.

**Notes**

#### S_INCPERFLEVEL

Opcode: 56

Increment performance counter specified in SIMM16[3:0] by 1.

#### S_DECPERFLEVEL

Opcode: 57

Decrement performance counter specified in SIMM16[3:0] by 1.

#### S_TTRACEDATA

Opcode: 58

Send M0 as user data to the thread trace stream.

#### S_TTRACEDATA_IMM

Opcode: 59

Send SIMM16[7:0] as user data to the thread trace stream.

#### S_ICACHE_INV

Opcode: 60

Invalidate entire first level instruction cache.

#### S_SETPRIO_INC_WG

Opcode: 62

Increment the user priority of every wave in this workgroup by the amount specified in SIMM16[1:0], wrap around on overflow. USER_PRIO is 2 bits with 0 representing the lowest priority and 3 representing the highest. See S_SETPRIO for details.

```
for each wave in workgroup:
    wave.UserPrio[1:0] = (wave.UserPrio[1:0] + SIMM16[1:0]) % 4
```

The system priority cannot be modified from within the wave.

<!-- page 302 -->

#### S_WAIT_LOADCNT

Opcode: 64

Wait until LOADCNT is less than or equal to SIMM16[5:0].

#### S_WAIT_STORECNT

Opcode: 65

Wait until STORECNT is less than or equal to SIMM16[5:0].

#### S_WAIT_XCNT

Opcode: 69

Wait until XCNT is less than or equal to SIMM16[5:0].

**Notes**

This operation is a NOP on architectures that do not support shader XNACK replay.

#### S_WAIT_DSCNT

Opcode: 70

Wait until DSCNT is less than or equal to SIMM16[5:0].

#### S_WAIT_KMCNT

Opcode: 71

Wait until KMCNT is less than or equal to SIMM16[4:0].

#### S_WAIT_LOADCNT_DSCNT

Opcode: 72

Wait until LOADCNT is less than or equal to SIMM16[13:8] and DSCNT is less than or equal to SIMM16[5:0].

Argument is a bitfield of which dependency counters to wait to be zero. The SIMM16 argument is encoded as:

**DS**

DS = SIMM16[5:0]

Wait for DSCNT <= N.

**MEM**

MEM = SIMM16[13:8]

Wait for either LOADCNT <= N or STORECNT <= N (depending on instruction).

<!-- page 303 -->

#### S_WAIT_STORECNT_DSCNT

Opcode: 73

Wait until STORECNT is less than or equal to SIMM16[13:8] _and_ DSCNT is less than or equal to SIMM16[5:0]. Argument is a bitfield of which dependency counters to wait to be zero. The SIMM16 argument is encoded as:

**DS**

DS = SIMM16[5:0] Wait for DSCNT <= N.

**MEM**

MEM = SIMM16[13:8]

Wait for either LOADCNT <= N or STORECNT <= N (depending on instruction).

#### S_WAIT_ASYNCCNT

Opcode: 74

Wait until ASYNCCNT is less than or equal to SIMM16[5:0].

#### S_WAIT_TENSORCNT

Opcode: 75

Wait until TENSORCNT is less than or equal to SIMM16[5:0].

**Notes**

This operation is a NOP on architectures that do not support TDM.
