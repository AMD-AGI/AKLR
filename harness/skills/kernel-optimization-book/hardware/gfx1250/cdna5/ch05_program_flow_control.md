<!-- page 49 -->

# Chapter 5. Program Flow Control

Program flow control is programmed using scalar ALU instructions. This includes loops, branches, subroutine calls, and traps. The program uses SGPRs to store branch conditions and loop counters. Constants can be fetched from the scalar constant cache directly into SGPRs.

The instructions in the this chapter control the priority and termination of a shader program, as well as provide support for trap handlers.

## 5.1. Program Flow Control Instruction Formats

These instructions are encoded in one of these microcode formats, shown below:

![](images/x231.png)

![](images/x233.png)

|**Name**|**Size**|**Function**|
|---|---|---|
|SOPP|32 bit|SALU program control op with a 16-bit immediate<br>constant|
|SOP1|32 bit|SALU op with 1 input|

Each of these instruction formats uses some of these fields:

|**Field**|**Description**|
|---|---|
|OP|Opcode: instruction to be executed.|
|SDST|Destination SGPR, M0, NULL or EXEC.|
|SSRC0|First source operand.|
|SIMM16|Signed immediate 16-bit integer constant.|

## 5.2. Program Control Instructions

_Table 14. Wave Termination and Traps_

|**Instructions**|**Description**|
|---|---|
|S_ENDPGM|Terminates the wave. It can appear anywhere in the shader program and can appear<br>multiple times.|
|S_ENDPGM_SAVED|Terminates the wave due to context save. Intended for use only within the trap handler.|

<!-- page 50 -->

|**Instructions**|**Description**|
|---|---|
|S_TRAP|Jump to the trap handler and pass in 4-bit TRAP id from SIMM[3:0].|

```
<wait for outstanding instructions to finish>
{ TTMP1, TTMP0 } = {TrapID[3:0], zeros, PC[56:0]} // TrapID=0 unless the exception is
"S_TRAP"
PC = TBA (trap base address)
PRIV = 1
```

Host traps cause the shader hardware to generate an S_TRAP instruction. Note: the save-PC points to the S_TRAP instruction. TRAPID 0 is reserved and should not be used.

|**Instructions**|**Description**|
|---|---|
|S_RFE_B64|Return from exception (trap handler) and continue.<br>Start executing at PC stored in SGPRs or TTMPs.<br>MOVE PC, &lt;src> ; STATUS.PRIV = 0.<br>This instruction may only be used within a trap handler.|
|S_SETHALT|Set the HALT or FATAL_HALT bit to the value of SIMM16[0].<br>SIMM16[0]: 1 = halt, 0 = resume. Applies to HALT or FATAL_HALT (see SIMM16[2])<br>SIMM16[2]: 1 = set FATAL_HALT bit; 0 = set HALT bit.<br>The user shader can set the HALT bit, but not the FATAL_HALT bit; the trap handler (priv=1) is allowed to set either bit.<br>HALT == 1<br>halts a wave when PRIV==0, but not when PRIV==1<br>FATAL_HALT == 1<br>halts a wave when PRIV==0 and when PRIV==1<br>The HALT==1 bit causes shaders to halt when PRIV==0, but is ignored when PRIV==1. If HALT is set to 1 while PRIV==1, it only takes effect and halts the shader after returning to the user shader (S_RFE, which makes PRIV=0).<br>The FATAL_HALT==1 bit causes shaders to halt regardless of PRIV value. Once FATAL_HALTed, a shader cannot un-halt itself – only host-commands can do that.|

_Table 15. Dependency, Delay and Scheduling Instructions_

|**Instructions**|**Description**|
|---|---|
|S_NOP|NOP. Repeat SIMM16[6:0] times. [1..128]<br>_Like a short version of S_SLEEP_|
|S_SLEEP|Cause a wave to sleep for approximately 64*SIMM16[6:0] clocks, or can be woken up early by S_WAKEUP instructions.<br>_"s_sleep 0" sleeps the wave for 0 cycles._ If SIMM16[15]==1, sleep forever (until wakeup, trap or kill). Prior to "sleep forever", the user must s_wait_xcnt 0.|
|S_MONITOR_SLEEP|Cause a wave to sleep for approximately 64*SIMM16[6:0] clocks or until a LOAD_MONITOR returns with a wakeup. Prior to "sleep forever", the user must s_wait_xcnt 0.|
|S_SLEEP_VAR|Cause a wave to sleep for approximately SGPR_value[6:0]*64 cycles. This is also woken up by S_WAKEUP instructions.|
|S_WAKEUP|Causes one wave in a work-group to signal all other waves in the same work-group to wake up from S_SLEEP/S_SLEEP_VAR early. If waves are not sleeping, they are not affected by this instruction.|
|S_SETPRIO|Set 2-bits of USER_PRIO: user-settable wave priority. 0 = low, 3 = high.<br>Overall wave priority is: {MIN(3,(SysPrio[1:0] + UserPrio[1:0])), WaveAge[3:0]}|
|S_SETPRIO_INC_WG|Add SIMM16[1:0] to the UserPrio of each wave in the same workgroup as this wave that is running on the same SIMD as this wave.|
|S_CLAUSE|Begin a clause consisting of instructions matching the type of instruction after the s_clause.<br>The clause length is: (SIMM16[5:0] + 1), and clauses must be between 2 and 63 instructions.<br>SIMM16[5:0] must be 1-62, not 0 or 63.|
|S_BARRIER_SIGNAL<br>S_BARRIER_SIGNAL_ISFIRST|Signal that a wave has as arrived at a barrier. Synchronize waves within a work-group.<br>Waves not in a work-group (or work-group size = 1 wave), treat this as S_NOP. ISFIRST<br>variant returns to SCC if this is the first wave to signal.|
|S_BARRIER_WAIT|Wait for all waves in the work-group to signal the barrier before proceeding. Synchronize<br>waves within a work-group. If not all waves in group have been created yet, waits for entire<br>group before proceeding. Waves that have ended do not prevent barriers from being<br>satisfied. Waves not in a work-group (or work-group size = 1 wave), treat this as S_NOP.|
|S_GET_BARRIER_STATE|Get the current barrier state, typically for context switching.|

<!-- page 51 -->

_Table 16. Control Instructions_

|**Instructions**|**Description**|
|---|---|
|S_VERSION|Does nothing (treated as S_NOP), but can be used as a code comment to indicate the<br>hardware version the shader is compiled for (using the SIMM16 field).|
|S_CODE_END|Treated as an illegal instruction. Used to pad past the end of shaders.|
|S_SENDMSG|Send a message upstream to the Interrupt handler or dedicated hardware. SIMM[7:0] is an<br>immediate value holding the message type._There is no "S_WAIT_*CNT" enforced before this._|
|S_SENDMSG_RTN_B32<br>S_SENDMSG_RTN_B64|Send a message upstream to that requests that some data be returned to an SGPR. Uses<br>KMcnt to track when data is returned.<br>SDST = SGPR to return to (or an aligned SGPR-pair for "_B64").<br>SSRC0 = enum, not an SGPR with the code for what data is requested. (see the message table<br>below).<br>If this is used to write VCC, then VCCZ is undefined.|
|S_SENDMSGHALT|S_SENDMSG and then HALT.|
|S_TTRACEDATA|write M0[31:0] to the thread-trace stream|
|S_TTRACEDATA_IMM|write SIMM16[7:0] to the thread-trace stream|
|S_ICACHE_INV|Invalidate first-level shader instruction cache for the WGP associated with this wave.|

_Table 17. Float Arithmetic State Instructions_

|**Instructions**|**Description**|
|---|---|
|S_ROUND_MODE|Set the round mode from an immediate: SIMM16[3:0]|
|S_DENORM_MODE|Set the denorm mode from an immediate: SIMM16[3:0]|

## 5.3. Instruction Clauses

An **instruction clause** is a series of instructions of the same type that are to be executed in an uninterrupted sequence. Normally hardware may interleave instructions from different waves, but a clause can be used to override that behavior and force the hardware to service only one wave for a given instruction type for the duration of the clause, even if that leaves the execution hardware idle.

Clauses are defined and started using the S_CLAUSE instruction, and must contain only a single type of instruction. The clause-type is implicitly defined by the type of instruction immediately following the s_clause.

**Clause Types are:**

- Non-Flat (load, store, atomic): buffer, global, scratch, Async

  - Async includes DS_ATOMIC_ASYNC_BARRIER_ARRIVE

<!-- page 52 -->

- Flat: load, store, atomic

- LDS Indexed Load, Store, Atomic (all one type)

- SMEM

|**These are ILLEGAL within a clause**|**These are LEGAL within a clause of any type, but not**<br>**as the first instruction**|
|---|---|
|Instructions of a different type than those of the clause type|S_DELAY_ALU|
|S_CLAUSE|S_NOP|
|S_ENDPGM|S_SETPRIO*|
|SALU|S_VERSION|
|Branch/Jump|S_WAIT_*CNT, S_WAIT_IDLE|
|S_SENDMSG*|S_ICACHE_INV|
|S_SLEEP, S_SLEEP_VAR|S_SET_VGPR_MSB|
|S_SETHALT||
|S_BARRIER_* (all barrier ops)||
|S_GET_BARRIER_STATE<br>TENSOR_*||

S_TRAP is legal within a clause, even as the first instruction after S_CLAUSE. S_TRAP ends the clause.

If the first instruction in a VALU clause has EXEC==0, then the clause is ignored and instructions are issued as if there were no clause. If the VALU clause starts with EXEC!=0 but EXEC becomes zero in the middle of the clause, the clause continues until the last instruction of the specified clause.

**If an S_DELAY_ALU is needed before starting a clause, the order must be:**

```
    S_DELAY_ALU // must not come immediately after S_CLAUSE - that inst declares clause type
    S_CLAUSE
    <first instruction in clause>
```

If the first instruction after S_CLAUSE is skipped (e.g. due to EXEC==0, or VMEM-load skipped due to EXEC==0 and LOADcnt==0) then a clause is not started. Subsequent instructions within what would have been the clause are not skipped and are still executed but individually, not as part of a clause.

### 5.3.1. Clause Breaks

The following conditions can break a clause:

1. VALU exception (trap) breaks a VALU clause

2. Host commands to wave (halt, resume, single step, etc) breaks all active clauses. Context-save breaks clauses of affected waves. If a wave halts or is killed, its clauses are ended.

3. Any action that causes a wave to jump to its trap handler breaks clause (includes context-save). A wave entering HALT (including for host-initiated single-step) may break clauses.

## 5.4. Send Message Types

S_SENDMSG is used to send messages to fixed function hardware, the host, or to request that a value be returned to the wave. S_SENDMSG encodes the message type in the SIMM16 field and the message payload in

<!-- page 53 -->

M0. S_SENDMSG_RTN_B* encodes the message type in the SSRC0 field (does not read an SGPR), the payload (if any) in M0, and the destination SGPR in SDST. S_SENDMSG_RTN_B* instructions return data to the shader: increment KMcnt by 2, and then decrement by 1 when the messages goes out, and by another 1 when the data returns. This allows the user to use "S_WAIT_KMCNT==0" to wait for the data to be returned.

**Completion is tracked with KMcnt.**

The table below lists the messages that can be generated using the S_SENDMSG command. All message codes not listed are reserved (illegal).

_Table 18. S_SENDMSG Messages_

|**Message**|**SIMM16**<br>**[7:0]**|**Payload**|
|---|---|---|
|Reserved|0x00|Reserved|
|INTERRUPT|0x01|Software-generated interrupt. M0[23:0] carries user data. ID’s are also sent (wave_id,<br>wgp_id, etc.)|
|DEALLOC_VGPRS|0x03|Deallocate all VGPRs and scratch memory for this wave, allowing another wave to<br>allocate these VGPRs before this wave ends. This should only be used immediately<br>before S_ENDPGM, when a shader is waiting for memory-write-acknowledgments<br>before ending. User must wait for outstanding scratch-stores to complete before<br>issuing this message otherwise the result is undefined. Instructions after this (other<br>than S_ENDPGM) might not be executed.|

S_SENDMSG_RTN is used to send messages that return a value to the wave. The instruction specifies which SGPR receives the data in SDST field. The message is encoded in SSRC0 (in the instruction field, not in an SGPR).

_Table 19. S_SENDMSG_RTN Messages_

|**Message**|**SSRC0**<br>**[7:0]**|**Payload**|
|---|---|---|
|RTN_GET_DOORBELL|0x80|Get the doorbell ID associated with this wave.|
|RTN_GET_TMA|0x82|Get the Trap Memory Address: [31:0] or [63:0] depending on the request size.|
|RTN_GET_REALTIME|0x83|Get the value of the constant frequency (REFCLK) time counter: [31:0] or [63:0]<br>depending on the request size.|
|RTN_SAVE_WAVE|0x84|Used in context switching to indicate this wave is ready to be context saved.<br>Only the trap handler can send this message (user shaders have this converted<br>to MSG_ILLEGAL_RTN).|
|RTN_GET_TBA|0x85|Gets the Trap Base Address [31:0] or [63:0] depending on request size|
|RTN_GET_SE_HW_ID|0x87|Gets the logical shader-engine IDs, returned as:<br>data[3:0] = SE_ID;<br>data[19:16] = Virtual_XCC_ID|
|RTN_GET_CLUSTER_BARRIE<br>R_STATE|0x88|Get the cluster barrier state into an SGPR as:<br>SGPR = { 0, signalCnt[6:0], 5’b0, memberCnt[6:0], 3’b0, valid }.|
|RTN_SAVE_WAVE_HAS_TDM|0x98|For CWSR, inform CWSR machine this wave needs to be saved and has<br>outstanding TDM ops.<br>Only the trap handler can send this message (user shaders have this converted<br>to MSG_ILLEGAL_RTN).|
|RTN_ILLEGAL_MSG|0xFF|Illegal message with data return to wave|

<!-- page 54 -->

## 5.5. Branching

Branching is done using one of the following scalar ALU instructions and affects the entire wave, not just individual work-items. "SIMM16" is a sign-extended 16 bit integer constant, treated as a DWORD offset for branches.

**PC value** : S_BRANCH, S_CBRANCH, S_SETPC, S_SWAP_PC, S_CALL, and S_GETPC operate on the PC when it is pointing to the instruction after this one. _So "S_BRANCH 0" is like a NOP, not an infinite loop._

_Table 20. Branch Instructions_

|**Instructions**|**Description**|
|---|---|
|S_BRANCH|Unconditional branch. PC = PC + (SIMM16 * 4)|
|S_CBRANCH_<br>&lt;cond>|Conditional branch. Branch only if &lt;condition> is true.<br>if (cond) PC = PC + (SIMM16 *4); else NOP;<br>_If SIMM16=0, the branch goes to the next instruction)._<br>&lt;cond> : SCC1, SCC0, VCCZ, VCCNZ, EXECZ, EXECNZ<br>_(SCC==1, SCC==0, VCC==0, VCC!=0, EXEC==0, EXEC!=0)_|
|S_SETPC_B64|Directly set the PC from an SGPR pair: PC = SGPR-pair|
|S_SWAP_PC_I64|Swap the current PC (pointing to instruction after this) with an address in an SGPR pair. SWAP (PC,<br>SGPR-pair).|
|S_GETPC_B64|Retrieve the current PC value (sign-extended)._This does not cause a branch_. (SGPR-pair = PC of next<br>instruction)|
|S_CALL_B64|Jump to a subroutine, and save return address. SGPR_pair = PC; PC = PC+SIMM16*4.|

For conditional branches, the branch condition can be determined by either scalar or vector operations. A scalar compare operation sets the Scalar Condition Code (SCC) which then can be used as a conditional branch condition. Vector compare operations set the VCC mask, and VCCZ or VCCNZ then can be used to determine branching.

## 5.6. Barriers

Work-groups are collections of waves running on the same WGP that can synchronize and share data. Up to 1024 work-items (32 wave32’s) can be combined into a work-group. When multiple waves are in a work-group, the barrier instructions can be used to cause each wave to wait until all other waves reach the same instruction; then, all waves continue.

The barrier operation is divided into two parts: Signal (arrive) and Wait. Each wave first issues an S_BARRIER_SIGNAL to indicate that other waves may proceed. Later the wave issues S_BARRIER_WAIT that causes the wave to wait until every wave in the work-group has also issued an S_BARRIER_SIGNAL. When all member waves have signaled, the barrier resets and the waves may proceed through their S_BARRIER_WAITs.

**Barrier Valid**

A barrier is valid once all of the waves in the work-group have been created. _Until then, the number of waves in the work-group is unknown._

**Barrier Complete**

A barrier is complete when each of the waves in the work-group have signaled (or terminated). A barrier cannot complete until it is valid, but waves may signal before the barrier is valid. Named barriers do not require the work-group to be valid to complete. They complete as soon as they have received the

<!-- page 55 -->

appropriate number of S_BARRIER_SIGNALs matching their member-count.

It is allowable for a wave to terminate early instead of signaling, and the remaining waves can still use the barrier and when the remaining waves have all signaled, they can pass through an S_BARRIER_WAIT. _Waves should not signal then exit - this could leave the barrier in an unusable state._

Workgroups consisting of a single wave, and waves not in a workgroup, treat all workgroup barrier instructions as S_NOP. Waves not in a cluster treat all cluster-barrier instructions as S_NOP.

All waves in work-groups have these barriers:

**Work-group Barrier**

A barrier that is completed when each of the waves in the work-group have signaled or terminated.

**Work-group Trap Barrier**

Same as the work-group-barrier, but exclusively for use by the trap handler. If the user shader tries to signal or wait on it, the operation ignored.

**Work-group Named Barriers**

0-16 additional barriers that can synchronize a user-defined number of waves, set with S_BARRIER_INIT. Waves must "join" a named barrier in order to listen for that barrier to complete and eventually wait on it. Waves may join at most one named barrier at a time, but can switch at any time.

### 5.6.1. Barrier State

A Barrier consists of two counts:

- **Member count** : how many waves must signal in order to complete the barrier. Initialized to the work-group size for the work-group and trap barriers.

- **Signaled count** : how many waves have already signaled the barrier. This resets to zero when the first wave of the work-group is created and after barrier completes.

When the last wave signals a barrier making it complete (signaledCount == memberCount), the barrier broadcasts to the work-group that the barrier is complete and then resets signaledCount=0. _Keep in mind that trap and work-group barriers can only complete once they’re valid._ When a work-group is launched, all signalCounts are set to zero, the trap and work-group barrier’s memberCount is set to the number of waves in the work-group.

Waves have these bits of state related to barriers:

- **barrierComplete** : records if the work-group barrier has previously completed but wave has not yet waited on it. This bit is used by S_BARRIER_WAIT: if the bit is 1 when S_BARRIER_WAIT executes, the S_BARRIER_WAIT executes immediately and the bit is reset to zero; if the bit is zero then the wave waits until the barrier completes (and then the bit is reset to zero when the wave executes S_BARRIER_WAIT).

- **trapBarrierComplete** : same, but for the trap barrier

- **namedBarrierComplete** : same, but for the currently joined named barrier

- **namedBarrierID** : ID of the currently joined workgroup named Barrier (or zero for none).

This wave state (excluding the trap barrier state) can be read with S_GETREG_B32 STATE_PRIV, and written with S_SETREG_B32 STATE_PRIV only while in the trap handler (PRIV=1). The barrier state can be read with S_GET_BARRIER_STATE but cannot be written.

<!-- page 56 -->

### 5.6.2. Named Barriers

**Named barriers** are additional barriers that can be used by waves in a work-group to synchronize with a subset of all of the waves. There are scenarios where it is useful to have multiple barriers available per work-group, and where the waves can declare how many waves must signal to complete a given barrier. For example, a work-group of 16 waves may have one primary barrier that requires 16 waves to signal in order for it to complete, but may also want another barrier that the shader declares is complete when 4 waves signal, and another that is complete when 7 waves signal.

"Named barriers" refers to all barriers other than the trap and work-group barriers for the rest of this chapter.

Named barriers exist when:

- Allocated Named Barriers: the work-group has allocated extra barriers at dispatch time

  - A work-group may allocate up to 16 additional barriers to use across all or a subset of the waves in the work-group

  - Dispatches declare how many named barriers a work-group needs, and they are allocated out of a pool of 64 per WGP.

### 5.6.3. Barrier Instructions

Barriers are controlled using: S_BARRIER_SIGNAL{_ISFIRST}, S_BARRIER_WAIT, and S_GET_BARRIER_STATE. Barrier instructions can use M0 or an inline constant to refer to the barrier number, except that for S_BARRIER_WAIT can only take an inline constant.

Reference to the work-group and trap barriers can only be made with inline constants. M0[4:0] is considered an unsigned integer used to reference only to named barriers.

_Table 21. Barrier ID’s_

|**Instruction**<br>**Bar#**|**Barrier**|**Description**|
|---|---|---|
|-4|Cluster Trap Barrier|Barrier dedicated for use by the trap handler to synchronize entire cluster|
|-3|Cluster User Barrier|Barrier to synchronize all work-groups within a cluster|
|-2|Work-group Trap<br>Barrier|Barrier dedicated for use by the trap handler to synchronize all waves in the<br>work-group|
|-1|Work-group barrier|Barrier to synchronize all waves in a work-group|
|0|Named Barrier Null|"not a barrier" for use with named barriers|
|1 - 16|Work-group named<br>barrier|Allocated (at dispatch time) Named barriers 1-16|

**NumNamedBars** : the number of workgroup named barriers allocated to this workgroup: 0..16. Attempting to use named barriers not allocated to this wave results in S_NOP behavior.

_Table 22. Barrier Instructions_

<!-- page 57 -->

|**Instruction**|**Args**|**Description**|
|---|---|---|
|S_BARRIER_SIGNAL<br>S_BARRIER_SIGNAL_<br>ISFIRST|Bar#|Signal barrier &lt;Bar#>. Bar# can be an inline constant or M0.<br>When M0 is used, it supplies the barrierID# (M0[4:0]). M0 cannot be used with ISFIRST.<br>M0 can optionally supply the MemberCount (M0[22:16]) for named barriers, and when<br>M0[22:16] is non-zero it sets the memberCount of the barrier (named barriers only, not<br>trap or work-group). When an inline-constant supplies the barrierID#, the<br>memberCount is not set. Setting MemberCnt <= SignalCnt (pre-increment) is considered<br>invalid and may cause the barrier to not complete.<br>**S_BARRIER_SIGNAL_ISFIRST:**<br>Same as above, but also return SCC to the wave: 1 if it was the first wave to signal the<br>barrier in this round, else return zero. Work-group barriers return SCC=0 or =1 for each<br>s_barrier_signal_isfirst;<br>Cluster barriers only write SCC=1 for the first wave (when barrier-done occurs), and not<br>to other signaling waves._See the next section for information on clusters._Uses KMcnt to<br>track when SCC has returned for work-groups, not for clusters. SCC should only be read<br>after barrier is complete (after an S_BARRIER_WAIT).|
|S_BARRIER_WAIT|Bar#|Wait for a barrier to complete. Bar# must be an inline constant.<br>Waiting on a named barrier, regardless of which the of the named barriers instruction<br>specifies, causes the wave to wait on the most recently joined named barrier.|
|S_GET_BARRIER_STATE|Bar#,<br>SDST|Get barrier state and return it to an SGPR.<br>SDST = { 5’b0, NBC[2:0], 1’b0, signalCnt[6:0], 5’b0, memberCnt[6:0], 3’b0, valid }.<br>NBC = namedBarrierCount (0-16) divided by 4<br>Returns zero for out of bounds reads. (The valid bit returned is the "workgroup valid" or<br>"cluster valid" and is the same for all barrierID’s of a given barrier type - either all valid<br>or all invalid).<br>Uses KMcnt to track completion (inc/dec by 1).<br>Bar# is from M0[4:0] or an inline constant.<br>This can read the work-group, trap or named barrier membercnt and signalcnt.|
|S_BARRIER_INIT|Bar#,<br>MC|Initialize a named barrier’s memberCnt and set signalCnt=0.<br>Bar# = M0[4:0] or inline constant; MC (memberCnt) = M0[22:16], or zero if inline<br>constant (does not change barrier’s member count).|
|S_BARRIER_JOIN|Bar#|Join a named barrier in order to listen for that barrier to be completed later. Bar# is an<br>inline constant or M0[4:0]. It is not required to leave before joining a different barrier.<br>S_BARRIER_JOIN does not increment the barrier’s member-cnt, but does clear the<br>wave’s namedBarComplete bit. A wave may "S_BARRIER_JOIN 0" to leave a named<br>barrier without decrementing member-cnt.<br>S_BARRIER_JOIN only affects S_BARRIER_WAIT and S_BARRIER_LEAVE operation.<br>Joining a barrier other than 1-16 gets converted to barrier 0 (null).|
|S_BARRIER_LEAVE|Bar#|Leave a previously joined barrier - remove the wave from the named barrier and<br>decrement the barrier’s member-cnt. Return to SCC indicating if this was the last wave<br>to leave the barrier (tracked via KMcnt). Leaving a barrier may complete the barrier if<br>all the other members have already signaled._Waves cannot leave the trap barrier or work-_<br>_group barrier._|
|S_WAKEUP_BARRIER|M0/in<br>line-<br>const|<br>Wakes up waves associated with named barrier M0[4:0]/inline-const. This does not<br>release waves waiting at a barrier (S_BARRIER_WAIT) - it is just a S_WAKEUP for waves<br>in the same workgroup as this wave, and waiting on the indicated named barrier (0-16).<br>Waves do not have to have joined the barrier to be woken up.|

<!-- page 58 -->

### 5.6.4. Traps and Exceptions with Barriers

Traps and exceptions may occur while barriers are in use. They behave normally: the wave waits for idle and jumps to the trap handler. If a wave is waiting at S_BARRIER_WAIT when an exception occurs, the wave saves the PC of the S_BARRIER_WAIT and jumps to the trap handler. When the shader returns from the trap handler, the S_BARRIER_WAIT is re-executed.

### 5.6.5. Context Switching

It is up to the trap handler to save and restore wave and barrier-unit state. Each wave knows if its barrier has completed or not. The trap handler begins with a S_BARRIER_SIGNAL & wait (trap barrier). This ensures that any previous S_BARRIER_SIGNAL from the user shader has completed and reported back barrier-complete if the barrier had completed. The trap handler can then read out and save barrier unit state (the signal-count), and restore it later when the context is restored via a series of S_BARRIER_SIGNALs.

To save context, if a wave is part of a work-group, the wave’s user-barrier state (barrierComplete) must be saved & restored. The context save must first ensure all waves have entered their trap handler (or exited) and that the user’s barrier operations are all done (idle). This is accomplished by using the trap-barrier.

One wave is nominated to save the barrier unit state using the barrier’s "signal_isfirst" capability. This wave reads the barrier state per unit (excluding the trap barrier) with S_GET_BARRIER_STATE and saves it off. On context restore, the same wave restores the state of each barrier unit before any of the waves return to the user shader.

#### 5.6.5.1. Context Switching Named barriers

It is up to the context save and restore trap handler to save and restore all of the named barrier state. Specifically, each named barrier’s Member-count and Signal-count must be saved (using S_GET_BARRIER_STATE) and restored using S_BARRIER_INIT to restore the member-counts and as many S_BARRIER_SIGNAL as needed to restore the signal-counts.

#### 5.6.5.2. Allocated Named Barriers

Workgroups may request 0-16 named barriers (in groups of 4 barriers) be allocated out of a pool of 64 barriers per WGP. _As usual, workgroups consisting of a single wave are not considered workgroups and are not allocated any barriers._ Barriers are deallocated when the last wave of the workgroup terminates.

#### 5.6.5.3. Using Named Barriers

When named barriers are present, the following instructions can be used (they are NOP’s when there are no named barriers):

|**S_BARRIER_INIT**|Set the member-count and signal-count of a named barrier|
|---|---|
|**S_BARRIER_JOIN**|Wave joins one named barrier (no barrier state changes)|
|**S_BARRIER_LEAVE**|Wave leaves a named barrier and decrements the barrier’s member-count|

<!-- page 59 -->

When the workgroup begins, the signalCount of all barriers is set to zero, and the memberCount is initialized only for the trap and workgroup barriers. These extra named barriers are initialized by shader instructions to indicate how many waves must signal in order to complete the barrier. Waves must initialized the memberCount of namedBarriers either via S_BARRIER_INIT or S_BARRIER_SIGNAL using the upper bits of M0 to set the member count. Completing a barrier occurs when the barrier has been signaled as many times as its member count (it does not track which waves have signaled, only the count).

When assigning a set of waves to another barrier#, at least one wave must initialize the barrier’s memberCount before waves begin using it. One method is to use S_BARRIER_INIT, typically followed by a workgroup-barrier to ensure no wave tries to use the barrier before it has been initialized. Another method is to use S_BARRIER_SIGNAL to set the member count (and also signal the barrier). This allows named barriers to be initialized and signaled at the same time without needing to synchronize with the workgroup barrier.

Barrier instructions that reference barrier ID’s that are out-of-range (higher than the highest numbered named barrier available) are ignored.

#### 5.6.5.4. NULL Barrier

The "Null Barrier" is named barrier ID# 0. It can be used to indicate "no barrier". When the barrier ID == 0:

- S_BARRIER_LEAVE sets wave.namedBarrierID to NamedBarrierNull (0). Return SCC=1.

- Waves may JOIN this barrier

- WAIT on this barrier is a NOP

- INIT on this barrier is a NOP

- SIGNAL to this barrier is a NOP

- SIGNAL_ISFIRST is a NOP

- The barrier’s signalCnt and memberCnt is unchanged (but is not used, so doesn’t matter).

#### 5.6.5.5. Joining Barriers

Waves are permanently associated with the work-group-barrier and trap-barrier. Waves may also be associated with one named barrier at a time, and this may change during execution of the wave. The work-group barrier shares the member-count with the trap-barrier and cannot be changed by the shader. Wave state tracks barrier complete for: trap barrier, work-group barrier and one named barrier.

A wave can only be a member of one named-barrier at a time. S_BARRIER_JOIN declares which named barrier the wave wants to join (become a member of). "Being a member of" means the wave is listening for the barrier to complete, and the wave is only allowed to wait on that barrier. _More precisely, a wave may wait on only: trapBarrier, work-groupBarrier or the named barrier it previously joined._ Waves may signal any barrier, not just the one they have joined but they only receive notification for the joined barrier’s completion.

Each wave in the group must issue S_BARRIER_JOIN (or they may issue S_BARRIER_LEAVE instead to indicate they are exiting instead of joining) before any wave might complete the barrier. At any time after joining, waves may S_BARRIER_SIGNAL and S_BARRIER_WAIT. A wave may join barrier#0 (Null) as a way of leaving the current named barrier without joining another, and without decrementing the named barrier’s member count.

<!-- page 60 -->

### 5.6.6. Cluster Barriers

When work is dispatched in clusters, waves in the cluster have access to two cluster-wide barriers: cluster (user) and cluster-trap.

Cluster barriers work similarly to the workgroup barriers: they use a separate "signal" and "wait" instruction to interact with the barrier. The cluster barrier operates on workgroups: when all workgroups have signaled, all waves in the cluster receive a "barrier-done" indication. It is recommended that waves in a workgroup first synchronize by using the workgroup barrier, then one wave per workgroup signals the cluster barrier. All waves in the cluster must wait on the cluster barrier as all waves are informed that the cluster barrier has completed. See Barriers for details.

When the cluster is created, the member-count is initialized to the number of workgroups in the cluster, and the signal-counts are set to zero. Like workgroup barriers, with cluster barriers waves or workgroups are permitted to terminate early (which decrements the member-count) and the remaining waits can complete the barrier.

When not in a cluster, these operations are invalid and are treated as S_NOP.

_Table 23. Cluster Barrier State_

|**State**|**Size**|**Description**|
|---|---|---|
|Barrier Valid|1|Indicates that the barrier is valid (all waves have been launched) and can complete.|
|Member Count|5|Counts the number of workgroups in the cluster. Decrements for workgroups that<br>terminate.|
|Signal Count|5|Counts the number of workgroups which have "signaled" the cluster barrier, and is reset to<br>zero each time the barrier completes. Reset to zero when the cluster is launched.|
|Trap Signal Count|5|Counts the number of workgroups which have "signaled" the trap barrier, and is reset to<br>zero each time the barrier completes. Reset to zero when the cluster is launched.|

_Table 24. Cluster Barrier Wave State_

|**State**|**Size**|**Description**|
|---|---|---|
|Cluster Barrier Done|1|indicates that the cluster barrier has completed and this wave may pass through an<br>S_BARRIER_WAIT|
|Cluster Trap Barrier<br>Done|1|indicates that the cluster trap barrier has completed and this wave may pass through an<br>S_BARRIER_WAIT|

The above bits are available in STATE_PRIV.

Cluster barriers use the same instructions as workgroup barriers, but with different barrier-ID numbers:

- -3 : cluster barrier

- -4 : cluster trap barrier

|**Instruction**|**Description**|
|---|---|
|S_BARRIER_SIGNAL|Signal the barrier|
|S_BARRIER_SIGNAL_ISFIRST|Signal the barrier and receive SCC=1 if this workgroup signaled first; else does not write<br>SCC. User must set SCC=0 before the barrier signal. SCC can be tested after the barrier<br>completes (S_BARRIER_WAIT).|
|S_BARRIER_WAIT|Wait for the barrier to complete|
|S_SENDMSG_RTN<br>CLUSTER_BARRIER_STATE|For context-save, receive the cluster barrier’s state:<br>SGPR = { 0, signalCnt[6:0], 5’b0, memberCnt[6:0], 3’b0, valid }.|

<!-- page 61 -->

Unlike named workgroup barriers, S_BARRIER_SIGNAL* cannot set the cluster barrier’s member-count.

#### 5.6.6.1. Context Switch (CWSR) Cluster Barriers

On a context save:

1. Waves receive SAVE_CONTEXT and jump to their trap handlers

2. Waves in each workgroup synchronize with “workgroup trap-barrier signal isfirst”

  - S_BARRIER_SIGNAL_ISFIRST is a convenient method to pick one wave (any one, but just one) to use the cluster barrier.

3. All waves wait on workgroup-trap-barrier-done for their respective workgroups

4. One wave from each workgroup (the one which “won” the “isFirst”) signals cluster-trap-barrier-is-first

5. All waves wait on cluster-trap-barrier complete

6. The wave which “won” the “cluster barrier isfirst” is the one to save cluster barrier state on behalf of the entire cluster.

7. Waves save their state (and one saves cluster state) and terminate.

On a context restore:

1. Waves synchronize on cluster-trap-barrier. Now it is known that all waves have been created

2. waves are launched. one chosen wave saved clusterbarrier state and restores signalCount signaling the cluster-user-barrier as many times as needed to get the count back.

3. Waves synchronize on cluster-trap-barrier

4. One wave restores cluster-user-barrier state

5. Waves (workgroups) synchronize on cluster-trap-barrier state again (to know user-cluster-barrier is restored)

6. Waves may now RFE to their user shaders.

Note that on context restore wave may be restored to a different physical CU than there were on before context save.

## 5.7. Data Dependency Resolution

Shader hardware can resolve most non-memory data dependencies, but memory dependencies require explicit handling by the shader program. This section describes the rules shader programmers must follow in order to get correct results from their shader program. The programmer is rarely required to insert waitstates (S_NOP or unrelated instructions).

The S_WAIT_*CNT instructions are used to resolve data hazards.

Each wave has counters that count the number of outstanding memory instructions per wave. These counters increment when an instruction is issued and decrement when the instructions completes. These allow the shader writer to schedule long-latency instructions, execute unrelated work and specify when results of long-latency operations are needed. The shader uses the appropriate S_WAIT_*CNT instruction to wait for the named counter to be less than or equal to a certain value, to know that some or all of the previously issued instructions have completed. While waiting, the wave is effectively asleep (inactive, unable to issue instructions).

<!-- page 62 -->

**Simple S_WAIT_*CNT Example**

```
  GLOBAL_LOAD_B32 V0, V[4:5], 0x0   // load memory[ {V5, V4} ] into V0, LOADcnt++
  GLOBAL_LOAD_B32 V1, V[4:5], 0x8   // load memory[ {V5, V4} +8 ] into V1, LOADcnt++
  S_WAIT_LOADcnt <= 1               // wait for first global_load to have completed
  V_MOV_B32  V9, V0                 // move V0 into V9
```

Instructions of a given type return in order (except SMEM which return out-of-order), but instructions of different types can complete out of order.

_Table 25. Data Dependency Instructions_

|**Instructions**|**Description**|
|---|---|
|S_WAIT_STORECNT<br>S_WAIT_DSCNT<br>S_WAIT_KMCNT<br>S_WAIT_LOADCNT<br>S_WAIT_ASYNCCNT<br>S_WAIT_TENSORCNT|Wait for the counter specified to be less-than or equal-to the count in SIMM16 before<br>continuing.|
|S_WAIT_LOADCNT_DSCNT<br>S_WAIT_STORECNT_DSCNT|Wait for the two counters specified to be less-than or equal-to the counts in SIMM16 before<br>continuing.<br>SIMM16[15:8] = load/store<br>SIMM16[ 7:0] = DS|
|S_WAIT_XCNT|Wait for the number of issued but not memory-address-translated instructions to be less<br>than or equal to the specified value in SIMM16.|
|S_DELAY_ALU|Insert delay between dependent SALU/VALU instructions.<br>SIMM16[3:0] = InstID0<br>SIMM16[6:4] = InstSkip<br>SIMM16[10:7] = InstID1<br>This instruction describes dependencies for two instructions, directing the hardware to<br>insert delay if the dependent instruction was issued too recently to forward data to the<br>second. For details, see:S_DELAY_ALU.|

### 5.7.1. Memory Dependency Counters

S_WAIT_*CNT waits for outstanding instructions that use the specified counter to complete to avoid data hazards. Instructions within a type return in the order they were issued compared to other instructions of that type (except for SMEM), but often return out of order with respect to instructions of different types.

Hardware prevents these counters from overflowing by stalling the issue of any instruction that by incrementing the counter would cause it to overflow.

It is possible for load-data to be written to VGPRs out-of-order, but the counter-decrement still reflects in-order completion. Stores from a wave are not kept in order with stores from that same wave when they write to different addresses.

_These counters count instructions, not threads._

This table describes the cases that increment and decrement the memory dependency counters.

<!-- page 63 -->

|**Counter**|**Size**|**Description**|
|---|---|---|
|LOADcnt|6|Vector memory count: image, buffer, flat, scratch, global (loads and atomic with return), global_inv.<br>Determines when memory loads have finished:<br>• Incremented by 1 every time a vector-memory load or atomic-with-return (VIMAGE, VBUFFER,<br>or FLAT/Scratch/Global format) instruction is issued.<br>• Decremented for loads when that instruction and those before it have completed.|
|STOREcnt|6|Vector memory store count: image, buffer, flat, scratch, global (stores and atomic without return),<br>global_wb/wbinv.<br>Determines when memory stores have completed:<br>• Incremented every time a vector-memory store or atomic-without-return (VIMAGE, VBUFFER,<br>or Flat/Scratch/Global format) instruction is issued.<br>• Decremented for stores when the data has been written to the memory hierarchy level specified<br>in the SCOPE bits.|
|DScnt|6|Data-Store count (LDS and Flat)<br>Determines when one of these low-latency memory instructions have completed:<br>• Incremented by 1 for every LDS instruction issued<br>• Decremented by 1 for LDS loads or atomic-with-return when the data has been returned to<br>VGPRs.<br>• Decremented by 1 for LDS stores when the data has been written to LDS.<br>• Incremented by 1 for each Flat instruction issued, decremented when the LDS portion<br>completes.<br>**Ordering:**<br>• Instructions of different types are returned out-of-order.<br>• Instructions of the same type are returned in the order they were issued.|
|KMcnt|5|Constant Cache (Kcache) and Message Count<br>• Incremented by 1 by 32-bit and smaller loads, by 2 for larger loads<br>• Incremented by 1 for each S_SENDMSG issued. Decremented by 1 when message is sent out or<br>when data is returned.<br>• Decremented by 1 for each DWORD returned from the data-cache (SMEM).<br>**Ordering:**<br>• Instructions of different types are returned out-of-order.<br>• Instructions of the same type are returned in the order they were issued, except scalar-memory-<br>loads, which can return out-of-order (in which case only S_WAIT_KMcnt 0 is the only legitimate<br>value).|
|ASYNCcnt|6|Asynchronous memory load & store count<br>• Incremented by 1 for each Async memory load or store issued.<br>• Decremented by 1 for each operation completed.|
|TENSORcnt|6|Tensor (matrix) DMA operation count<br>• Incremented by 1 for each TDM transfer issued.<br>• Decremented by 1 for each operation completed.|

<!-- page 64 -->

#### 5.7.1.1. Scalar Memory

SMEM instructions use the KMcnt counter. The counter is incremented by 1 if only a single DWORD is read or written, or incremented by 2 for any larger instruction. Cache invalidate instructions count 1 per scalar data cache bank. SMEM instructions return **out of order even to the same address** , so the only sensible way to use the counter is: S_WAIT_KMcnt <= 0.

The scalar data cache is read-only, and is not coherent with the first or second level vector memory cache. Users must manually invalidate caches with register writes or shader instructions to stay coherent. The user must use S_WAIT_KMcnt<=0 after sending cache-invalidate to confirm it has completed.

#### 5.7.1.2. Vector Memory - Image, Buffer, Scratch, Global

LOADcnt counts the number of issued-but-not-completed instructions of type: load, atomic-with-return, and cache-invalidate.

STOREcnt counts the number of memory-store and memory atomic-without-return data instructions issued but not yet completed. It is only necessary to wait on STOREcnt when the shader must know that previous writes are committed to memory before issuing subsequent writes. There is no hazard on issuing a memory store followed by a subsequent instruction overwriting the source GPRs. There is also no hazard between a memory store to one memory location followed by a load from the same location (if both are from the same wave) - the load and store to the same address stay in order.

Global invalidate instructions are tracked with LOADcnt, and Global write-back (and write-back-invalidate) are tracked with STOREcnt. The shader must use S_WAIT*CNT to know that these have completed.

Loads are kept in order with other loads and stores are ordered against other stores.

#### 5.7.1.3. Vector Memory - Flat

Since Flat instructions may have work-items going to vector memory and others going to LDS, Flat instructions use both DScnt and LOADcnt/STOREcnt. Every Flat instruction increments both DScnt and either LOADcnt or STOREcnt when the instruction issues, and both are decremented by the time the instruction completes but the two counters are decremented at different times: DScnt when LDS is done with its work-items; LOADcnt/STOREcnt when vector memory is done with its work-items. The LDS portion of the flat instruction is placed in order with other LDS-indexed instructions, and the global memory portion is kept in order with other buffer/image/global/scratch instructions.

Flat instructions effectively work as if both a VMEM and an LDS instruction were issued at the same time, with complementary EXEC masks. Once launched, each half completes on its own schedule with no respect to the other. This can introduce Write-After-Write hazards if multiple FLAT load instructions write to the same VGPR: A: flat_load_B32 v10, v[0:1]

B: flat_load_B32 v10, v[2:3]

In this example, if "A" reads from vector memory, while "B" reads from LDS, it is likely B completes first, and then A overwrites the data from B causing a Write-After-Write hazard.

Flat vs. LDS

FLAT and LDS instructions issued from a single wave stay in order as they move through LDS and as they

<!-- page 65 -->

complete (and decrement DScnt). However the threads serviced by LDS complete out of order with respect to threads serviced by global memory.

#### 5.7.1.4. LDS

LDS operations use the DScnt. The counter is incremented when the instruction is issued, and decremented when the instruction completes. For writes, this means the data is written into LDS memory; for reads or atomic-with-return, it means the return data is available in VGPRs. LDS instructions are kept in order.

#### 5.7.1.5. Messages

Messages use KMcnt: The counter is incremented when the S_SENDMSG instruction is issued, and decremented when the message is sent out of the WGP. Use "S_WAIT_KMcnt 0" to ensure the message has been sent out of the WGP.

### 5.7.2. Specific Dependency Cases

1. The following cases require a S_NOP or any other instruction before the S_GETREG

  - S_SETHALT, then S_GETREG (STATE_PRIV or STATUS)

  - S_SETPRIO, then S_GETREG STATE_PRIV

2. Need S_WAIT_IDLE before reading or writing xnack_state_priv and xnack_mask.

Hardware does not detect data dependencies between co-executing multicycle instructions from the same wave. The user must insert either V_NOPs or independent VALU instructions to cover the co-execution cycles of these dependent multicycle instructions. For TRANS ops, the requirement is: 1 independent op or V_NOP (since TRANS takes 2 cycles) after the trans op before its sources can be overwritten or the output of the trans op can be used.

See Requirements for WMMA data hazards for more information on WMMA hazard avoidance.

S_GETREG_B32 does not wait for idle before executing. The user must wait-idle before S_GETREG_B32 on: STATUS, STATE_PRIV, SCRATCH_BASE, EXCP_FLAG_PRIV, or EXCP_FLAG_USER. S_SETREG to MODE followed immediately by S_SET_VGPR_MSB: may get incorrect result due to co-executing both. Insert an S_NOP or any other instruction in between them to get the correct result.

#### 5.7.2.1. Disable Multicycle XDL Stall

Normally when a wave issues multi-cycle VALU ops, the instruction arbiter stalls that wave from issuing more instructions until the first one has executed. _E.g. after issuing a 16-cycle WMMA, it does not allow that wave to issue other instructions until 16 cycles have passed._ This give other waves the opportunity to co-execute other VALU ops while the long-running one is executing.

SCHED_MODE bit[2] DISABLE_XDL_ARB_STALL (DISABLE_VALU_ARB_STALL) allows a wave to declare that it wants to be able to issue multiple WMMA ops back to back. This allows it to schedule a number of WMMA ops and then go off and issue other independent instructions while those are running. This can block co-execution opportunities so it is likely beneficial primarily when a single wave is running on a SIMD.

<!-- page 66 -->

## 5.8. ALU Instruction Software Scheduling

The shader program may include instructions to delay ALU instructions from being issued in order to attempt to avoid pipeline stalls caused by issuing dependent instructions too closely together.

This is accomplished with the: **S_DELAY_ALU** instruction: "insert delay with respect to a previous VALU instruction". The compiler may insert S_DELAY_ALU instructions to indicate data dependencies that might benefit from having extra idle cycles inserted between them.

This instruction is inserted before the instruction that the user wants to delay, and it specifies which previous instructions this one is dependent on. The hardware then determines the number of cycles of delay to add.

This instruction is optional - it is not necessary for correct operation. It should be inserted only when necessary to avoid dependency stalls. If enough independent instructions are between dependent ones then no delay is necessary.

The S_DELAY_ALU instruction says: wait for the VALU-Inst N ago to have completed. To reduce instruction stream overhead, the S_DELAY_ALU instructions packs two delay values into one instruction, with a "skip" indicator so the two delayed instructions don’t need to be back-to-back.

S_DELAY_ALU may be executed in zero cycles - it may be executed in parallel with the instruction before it. This avoids extra delay if no delay is needed.

**S_DELAY_ALU InstID1[4], Skip[3], InstID0[4] // packed into SIMM16**

![](images/x304.png)

**INSTID** counts backwards N **VALU** instructions that were **issued** . This means it does not count instructions that were branched over. VALU instructions skipped due to EXEC==0 do count when calculating INSTID.

**SKIP** counts the number of instructions skipped before the instruction that has the second dependency. Every instruction is counted for skipping - all types, except for the following: S_SET_VGPR_MSB, and S_WAIT_ALU do not counts toward the SKIP count.

If another S_DELAY_ALU is encountered before the info from the previous one is consumed, the current S_DELAY_ALU replaces any previous dependency info. This means if an instruction is dependent on two separate previous instructions, both of those dependencies can be expressed in a single S_DELAY_ALU op, but not in two separate S_DELAY_ALU ops.

S_DELAY_ALU is applied to any type of opcode, even non-alu (but serves no purpose).

<!-- page 67 -->

S_DELAY_ALU should not be used within VALU clauses.

_Table 26. S_DELAY_ALU Instruction Codes_

|**DEP**<br>**Code**|**Dep Code Meaning**|**SKIP**<br>**Code**|**SKIP Code Meaning**|
|---|---|---|---|
|0|no dependency|0|Same op. Both DEP codes apply to the next instruction|
|1-4|dependent on previous VALU 1-4<br>back|1|No skip. Dep0 applies to the following instruction, and DEP1 applies<br>to the instruction after that one.|
|5-7|dependent on previous<br>transcendental VALU 1-3 back|2|Skip 1. Dep0 applies to the following instruction. Dep1 applies to 2<br>instructions ahead (skip 1 instruction).|
|8|Reserved|3-5|Skip 2-4 instructions between Dep0 and Dep1.|
|9-11|Wait 1-3 cycles for previous SALU<br>ops|6|Reserved|

Codes 9-11: SALU ops typically complete in a single cycle, so waiting for 1 cycle is roughly equivalent to waiting for 1 SALU op to execute before continuing.

Transcendental VALU ops are: SIN, COS, SQRT, RCP, RSQ, TANH, EXP, and LOG.

64-bit transcendental ops are tracked as "VALU", not "transcendental VALU" (that is only for 16- and 32-bit trans ops).

XDL WMMA ops (16-bit data and smaller) are tracked as if they were TRANS ops. This allows co-execution of normal VALU and WMMA ops and allows the shader to wait for one but not the other to complete before continuing.

The combined LD_SCALE + WMMA 4-dword instruction (from software point of view) is considered a single instruction for S_DELAY_ALU tracking. (The LD_SCALE is not put into the scoreboard).
